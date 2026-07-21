use crate::adapter::{AdapterDispatcher, AdapterKind, ServiceType, WebRequestData};
use crate::chat::{
	ChatOptions, ChatOptionsSet, ChatRequest, ChatResponse, ChatStreamResponse, ChatStreamResponseWithDiagnostics,
};
use crate::client::ModelSpec;
use crate::embed::{EmbedOptions, EmbedOptionsSet, EmbedRequest, EmbedResponse};
use crate::resolver::{AuthData, ProviderConfig};
use crate::{
	Client, Error, ModelIden, OpenAIRespStreamDiagnostics, PreparedChatStreamRequest, PreparedRequestObserver,
	ResponseHeadObserver, Result, ServiceTarget,
};

/// High-level client APIs.
impl Client {
	/// Lists model names for the given adapter.
	///
	/// Notes:
	///
	/// - Non-Ollama adapters use a static list.
	///
	/// - Ollama queries the default host (http://localhost:11434/v1/).
	///
	/// - May evolve to accept a custom endpoint.
	///
	/// - Accepts [`ProviderConfig`] or compatible values to override endpoint and auth.
	///
	/// - For most adapters, names also drive AdapterKind detection (see [`AdapterKind`]).
	///
	/// - Adapters should filter non-chat models until more skills are supported.
	///   Future: `model_names(adapter_kind, Option<&[Skill]>)`.
	pub async fn all_model_names(
		&self,
		adapter_kind: AdapterKind,
		provider_config: impl Into<ProviderConfig>,
	) -> Result<Vec<String>> {
		let ProviderConfig { endpoint, auth } = provider_config.into();

		let (auth, endpoint) = match (auth, endpoint) {
			(Some(auth), Some(endpoint)) => (auth, endpoint),
			(auth, endpoint) => {
				let (default_auth, default_endpoint) = self.config().resolve_adapter_config(adapter_kind).await?;
				(auth.unwrap_or(default_auth), endpoint.unwrap_or(default_endpoint))
			}
		};

		let models = AdapterDispatcher::all_model_names(adapter_kind, endpoint, auth).await?;
		Ok(models)
	}

	/// Returns the bound [`AdapterKind`] for this Client, if any.
	///
	/// Set via [`ClientBuilder::with_adapter_kind`] at construction
	/// time — `None` for Clients that did not opt into the bound
	/// shape and still use per-call model-name inference. Useful for
	/// callers that want to introspect a Client without tracking the
	/// provider in parallel state.
	///
	/// [`ClientBuilder::with_adapter_kind`]: crate::ClientBuilder::with_adapter_kind
	pub fn adapter_kind(&self) -> Option<AdapterKind> {
		self.config().adapter_kind()
	}

	/// Builds a ModelIden by inferring AdapterKind from the model name.
	pub fn default_model(&self, model_name: &str) -> Result<ModelIden> {
		// -- First get the default ModelInfo
		let adapter_kind = AdapterKind::from_model(model_name)?;
		let model_iden = ModelIden::new(adapter_kind, model_name);
		Ok(model_iden)
	}

	/// Deprecated: use `Client::resolve_service_target`.
	#[deprecated(note = "use `client.resolve_service_target(model_name)`")]
	pub async fn resolve_model_iden(&self, model_name: &str) -> Result<ModelIden> {
		let model = self.default_model(model_name)?;
		let target = self.config().resolve_service_target(model).await?;
		Ok(target.model)
	}

	/// Resolves the service target (endpoint, auth, and model) for the given model.
	///
	/// Accepts any type that implements `Into<ModelSpec>`:
	/// - `&str` or `String`: Model name with full inference
	/// - `ModelIden`: Explicit adapter, resolves auth/endpoint
	/// - `ServiceTarget`: Uses directly, bypasses model mapping and auth resolution
	pub async fn resolve_service_target(&self, model: impl Into<ModelSpec>) -> Result<ServiceTarget> {
		self.config().resolve_model_spec(model.into()).await
	}

	/// Sends a chat request and returns the full response.
	///
	/// Accepts any type that implements `Into<ModelSpec>`:
	/// - `&str` or `String`: Model name with full inference
	/// - `ModelIden`: Explicit adapter, resolves auth/endpoint
	/// - `ServiceTarget`: Uses directly, bypasses model mapping and auth resolution
	pub async fn exec_chat(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
	) -> Result<ChatResponse> {
		let options_set = ChatOptionsSet::default()
			.with_chat_options(options)
			.with_client_options(self.config().chat_options());

		let target = self.config().resolve_model_spec(model.into()).await?;
		let model = target.model.clone();
		let auth_data = target.auth.clone();

		let WebRequestData {
			mut url,
			mut headers,
			payload,
		} = AdapterDispatcher::to_web_request_data(target, ServiceType::Chat, chat_req, options_set.clone())?;

		if let Some(extra_headers) = options.and_then(|o| o.extra_headers.as_ref()) {
			headers.merge_with(extra_headers);
		}

		if let AuthData::RequestOverride {
			url: override_url,
			headers: override_headers,
		} = auth_data
		{
			url = override_url;
			headers = override_headers;
		};

		let web_res = self
			.web_client()
			.do_post(&url, &headers, &payload)
			.await
			.map_err(|webc_error| Error::WebModelCall {
				model_iden: model.clone(),
				webc_error,
			})?;

		// Note: here we capture/clone the raw body if set in the options_set
		let captured_raw_body = options_set.capture_raw_body().unwrap_or_default().then(|| web_res.body.clone());

		match AdapterDispatcher::to_chat_response(model.clone(), web_res, options_set) {
			Ok(mut chat_res) => {
				chat_res.captured_raw_body = captured_raw_body;
				Ok(chat_res)
			}
			Err(err) => {
				let response_body = captured_raw_body.unwrap_or_else(|| {
					"Raw response not captured. Use the ChatOptions.capturre_raw_body flag to see raw response in this error".into()
				});
				let err = Error::ChatResponseGeneration {
					model_iden: model,
					request_payload: Box::new(payload),
					response_body: Box::new(response_body),
					cause: err.to_string(),
				};
				Err(err)
			}
		}
	}

	/// Streams a chat response.
	///
	/// Accepts any type that implements `Into<ModelSpec>`:
	/// - `&str` or `String`: Model name with full inference
	/// - `ModelIden`: Explicit adapter, resolves auth/endpoint
	/// - `ServiceTarget`: Uses directly, bypasses model mapping and auth resolution
	pub async fn exec_chat_stream(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
	) -> Result<ChatStreamResponse> {
		self.exec_chat_stream_observed(model, chat_req, options, None).await
	}

	/// Streams a chat response and optionally observes the final reqwest request
	/// after provider adaptation and request overrides, before execution.
	pub async fn exec_chat_stream_observed(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
		request_observer: Option<PreparedRequestObserver>,
	) -> Result<ChatStreamResponse> {
		self.exec_chat_stream_observed_with_response(model, chat_req, options, request_observer, None)
			.await
	}

	/// Streams a chat response and optionally observes both the final reqwest
	/// request before execution and the HTTP response head before body decoding.
	pub async fn exec_chat_stream_observed_with_response(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
		request_observer: Option<PreparedRequestObserver>,
		response_observer: Option<ResponseHeadObserver>,
	) -> Result<ChatStreamResponse> {
		self.exec_chat_stream_observed_with_response_inner(
			model,
			chat_req,
			options,
			request_observer,
			response_observer,
			None,
		)
		.await
	}

	/// Streams a chat response with the ordinary HTTP observers and a read-only
	/// OpenAI Responses stream-diagnostics handle.
	///
	/// Existing stream entry points remain unchanged. Host applications that need
	/// bounded failure-frame diagnostics can use this entry point without reading
	/// the response body a second time.
	pub async fn exec_chat_stream_observed_with_response_and_diagnostics(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
		request_observer: Option<PreparedRequestObserver>,
		response_observer: Option<ResponseHeadObserver>,
	) -> Result<ChatStreamResponseWithDiagnostics> {
		let diagnostics = OpenAIRespStreamDiagnostics::default();
		let response = self
			.exec_chat_stream_observed_with_response_inner(
				model,
				chat_req,
				options,
				request_observer,
				response_observer,
				Some(diagnostics.clone()),
			)
			.await?;

		Ok(ChatStreamResponseWithDiagnostics { response, diagnostics })
	}

	async fn exec_chat_stream_observed_with_response_inner(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
		request_observer: Option<PreparedRequestObserver>,
		response_observer: Option<ResponseHeadObserver>,
		stream_diagnostics: Option<OpenAIRespStreamDiagnostics>,
	) -> Result<ChatStreamResponse> {
		let options_set = ChatOptionsSet::default()
			.with_chat_options(options)
			.with_client_options(self.config().chat_options())
			.with_response_head_observer(response_observer)
			.with_openai_resp_stream_diagnostics(stream_diagnostics);

		let target = self.config().resolve_model_spec(model.into()).await?;
		let model = target.model.clone();
		let auth_data = target.auth.clone();

		let WebRequestData {
			mut url,
			mut headers,
			payload,
		} = AdapterDispatcher::to_web_request_data(target, ServiceType::ChatStream, chat_req, options_set.clone())?;

		if let Some(extra_headers) = options.and_then(|o| o.extra_headers.as_ref()) {
			headers.merge_with(extra_headers);
		}

		// TODO: Need to check this.
		//       This was part of the 429c5cee2241dbef9f33699b9c91202233c22816 commit
		//       But now it is missing in the the exec_chat(..) above, which is probably an issue.
		if let AuthData::RequestOverride {
			url: override_url,
			headers: override_headers,
		} = auth_data
		{
			url = override_url;
			headers = override_headers;
		};

		let reqwest_builder = self
			.web_client()
			.new_req_builder(&url, &headers, &payload)
			.map_err(|webc_error| Error::WebModelCall {
				model_iden: model.clone(),
				webc_error,
			})?;

		let reqwest_builder = if let Some(observer) = request_observer {
			let request = reqwest_builder.build().map_err(|source| Error::WebModelCall {
				model_iden: model.clone(),
				webc_error: crate::webc::Error::Reqwest(source),
			})?;
			observer(&request);
			self.web_client().request_builder_from_request(request)
		} else {
			reqwest_builder
		};

		let res = AdapterDispatcher::to_chat_stream(model, reqwest_builder, options_set)?;

		Ok(res)
	}

	/// Prepares a streaming chat request without executing it.
	///
	/// Applies the same model mapping, adapter request construction, extra headers,
	/// and auth request overrides as [`Client::exec_chat_stream`], then returns the
	/// finalized HTTP URL, headers, and JSON payload.
	///
	/// Host applications can:
	/// - send the payload over HTTP/SSE via the existing stream APIs, or
	/// - convert the payload with [`crate::adapter::openai_resp_websocket_create_payload`]
	///   and open a WebSocket to the same path with `http`/`https` rewritten to `ws`/`wss`.
	pub async fn prepare_chat_stream_request(
		&self,
		model: impl Into<ModelSpec>,
		chat_req: ChatRequest,
		options: Option<&ChatOptions>,
	) -> Result<PreparedChatStreamRequest> {
		let options_set = ChatOptionsSet::default()
			.with_chat_options(options)
			.with_client_options(self.config().chat_options());

		let target = self.config().resolve_model_spec(model.into()).await?;
		let model = target.model.clone();
		let auth_data = target.auth.clone();

		let WebRequestData {
			mut url,
			mut headers,
			payload,
		} = AdapterDispatcher::to_web_request_data(target, ServiceType::ChatStream, chat_req, options_set)?;

		if let Some(extra_headers) = options.and_then(|o| o.extra_headers.as_ref()) {
			headers.merge_with(extra_headers);
		}

		if let AuthData::RequestOverride {
			url: override_url,
			headers: override_headers,
		} = auth_data
		{
			url = override_url;
			headers = override_headers;
		};

		Ok(PreparedChatStreamRequest {
			model_iden: model,
			url,
			headers,
			payload,
		})
	}

	/// Creates embeddings for a single input string.
	///
	/// Accepts any type that implements `Into<ModelSpec>` for the model parameter.
	pub async fn embed(
		&self,
		model: impl Into<ModelSpec>,
		input: impl Into<String>,
		options: Option<&EmbedOptions>,
	) -> Result<EmbedResponse> {
		let embed_req = EmbedRequest::new(input);
		self.exec_embed(model, embed_req, options).await
	}

	/// Creates embeddings for multiple input strings.
	///
	/// Accepts any type that implements `Into<ModelSpec>` for the model parameter.
	pub async fn embed_batch(
		&self,
		model: impl Into<ModelSpec>,
		inputs: Vec<String>,
		options: Option<&EmbedOptions>,
	) -> Result<EmbedResponse> {
		let embed_req = EmbedRequest::new_batch(inputs);
		self.exec_embed(model, embed_req, options).await
	}

	/// Sends an embedding request and returns the response.
	///
	/// Accepts any type that implements `Into<ModelSpec>`:
	/// - `&str` or `String`: Model name with full inference
	/// - `ModelIden`: Explicit adapter, resolves auth/endpoint
	/// - `ServiceTarget`: Uses directly, bypasses model mapping and auth resolution
	pub async fn exec_embed(
		&self,
		model: impl Into<ModelSpec>,
		embed_req: EmbedRequest,
		options: Option<&EmbedOptions>,
	) -> Result<EmbedResponse> {
		let options_set = EmbedOptionsSet::new()
			.with_request_options(options)
			.with_client_options(self.config().embed_options());

		let target = self.config().resolve_model_spec(model.into()).await?;
		let model = target.model.clone();

		let WebRequestData { headers, payload, url } =
			AdapterDispatcher::to_embed_request_data(target, embed_req, options_set.clone())?;

		let web_res = self
			.web_client()
			.do_post(&url, &headers, &payload)
			.await
			.map_err(|webc_error| Error::WebModelCall {
				model_iden: model.clone(),
				webc_error,
			})?;

		let res = AdapterDispatcher::to_embed_response(model, web_res, options_set)?;

		Ok(res)
	}
}

#[cfg(test)]
mod prepare_chat_stream_tests {
	use super::*;
	use crate::Client;
	use crate::adapter::{AdapterKind, openai_resp_websocket_create_payload};
	use crate::chat::{ChatMessage, ChatOptions, ChatRequest};
	use crate::resolver::{AuthData, Endpoint};

	#[tokio::test]
	async fn prepare_chat_stream_request_http_and_websocket_payloads_are_equivalent() {
		let client = Client::builder()
			.with_adapter_kind(AdapterKind::OpenAIResp)
			.with_service_target_resolver_fn(|mut target: crate::ServiceTarget| {
				target.endpoint = Endpoint::from_owned("https://gateway.example/v1/".to_string());
				target.auth = AuthData::from_single("test-key");
				Ok(target)
			})
			.build();

		let chat_req = ChatRequest::new(vec![ChatMessage::user("hello")]).with_system("sys");
		let options = ChatOptions::default()
			.with_capture_usage(true)
			.with_capture_content(true)
			.with_temperature(0.0);

		let prepared = client
			.prepare_chat_stream_request(
				ModelIden::new(AdapterKind::OpenAIResp, "gpt-4.1-mini"),
				chat_req,
				Some(&options),
			)
			.await
			.expect("prepare");

		assert_eq!(prepared.url, "https://gateway.example/v1/responses");
		assert_eq!(prepared.payload["stream"], true);
		assert_eq!(prepared.payload["model"], "gpt-4.1-mini");
		assert_eq!(prepared.payload["instructions"], "sys");
		assert!(prepared.payload.get("type").is_none());

		let ws_payload = openai_resp_websocket_create_payload(prepared.payload.clone());
		assert_eq!(ws_payload["type"], "response.create");
		assert!(ws_payload.get("stream").is_none());
		assert!(ws_payload.get("background").is_none());
		// Remaining fields match the HTTP Responses body except stream/background and the added type.
		let mut http_without_stream = prepared.payload.as_object().cloned().unwrap();
		http_without_stream.remove("stream");
		http_without_stream.remove("background");
		let mut ws_without_type = ws_payload.as_object().cloned().unwrap();
		ws_without_type.remove("type");
		assert_eq!(http_without_stream, ws_without_type);

		// Sanity: Authorization header is present for the host transport to forward.
		let auth = prepared
			.headers
			.iter()
			.find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
			.map(|(_, v)| v.as_str());
		assert_eq!(auth, Some("Bearer test-key"));
	}
}
