use crate::adapter::adapters::support::{StreamerCapturedData, StreamerOptions};
use crate::adapter::inter_stream::{InterStreamEnd, InterStreamEvent};
use crate::adapter::openai_resp::resp_types::RespResponse;
use crate::chat::{ChatOptionsSet, ChatStreamEvent, StopReason, StreamChunk, StreamEnd, ToolCall, ToolChunk};
use crate::stream_diagnostic::{diagnostic_payload_from_json, diagnostic_payload_from_utf8, raw_payload_metadata};
use crate::{
	Error, ModelIden, OpenAIRespProviderErrorDiagnostic, OpenAIRespStreamDiagnostic, OpenAIRespStreamDiagnosticKind,
	OpenAIRespStreamDiagnostics, OpenAIRespStreamTransport, Result,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use value_ext::JsonValueExt;

/// Transport-neutral OpenAI Responses stream event decoder.
///
/// Both SSE (`EventSourceStream` data lines) and WebSocket text frames feed the same JSON payloads
/// into this state machine. Transport open/close is handled by the caller.
#[derive(Debug)]
pub struct OpenAIRespEventDecoder {
	options: StreamerOptions,
	done: bool,
	captured_data: StreamerCapturedData,
	in_progress_tool_calls: BTreeMap<usize, ToolCall>,
	transport: OpenAIRespStreamTransport,
	diagnostics: OpenAIRespStreamDiagnostics,
	last_accepted_event_type: Option<String>,
	last_accepted_event_sequence: Option<u64>,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type")]
enum RespStreamEvent {
	#[serde(rename = "response.created")]
	ResponseCreated {
		#[serde(default)]
		_response: Value,
	},

	#[serde(rename = "response.output_item.added")]
	OutputItemAdded { output_index: usize, item: Value },

	#[serde(rename = "response.output_item.done")]
	OutputItemDone {
		#[serde(default)]
		_output_index: usize,
		item: Value,
	},

	#[serde(rename = "response.content_part.added")]
	ContentPartAdded {
		#[serde(default)]
		_output_index: usize,
		#[serde(default)]
		_content_index: usize,
		#[serde(default)]
		_part: Value,
	},

	#[serde(rename = "response.output_text.delta")]
	OutputTextDelta {
		#[serde(default)]
		_output_index: usize,
		#[serde(default)]
		_content_index: usize,
		delta: String,
	},

	#[serde(rename = "response.reasoning_text.delta")]
	ReasoningTextDelta {
		#[serde(default)]
		_output_index: usize,
		#[serde(default)]
		_content_index: usize,
		delta: String,
	},

	// Responses API emits distilled reasoning *summaries* under a
	// separate event family when the request opts into
	// `reasoning.summary = "detailed"`. These are not identical to
	// the raw reasoning-text stream; they're a provider-side summary
	// of the reasoning. Treat them the same way at the adapter layer
	// — append into `captured_data.reasoning_content` — so callers
	// get a single normalized stream regardless of which family the
	// provider chose to emit. Without this handler the summary
	// events fell through to `Unknown` and the reasoning_content
	// field came back empty despite a correct request.
	#[serde(rename = "response.reasoning_summary_text.delta")]
	ReasoningSummaryTextDelta {
		#[serde(default)]
		_output_index: usize,
		#[serde(default)]
		_summary_index: usize,
		delta: String,
	},

	#[serde(rename = "response.function_call_arguments.delta")]
	FunctionCallArgumentsDelta {
		#[serde(default)]
		output_index: usize,
		delta: String,
	},

	#[serde(rename = "response.completed")]
	ResponseCompleted { response: RespResponse },

	#[serde(rename = "response.failed")]
	ResponseFailed {
		/// Kept for schema validation; provider fields are read from the full event Value.
		#[serde(rename = "response")]
		_response: RespResponse,
	},

	#[serde(rename = "response.incomplete")]
	ResponseIncomplete { response: RespResponse },

	/// Top-level protocol / transport error events observed on the WebSocket API.
	#[serde(rename = "error")]
	Error {
		/// Kept for schema compatibility; provider fields are read from the full event Value.
		#[serde(default, rename = "error")]
		_error: Value,
	},

	#[serde(other)]
	Unknown,
}

impl RespStreamEvent {
	fn event_type(&self) -> &'static str {
		match self {
			Self::ResponseCreated { .. } => "response.created",
			Self::OutputItemAdded { .. } => "response.output_item.added",
			Self::OutputItemDone { .. } => "response.output_item.done",
			Self::ContentPartAdded { .. } => "response.content_part.added",
			Self::OutputTextDelta { .. } => "response.output_text.delta",
			Self::ReasoningTextDelta { .. } => "response.reasoning_text.delta",
			Self::ReasoningSummaryTextDelta { .. } => "response.reasoning_summary_text.delta",
			Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
			Self::ResponseCompleted { .. } => "response.completed",
			Self::ResponseFailed { .. } => "response.failed",
			Self::ResponseIncomplete { .. } => "response.incomplete",
			Self::Error { .. } => "error",
			Self::Unknown => "unknown",
		}
	}
}

impl OpenAIRespEventDecoder {
	pub(crate) fn new(model_iden: ModelIden, options_set: ChatOptionsSet<'_, '_>) -> Self {
		Self::new_with_transport(model_iden, options_set, OpenAIRespStreamTransport::HttpSse)
	}

	fn new_with_transport(
		model_iden: ModelIden,
		options_set: ChatOptionsSet<'_, '_>,
		transport: OpenAIRespStreamTransport,
	) -> Self {
		let diagnostics = options_set.openai_resp_stream_diagnostics().unwrap_or_default();
		Self {
			done: false,
			options: StreamerOptions::new(model_iden, options_set),
			captured_data: Default::default(),
			in_progress_tool_calls: BTreeMap::new(),
			transport,
			diagnostics,
			last_accepted_event_type: None,
			last_accepted_event_sequence: None,
		}
	}

	/// Construct a decoder from a concrete [`crate::chat::ChatOptions`] snapshot.
	///
	/// Intended for WebSocket transport in host applications (e.g. Foco) that prepare
	/// requests outside `exec_chat_stream` and still need the same Responses event mapping.
	pub fn from_chat_options(model_iden: ModelIden, options: &crate::chat::ChatOptions) -> Self {
		let options_set = ChatOptionsSet::default().with_chat_options(Some(options));
		Self::new_with_transport(model_iden, options_set, OpenAIRespStreamTransport::WebSocket)
	}

	pub fn is_done(&self) -> bool {
		self.done
	}

	pub fn model_iden(&self) -> &ModelIden {
		&self.options.model_iden
	}

	/// Returns a read-only handle for the latest bounded stream failure diagnostic.
	pub fn diagnostics(&self) -> OpenAIRespStreamDiagnostics {
		self.diagnostics.clone()
	}

	/// Records a transport error observed by a host-managed transport such as WebSocket.
	///
	/// This avoids duplicating Responses payload parsing outside the shared decoder.
	pub fn record_transport_error(&mut self, cause: impl Into<String>) {
		self.record_diagnostic(
			OpenAIRespStreamDiagnosticKind::TransportError,
			None,
			OpenAIRespProviderErrorDiagnostic::default(),
			None,
			Some(cause.into()),
		);
	}

	/// Decode one Responses JSON event object (SSE `data:` line or WebSocket text frame).
	///
	/// Returns `Ok(None)` when the event is informational, unknown, or not yet mapped to a
	/// stream event. Successfully decoded provider business failures (`type:error`,
	/// `response.failed`) return [`Error::ProviderStream`]. Truly unparseable payloads return
	/// [`Error::StreamParse`] and also record an `invalid_json` diagnostic.
	pub(crate) fn decode_json(&mut self, data: &str) -> Result<Option<InterStreamEvent>> {
		if self.done {
			return Ok(None);
		}

		// Keep the full event Value so provider error envelopes can be normalized from nested
		// `error`, `response.error`, string values, or flat top-level fields (Grok-style).
		let event_value: Value = match serde_json::from_str(data) {
			Ok(value) => value,
			Err(serde_error) => {
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::InvalidJson,
					None,
					OpenAIRespProviderErrorDiagnostic {
						message: Some(serde_error.to_string()),
						..Default::default()
					},
					Some(data.as_bytes()),
					None,
				);
				return Err(Error::StreamParse {
					model_iden: self.options.model_iden.clone(),
					serde_error,
				});
			}
		};

		let stream_event: RespStreamEvent = match serde_json::from_value(event_value.clone()) {
			Ok(stream_event) => stream_event,
			Err(serde_error) => {
				let event_type = event_value.get("type").and_then(Value::as_str).map(ToOwned::to_owned);
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::InvalidJson,
					event_type,
					OpenAIRespProviderErrorDiagnostic {
						message: Some(serde_error.to_string()),
						..Default::default()
					},
					Some(data.as_bytes()),
					None,
				);
				return Err(Error::StreamParse {
					model_iden: self.options.model_iden.clone(),
					serde_error,
				});
			}
		};

		let event_type = stream_event.event_type().to_string();
		let decoded = self.decode_event(stream_event, data, &event_type, &event_value);
		// Provider/business failures return Err and must not advance the accepted-event cursor.
		if decoded.is_ok() {
			self.last_accepted_event_sequence = Some(self.last_accepted_event_sequence.unwrap_or(0) + 1);
			self.last_accepted_event_type = Some(event_type);
		}
		decoded
	}

	/// Decode one Responses JSON event and map it to the public [`ChatStreamEvent`] surface.
	pub fn decode_json_to_chat_event(&mut self, data: &str) -> Result<Option<ChatStreamEvent>> {
		Ok(self.decode_json(data)?.map(inter_stream_event_to_chat))
	}

	/// Call when the transport ends without a terminal `response.completed` / `failed` / `incomplete`.
	pub(crate) fn finish_on_eof(&mut self) -> Option<InterStreamEvent> {
		if self.done {
			return None;
		}
		self.record_diagnostic(
			OpenAIRespStreamDiagnosticKind::UnexpectedEof,
			None,
			OpenAIRespProviderErrorDiagnostic::default(),
			None,
			Some("transport ended before an OpenAI Responses terminal event".to_string()),
		);
		self.done = true;
		let inter_stream_end = InterStreamEnd {
			captured_usage: self.captured_data.usage.take(),
			captured_stop_reason: self.captured_data.stop_reason.take().map(StopReason::from),
			captured_text_content: self.captured_data.content.take(),
			captured_reasoning_content: self.captured_data.reasoning_content.take(),
			captured_tool_calls: self.captured_data.tool_calls.take(),
			captured_thought_signatures: None,
			captured_response_id: None,
		};
		Some(InterStreamEvent::End(inter_stream_end))
	}

	/// EOF helper that returns the public stream event surface.
	pub fn finish_on_eof_to_chat_event(&mut self) -> Option<ChatStreamEvent> {
		self.finish_on_eof().map(inter_stream_event_to_chat)
	}

	fn decode_event(
		&mut self,
		stream_event: RespStreamEvent,
		raw_payload: &str,
		event_type: &str,
		event_value: &Value,
	) -> Result<Option<InterStreamEvent>> {
		match stream_event {
			RespStreamEvent::ResponseCreated { .. } => Ok(None),

			RespStreamEvent::OutputItemAdded { output_index, item } => {
				if item.x_get_str("type").ok() == Some("function_call") {
					let call_id = item.x_get_str("call_id").unwrap_or_default().to_string();
					let fn_name = item.x_get_str("name").unwrap_or_default().to_string();

					let tool_call = ToolCall {
						call_id,
						fn_name,
						fn_arguments: Value::String(String::new()),
						thought_signatures: None,
					};

					self.in_progress_tool_calls.insert(output_index, tool_call);
				}
				Ok(None)
			}

			RespStreamEvent::OutputItemDone { item, .. } => {
				// Capture encrypted reasoning blobs from `type: "reasoning"`
				// items as they finalise. Some backends (tasfn-class proxies)
				// don't include `response.output` in the terminal
				// `response.completed` event — they emit reasoning items only
				// via this stream of `output_item.done` events. Reading them
				// here keeps the prefix cache round-trip working regardless
				// of whether the backend echoes `output` at the end.
				if self.options.capture_reasoning_content
					&& item.x_get_str("type").ok() == Some("reasoning")
					&& let Ok(encrypted) = item.x_get_str("encrypted_content")
					&& !encrypted.is_empty()
				{
					self.captured_data
						.thought_signatures
						.get_or_insert_with(Vec::new)
						.push(encrypted.to_string());
				}
				Ok(None)
			}

			RespStreamEvent::ContentPartAdded { .. } => Ok(None),

			RespStreamEvent::OutputTextDelta { delta, .. } => {
				if self.options.capture_content {
					match self.captured_data.content {
						Some(ref mut c) => c.push_str(&delta),
						None => self.captured_data.content = Some(delta.clone()),
					}
				}
				Ok(Some(InterStreamEvent::Chunk(delta)))
			}

			RespStreamEvent::ReasoningTextDelta { delta, .. } => {
				if self.options.capture_reasoning_content {
					match self.captured_data.reasoning_content {
						Some(ref mut c) => c.push_str(&delta),
						None => self.captured_data.reasoning_content = Some(delta.clone()),
					}
				}
				Ok(Some(InterStreamEvent::ReasoningChunk(delta)))
			}

			RespStreamEvent::ReasoningSummaryTextDelta { delta, .. } => {
				if self.options.capture_reasoning_content {
					match self.captured_data.reasoning_content {
						Some(ref mut c) => c.push_str(&delta),
						None => self.captured_data.reasoning_content = Some(delta.clone()),
					}
				}
				Ok(Some(InterStreamEvent::ReasoningChunk(delta)))
			}

			RespStreamEvent::FunctionCallArgumentsDelta { output_index, delta } => {
				if let Some(tool_call) = self.in_progress_tool_calls.get_mut(&output_index) {
					if let Some(args) = tool_call.fn_arguments.as_str() {
						let new_args = format!("{}{}", args, delta);
						tool_call.fn_arguments = Value::String(new_args);
					}

					let tool_call_to_send = tool_call.clone();
					return Ok(Some(InterStreamEvent::ToolCallChunk(tool_call_to_send)));
				}
				Ok(None)
			}

			RespStreamEvent::ResponseCompleted { response } => {
				self.done = true;
				self.captured_data.stop_reason = Some(response.status.clone());

				if self.options.capture_usage {
					self.captured_data.usage = response.usage.map(Into::into);
				}

				let mut tool_calls = Vec::new();
				for (_, mut tc) in std::mem::take(&mut self.in_progress_tool_calls) {
					// Parse arguments if they are strings
					if let Some(args_str) = tc.fn_arguments.as_str()
						&& let Ok(args_val) = serde_json::from_str(args_str)
					{
						tc.fn_arguments = args_val;
					}
					tool_calls.push(tc);
				}

				// Fallback: if no tool calls were captured incrementally
				// (e.g., the server sent only response.completed without
				// preceding OutputItemAdded / FunctionCallArgumentsDelta
				// events), extract them from the response.output payload.
				if tool_calls.is_empty() {
					for item in &response.output {
						if item.x_get_str("type").ok() == Some("function_call") {
							let call_id = item.x_get_str("call_id").unwrap_or_default().to_string();
							let fn_name = item.x_get_str("name").unwrap_or_default().to_string();
							let args_str = item.x_get_str("arguments").unwrap_or_default();
							let fn_arguments: Value =
								serde_json::from_str(args_str).unwrap_or_else(|_| Value::String(args_str.to_string()));

							tool_calls.push(ToolCall {
								call_id,
								fn_name,
								fn_arguments,
								thought_signatures: None,
							});
						}
					}
				}

				if self.options.capture_tool_calls && !tool_calls.is_empty() {
					self.captured_data.tool_calls = Some(tool_calls.clone());
				}

				// Extract encrypted reasoning content from output items
				// (OpenAI equivalent of Gemini thought signatures).
				// Only used as a fallback — `output_item.done` is the
				// primary source. Some backends don't echo `output` in
				// `response.completed` (it comes back empty), but for
				// backends that do, this picks up anything missed.
				if self.options.capture_reasoning_content && self.captured_data.thought_signatures.is_none() {
					let mut thought_sigs: Vec<String> = Vec::new();
					for item in &response.output {
						if item.x_get_str("type").ok() == Some("reasoning")
							&& let Ok(encrypted) = item.x_get_str("encrypted_content")
						{
							thought_sigs.push(encrypted.to_string());
						}
					}
					if !thought_sigs.is_empty() {
						self.captured_data.thought_signatures = Some(thought_sigs);
					}
				}

				let inter_stream_end = InterStreamEnd {
					captured_usage: self.captured_data.usage.take(),
					captured_stop_reason: self.captured_data.stop_reason.take().map(StopReason::from),
					captured_text_content: self.captured_data.content.take(),
					captured_reasoning_content: self.captured_data.reasoning_content.take(),
					captured_tool_calls: self.captured_data.tool_calls.take(),
					captured_thought_signatures: self.captured_data.thought_signatures.take(),
					captured_response_id: Some(response.id),
				};

				Ok(Some(InterStreamEvent::End(inter_stream_end)))
			}

			RespStreamEvent::ResponseFailed { .. } => {
				self.done = true;
				let provider_error = extract_provider_error_from_event(event_value);
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::ResponseFailed,
					Some(event_type.to_string()),
					provider_error.clone(),
					Some(raw_payload.as_bytes()),
					None,
				);
				Err(provider_stream_error(
					self.options.model_iden.clone(),
					event_type,
					OpenAIRespStreamDiagnosticKind::ResponseFailed,
					provider_error,
					"OpenAI Response Failed",
				))
			}

			RespStreamEvent::ResponseIncomplete { response } => {
				self.done = true;
				self.captured_data.stop_reason = Some(response.status.clone());
				// For incomplete, we might still want to return what we have?
				// But for now, let's treat it as a successful end but with whatever we captured.
				let resp_id = response.id.clone();
				let inter_stream_end = InterStreamEnd {
					captured_usage: response.usage.map(Into::into),
					captured_stop_reason: self.captured_data.stop_reason.take().map(StopReason::from),
					captured_text_content: self.captured_data.content.take(),
					captured_reasoning_content: self.captured_data.reasoning_content.take(),
					captured_tool_calls: self.captured_data.tool_calls.take(),
					captured_thought_signatures: None,
					captured_response_id: Some(resp_id),
				};

				Ok(Some(InterStreamEvent::End(inter_stream_end)))
			}

			RespStreamEvent::Error { .. } => {
				self.done = true;
				let provider_error = extract_provider_error_from_event(event_value);
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
					Some(event_type.to_string()),
					provider_error.clone(),
					Some(raw_payload.as_bytes()),
					None,
				);
				Err(provider_stream_error(
					self.options.model_iden.clone(),
					event_type,
					OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
					provider_error,
					"OpenAI Responses stream error",
				))
			}

			RespStreamEvent::Unknown => Ok(None),
		}
	}

	fn record_diagnostic(
		&self,
		kind: OpenAIRespStreamDiagnosticKind,
		event_type: Option<String>,
		provider_error: OpenAIRespProviderErrorDiagnostic,
		raw_payload: Option<&[u8]>,
		transport_error: Option<String>,
	) {
		let raw_payload = raw_payload.unwrap_or_default();
		let (raw_payload_bytes, raw_payload_sha256) = raw_payload_metadata(raw_payload);
		let (payload, payload_truncated) = if raw_payload.is_empty() {
			(None, false)
		} else if let Ok(value) = serde_json::from_slice::<Value>(raw_payload) {
			let (payload, truncated) = diagnostic_payload_from_json(&value);
			(Some(payload), truncated)
		} else if let Ok(text) = std::str::from_utf8(raw_payload) {
			let (payload, truncated) = diagnostic_payload_from_utf8(text);
			(Some(payload), truncated)
		} else {
			(None, !raw_payload.is_empty())
		};

		self.diagnostics.record(OpenAIRespStreamDiagnostic {
			kind,
			transport: self.transport,
			event_type,
			previous_event_type: self.last_accepted_event_type.clone(),
			previous_event_sequence: self.last_accepted_event_sequence,
			provider_error,
			raw_payload_bytes,
			raw_payload_sha256,
			payload_truncated,
			payload,
			transport_error,
		});
	}
}

fn provider_error_field(value: &Value, name: &str) -> Option<String> {
	value.get(name).and_then(|field| match field {
		Value::String(value) => Some(value.clone()),
		Value::Number(value) => Some(value.to_string()),
		Value::Bool(value) => Some(value.to_string()),
		_ => None,
	})
}

fn provider_error_fields_from_object(value: &Value) -> OpenAIRespProviderErrorDiagnostic {
	OpenAIRespProviderErrorDiagnostic {
		code: provider_error_field(value, "code"),
		error_type: provider_error_field(value, "type"),
		message: provider_error_field(value, "message").or_else(|| value.as_str().map(ToOwned::to_owned)),
		param: provider_error_field(value, "param"),
	}
}

fn provider_error_fields_from_value(value: &Value) -> Option<OpenAIRespProviderErrorDiagnostic> {
	match value {
		Value::Object(_) => Some(provider_error_fields_from_object(value)),
		Value::String(message) => Some(OpenAIRespProviderErrorDiagnostic {
			message: Some(message.clone()),
			..Default::default()
		}),
		Value::Null => None,
		other => {
			// Numbers/bools/arrays are unexpected but must not panic; surface a short message.
			Some(OpenAIRespProviderErrorDiagnostic {
				message: Some(other.to_string()),
				..Default::default()
			})
		}
	}
}

/// Normalize provider error fields from a full Responses stream event Value.
///
/// Priority:
/// 1. Nested `error` object / string
/// 2. Nested `response.error` object / string (`response.failed`)
/// 3. Flat top-level `code` / `message` / `param` (Grok-style); top-level `type` is the event
///    discriminator and is not treated as the provider error type
fn extract_provider_error_from_event(event: &Value) -> OpenAIRespProviderErrorDiagnostic {
	if let Some(nested) = event.get("error")
		&& let Some(diagnostic) = provider_error_fields_from_value(nested)
		&& diagnostic_has_fields(&diagnostic)
	{
		return diagnostic;
	}

	if let Some(response_error) = event.pointer("/response/error")
		&& let Some(diagnostic) = provider_error_fields_from_value(response_error)
		&& diagnostic_has_fields(&diagnostic)
	{
		return diagnostic;
	}

	// Flat envelope: keep capacity / rate-limit text from top-level fields.
	let flat = OpenAIRespProviderErrorDiagnostic {
		code: provider_error_field(event, "code"),
		// Do not map event discriminator `type` (e.g. "error") to provider error_type.
		error_type: provider_error_field(event, "error_type"),
		message: provider_error_field(event, "message"),
		param: provider_error_field(event, "param"),
	};
	if diagnostic_has_fields(&flat) {
		return flat;
	}

	OpenAIRespProviderErrorDiagnostic::default()
}

fn diagnostic_has_fields(diagnostic: &OpenAIRespProviderErrorDiagnostic) -> bool {
	diagnostic.code.is_some()
		|| diagnostic.error_type.is_some()
		|| diagnostic.message.as_ref().is_some_and(|message| !message.trim().is_empty())
		|| diagnostic.param.is_some()
}

fn provider_stream_display_message(provider_error: &OpenAIRespProviderErrorDiagnostic, fallback: &str) -> String {
	const MAX_CHARS: usize = 512;
	let raw = provider_error
		.message
		.as_deref()
		.map(str::trim)
		.filter(|message| !message.is_empty())
		.unwrap_or(fallback);
	if raw.chars().count() <= MAX_CHARS {
		return raw.to_string();
	}
	let truncated: String = raw.chars().take(MAX_CHARS).collect();
	format!("{truncated}…")
}

fn provider_stream_error(
	model_iden: ModelIden,
	event_type: &str,
	diagnostic_kind: OpenAIRespStreamDiagnosticKind,
	provider_error: OpenAIRespProviderErrorDiagnostic,
	fallback_message: &str,
) -> Error {
	let message = provider_stream_display_message(&provider_error, fallback_message);
	crate::ProviderStreamError {
		model_iden,
		event_type: event_type.to_string(),
		diagnostic_kind,
		code: provider_error.code,
		error_type: provider_error.error_type,
		message,
		param: provider_error.param,
	}
	.into_error()
}

pub(crate) fn inter_stream_event_to_chat(event: InterStreamEvent) -> ChatStreamEvent {
	match event {
		InterStreamEvent::Start => ChatStreamEvent::Start,
		InterStreamEvent::Chunk(content) => ChatStreamEvent::Chunk(StreamChunk { content }),
		InterStreamEvent::ReasoningChunk(content) => ChatStreamEvent::ReasoningChunk(StreamChunk { content }),
		InterStreamEvent::ThoughtSignatureChunk(content) => {
			ChatStreamEvent::ThoughtSignatureChunk(StreamChunk { content })
		}
		InterStreamEvent::ToolCallChunk(tool_call) => ChatStreamEvent::ToolCallChunk(ToolChunk { tool_call }),
		InterStreamEvent::End(inter_end) => ChatStreamEvent::End(StreamEnd::from(inter_end)),
	}
}

/// Build the WebSocket client event envelope for `response.create`.
///
/// Starts from the HTTP Responses body produced by the OpenAI Responses adapter and:
/// - removes `stream` and `background` (WebSocket mode streams by default; background is HTTP-only)
/// - wraps remaining fields under `{ "type": "response.create", ... }`
pub fn openai_resp_websocket_create_payload(http_payload: Value) -> Value {
	let mut create = match http_payload {
		Value::Object(map) => map,
		other => {
			let mut map = serde_json::Map::new();
			map.insert("payload".to_string(), other);
			map
		}
	};
	create.remove("stream");
	create.remove("background");
	create.insert("type".to_string(), Value::String("response.create".to_string()));
	Value::Object(create)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::OpenAIRespStreamDiagnosticPayload;
	use crate::adapter::AdapterKind;
	use crate::chat::ChatOptions;
	use serde_json::json;

	fn decoder() -> OpenAIRespEventDecoder {
		let model = ModelIden::new(AdapterKind::OpenAIResp, "gpt-4.1-mini");
		let options = ChatOptions::default()
			.with_capture_usage(true)
			.with_capture_content(true)
			.with_capture_tool_calls(true);
		OpenAIRespEventDecoder::from_chat_options(model, &options)
	}

	fn http_sse_decoder() -> OpenAIRespEventDecoder {
		let model = ModelIden::new(AdapterKind::OpenAIResp, "gpt-4.1-mini");
		let options = ChatOptions::default();
		OpenAIRespEventDecoder::new(model, ChatOptionsSet::default().with_chat_options(Some(&options)))
	}

	fn assert_provider_stream(
		error: Error,
		event_type: &str,
		diagnostic_kind: OpenAIRespStreamDiagnosticKind,
		code: Option<&str>,
		error_type: Option<&str>,
		message: &str,
		param: Option<&str>,
	) {
		match error {
			Error::ProviderStream(inner) => {
				assert_eq!(inner.event_type, event_type);
				assert_eq!(inner.diagnostic_kind, diagnostic_kind);
				assert_eq!(inner.code.as_deref(), code);
				assert_eq!(inner.error_type.as_deref(), error_type);
				assert_eq!(inner.message, message);
				assert_eq!(inner.param.as_deref(), param);
			}
			other => panic!("expected ProviderStream, got {other:?}"),
		}
	}

	#[test]
	fn websocket_create_payload_strips_stream_and_background() {
		let http = json!({
			"model": "gpt-4.1-mini",
			"input": [{"role": "user", "content": "hi"}],
			"stream": true,
			"background": false,
			"store": false,
		});
		let ws = openai_resp_websocket_create_payload(http);
		assert_eq!(ws["type"], "response.create");
		assert_eq!(ws["model"], "gpt-4.1-mini");
		assert_eq!(ws["store"], false);
		assert!(ws.get("stream").is_none());
		assert!(ws.get("background").is_none());
	}

	#[test]
	fn decoder_maps_output_text_and_completed() {
		let mut decoder = decoder();
		let chunk = decoder
			.decode_json_to_chat_event(r#"{"type":"response.output_text.delta","delta":"Hello"}"#)
			.unwrap();
		match chunk {
			Some(ChatStreamEvent::Chunk(c)) => assert_eq!(c.content, "Hello"),
			other => panic!("expected chunk, got {other:?}"),
		}

		let end = decoder
				.decode_json_to_chat_event(
					r#"{"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt-4.1-mini","output":[],"usage":null}}"#,
				)
				.unwrap();
		match end {
			Some(ChatStreamEvent::End(stream_end)) => {
				assert_eq!(stream_end.captured_response_id.as_deref(), Some("resp_1"));
				assert_eq!(stream_end.captured_first_text(), Some("Hello"));
			}
			other => panic!("expected end, got {other:?}"),
		}
		assert!(decoder.is_done());
	}

	#[test]
	fn decoder_maps_openai_nested_server_error_to_provider_stream() {
		let mut decoder = decoder();
		let err = decoder
				.decode_json_to_chat_event(
					r#"{"type":"error","error":{"code":"server_error","type":"server_error","message":"The server had an error","param":null}}"#,
				)
				.expect_err("nested provider error must not look like a parse failure");
		let display = err.to_string();
		assert!(!display.contains("Failed to parse stream data"));
		assert!(display.contains("The server had an error"));

		assert_provider_stream(
			err,
			"error",
			OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
			Some("server_error"),
			Some("server_error"),
			"The server had an error",
			None,
		);
		assert!(decoder.is_done());
		let diagnostic = decoder.diagnostics().latest().expect("diagnostic");
		assert_eq!(diagnostic.kind, OpenAIRespStreamDiagnosticKind::ProviderErrorEvent);
		assert_eq!(
			diagnostic.provider_error.message.as_deref(),
			Some("The server had an error")
		);
		assert_eq!(diagnostic.provider_error.code.as_deref(), Some("server_error"));
	}

	#[test]
	fn decoder_maps_grok_flat_capacity_error_to_provider_stream() {
		let mut decoder = decoder();
		let capacity_message = "The engine is currently overloaded, please try again later (capacity)";
		let payload =
			format!(r#"{{"type":"error","code":"capacity_exceeded","message":"{capacity_message}","param":"model"}}"#);
		let err = decoder
			.decode_json_to_chat_event(&payload)
			.expect_err("flat provider error must surface capacity text");

		assert_provider_stream(
			err,
			"error",
			OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
			Some("capacity_exceeded"),
			None,
			capacity_message,
			Some("model"),
		);
		let diagnostic = decoder.diagnostics().latest().expect("diagnostic");
		assert_eq!(diagnostic.provider_error.code.as_deref(), Some("capacity_exceeded"));
		assert_eq!(diagnostic.provider_error.message.as_deref(), Some(capacity_message));
		// Event discriminator must not be mistaken for provider error type.
		assert_eq!(diagnostic.provider_error.error_type, None);
	}

	#[test]
	fn decoder_maps_string_error_to_provider_stream() {
		let mut decoder = decoder();
		let err = decoder
			.decode_json_to_chat_event(r#"{"type":"error","error":"plain string failure"}"#)
			.expect_err("string error envelope");

		assert_provider_stream(
			err,
			"error",
			OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
			None,
			None,
			"plain string failure",
			None,
		);
	}

	#[test]
	fn decoder_captures_response_failed_with_provider_fields_and_previous_event() {
		let mut decoder = decoder();
		decoder
			.decode_json_to_chat_event(r#"{"type":"response.created","response":{}}"#)
			.expect("created event should be accepted");

		let error = decoder.decode_json_to_chat_event(
				r#"{"type":"response.failed","response":{"id":"resp_1","status":"failed","model":"gpt-4.1-mini","error":{"code":"rate_limit","type":"rate_limit_error","message":"retry later","param":"model"}}}"#,
			);

		let err = error.expect_err("response.failed is a provider stream error");
		assert_provider_stream(
			err,
			"response.failed",
			OpenAIRespStreamDiagnosticKind::ResponseFailed,
			Some("rate_limit"),
			Some("rate_limit_error"),
			"retry later",
			Some("model"),
		);
		assert_eq!(
			decoder.diagnostics().latest(),
			Some(OpenAIRespStreamDiagnostic {
				kind: OpenAIRespStreamDiagnosticKind::ResponseFailed,
				transport: OpenAIRespStreamTransport::WebSocket,
				event_type: Some("response.failed".to_string()),
				previous_event_type: Some("response.created".to_string()),
				previous_event_sequence: Some(1),
				provider_error: OpenAIRespProviderErrorDiagnostic {
					code: Some("rate_limit".to_string()),
					error_type: Some("rate_limit_error".to_string()),
					message: Some("retry later".to_string()),
					param: Some("model".to_string()),
				},
				raw_payload_bytes: 190,
				raw_payload_sha256: "ace5a5f7fc28f431fdc2bb026d43dc43bce670fc1a6b1995601aa49c20d9ad18".to_string(),
				payload_truncated: false,
				payload: Some(OpenAIRespStreamDiagnosticPayload::Json {
					value: json!({
						"response": {
							"error": {
								"code": "rate_limit",
								"message": "retry later",
								"param": "model",
								"type": "rate_limit_error"
							},
							"id": "resp_1",
							"model": "gpt-4.1-mini",
							"status": "failed"
						},
						"type": "response.failed"
					}),
				}),
				transport_error: None,
			})
		);
	}

	#[test]
	fn decoder_returns_stream_parse_for_malformed_json_with_invalid_json_diagnostic() {
		let mut decoder = decoder();
		let payload = "{not-json";

		let error = decoder
			.decode_json_to_chat_event(payload)
			.expect_err("malformed JSON must surface as StreamParse");

		assert!(matches!(error, Error::StreamParse { .. }));
		assert!(error.to_string().contains("Failed to parse stream data"));
		let diagnostic = decoder.diagnostics().latest().expect("diagnostic");
		assert_eq!(diagnostic.kind, OpenAIRespStreamDiagnosticKind::InvalidJson);
		assert_eq!(diagnostic.transport, OpenAIRespStreamTransport::WebSocket);
		assert_eq!(diagnostic.raw_payload_bytes, payload.len());
		assert!(matches!(
			diagnostic.payload,
			Some(OpenAIRespStreamDiagnosticPayload::Utf8Excerpt { value }) if value == payload
		));
	}

	#[test]
	fn decoder_ignores_unknown_but_well_formed_events() {
		let mut decoder = decoder();
		let event = decoder
			.decode_json_to_chat_event(r#"{"type":"response.custom_future_event","foo":1}"#)
			.expect("unknown complete events stay backward compatible");
		assert!(event.is_none());
		assert!(decoder.diagnostics().latest().is_none());
		assert!(!decoder.is_done());
	}

	#[test]
	fn http_sse_and_websocket_decoders_share_provider_error_classification() {
		let payload = r#"{"type":"error","error":{"code":"server_error","type":"server_error","message":"boom"}}"#;

		let mut ws = decoder();
		let mut http = http_sse_decoder();
		let ws_err = ws.decode_json_to_chat_event(payload).expect_err("ws");
		let http_err = http.decode_json_to_chat_event(payload).expect_err("http");

		assert_provider_stream(
			ws_err,
			"error",
			OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
			Some("server_error"),
			Some("server_error"),
			"boom",
			None,
		);
		assert_provider_stream(
			http_err,
			"error",
			OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
			Some("server_error"),
			Some("server_error"),
			"boom",
			None,
		);
		assert_eq!(
			ws.diagnostics().latest().map(|d| d.kind),
			Some(OpenAIRespStreamDiagnosticKind::ProviderErrorEvent)
		);
		assert_eq!(
			http.diagnostics().latest().map(|d| d.kind),
			Some(OpenAIRespStreamDiagnosticKind::ProviderErrorEvent)
		);
		assert_eq!(
			ws.diagnostics().latest().map(|d| d.transport),
			Some(OpenAIRespStreamTransport::WebSocket)
		);
		assert_eq!(
			http.diagnostics().latest().map(|d| d.transport),
			Some(OpenAIRespStreamTransport::HttpSse)
		);
	}

	#[test]
	fn decoder_records_unexpected_eof_after_a_non_terminal_event() {
		let mut decoder = decoder();
		decoder
			.decode_json_to_chat_event(r#"{"type":"response.created","response":{}}"#)
			.expect("created event should be accepted");

		let end = decoder.finish_on_eof_to_chat_event();

		assert!(matches!(end, Some(ChatStreamEvent::End(_))));
		let diagnostic = decoder.diagnostics().latest().expect("diagnostic");
		assert_eq!(diagnostic.kind, OpenAIRespStreamDiagnosticKind::UnexpectedEof);
		assert_eq!(diagnostic.previous_event_type.as_deref(), Some("response.created"));
	}

	#[test]
	fn extract_provider_error_prefers_nested_object_over_flat_fields() {
		let event = json!({
			"type": "error",
			"code": "flat_code",
			"message": "flat message",
			"error": {
				"code": "nested_code",
				"type": "nested_type",
				"message": "nested message",
				"param": "nested_param"
			}
		});
		let diagnostic = extract_provider_error_from_event(&event);
		assert_eq!(diagnostic.code.as_deref(), Some("nested_code"));
		assert_eq!(diagnostic.error_type.as_deref(), Some("nested_type"));
		assert_eq!(diagnostic.message.as_deref(), Some("nested message"));
		assert_eq!(diagnostic.param.as_deref(), Some("nested_param"));
	}

	#[test]
	fn provider_stream_display_omits_raw_payload_and_stays_short() {
		let long = "x".repeat(600);
		let diagnostic = OpenAIRespProviderErrorDiagnostic {
			message: Some(long.clone()),
			..Default::default()
		};
		let message = provider_stream_display_message(&diagnostic, "fallback");
		assert!(message.chars().count() <= 513);
		assert!(message.ends_with('…'));
		assert!(!message.contains("api_key"));
	}
}
