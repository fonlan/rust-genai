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
	ResponseFailed { response: RespResponse },

	#[serde(rename = "response.incomplete")]
	ResponseIncomplete { response: RespResponse },

	/// Top-level protocol / transport error events observed on the WebSocket API.
	#[serde(rename = "error")]
	Error {
		#[serde(default)]
		error: Value,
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
	/// Returns `Ok(None)` when the event is informational or not yet mapped to a stream event.
	pub(crate) fn decode_json(&mut self, data: &str) -> Result<Option<InterStreamEvent>> {
		if self.done {
			return Ok(None);
		}

		let stream_event: RespStreamEvent = match serde_json::from_str(data) {
			Ok(stream_event) => stream_event,
			Err(serde_error) => {
				let event_type = serde_json::from_str::<Value>(data)
					.ok()
					.and_then(|value| value.get("type").and_then(Value::as_str).map(ToOwned::to_owned));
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
				return Ok(None);
			}
		};

		let event_type = stream_event.event_type().to_string();
		let decoded = self.decode_event(stream_event, data, &event_type);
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

			RespStreamEvent::ResponseFailed { response } => {
				self.done = true;
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::ResponseFailed,
					Some(event_type.to_string()),
					provider_error_diagnostic(response.error.as_ref()),
					Some(raw_payload.as_bytes()),
					None,
				);
				let error_msg = response
					.error
					.as_ref()
					.and_then(|e| e.x_get_str("message").ok())
					.unwrap_or("OpenAI Response Failed");

				Err(Error::StreamParse {
					model_iden: self.options.model_iden.clone(),
					serde_error: serde::de::Error::custom(error_msg),
				})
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

			RespStreamEvent::Error { error } => {
				self.done = true;
				self.record_diagnostic(
					OpenAIRespStreamDiagnosticKind::ProviderErrorEvent,
					Some(event_type.to_string()),
					provider_error_diagnostic(Some(&error)),
					Some(raw_payload.as_bytes()),
					None,
				);
				let error_msg = error
					.x_get_str("message")
					.ok()
					.or_else(|| error.as_str())
					.unwrap_or("OpenAI Responses stream error");
				Err(Error::StreamParse {
					model_iden: self.options.model_iden.clone(),
					serde_error: serde::de::Error::custom(error_msg),
				})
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
			(None, raw_payload.len() > 0)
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

fn provider_error_diagnostic(error: Option<&Value>) -> OpenAIRespProviderErrorDiagnostic {
	let Some(error) = error else {
		return OpenAIRespProviderErrorDiagnostic::default();
	};

	let field = |name: &str| {
		error.get(name).and_then(|value| match value {
			Value::String(value) => Some(value.clone()),
			Value::Number(value) => Some(value.to_string()),
			Value::Bool(value) => Some(value.to_string()),
			_ => None,
		})
	};

	OpenAIRespProviderErrorDiagnostic {
		code: field("code"),
		error_type: field("type"),
		message: field("message").or_else(|| error.as_str().map(ToOwned::to_owned)),
		param: field("param"),
	}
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
	fn decoder_maps_top_level_error() {
		let mut decoder = decoder();
		let err = decoder.decode_json_to_chat_event(r#"{"type":"error","error":{"message":"nope"}}"#);
		assert!(err.is_err());
		assert!(decoder.is_done());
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

		assert!(error.is_err());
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
	fn decoder_captures_invalid_json_without_logging_the_payload() {
		let mut decoder = decoder();
		let payload = "{not-json";

		let event = decoder
			.decode_json_to_chat_event(payload)
			.expect("invalid events retain the existing skip behavior");

		assert!(event.is_none());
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
}
