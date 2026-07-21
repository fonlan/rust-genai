use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

/// Maximum number of payload bytes retained in one OpenAI Responses stream diagnostic.
pub const OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES: usize = 16 * 1024;

/// Classifies the terminal condition that produced an OpenAI Responses stream diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAIRespStreamDiagnosticKind {
	ProviderErrorEvent,
	ResponseFailed,
	InvalidJson,
	TransportError,
	UnexpectedEof,
}

/// Transport that supplied an OpenAI Responses stream event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAIRespStreamTransport {
	HttpSse,
	WebSocket,
}

/// Provider fields extracted from an OpenAI Responses error object when present.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAIRespProviderErrorDiagnostic {
	#[serde(skip_serializing_if = "Option::is_none")]
	pub code: Option<String>,
	#[serde(rename = "type", skip_serializing_if = "Option::is_none")]
	pub error_type: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub message: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub param: Option<String>,
}

/// Bounded, redacted representation of the failing provider frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpenAIRespStreamDiagnosticPayload {
	Json { value: Value },
	Utf8Excerpt { value: String },
}

/// A bounded diagnostic captured at the OpenAI Responses decode boundary.
///
/// This deliberately stores only the frame associated with a failure. It does not
/// retain successful deltas or reconstruct an SSE/WebSocket transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAIRespStreamDiagnostic {
	pub kind: OpenAIRespStreamDiagnosticKind,
	pub transport: OpenAIRespStreamTransport,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub event_type: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub previous_event_type: Option<String>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub previous_event_sequence: Option<u64>,
	pub provider_error: OpenAIRespProviderErrorDiagnostic,
	pub raw_payload_bytes: usize,
	pub raw_payload_sha256: String,
	pub payload_truncated: bool,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub payload: Option<OpenAIRespStreamDiagnosticPayload>,
	#[serde(skip_serializing_if = "Option::is_none")]
	pub transport_error: Option<String>,
}

/// Read-only handle for the most recent bounded stream failure diagnostic.
///
/// The decoder owns writes; callers may clone this handle and retrieve the
/// latest snapshot after a stream error without consuming the stream body twice.
#[derive(Clone, Default)]
pub struct OpenAIRespStreamDiagnostics {
	inner: Arc<Mutex<Option<OpenAIRespStreamDiagnostic>>>,
}

impl std::fmt::Debug for OpenAIRespStreamDiagnostics {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter.debug_struct("OpenAIRespStreamDiagnostics").finish_non_exhaustive()
	}
}

impl OpenAIRespStreamDiagnostics {
	/// Returns the most recent decoder diagnostic, if the stream produced one.
	pub fn latest(&self) -> Option<OpenAIRespStreamDiagnostic> {
		self.inner.lock().ok()?.clone()
	}

	pub(crate) fn record(&self, diagnostic: OpenAIRespStreamDiagnostic) {
		if let Ok(mut slot) = self.inner.lock() {
			*slot = Some(diagnostic);
		}
	}
}

pub(crate) fn diagnostic_payload_from_json(value: &Value) -> (OpenAIRespStreamDiagnosticPayload, bool) {
	let redacted = redact_json(value);
	let serialized = serde_json::to_string(&redacted).unwrap_or_else(|_| "null".to_string());
	if serialized.len() <= OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES {
		return (OpenAIRespStreamDiagnosticPayload::Json { value: redacted }, false);
	}

	let excerpt = truncate_utf8(&serialized, OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES / 2);
	(
		OpenAIRespStreamDiagnosticPayload::Json {
			value: Value::Object(Map::from_iter([
				("truncated".to_string(), Value::Bool(true)),
				("excerpt".to_string(), Value::String(excerpt)),
			])),
		},
		true,
	)
}

pub(crate) fn diagnostic_payload_from_utf8(text: &str) -> (OpenAIRespStreamDiagnosticPayload, bool) {
	let excerpt = truncate_utf8(text, OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES);
	let truncated = excerpt.len() < text.len();
	(
		OpenAIRespStreamDiagnosticPayload::Utf8Excerpt { value: excerpt },
		truncated,
	)
}

pub(crate) fn raw_payload_metadata(raw: &[u8]) -> (usize, String) {
	let digest = Sha256::digest(raw);
	(raw.len(), format!("{digest:x}"))
}

fn redact_json(value: &Value) -> Value {
	match value {
		Value::Array(values) => Value::Array(values.iter().map(redact_json).collect()),
		Value::Object(values) => Value::Object(
			values
				.iter()
				.map(|(key, value)| {
					let value = if is_sensitive_key(key) {
						Value::String("********".to_string())
					} else {
						redact_json(value)
					};
					(key.clone(), value)
				})
				.collect(),
		),
		other => other.clone(),
	}
}

fn is_sensitive_key(key: &str) -> bool {
	let normalized = key
		.chars()
		.filter(|character| character.is_ascii_alphanumeric())
		.collect::<String>()
		.to_ascii_lowercase();
	[
		"authorization",
		"apikey",
		"accesstoken",
		"refreshtoken",
		"token",
		"secret",
		"password",
		"cookie",
	]
	.iter()
	.any(|needle| normalized.contains(needle))
}

fn truncate_utf8(value: &str, max_bytes: usize) -> String {
	if value.len() <= max_bytes {
		return value.to_string();
	}

	let mut end = max_bytes;
	while !value.is_char_boundary(end) {
		end -= 1;
	}
	value[..end].to_string()
}

#[cfg(test)]
mod tests {
	use super::*;
	use serde_json::json;

	#[test]
	fn json_snapshot_redacts_credentials_and_uses_a_fixed_payload_limit() {
		let value = json!({
			"api_key": "super-secret",
			"nested": {"authorization": "Bearer secret"},
			"body": "x".repeat(OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES * 2),
		});

		let (payload, truncated) = diagnostic_payload_from_json(&value);

		assert!(truncated);
		assert_eq!(
			payload,
			OpenAIRespStreamDiagnosticPayload::Json {
				value: json!({"truncated": true, "excerpt": payload_excerpt(&payload)}),
			}
		);
		assert!(!payload_excerpt(&payload).contains("super-secret"));
	}

	#[test]
	fn raw_payload_metadata_includes_the_original_byte_count_and_sha256() {
		let (bytes, digest) = raw_payload_metadata(b"provider error");

		assert_eq!(bytes, 14);
		assert_eq!(
			digest,
			"c6e25da2a59cf5b3f1a40b68756b49b8fc3455a1ec155a6692691bf77f1c2a18"
		);
	}

	fn payload_excerpt(payload: &OpenAIRespStreamDiagnosticPayload) -> String {
		match payload {
			OpenAIRespStreamDiagnosticPayload::Json { value } => {
				value["excerpt"].as_str().unwrap_or_default().to_string()
			}
			OpenAIRespStreamDiagnosticPayload::Utf8Excerpt { value } => value.clone(),
		}
	}
}
