# Foco OpenAI Responses stream diagnostics

Foco maintains this fork's OpenAI Responses decoder as the single place that
observes provider SSE events and host-managed WebSocket frames. The decoder now
offers a bounded, read-only diagnostic handle for failed stream conditions.

## Boundary and compatibility

- Existing `Client::exec_chat_stream*` entry points retain their return types
  and request/response observer behavior.
- `Client::exec_chat_stream_observed_with_response_and_diagnostics` is opt-in
  and returns `ChatStreamResponseWithDiagnostics`, whose ordinary response is
  unchanged and whose diagnostics handle can be queried after a stream error.
- `OpenAIRespEventDecoder::diagnostics` exposes the same handle to host-managed
  WebSocket transports. Hosts should call `record_transport_error` for socket
  failures they observe before returning their own transport error.
- The decoder records only the most recent failing frame. It never retains
  successful deltas or replays a complete SSE/WebSocket transcript.

## Diagnostic content

`OpenAIRespStreamDiagnostic` is serde-serializable and classifies
`provider_error_event`, `response_failed`, `invalid_json`, `transport_error`,
and `unexpected_eof`. It contains the source transport, failed event type,
previous accepted event type and sequence, and available OpenAI error fields
(`code`, `type`, `message`, `param`).

Each payload snapshot is capped at
`OPENAI_RESP_STREAM_DIAGNOSTIC_PAYLOAD_LIMIT_BYTES` (16 KiB). The diagnostic
always retains original byte length, SHA-256, and truncation status. JSON is
recursively redacted for common credential fields before storage; malformed
JSON uses a bounded UTF-8 excerpt. Non-UTF-8 transport data records metadata
without exposing its bytes.

This facility is diagnostic-only. It does not change provider error mapping,
retry behavior, request count, stream event mapping, or response-head
observers.
