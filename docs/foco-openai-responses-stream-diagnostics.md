# Foco OpenAI Responses stream diagnostics

Foco maintains this fork's OpenAI Responses decoder as the single place that
observes provider SSE events and host-managed WebSocket frames. The decoder now
offers a bounded, read-only diagnostic handle for failed stream conditions, and
classifies provider business failures separately from true parse failures.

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

## Error classification

| Condition | `Error` variant | Diagnostic kind | Notes |
| --- | --- | --- | --- |
| Top-level `type: "error"` | `Error::ProviderStream` | `provider_error_event` | Structured provider failure, not a parse error |
| `response.failed` | `Error::ProviderStream` | `response_failed` | Same structured fields as top-level error |
| Malformed JSON / event schema mismatch | `Error::StreamParse` | `invalid_json` | Display remains "Failed to parse stream data…" |
| Unknown but well-formed event type | `Ok(None)` | _(none)_ | Backward-compatible ignore |
| Transport failure recorded by host | host error | `transport_error` | Via `record_transport_error` |
| EOF before terminal event | `End` + diagnostic | `unexpected_eof` | Soft end with diagnostic |

`Error::ProviderStream` boxes a `ProviderStreamError` with `model_iden`,
`event_type`, `diagnostic_kind`, and provider `code` / `type` / `message` /
`param`. Its `Display` uses only a short, safe provider message (bounded, no
raw frame dump, no credentials).

## Provider error envelope normalization

The decoder keeps the full event `Value` and normalizes provider fields with a
fixed priority (shared by `type:error` and `response.failed`):

1. Nested `error` object fields (`code`, `type`, `message`, `param`)
2. Nested `error` string value → `message`
3. Nested `response.error` object / string (for `response.failed`)
4. Flat top-level `code` / `message` / `param` (Grok / compatibility layers)

For flat envelopes, the event discriminator `type` (for example `"error"`) is
**not** treated as the provider error type. Missing fields, unknown extras, and
non-object error values degrade safely without panicking. Full redacted payloads
remain only on the diagnostic handle.

Compatible shapes:

- OpenAI nested: `{"type":"error","error":{"code","type","message","param"}}`
- Grok flat: `{"type":"error","code","message","param"}`
- `response.failed.response.error` with the same nested object shape
- String error: `{"type":"error","error":"…"}`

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

HTTP SSE and host-managed WebSocket both feed the same decoder, so error
classification is transport-neutral; only the diagnostic `transport` field
differs.
