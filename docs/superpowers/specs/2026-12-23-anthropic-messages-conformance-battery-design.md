# Anthropic Messages Conformance Battery — Design

Date: 2026-12-23
Status: Approved (design)

## Goal

Make Switchboard's Anthropic Messages endpoint (`/v1/messages`) a first-class,
verified-compatible surface, and extend the Conformance Console so users can
verify parity between `/v1/chat/completions` (OpenAI) and `/v1/messages`
(Anthropic) for the same managed model and quant.

The work has three parts:

1. Fix/extend Anthropic Messages compatibility: tool-call history, thinking
   blocks (request, response, streaming), parallel tool use control, and
   Anthropic-shaped errors.
2. Add a Messages-specific conformance battery that exercises `/v1/messages`
   via the real handler.
3. Add an OpenAI ↔ Anthropic parity battery that runs equivalent requests
   through both real handlers and compares normalized outcomes.

## Decisions

- **Parity execution:** in-process handler calls. Build a tiny axum `Router`
  with the real `chat_completions` and `messages` handlers over the current
  `AppState` and call it with `tower::ServiceExt::oneshot`. No TCP/port is
  needed; route validation, sanitization, the tool-capability gate, and SSE
  framing are exercised. Managed models only.
- **Thinking scope:** accept request `thinking { type: enabled|disabled,
  budget_tokens? }`, map `enabled`/`disabled` to
  `chat_template_kwargs.enable_thinking` for managed backends, return
  `reasoning_content` as Anthropic `thinking` blocks (non-stream and
  `thinking_delta` stream, with signature fields), and accept `thinking` and
  `tool_use` blocks in assistant history. `budget_tokens` is accepted but not
  enforced.
- **Parity strictness:** normalized semantics. Both requests use temperature 0.
  Compare tool call names + canonical parsed JSON arguments, mapped
  `stop_reason`, thinking presence/non-empty (not thinking text), and
  whitespace-normalized text / reconstructed stream content. Ids and
  timestamps are ignored.
- **Architecture (Approach A):** keep `POST /v1/conformance/battery/{model_id}`
  unchanged; add `POST /v1/conformance/messages/{model_id}` and
  `POST /v1/conformance/parity/{model_id}`. Battery tab gets a suite selector.
  History records new kinds `messages` and `parity`. Compare tab is unchanged.

## Out of scope

- Compare tab changes.
- External/custom OpenAI-compatible targets for the new suites (managed models
  only).
- Enforcing `thinking.budget_tokens`.
- Generating real cryptographic thinking signatures (signature is empty when
  no backend signature exists).
- Publication/release process or docs unrelated to these surfaces.

## 1. Anthropic Messages compatibility

### Types (`src/types/anthropic.rs`)

Request additions:
- `MessagesRequest.thinking: Option<ThinkingConfig>` where `ThinkingConfig` is
  tagged by `type` (`enabled` with optional `budget_tokens: Option<u32>`,
  `disabled`).
- `disable_parallel_tool_use: Option<bool>` accepted on each `ToolChoice`
  variant (`auto`, `any`, `tool`), defaulting to `None`. Because `ToolChoice`
  is internally tagged by `type`, add the optional field to each variant so
  JSON like `{"type":"auto","disable_parallel_tool_use":true}` round-trips and
  `true` maps to OpenAI `parallel_tool_calls: false`.

History/block additions:
- `ContentBlock::ToolUse { id, name, input }` (assistant history).
- `ContentBlock::Thinking { thinking, signature: Option<String> }` (assistant
  history).
- `ToolResult.content` accepts either a string (`ToolResultContent::Text`) or an
  array of blocks (`ToolResultContent::Blocks`); text blocks are extracted and
  joined with newline for the OpenAI tool message, non-text blocks are ignored.
  Accept `is_error: Option<bool>` (default `None`) without changing OpenAI tool
  message semantics.
- Add `Image` handling remains unchanged (ignored in OpenAI conversion).

Response/stream additions:
- `ResponseBlock::Thinking { thinking, signature }`.
- `ContentDelta::ThinkingDelta { thinking }` and
  `ContentDelta::SignatureDelta { signature }`.
- Keep the existing `StreamEvent` variants and fields unchanged; no new
  message-level fields are required for this work.

Remove/supersede the unused `build_tool_use_blocks_from_deltas` helper if the
new streaming encoder makes it dead.

### Anthropic → OpenAI request conversion (`to_openai_request`)

- Assistant blocks: collect `Text` into content, `ToolUse` into OpenAI
  `tool_calls` (`{id, type:"function", function:{name, arguments:
  json_string(input)}}`), `Thinking` into `reasoning_content` (first/concatenated
  text). All in one assistant message.
- User blocks: `Text` → user content, `ToolResult` → OpenAI `role: tool` message
  with flattened content and `tool_call_id`, `Image` remains ignored. Preserve
  existing ordering behavior (tool messages emitted as encountered; text parts
  grouped into one user message).
- `thinking: enabled|disabled` → `chat_template_kwargs` object with
  `enable_thinking: true|false`. Do not overwrite unrelated existing keys (none
  in Anthropic request). `budget_tokens` ignored.
- `tool_choice.disable_parallel_tool_use == true` → OpenAI
  `parallel_tool_calls: Some(false)`. Add `parallel_tool_calls: Option<bool>` to
  `ChatCompletionRequest` (serialize when present) and forward it in the
  llama.cpp and vLLM request builders.
- Existing mapping for `max_tokens`, stop sequences, tools, tool choice, stream
  preserved.
- After conversion, the Messages handler applies `sanitize_chat_request`
  (matching the chat completions route) before backend invocation.

### OpenAI → Anthropic response conversion (`to_anthropic_response`)

- Build content blocks in order: thinking (if `reasoning_content` present and
  non-empty), text (if content present), tool_use blocks (from `tool_calls`,
  parsing JSON arguments; fallback `{}` on invalid JSON).
- Promotion dedup: `normalize_chat_response` promotes `reasoning_content` into
  `content` when content is empty. When `content` equals `reasoning_content`
  (promoted reasoning), emit the thinking block only and suppress the duplicate
  text block. When content differs or reasoning is absent, keep text as today.
- Thinking block carries `thinking` and `signature` (empty string when unknown).
- `stop_reason` mapping unchanged (`stop`→`end_turn`, `length`→`max_tokens`,
  `tool_calls`→`tool_use`). Usage mapping unchanged.

### Messages handler (`src/api/anthropic.rs`)

- Share the tool-capability gate with chat completions (move/export
  `check_tool_capability_gate` so both handlers call it). The Messages route
  must reject when tools are present and the model's probe verdict is Failed,
  same as chat completions.
- Errors: Messages route returns Anthropic error envelopes:
  `{"type":"error","error":{"type":"<kind>","message":"..."}}` where `<kind>`
  is mapped from `RuntimeError`:
  - `ModelNotFound` → HTTP 404, `not_found_error`
  - `InvalidRequest`/`ContextLengthExceeded` → 400, `invalid_request_error`
  - `BackendError`/`ProxyError`/`InternalError` → 502/500, `api_error`
  - `ModelBusy`/`ModelLoadingTimeout` → 503, `overloaded_error`
  - other mapping follows existing status codes; unknown → `api_error`.
  Streaming error frames already use the Anthropic error shape; keep that.
- Metrics, usage recording, guards, and headers stay as today.

### Streaming encoder (`src/types/anthropic_stream.rs`)

Replace the stateless `convert_chunk_to_anthropic_events` with a stateful
encoder driven by the Messages handler.

State:
- `started: bool`
- `next_block_index: usize`
- active text/thinking block (optional, with block index)
- per-tool-call map keyed by OpenAI tool-call `index`: Anthropic block index,
  id, name, buffered argument fragments, started flag
- latest usage (non-zero update), captured `stop_reason`, `finalized` guard

Behavior:
- Emit `message_start` lazily before the first content delta or at finish; never
  depend on a role-bearing chunk. Initial usage 0/0. Emit `ping` after
  `message_start` (existing behavior).
- Thinking: non-empty `delta.reasoning_content` opens a thinking block if none
  is open (`content_block_start {type:"thinking", thinking:"", signature:""}`)
  and emits `thinking_delta {thinking}`. Close a previous thinking/text block on
  type switch or at finish. If a non-empty signature is available, emit
  `signature_delta` before `content_block_stop` (no backend supplies one today).
- Promotion dedup: if a chunk's `delta.content` equals its
  `delta.reasoning_content` (normalization promotion), emit only the thinking
  delta, not a text delta.
- Text: non-empty `delta.content` (not promotion duplicate) opens a text block
  after closing a thinking block (`content_block_start {type:"text",
  text:""}`) and emits `text_delta`.
- Tool calls: buffer fragments per tool-call index until both id and name are
  known. On first startable fragment, assign the next Anthropic block index,
  emit `content_block_start {type:"tool_use", id, name, input:{}}`, then emit
  any buffered argument fragments as `input_json_delta {partial_json}`.
  Subsequent argument fragments emit `input_json_delta`. Parallel calls receive
  separate block indexes and are closed in ascending block-index order.
- Finish: record mapped `stop_reason` on `finish_reason`, close open blocks, but
  do not emit `message_delta`/`message_stop` yet. On stream end (`finish()`),
  emit `content_block_stop` for any still-open blocks, then `message_delta
  {delta:{stop_reason, stop_sequence:null}, usage}` using the latest usage
  (trailing usage-only chunks are captured), then `message_stop`. `finish()` is
  idempotent. If the stream ends without a finish reason, still finalize with
  `stop_reason: null` and latest usage.
- Stream error: emit Anthropic `event: error` frame and do not emit
  `message_stop`. The handler keeps the current error-frame shape.
- SSE framing unchanged: `event: {type}\ndata: {json}\n\n`; no `[DONE]`.
- Handler integration: wrap the backend chunk stream so each item drives the
  encoder and the encoder's pending events are yielded as SSE; call `finish()`
  when the backend stream ends cleanly.

### Backend forwarding

- Ensure both llama.cpp and vLLM request builders forward
  `chat_template_kwargs` and `parallel_tool_calls` when present. vLLM already
  forwards `chat_template_kwargs`; add `parallel_tool_calls` and add both to
  llama.cpp.

## 2. Conformance Messages battery

### Endpoint

`POST /v1/conformance/messages/{model_id}`

- Managed models only. If any `X-Conformance-Base-Url` / `-Api-Key` / `-Model`
  external target headers are present, return 400 `InvalidRequest` stating the
  Messages battery supports managed models only.
- Resolve managed model via the scheduler (request guard, `require_kind`,
  `ensure_loaded`) so it stays loaded for the run.
- Build the in-process router and run all Messages cases.
- Return `MessagesReport` and record history kind `messages`, summary
  `"{passed}/{len} pass"`, passed `overall_pass`.

### Cases (`MessagesCase`, snake_case)

Each case produces a verdict `{ case, pass, reason?, detail? }` where `detail`
is compact parsed evidence (status, blocks, SSE event types, usage, etc.).

1. `tool_use` — non-stream request with a weather tool and required tool choice.
   Expect HTTP 200, at least one `tool_use` block for the requested tool with
   valid JSON-object input, and `stop_reason == "tool_use"`.
2. `parallel_tool_uses` — request requiring two distinct tool calls (two cities).
   Expect ≥2 `tool_use` blocks with distinct tool-call inputs.
3. `tool_use_history` — multi-turn history with assistant `tool_use` and user
   `tool_result`; expect HTTP 200 and a final response with non-empty text.
   Verifies history conversion round-trips through `/v1/messages`.
4. `thinking_block` — request with `thinking: {type: "enabled"}`. Expect HTTP
   200 and a non-empty `thinking` block ordered before text/tool_use. Fail with
   a clear reason if the backend returned no reasoning.
5. `stream_text_deltas` — stream request without tools. Parse SSE events and
   expect ordered `message_start`, text `content_block_start`, one or more
   `text_delta` events, `content_block_stop`, `message_delta` with
   `stop_reason == "end_turn"`, `message_stop`; concatenated text non-empty.
6. `stream_tool_use` — stream request with tools. Expect `message_start`,
   `content_block_start` for a `tool_use` block with id/name, one or more
   `input_json_delta` fragments whose concatenation is valid JSON object,
   `content_block_stop`, `message_delta` with `tool_use`, `message_stop`.
7. `stream_thinking_deltas` — stream request with thinking enabled. Expect a
   thinking block start, one or more non-empty `thinking_delta` events, block
   stop, `message_delta`, `message_stop`.

Report shape:

```json
{
  "model": "model-a",
  "run_at": "1700000000",
  "cases": [
    { "case": "tool_use", "pass": true, "reason": null, "detail": { ... } }
  ],
  "overall_pass": true
}
```

## 3. OpenAI ↔ Anthropic parity battery

### Endpoint

`POST /v1/conformance/parity/{model_id}`

- Same managed-only, header-rejection, and scheduler resolution rules as the
  Messages battery.
- Runs each parity case by sending one equivalent request through
  `/v1/chat/completions` and one through `/v1/messages` in-process.
- Returns `ParityReport` and records history kind `parity`, summary
  `"{passed}/{len} pass"`, passed `overall_pass`.

### Normalization

`NormalizedOutcome`:
- `text: Option<String>` — trimmed, internal whitespace collapsed; `None` when
  empty/absent.
- `thinking_present: bool` — true when reasoning/thinking is present and
  non-empty (content text is not compared).
- `tool_calls: Vec<{ name: String, arguments: serde_json::Value }>` — parsed
  JSON, canonicalized (sorted keys via deterministic serialization); tool-call
  ids dropped; list sorted by `(name, canonical arguments)`.
- `stop_reason: Option<String>` — OpenAI `finish_reason` mapped through
  `map_finish_reason`; Anthropic `stop_reason` used directly.

OpenAI stream reconstruction:
- Parse `data:` frames until `[DONE]`; accumulate `choices[0].delta.content`,
  `delta.reasoning_content`, `delta.tool_calls` fragments by index
  (id/name/arguments), and `finish_reason`; ignore usage-only frames.

Anthropic stream reconstruction:
- Parse `event:` + `data:` frames; accumulate `message_start`, content blocks and
  deltas (`text_delta`, `input_json_delta`, `thinking_delta`), `message_delta`
  stop reason, `message_stop`. Verify block sequence and reconstruct the same
  normalized outcome.

Comparison:
- Both HTTP 200 and parseable; normalized outcomes equal on all fields.
- Fail reasons name the mismatched fields (e.g. `tool_calls`, `stop_reason`,
  `text`, `thinking_present`).

### Cases (`ParityCase`, snake_case)

1. `tool_use` — non-stream tool request; compare normalized outcomes.
2. `thinking` — non-stream request with thinking enabled; compare.
3. `stream_text` — stream text request; reconstruct both streams and compare.
4. `stream_tool_use` — stream tool request; reconstruct tool fragments and
   compare.
5. `stream_thinking` — stream request with thinking enabled; reconstruct
   thinking presence + outcome and compare.

Report shape:

```json
{
  "model": "model-a",
  "run_at": "1700000000",
  "cases": [
    {
      "case": "tool_use",
      "pass": true,
      "reason": null,
      "openai": { ... },
      "anthropic": { ... }
    }
  ],
  "overall_pass": true
}
```

Both suites use temperature 0 for deterministic requests.

## 4. Console UI

- Battery tab gains a **Suite** select:
  - `tool_battery` (default): existing tool-calling battery (`/battery/{model}`,
    kind `battery`)
  - `messages`: Messages battery (`/messages/{model}`, kind `messages`)
  - `parity`: OpenAI ↔ Anthropic parity (`/parity/{model}`, kind `parity`)
- For `messages` and `parity`, hide the custom-target widget, show a short
  "Managed models only" note, and send no target headers. Restore the widget
  when switching back to `tool_battery`.
- Renderers:
  - Existing tool battery rendering unchanged.
  - Messages report: summary badge, cases table (Case / Result / Detail), case
    reason, expandable raw detail.
  - Parity report: summary badge, cases table (Case / Result / Detail), and on
    failures expandable normalized OpenAI and Anthropic outcomes side-by-side.
- Recent runs on the Battery tab follow the selected suite's kind and refresh
  after each run.
- History tab: add `messages` and `parity` kind options; detail viewer renders
  the stored report JSON. Existing labels/table continue to work.

## 5. Docs / OpenAPI

- `docs/api/anthropic-api.md`: thinking request, thinking/tool_use history,
  tool_result content blocks and `is_error`, `disable_parallel_tool_use`,
  streaming thinking/tool events and signature fields, Anthropic error
  envelopes.
- `docs/CONFORMANCE-CONSOLE.md`: Messages battery and parity suites, endpoints,
  cases, managed-only restriction, history kinds, in-process execution note.
- `docs/COMPATIBILITY.md`: update Anthropic Messages support details.
- Register new handlers and schemas in `src/api/mod.rs` for OpenAPI/Swagger.

## 6. Tests

Unit:
- Anthropic conversion: thinking request mapping, `chat_template_kwargs`,
  `disable_parallel_tool_use` → `parallel_tool_calls`, assistant `tool_use` /
  `thinking` history → OpenAI messages, `tool_result` block-array flattening,
  non-stream thinking block output, promotion dedup (content == reasoning),
  empty signature shape.
- Streaming encoder: text sequence, thinking sequence + promotion dedup,
  single/parallel tool fragments with late id/name buffering, block closing,
  trailing usage-only chunk captured in deferred `message_delta`, missing
  finish reason, idempotent `finish()`, no events after error.
- Conformance: SSE parser helpers, normalized outcome canonicalization
  (whitespace, ids, sorted tool calls, JSON key order), mismatch reason
  reporting, Messages case evaluators and parity comparison logic.

Integration:
- Extend `FakeLlamaServer` with configurable response modes (reasoning + text,
  reasoning + tool call, parallel tool calls, split tool arguments, optional
  trailing usage-only chunk) while preserving the current default behavior
  relied on by existing tests.
- `/v1/messages`: non-stream tool call shape, multi-turn history conversion
  observed by the fake backend, thinking request mapping and response block,
  streaming text/tool/thinking event sequences, no `[DONE]`, Anthropic error
  envelope for unknown model/invalid request, tool-capability gate parity.
- Conformance endpoints: `/messages/{model}` report + history kind `messages`;
  `/parity/{model}` pass report + history kind `parity`; external target header
  rejection (400); case-level failure recorded with reason when backend lacks
  reasoning; history list includes new kinds; existing battery endpoint
  unchanged.
- llama.cpp/vLLM forwarding of `chat_template_kwargs` and
  `parallel_tool_calls`.

No browser tests (per repo instructions).

## 7. Error handling and side effects

- In-process parity/battery calls go through real handlers, so they update
  normal request metrics and token usage records; this is expected and
  documented. The conformance run itself also records its history row.
- Case-level failures (non-200, parse errors, missing blocks/thinking) become
  failed verdicts with reasons; they do not fail the conformance endpoint.
- Endpoint-level failures (unknown model, wrong model kind, external target
  header on new suites) return normal errors; history records an error row
  following existing `record_error` behavior where applicable.
- The scheduler guard is held during the run so the model is not unloaded
  between cases.

## 8. Verification

Completion requires:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
```
