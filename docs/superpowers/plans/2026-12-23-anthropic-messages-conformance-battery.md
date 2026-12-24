# Anthropic Messages Conformance Battery Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add verified Anthropic Messages API compatibility and Conformance Console Messages/parity batteries.

**Architecture:** Extend Anthropic types/conversions and add a stateful SSE encoder used by `/v1/messages`; add in-process axum handler runners for a Messages-specific battery and an OpenAI↔Anthropic normalized parity battery; expose both as managed-only conformance endpoints and Console suites.

**Tech Stack:** Rust 2024, axum 0.8, tower 0.5 `ServiceExt::oneshot`, serde, utoipa, SQLite conformance history, vanilla JS Console.

**Spec:** `docs/superpowers/specs/2026-12-23-anthropic-messages-conformance-battery-design.md`

## Global Constraints

- Completion gate: `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`.
- No browser tests.
- Context Harbor project: `GGUF-Switchboard`; review memory at end.
- Existing `POST /v1/conformance/battery/{model_id}` and Compare tab behavior unchanged.
- New conformance suites are managed-model only (reject `X-Conformance-*` target headers with 400).
- Messages request/response compatibility: thinking request/response/history, `tool_use` history, `tool_result` blocks, `disable_parallel_tool_use`, Anthropic error envelopes, streaming tool/thinking deltas.
- Parity comparison: temperature 0; compare whitespace-normalized text, thinking presence/non-empty (not text), sorted canonical parsed tool calls (ignore ids), mapped stop_reason; ignore timestamps/ids.

## Review Focus (edge inputs pinned by tests)

- Chunk where `delta.content == delta.reasoning_content` (normalization promotion) must not emit duplicate text.
- Tool-call streaming fragment arriving before id/name must buffer until block start is possible.
- Trailing usage-only chunk after `finish_reason` must appear in final `message_delta` usage.
- Backend stream ending without `finish_reason` must still close blocks and emit `message_delta`/`message_stop`.
- External target headers on `/messages` or `/parity` conformance endpoints must return 400 and not run.

---

### Task 1: Anthropic types and conversions

**Files:**
- Modify: `src/types/anthropic.rs`
- Modify: `src/types/chat.rs` (add `parallel_tool_calls: Option<bool>`)
- Test: unit tests in `src/types/anthropic.rs`

- [ ] Add `ThinkingConfig`, `ToolChoice.disable_parallel_tool_use`, `ContentBlock::{ToolUse, Thinking}`, `ToolResultContent`, `ContentBlock::ToolResult { tool_use_id, content: Option<ToolResultContent>, is_error: Option<bool> }`, `ResponseBlock::Thinking`, `ContentDelta::{ThinkingDelta, SignatureDelta}`.
- [ ] Map request: assistant `tool_use` → `tool_calls`, `thinking` → `reasoning_content`; `thinking` config → `chat_template_kwargs.enable_thinking`; `disable_parallel_tool_use` → `parallel_tool_calls: Some(false)`; flatten tool_result blocks to text.
- [ ] Map response: prepend thinking block from `reasoning_content`; suppress promoted duplicate text when content equals reasoning; keep text and tool_use mapping.
- [ ] Unit tests for all above; `cargo test types::anthropic` passes.

### Task 2: Stateful streaming encoder

**Files:**
- Create: `src/types/anthropic_stream.rs`
- Modify: `src/types/mod.rs`, `src/api/anthropic.rs`
- Test: unit tests in `src/types/anthropic_stream.rs`

- [ ] Implement `AnthropicStreamEncoder::push_chunk(&mut self, chunk: &ChatCompletionChunk) -> Vec<StreamEvent>` and `finish(&mut self) -> Vec<StreamEvent>` with lazy `message_start`+`ping`, thinking/text/tool blocks, promotion dedup, tool fragment buffering by index, deferred terminal `message_delta`/`message_stop` with latest usage, idempotent finish.
- [ ] Replace stateless chunk mapping in `src/api/anthropic.rs` with a stream wrapper driving the encoder and calling `finish()` at end; keep SSE framing and error frames.
- [ ] Unit tests: text sequence, thinking + promotion dedup, late tool id/name, parallel tools, trailing usage, no finish reason.

### Task 3: Messages handler consistency, backend forwarding, Fake server tests

**Files:**
- Modify: `src/api/chat.rs` (share tool capability gate), `src/api/anthropic.rs` (gate, sanitize, Anthropic error envelope), `src/backend/llama_cpp.rs`, `src/backend/vllm.rs`, `src/errors/mod.rs` or new error envelope helper
- Test: `tests/support/mod.rs`, new `tests/anthropic_messages.rs`

- [ ] Expose shared `check_tool_capability_gate` and apply in Messages handler; apply `sanitize_chat_request` after conversion.
- [ ] Return Anthropic error envelope from `/v1/messages` for handler errors.
- [ ] Forward `chat_template_kwargs` and `parallel_tool_calls` in llama.cpp and vLLM request builders.
- [ ] Extend `FakeLlamaServer` with configurable response modes (reasoning/text/tool/parallel/split args/trailing usage) preserving default.
- [ ] Integration tests: `/v1/messages` non-stream tool, history roundtrip, thinking mapping/response, streaming text/tool/thinking sequences, no `[DONE]`, error envelope.

### Task 4: Messages conformance battery endpoint

**Files:**
- Create: `src/conformance/messages.rs`
- Modify: `src/conformance/mod.rs`, `src/api/conformance.rs`, `src/api/mod.rs`
- Test: unit tests in module + `tests/conformance_endpoints.rs` (or new test file)

- [ ] In-process runner helper building axum `Router` over `/v1/chat/completions` and `/v1/messages` with `ServiceExt::oneshot`, returning status/headers/body.
- [ ] `MessagesCase`, `MessagesCaseVerdict`, `MessagesReport`, `run_messages_battery`.
- [ ] 7 cases from spec with SSE parsing/assertions.
- [ ] `POST /v1/conformance/messages/{model_id}` managed-only, records history kind `messages`.
- [ ] Tests for report pass/fail, history, external header rejection.

### Task 5: Parity battery endpoint

**Files:**
- Create: `src/conformance/parity.rs`
- Modify: `src/conformance/mod.rs`, `src/api/conformance.rs`, `src/api/mod.rs`
- Test: unit tests + integration tests

- [ ] `ParityCase`, `NormalizedOutcome`, `ParityCaseResult`, `ParityReport`, normalization/stream reconstruction, mismatch reasons.
- [ ] 5 cases from spec running both in-process handlers at temperature 0.
- [ ] `POST /v1/conformance/parity/{model_id}` managed-only, records history kind `parity`.
- [ ] Tests for normalized equality/mismatch, report/history, external header rejection.

### Task 6: Console UI + OpenAPI

**Files:**
- Modify: `swagger-ui-overrides/conformance.html`, `swagger-ui-overrides/conformance.js`, `conformance.css`, `src/api/mod.rs`

- [ ] Battery suite selector with managed-only target handling.
- [ ] Messages and parity result renderers; recent runs per suite; history kind options and detail rendering.
- [ ] Register new endpoints/schemas in OpenAPI.
- [ ] Existing UI tests (`tests/integration.rs`) pass; no browser tests.

### Task 7: Docs and final gate

**Files:**
- Modify: `docs/api/anthropic-api.md`, `docs/CONFORMANCE-CONSOLE.md`, `docs/COMPATIBILITY.md`, `CHANGELOG.md` if needed

- [ ] Update docs per spec.
- [ ] Run `cargo fmt --all`, check, clippy, full `cargo test`.
- [ ] Review Context Harbor memory and record durable decision if new.
