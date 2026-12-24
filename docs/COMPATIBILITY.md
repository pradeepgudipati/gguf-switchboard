# OpenAI API compatibility

> [← Back to README](../README.md)

gguf-switchboard forwards requests to the selected llama.cpp or vLLM process. Compatibility has three layers: the proxy contract, the selected backend version, and the model/tokenizer/chat template. Treat this matrix as **best-effort** and verify the exact model/backend combination used in production.

## Endpoints

| Endpoint | Status | Notes |
|----------|--------|-------|
| `GET /v1/models` | Supported | Lists configured aliases with `kind`, `description`, `max_context_length`, `min_vram_gb`, `capabilities`, `hf_repo`, `tools_verified`, `tokens_per_sec`; supports `?kind=chat,embedding` filtering (`all` = no filter) |
| `GET /v1/models/{model_id}` | Supported | Individual model info with `tools_verified` and `tokens_per_sec` |
| `GET /v1/models/{model_id}/runtime` | Supported | Runtime profile: effective `context_size`, `gpu_layers`, `split_mode`, `tensor_split`, KV cache types, batch sizes, `profile_source` |
| `GET /v1/models/{model_id}/throughput` | Supported | Median tok/s and per-day trendline (`?days=`, default/max 90) |
| `GET /v1/models/registry.json` | Supported | Portable registry export |
| `POST /v1/models/refresh` | Supported | Hot-reload model registry from disk |
| `POST /v1/chat/completions` | Supported | Streaming and non-streaming; tool calling forwarded when model supports it |
| `POST /v1/completions` | Supported | Streaming and non-streaming |
| `POST /v1/embeddings` | Supported | Depends on model/backend; adaptive probe and runtime listener size `batch_size`/`ubatch_size` / `max_num_batched_tokens` |
| `POST /v1/rerank` | Supported | Requires a `reranker` model and a backend exposing the compatible rerank route |
| `POST /v1/responses` | Supported | Function tools, `tool_choice`, streaming events; mapped to/from Chat Completions |
| `POST /v1/systemone` | Supported | Requires a `decision` model; scores typed `choice`/`score`/`noul` questions against a `state` in one forward pass (non-streaming) |
| `POST /v1/messages` | Supported | Anthropic Messages API — streaming, tool calling with streamed `input_json_delta`, thinking blocks, assistant `tool_use`/`tool_result` history, Anthropic error envelopes |
| `POST /v1/audio/transcriptions` | Partial | Proxied when backend exposes endpoint |
| `POST /v1/audio/speech` | Partial | Proxied when backend exposes endpoint |
| `GET /health`, `GET /status` | Supported | Includes `llama_server_version`, `last_switch` timing, and `reduced` load flag |
| `GET /metrics` | Supported | Prometheus text format |
| `GET /v1/usage` | Supported | SQLite-backed usage history (extension) |
| `GET /v1/usage/recent` | Supported | Recent usage summary |
| `GET /v1/metrics/summary`, `/v1/metrics/series` | Supported | SQLite rollup and time series for tokens, speed, error rate and latency |
| `/v1/conformance/{inspect,resolve-template,battery/{model_id},compare,history,history/{id}}` | Supported | Tool-calling and chat-template diagnostics; runs saved to `conformance.db` |

## Features

| Feature | Status | Notes |
|---------|--------|-------|
| SSE streaming | Supported | Chat Completions emits `[DONE]`; Responses terminates after `response.completed`; Anthropic emits `message_stop` |
| Chat Completions tool calling | Supported | Passed through when the model/backend supports it; load-time tool-call probe verifies capability |
| Responses function tools | Supported | Function definitions and `tool_choice` translated to Chat Completions; function calls returned as top-level output items |
| Anthropic Messages API tool calling | Supported | Tool definitions, tool calls, parallel tool use (`disable_parallel_tool_use`), and `tool_use`/`tool_result` history translated bidirectionally |
| Anthropic Messages thinking blocks | Supported | `thinking` maps to `chat_template_kwargs.enable_thinking`; `reasoning_content` returned as `thinking` blocks / `thinking_delta` (signature empty unless backend supplies one; `budget_tokens` accepted, not enforced) |
| Responses built-in/hosted tools | Not supported | Function tools only |
| `response_format` / JSON mode | Forwarded | Passed unchanged to the backend; llama.cpp also accepts top-level `grammar` and `json_schema`, which are forwarded too |
| Structured outputs | Not supported | — |
| Reasoning fields | Partial | `reasoning_content` promoted in chat types; when `max_tokens` is too low and reasoning consumes the budget, `reasoning_content` is promoted into `content` |
| Streaming usage counts | Supported | Backends always receive `stream_options.include_usage`; terminal usage chunks are recorded to SQLite and forwarded to clients |
| Per-model tokens/s & VRAM metrics | Supported | `gguf_model_tokens_per_second`, `gguf_model_draft_acceptance_ratio`, `gguf_model_context_size`, `gguf_model_vram_used_mb` |
| Multimodal content arrays | Untested | — |
| Logprobs | Untested | — |
| Request cancellation | Not supported | — |
| Batch API | Not supported | — |
| MTP self-speculation | Supported for GGUF with a drafting head | Enabled at registration; `mtp = false` disables |
| Context overflow | `400` | Backend message passed through; KV preflight `mode = "reject"` also returns `400` with code `context_length_exceeded` when the prompt is confirmed not to fit |
| Auto GPU layers (`auto_ngl`) | Supported | Opt-in: picks `-ngl` from free VRAM + GGUF size |
| ModelFitPlanner | Supported for GGUF | On by default (`[fit]`): llama.cpp context sized from VRAM, three reduction levels, known-good profile caching for embedding/reranker models; vLLM uses a pre-launch VRAM weight-fit gate |
| Memory-pressure eviction | Supported | Monitors system RAM (`memory_warning_threshold` / `memory_critical_threshold`); unloads at critical threshold |
| OOM / health-timeout fallback | Supported for GGUF | Planner reduces context, KV cache and `-ngl` on OOM-class or health-timeout failures |
| Idle priority model | Supported | Opt-in (`priority_autoload = true`): preferred model loads at startup and after `idle_timeout`; default stays on the last requested model |
| Tool-call capability probe | Supported | `tools`-tagged models probed at load time; verdict on `tools_verified` |
| HF metadata enrichment | Supported | Automatic sync on launch/refresh; `sync-hf-metadata` CLI |
| Model management CLI | Supported | GGUF: `models search/files/pull/list/register/register-all/clean/delete/check-updates/update` plus `check-models` and `add hf_token`; Safetensors: `models search vllm` and `models pull vllm` |
| Swagger UI model picker | Supported | Live model dropdown from OpenAPI spec; hides endpoints by model kind (`chat`, `coder`, `vision`, `decision`, `embedding`, `reranker`) |
| Known-good profile caching | Supported | Embedding/reranker load profiles cached to `model-profiles.json`; chat models are planned afresh |

## Model kinds

Each model has a `kind` (inferred from its alias/filename when omitted) that the kind guard enforces per endpoint:

| Kind | Served by |
|------|-----------|
| `chat`, `coder`, `vision` | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` |
| `embedding` | `/v1/embeddings` |
| `reranker` | `/v1/rerank` |
| `decision` | `/v1/systemone` (decision models such as Bespoke-Nimble are excluded from chat endpoints) |

## Backend and format boundaries

| Source | Managed backend | Automatic setup | Notes |
|--------|-----------------|:---------------:|-------|
| GGUF | llama.cpp | Yes | Supports CPU/GPU layer splitting; fit planner and OOM context fallback apply |
| Hugging Face Safetensors | vLLM | Yes | Requires weights to fit the selected vLLM hardware topology; supports registry-declared quantization and tensor parallelism |
| Pickle-backed PyTorch `.bin` | None | No | Deliberately excluded from the automated download path |

The installer never enables vLLM `trust_remote_code`. Models requiring repository-provided Python code need a separate explicit security decision.

## Tested clients

| Client | Version tested | Notes |
|--------|----------------|-------|
| curl / OpenAI Python SDK | ad hoc | Primary development path |
| Cursor / Cline / Continue | community | Report issues with request shapes |
| Anthropic Python SDK | ad hoc | `POST /v1/messages` translation layer |

Report gaps in [GitHub Issues](https://github.com/pradeepgudipati/gguf-switchboard/issues).
