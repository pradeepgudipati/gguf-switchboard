# Changelog

Release notes for each version live in [`releases/`](releases/) and on [GitHub Releases](https://github.com/pradeepgudipati/gguf-switchboard/releases). Edit the matching `releases/vX.Y.Z.md` before tagging; CI publishes that file to the release page.

## [v0.3.1](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.3.1) — 2026-12-24

- **Adaptive batch probing** — `models pull` (GGUF and vLLM), `models register`, and `models register-all` probe an increasing payload ladder across every endpoint shape for the model kind and persist the highest verified `batch_size`/`ubatch_size` (llama.cpp) or `max_num_batched_tokens` (vLLM); explicit pins are preserved and `--no-probe` skips the probe.
- **`ggs models probe`** — `--all` or `<name|#>` re-measures installed models, prints a probe results table (endpoints, settings, payload size, registry update status), and unloads models whose launch args changed so the next request reloads them.
- **Runtime batch adaptation** — failures caused by a too-small batch window estimate demand, raise and persist the limit, unload the stale process, and return `x-ggs-batch-adapted: <new-limit>`.
- **Probe ladder reliability** — each rung is probed once, requests stay below the rung limit, and non-fatal failures continue the ladder while matching backend endpoint contracts.
- **vLLM flashinfer CUDA provisioning** — `deploy.sh` and `scripts/setup-vllm.sh` detect a CUDA ≥ 12.9 toolkit, preferring the vLLM venv's bundled nvcc, write `CUDA_HOME` into the systemd unit, and fall back to installing `cuda-nvcc` via apt when needed.
- **Conformance history UI** — saved run details in History and Recent runs render with the live Battery/Compare/Inspect/Template UI, with a collapsed Raw JSON disclosure.
- **Stream error cleanup** — removed unreachable stream error conversion from Chat Completions, Completions, Responses, and Anthropic Messages.
- **Model search/docs** — GGUF search tables include `SUPPORTED`, `MODE`, and `CONTEXT`; vLLM search output and CLI quick-reference docs were refreshed.
- **Dependencies** — refreshed `Cargo.lock` within existing semver constraints.

## [v0.3.0](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.3.0) — 2026-12-15

- **SystemOne endpoint conformance** — `tests/conformance_endpoints.rs` now pins `POST /v1/systemone`: passthrough of state/questions/images/extra fields, model-id rewrite, usage recording, decision-only kind guard, empty-question 400, unknown-model 404, and backend-failure 502.
- **Deploy ships current console pages** — `deploy.sh` rebuilds the embedded Swagger UI files when `swagger-ui-overrides/` changes; incremental builds used to keep serving the old ones.
- **Metrics page** — `/swagger-ui/metrics.html` charts tokens, tokens/s and error rate over 1 hour to 30 days, with p95 latency and a per-model table. Backed by the new `GET /v1/metrics/summary` and `GET /v1/metrics/series`; HTTP outcomes of inference requests are now stored in SQLite for 30 days. `/v1/usage` is unchanged.
- **CPU-only hosts** — detected instead of assuming a 12 GB GPU: `-ngl 0`, and embedding/reranker context sized from system RAM.
- **Unsloth `UD-*` quants and split GGUFs** — `models search` / `models pull` recognize Unsloth Dynamic labels (`UD-Q4_K_M`, `UD-Q5_K_M`, `UD-Q4_K_XL`, etc.), sum complete split-shard sets for fit scoring and downloads, and strip `UD-` / shard suffixes from aliases. Repeat pulls match existing registry entries by resolved path across multi-directory model setups, avoiding duplicate `-2` aliases after a rescan. HF tree listing is recursive with pagination, so nested quant folders are visible; `ggs models files` and `ggs models search files` group split shards and separate MTP/dflash draft heads. Fit planning sums complete shard sets instead of reading only shard 1.
- **Per-GPU multi-GPU fit budgets** — the fit planner plans against each GPU's free VRAM instead of one summed pool, with per-GPU tensor splits and fallback when a card is too full.
- **vLLM multimodal processor configs** — `models pull vllm` now downloads multimodal processor files/configs needed by vision-language safetensors models.
- **Logging and request visibility** — JSON access/failure logs, daily rotated log files with retention, and self-healing log directories.
- `[[models]].kv_cache_type` is now applied to llama.cpp launches; a `[defaults] context_size` other than 16384 caps automatic context sizing.
- **VRAM is detected** — `vram_gb` is now an optional override; unset means the sum of all GPUs. `deploy.sh` stops writing `vram_gb`/`context_size`, and removes the values it wrote earlier. A `vram_gb` cap applies to the fit planner too (vLLM never below half of physical VRAM).
- **Fit planner on by default** — context is sized to free VRAM; a load that does not fit is reduced in three levels, and reductions are no longer written to `models.toml`. `[fit] enabled = false` turns it off. Chat profiles are no longer cached, and `ggs models pull` no longer pins `context_size`, `ngl` or split flags. Hosts with no detected GPU and no `vram_gb` keep their configured layout. `deploy.sh` removes an unannotated `vram_gb = 12`; comment the line to keep it as a deliberate cap.
- **MTP** — GGUFs with a drafting head get `mtp = true` at registration (`mtp = false` disables) and launch with llama.cpp self-speculation (`--spec-type draft-mtp`), with a one-time retry without MTP if the backend rejects it.
- **Visibility and errors** — per-model tokens/s, draft acceptance, context and VRAM on `/metrics`; context overflow returns `400` instead of `502`.
- **KV-cache preflight** — new `[kv_preflight]` section checks each request against the loaded model's slot. The default `mode = "warn"` only logs and counts; `mode = "reject"` returns `400 context_length_exceeded` once the backend's tokenizer confirms the overflow.

## [v0.2.1](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.2.1) — 2026-11-30

- **`ggs models check-updates` / `ggs models update`** — check installed models against Hugging Face (renamed upstream files resolved) and refresh stale ones in place.
- **`ggs models register-all`** — register everything unregistered on disk (GGUF + safetensors); `pull` defaults to the deployed install from any cwd.
- **Discovery and registry** — org-scoped search with deployed-first pull dir, distinct vLLM-only entries kept through load-time dedupe, single shared kind classifier (coder/vision never clubbed into chat), `ggs add hf_token` for Hub auth.
- **SystemOne** — new `decision` model kind plus `POST /v1/systemone` proxy.
- **Deploy and performance** — skip no-op rebuilds (freshness by source commit), `ccache` support, version-guarded no-op skip, llama.cpp without embedded web UI by default.
- **Embedding batch floor** — embedding and reranker models are always served with `-b`/`-ub` ≥ 2048. The VRAM planner used to shrink them to as little as 512/256, which made llama-server reject any input longer than `-ub` ("input is too large to process"). Tight VRAM now sheds context / KV quant / `-ngl` instead. The profile cache epoch moved to `v2` so old small-batch profiles are ignored. `batch_size` and `ubatch_size` now work independently, and `/v1/embeddings` returns `400` (naming the input index) for inputs over the live `-ub` instead of forwarding them.
- **GGUF integrity preflight** — before any switch begins, the scheduler reads the GGUF header and tensor table and refuses a truncated/damaged file with a clear error, leaving the resident model untouched. Previously a broken file cost an unload → failed start → reload of a healthy model on every request. New `ggs check-models [dir]` lists damaged files.
- **`priority_autoload` (default `false`)** — the idle-timeout auto-load of the `priority = true` model is now opt-in. The loaded model stays resident until a request names another model.

## [v0.2.0](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.2.0) — 2026-09-19

- **`ggs models register` / `ggs models clean`** — register unregistered GGUF files found on disk (stale same-alias entries are replaced) and delete unregistered duplicate copies; `deploy.sh` now registers new GGUF files automatically.
- **Constrained output passthrough** — chat completions forward `grammar` and `json_schema` to llama.cpp alongside `response_format`; the Responses API forwards `grammar`.
- **Streaming usage** — token usage is reported on all streaming endpoints.
- **Deploy hardening** — stash dirty llama.cpp trees, keep the existing runtime when an update fails, repair root-owned `ggs` paths, real-file writability probe, no lingering `newgrp` subshell.
- **Fit planner** — flag values are stripped as pairs and stale batch flags deduped on expand.

## [v0.1.9](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.9) — 2026-09-13

- **Release preflight + local release driver** — `scripts/check-release-preflight.sh` fails fast on malformed tags, missing/empty `releases/<tag>.md` notes, and `Cargo.toml`/tag version drift; covered by `scripts/test-release-preflight.sh` (now part of `ci.sh`/`precommit.sh`). New `scripts/release.sh vX.Y.Z` runs preflight + gate + tag + build + publish locally, and `.forgejo/workflows/release.yml` runs preflight before the Forgejo release build/publish (replaces Woodpecker).
- **`models search` SUPPORTED column** — the GGUF table again shows the binary `SUPPORTED` Yes/No verdict (standalone-eligible repo with at least one fitting named quant) alongside the continuous `FIT` score.
- **Endpoint conformance tests** — new `tests/conformance_endpoints.rs` pins chat/completions, legacy completions, embeddings cardinality, `/v1/models` + `/health` shapes, the OpenAI error envelope, SSE framing with `[DONE]`, drain-timeout 409, and rollback-after-failed-switch over HTTP. Test fixture configs are now hermetic (own temp dir, immune to stray `models.toml` files).
- **Swagger UI** — the unused Schemas section is hidden (`defaultModelsExpandDepth: -1`).

## [v0.1.8](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.8) — 2026-09-03

- **Adoption-ready documentation** — reorganized the documentation into focused getting-started, runtime, model, API, deployment, troubleshooting, and client-integration guides, with `llms.txt` and `llms-full.txt` for AI-assisted discovery.
- **Branded API consoles** — added project branding, correctly embedded logo assets, icons, and clearer navigation across Swagger UI and the Conformance Console.
- **Community workflows** — added contribution guidance, structured issue templates, and a pull-request checklist.
- **Safer deployment updates** — `deploy.sh` now merges stray `models.toml` registries into the canonical deployed registry and skips unnecessary binary installation and service restarts after no-change pulls.
- **Deployment script validation** — fixed an unmatched function declaration that prevented `deploy.sh` from parsing and added Bash syntax validation to local and hosted quality gates.
- **Clearer supported scope** — refreshed product positioning around GGUF through llama.cpp and SafeTensors through vLLM, added dedicated integration guides, and removed the unsupported Docker deployment files.
- **CLI discoverability** — added `ggs version`, `--version`, and `-V`, plus reorganized help and copyable examples.
- **README product demos** — added dashboard and runtime screenshots, autoplaying product/API Console previews linked to MP4 demos, and a four-step OpenCode integration walkthrough.


## [v0.1.6](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.6) — 2026-08-31

- **Dual vLLM and llama.cpp backends** — registry-driven routing supports safetensors models through vLLM and GGUF models through llama.cpp under the same alias, with hardware-fit planning, model-source reporting, and safer search/pull behavior.
- **Default dual-backend installation** — `deploy.sh` installs llama.cpp and vLLM by default, validates that vLLM models have a usable source, and preserves aligned service and registry configuration.
- **Reranker support** — reranker discovery, metadata, lifecycle handling, and the OpenAI-compatible `POST /v1/rerank` endpoint work across supported backends.
- **Tool/template conformance console** — new Swagger UI diagnostics and `/v1/conformance/*` endpoints inspect structured tool calls, template rendering, fixed conformance batteries, and side-by-side model behavior.
- **Model-specific runtime controls** — `chat_template_file`, `reasoning_format`, and a minimum `ctx` floor can be configured per model.
- **Operations and observability** — `ggs stop` / `ggs restart`, model-aware NVIDIA monitoring, improved embedding admission and VRAM profiles, clearer CLI help, and refreshed deployment smoke tests.
- **CI and release hardening** — pinned Rust release toolchain, cross-compilation fixes, Woodpecker Linux release support, PR-only hosted checks, and robust release checksum generation.

## [v0.1.5](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.5) — 2026-08-20

- **Tool-call capability verification** — `tools`-tagged models are now probed with a real tool call at load time instead of trusting the static HF-derived tag; a failed probe is tracked per model and tool-bearing requests to it get a clear `400` instead of silently forwarding malformed output. Verdict exposed as `tools_verified` on `/v1/models`. Fixes a known llama.cpp defect where `tool_calls[].function.arguments` is returned as a JSON object instead of a string.
- **`models search` FIT/SPEED/PRECISION scoring** — replaces the binary Supported Yes/No column with continuous VRAM-fit, memory-bandwidth speed, and quality-loss precision scores, plus a BALANCED quant recommendation at the size midpoint. See `docs/QUANT_SCORING.md`.
- **Faster model switches** — new `switch_strategy` (default `unload_first`) stops the resident `llama-server` *before* starting the requested one. Previously the new model was started while the old one still held the GPU, so `auto_ngl` / the fit planner planned against leftover VRAM and `llama-server` OOM'd into the context/`-ngl` fallback ladder (several spawns per switch, then a partially CPU-resident model). `load_first` restores the old behaviour for multi-GPU boxes. Failed switches still roll back by re-loading the previous model.
- Hardened `unload_first`: unload failures are now logged/retried instead of swallowed, and a drain wait confirms VRAM is actually reclaimed before the next model loads.
- Optional `prewarm_recent_models` keeps recently used GGUFs in the page cache so switching back is served from RAM.
- `llama-server` stdout is no longer piped-but-unread (could stall a noisy server mid-load); `--version` is cached per binary instead of re-run on every load.
- **Switch/load observability** — per-model `gguf_switchboard_model_switch_seconds`, `..._switch_phase_seconds` (drain / unload_previous / plan / spawn_to_healthy / rollback), `..._model_load_seconds{result}`, `..._model_load_attempts_total`, `..._model_last_load_seconds`, `..._request_model_wait_seconds`, `..._request_model_hit_total`, `..._model_switches_total{from,to,trigger}`, `..._model_unloads_total{reason}`, `..._loaded_model_info{model}`; `/status` exposes `last_switch`. Load/inference histograms now have buckets beyond 10 s.
- `gguf_switchboard_inference_latency_seconds` no longer includes model load time and, for streams, is observed when the stream ends rather than when headers are sent. `active_requests` / `streaming_requests` gauges no longer leak when a request fails before the backend call.
- **Embeddings fixes** — per-model `batch_size`/`ubatch_size` auto-configure `llama-server -b`/`-ub`; oversized requests split into multiple batches instead of failing; input cardinality no longer flattened on multi-input requests.
- `deploy.sh` shallow-clones llama.cpp on first install.

## [v0.1.3](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.3) — 2026-08-01

- **Model management CLI** — `models search`, `models files`, `models pull` for one-command HF GGUF discovery, download, validation, and registry
- **Anthropic Messages API** — `POST /v1/messages` (stream + non-stream) translated onto llama-server
- **Responses API function tools** — strict streaming events, function tool/call translation, fragmented argument reassembly
- **Auto GPU layers** — opt-in `auto_ngl` picks `-ngl` from free VRAM + GGUF size
- **Swagger UI** — hides incompatible endpoints by model kind; rich model cards from HF metadata
- **HF metadata enrichment** — automatic sync on launch/refresh; `sync-hf-metadata` CLI
- **Embeddings fixes** — `--embeddings` flag, null-safe encoding_format, omitted null optionals
- **Scheduler reliability** — load-then-unload rollback, OOM context fallback, request draining
- Scheduler integration tests, CI hardening, `docs/COMPATIBILITY.md`

## [v0.1.2](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.2) — 2026-07-10

- Portable `models.toml` / `models.json` registry with `discover-models` and context sizing heuristic (`vram_gb`)
- README repositioned as a llama-swap alternative; prebuilt Linux install from `main`
- Safer default context (`16384`); Swagger UI payload fixes

## [v0.1.1](https://github.com/pradeepgudipati/gguf-switchboard/releases/tag/v0.1.1) — 2026-07-09

- First tagged release as **gguf-switchboard** with prebuilt Linux/macOS binaries
- OpenAI-compatible GGUF swap proxy, usage tracking, Swagger UI, `deploy.sh` systemd install
