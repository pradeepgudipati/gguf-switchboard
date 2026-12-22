# Comparison

> [← Back to README](../README.md)

How GGUF Switchboard fits next to Ollama, llama-swap, and related tools.

## When to use each tool

| Use case | Recommended tool |
|----------|------------------|
| Simple local model use with its own model library and CLI | **Ollama** |
| Direct, low-level GGUF inference with full control | **llama.cpp** |
| High-throughput serving of models that fit GPU resources | **vLLM** |
| On-demand model swapping with any configured backend | **llama-swap** |
| GGUF and SafeTensors models behind one OpenAI-compatible endpoint with hardware-aware runtime management | **GGUF Switchboard** |

## Why existing tools fall short

When running local LLMs you usually manage models by hand: start `llama-server` for one model, stop it, start another. Multiple tools (Cursor, Continue, embeddings) means juggling processes, ports, and GPU memory yourself.

### Landscape comparison

**[llama-swap](https://github.com/mostlygeek/llama-swap)** is the closest mature alternative for on-demand model swapping. gguf-switchboard targets the same problem — single endpoint, swap on request — and adds hardware-aware model acquisition, memory-pressure eviction, backend-specific load planning, rollback, and usage history. It supports GGUF through llama.cpp and Safetensors through vLLM, but keeps one resident model rather than exposing llama-swap's concurrent swap matrix. See [vs llama-swap](#vs-llama-swap) below for a feature-by-feature table.

| Tool | OpenAI API | Loads by model name | Auto unload/load | GGUF support | Memory-pressure scheduling | Worth using? |
|------|:----------:|:-------------------:|:----------------:|:------------:|:---------------------:|--------------|
| **Ollama** | Yes | Yes | Yes — `keep_alive` unloads idle models; not memory-pressure aware | Yes | No | Easy drop-in; auto-unload is TTL-based, not scheduler-driven |
| **llama.cpp** (`llama-server`) | Yes | Manual — one process per model | No — you manage start/stop | Yes | No | Low-level; you own process and port management |
| **[llama-swap](https://github.com/mostlygeek/llama-swap)** | Yes | Yes | Yes — swaps on request (TTL-based) | Yes | No | **Mature swap proxy** — multi-backend, swap matrix, web dashboard; no memory-pressure eviction, context reduction on OOM, or `/v1/usage` history |
| **vLLM** | Yes | Yes (pre-loaded) | No — serves loaded models; not on-demand swap | Experimental and under-optimized | Partial — memory-efficient serving | Datacenter / multi-tenant throughput; primarily Safetensors, not per-request model lifecycle |
| **LocalAI** | Yes | Yes | Partial — not memory-pressure aware | Yes | No | Full-stack alternative; not designed for proactive eviction under memory pressure |
| **Open WebUI** | Yes (proxy) | Via backend | Depends on backend | Via backend | Via backend | UI layer — not a model scheduler |
| **LiteLLM** | Yes | Routes only | No — does not load models | Via providers | No | API router, not a model loader |
| **gguf-switchboard** (this project) | Yes | Yes | Yes — single-slot swap + opt-in idle priority model | Yes | Yes (system RAM) | **Local model router (Rust)** — GGUF/llama.cpp and Safetensors/vLLM with rollback, Swagger UI, and usage tracking |

### The gaps in existing tools

- **llama-swap** is the closest single-binary alternative — download, configure, run, done. It swaps llama-server processes on request. What it lacks: no system memory pressure monitoring, no fit-planned context reduction on OOM, no opt-in priority model, no usage history, no conformance diagnostics.
- **Ollama** unloads idle models via `keep_alive`, but you do not get explicit swap-on-request scheduling or memory-pressure eviction — models can still sit resident longer than you expect on tight GPUs.
- **LocalAI** is a full-stack alternative supporting many backends and formats. It is not designed for proactive eviction when GPU memory is under pressure; you still manage capacity yourself.
- **LiteLLM** is an excellent API gateway for routing, fallbacks, and retries across cloud and local providers. It does not spawn backends, load GGUF weights, or manage GPU memory — that is not its job.

**The core gap:** a tool that treats **model loading as a scheduling problem** on constrained local GPU hardware, not just an API compatibility layer.

### What makes gguf-switchboard different

gguf-switchboard is a **single-slot local model router in Rust**, built for constrained GPUs with:
- **Memory-pressure eviction** — monitors system RAM and unloads when thresholds are crossed
- **Fit-planner load sizing** — on by default; sizes context to free VRAM and reduces in bounded steps on OOM or health timeout
- **Optional idle priority model** — loads your preferred model at startup and after idle timeout when `priority_autoload = true`
- **Built-in usage tracking** — `/v1/usage`, `/v1/models/{id}/throughput`, a metrics page, and Prometheus metrics
- **Tool-calling diagnostics** — built-in conformance console (`/swagger-ui/conformance.html` + `/v1/conformance/*`)
- **Two backend paths** — GGUF through llama.cpp and Safetensors through vLLM
- **Single OpenAI endpoint** — no port juggling, no process management; also serves Anthropic Messages, rerank, audio, and SystemOne decision models

Your tools never manage processes or ports — they just point at `http://localhost:9090/v1` and pick a model name from the config.

### Separation of concerns

This project does one job well: **local GPU scheduling and model lifecycle**.

| Layer | Responsibility |
|-------|----------------|
| **[OmniRoute](https://github.com/diegosouzapw/OmniRoute)** / **[LiteLLM](https://www.litellm.ai/)** | Provider routing, fallbacks, retries across cloud and local endpoints |
| **gguf-switchboard** (this project) | Local GPU scheduling, process lifecycle, model loading/unloading |
| **Client tools** (Cursor, Cline, Codex, Open WebUI, etc.) | Talk to gguf-switchboard as a normal OpenAI server — no special integration needed |

Point your IDE or agent at `http://localhost:9090/v1`, set a model name from your config, and requests flow through the scheduler automatically.

## vs llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) (Go) is the closest comparable project — a single-binary proxy that swaps `llama-server` processes on demand. gguf-switchboard (Rust) solves the same core problem but the two have diverged on feature scope:

| Feature | llama-swap | gguf-switchboard |
|---|---|---|
| Backends supported | Any configured OpenAI-compatible server (llama.cpp, vLLM, tabbyAPI, stable-diffusion.cpp, ...) | Managed llama.cpp for GGUF and vLLM for Safetensors |
| Concurrent models | Yes — custom "swap matrix" DSL / groups run multiple models at once | No — one model loaded at a time |
| System memory-pressure eviction | No — unload is TTL-based only | Yes — monitors system RAM and unloads at critical threshold |
| context-size reduction on OOM | No | Yes — fit planner on by default; bounded 3-level reduction on OOM-class or health-timeout failures |
| Persistent usage tracking | Live dashboard metrics (not a queryable history API) | Yes — `/v1/usage` and `/v1/metrics/{summary,series}` backed by SQLite, queryable per-model |
| Web dashboard | Yes — playground, live token metrics, request/response inspection, live log streaming | Partial — persistent [metrics page](USAGE.md#metrics-page) (tokens, tokens/s, error rate and latency for up to 30 days, kept across restarts), [conformance console](CONFORMANCE-CONSOLE.md), and Swagger UI; no playground, request inspection or log streaming |
| API key / auth | Yes — `apiKeys` config restricts endpoint access | No — no auth on any endpoint |
| Model aliasing | Yes — `aliases` map friendly names to real model ids | Yes — `models.toml` registry maps aliases to GGUF and/or SafeTensors sources |
| Request filtering | Yes — `filters`/`stripParams`/`setParams` rewrite requests per model | No |
| Startup preload | Yes — explicit `hooks` | Opt-in — `priority_autoload = true` loads the `priority = true` model at startup and after `idle_timeout` (default: false) |
| Custom stop command | Yes — `cmdStop` (e.g. graceful Docker/Podman stop) | No |
| Other API surfaces | Anthropic `/messages`, image gen (SDAPI), reranking, infilling | OpenAI chat, completions, embeddings, responses, audio, reranking, SystemOne decision models; Anthropic Messages |
| Remote CLI log streaming | Yes | Partial — `ggs logs watch` follows the systemd journal locally; no remote streaming |

Both manage inference backends behind one endpoint. llama-swap accepts arbitrary configured server commands; gguf-switchboard owns model acquisition, backend selection, and a single-slot lifecycle for llama.cpp and vLLM. To measure proxy overhead on your hardware, see [Benchmarks](BENCHMARKS.md).
