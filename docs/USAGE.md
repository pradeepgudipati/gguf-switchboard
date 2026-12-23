# Usage

> [← Back to README](../README.md)

API examples, SDK snippets, IDE setup, and monitoring.

## Running locally

```bash
# Create user-owned runtime configuration once
cp config.example.toml config.toml
cp models.example.toml models.toml

# With cargo
cargo run --release -- config.toml

# With environment-based log level
RUST_LOG=debug cargo run --release -- config.toml

# With custom port
# (edit config.toml bind = "0.0.0.0:3000")
```

### Pre-commit checks

Install git hooks to run standard Rust checks before each commit (format, clippy with denied warnings, build, tests):

```bash
./scripts/install-hooks.sh
```

Run the same checks manually:

```bash
./precommit.sh
```

## API Documentation

See dedicated API documentation:

- [OpenAI API](api/openai-api.md) — Chat Completions, Completions, Embeddings, Responses, Audio examples
- [Anthropic API](api/anthropic-api.md) — Anthropic Messages API translation

## IDE Integration

See dedicated integration guides:

- [OpenCode](integrations/opencode.md)
- [Cursor](integrations/cursor.md)
- [Cline](integrations/cline.md)
- [Continue](integrations/continue.md)
- [OpenAI SDK](integrations/openai-sdk.md)

## Model Management

See dedicated model documentation:

- [Model Search](models/model-search.md) — Hardware-aware Hugging Face search
- [GGUF Models](models/gguf.md) — GGUF format, quantizations, pulling models
- [SafeTensors Models](models/safetensors.md) — SafeTensors format, vLLM support

## Runtime Documentation

See dedicated runtime documentation:

- [Runtime Overview](runtimes/overview.md) — llama.cpp and vLLM backend selection
- [Model Switching](runtimes/model-switching.md) — Single-slot swapping, drain, rollback
- [VRAM Management](runtimes/vram-management.md) — Hardware-aware fit planning, OOM fallback

## Systemd service

Native install is recommended: the runtime spawns `llama-server` or vLLM as a child and needs direct GPU and model-file access. Plain `./deploy.sh` installs both engines; use `--skip-llama-cpp` or `--skip-vllm` only to retain an existing engine during an update.

**Install or upgrade:** see [Install on Linux](deployment/linux.md) for deployment and update instructions. Day-to-day:

```bash
ggs status
ggs logs
ggs logs watch
ggs logs --tail 250
ggs restart
```

`ggs status` reports whether the background systemd service is `running` or
`stopped`. `ggs logs` prints the latest 100 journal entries, `watch` follows new
entries, and `--tail N` prints the latest positive number `N` without a pager.

## Hardware-aware model search

`ggs models search` scores every discovered quant against your detected hardware:

```bash
ggs models search "gemma"
ggs models search "Qwen3.5 9B" --limit 5
ggs models search "Qwen3.5 9B" --ram-bandwidth-gbps 50
```

Search prints total system RAM, NVIDIA VRAM, and their combined capacity before an aligned table with SUPPORTED/FIT/MODE/SPEED/BALANCED/PRECISION columns:

```
Hardware: System RAM 32.0 GiB | NVIDIA VRAM 24.0 GiB | Total 56.0 GiB
Speed model inputs: GPU bandwidth 1008 GB/s (NVIDIA GeForce RTX 4090) | RAM bandwidth 40 GB/s (assumed) | GPU efficiency 0.55 | CPU efficiency 0.35

REPO                                               | FILES |     SIZE | SUPPORTED | FIT | MODE | CONTEXT    | ARCH  | SPEED            | BALANCED               | PRECISION    | QUANT
bartowski/Qwen3.5-9B-GGUF                          |    24 |  9421 MB | Yes       | 100 | GPU  | 32768 tok  | qwen3 | Q4_K_M ~127tok/s | Q5_K_M ~91tok/s/~98.9% | Q6_K ~99.6%  | Q2_K,Q3_K_M,Q4_K_M,Q5_K_M,Q6_K,Q8_0
SUPPORTED: Yes when the repo is standalone-eligible and at least one named quant fits RAM+VRAM with 20% headroom. FIT: 0-100 memory-fit score for RAM+all GPU VRAM combined (100 = comfortable headroom; 0 = does not fit). MODE: placement of the fastest fitting quant — GPU, GPU+CPU, or CPU — using all usable GPU VRAM. SPEED/PRECISION: the quant that maximizes each — tok/s from a memory-bandwidth model (verify against `llama-bench` on your machine), quality % from published per-quant perplexity measurements ("~" = extrapolated, not directly measured for this architecture). BALANCED: the quant with the best average of speed and quality, both normalized to this model's own quant options — a middle ground when you don't want either extreme. See docs/QUANT_SCORING.md for methodology and sources; override RAM bandwidth with --ram-bandwidth-gbps if you've measured your own.
Try: ggs models pull bartowski/Qwen3.5-9B-GGUF --quant Q4_K_M   (fastest, ~127 tok/s est.)
     ggs models pull bartowski/Qwen3.5-9B-GGUF --quant Q5_K_M   (balanced, ~91 tok/s / ~98.9% quality est.)
     ggs models pull bartowski/Qwen3.5-9B-GGUF --quant Q6_K   (least precision loss, ~99.6% quality est.)
```

| Column | Description |
|--------|-------------|
| `SUPPORTED` | Yes/No: standalone-eligible repo with at least one fitting named quant |
| `FIT` | 0–100 memory-fit score for combined RAM + all GPU VRAM (100 = comfortable headroom, 0 = doesn't fit) |
| `MODE` | Placement of the fastest fitting quant: `GPU`, `GPU+CPU`, or `CPU` |
| `CONTEXT` | Context window from GGUF metadata |
| `SPEED` | Fastest quant with estimated tok/s |
| `BALANCED` | Quant at the size midpoint of fitting options (speed/precision trade-off) |
| `PRECISION` | Least-lossy quant with quality score (% of fp16 quality retained) |
| `QUANT` | All fitting quants ordered from smallest to largest |

The footer legend explains each column. The `"~"` prefix on SPEED and PRECISION values means the estimate is extrapolated, not directly measured for that architecture. The `Try:` lines suggest the fastest, balanced, and least precision loss quants with pull commands.

When a repo has SUPPORTED=No (no fitting named quant, or an auxiliary-only repo), SPEED/BALANCED/PRECISION show `-` and QUANT is empty — the repo is listed but no recommendations are made.

See [docs/QUANT_SCORING.md](QUANT_SCORING.md) for the exact formulas, sources, and how to override RAM bandwidth (`--ram-bandwidth-gbps`) with a measured value.

## Model management CLI

```bash
# Search Hugging Face for GGUF models
ggs models search "Qwen3.5 9B"

# Browse available files in a repo (recurses into quant folders and groups split shards;
# accepts a full repo id or an unambiguous model name)
ggs models files lmstudio-community/Qwen3.5-9B-GGUF
ggs models search files unsloth/Qwen4-35B-A3B-GGUF

# Download, validate, and register a model (runs a speed test if the server is up)
ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --dir /var/lib/gguf-switchboard/models

# Tune parallel aria2 connections (default 8, maximum 16)
ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --connections 8

# Skip the post-pull speed test
ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --no-bench

# Skip the adaptive llama-server batch probe (-b/-ub selection)
ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --no-probe

# Dry-run: show what the fit planner would generate
ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --fit-dry-run

# Search and pull Hugging Face Safetensors models for vLLM
ggs models search vllm "Qwen 7B Instruct"
ggs models pull vllm Qwen/Qwen2.5-7B-Instruct \
  --registry /opt/gguf-switchboard/models.toml
# Probe adaptive batch limits for every installed model (llama.cpp + vLLM)
ggs models probe --all

# Probe only one installed model (alias or number from `ggs models list`)
ggs models probe qwen3.5-9b

# Register unregistered files already on disk (all if no target), or everything
# including SafeTensors directories; clean deletes unregistered duplicate copies
ggs models register
ggs models register-all
ggs models clean --yes

# Check upstream Hugging Face for newer files and replace installed ones
ggs models check-updates
ggs models check-updates --verify --json
ggs models update <name|#|all> --yes

# Verify GGUF files are complete (detects truncated/damaged downloads)
ggs check-models /var/lib/gguf-switchboard/models

# Save a Hugging Face token for gated models (also read from HF_TOKEN)
ggs add hf_token hf_...
```

`models pull` performs the complete workflow: fetches the repo tree, resolves `--quant` case-insensitively, streams the download with progress, validates the GGUF header, generates an alias, runs the fit planner to generate context_size/ngl/extra_args, probes the highest usable `-b`/`-ub` batch size against every endpoint shape for the model kind (unless `--no-probe`), and merges into `models.toml`. A successful pull refreshes a running gguf-switchboard server automatically. `models register` and `models register-all` run the same adaptive batch probe for newly registered models.

`models pull vllm` requires `config.json` and Safetensors weights. It downloads weights plus tokenizer/configuration files, detects AWQ/GPTQ/FP8-style quantization metadata when declared by the repository, probes the vLLM `--max-num-batched-tokens` ceiling across the model's endpoints (unless `--no-probe`), writes the vLLM source and launch options into the registry, and refreshes a running server. It never enables `trust_remote_code` automatically.

At runtime, a live request observer watches inference failures: when a request is rejected because the configured batch window is too small (including the router's embedding preflight and llama.cpp/vLLM "too large" errors), it estimates the payload's token demand, raises the model's batch limit, unloads the stale process, and persists the new value so the next request starts with the larger flags. The failed response carries `x-ggs-batch-adapted: <new-limit>`.

When an alias has both source types and no explicit backend pin, startup prefers vLLM if the Safetensors weights fit detected VRAM; otherwise it uses the GGUF source through llama.cpp.

## Model inventory and removal

```bash
# Numbered inventory of every GGUF file / Safetensors dir under the model dirs,
# with the registered alias (if any). Add --json for machine output.
ggs models list

# Delete by alias/name or by the number from `models list` — prompts for
# confirmation (add --yes to skip), removes the file/dir and the models.toml entry
ggs models delete qwen3-embedding-4b
ggs models delete 2 --yes
```

## Monitoring

### Structured Logging

Logs are emitted as JSON to stdout:

```json
{
    "timestamp": "2025-01-15T10:30:00.000Z",
    "level": "INFO",
    "message": "Model loaded and healthy",
    "model": "local-gemma-code",
    "elapsed_ms": 3420,
    "request_id": "abc-123"
}
```

Set `RUST_LOG` to control verbosity:

```bash
RUST_LOG=info          # Default
RUST_LOG=debug         # Verbose
RUST_LOG=gguf_switchboard=debug,tower_http=info  # Per-crate
```

### Metrics Page

Open **http://localhost:9090/swagger-ui/metrics.html** (or **Metrics** in the Swagger UI header) for charts of tokens, tokens/s and error rate over 1 hour, 24 hours, 7 days or 30 days. Filter by model with the dropdown or by clicking a row in the **By model** table. The page refreshes every 10 seconds unless you turn that off.

The same data is available as JSON:

| Endpoint | Parameters | Returns |
|----------|------------|---------|
| `GET /v1/metrics/summary` | `since` | Totals, median tokens/s, error rate, p50/p95 latency, and a per-model breakdown |
| `GET /v1/metrics/series` | `since`, `bucket`, `model` | Time buckets, oldest first; empty buckets are included |

- `since` — look-back window such as `1h`, `24h` (default) or `7d`; at most `90d`.
- `bucket` — bucket size such as `5m` or `1h`. When omitted, it is chosen to give about 96 points or fewer. Out-of-range sizes are adjusted; `bucket_secs` in the response is the size used.
- `model` — limits tokens and tokens/s to one model.

```bash
curl 'http://localhost:9090/v1/metrics/summary?since=24h'
curl 'http://localhost:9090/v1/metrics/series?since=7d&bucket=1h&model=YOUR_ALIAS'
```

How to read the numbers:

- **Error rate and latency cover all models**, even with a model filter. They count every `POST` to an inference endpoint; a status of 400 or above is an error.
- **Latency for streaming (SSE) responses is the time until response headers**, not the full stream.
- `requests` counts requests with recorded token usage; `http_requests` counts all inference requests, including failed ones.
- HTTP outcomes are kept for 30 days and tokens/s samples for 90 days. In a longer window, error rate and latency cover only the last 30 days.

### Prometheus Metrics

See [OpenAI API — Prometheus Metrics](api/openai-api.md#prometheus-metrics) for the full metrics reference.
