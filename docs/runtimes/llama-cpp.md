# llama.cpp Runtime

> [← Back to README](../../README.md)

GGUF models are served through llama.cpp's `llama-server`.

## Overview

llama.cpp provides:

- Quantized model support (Q2_K through Q8_0)
- CPU/GPU offloading
- Flexible context sizing
- Broad hardware compatibility
- Embedding and reranking support

## Configuration

llama.cpp models are configured in `models.toml`:

```toml
[[models]]
alias = "qwen3.5-9b"
file = "Qwen3.5-9B-Q4_K_M.gguf"
display_name = "Qwen 3.5 9B"
kind = "chat"
enabled = true
priority = true
context_size = 32768
ngl = 999
backend = "llama.cpp"
```

### Key parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `context_size` | Maximum context length (pinning it overrides fit-planner sizing) | auto from VRAM |
| `ctx` | Context floor applied on top of sizing/fallback | none |
| `ngl` | GPU layers to offload (999 = all) | 999 |
| `mtp` | Multi-token prediction (`--spec-type draft-mtp`); auto-set when the GGUF has a drafting head, `false` disables | auto |
| `chat_template_file` | Path to a Jinja chat template passed as `--chat-template-file` | embedded template |
| `reasoning_format` | llama-server `--reasoning-format` value (`deepseek`, `none`, …) | none |
| `kv_cache_type` | Per-model KV cache type override (`q8_0`, `q4_0`, …) | fps16/auto |
| `batch_size` / `ubatch_size` | Logical batch (`-b`) and physical micro-batch (`-ub`), llama.cpp. All models are probed at `models pull`/`models register` time on an increasing ladder and the highest verified value is persisted. Embedding/reranker unprobed defaults: 2048. | 2048 for pooling; llama.cpp built-in (512 `-ub`) otherwise |
| `max_num_batched_tokens` | vLLM `--max-num-batched-tokens`; probe-selected for vLLM models. | vLLM default |
| `extra_args` | Additional llama-server flags | [] |

When a GGUF contains a drafting head, registration sets `mtp = true` and launches with `--spec-type draft-mtp --spec-draft-n-max 3 --parallel 1 -fa on`. Flags in `extra_args` win; if `llama-server` rejects MTP, the model is retried once without it.

### Context size

Context size determines how many tokens the model can process at once. Larger context sizes require more VRAM.

Context is sized from free VRAM at load; see [VRAM Management](vram-management.md). A per-model value pins the starting point.

Per-model override in `models.toml`:

```toml
[[models]]
alias = "my-model"
context_size = 32768
```

### GPU layers (ngl)

The `ngl` parameter controls how many model layers are offloaded to GPU:

- `ngl = 999` — offload all layers to GPU (default)
- `ngl = 0` — run on CPU only
- `ngl = 20` — offload first 20 layers to GPU

### Extra arguments

Additional llama-server flags can be passed via `extra_args`:

```toml
[[models]]
alias = "my-model"
extra_args = ["--jinja", "--chat-template-file", "/path/to/template.jinja"]
```

## ModelFitPlanner

The ModelFitPlanner (on by default, `[fit]` section in `config.toml`) plans llama.cpp launches:

- Before every model load, inspects GPU topology / free VRAM, model metadata, and requested context
- Produces a safe launch profile (context size, nGL, split mode, KV cache type)
- When a load does not fit, reduces it in three levels

See [VRAM Management](vram-management.md) for details.

## Health checks

llama.cpp exposes a health endpoint at `/health`. GGUF Switchboard polls this endpoint until the model is healthy or timeout.

## Troubleshooting

See [Model Loading Troubleshooting](../troubleshooting/model-loading.md) for common issues.
