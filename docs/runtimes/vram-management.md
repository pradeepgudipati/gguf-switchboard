# VRAM Management

> [← Back to README](../../README.md)

GGUF Switchboard includes hardware-aware model fit planning and OOM fallback.

## VRAM detection

GGUF Switchboard detects available VRAM via nvidia-smi:

```toml
# config.toml — optional
vram_gb = 12
```

VRAM is detected per GPU via `nvidia-smi` and summed across all GPUs for aggregate capacity. Per-card usable budgets subtract `fit.vram_reserve_mb` from each card's free VRAM; cards with no usable budget are excluded from splits. Set `vram_gb` only to override total capacity, for example when you share VRAM with a display or other apps.

## Multi-GPU planning

The fit planner uses all detected GPUs' VRAM:

- `vram_gb` (when set) caps the aggregate budget and is distributed across the per-card usable budgets proportionally to each card's free memory.
- `fit.multi_gpu = "auto"` computes `--tensor-split` from post-reserve usable VRAM per card, not raw free memory. A GPU with zero usable budget gets weight `0`.
- llama.cpp's layer/tensor split is checked against each card's budget, not only the aggregate total.
- vLLM `--tensor-parallel-size` picks the smallest GPU prefix whose equal shard fits every card; `--gpu-memory-utilization` uses the minimum per-card free-after-reserve ratio so one busy card cannot be overcommitted.
- The vLLM registry fit gate for GPU-resident weights uses equal-shard capacity (`min(card_total) × GPU count`), while llama.cpp keeps the combined VRAM + system RAM capacity because layers can offload to CPU.

## Auto GPU layers (auto_ngl)

When `auto_ngl = true`, GGUF Switchboard automatically picks the number of GPU layers based on free VRAM summed across all GPUs and model size:

```toml
# config.toml
auto_ngl = true
```

## ModelFitPlanner

The ModelFitPlanner (on by default, `[fit]` section in `config.toml`) plans llama.cpp launches:

### What it does

- Before every model load, inspects GPU topology / free VRAM, model metadata, and requested context
- Produces a safe launch profile (context size, nGL, split mode, KV cache type)
- Caches known-good profiles for embedding and reranker models to `model-profiles.json`; chat models are planned afresh

### Configuration

```toml
# config.toml
[fit]
enabled = true
vram_reserve_mb = 2048
max_attempts = 5
cache_profiles = true
```

### OOM fallback ladder

The planned launch fills free VRAM. If it fails for lack of memory or times out:

1. Context at 75%
2. Context at 50%, `q8_0` KV cache
3. Minimum context, `q8_0` KV, MTP off, CPU layers only if the weights still do not fit

Reductions are not persisted. See [Configuration](../getting-started/configuration.md#modelfitplanner-fit-section).

### Profile caching

Embedding and reranker profiles are cached to `model-profiles.json`. Chat models are planned afresh at every load.

## Memory-pressure eviction

A system memory-pressure monitor checks RAM usage every `memory_check_interval_secs` (default 30), logs a warning past `memory_warning_threshold` (default 85%), and unloads the resident model past `memory_critical_threshold` (default 95%):

```toml
# config.toml
memory_warning_threshold = 85
memory_critical_threshold = 95
memory_check_interval_secs = 30
```

## Configuration reference

| Parameter | Description | Default |
|-----------|-------------|---------|
| `vram_gb` | Override of detected VRAM in GB | detected (sum of GPUs, fallback 12) |
| `auto_ngl` | Auto-pick GPU layers | false |
| `fit.enabled` | Enable ModelFitPlanner | true |
| `fit.vram_reserve_mb` | Per-GPU VRAM reserved for system/KV | 2048 |
| `fit.max_attempts` | Max OOM fallback attempts | 5 |
| `fit.cache_profiles` | Cache embedding/reranker profiles | true |
| `memory_warning_threshold` | RAM usage % that logs a warning | 85 |
| `memory_critical_threshold` | RAM usage % that unloads the resident model | 95 |
| `memory_check_interval_secs` | Seconds between RAM pressure checks | 30 |

## See also

- [Model Switching](model-switching.md) — switch behavior and strategies
- [Configuration](../getting-started/configuration.md) — full configuration reference
