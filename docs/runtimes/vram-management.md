# VRAM Management

> [← Back to README](../../README.md)

GGUF Switchboard includes hardware-aware model fit planning and OOM fallback.

## VRAM detection

GGUF Switchboard detects available VRAM via nvidia-smi:

```toml
# config.toml — optional
vram_gb = 12
```

VRAM is detected as the sum of all GPUs. Set `vram_gb` only to override it, for example when you share VRAM with a display or other apps.

## Auto GPU layers (auto_ngl)

When `auto_ngl = true`, GGUF Switchboard automatically picks the number of GPU layers based on free VRAM and model size:

```toml
# config.toml
auto_ngl = true
```

## ModelFitPlanner

The ModelFitPlanner (on by default, `[fit]` section in `config.toml`) plans llama.cpp launches:

### What it does

- Before every model load, inspects GPU topology / free VRAM, model metadata, and requested context
- Produces a safe launch profile (context size, nGL, split mode, KV cache type)
- Caches known-good profiles to `model-profiles.json`

### Configuration

```toml
# config.toml
[fit]
enabled = true
vram_reserve_mb = 512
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

A system memory-pressure monitor unloads the resident model past a critical threshold:

```toml
# config.toml
[eviction]
memory_usage_threshold = 90
```

## Configuration reference

| Parameter | Description | Default |
|-----------|-------------|---------|
| `vram_gb` | Override of detected VRAM in GB | detected |
| `auto_ngl` | Auto-pick GPU layers | false |
| `fit.enabled` | Enable ModelFitPlanner | true |
| `fit.vram_reserve_mb` | VRAM reserved for system | 512 |
| `fit.max_attempts` | Max OOM fallback attempts | 5 |
| `fit.cache_profiles` | Cache embedding/reranker profiles | true |

## See also

- [Model Switching](model-switching.md) — switch behavior and strategies
- [Configuration](../getting-started/configuration.md) — full configuration reference
