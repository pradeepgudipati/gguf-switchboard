# Out of Memory Troubleshooting

> [← Back to README](../../README.md)

OOM errors, context reduction, and fallback strategies.

## OOM during weight loading

**Error:** `out of memory` / `cannot allocate` during weight loading

**Cause:** Model weights don't fit in VRAM.

**Solutions:**

1. Use a smaller quantization (e.g., Q4_K_M instead of Q6_K)
2. Use a smaller model
3. Enable auto_ngl to offload some layers to CPU
4. Rely on the on-by-default ModelFitPlanner for automatic fallback (see below)

## OOM during KV cache allocation

**Error:** `kv_cache` / `alloc` failure after weights loaded

**Cause:** Context size too large for remaining VRAM after weights.

**Solutions:**

1. Reduce context size in `models.toml`
2. Rely on the on-by-default ModelFitPlanner for automatic context reduction
3. Use a smaller model

## ModelFitPlanner fallback

ModelFitPlanner is on by default (`[fit] enabled = true`). When the planned launch fails for lack of memory or times out, it advances through three reduction levels:

1. Context at 75% of planned
2. Context at 50%, `q8_0` KV cache
3. Minimum context, `q8_0` KV, MTP off, and layers moved to CPU only if the weights still do not fit

Reductions are not persisted; the next load plans full size again. See [Configuration](../getting-started/configuration.md#modelfitplanner-fit-section).

```toml
# config.toml
[fit]
enabled = true   # default
```

## Memory-pressure eviction

A system memory-pressure monitor checks RAM usage every `memory_check_interval_secs` (default 30), warns past `memory_warning_threshold` (default 85%), and unloads the resident model past `memory_critical_threshold` (default 95%):

```toml
# config.toml
memory_warning_threshold = 85
memory_critical_threshold = 95
memory_check_interval_secs = 30
```

## See also

- [Model Loading](model-loading.md) — general loading troubleshooting
- [VRAM Management](../runtimes/vram-management.md) — fit planning details
