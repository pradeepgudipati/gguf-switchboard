# Full resource utilization

Status: approved. Date: 2026-12-04.

## Intent

On `pavan` (2× RTX 4090, about 48 GB), requests with 16k or more input tokens fail with 502, generation runs at about 38 tok/s, and much of the VRAM is unused. Switchboard should size itself to the hardware it finds, use the model's speed features without hand configuration, and recover from a configuration that does not fit.

Single-request speed matters more than serving several requests at once.

## Evidence

Measured on `pavan`, `Qwen3.8-27B-UD-Q6_K`, 32768 context, layer split, one run each, 65-token prompt, 1024 output tokens:

| Setup | tok/s | Prompt eval |
|---|---|---|
| No MTP | 39.9 | 275 ms |
| `--spec-type draft-mtp --spec-draft-n-max 3` | 73.9 (draft acceptance 0.53) | 509 ms |

Causes found in the code (the host's own config files have not been inspected):

- `deploy.sh` writes `vram_gb = 12` on every host, so large models get `-c 16384`.
- The fit planner is off by default and only shrinks from the requested context.
- Backend rejections are returned to the client as 502.

## Goals

1. VRAM comes from the hardware, not from a written constant.
2. Context is sized to fill the available VRAM.
3. MTP is turned on when a model is registered, if the GGUF has a drafting head.
4. A configuration that does not fit is reduced automatically, up to three levels, before the load fails.
5. Speed and VRAM use are visible per model.
6. The same shipped configuration works on `pavan` (2× RTX 4090) and on a single RTX 3060 12 GB, with no per-host edits.

## Non-goals

- A second `llama-server`, or loading an embedding model beside the chat model. The single resident model stays.
- vLLM changes, changing quantization, and changing the benchmark tool.

## Anti-goals

- Silently serving a model far slower or with far less context than planned.
- A temporary reduction becoming the permanent configuration.
- Overriding something the operator set in `extra_args`, or disabled.

## Approaches

| Approach | Trade-off |
|---|---|
| A. `llama.cpp` MTP, Q6_K split across both cards | Keeps the model file and quality. Needs a drafting head in the GGUF. |
| B. vLLM across both cards | Possibly faster. Different weights, slower switching, speed hard to predict. |
| C. Q4_K_M on one card | Simple. Only slightly faster, lower quality. |

**Chosen: A.** It measured 1.85× on `pavan` with no change of model file.

## Design

### Both hosts

Nothing host-specific is written into a shipped file. GPU count and VRAM are read at runtime, and every choice below follows from them.

| | 2× RTX 4090 (about 48 GB) | RTX 3060 (12 GB) |
|---|---|---|
| Split flags | Layer split across both cards | None (one GPU) |
| Context | Sized from free VRAM | Sized from free VRAM, so smaller |
| Weights larger than VRAM | Planned with some layers on CPU | Same, and more likely |
| MTP | On when the head is present | On only if it does not push more layers to CPU |

### 1. VRAM detection

- `vram_gb` becomes optional. Unset means the sum of all GPUs reported by `nvidia-smi`. A set value overrides detection, including the fit planner's capacity.
- With no `nvidia-smi` and no value set, assume 12 GB and log a warning.
- `deploy.sh` and the example configs stop writing `vram_gb` and `context_size`.
- On upgrade, `deploy.sh` removes `vram_gb = 12` when `nvidia-smi` works, and removes `context_size = 16384` from `[defaults]` in `models.toml`.
- Per-model `context_size` values are kept. Startup logs each one, since earlier fit runs may have written them and they cannot be told apart from operator choices.

### 2. Context sizing

- The fit planner is on by default for `llama.cpp` chat models. An explicit `[fit] enabled = false` still turns it off.
- With no per-model `context_size`, choose the largest context where weights, KV cache, draft context and reserve fit in free VRAM, capped at the model's own maximum.
- A per-model `context_size` is the starting value. The ladder below may reduce it for one load.
- The existing per-model `ctx` floor is never crossed.

### 3. MTP at registration

- Every registration path (discover, pull, rescan) reads the GGUF header for a drafting head and records `mtp = true` on the entry. Existing entries get it on the next rescan.
- `mtp = false` set by the operator is preserved and disables it.
- An MTP model launches with `--spec-type draft-mtp --spec-draft-n-max 3 --parallel 1`. Flags already in `extra_args` win.
- If `llama-server` rejects MTP (old build, unreadable head), retry once without it and log why. This retry does not count as a reduction level.

### 4. Reduction ladder

After the planned launch fails for lack of memory or times out:

| Level | Change |
|---|---|
| 1 | Context at 75% of planned |
| 2 | Context at 50%, KV cache `q8_0` |
| 3 | Minimum context, `q8_0`, MTP off, and layers moved to CPU only if the weights still do not fit |

- When the weights alone exceed VRAM, the planned launch already puts the extra layers on CPU. The levels reduce from there, and the log says the model is partly on CPU.
- If level 3 fails, the load fails. The message names the model, the VRAM needed and available, what was tried, and what to change. The existing rollback to the previous model still applies.
- When a preflight estimate shows a level cannot fit, it is skipped without spawning.
- A reduced load logs a warning and is reported as reduced in `/status`.
- Reductions are **not** written to `models.toml`. This replaces today's behavior, which persists them.
- A cached profile is reused only for the planned level, so a reduction caused by temporary VRAM pressure is retried at full size next load.

### 5. Visibility and errors

- At startup, log the detected GPUs and VRAM, and warn for any model whose estimate does not fit.
- Per model, log and export on `/metrics`: tok/s, draft acceptance when present, chosen context, and VRAM used after load.
- A prompt longer than the context returns 400 with the backend's message, streaming or not.

Unchanged: `ngl = 999` (all layers on GPU), embedding and reranker sizing, vLLM.

## Success criteria

- Benchmark rows at 16k and 32k input report `errors: 0`.
- Output speed at 2k and 8k is measured against the 75 tok/s target. The one run so far gave 73.9, so this is a target, not a pass condition.
- TTFT stays at or under 4 s.
- On an RTX 3060 12 GB with the same configuration: detected VRAM is 12 GB, a model that fits (for example an 8 GB GGUF or smaller) loads fully on the GPU, and a model that does not fit either loads reduced or fails with the message from section 4.
- On `pavan`, detected VRAM is the two cards' total, and the Qwen3.8 entry gets MTP without hand editing.

## Calls made while writing this (please check)

- The three level definitions. MTP is kept through level 2 because speed is the priority.
- `--parallel 1` applies only to MTP models.
- When memory is short, MTP is dropped before more layers go to CPU.
- Reductions are no longer persisted.
- The benchmark script is not in this repository, so its rows are run by hand on `pavan`.

## Left to the builder

- The KV cache and draft context memory estimates.
- The GGUF key used to detect the head (expected `<arch>.nextn_predict_layers`; confirm against the `pavan` file).
- Metric names, and how the 400 case is recognized.

## Open risks

- Nothing has been measured on an RTX 3060. Its behavior is covered by unit tests with simulated hardware until someone runs it there.
- Context larger than 32768 has not been loaded on `pavan`.
- The speed result is one coding prompt. Free-form text will likely draft less well.
