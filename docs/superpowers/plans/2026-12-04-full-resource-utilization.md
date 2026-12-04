# Full Resource Utilization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Switchboard sizes `llama-server` from the detected hardware, turns on MTP by itself, reduces a load that does not fit, and shows speed and VRAM per model.

**Architecture:** VRAM is resolved once at config load. GGUF metadata gains the drafting-head and KV-shape fields. The existing `FitPlanner` gets a new ladder for non-pooling `llama.cpp` models (planned + 3 levels) and is on by default. Speed is read from the `llama-server` log that is already being drained.

**Tech Stack:** Rust 2024, tokio, axum, serde/toml, prometheus, bash (`deploy.sh`).

**Spec:** `docs/superpowers/specs/2026-12-04-full-resource-utilization-design.md`

## Global Constraints

- One shipped configuration works on 2× RTX 4090 and on one RTX 3060 12 GB. Nothing host-specific goes into a shipped file.
- Without `nvidia-smi` and without a set `vram_gb`: assume 12 GB and warn.
- MTP flags: `--spec-type draft-mtp --spec-draft-n-max 3 --parallel 1`. Flags already in `extra_args` win. `mtp = false` disables.
- Ladder: planned; L1 context 75%; L2 context 50% + KV `q8_0`; L3 minimum context + `q8_0` + MTP off + CPU layers only if weights do not fit. The `ctx` floor is never crossed.
- Reductions are never written to `models.toml`.
- Single resident model. Embedding, reranker and vLLM sizing are unchanged.
- Completion gate: `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo test`.
- Work on branch `feat/full-resource-utilization`, not `main`. Each commit message ends with the session's attribution line.

## Review Focus

1. GGUF without KV-shape keys (or `head_count_kv` stored as an array): sizing falls back to today's heuristic context, never 0 or the model maximum. (Task 3)
2. Operator's `extra_args` already holds `--spec-type`, `-np`, or `-c`: no duplicate flags, operator value survives every level. (Tasks 2, 4)
3. `nvidia-smi` present but printing `[N/A]` or failing: 12 GB fallback with a warning, no panic and no 0 GB. (Task 1)
4. `ctx` floor higher than what fits: the load fails with the message; the floor is not lowered. (Task 4)
5. Upgrade where the operator really set `vram_gb = 8` or a per-model `context_size`: `deploy.sh` leaves both alone. (Task 7)

---

### Task 1: VRAM detection

**Files:**
- Modify: `src/config/mod.rs` (`vram_gb` field ~40, `default_vram_gb` ~267, `Config::load`), `src/fit.rs` (`HardwareSummary`), `src/scheduler/mod.rs:1342,1652`, `src/config/models_cmd.rs:~1296`
- Test: inline `#[cfg(test)]` in `config/mod.rs` and `fit.rs`

**Interfaces:**
- Produces: `Config.vram_gb: u32` (serde default `0` = auto; resolved to a non-zero value before `resolve_models`); `Config.vram_override: Option<u32>` (`#[serde(skip)]`, the operator's value).
- Produces: `pub fn resolve_vram_gb(configured: u32, detected_total_mb: Option<u64>) -> (u32, Option<u32>)` returning `(effective, override)`.
- Produces: `HardwareSummary::probe_with_override(vram_gb: u32, vram_override: Option<u32>) -> Self` and `fn apply_override(&mut self, gb: u32)`.

- [ ] **Step 1: Write failing tests**

```rust
#[test]
fn vram_is_detected_when_unset() {
    assert_eq!(resolve_vram_gb(0, Some(49128)), (48, None));
    assert_eq!(resolve_vram_gb(0, Some(12288)), (12, None));
}
#[test]
fn set_vram_overrides_detection() {
    assert_eq!(resolve_vram_gb(8, Some(49128)), (8, Some(8)));
}
#[test]
fn vram_falls_back_to_12_without_detection() {
    assert_eq!(resolve_vram_gb(0, None), (12, None));
    assert_eq!(resolve_vram_gb(0, Some(0)), (12, None));
}
#[test]
fn override_caps_capacity_and_keeps_used() {
    let mut hw = dual_gpu_hardware();
    let used = hw.total_vram_mb - hw.free_vram_mb;
    hw.apply_override(16);
    assert_eq!(hw.total_vram_mb, 16 * 1024);
    assert_eq!(hw.free_vram_mb, (16 * 1024u64).saturating_sub(used));
}
```

- [ ] **Step 2:** Run `cargo test vram` and `cargo test override_caps`. Expected: compile failure, functions missing.
- [ ] **Step 3: Implement.** Round MB to the nearest GB. Detection is `gpu::total_vram_mb()`. Call `resolve_vram_gb` in `Config::load` before `resolve_models`; log the effective value and its source, and `warn!` on the 12 GB fallback. Replace the three `HardwareSummary::probe` callers (including the literal `probe(12)`) so the override applies.
- [ ] **Step 4:** Run `cargo test`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(config): detect VRAM from nvidia-smi when vram_gb is unset`

### Task 2: Drafting-head detection and MTP flags

**Files:**
- Modify: `src/config/models_registry.rs` (`GgufMetadata`, `inspect_gguf_metadata`, `RegistryEntry` + `Default` + literals, `merge_registry_entry`, `discover_with_merge`, `rescan`, `expand`), `src/config/models_cmd.rs` (pull registration), `src/config/mod.rs` (`ModelConfig`)

**Interfaces:**
- Produces: `GgufMetadata.nextn_predict_layers: Option<u64>`, `head_count_kv: Option<u64>`, `head_count: Option<u64>`, `embedding_length: Option<u64>`, `key_length: Option<u64>`, `value_length: Option<u64>`.
- Produces: `RegistryEntry.mtp: Option<bool>` (skip-serialize when `None`).
- Produces: `ModelConfig.mtp: bool` (switchboard added the MTP flags), `ModelConfig.context_auto: bool` (no per-model `context_size` and no context flag in `extra_args`), `ModelConfig.kv_bytes_per_token: Option<u64>` (f16).
- Produces: `fn kv_bytes_per_token(meta: &GgufMetadata) -> Option<u64>` = `block_count * head_count_kv * (key_len + value_len) * 2`, where a missing key/value length is `embedding_length / head_count`.

- [ ] **Step 1: Confirm the key.** Ask the user to run on `pavan`, or run where a Qwen3.8 GGUF exists: `strings -n 8 <file>.gguf | grep -m3 nextn_predict_layers`. Expected: `<arch>.nextn_predict_layers`. If the key differs, stop and update this task.
- [ ] **Step 2: Write failing tests.** Extend the GGUF fixture builder near `models_registry.rs:2608`.

```rust
// reads_nextn_and_kv_shape: fixture with block_count=64, head_count_kv=4,
// key_length=128, value_length=128, nextn_predict_layers=1
assert_eq!(meta.nextn_predict_layers, Some(1));
assert_eq!(kv_bytes_per_token(&meta), Some(64 * 4 * 256 * 2));
// kv_shape_missing_returns_none: no head_count_kv (and an array-valued one)
assert_eq!(kv_bytes_per_token(&meta), None);
// expand_adds_mtp_flags_for_head
assert!(args.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "3"]));
assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
assert!(cfg.mtp);
// mtp_false_disables, no_head_no_flags
assert!(!args.iter().any(|a| a == "--spec-type"));
// operator_flags_win: extra_args = ["-np","4"]
assert!(!args.iter().any(|a| a == "--parallel"));
// operator_spec_type_left_alone: extra_args = ["--spec-type","ngram-simple"]
assert_eq!(args.iter().filter(|a| *a == "--spec-type").count(), 1);
assert!(!cfg.mtp);
// discover_records_mtp_and_keeps_operator_false
assert_eq!(entry.mtp, Some(true));
assert_eq!(rediscovered_with_false.mtp, Some(false));
```

- [ ] **Step 3:** Run `cargo test mtp`. Expected: FAIL.
- [ ] **Step 4: Implement.** Effective MTP = `entry.mtp.unwrap_or(head present)`, so existing entries work before a rescan; embedding and reranker kinds never get it. Discover, rescan and pull set `mtp = Some(true)` when the head is present and the field is `None`. Also add `-fa on` with the MTP flags when no `-fa`/`--flash-attn` is given.
- [ ] **Step 5:** Run `cargo test`. Expected: PASS.
- [ ] **Step 6: Commit** `feat(registry): enable MTP for GGUFs with a drafting head`

### Task 3: Context sized from memory

**Files:**
- Modify: `src/fit.rs`
- Test: inline in `fit.rs`

**Interfaces:**
- Consumes: `ModelConfig.{mtp, context_auto, kv_bytes_per_token}`.
- Produces: `ModelSummary` fields `mtp: bool`, `context_auto: bool`, `kv_bytes_per_token: Option<u64>` and builder `with_sizing(mtp, context_auto, kv_bytes_per_token)`.
- Produces: `const MTP_RESERVE_MB: u64 = 1536;`
- Produces: `fn planned_load(hw: &HardwareSummary, model: &ModelSummary, config: &FitConfig) -> (u32 /*ctx*/, u32 /*ngl*/, bool /*mtp*/)`.

Rules: reserve = `vram_reserve_mb` × max(1, GPU count). usable = free − reserve. If weights fit but weights + MTP reserve do not, MTP is off. If weights exceed usable, MTP is off and `ngl = layers * usable / weights`. With `context_auto` and KV bytes known: context = `(usable − weights − mtp reserve) / bytes_per_token`, rounded down to a multiple of 4096, capped at `max_context_from_gguf`, floored at max(4096, `ctx` floor). Otherwise keep `requested_context`.

- [ ] **Step 1: Write failing tests** with a model of `file_size_mb = 22_000`, `kv_bytes_per_token = Some(262_144)`, `max_context = 262_144`, hardware of 2 × 24564 MB free:

```rust
// usable = 49128 - 4096 = 45032; (45032 - 22000 - 1536) MB / 0.25 MB = 85984
assert_eq!(planned_load(&dual_4090(), &m, &cfg), (81920, 999, true));
// 3060 (12288 MB), 8000 MB model: (12288-2048-8000-1536)/0.25 = 2816 -> floor 4096
assert_eq!(planned_load(&rtx3060(), &small, &cfg), (4096, 999, true));
// 3060, 9000 MB model: weights fit, MTP does not -> mtp off
assert!(!planned_load(&rtx3060(), &mid, &cfg).2);
// 3060, 22000 MB model: CPU offload, no MTP
let (_, ngl, mtp) = planned_load(&rtx3060(), &m, &cfg);
assert!(ngl < 65 && !mtp);
// no KV shape -> requested context unchanged
assert_eq!(planned_load(&dual_4090(), &no_kv, &cfg).0, no_kv.requested_context);
// pinned context_size (context_auto = false) -> unchanged
assert_eq!(planned_load(&dual_4090(), &pinned, &cfg).0, 49152);
// single GPU never gets split flags
assert!(FitPlanner::new(rtx3060(), small, cfg).current_plan().split_mode.is_none());
```

- [ ] **Step 2:** Run `cargo test planned_load`. Expected: FAIL.
- [ ] **Step 3: Implement `planned_load`.** Pure arithmetic, no probing.
- [ ] **Step 4:** Run `cargo test planned_load`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(fit): size context from free VRAM`

### Task 4: Three-level ladder, on by default, nothing persisted

**Files:**
- Modify: `src/fit.rs` (`FitPlan`, `build_fallback_ladder`, `apply_plan_to_args`, `default_fit_enabled`, `Default`), `src/load_failure.rs`, `src/scheduler/mod.rs` (`load_model_with_fit_planner`, legacy path), `src/config/models_registry.rs` (remove `persist_fit_params`, `persist_effective_ngl` and their tests), `src/config/mod.rs` (`RuntimeProfile`)

**Interfaces:**
- Consumes: `planned_load` (Task 3).
- Produces: `FitPlan.mtp: bool` (`#[serde(default)]`), `FitPlan.level: u8` (`#[serde(default)]`, 0 = planned).
- Produces: `FitPlanner::drop_mtp(&mut self) -> bool` (turns MTP off on the current and later plans; false if already off).
- Produces: `pub fn is_mtp_rejection(message: &str, stderr: &str) -> bool` in `load_failure.rs`; false for any OOM.

`build_fallback_ladder` keeps the current code for pooling models and gets a new branch for the rest. Level context: L1 = 75%, L2 = 50% of planned, L3 = minimum; all clamped to max(4096, floor). A level whose estimate does not fit is skipped, but L3 is always attempted. `apply_plan_to_args` removes `--spec-type`, `--spec-draft-n-max` and `--parallel 1` only when the model's MTP flags were added by switchboard and `plan.mtp` is false.

- [ ] **Step 1: Write failing tests**

```rust
// ladder_has_planned_plus_three_levels (planned ctx 81920)
assert_eq!(levels, [0, 1, 2, 3]);
assert_eq!(ctxs, [81920, 61440, 40960, 4096]);
assert_eq!(kv, [None, None, Some("q8_0"), Some("q8_0")]);
assert_eq!(mtp, [true, true, true, false]);
// ctx_floor_is_never_crossed (floor 32768)
assert!(planner.all_plans().iter().all(|p| p.context_size >= 32768));
// level3_keeps_gpu_layers_when_weights_fit
assert_eq!(last.ngl, 999);
// removing_mtp_strips_only_switchboard_flags
assert!(!args.contains(&"--spec-type".into()));
assert!(operator_args_after.contains(&"ngram-simple".into()));
// mtp_rejection_detected_but_not_for_oom
assert!(is_mtp_rejection("exit", "error: invalid argument: --spec-type"));
assert!(!is_mtp_rejection("exit", "cudaMalloc failed: out of memory (mtp draft)"));
// fit_is_enabled_by_default
assert!(FitConfig::default().enabled);
```

Add to `tests/scheduler_switch.rs`, using its fake backend: `reduced_load_does_not_modify_models_toml` (file bytes identical after a load that succeeds at level 1; `/status` profile source is `auto-fit-reduced`) and `exhausted_ladder_reports_what_was_tried` (error contains the model id, `level 3`, the available VRAM in MB, and `context_size`).

- [ ] **Step 2:** Run `cargo test ladder` and `cargo test --test scheduler_switch`. Expected: FAIL.
- [ ] **Step 3: Implement.** In the load loop: on an MTP rejection call `drop_mtp()` and retry the same level once, with a warning. The legacy path (fit explicitly off) does the same MTP retry. Cache a profile only when `level == 0`, and append `:v2:mtp={bool}` to the chat model fingerprint so old entries are ignored. Final error: `Model '{id}' does not fit: tried planned and levels 1-3; {free} MB VRAM free, about {needed} MB needed. Use a smaller quant or model, or lower context_size / ctx.` Warn when a loaded plan has `level > 0` or `ngl < 999`.
- [ ] **Step 4:** Update the old chat-ladder tests to the new ladder (do not weaken embedding tests). Run `cargo test`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(scheduler): reduce non-fitting loads in three levels without persisting`

### Task 5: Context overflow returns 400

**Files:**
- Modify: `src/backend/llama_cpp.rs:75-120`
- Test: inline

**Interfaces:**
- Produces: `fn backend_status_error(status: reqwest::StatusCode, body: &str) -> RuntimeError`, used by both forward paths.

- [ ] **Step 1: Write failing tests**

```rust
let e = backend_status_error(StatusCode::BAD_REQUEST,
    r#"{"error":{"type":"exceed_context_size_error","message":"request (40000 tokens) exceeds the available context size (32768 tokens)"}}"#);
assert!(matches!(e, RuntimeError::InvalidRequest(ref m) if m.contains("40000 tokens")));
let e = backend_status_error(StatusCode::INTERNAL_SERVER_ERROR, "boom");
assert!(matches!(e, RuntimeError::BackendError(_)));
```

- [ ] **Step 2:** Run `cargo test backend_status_error`. Expected: FAIL.
- [ ] **Step 3: Implement.** Map to `InvalidRequest` only for a 400 whose body has `exceed_context_size_error` or `exceeds the available context size`.
- [ ] **Step 4:** Run `cargo test`. Expected: PASS.
- [ ] **Step 5: Commit** `fix(proxy): return 400 for prompts over the context size`

### Task 6: Visibility

**Files:**
- Create: `src/backend/timings.rs`
- Modify: `src/backend/mod.rs`, `src/backend/llama_cpp.rs:~165` (stderr reader), `src/metrics/mod.rs`, `src/scheduler/mod.rs`

**Interfaces:**
- Produces: `pub enum LogTiming { GenTokensPerSec(f64), DraftAcceptance(f64) }` and `pub fn parse_timing_line(line: &str) -> Option<LogTiming>`.
- Produces gauges, label `model`: `gguf_model_tokens_per_second`, `gguf_model_draft_acceptance_ratio`, `gguf_model_context_size`, `gguf_model_vram_used_mb`.

- [ ] **Step 1: Write failing tests** with lines captured on `pavan`

```rust
assert!(matches!(parse_timing_line("0.25 I slot print_timing: id  0 | task 0 |        eval time =   13837.04 ms /  1024 tokens (   13.53 ms per token,    73.93 tokens per second)"),
    Some(LogTiming::GenTokensPerSec(v)) if (v - 73.93).abs() < 0.001));
assert!(matches!(parse_timing_line("... draft acceptance = 0.52561 (  626 accepted /  1191 generated), mean len =  2.58"),
    Some(LogTiming::DraftAcceptance(v)) if (v - 0.52561).abs() < 1e-6));
assert!(parse_timing_line("... prompt eval time =     508.68 ms /    65 tokens ( 7.83 ms per token, 127.78 tokens per second)").is_none());
```

- [ ] **Step 2:** Run `cargo test timing`. Expected: FAIL.
- [ ] **Step 3: Implement.** The stderr reader sets the gauges and `info!`-logs each value. After a successful load, set context and summed `used_mb` gauges and log them. In `Scheduler::start_watchers`, log detected GPUs once, then each per-model `context_size` and a warning for each model whose weights exceed usable VRAM.
- [ ] **Step 4:** Run `cargo test`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(metrics): report per-model speed, draft acceptance and VRAM`

### Task 7: Deploy, shipped configs, docs

**Files:**
- Create: `scripts/config-migrate-lib.sh`, `scripts/test-config-migrate.sh`
- Modify: `deploy.sh` (`write_system_config` ~548, fallback `models.toml` ~830), `config.example.toml`, `models.example.toml`, `docs/getting-started/configuration.md`, `docs/COMPATIBILITY.md`, `docs/architecture/overview.md`, `CHANGELOG.md`

**Interfaces:**
- Produces: `migrate_vram_gb <config.toml>` (removes only an exact `vram_gb = 12` line) and `migrate_default_context <models.toml>` (removes only `context_size = 16384` inside `[defaults]`).

- [ ] **Step 1: Write the failing script test**, in the style of `scripts/test-runtime-updates.sh`: fixtures asserting `vram_gb = 12` is removed; `vram_gb = 8` stays; `[defaults] context_size = 16384` is removed; a `[[models]] context_size = 16384` stays.
- [ ] **Step 2:** Run `bash scripts/test-config-migrate.sh`. Expected: FAIL, library missing.
- [ ] **Step 3: Implement** the library; source it in `deploy.sh`; call `migrate_vram_gb` only when `nvidia-smi -L` succeeds. Stop writing `vram_gb` and `context_size` in `deploy.sh` and both examples. Set `[fit] enabled = true` in `config.example.toml`. `deploy.sh` must leave an existing explicit `[fit] enabled = false` alone, and print a note naming it.
- [ ] **Step 4:** Run `bash scripts/test-config-migrate.sh && bash -n deploy.sh && cargo test`. Expected: PASS.
- [ ] **Step 5: Update docs** for auto VRAM, auto context, `mtp`, the ladder, the new metrics and the 400.
- [ ] **Step 6: Run the completion gate** from Global Constraints. Expected: all clean.
- [ ] **Step 7: Commit** `feat(deploy): ship host-independent defaults`

### Task 8: Verify on `pavan` (user runs)

- [ ] Run `./deploy.sh`. Expected log: 48 GB detected, Qwen3.8 loaded with MTP, a context above 32768.
- [ ] Run the benchmark's 2k, 8k, 16k and 32k rows. Expected: `errors: 0`; TTFT ≤ 4 s; record tok/s against the 75 target.
- [ ] If the load reduces below level 0, send the log: the KV or MTP estimate needs correcting.
- [ ] On an RTX 3060, when available: same shipped config, 12 GB detected.
