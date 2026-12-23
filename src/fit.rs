//! ModelFitPlanner — hardware-aware preflight planning with bounded fallback ladder.
//!
//! Before every model load, the planner inspects GPU topology / free VRAM, model
//! metadata, and requested context, then produces a [`FitPlan`] that is safe to
//! attempt.  On OOM the planner advances through a bounded degradation sequence:
//!
//! 1. Requested context + default KV + auto-fit GPU
//! 2. Requested context + Q8 KV  + auto-fit GPU
//! 3. 75 % context  + Q8 KV  + auto-fit GPU
//! 4. 50 % context  + Q8 KV  + auto-fit GPU
//! 5. 25 % context  + Q8 KV  + reduced GPU offload
//!
//! The minimum context is clamped to the configured floor (default 4096).

use std::fmt;

use tracing::{debug, info, warn};

use crate::gpu::GpuDeviceInfo;

// ── Configuration types (simplified; real values come from Config) ────────────

/// Fit-related configuration, deserialized from the `[fit]` TOML section.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct FitConfig {
    #[serde(default = "default_fit_enabled")]
    pub enabled: bool,
    #[serde(default = "default_vram_reserve_mb")]
    pub vram_reserve_mb: u32,
    #[serde(default = "default_multi_gpu")]
    pub multi_gpu: String,
    #[serde(default = "default_split_mode")]
    pub split_mode: String,
    #[serde(default)]
    pub max_attempts: u32,
    #[serde(default = "default_true")]
    pub cache_profiles: bool,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            enabled: default_fit_enabled(),
            vram_reserve_mb: default_vram_reserve_mb(),
            multi_gpu: default_multi_gpu(),
            split_mode: default_split_mode(),
            max_attempts: 5,
            cache_profiles: true,
        }
    }
}

impl FitConfig {
    /// KV cache fallback types (hard-coded for now; could be made configurable).
    pub fn kv_fallback_types(&self) -> Vec<String> {
        vec!["q8_0".to_string()]
    }

    /// Context reduction step ratios.
    pub fn context_steps(&self) -> Vec<f64> {
        vec![1.0, 0.75, 0.5, 0.25]
    }

    /// Minimum context size floor.
    pub fn context_minimum(&self) -> u32 {
        4096
    }
}

fn default_fit_enabled() -> bool {
    true
}
fn default_vram_reserve_mb() -> u32 {
    2048
}
fn default_multi_gpu() -> String {
    "auto".to_string()
}
fn default_split_mode() -> String {
    "layer".to_string()
}
fn default_true() -> bool {
    true
}

// ── Hardware ─────────────────────────────────────────────────────────────────

/// Snapshot of the machine's GPU and RAM state at a point in time.
#[derive(Debug, Clone)]
pub struct HardwareSummary {
    pub gpus: Vec<GpuDeviceInfo>,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub system_ram_mb: u64,
    pub hardware_fingerprint: String,
    /// Operator-supplied aggregate VRAM cap in MB, when `vram_gb` was set.
    /// Kept separately so per-GPU budgets can distribute the cap without
    /// rewriting the physical `gpus` telemetry.
    pub vram_override_mb: Option<u64>,
}

impl HardwareSummary {
    /// Probe the current hardware state.
    ///
    /// `vram_gb` is the fallback VRAM capacity when nvidia-smi is unavailable.
    pub fn probe(vram_gb: u32) -> Self {
        let gpus = crate::gpu::probe_all_gpus();
        let fallback_mb = if gpus.is_empty() {
            capacity_without_nvidia(has_non_nvidia_accelerator(), vram_gb)
        } else {
            0
        };
        let total_vram_mb = if gpus.is_empty() {
            fallback_mb
        } else {
            gpus.iter().map(|g| g.total_mb).sum()
        };
        let free_vram_mb = if gpus.is_empty() {
            fallback_mb
        } else {
            gpus.iter().map(|g| g.free_mb).sum()
        };
        let system_ram_mb = crate::memory::check_memory()
            .map(|s| s.total_mb)
            .unwrap_or(0);
        let hardware_fingerprint = compute_hardware_fingerprint(&gpus, total_vram_mb);

        Self {
            gpus,
            total_vram_mb,
            free_vram_mb,
            system_ram_mb,
            hardware_fingerprint,
            vram_override_mb: None,
        }
    }

    /// Probe, then apply the operator's `vram_gb` if they set one.
    pub fn probe_with_override(vram_gb: u32, vram_override: Option<u32>) -> Self {
        let mut hardware = Self::probe(vram_gb);
        if let Some(gb) = vram_override {
            hardware.apply_override(gb);
        }
        hardware
    }

    /// Replace total capacity with `gb`, keeping the VRAM already in use.
    fn apply_override(&mut self, gb: u32) {
        let used_mb = self.total_vram_mb.saturating_sub(self.free_vram_mb);
        self.total_vram_mb = u64::from(gb) * 1024;
        self.free_vram_mb = self.total_vram_mb.saturating_sub(used_mb);
        self.vram_override_mb = Some(self.total_vram_mb);
        self.hardware_fingerprint = compute_hardware_fingerprint(&self.gpus, self.total_vram_mb);
    }

    /// Per-GPU usable MB in the same order as `self.gpus`, after applying the
    /// reserve to each card and distributing any `vram_gb` override cap
    /// proportionally to each card's currently available memory.
    pub fn usable_gpu_mb_per_gpu(&self, reserve_mb: u32) -> Vec<u64> {
        if self.gpus.is_empty() {
            return Vec::new();
        }
        let physical_free: Vec<u64> = self
            .gpus
            .iter()
            .map(|gpu| {
                if gpu.total_mb > 0 {
                    gpu.free_mb.min(gpu.total_mb)
                } else {
                    gpu.free_mb
                }
            })
            .collect();
        let physical_free_sum: u64 = physical_free.iter().copied().sum();
        let allowed_free = match self.vram_override_mb {
            Some(cap) => {
                let used_mb: u64 = self
                    .gpus
                    .iter()
                    .map(|gpu| gpu.used_mb.min(gpu.total_mb))
                    .sum();
                physical_free_sum.min(cap.saturating_sub(used_mb))
            }
            None => physical_free_sum,
        };
        let reserve = u64::from(reserve_mb);
        physical_free
            .into_iter()
            .map(|available| {
                let capped = if self.vram_override_mb.is_some() && physical_free_sum > 0 {
                    let scaled = u128::from(available) * u128::from(allowed_free)
                        / u128::from(physical_free_sum);
                    u64::try_from(scaled).unwrap_or(u64::MAX)
                } else {
                    available
                };
                capped.saturating_sub(reserve)
            })
            .collect()
    }

    /// Per-GPU usable budgets, dropping cards with no usable memory.
    pub fn usable_gpu_budgets(&self, reserve_mb: u32) -> Vec<crate::gpu::GpuBudget> {
        if self.gpus.is_empty() {
            let usable = self.free_vram_mb.saturating_sub(u64::from(reserve_mb));
            if usable == 0 {
                return Vec::new();
            }
            return vec![crate::gpu::GpuBudget {
                index: 0,
                name: "VRAM".to_string(),
                total_mb: self.total_vram_mb,
                free_mb: self.free_vram_mb,
                usable_mb: usable,
            }];
        }
        let per_gpu = self.usable_gpu_mb_per_gpu(reserve_mb);
        self.gpus
            .iter()
            .zip(per_gpu)
            .filter(|(_, usable)| *usable > 0)
            .map(|(gpu, usable)| crate::gpu::GpuBudget {
                index: gpu.index,
                name: gpu.name.clone(),
                total_mb: gpu.total_mb,
                free_mb: if gpu.total_mb > 0 {
                    gpu.free_mb.min(gpu.total_mb)
                } else {
                    gpu.free_mb
                },
                usable_mb: usable,
            })
            .collect()
    }

    /// Usable VRAM budget after subtracting the safety reserve from each card.
    pub fn usable_vram_mb(&self, reserve_mb: u32) -> u64 {
        if self.gpus.is_empty() {
            return self.free_vram_mb.saturating_sub(u64::from(reserve_mb));
        }
        self.usable_gpu_mb_per_gpu(reserve_mb).into_iter().sum()
    }

    /// Capacity usable by an equal-shard GPU backend (vLLM tensor parallel):
    /// every card gets an equal share, so the smallest card bounds the total.
    /// With a `vram_gb` cap, the cap also bounds the total.
    pub fn gpu_resident_capacity_mb(&self) -> u64 {
        if self.gpus.is_empty() {
            return self.total_vram_mb;
        }
        let min_card = self.gpus.iter().map(|gpu| gpu.total_mb).min().unwrap_or(0);
        let equal_shard = min_card.saturating_mul(self.gpus.len() as u64);
        let physical_sum: u64 = self.gpus.iter().map(|gpu| gpu.total_mb).sum();
        match self.vram_override_mb {
            Some(cap) => equal_shard.min(cap),
            None => equal_shard.min(physical_sum),
        }
    }

    /// True when there is no GPU of any kind (and no `vram_gb` saying otherwise).
    pub fn is_cpu_only(&self) -> bool {
        self.gpus.is_empty() && self.total_vram_mb == 0
    }

    /// True when more than one GPU is detected.
    pub fn is_multi_gpu(&self) -> bool {
        self.gpus.len() > 1
    }
}

/// GPUs `nvidia-smi` does not report: Apple Metal, AMD/Intel (DRM render
/// nodes), or an NVIDIA card whose tooling is broken.
fn has_non_nvidia_accelerator() -> bool {
    if cfg!(not(target_os = "linux")) {
        return true;
    }
    let exists = |path: &str| std::path::Path::new(path).exists();
    exists("/dev/kfd")
        || exists("/proc/driver/nvidia")
        || std::fs::read_dir("/dev/dri").is_ok_and(|entries| {
            entries
                .flatten()
                .any(|e| e.file_name().to_string_lossy().starts_with("renderD"))
        })
}

/// Assumed VRAM when `nvidia-smi` reports nothing: none on a CPU-only host.
fn capacity_without_nvidia(accelerator: bool, vram_gb: u32) -> u64 {
    if accelerator {
        u64::from(vram_gb.max(1)) * 1024
    } else {
        0
    }
}

fn compute_hardware_fingerprint(gpus: &[GpuDeviceInfo], total_vram_mb: u64) -> String {
    if gpus.is_empty() {
        return format!("cpu-{total_vram_mb}mb");
    }
    // Group by name → count, then format as "2xRTX4090-24564"
    let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for g in gpus {
        *counts.entry(&g.name).or_insert(0) += 1;
    }
    let mut parts = Vec::new();
    for (name, count) in &counts {
        // Shorten name: take last token (e.g. "RTX 4090" from "NVIDIA GeForce RTX 4090")
        let short = name.split_whitespace().last().unwrap_or(name);
        parts.push(format!("{count}x{short}"));
    }
    format!("{}-{}", parts.join("+"), total_vram_mb)
}

// ── Model metadata ───────────────────────────────────────────────────────────

/// Metadata extracted from the GGUF file and registry for fit planning.
#[derive(Debug, Clone)]
pub struct ModelSummary {
    pub file_path: String,
    pub file_size_mb: u64,
    pub block_count: Option<u32>,
    pub architecture: Option<String>,
    pub max_context_from_gguf: Option<u32>,
    pub requested_context: u32,
    pub model_fingerprint: String,
    pub ngl_pinned: bool,
    pub pinned_ngl: Option<u32>,
    /// Model kind: "chat", "embedding", "reranker", "coder", "vision", etc.
    /// Used to apply kind-specific optimizations (e.g., batch sizes for
    /// embedding/reranker pooling models).
    pub kind: Option<String>,
    /// Minimum context size this model must always keep, even after VRAM-
    /// pressure fallback reduces context for other models (`RegistryEntry.ctx`).
    /// `None` means no per-model floor beyond the existing global minimum.
    pub context_floor: Option<u32>,
    /// Switchboard added MTP flags for this model.
    pub mtp: bool,
    /// Context is switchboard's to size (not pinned by the operator).
    pub context_auto: bool,
    /// f16 KV-cache bytes per context token, when the GGUF shape is known.
    pub kv_bytes_per_token: Option<u64>,
    /// Explicit/probed batch size from the registry (`-b`). Pooling models use
    /// these directly instead of the VRAM tier defaults.
    pub pinned_batch_size: Option<u32>,
    /// Explicit/probed physical micro-batch from the registry (`-ub`).
    pub pinned_ubatch_size: Option<u32>,
}

/// Parse a llama.cpp split shard filename into `(prefix, index, total)`.
fn parse_split_shard_name(name: &str) -> Option<(&str, usize, usize)> {
    if name.len() <= 5 || !name[name.len() - 5..].eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let stem = &name[..name.len() - 5];
    let (before_total, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = before_total.rsplit_once('-')?;
    let index = index.parse::<usize>().ok()?;
    let total = total.parse::<usize>().ok()?;
    (!prefix.is_empty() && index > 0 && total > 0 && index <= total)
        .then_some((prefix, index, total))
}

/// Size of a GGUF on disk, summing every sibling shard when `path` is part of
/// a complete llama.cpp split set (`model-00001-of-00002.gguf` etc.).
///
/// The fit planner needs the whole model's size; reading only shard 1 makes a
/// split model look far smaller than it is (e.g. Unsloth UD quants split off
/// the Engram table into a second shard).
pub fn path_size_bytes_including_split_shards(path: &std::path::Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    let own_len = meta.len();
    if !meta.is_file() {
        return Some(own_len);
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Some(own_len);
    };
    let Some((prefix, _, total)) = parse_split_shard_name(name) else {
        return Some(own_len);
    };
    if total > 4096 {
        return Some(own_len);
    }
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Some(own_len);
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return Some(own_len);
    };
    let mut sizes = vec![None; total + 1];
    for entry in entries.flatten() {
        let entry_path = entry.path();
        let Some(entry_name) = entry_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some((entry_prefix, index, entry_total)) = parse_split_shard_name(entry_name) else {
            continue;
        };
        if entry_prefix != prefix || entry_total != total {
            continue;
        }
        if let Ok(entry_meta) = entry.metadata()
            && entry_meta.is_file()
        {
            sizes[index] = Some(entry_meta.len());
        }
    }
    if sizes[1..].iter().all(Option::is_some) {
        let mut total_bytes = 0_u64;
        for size in sizes.into_iter().flatten() {
            total_bytes = total_bytes.saturating_add(size);
        }
        Some(total_bytes)
    } else {
        Some(own_len)
    }
}

impl ModelSummary {
    /// Build a ModelSummary from a file path and metadata already available in
    /// ModelConfig / GgufMetadata.
    pub fn from_file(
        file_path: &str,
        block_count: Option<u32>,
        architecture: Option<String>,
        max_context_from_gguf: Option<u32>,
        requested_context: u32,
        ngl_pinned: bool,
        pinned_ngl: Option<u32>,
    ) -> Self {
        let file_size_mb = path_size_bytes_including_split_shards(std::path::Path::new(file_path))
            .map(|bytes| bytes / (1024 * 1024))
            .unwrap_or(0);
        let file_name = std::path::Path::new(file_path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| file_path.to_string());
        let model_fingerprint = format!("{file_name}:{file_size_mb}");

        Self {
            file_path: file_path.to_string(),
            file_size_mb,
            block_count,
            architecture,
            max_context_from_gguf,
            requested_context,
            model_fingerprint,
            ngl_pinned,
            pinned_ngl,
            kind: None,
            context_floor: None,
            mtp: false,
            context_auto: false,
            kv_bytes_per_token: None,
            pinned_batch_size: None,
            pinned_ubatch_size: None,
        }
    }

    /// Set the inputs for memory-based context sizing.
    pub fn with_sizing(mut self, mtp: bool, context_auto: bool, kv: Option<u64>) -> Self {
        self.mtp = mtp;
        self.context_auto = context_auto;
        self.kv_bytes_per_token = kv;
        self
    }

    /// Set the model kind for kind-specific optimizations.
    pub fn with_kind(mut self, kind: &str) -> Self {
        self.kind = Some(kind.to_string());
        self
    }

    /// Set the per-model minimum context floor (`RegistryEntry.ctx`).
    pub fn with_context_floor(mut self, floor: Option<u32>) -> Self {
        self.context_floor = floor;
        self
    }

    /// Pin explicit/probed batch sizes (`RegistryEntry.batch_size` / `ubatch_size`).
    pub fn with_pinned_batch(mut self, batch: Option<u32>, ubatch: Option<u32>) -> Self {
        self.pinned_batch_size = batch;
        self.pinned_ubatch_size = ubatch;
        self
    }
}

// ── FitPlan ──────────────────────────────────────────────────────────────────

/// A single load profile to attempt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FitPlan {
    pub context_size: u32,
    pub ngl: u32,
    pub split_mode: Option<String>,
    pub tensor_split: Option<Vec<f64>>,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub reason: String,
    pub attempt: u32,
    /// Batch size for embedding models (`-b`). None for non-embedding models.
    pub batch_size: Option<u32>,
    /// Micro-batch size for embedding models (`-ub`). None for non-embedding models.
    pub ubatch_size: Option<u32>,
    /// Run with MTP self-speculation.
    #[serde(default)]
    pub mtp: bool,
    /// 0 = planned launch, 1-3 = reduction level (non-pooling models).
    #[serde(default)]
    pub level: u8,
}

impl fmt::Display for FitPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ctx={} ngl={} kv={}/{} split={:?} ts={:?} batch={}/{} [attempt {} — {}]",
            self.context_size,
            self.ngl,
            self.cache_type_k.as_deref().unwrap_or("f16"),
            self.cache_type_v.as_deref().unwrap_or("f16"),
            self.split_mode,
            self.tensor_split,
            self.batch_size.unwrap_or(0),
            self.ubatch_size.unwrap_or(0),
            self.attempt,
            self.reason,
        )
    }
}

// ── FitPlanner ───────────────────────────────────────────────────────────────

/// State machine that produces a sequence of increasingly conservative [`FitPlan`]s.
pub struct FitPlanner {
    hardware: HardwareSummary,
    model: ModelSummary,
    config: FitConfig,
    plans: Vec<FitPlan>,
    current: usize,
}

impl FitPlanner {
    /// Create a new planner and pre-compute the full fallback ladder.
    pub fn new(hardware: HardwareSummary, model: ModelSummary, config: FitConfig) -> Self {
        let plans = build_fallback_ladder(&hardware, &model, &config);
        info!(
            model = %model.file_path,
            attempts = plans.len(),
            hardware = %hardware.hardware_fingerprint,
            "FitPlanner: built fallback ladder"
        );
        Self {
            hardware,
            model,
            config,
            plans,
            current: 0,
        }
    }

    /// The current plan to attempt.
    pub fn current_plan(&self) -> &FitPlan {
        &self.plans[self.current.min(self.plans.len() - 1)]
    }

    /// Advance to the next fallback plan.  Returns `None` when exhausted.
    pub fn advance(&mut self, failure_reason: &str) -> Option<&FitPlan> {
        debug!(
            attempt = self.current + 1,
            reason = failure_reason,
            "FitPlanner: advancing to next fallback"
        );
        self.current += 1;
        if self.current >= self.plans.len() {
            warn!(
                model = %self.model.file_path,
                attempts = self.plans.len(),
                "FitPlanner: all attempts exhausted"
            );
            return None;
        }
        Some(self.current_plan())
    }

    /// True when there are no more fallback plans.
    pub fn is_exhausted(&self) -> bool {
        self.current >= self.plans.len()
    }

    /// Turn MTP off on the current and later plans (llama-server rejected it).
    /// Returns false when it was already off.
    pub fn drop_mtp(&mut self) -> bool {
        let was_on = self.current_plan().mtp;
        for plan in self.plans.iter_mut().skip(self.current) {
            plan.mtp = false;
        }
        was_on
    }

    /// The total number of pre-computed plans.
    pub fn total_plans(&self) -> usize {
        self.plans.len()
    }

    /// Access all pre-computed plans (for dry-run display).
    pub fn all_plans(&self) -> &[FitPlan] {
        &self.plans
    }

    /// Access the hardware summary.
    pub fn hardware(&self) -> &HardwareSummary {
        &self.hardware
    }

    /// Access the model summary.
    pub fn model(&self) -> &ModelSummary {
        &self.model
    }

    /// Access the fit config.
    pub fn fit_config(&self) -> &FitConfig {
        &self.config
    }

    /// Apply the current plan to a base set of llama-server args.
    ///
    /// This rewrites `-c`, `-ngl`, `--split-mode`, `--tensor-split`,
    /// `--cache-type-k`, `--cache-type-v`, `-b`, and `-ub` as needed.
    pub fn apply_plan_to_args(base_args: &[String], plan: &FitPlan) -> Vec<String> {
        let mut args = base_args.to_vec();

        // Context size
        args = crate::context::with_context_size(&args, plan.context_size);

        // NGL (unless the model pins it)
        // The caller is responsible for checking ngl_pinned before calling this.
        args = crate::ngl::with_ngl(&args, plan.ngl);

        // Split mode
        if let Some(ref mode) = plan.split_mode {
            args = with_flag(&args, "--split-mode", mode);
        }

        // Tensor split
        if let Some(ref ts) = plan.tensor_split {
            let ts_str = ts
                .iter()
                .map(|v| format!("{v:.1}"))
                .collect::<Vec<_>>()
                .join(",");
            args = with_flag(&args, "--tensor-split", &ts_str);
        }

        // KV cache type (k); one the operator set stays.
        let has = |names: [&str; 2]| base_args.iter().any(|a| names.contains(&a.as_str()));
        if let Some(ref ct) = plan.cache_type_k
            && !has(["--cache-type-k", "-ctk"])
        {
            args = with_flag(&args, "--cache-type-k", ct);
        }

        // KV cache type (v)
        if let Some(ref ct) = plan.cache_type_v
            && !has(["--cache-type-v", "-ctv"])
        {
            args = with_flag(&args, "--cache-type-v", ct);
        }

        // Batch size (for embedding models)
        if let Some(batch) = plan.batch_size {
            args = crate::batch::with_batch_size(&args, batch);
        }

        // Micro-batch size (for embedding models)
        if let Some(ubatch) = plan.ubatch_size {
            args = crate::batch::with_ubatch_size(&args, ubatch);
        }

        args
    }
}

/// Remove the MTP flags switchboard added. Only call for models whose flags
/// were added by switchboard; operator-supplied speculation flags stay.
pub fn strip_mtp_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--spec-type" || arg == "--spec-draft-n-max" {
            iter.next();
        } else {
            out.push(arg.clone());
        }
    }
    out
}

/// Memory held back for the MTP draft context and its buffers.
const MTP_RESERVE_MB: u64 = 1536;
const CONTEXT_STEP: u64 = 4096;
/// Ceiling for auto-sized context when the GGUF states no maximum.
const UNKNOWN_CONTEXT_CAP: u32 = 131_072;

fn minimum_context(model: &ModelSummary, config: &FitConfig) -> u32 {
    config
        .context_minimum()
        .max(4096)
        .max(model.context_floor.unwrap_or(0))
}

/// GPU layers that fit in `usable` MB (999 = all). When offloading, each layer
/// on the GPU also brings its share of the KV cache for `context`.
fn layers_that_fit(model: &ModelSummary, usable: u64, context: u32) -> u32 {
    match model.block_count {
        Some(layers) if model.file_size_mb > usable => {
            let kv_mb = model
                .kv_bytes_per_token
                .map_or(0, |b| u64::from(context).saturating_mul(b) / (1024 * 1024));
            let n = u64::from(layers).saturating_mul(usable)
                / model.file_size_mb.saturating_add(kv_mb).max(1);
            u32::try_from(n).unwrap_or(layers).min(layers)
        }
        _ => 999,
    }
}

/// The planned launch for a non-pooling model: `(context, ngl, mtp)`.
fn planned_load(
    hw: &HardwareSummary,
    model: &ModelSummary,
    config: &FitConfig,
) -> (u32, u32, bool) {
    let usable = hw.usable_vram_mb(config.vram_reserve_mb);
    let weights_fit = model.file_size_mb <= usable;
    // MTP never costs GPU layers: drop it before offloading more to CPU.
    let mtp = model.mtp && model.file_size_mb + MTP_RESERVE_MB <= usable;
    let ngl = if model.ngl_pinned {
        model.pinned_ngl.unwrap_or(999)
    } else {
        let context = model
            .requested_context
            .max(model.context_floor.unwrap_or(0));
        layers_that_fit(model, usable, context)
    };

    let floor = minimum_context(model, config);
    let context = match model.kv_bytes_per_token.filter(|&b| b > 0) {
        Some(bytes) if model.context_auto && weights_fit => {
            let reserve = if mtp { MTP_RESERVE_MB } else { 0 };
            let headroom = usable.saturating_sub(model.file_size_mb + reserve);
            let tokens = headroom.saturating_mul(1024 * 1024) / bytes;
            let tokens = tokens / CONTEXT_STEP * CONTEXT_STEP;
            let cap = model.max_context_from_gguf.unwrap_or(UNKNOWN_CONTEXT_CAP);
            u32::try_from(tokens)
                .unwrap_or(u32::MAX)
                .min(cap)
                // The default minimum never exceeds the model's own maximum;
                // an operator's `ctx` floor is still honoured.
                .max(floor.min(cap))
                .max(model.context_floor.unwrap_or(0))
        }
        _ => model
            .requested_context
            .max(model.context_floor.unwrap_or(0)),
    };
    (context, ngl, mtp)
}

/// VRAM a plan needs, when the KV shape is known.
fn estimated_need_mb(model: &ModelSummary, context: u32, q8: bool, mtp: bool) -> Option<u64> {
    let bytes = model.kv_bytes_per_token?;
    let kv = u64::from(context).saturating_mul(bytes) / (1024 * 1024);
    let kv = if q8 { kv * 17 / 32 } else { kv };
    Some(model.file_size_mb + kv + if mtp { MTP_RESERVE_MB } else { 0 })
}

/// Verify that a plan's memory need can be distributed across the per-GPU
/// usable budgets according to the chosen tensor split.
fn tensor_split_fits(
    hardware: &HardwareSummary,
    reserve_mb: u32,
    split: &Option<Vec<f64>>,
    need_mb: u64,
) -> bool {
    let per_gpu = hardware.usable_gpu_mb_per_gpu(reserve_mb);
    if per_gpu.is_empty() {
        // Fall back to the single aggregate pool for synthetic/no-GPU hosts.
        return need_mb <= hardware.usable_vram_mb(reserve_mb);
    }
    let total_usable: u64 = per_gpu.iter().copied().sum();
    if need_mb > total_usable {
        return false;
    }
    if per_gpu.len() == 1 {
        return need_mb <= per_gpu[0];
    }
    let weights: Vec<f64> = match split {
        Some(split) if split.len() == per_gpu.len() => split.clone(),
        _ => per_gpu.iter().map(|&usable| usable as f64).collect(),
    };
    let weight_sum: f64 = weights.iter().sum();
    if weight_sum <= 0.0 {
        return false;
    }
    per_gpu.iter().zip(weights).all(|(&usable, weight)| {
        if usable == 0 {
            weight <= f64::EPSILON
        } else {
            let share = need_mb as f64 * (weight / weight_sum);
            share <= usable as f64 + 1.0
        }
    })
}

/// Planned launch plus three reduction levels for non-pooling models.
fn build_level_ladder(
    hardware: &HardwareSummary,
    model: &ModelSummary,
    config: &FitConfig,
) -> Vec<FitPlan> {
    let (planned, ngl, mtp) = planned_load(hardware, model, config);
    let floor = minimum_context(model, config);
    let usable = hardware.usable_vram_mb(config.vram_reserve_mb);
    let (split_mode, tensor_split) = compute_gpu_split(hardware, config, ngl);

    // Level 3 also moves layers to CPU, but only when the weights do not fit.
    let last_ngl = if model.file_size_mb > usable && model.block_count.is_some() {
        let layers = model.block_count.unwrap_or(1).max(1);
        let fits = layers_that_fit(model, usable, floor);
        (ngl.min(layers).min(fits) * 3 / 4).max(1)
    } else {
        ngl
    };

    let scaled = |num: u32, den: u32| {
        u32::try_from(u64::from(planned) * u64::from(num) / u64::from(den))
            .unwrap_or(planned)
            .max(floor.min(planned))
    };
    let q8 = Some("q8_0".to_string());
    let levels: [(u32, u32, Option<String>, bool, &str); 4] = [
        (planned, ngl, None, mtp, "planned"),
        (scaled(3, 4), ngl, None, mtp, "context 75%"),
        (scaled(1, 2), ngl, q8.clone(), mtp, "context 50%, q8_0 KV"),
        (
            floor.min(planned),
            last_ngl,
            q8,
            false,
            "minimum context, q8_0 KV, no MTP",
        ),
    ];

    let mut plans = Vec::with_capacity(4);
    for (level, (context_size, ngl, kv, mtp, what)) in levels.into_iter().enumerate() {
        let level = level as u8;
        // Skip a level that cannot possibly fit; the last one is always tried.
        let too_big = !model.ngl_pinned
            && ngl >= model.block_count.unwrap_or(u32::MAX).min(999)
            && estimated_need_mb(model, context_size, kv.is_some(), mtp).is_some_and(|need| {
                need > usable
                    || !tensor_split_fits(hardware, config.vram_reserve_mb, &tensor_split, need)
            });
        let repeats_previous = plans.last().is_some_and(|p: &FitPlan| {
            p.context_size == context_size && p.ngl == ngl && p.cache_type_k == kv && p.mtp == mtp
        });
        if repeats_previous {
            continue;
        }
        if level < 3 && too_big {
            debug!(
                level,
                context_size, "FitPlanner: skipping level that cannot fit"
            );
            continue;
        }
        plans.push(FitPlan {
            context_size,
            ngl,
            split_mode: split_mode.clone(),
            tensor_split: tensor_split.clone(),
            cache_type_k: kv.clone(),
            cache_type_v: kv,
            reason: format!("level {level}: {what}"),
            attempt: plans.len() as u32 + 1,
            batch_size: None,
            ubatch_size: None,
            mtp,
            level,
        });
    }
    plans
}

/// Set or append a `--flag value` pair in args.
fn with_flag(args: &[String], flag: &str, value: &str) -> Vec<String> {
    let mut updated = args.to_vec();
    for i in 0..updated.len() {
        if updated[i] == flag && i + 1 < updated.len() {
            updated[i + 1] = value.to_string();
            return updated;
        }
    }
    updated.push(flag.to_string());
    updated.push(value.to_string());
    updated
}

/// Read the value following `flag` in an args list, if present.
fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

// ── vLLM fit planning ───────────────────────────────────────────────────────
//
// vLLM has a different set of serving knobs than llama.cpp — no `-ngl`/KV
// quant type, instead `--max-model-len` (context), `--gpu-memory-utilization`
// (fraction of VRAM vLLM is allowed to claim), and `--tensor-parallel-size`
// (GPU sharding). The fallback ladder here only varies context on OOM, since
// that is the one knob analogous to llama.cpp's context-halving that's safe
// to change after a failed load without re-deriving GPU topology.

/// Read `--max-model-len` from a vLLM args list.
pub fn vllm_max_model_len_from_args(args: &[String]) -> Option<u32> {
    flag_value(args, "--max-model-len").and_then(|v| v.parse().ok())
}

/// Read `--gpu-memory-utilization` from a vLLM args list.
pub fn vllm_gpu_memory_utilization_from_args(args: &[String]) -> Option<f32> {
    flag_value(args, "--gpu-memory-utilization").and_then(|v| v.parse().ok())
}

/// Read `--tensor-parallel-size` from a vLLM args list.
pub fn vllm_tensor_parallel_size_from_args(args: &[String]) -> Option<u32> {
    flag_value(args, "--tensor-parallel-size").and_then(|v| v.parse().ok())
}

/// Read `--quantization` from a vLLM args list.
pub fn vllm_quantization_from_args(args: &[String]) -> Option<String> {
    flag_value(args, "--quantization").map(str::to_string)
}

/// Read `--attention-backend` from a vLLM args list.
pub fn vllm_attention_backend_from_args(args: &[String]) -> Option<String> {
    flag_value(args, "--attention-backend").map(str::to_string)
}

/// Read `--speculative-model` (the dspark draft model) from a vLLM args list.
pub fn vllm_draft_model_from_args(args: &[String]) -> Option<String> {
    flag_value(args, "--speculative-model").map(str::to_string)
}

/// Read `--served-model-name` from a vLLM args list.
pub fn vllm_served_model_name_from_args(args: &[String]) -> Option<String> {
    flag_value(args, "--served-model-name").map(str::to_string)
}

/// Sum `*.safetensors` file sizes in a local directory, in MB. Returns 0 when
/// the directory doesn't exist or can't be read (treated as "unknown size,
/// don't block on it" by callers).
pub fn sum_safetensors_mb(dir: &std::path::Path) -> u64 {
    if !dir.is_dir() {
        return 0;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return 0;
    };
    let total_bytes: u64 = read_dir
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    total_bytes / (1024 * 1024)
}

/// Estimate a vLLM model's on-disk weight size in MB: sums `*.safetensors`
/// file sizes in the model's local directory (the positional arg right after
/// `serve`). Returns 0 (treated as "unknown, assume it fits") when the model
/// is served straight from an HF repo id with no local directory.
pub fn vllm_model_size_mb_from_args(args: &[String]) -> u64 {
    let Some(model_ref) = args
        .iter()
        .position(|a| a == "serve")
        .and_then(|i| args.get(i + 1))
    else {
        return 0;
    };
    sum_safetensors_mb(std::path::Path::new(model_ref))
}

/// Coarse "can this possibly be served at all" check — not a full fit plan,
/// just a hard reject for models that are guaranteed to fail regardless of
/// context/quant tuning. Used to keep gguf-switchboard from registering (and
/// later trying, and OOM-looping on) a model the hardware fundamentally
/// cannot hold.
///
/// `allow_cpu_ram`: true for llama.cpp (which can offload to system RAM),
/// false for vLLM (GPU-resident weights only — no CPU fallback).
pub fn hardware_can_possibly_serve(
    weights_mb: u64,
    hardware: &HardwareSummary,
    allow_cpu_ram: bool,
) -> bool {
    if weights_mb == 0 {
        // Unknown size (e.g. no local file yet) — don't block registration on it.
        return true;
    }
    // 15% headroom for KV cache/activations on top of raw weight size.
    let required_mb = weights_mb.saturating_add(weights_mb / 7);
    let capacity_mb = if allow_cpu_ram {
        hardware
            .total_vram_mb
            .saturating_add(hardware.system_ram_mb)
    } else {
        hardware.gpu_resident_capacity_mb()
    };
    required_mb <= capacity_mb
}

/// A single vLLM load profile to attempt.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VllmFitPlan {
    pub max_model_len: u32,
    pub gpu_memory_utilization: f32,
    pub tensor_parallel_size: u32,
    pub reason: String,
    pub attempt: u32,
}

impl fmt::Display for VllmFitPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "max_model_len={} gpu_memory_utilization={:.2} tensor_parallel_size={} [attempt {} — {}]",
            self.max_model_len,
            self.gpu_memory_utilization,
            self.tensor_parallel_size,
            self.attempt,
            self.reason,
        )
    }
}

/// State machine producing a bounded, increasingly conservative sequence of
/// [`VllmFitPlan`]s — the vLLM analog of [`FitPlanner`].
pub struct VllmFitPlanner {
    plans: Vec<VllmFitPlan>,
    current: usize,
}

impl VllmFitPlanner {
    /// Compute an initial plan (and context-reduction fallback ladder) from
    /// hardware and model size. `pinned_tp`/`pinned_gmu` come from an explicit
    /// `--tensor-parallel-size`/`--gpu-memory-utilization` already present in
    /// the model's args (registry override) and are never auto-adjusted.
    pub fn new(
        hardware: &HardwareSummary,
        model_size_mb: u64,
        requested_context: u32,
        pinned_tensor_parallel_size: Option<u32>,
        pinned_gpu_memory_utilization: Option<f32>,
        config: &FitConfig,
    ) -> Self {
        let plans = build_vllm_fallback_ladder(
            hardware,
            model_size_mb,
            requested_context,
            pinned_tensor_parallel_size,
            pinned_gpu_memory_utilization,
            config,
        );
        info!(
            attempts = plans.len(),
            hardware = %hardware.hardware_fingerprint,
            "VllmFitPlanner: built fallback ladder"
        );
        Self { plans, current: 0 }
    }

    pub fn current_plan(&self) -> &VllmFitPlan {
        &self.plans[self.current.min(self.plans.len() - 1)]
    }

    pub fn advance(&mut self, failure_reason: &str) -> Option<&VllmFitPlan> {
        debug!(
            attempt = self.current + 1,
            reason = failure_reason,
            "VllmFitPlanner: advancing to next fallback"
        );
        self.current += 1;
        if self.current >= self.plans.len() {
            return None;
        }
        Some(self.current_plan())
    }

    pub fn is_exhausted(&self) -> bool {
        self.current >= self.plans.len()
    }

    pub fn total_plans(&self) -> usize {
        self.plans.len()
    }

    pub fn all_plans(&self) -> &[VllmFitPlan] {
        &self.plans
    }

    /// Apply a plan to a base vLLM args list, rewriting `--max-model-len`,
    /// `--gpu-memory-utilization`, and `--tensor-parallel-size`.
    pub fn apply_plan_to_args(base_args: &[String], plan: &VllmFitPlan) -> Vec<String> {
        let mut args = with_flag(
            base_args,
            "--max-model-len",
            &plan.max_model_len.to_string(),
        );
        args = with_flag(
            &args,
            "--gpu-memory-utilization",
            &format!("{:.2}", plan.gpu_memory_utilization),
        );
        args = with_flag(
            &args,
            "--tensor-parallel-size",
            &plan.tensor_parallel_size.to_string(),
        );
        args
    }
}

fn build_vllm_fallback_ladder(
    hardware: &HardwareSummary,
    model_size_mb: u64,
    requested_context: u32,
    pinned_tensor_parallel_size: Option<u32>,
    pinned_gpu_memory_utilization: Option<f32>,
    config: &FitConfig,
) -> Vec<VllmFitPlan> {
    let max_attempts = config.max_attempts.max(1) as usize;
    let per_gpu_usable = hardware.usable_gpu_mb_per_gpu(config.vram_reserve_mb);
    let usable: u64 = if hardware.gpus.is_empty() {
        hardware.usable_vram_mb(config.vram_reserve_mb)
    } else {
        per_gpu_usable.iter().copied().sum()
    };
    let budgets = hardware.usable_gpu_budgets(config.vram_reserve_mb);

    // Tensor parallel size: shard across the smallest prefix of usable GPUs
    // whose equal weight shard fits every participating card. Left as a
    // heuristic — vLLM additionally requires attention-head counts to divide
    // evenly by this, which we can't verify without the model's config.json
    // at plan time.
    let tensor_parallel_size = pinned_tensor_parallel_size.unwrap_or_else(|| {
        if budgets.len() <= 1 || model_size_mb == 0 {
            1
        } else {
            let mut chosen = budgets.len() as u32;
            for count in 1..=budgets.len() {
                let shard_mb = model_size_mb.div_ceil(count as u64);
                if budgets[..count]
                    .iter()
                    .all(|budget| budget.usable_mb >= shard_mb)
                {
                    chosen = count as u32;
                    break;
                }
            }
            chosen
        }
    });

    // Initial GPU memory utilization: vLLM applies this fraction to each
    // physical card, so using the aggregate free/total ratio can overcommit a
    // busier card. Take the minimum per-card free-after-reserve ratio instead,
    // still capped to a [0.5, 0.95] band as documented.
    // The denominator is the physical sum, not a `vram_gb`-overridden total.
    let physical_mb = if hardware.gpus.is_empty() {
        hardware.total_vram_mb
    } else {
        hardware.gpus.iter().map(|g| g.total_mb).sum()
    };
    if let Some(pinned) = pinned_gpu_memory_utilization
        && hardware.total_vram_mb < physical_mb
    {
        tracing::warn!(
            pinned,
            "pinned gpu_memory_utilization is used as written; the vram_gb cap does not apply to it"
        );
    }
    let gpu_memory_utilization = pinned_gpu_memory_utilization.unwrap_or_else(|| {
        if physical_mb == 0 {
            0.9
        } else if hardware.gpus.is_empty() {
            (usable as f32 / physical_mb as f32).clamp(0.5, 0.95)
        } else {
            let per_card_min = hardware
                .gpus
                .iter()
                .zip(per_gpu_usable.iter())
                .map(|(gpu, usable)| {
                    if gpu.total_mb == 0 {
                        0.0
                    } else {
                        *usable as f32 / gpu.total_mb as f32
                    }
                })
                .fold(1.0_f32, f32::min);
            let aggregate = usable as f32 / physical_mb as f32;
            aggregate.min(per_card_min).clamp(0.5, 0.95)
        }
    });

    let min_ctx = config.context_minimum().max(512);
    let mut ctx_steps: Vec<u32> = config
        .context_steps()
        .iter()
        .map(|&ratio| ((requested_context as f64 * ratio).floor() as u32).max(min_ctx))
        .collect();
    ctx_steps.sort_unstable();
    ctx_steps.dedup();
    ctx_steps.reverse();
    ctx_steps.truncate(max_attempts.max(1));

    let mut plans = Vec::new();
    for &ctx in &ctx_steps {
        let attempt = plans.len() as u32 + 1;
        let reason = if ctx < requested_context {
            format!(
                "attempt {attempt}: max_model_len {requested_context}→{ctx} ({:.0}%)",
                (ctx as f64 / requested_context as f64) * 100.0
            )
        } else {
            format!("attempt {attempt}: requested parameters")
        };
        plans.push(VllmFitPlan {
            max_model_len: ctx,
            gpu_memory_utilization,
            tensor_parallel_size,
            reason,
            attempt,
        });
    }

    if plans.is_empty() {
        plans.push(VllmFitPlan {
            max_model_len: requested_context.max(min_ctx),
            gpu_memory_utilization,
            tensor_parallel_size,
            reason: "default (no fallbacks configured)".to_string(),
            attempt: 1,
        });
    }

    plans
}

/// CPU-only launch: no GPU layers, MTP or KV quantization, and batch flags
/// left as configured. Context is the only thing reduced.
fn build_cpu_ladder(
    hardware: &HardwareSummary,
    model: &ModelSummary,
    config: &FitConfig,
) -> Vec<FitPlan> {
    let floor = model.context_floor.unwrap_or(0);
    let (requested, minimum) = if is_embedding(model) {
        // Leave half of the remaining RAM to the rest of the system.
        let headroom = hardware.system_ram_mb.saturating_sub(model.file_size_mb) / 2;
        (
            model
                .requested_context
                .min(balanced_embedding_context(headroom)),
            2048,
        )
    } else {
        (model.requested_context, config.context_minimum().max(4096))
    };
    let requested = requested.max(floor);
    let minimum = minimum.max(floor).min(requested);
    let mut contexts = vec![requested, (requested / 2).max(minimum), minimum];
    contexts.dedup();
    contexts
        .into_iter()
        .enumerate()
        .map(|(index, context_size)| FitPlan {
            context_size,
            ngl: if model.ngl_pinned {
                model.pinned_ngl.unwrap_or(0)
            } else {
                0
            },
            split_mode: None,
            tensor_split: None,
            cache_type_k: None,
            cache_type_v: None,
            reason: format!("CPU-only launch {}: context {context_size}", index + 1),
            attempt: index as u32 + 1,
            batch_size: None,
            ubatch_size: None,
            mtp: false,
            level: index as u8,
        })
        .collect()
}

// ── Fallback ladder construction ─────────────────────────────────────────────

fn build_fallback_ladder(
    hardware: &HardwareSummary,
    model: &ModelSummary,
    config: &FitConfig,
) -> Vec<FitPlan> {
    if hardware.is_cpu_only() {
        return build_cpu_ladder(hardware, model, config);
    }
    if !is_embedding(model) {
        return build_level_ladder(hardware, model, config);
    }
    let max_attempts = config.max_attempts.max(1) as usize;
    let embedding_headroom = is_embedding(model).then(|| {
        hardware
            .usable_vram_mb(config.vram_reserve_mb)
            .saturating_sub(model.file_size_mb)
    });
    let requested_ctx = embedding_headroom
        .map(balanced_embedding_context)
        .map(|cap| model.requested_context.min(cap))
        .unwrap_or(model.requested_context);
    let min_ctx = if is_embedding(model) {
        2048
    } else {
        config.context_minimum().max(512)
    };
    let min_ctx = min_ctx.max(model.context_floor.unwrap_or(0));

    // Compute default NGL: full offload unless model is larger than usable VRAM.
    let usable = hardware.usable_vram_mb(config.vram_reserve_mb);
    let default_ngl = if model.ngl_pinned {
        model.pinned_ngl.unwrap_or(999)
    } else if model.file_size_mb <= usable || model.block_count.is_none() {
        999
    } else {
        let layers = model.block_count.unwrap_or(999).max(1);
        let n = (u64::from(layers).saturating_mul(usable)) / model.file_size_mb.max(1);
        u32::try_from(n).unwrap_or(layers).min(layers)
    };

    // Multi-GPU tensor split
    let (default_split_mode, default_tensor_split) =
        compute_gpu_split(hardware, config, default_ngl);

    // Compute batch sizes for embedding models based on hardware.
    let (default_batch, default_ubatch, batch_steps) =
        compute_embedding_batch_sizes(hardware, model, config.vram_reserve_mb);

    // Build context steps (unique, descending, clamped to minimum)
    let mut ctx_steps: Vec<u32> = config
        .context_steps()
        .iter()
        .map(|&ratio| {
            let ctx = (requested_ctx as f64 * ratio).floor() as u32;
            ctx.max(min_ctx)
        })
        .collect();
    ctx_steps.sort_unstable();
    ctx_steps.dedup();
    ctx_steps.reverse();

    // KV fallback sequence: [None (default), ...fallback_types]
    let mut kv_sequence: Vec<Option<String>> = vec![None];
    for kv in config.kv_fallback_types() {
        kv_sequence.push(Some(kv));
    }

    // Generate plans: outer loop = context steps, inner loop = KV types.
    // Capped at max_attempts.
    let mut plans = Vec::new();

    for &ctx in &ctx_steps {
        for kv in &kv_sequence {
            if plans.len() >= max_attempts {
                break;
            }

            let attempt = plans.len() as u32 + 1;
            let (cache_type_k, cache_type_v) = match kv {
                None => (None, None),
                Some(t) => (Some(t.clone()), Some(t.clone())),
            };

            // Reduced GPU offload. Triggered on the final attempt always, and
            // earlier when the weights can't fit VRAM at full offload (the only
            // fix then is CPU offload). A pinned `ngl` is a starting hint, not a
            // floor — a pinned value that OOMs is useless, so we still step it
            // down, computing the target from the real layer count rather than
            // the (often 999) sentinel.
            let layers = model.block_count.map(|l| l.max(1));
            let weights_dont_fit = model.file_size_mb > usable && model.block_count.is_some();
            let reduce_this_attempt = default_ngl > 1
                && (plans.len() == max_attempts - 1
                    || (weights_dont_fit && plans.len() >= max_attempts.saturating_sub(3)));
            let (ngl, split_mode, tensor_split) = if reduce_this_attempt {
                // Fraction of the layer budget, decreasing monotonically as
                // attempts progress (roughly 0.7x → 0.15x by the last rung).
                let base = layers.unwrap_or(default_ngl).max(1);
                let steps = max_attempts as u32;
                let numer = steps.saturating_sub(plans.len() as u32).max(1);
                let reduced = (u64::from(base) * u64::from(numer) / u64::from(steps + 1)) as u32;
                let reduced = reduced.min(default_ngl.saturating_sub(1)).max(1);
                let reason_extra = "reduced GPU offload";
                debug!(
                    ngl = reduced,
                    reason = reason_extra,
                    "Reducing ngl for fallback attempt"
                );
                (
                    reduced,
                    default_split_mode.clone(),
                    default_tensor_split.clone(),
                )
            } else {
                (
                    default_ngl,
                    default_split_mode.clone(),
                    default_tensor_split.clone(),
                )
            };

            // Compute batch size for this attempt (embedding models only).
            //
            // `-ub` tracks `-b` rather than halving it: for a pooling model the
            // micro-batch has to hold one whole input, so a smaller `-ub` is a
            // smaller maximum input, not just less throughput.
            let (batch_size, ubatch_size) = if default_batch.is_some() {
                let step_idx = plans.len().min(batch_steps.len().saturating_sub(1));
                let batch = batch_steps
                    .get(step_idx)
                    .copied()
                    .unwrap_or(crate::batch::EMBEDDING_BATCH_FLOOR);
                let raw_ubatch = default_ubatch.unwrap_or(batch).min(batch);
                let (batch, ubatch) =
                    if model.pinned_batch_size.is_some() || model.pinned_ubatch_size.is_some() {
                        (batch, raw_ubatch)
                    } else {
                        crate::batch::clamp_embedding_batch(batch, raw_ubatch)
                    };
                (Some(batch), Some(ubatch))
            } else {
                (None, None)
            };

            let batch_info = batch_size
                .zip(default_batch)
                .map(|(current, default)| BatchInfo { current, default });
            let reason = format_reason(
                ctx,
                requested_ctx,
                &cache_type_k,
                ngl,
                default_ngl,
                attempt,
                batch_info,
            );

            plans.push(FitPlan {
                context_size: ctx,
                ngl,
                split_mode,
                tensor_split,
                cache_type_k,
                cache_type_v,
                reason,
                attempt,
                batch_size,
                ubatch_size,
                mtp: false,
                level: 0,
            });
        }
    }

    // Ensure at least one plan exists.
    if plans.is_empty() {
        plans.push(FitPlan {
            context_size: requested_ctx.max(min_ctx),
            ngl: default_ngl,
            split_mode: default_split_mode,
            tensor_split: default_tensor_split,
            cache_type_k: None,
            cache_type_v: None,
            reason: "default (no fallbacks configured)".to_string(),
            attempt: 1,
            batch_size: default_batch,
            ubatch_size: default_ubatch,
            mtp: false,
            level: 0,
        });
    }

    plans
}

/// Compute batch and micro-batch sizes from VRAM left after reserve and model weights.
///
/// Returns `(default_batch, default_ubatch, fallback_steps)` where:
/// - `default_batch` / `default_ubatch` are `None` for non-embedding models
/// - `fallback_steps` is a descending list of batch sizes to try on OOM
///
/// Balanced headroom tiers keep activation memory bounded on consumer GPUs.
fn compute_embedding_batch_sizes(
    hardware: &HardwareSummary,
    model: &ModelSummary,
    reserve_mb: u32,
) -> (Option<u32>, Option<u32>, Vec<u32>) {
    if !is_embedding(model) {
        return (None, None, Vec::new());
    }

    // Probed or operator-pinned values are already verified on this model and
    // must not be overridden by (or clamped up to) the generic VRAM tiers.
    if model.pinned_batch_size.is_some() || model.pinned_ubatch_size.is_some() {
        let (default_batch, default_ubatch) = crate::batch::embedding_batch_defaults();
        let batch = model.pinned_batch_size.unwrap_or(default_batch);
        let ubatch = model
            .pinned_ubatch_size
            .unwrap_or(default_ubatch)
            .min(batch);
        let steps = vec![batch];
        debug!(
            batch,
            ubatch, "Using pinned embedding batch sizes from registry/probe"
        );
        return (Some(batch), Some(ubatch), steps);
    }

    let headroom_mb = hardware
        .usable_vram_mb(reserve_mb)
        .saturating_sub(model.file_size_mb);

    // Determine base batch size from VRAM tier. Tiers only ever grant *extra*
    // headroom above `EMBEDDING_BATCH_FLOOR` — a pooling model served below the
    // floor rejects ordinary RAG chunks, so the low tiers relieve VRAM pressure
    // through context / KV quant / `-ngl` instead of through `-ub`.
    let (base_batch, base_ubatch) = if headroom_mb > 8 * 1024 {
        (4096, 4096)
    } else {
        crate::batch::embedding_batch_defaults()
    };
    let (base_batch, base_ubatch) = crate::batch::clamp_embedding_batch(base_batch, base_ubatch);

    // Build fallback steps: base, 75%, 50%, 25%, each clamped to the floor.
    // Below the top tier these collapse to a single step, which is the point:
    // shrinking `-b` on an embedding model trades a load-time OOM for a server
    // that runs but 500s on every long input.
    let steps = vec![
        base_batch,
        (base_batch * 3) / 4,
        base_batch / 2,
        base_batch / 4,
    ];
    let steps: Vec<u32> = steps
        .into_iter()
        .map(|s| s.max(crate::batch::EMBEDDING_BATCH_FLOOR))
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();

    let mut steps = steps;
    steps.sort_unstable();
    steps.dedup();
    steps.reverse();

    debug!(
        headroom_mb,
        reserve_mb,
        base_batch,
        base_ubatch,
        fallback_steps = ?steps,
        "Computed embedding model batch sizes"
    );

    (Some(base_batch), Some(base_ubatch), steps)
}

/// True for pooling-style models (embedding and reranker/cross-encoder) that
/// need the same batch-size and context-headroom treatment, as opposed to
/// generative chat models.
fn is_embedding(model: &ModelSummary) -> bool {
    matches!(model.kind.as_deref(), Some("embedding") | Some("reranker"))
}

fn balanced_embedding_context(headroom_mb: u64) -> u32 {
    if headroom_mb > 8 * 1024 {
        16384
    } else if headroom_mb >= 3 * 1024 {
        8192
    } else if headroom_mb >= 1536 {
        4096
    } else {
        2048
    }
}

fn compute_gpu_split(
    hardware: &HardwareSummary,
    config: &FitConfig,
    _ngl: u32,
) -> (Option<String>, Option<Vec<f64>>) {
    if !hardware.is_multi_gpu() || config.multi_gpu != "auto" {
        return (None, None);
    }

    let split_mode = Some(config.split_mode.clone());

    // Compute tensor-split proportional to each card's post-reserve usable
    // budget. Cards with no usable memory get 0.0 so they are not assigned
    // layers; keep the vector length aligned with the visible GPU list.
    let per_gpu = hardware.usable_gpu_mb_per_gpu(config.vram_reserve_mb);
    let min_usable = per_gpu.iter().copied().filter(|&usable| usable > 0).min();
    let tensor_split = min_usable.map(|min_usable| {
        per_gpu
            .iter()
            .map(|&usable| {
                if usable == 0 {
                    0.0
                } else {
                    let ratio = usable as f64 / min_usable as f64;
                    (ratio * 10.0).round() / 10.0 // one decimal place
                }
            })
            .collect()
    });

    (split_mode, tensor_split)
}

/// Batch size info for format_reason (current and default, to show reductions).
struct BatchInfo {
    current: u32,
    default: u32,
}

fn format_reason(
    ctx: u32,
    requested_ctx: u32,
    kv: &Option<String>,
    ngl: u32,
    default_ngl: u32,
    attempt: u32,
    batch: Option<BatchInfo>,
) -> String {
    let mut parts = Vec::new();
    if ctx < requested_ctx {
        parts.push(format!(
            "context {}→{} ({:.0}%)",
            requested_ctx,
            ctx,
            (ctx as f64 / requested_ctx as f64) * 100.0
        ));
    }
    if let Some(kv_type) = kv {
        parts.push(format!("KV={kv_type}"));
    }
    if ngl < default_ngl {
        parts.push(format!("ngl {default_ngl}→{ngl}"));
    }
    // Show batch size reduction for embedding models.
    if let Some(BatchInfo { current, default }) = batch
        && current < default
    {
        parts.push(format!("batch {default}→{current}"));
    }
    if parts.is_empty() {
        format!("attempt {attempt}: requested parameters")
    } else {
        format!("attempt {}: {}", attempt, parts.join(", "))
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_gpu(name: &str, total: u64, free: u64) -> GpuDeviceInfo {
        GpuDeviceInfo {
            index: 0,
            name: name.to_string(),
            total_mb: total,
            free_mb: free,
            used_mb: total - free,
            ..Default::default()
        }
    }

    fn single_gpu_hardware() -> HardwareSummary {
        HardwareSummary {
            gpus: vec![fake_gpu("NVIDIA GeForce RTX 4090", 24564, 22000)],
            total_vram_mb: 24564,
            free_vram_mb: 22000,
            system_ram_mb: 128_000,
            hardware_fingerprint: "1xRTX4090-24564".to_string(),
            vram_override_mb: None,
        }
    }

    fn dual_gpu_hardware() -> HardwareSummary {
        HardwareSummary {
            gpus: vec![
                fake_gpu("NVIDIA GeForce RTX 4090", 24564, 22000),
                GpuDeviceInfo {
                    index: 1,
                    name: "NVIDIA GeForce RTX 4090".to_string(),
                    total_mb: 24564,
                    free_mb: 22000,
                    used_mb: 2564,
                    ..Default::default()
                },
            ],
            total_vram_mb: 49128,
            free_vram_mb: 44000,
            system_ram_mb: 128_000,
            hardware_fingerprint: "2xRTX4090-49128".to_string(),
            vram_override_mb: None,
        }
    }

    #[test]
    fn override_caps_capacity_and_keeps_used() {
        let mut hw = dual_gpu_hardware();
        let used = hw.total_vram_mb - hw.free_vram_mb;
        hw.apply_override(16);
        assert_eq!(hw.total_vram_mb, 16 * 1024);
        assert_eq!(hw.free_vram_mb, (16 * 1024u64).saturating_sub(used));
        assert!(hw.hardware_fingerprint.ends_with("-16384"));
        // Per-card budgets also honour the cap (16 GiB / 2 cards minus used
        // and reserve), so the split does not use the uncapped physical free.
        let usable = hw.usable_vram_mb(FitConfig::default().vram_reserve_mb);
        assert_eq!(usable, 7160);
    }

    #[test]
    fn vllm_utilization_is_a_fraction_of_physical_vram_under_override() {
        let mut hw = dual_gpu_hardware();
        hw.apply_override(40);
        let usable = hw.usable_vram_mb(FitConfig::default().vram_reserve_mb);
        let planner = VllmFitPlanner::new(&hw, 8000, 8192, None, None, &FitConfig::default());
        // vLLM applies the fraction to each physical card, so the claim over
        // all cards must stay within the capped budget.
        let claimed_mb = f64::from(planner.current_plan().gpu_memory_utilization) * 49128.0;
        assert!(
            claimed_mb <= usable as f64 + 1.0,
            "claimed {claimed_mb} MB exceeds capped budget {usable} MB"
        );
        // A tighter cap still cannot push gpu_memory_utilization below the
        // documented half-physical floor.
        let mut tight = dual_gpu_hardware();
        tight.apply_override(32);
        let tight_planner =
            VllmFitPlanner::new(&tight, 8000, 8192, None, None, &FitConfig::default());
        assert!((tight_planner.current_plan().gpu_memory_utilization - 0.5).abs() < 0.001);
    }

    #[test]
    fn usable_vram_uses_per_card_reserve_and_skips_busy_gpu() {
        let hw = HardwareSummary {
            gpus: vec![
                fake_gpu("RTX 4090", 24564, 22000),
                GpuDeviceInfo {
                    index: 1,
                    name: "RTX 4090".to_string(),
                    total_mb: 24564,
                    free_mb: 1000,
                    used_mb: 23564,
                    ..Default::default()
                },
            ],
            total_vram_mb: 49128,
            free_vram_mb: 23000,
            system_ram_mb: 128_000,
            hardware_fingerprint: "2x4090-49128".to_string(),
            vram_override_mb: None,
        };
        let cfg = FitConfig::default();
        assert_eq!(hw.usable_vram_mb(cfg.vram_reserve_mb), 19952);
        let budgets = hw.usable_gpu_budgets(cfg.vram_reserve_mb);
        assert_eq!(budgets.len(), 1);
        assert_eq!(budgets[0].index, 0);
    }

    #[test]
    fn hetero_gpu_split_uses_post_reserve_budgets() {
        let hw = HardwareSummary {
            gpus: vec![
                fake_gpu("RTX 4090", 24564, 22000),
                GpuDeviceInfo {
                    index: 1,
                    name: "RTX 3060".to_string(),
                    total_mb: 8192,
                    free_mb: 7000,
                    used_mb: 1192,
                    ..Default::default()
                },
            ],
            total_vram_mb: 32756,
            free_vram_mb: 29000,
            system_ram_mb: 128_000,
            hardware_fingerprint: "1x4090+1x3060-32756".to_string(),
            vram_override_mb: None,
        };
        let cfg = FitConfig {
            multi_gpu: "auto".to_string(),
            split_mode: "layer".to_string(),
            ..FitConfig::default()
        };
        let planner = FitPlanner::new(hw, small_model(), cfg);
        let ts = planner.current_plan().tensor_split.clone().unwrap();
        // usable: 22000-2048=19952 and 7000-2048=4952 -> ~4.0 : 1.0
        assert_eq!(ts, vec![4.0, 1.0]);
    }

    #[test]
    fn zero_budget_gpu_gets_zero_split_weight() {
        let hw = HardwareSummary {
            gpus: vec![
                fake_gpu("RTX 4090", 24564, 22000),
                GpuDeviceInfo {
                    index: 1,
                    name: "RTX 4090".to_string(),
                    total_mb: 24564,
                    free_mb: 1024,
                    used_mb: 23540,
                    ..Default::default()
                },
            ],
            total_vram_mb: 49128,
            free_vram_mb: 23024,
            system_ram_mb: 128_000,
            hardware_fingerprint: "2x4090-49128".to_string(),
            vram_override_mb: None,
        };
        let cfg = FitConfig {
            multi_gpu: "auto".to_string(),
            ..FitConfig::default()
        };
        let planner = FitPlanner::new(hw, small_model(), cfg);
        let plan = planner.current_plan();
        assert_eq!(plan.tensor_split, Some(vec![1.0, 0.0]));
    }

    #[test]
    fn vllm_utilization_uses_tightest_card_ratio() {
        let hw = HardwareSummary {
            gpus: vec![
                fake_gpu("RTX 4090", 24564, 22000),
                GpuDeviceInfo {
                    index: 1,
                    name: "RTX 4090".to_string(),
                    total_mb: 24564,
                    free_mb: 18000,
                    used_mb: 6564,
                    ..Default::default()
                },
            ],
            total_vram_mb: 49128,
            free_vram_mb: 40000,
            system_ram_mb: 128_000,
            hardware_fingerprint: "2x4090-49128".to_string(),
            vram_override_mb: None,
        };
        let cfg = FitConfig::default();
        let planner = VllmFitPlanner::new(&hw, 8000, 8192, None, None, &cfg);
        let plan = planner.current_plan();
        let tight_card_ratio = (18000.0 - f64::from(cfg.vram_reserve_mb)) / 24564.0;
        assert!(f64::from(plan.gpu_memory_utilization) <= tight_card_ratio + 0.001);
        assert_eq!(plan.tensor_parallel_size, 1);
    }

    #[test]
    fn vllm_tensor_parallel_chooses_smallest_fitting_prefix() {
        let cfg = FitConfig::default();
        let small_planner = VllmFitPlanner::new(&dual_gpu_hardware(), 8000, 8192, None, None, &cfg);
        assert_eq!(small_planner.current_plan().tensor_parallel_size, 1);
        let large_planner =
            VllmFitPlanner::new(&dual_gpu_hardware(), 30000, 8192, None, None, &cfg);
        assert_eq!(large_planner.current_plan().tensor_parallel_size, 2);
    }

    #[test]
    fn vllm_hard_gate_uses_equal_shard_capacity() {
        let hw = HardwareSummary {
            gpus: vec![
                fake_gpu("RTX 4090", 24576, 24576),
                GpuDeviceInfo {
                    index: 1,
                    name: "RTX 3060".to_string(),
                    total_mb: 8192,
                    free_mb: 8192,
                    used_mb: 0,
                    ..Default::default()
                },
            ],
            total_vram_mb: 32768,
            free_vram_mb: 32768,
            system_ram_mb: 65536,
            hardware_fingerprint: "1x4090+1x3060-32768".to_string(),
            vram_override_mb: None,
        };
        // 20 GB weights need ~22.9 GB with headroom: fits the 32 GB sum but
        // not two equal tensor-parallel shards on the 8 GB card.
        assert!(!hardware_can_possibly_serve(20_000, &hw, false));
        assert!(hardware_can_possibly_serve(8_000, &hw, false));
        // llama.cpp can offload layers to CPU/RAM and keeps the combined sum.
        assert!(hardware_can_possibly_serve(20_000, &hw, true));
    }

    fn small_model() -> ModelSummary {
        ModelSummary {
            file_path: "/models/small.gguf".to_string(),
            file_size_mb: 4000,
            block_count: Some(32),
            architecture: Some("llama".to_string()),
            max_context_from_gguf: Some(32768),
            requested_context: 32768,
            model_fingerprint: "small.gguf:4000".to_string(),
            ngl_pinned: false,
            pinned_ngl: None,
            kind: Some("chat".to_string()),
            context_floor: None,
            mtp: false,
            context_auto: false,
            kv_bytes_per_token: None,
            pinned_batch_size: None,
            pinned_ubatch_size: None,
        }
    }

    fn large_model() -> ModelSummary {
        ModelSummary {
            file_path: "/models/large.gguf".to_string(),
            file_size_mb: 42000,
            block_count: Some(80),
            architecture: Some("llama".to_string()),
            max_context_from_gguf: Some(131072),
            requested_context: 32768,
            model_fingerprint: "large.gguf:42000".to_string(),
            ngl_pinned: false,
            pinned_ngl: None,
            kind: Some("chat".to_string()),
            context_floor: None,
            mtp: false,
            context_auto: false,
            kv_bytes_per_token: None,
            pinned_batch_size: None,
            pinned_ubatch_size: None,
        }
    }

    fn embedding_model() -> ModelSummary {
        ModelSummary {
            file_path: "/models/nomic-embed.gguf".to_string(),
            file_size_mb: 500,
            block_count: Some(12),
            architecture: Some("nomic-bert".to_string()),
            max_context_from_gguf: Some(8192),
            requested_context: 8192,
            model_fingerprint: "nomic-embed.gguf:500".to_string(),
            ngl_pinned: false,
            pinned_ngl: None,
            kind: Some("embedding".to_string()),
            context_floor: None,
            mtp: false,
            context_auto: false,
            kv_bytes_per_token: None,
            pinned_batch_size: None,
            pinned_ubatch_size: None,
        }
    }

    fn hw(gpus: usize, per_gpu: u64) -> HardwareSummary {
        HardwareSummary {
            gpus: (0..gpus)
                .map(|_| fake_gpu("NVIDIA GeForce RTX", per_gpu, per_gpu))
                .collect(),
            total_vram_mb: per_gpu * gpus as u64,
            free_vram_mb: per_gpu * gpus as u64,
            system_ram_mb: 128_000,
            hardware_fingerprint: format!("{gpus}x{per_gpu}"),
            vram_override_mb: None,
        }
    }

    fn sized(file_mb: u64) -> ModelSummary {
        ModelSummary {
            file_size_mb: file_mb,
            block_count: Some(65),
            max_context_from_gguf: Some(262_144),
            requested_context: 32768,
            ..small_model()
        }
        .with_sizing(true, true, Some(262_144))
    }

    #[test]
    fn planned_load_sizes_context_from_vram() {
        let cfg = FitConfig::default();
        let dual = hw(2, 24564);
        assert_eq!(
            planned_load(&dual, &sized(22_000), &cfg),
            (81920, 999, true)
        );
        let card = hw(1, 12288);
        assert_eq!(planned_load(&card, &sized(8000), &cfg), (4096, 999, true));
        assert!(
            !planned_load(&card, &sized(9000), &cfg).2,
            "MTP must not fit"
        );
        let (_, ngl, mtp) = planned_load(&card, &sized(22_000), &cfg);
        assert!(ngl < 65 && !mtp);
        let mut no_kv = sized(22_000);
        no_kv.kv_bytes_per_token = None;
        assert_eq!(planned_load(&dual, &no_kv, &cfg).0, 32768);
        let mut pinned = sized(22_000);
        pinned.context_auto = false;
        pinned.requested_context = 49152;
        assert_eq!(planned_load(&dual, &pinned, &cfg).0, 49152);
        let single = FitPlanner::new(card, sized(8000), cfg);
        assert!(single.current_plan().split_mode.is_none());
    }

    #[test]
    fn ladder_has_planned_plus_three_levels() {
        let planner = FitPlanner::new(hw(2, 24564), sized(22_000), FitConfig::default());
        let plans = planner.all_plans();
        let of = |f: fn(&FitPlan) -> u32| plans.iter().map(f).collect::<Vec<_>>();
        assert_eq!(of(|p| u32::from(p.level)), [0, 1, 2, 3]);
        assert_eq!(of(|p| p.context_size), [81920, 61440, 40960, 4096]);
        assert_eq!(of(|p| u32::from(p.cache_type_k.is_some())), [0, 0, 1, 1]);
        assert_eq!(of(|p| u32::from(p.mtp)), [1, 1, 1, 0]);
        assert_eq!(plans[3].ngl, 999, "weights fit: stay on the GPU");
    }

    #[test]
    fn ctx_floor_is_never_crossed() {
        let model = sized(22_000).with_context_floor(Some(32768));
        let planner = FitPlanner::new(hw(2, 24564), model, FitConfig::default());
        assert!(planner.all_plans().iter().all(|p| p.context_size >= 32768));
    }

    #[test]
    fn level3_reduces_gpu_layers_when_weights_do_not_fit() {
        let mut model = sized(22_000);
        model.ngl_pinned = true;
        model.pinned_ngl = Some(999);
        let mut planner = FitPlanner::new(hw(1, 12288), model, FitConfig::default());
        assert_eq!(
            planner.current_plan().ngl,
            999,
            "pinned value is tried first"
        );
        assert!(planner.all_plans().last().unwrap().ngl < 65);
        while planner.advance("OOM").is_some() {}
        assert!(planner.is_exhausted());
    }

    #[test]
    fn removing_mtp_strips_only_switchboard_flags() {
        let args: Vec<String> = "--spec-type draft-mtp --spec-draft-n-max 3 --parallel 1"
            .split(' ')
            .map(String::from)
            .collect();
        assert_eq!(strip_mtp_args(&args), ["--parallel", "1"]);
        let mut planner = FitPlanner::new(hw(2, 24564), sized(22_000), FitConfig::default());
        assert!(planner.drop_mtp());
        assert!(!planner.drop_mtp());
        assert!(planner.all_plans().iter().all(|p| !p.mtp));
    }

    #[test]
    fn fit_is_enabled_by_default() {
        assert!(FitConfig::default().enabled);
    }

    #[test]
    fn small_model_single_gpu_fits_immediately() {
        let hw = single_gpu_hardware();
        let model = small_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        let plan = planner.current_plan();
        assert_eq!(plan.context_size, 32768);
        assert_eq!(plan.ngl, 999);
        assert!(plan.cache_type_k.is_none());
    }

    #[test]
    fn large_model_generates_fallback_ladder() {
        let hw = single_gpu_hardware();
        let model = large_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        // Should have multiple plans
        assert!(planner.total_plans() > 1);

        // First plan: full context, default KV
        let first = planner.current_plan();
        assert_eq!(first.context_size, 32768);
        assert!(first.cache_type_k.is_none());
    }

    #[test]
    fn dual_gpu_computes_tensor_split() {
        let hw = dual_gpu_hardware();
        let model = small_model();
        let config = FitConfig {
            multi_gpu: "auto".to_string(),
            split_mode: "layer".to_string(),
            ..FitConfig::default()
        };
        let planner = FitPlanner::new(hw, model, config);

        let plan = planner.current_plan();
        assert!(plan.split_mode.is_some());
        assert!(plan.tensor_split.is_some());
        let ts = plan.tensor_split.as_ref().unwrap();
        assert_eq!(ts.len(), 2);
        // Both GPUs have equal free VRAM, so ratio should be 1.0, 1.0
        assert!((ts[0] - 1.0).abs() < 0.01);
        assert!((ts[1] - 1.0).abs() < 0.01);
    }

    #[test]
    fn pinned_ngl_is_respected() {
        let hw = single_gpu_hardware();
        let mut model = small_model();
        model.ngl_pinned = true;
        model.pinned_ngl = Some(24);
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        let plan = planner.current_plan();
        assert_eq!(plan.ngl, 24);
    }

    #[test]
    fn context_clamped_to_minimum() {
        let hw = single_gpu_hardware();
        let model = ModelSummary {
            requested_context: 8192,
            ..large_model()
        };
        // Default context_steps are [1.0, 0.75, 0.5, 0.25]; 0.25 * 8192 = 2048 < 4096 minimum
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        // All plans should have context >= 4096 (the minimum)
        for plan in &planner.plans {
            assert!(
                plan.context_size >= 4096,
                "ctx={} < 4096",
                plan.context_size
            );
        }
    }

    #[test]
    fn apply_plan_to_args_rewrites_flags() {
        let base = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-c".to_string(),
            "32768".to_string(),
            "-ngl".to_string(),
            "999".to_string(),
        ];
        let plan = FitPlan {
            context_size: 16384,
            ngl: 50,
            split_mode: Some("layer".to_string()),
            tensor_split: Some(vec![1.0, 1.0]),
            cache_type_k: Some("q8_0".to_string()),
            cache_type_v: Some("q8_0".to_string()),
            reason: "test".to_string(),
            attempt: 2,
            batch_size: None,
            ubatch_size: None,
            mtp: false,
            level: 0,
        };
        let args = FitPlanner::apply_plan_to_args(&base, &plan);
        let args_str = args.join(" ");
        assert!(args_str.contains("-c 16384"), "args: {args_str}");
        assert!(args_str.contains("-ngl 50"), "args: {args_str}");
        assert!(args_str.contains("--split-mode layer"), "args: {args_str}");
        assert!(
            args_str.contains("--tensor-split 1.0,1.0"),
            "args: {args_str}"
        );
        assert!(args_str.contains("--cache-type-k q8_0"), "args: {args_str}");
        assert!(args_str.contains("--cache-type-v q8_0"), "args: {args_str}");
    }

    #[test]
    fn hardware_fingerprint_single_gpu() {
        let gpus = vec![fake_gpu("NVIDIA GeForce RTX 4090", 24564, 22000)];
        let fp = compute_hardware_fingerprint(&gpus, 24564);
        // Last token of "NVIDIA GeForce RTX 4090" is "4090"
        assert_eq!(fp, "1x4090-24564");
    }

    #[test]
    fn hardware_fingerprint_dual_gpu() {
        let gpus = vec![
            fake_gpu("NVIDIA GeForce RTX 4090", 24564, 22000),
            GpuDeviceInfo {
                index: 1,
                name: "NVIDIA GeForce RTX 4090".to_string(),
                total_mb: 24564,
                free_mb: 22000,
                used_mb: 2564,
                ..Default::default()
            },
        ];
        let fp = compute_hardware_fingerprint(&gpus, 49128);
        assert_eq!(fp, "2x4090-49128");
    }

    #[test]
    fn embedding_model_gets_batch_sizes() {
        let hw = single_gpu_hardware(); // 24564 MB VRAM
        let model = embedding_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        let plan = planner.current_plan();
        // A small embedding model leaves more than 8 GB headroom.
        assert_eq!(plan.batch_size, Some(4096));
        // `-ub` tracks `-b` rather than halving it: on a pooling model the
        // micro-batch is the ceiling on a single input's token count.
        assert_eq!(plan.ubatch_size, Some(4096));
    }

    #[test]
    fn chat_model_has_no_batch_sizes() {
        let hw = single_gpu_hardware();
        let model = small_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw, model, config);

        let plan = planner.current_plan();
        assert_eq!(plan.batch_size, None);
        assert_eq!(plan.ubatch_size, None);
    }

    #[test]
    fn pinned_embedding_batch_overrides_vram_tier() {
        let hw = single_gpu_hardware(); // default tier would pick 4096
        let model = embedding_model().with_pinned_batch(Some(1024), Some(1024));
        let planner = FitPlanner::new(hw, model, FitConfig::default());
        let plan = planner.current_plan();
        assert_eq!(plan.batch_size, Some(1024));
        assert_eq!(plan.ubatch_size, Some(1024));
    }

    #[test]
    fn embedding_batch_scales_up_but_never_below_the_floor() {
        // 4 GB free - 2 GB reserve - 0.5 GB weights leaves about 1.5 GB. The
        // old tiering dropped this to -b 512 / -ub 256, which then rejected
        // every chunk over 256 tokens. Headroom now buys extra batch, never
        // less than the floor; tight VRAM is handled by context/KV/-ngl.
        let hw_small = HardwareSummary {
            gpus: vec![fake_gpu("GTX 1650", 4096, 4096)],
            total_vram_mb: 4096,
            free_vram_mb: 4096,
            system_ram_mb: 16000,
            hardware_fingerprint: "1x1650-4096".to_string(),
            vram_override_mb: None,
        };
        let model = embedding_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw_small, model.clone(), config.clone());
        let plan = planner.current_plan();
        assert_eq!(plan.batch_size, Some(2048));
        assert_eq!(plan.ubatch_size, Some(2048));

        // 8 GB free - 2 GB reserve - 0.5 GB weights leaves 5.5 GB.
        let hw_medium = HardwareSummary {
            gpus: vec![fake_gpu("RTX 3060", 8192, 8192)],
            total_vram_mb: 8192,
            free_vram_mb: 8192,
            system_ram_mb: 32000,
            hardware_fingerprint: "1x3060-8192".to_string(),
            vram_override_mb: None,
        };
        let planner = FitPlanner::new(hw_medium, model.clone(), config.clone());
        let plan = planner.current_plan();
        assert_eq!(plan.batch_size, Some(2048));
        assert_eq!(plan.ubatch_size, Some(2048));

        // Large VRAM (24 GB) -> the one tier above the floor.
        let hw_large = single_gpu_hardware();
        let planner = FitPlanner::new(hw_large, model, config);
        let plan = planner.current_plan();
        assert_eq!(plan.batch_size, Some(4096));
        assert_eq!(plan.ubatch_size, Some(4096));
    }

    #[test]
    fn twelve_gb_gpu_with_six_gb_embedding_uses_balanced_profile() {
        let hw = HardwareSummary {
            gpus: vec![fake_gpu("RTX 3060", 12288, 12288)],
            total_vram_mb: 12288,
            free_vram_mb: 12288,
            system_ram_mb: 32000,
            hardware_fingerprint: "1x3060-12288".to_string(),
            vram_override_mb: None,
        };
        let model = ModelSummary {
            file_size_mb: 6144,
            requested_context: 8192,
            ..embedding_model()
        };
        let planner = FitPlanner::new(hw, model, FitConfig::default());
        let plan = planner.current_plan();

        assert_eq!(plan.context_size, 8192);
        // Context comes down under pressure; the batch floor does not.
        assert_eq!(plan.batch_size, Some(2048));
        assert_eq!(plan.ubatch_size, Some(2048));
    }

    #[test]
    fn constrained_embedding_profile_reduces_context_to_2048() {
        let hw = HardwareSummary {
            gpus: vec![fake_gpu("RTX", 8192, 8192)],
            total_vram_mb: 8192,
            free_vram_mb: 8192,
            system_ram_mb: 32000,
            hardware_fingerprint: "1xRTX-8192".to_string(),
            vram_override_mb: None,
        };
        let model = ModelSummary {
            file_size_mb: 5000,
            requested_context: 8192,
            ..embedding_model()
        };
        let planner = FitPlanner::new(hw, model, FitConfig::default());

        assert_eq!(planner.current_plan().context_size, 2048);
    }

    #[test]
    fn dual_4090_embedding_profile_uses_high_headroom_tier() {
        let hw = dual_gpu_hardware();
        let model = ModelSummary {
            file_size_mb: 6144,
            requested_context: 16384,
            ..embedding_model()
        };
        let planner = FitPlanner::new(hw, model, FitConfig::default());
        let plan = planner.current_plan();

        assert_eq!(plan.context_size, 16384);
        assert_eq!(plan.batch_size, Some(4096));
        assert_eq!(plan.ubatch_size, Some(4096));
        assert!(plan.tensor_split.is_some());
    }

    #[test]
    fn embedding_batch_fallback_ladder_descends() {
        let hw = single_gpu_hardware(); // 24 GB -> base 4096
        let model = embedding_model();
        let config = FitConfig {
            max_attempts: 4,
            ..FitConfig::default()
        };
        let planner = FitPlanner::new(hw, model, config);

        let plans = planner.all_plans();
        // First plan should have highest batch size
        let first_batch = plans[0].batch_size.unwrap();
        assert_eq!(first_batch, 4096);

        // Later plans should have smaller batch sizes
        for plan in &plans[1..] {
            let batch = plan.batch_size.unwrap();
            assert!(batch <= first_batch, "batch {batch} > first {first_batch}");
        }
    }

    #[test]
    fn embedding_batch_never_descends_below_the_floor() {
        // Even on 1 GB of VRAM, no rung of the ladder may serve a pooling
        // model below the floor — a loaded server that 500s on a 600-token
        // chunk is worse than one that had to shed context to start.
        let hw_tiny = HardwareSummary {
            gpus: vec![fake_gpu("GT 730", 1024, 800)],
            total_vram_mb: 1024,
            free_vram_mb: 800,
            system_ram_mb: 8000,
            hardware_fingerprint: "1x730-1024".to_string(),
            vram_override_mb: None,
        };
        let model = embedding_model();
        let config = FitConfig::default();
        let planner = FitPlanner::new(hw_tiny, model, config);

        let floor = crate::batch::EMBEDDING_BATCH_FLOOR;
        for plan in planner.all_plans() {
            let batch = plan.batch_size.unwrap();
            let ubatch = plan.ubatch_size.unwrap();
            assert!(batch >= floor, "batch {batch} < {floor} floor");
            assert!(ubatch >= floor, "ubatch {ubatch} < {floor} floor");
            assert!(ubatch <= batch, "ubatch {ubatch} > batch {batch}");
        }
    }

    #[test]
    fn apply_plan_writes_batch_flags() {
        let base = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-c".to_string(),
            "8192".to_string(),
            "-ngl".to_string(),
            "999".to_string(),
        ];
        let plan = FitPlan {
            context_size: 8192,
            ngl: 999,
            split_mode: None,
            tensor_split: None,
            cache_type_k: None,
            cache_type_v: None,
            reason: "test".to_string(),
            attempt: 1,
            batch_size: Some(2048),
            ubatch_size: Some(2048),
            mtp: false,
            level: 0,
        };
        let args = FitPlanner::apply_plan_to_args(&base, &plan);
        let args_str = args.join(" ");
        assert!(args_str.contains("-b 2048"), "args: {args_str}");
        assert!(args_str.contains("-ub 2048"), "args: {args_str}");
    }

    #[test]
    fn apply_plan_omits_batch_for_chat() {
        let base = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-c".to_string(),
            "32768".to_string(),
        ];
        let plan = FitPlan {
            context_size: 32768,
            ngl: 999,
            split_mode: None,
            tensor_split: None,
            cache_type_k: None,
            cache_type_v: None,
            reason: "test".to_string(),
            attempt: 1,
            batch_size: None,
            ubatch_size: None,
            mtp: false,
            level: 0,
        };
        let args = FitPlanner::apply_plan_to_args(&base, &plan);
        let args_str = args.join(" ");
        assert!(!args_str.contains("-b "), "args: {args_str}");
        assert!(!args_str.contains("-ub "), "args: {args_str}");
    }
}

#[cfg(test)]
mod minor_fix_tests {
    use super::*;

    fn gpu(total_mb: u64) -> HardwareSummary {
        HardwareSummary {
            gpus: Vec::new(),
            total_vram_mb: total_mb,
            free_vram_mb: total_mb,
            system_ram_mb: 65536,
            hardware_fingerprint: String::new(),
            vram_override_mb: None,
        }
    }

    fn model(file_mb: u64, kv: u64) -> ModelSummary {
        let mut m = ModelSummary::from_file("/x.gguf", Some(40), None, None, 32768, false, None)
            .with_sizing(false, true, Some(kv));
        m.file_size_mb = file_mb;
        m
    }

    #[test]
    fn context_is_bounded_when_the_gguf_states_no_maximum() {
        let (context, _, _) = planned_load(&gpu(48000), &model(1000, 1024), &FitConfig::default());
        assert_eq!(context, 131_072);
    }

    #[test]
    fn partial_offload_leaves_room_for_the_context() {
        // 10 GB usable, 20 GB weights, 32768 tokens * 320 KiB = 10 GB of KV.
        let config = FitConfig::default();
        let hw = gpu(10240 + u64::from(config.vram_reserve_mb));
        let (_, ngl, _) = planned_load(&hw, &model(20480, 327_680), &config);
        assert_eq!(ngl, 13);
    }

    #[test]
    fn identical_levels_are_not_launched_twice() {
        let mut m = model(1000, 1024);
        m.context_floor = Some(32768);
        m.context_auto = false;
        let plans = build_level_ladder(&gpu(48000), &m, &FitConfig::default());
        let levels: Vec<u8> = plans.iter().map(|p| p.level).collect();
        assert_eq!(levels, vec![0, 2]);
    }

    #[test]
    fn an_operator_kv_cache_type_survives_every_level() {
        let m = model(1000, 1024);
        let base: Vec<String> = ["--cache-type-k", "q4_0", "-ctv", "q4_0"]
            .map(String::from)
            .to_vec();
        for plan in build_level_ladder(&gpu(48000), &m, &FitConfig::default()) {
            let args = FitPlanner::apply_plan_to_args(&base, &plan);
            assert!(
                !args.iter().any(|a| a == "q8_0" || a == "--cache-type-v"),
                "{args:?}"
            );
        }
    }
}

#[cfg(test)]
mod cpu_only_tests {
    use super::*;

    fn cpu(ram_mb: u64) -> HardwareSummary {
        HardwareSummary {
            gpus: Vec::new(),
            total_vram_mb: 0,
            free_vram_mb: 0,
            system_ram_mb: ram_mb,
            hardware_fingerprint: "cpu-0mb".to_string(),
            vram_override_mb: None,
        }
    }

    fn model(kind: &str) -> ModelSummary {
        let mut m = ModelSummary::from_file("/x.gguf", Some(40), None, None, 8192, false, None)
            .with_kind(kind)
            .with_sizing(true, true, Some(1024));
        m.file_size_mb = 600;
        m
    }

    #[test]
    fn capacity_is_zero_only_without_any_accelerator() {
        assert_eq!(capacity_without_nvidia(false, 12), 0);
        assert_eq!(capacity_without_nvidia(true, 12), 12288);
    }

    #[test]
    fn pooling_models_run_on_cpu_sized_from_ram() {
        for kind in ["embedding", "reranker"] {
            let plans = build_fallback_ladder(&cpu(3000), &model(kind), &FitConfig::default());
            // (3000 - 600) / 2 = 1200 MB of headroom.
            assert_eq!(plans[0].context_size, 2048, "{kind}");
            for plan in &plans {
                assert_eq!(plan.ngl, 0);
                assert_eq!((plan.batch_size, plan.ubatch_size), (None, None));
                assert!(plan.cache_type_k.is_none() && !plan.mtp);
            }
        }
        let roomy = build_fallback_ladder(&cpu(65536), &model("embedding"), &FitConfig::default());
        assert_eq!(roomy[0].context_size, 8192);
        assert_eq!(roomy.last().unwrap().context_size, 2048);
    }

    #[test]
    fn chat_models_on_cpu_keep_their_context() {
        let plans = build_fallback_ladder(&cpu(65536), &model("chat"), &FitConfig::default());
        assert_eq!(
            (plans[0].context_size, plans[0].ngl, plans[0].mtp),
            (8192, 0, false)
        );
    }
}

#[cfg(test)]
mod split_shard_size_tests {
    use super::*;

    #[test]
    fn model_summary_sums_complete_split_shards() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir
            .path()
            .join("Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf");
        let second = dir
            .path()
            .join("Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf");
        std::fs::write(&first, vec![0_u8; 2 * 1024 * 1024]).unwrap();
        std::fs::write(&second, vec![0_u8; 3 * 1024 * 1024]).unwrap();

        let summary = ModelSummary::from_file(
            first.to_str().unwrap(),
            Some(40),
            Some("qwen4".to_string()),
            Some(32768),
            32768,
            false,
            None,
        );

        assert_eq!(summary.file_size_mb, 5);
        assert!(summary.model_fingerprint.ends_with(":5"));
    }

    #[test]
    fn model_summary_falls_back_to_single_shard_when_incomplete() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("model-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&first, vec![0_u8; 2 * 1024 * 1024]).unwrap();

        let summary =
            ModelSummary::from_file(first.to_str().unwrap(), None, None, None, 8192, false, None);

        assert_eq!(summary.file_size_mb, 2);
    }
}
