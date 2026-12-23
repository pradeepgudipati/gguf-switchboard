use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::ModelConfig;
use crate::errors::RuntimeError;

fn default_registry_version() -> u32 {
    1
}

/// Simplified model registry — short aliases instead of full GGUF paths in API requests.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ModelsRegistry {
    #[serde(default = "default_registry_version")]
    pub version: u32,
    #[serde(default)]
    pub defaults: RegistryDefaults,
    /// When true, every `.gguf` file under `defaults.models_dir` is registered
    /// unless already listed in `[[models]]`.
    #[serde(default = "default_auto_discover")]
    pub auto_discover: bool,
    #[serde(default)]
    pub models: Vec<RegistryEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryDefaults {
    #[serde(default = "default_models_dir")]
    /// Directory or comma-separated directories scanned for llama.cpp-loadable GGUF files.
    pub models_dir: String,
    #[serde(default = "default_llama_server")]
    pub llama_server: String,
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_base_port")]
    pub base_port: u16,
    #[serde(default = "default_context_size")]
    pub context_size: u32,
    #[serde(default = "default_ngl")]
    pub ngl: u32,
    #[serde(default = "default_backend")]
    pub backend: String,
    /// `uv` invocation used for vLLM entries (`backend = "vllm"`), e.g. `"uv"`
    /// or an absolute path. Passed as `<vllm_command> run [--project <dir>] vllm serve ...`.
    #[serde(default = "default_vllm_command")]
    pub vllm_command: String,
    /// Optional `uv --project` directory pinning the vLLM environment (e.g. a
    /// project dir with vLLM installed via `uv pip install vllm`). When unset,
    /// `uv run vllm ...` resolves vLLM from the ambient/active uv environment.
    #[serde(default)]
    pub vllm_project: Option<String>,
}

fn default_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegistryEntry {
    /// Short model id used in API requests (e.g. `gemma-code`).
    pub alias: String,
    /// GGUF path relative to `models_dir` (single directory), or an absolute path.
    /// With comma-separated `models_dir` values, discovered files are stored as absolute paths.
    /// This is the llama.cpp/GGUF source only — a vLLM/safetensors source for
    /// the same alias lives in `vllm_file`/`vllm_hf_repo` below; one alias can
    /// have both, empty string when there's no GGUF source for this alias.
    pub file: String,
    /// Human-readable name for `/v1/models`. Defaults to a title-cased alias.
    #[serde(default)]
    pub display_name: Option<String>,
    /// Model role: `chat`, `coder`, `vision`, `decision`, `embedding`, or
    /// `reranker`. Inferred from alias/file when omitted.
    #[serde(default)]
    pub kind: Option<String>,
    /// When false, the model is omitted from scheduling and `/v1/models`.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub priority: bool,
    /// Backend port assigned from the registry's consecutive internal range.
    #[serde(default)]
    pub port: Option<u16>,
    /// Override `defaults.context_size` for this model.
    #[serde(default)]
    pub context_size: Option<u32>,
    /// Override `defaults.ngl` for this model (also pins against auto_ngl).
    #[serde(default)]
    pub ngl: Option<u32>,
    /// Extra `llama-server` flags appended after the default args (e.g. `--jinja`).
    #[serde(default)]
    pub extra_args: Vec<String>,
    /// Short description for `/v1/models` / Swagger (often filled by `sync-hf-metadata`).
    #[serde(default)]
    pub description: Option<String>,
    /// Model max context from GGUF/HF metadata (distinct from serving `context_size`).
    #[serde(default)]
    pub max_context_length: Option<u32>,
    /// Approximate minimum VRAM in GB (weights floor; filled by HF sync).
    #[serde(default)]
    pub min_vram_gb: Option<u32>,
    /// Capability tags (e.g. `tools`, `vision`, `reasoning`).
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Matched Hugging Face repo id (e.g. `lmstudio-community/Qwen3.5-9B-GGUF`).
    #[serde(default)]
    pub hf_repo: Option<String>,
    /// GPU fitting strategy override: "auto" | "manual".
    #[serde(default)]
    pub gpu_fit: Option<String>,
    /// Per-model split-mode override ("layer", "row", "none").
    #[serde(default)]
    pub split_mode: Option<String>,
    /// Per-model KV cache type override (e.g. "q8_0", "q4_0").
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    /// Per-model batch size override (`-b`). Controls the maximum number of tokens
    /// processed in a single batch. Important for embedding models with large inputs.
    #[serde(default)]
    pub batch_size: Option<u32>,
    /// Per-model micro-batch size override (`-ub`). Controls the physical batch size
    /// for prompt processing. Must be <= batch_size. Critical for embedding models.
    #[serde(default)]
    pub ubatch_size: Option<u32>,
    /// vLLM `--max-num-batched-tokens`: max tokens scheduled per iteration.
    /// Persisted by the adaptive pull/register probe for vLLM models.
    #[serde(default)]
    pub max_num_batched_tokens: Option<u32>,
    /// Path to a Jinja chat template file, passed as `--chat-template-file`.
    /// Overrides the model's embedded template (and the built-in Llama 3.1
    /// `llama3` auto-injection) — for models that ship a broken or missing
    /// embedded template.
    #[serde(default)]
    pub chat_template_file: Option<String>,
    /// llama-server `--reasoning-format` value (e.g. "deepseek", "none").
    #[serde(default)]
    pub reasoning_format: Option<String>,
    /// Minimum context size this model must always be served with, even after
    /// VRAM-pressure fallback reduces context on other models. Distinct from
    /// `context_size` (an exact override): `ctx` is a floor applied on top of
    /// whatever `context_size`/heuristics/fallback logic would otherwise pick.
    /// Sub-32k context silently breaks agentic tool calling in harnesses like
    /// opencode — this exists to make that failure mode impossible to hit by
    /// accident.
    #[serde(default)]
    pub ctx: Option<u32>,
    /// Explicit backend pin ("llama.cpp" | "vllm"). One alias can carry both a
    /// GGUF source (`file`/`hf_repo`) and a vLLM source (`vllm_file`/
    /// `vllm_hf_repo`) — e.g. `ggs models pull` and `ggs models pull vllm`
    /// against the same model both write into the same alias when their
    /// derived aliases match. When both are present and `backend` is unset,
    /// `expand()` prefers vLLM and falls back to llama.cpp only if vLLM's
    /// weights don't fit this hardware. Set this to force one engine and skip
    /// that auto-decision.
    #[serde(default)]
    pub backend: Option<String>,
    /// Local safetensors directory for the vLLM source of this model (set by
    /// `ggs models pull vllm`). Absolute path.
    #[serde(default)]
    pub vllm_file: Option<String>,
    /// HF repo id vLLM serves directly when there's no local `vllm_file`
    /// (matched Hugging Face repo for the vLLM/safetensors source — distinct
    /// from `hf_repo`, which is the GGUF source's repo and may differ, e.g.
    /// `bartowski/Qwen...-GGUF` vs `Qwen/Qwen...`).
    #[serde(default)]
    pub vllm_hf_repo: Option<String>,
    /// vLLM `--quantization` value (e.g. `awq`, `gptq`, `fp8`). Detected from
    /// the repo's `config.json` `quantization_config` during `models pull`.
    #[serde(default)]
    pub quantization: Option<String>,
    /// vLLM `--attention-backend` override (`FLASH_ATTN`, `FLASHINFER`, ...).
    #[serde(default)]
    pub attention_backend: Option<String>,
    /// HF repo id or local path of a speculative-decoding draft ("dspark")
    /// model, passed as vLLM's `--speculative-model`.
    #[serde(default)]
    pub draft_model: Option<String>,
    /// vLLM `--num-speculative-tokens`. Detected from the draft repo's
    /// Speculators-format `config.json` (`speculators_config`) when possible.
    #[serde(default)]
    pub num_speculative_tokens: Option<u32>,
    /// vLLM `--tensor-parallel-size`.
    #[serde(default)]
    pub tensor_parallel_size: Option<u32>,
    /// vLLM `--gpu-memory-utilization` (0.0-1.0).
    #[serde(default)]
    pub gpu_memory_utilization: Option<f32>,
    /// vLLM `--served-model-name`. Defaults to `alias` when unset.
    #[serde(default)]
    pub served_model_name: Option<String>,
    /// MTP self-speculation (`--spec-type draft-mtp`). Discover/rescan/pull
    /// record `Some(true)` when the GGUF has a drafting head; an operator's
    /// `false` is preserved and disables it. `None` = follow the GGUF header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<bool>,
}

impl Default for RegistryEntry {
    fn default() -> Self {
        Self {
            alias: String::new(),
            file: String::new(),
            display_name: None,
            kind: None,
            enabled: true,
            priority: false,
            port: None,
            context_size: None,
            ngl: None,
            extra_args: Vec::new(),
            description: None,
            max_context_length: None,
            min_vram_gb: None,
            capabilities: Vec::new(),
            hf_repo: None,
            gpu_fit: None,
            split_mode: None,
            kv_cache_type: None,
            batch_size: None,
            ubatch_size: None,
            max_num_batched_tokens: None,
            chat_template_file: None,
            reasoning_format: None,
            ctx: None,
            backend: None,
            vllm_file: None,
            vllm_hf_repo: None,
            quantization: None,
            attention_backend: None,
            draft_model: None,
            num_speculative_tokens: None,
            tensor_parallel_size: None,
            gpu_memory_utilization: None,
            served_model_name: None,
            mtp: None,
        }
    }
}

impl RegistryEntry {
    pub fn effective_kind(&self) -> String {
        self.kind
            .clone()
            .unwrap_or_else(|| infer_kind(&self.alias, &self.file))
    }

    /// True when this entry has a vLLM source (local dir or HF repo) to try.
    pub fn has_vllm_source(&self) -> bool {
        self.vllm_file.is_some() || self.vllm_hf_repo.is_some()
    }

    /// True when this entry has a GGUF file to try.
    pub fn has_gguf_source(&self) -> bool {
        !self.file.is_empty()
    }
}

/// Portable JSON export shared across tools (Open WebUI, scripts, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsJsonExport {
    pub version: u32,
    pub models_dir: String,
    pub models: Vec<ModelsJsonEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelsJsonEntry {
    pub id: String,
    pub file: String,
    pub display_name: String,
    pub kind: String,
    pub enabled: bool,
    pub priority: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_vram_gb: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<bool>,
}

impl Default for RegistryDefaults {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            llama_server: default_llama_server(),
            host: default_host(),
            base_port: default_base_port(),
            context_size: default_context_size(),
            ngl: default_ngl(),
            backend: default_backend(),
            vllm_command: default_vllm_command(),
            vllm_project: None,
        }
    }
}

fn default_models_dir() -> String {
    "/models".to_string()
}

fn default_llama_server() -> String {
    "/usr/local/bin/llama-server".to_string()
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_base_port() -> u16 {
    18081
}

fn default_context_size() -> u32 {
    16384
}

fn default_ngl() -> u32 {
    999
}

fn default_backend() -> String {
    "llama.cpp".to_string()
}

fn default_vllm_command() -> String {
    "uv".to_string()
}

fn default_auto_discover() -> bool {
    true
}

/// Resolve `llama-server` from PATH, falling back to the bundled default path.
pub fn detect_llama_server() -> String {
    if Path::new("/usr/local/bin/llama-server").is_file() {
        return "/usr/local/bin/llama-server".to_string();
    }

    if let Ok(output) = std::process::Command::new("sh")
        .arg("-c")
        .arg("command -v llama-server")
        .output()
        && output.status.success()
    {
        let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !path.is_empty() && Path::new(&path).is_file() {
            return path;
        }
    }

    default_llama_server()
}

/// Deploy check for the vLLM backend: verifies `uv` can run and that the
/// `vllm` package is importable in the resolved uv environment (ambient, or
/// the `--project <dir>` given). The probe deliberately imports the package
/// instead of running `vllm --version`: the CLI entrypoint parses engine
/// args (and infers the device type) at startup, so on GPU-less or
/// driver-broken hosts the version check itself crashes with `Can't
/// initialize NVML` / `Failed to infer device type` even though the runtime
/// is correctly installed. Returns `Err` with an actionable install or GPU
/// message when either is missing — used both before spawning a vLLM
/// backend and as a `models pull --backend vllm` preflight, so a user
/// finds out before waiting on a multi-GB download.
pub fn check_vllm_available(vllm_command: &str, vllm_project: Option<&str>) -> Result<(), String> {
    let probe = "import importlib.metadata, sys; print(importlib.metadata.version('vllm'))";
    let mut cmd = std::process::Command::new(vllm_command);
    cmd.arg("run");
    if let Some(project) = vllm_project {
        cmd.arg("--project").arg(project);
    }
    cmd.args(["python", "-c", probe]);

    match cmd.output() {
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let combined = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), stderr);
            if let Some(gpu_hint) = classify_vllm_probe_failure(&combined) {
                return Err(gpu_hint);
            }
            Err(format!(
                "vLLM not found in the configured uv environment ({vllm_command} run python -c \
                 \"import importlib.metadata ...\" failed: {}).\n\
                 Install it with:\n  uv sync --project <vllm-runtime-dir>\n\
                 See https://docs.vllm.ai/en/latest/getting_started/installation.html",
                stderr.trim()
            ))
        }
        Err(e) => Err(format!(
            "Could not run '{vllm_command}' ({e}). Install uv (https://docs.astral.sh/uv/) \
             and vLLM with: uv sync --project <vllm-runtime-dir>"
        )),
    }
}

/// Classify a failed vLLM probe as a GPU/driver problem when the output
/// matches the signatures vLLM/torch emit on hosts without a usable GPU
/// (`Can't initialize NVML`, `Failed to infer device type`, `CUDA driver
/// ... is too old`, `no CUDA-capable device`, ...). Returns `Some` with an
/// actionable message, or `None` when the output looks like a plain missing
/// install instead.
pub fn classify_vllm_probe_failure(output: &str) -> Option<String> {
    let haystack = output.to_ascii_lowercase();
    let gpu_markers = [
        "can't initialize nvml",
        "cannot initialize nvml",
        "failed to infer device type",
        "no cuda-capable device",
        "cuda driver version is insufficient",
        "cuda driver is too old",
        "nvml",
        "libcuda.so",
        "libnvidia-ml.so",
    ];
    if gpu_markers.iter().any(|marker| haystack.contains(marker)) {
        Some(
            "vLLM runtime found, but no usable GPU/driver was detected (NVML/device probe failed).\n\
             Check: `nvidia-smi`, `ls -l /dev/nvidia*`, and that CUDA_VISIBLE_DEVICES is not \
             empty/mis-set. Then confirm torch sees CUDA:\n  \
             uv run --project <vllm-runtime-dir> python -c \"import torch; print(torch.cuda.is_available())\"\n\
             See docs/troubleshooting/vllm.md — the vLLM backend requires a CUDA GPU."
                .to_string(),
        )
    } else {
        None
    }
}

/// Split `models_dir` on commas (e.g. `"/models,/data/gguf"`).
pub fn parse_models_dirs(configured: &str) -> Vec<PathBuf> {
    configured
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Join model directories into the comma-separated `models_dir` form.
pub fn format_models_dirs(dirs: &[PathBuf]) -> String {
    dirs.iter()
        .map(|d| d.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(",")
}

fn dir_identity_key(dir: &Path) -> String {
    dir.canonicalize()
        .unwrap_or_else(|_| dir.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
}

/// Well-known locations scanned after configured `models_dir` entries.
pub fn common_models_dir_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        let home = PathBuf::from(home);
        dirs.push(home.join("models"));
        dirs.push(home.join(".lmstudio").join("models"));
    }
    dirs.push(PathBuf::from("/models"));
    dirs.push(PathBuf::from("/var/lib/gguf-switchboard/models"));
    dirs
}

/// Resolve scan roots: existing configured dirs first (even if empty), then common
/// dirs that contain at least one llama.cpp-loadable GGUF. Dedupes by canonical path.
pub fn resolve_models_dirs_with_fallback(configured: &str) -> Result<Vec<PathBuf>, RuntimeError> {
    let mut resolved = Vec::new();
    let mut seen = HashSet::new();

    for dir in parse_models_dirs(configured) {
        if !dir.is_dir() {
            tracing::warn!(
                path = %dir.display(),
                "Skipping configured models_dir entry because the directory does not exist"
            );
            continue;
        }
        let key = dir_identity_key(&dir);
        if seen.insert(key) {
            resolved.push(dir);
        }
    }

    for candidate in common_models_dir_candidates() {
        if !candidate.is_dir() {
            continue;
        }
        let key = dir_identity_key(&candidate);
        if seen.contains(&key) {
            continue;
        }
        match discover_gguf_files(std::slice::from_ref(&candidate)) {
            Ok(files) if !files.is_empty() => {
                seen.insert(key);
                resolved.push(candidate);
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(
                    path = %candidate.display(),
                    error = %err,
                    "Skipping common models_dir candidate"
                );
            }
        }
    }

    if resolved.is_empty() {
        return Err(RuntimeError::ConfigError(
            "No model directories found; set defaults.models_dir, MODELS_DIR, or place GGUFs under a common path (e.g. ~/models)".to_string(),
        ));
    }

    Ok(resolved)
}

/// Result of a disk rescan that is ready to persist and hot-swap.
#[derive(Debug, Clone)]
pub struct RescanResult {
    pub registry: ModelsRegistry,
    pub models: HashMap<String, ModelConfig>,
    pub registry_json: String,
    pub added: usize,
    pub removed: usize,
    pub total: usize,
    pub models_dir: String,
}

fn relative_model_file(models_dir: &Path, path: &Path) -> String {
    if path.starts_with(models_dir) {
        path.strip_prefix(models_dir)
            .unwrap_or(path)
            .to_string_lossy()
            .trim_start_matches('/')
            .to_string()
    } else {
        path.to_string_lossy().into_owned()
    }
}

fn model_file_reference(models_dirs: &[PathBuf], path: &Path) -> String {
    if models_dirs.len() == 1 {
        relative_model_file(&models_dirs[0], path)
    } else {
        path.to_string_lossy().into_owned()
    }
}

fn normalize_file_key(models_dirs: &[PathBuf], file: &str) -> String {
    if let Ok(resolved) = resolve_model_path(models_dirs, file) {
        return resolved.to_ascii_lowercase();
    }

    let path = Path::new(file);
    let key = if path.is_absolute() {
        path.to_string_lossy().into_owned()
    } else if models_dirs.len() == 1 {
        file.trim_start_matches('/').to_string()
    } else {
        file.to_string()
    };
    key.to_ascii_lowercase()
}

/// Return true for likely LLM weight filenames; skip sidecars and adapter artifacts.
fn is_discoverable_gguf_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    !(lower.starts_with("mmproj")
        || lower.starts_with("mtp-")
        || lower.starts_with("ggml-vocab")
        || lower.contains("-mmproj")
        || lower.contains("-lora")
        || lower.contains("-projector")
        || lower.contains("projector")
        || lower.contains("-adapter")
        || lower.contains("adapter")
        || lower.contains("tokenizer")
        || lower.ends_with("-vocab.gguf"))
}

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_METADATA_STRING: u32 = 8;
const GGUF_METADATA_UINT32: u32 = 4;
const GGUF_METADATA_INT32: u32 = 5;
const GGUF_METADATA_UINT64: u32 = 10;
const GGUF_METADATA_INT64: u32 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufSkipReason {
    BadName,
    BadMagic,
    BadVersion,
    NoTensors,
    BadArch,
    BadType,
    ZeroBlockCount,
    Unreadable,
}

impl std::fmt::Display for GgufSkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadName => write!(f, "filename looks like a sidecar or adapter"),
            Self::BadMagic => write!(f, "missing GGUF magic"),
            Self::BadVersion => write!(f, "unsupported GGUF version (need 2 or 3)"),
            Self::NoTensors => write!(f, "tensor_count is 0"),
            Self::BadArch => write!(f, "architecture is not a standalone llama.cpp model"),
            Self::BadType => write!(f, "general.type is lora/vocab (not a full model)"),
            Self::ZeroBlockCount => write!(f, "architecture block_count is 0"),
            Self::Unreadable => write!(f, "could not read GGUF metadata prefix"),
        }
    }
}

#[derive(Debug, Default)]
pub struct GgufMetadata {
    pub version: u32,
    pub tensor_count: u64,
    pub architecture: Option<String>,
    pub file_type: Option<String>,
    pub block_count: Option<u64>,
    /// Maximum context length from `{arch}.context_length` GGUF KV pair.
    pub context_length: Option<u64>,
    /// Decision-model marker from `{arch}.decision.type` (e.g. `nimble` on
    /// Bespoke-Nimble) — authoritative file ground truth that this model is
    /// served via `/v1/systemone`, not chat.
    pub decision_type: Option<String>,
    /// Drafting-head (multi-token prediction) layer count from
    /// `{arch}.nextn_predict_layers`. `Some(n > 0)` means llama.cpp can run
    /// MTP self-speculation with `--spec-type draft-mtp`.
    pub nextn_predict_layers: Option<u64>,
    /// `{arch}.attention.head_count_kv` (scalar only; per-layer arrays are ignored).
    pub head_count_kv: Option<u64>,
    /// `{arch}.attention.head_count`.
    pub head_count: Option<u64>,
    /// `{arch}.embedding_length`.
    pub embedding_length: Option<u64>,
    /// `{arch}.attention.key_length` (per-head K dim).
    pub key_length: Option<u64>,
    /// `{arch}.attention.value_length` (per-head V dim).
    pub value_length: Option<u64>,
}

impl GgufMetadata {
    /// True when the file carries an MTP drafting head.
    pub fn has_drafting_head(&self) -> bool {
        self.nextn_predict_layers.is_some_and(|n| n > 0)
    }

    fn loadable_skip_reason(&self) -> Option<GgufSkipReason> {
        if !(self.version == 2 || self.version == 3) {
            return Some(GgufSkipReason::BadVersion);
        }
        if self.tensor_count == 0 {
            return Some(GgufSkipReason::NoTensors);
        }
        let Some(arch) = self.architecture.as_ref() else {
            return Some(GgufSkipReason::BadArch);
        };
        if arch.is_empty() {
            return Some(GgufSkipReason::BadArch);
        }

        let arch_lower = arch.to_ascii_lowercase();
        if matches!(
            arch_lower.as_str(),
            "clip" | "siglip" | "vit" | "wav2vec2" | "whisper" | "encoder"
        ) {
            return Some(GgufSkipReason::BadArch);
        }

        if let Some(file_type) = &self.file_type {
            let file_type_lower = file_type.to_ascii_lowercase();
            if matches!(file_type_lower.as_str(), "lora" | "vocab") {
                return Some(GgufSkipReason::BadType);
            }
        }

        if self.block_count == Some(0) {
            return Some(GgufSkipReason::ZeroBlockCount);
        }

        None
    }
}

fn read_gguf_string(data: &[u8], offset: &mut usize) -> Option<String> {
    if *offset + 8 > data.len() {
        return None;
    }
    let len = u64::from_le_bytes(data[*offset..*offset + 8].try_into().ok()?) as usize;
    *offset += 8;
    if *offset + len > data.len() {
        return None;
    }
    let value = std::str::from_utf8(&data[*offset..*offset + len])
        .ok()?
        .to_string();
    *offset += len;
    Some(value)
}

fn read_gguf_u64(data: &[u8], offset: &mut usize, value_type: u32) -> Option<u64> {
    match value_type {
        GGUF_METADATA_UINT32 | GGUF_METADATA_INT32 => {
            if *offset + 4 > data.len() {
                return None;
            }
            let value = u32::from_le_bytes(data[*offset..*offset + 4].try_into().ok()?) as u64;
            *offset += 4;
            Some(value)
        }
        GGUF_METADATA_UINT64 | GGUF_METADATA_INT64 => {
            if *offset + 8 > data.len() {
                return None;
            }
            let value = u64::from_le_bytes(data[*offset..*offset + 8].try_into().ok()?);
            *offset += 8;
            Some(value)
        }
        _ => None,
    }
}

/// True for scalar GGUF integer value types (u8 … i64).
fn is_gguf_int_type(value_type: u32) -> bool {
    matches!(value_type, 0..=5 | 10 | 11)
}

/// Read any scalar GGUF integer. Outer `None` = truncated data; inner `None`
/// = a negative signed value (meaningless for counts/lengths, so dropped).
fn read_gguf_any_int(data: &[u8], offset: &mut usize, value_type: u32) -> Option<Option<u64>> {
    let width = match value_type {
        0 | 1 => 1,
        2 | 3 => 2,
        4 | 5 => 4,
        10 | 11 => 8,
        _ => return None,
    };
    let bytes = data.get(*offset..*offset + width)?;
    *offset += width;
    let mut raw = [0u8; 8];
    raw[..width].copy_from_slice(bytes);
    let unsigned = u64::from_le_bytes(raw);
    let signed = matches!(value_type, 1 | 3 | 5 | 11);
    let negative = signed && (bytes[width - 1] & 0x80) != 0;
    Some(if negative { None } else { Some(unsigned) })
}

/// `key` is exactly `<arch>.<suffix>` (one architecture segment, no nesting
/// like `<arch>.vision.<suffix>`).
fn is_arch_key(key: &str, suffix: &str) -> bool {
    key.strip_suffix(suffix)
        .and_then(|prefix| prefix.strip_suffix('.'))
        .is_some_and(|arch| !arch.is_empty() && !arch.contains('.'))
}

/// f16 KV-cache bytes per context token:
/// `block_count * head_count_kv * (key_len + value_len) * 2`. A missing
/// key/value length falls back to `embedding_length / head_count`. `None`
/// when the shape cannot be derived from the header.
pub fn kv_bytes_per_token(meta: &GgufMetadata) -> Option<u64> {
    let blocks = meta.block_count.filter(|&n| n > 0)?;
    let kv_heads = meta.head_count_kv.filter(|&n| n > 0)?;
    let head_dim = || {
        let heads = meta.head_count.filter(|&n| n > 0)?;
        meta.embedding_length.map(|e| e / heads).filter(|&d| d > 0)
    };
    let key_len = meta.key_length.or_else(head_dim)?;
    let value_len = meta.value_length.or_else(head_dim)?;
    blocks
        .checked_mul(kv_heads)?
        .checked_mul(key_len.checked_add(value_len)?)?
        .checked_mul(2)
}

fn skip_gguf_value(data: &[u8], offset: &mut usize, value_type: u32) -> Option<()> {
    match value_type {
        0 | 1 => *offset += 1,
        2 | 3 => *offset += 2,
        4..=6 => *offset += 4,
        7 => *offset += 1,
        8 => {
            read_gguf_string(data, offset)?;
        }
        9 => {
            if *offset + 12 > data.len() {
                return None;
            }
            let array_type = u32::from_le_bytes(data[*offset..*offset + 4].try_into().ok()?);
            *offset += 4;
            let count = u64::from_le_bytes(data[*offset..*offset + 8].try_into().ok()?) as usize;
            *offset += 8;
            for _ in 0..count {
                skip_gguf_value(data, offset, array_type)?;
            }
        }
        10 | 11 => *offset += 8,
        12 => *offset += 8,
        _ => return None,
    }
    Some(())
}

fn inspect_gguf_metadata(path: &Path) -> Result<GgufMetadata, GgufSkipReason> {
    use std::io::Read;

    // Metadata is a prefix before tensor weights. Never load multi-GB GGUFs into RAM.
    // ponytail: 32 MiB ceiling — raise only if a model ships absurdly large KV headers.
    const MAX_METADATA_BYTES: u64 = 32 * 1024 * 1024;

    let mut file = std::fs::File::open(path).map_err(|_| GgufSkipReason::Unreadable)?;
    let file_len = file
        .metadata()
        .map_err(|_| GgufSkipReason::Unreadable)?
        .len();
    let to_read = file_len.min(MAX_METADATA_BYTES) as usize;
    let mut data = vec![0u8; to_read];
    file.read_exact(&mut data)
        .map_err(|_| GgufSkipReason::Unreadable)?;
    if data.len() < 24 {
        return Err(GgufSkipReason::Unreadable);
    }

    let magic = u32::from_le_bytes(
        data[0..4]
            .try_into()
            .map_err(|_| GgufSkipReason::Unreadable)?,
    );
    if magic != GGUF_MAGIC {
        return Err(GgufSkipReason::BadMagic);
    }

    let version = u32::from_le_bytes(
        data[4..8]
            .try_into()
            .map_err(|_| GgufSkipReason::Unreadable)?,
    );
    let tensor_count = u64::from_le_bytes(
        data[8..16]
            .try_into()
            .map_err(|_| GgufSkipReason::Unreadable)?,
    );
    let kv_count = u64::from_le_bytes(
        data[16..24]
            .try_into()
            .map_err(|_| GgufSkipReason::Unreadable)?,
    ) as usize;
    let mut offset = 24usize;
    let mut metadata = GgufMetadata {
        version,
        tensor_count,
        ..GgufMetadata::default()
    };

    for _ in 0..kv_count {
        let key = read_gguf_string(&data, &mut offset).ok_or(GgufSkipReason::Unreadable)?;
        if offset + 4 > data.len() {
            return Err(GgufSkipReason::Unreadable);
        }
        let value_type = u32::from_le_bytes(
            data[offset..offset + 4]
                .try_into()
                .map_err(|_| GgufSkipReason::Unreadable)?,
        );
        offset += 4;

        if value_type == GGUF_METADATA_STRING {
            let value = read_gguf_string(&data, &mut offset).ok_or(GgufSkipReason::Unreadable)?;
            match key.as_str() {
                "general.architecture" => metadata.architecture = Some(value),
                "general.type" => metadata.file_type = Some(value),
                _ if key.ends_with(".decision.type") => metadata.decision_type = Some(value),
                _ => {}
            }
        } else if key.ends_with(".block_count")
            && matches!(
                value_type,
                GGUF_METADATA_UINT32
                    | GGUF_METADATA_INT32
                    | GGUF_METADATA_UINT64
                    | GGUF_METADATA_INT64
            )
        {
            metadata.block_count = Some(
                read_gguf_u64(&data, &mut offset, value_type).ok_or(GgufSkipReason::Unreadable)?,
            );
        } else if key.ends_with(".context_length")
            && matches!(
                value_type,
                GGUF_METADATA_UINT32
                    | GGUF_METADATA_INT32
                    | GGUF_METADATA_UINT64
                    | GGUF_METADATA_INT64
            )
        {
            metadata.context_length = Some(
                read_gguf_u64(&data, &mut offset, value_type).ok_or(GgufSkipReason::Unreadable)?,
            );
        } else if let Some(slot) = is_gguf_int_type(value_type)
            .then(|| shape_slot(&mut metadata, &key))
            .flatten()
        {
            *slot = read_gguf_any_int(&data, &mut offset, value_type)
                .ok_or(GgufSkipReason::Unreadable)?;
        } else {
            skip_gguf_value(&data, &mut offset, value_type).ok_or(GgufSkipReason::Unreadable)?;
        }
    }

    Ok(metadata)
}

/// `Some(true)` when the GGUF at `path` has an MTP drafting head, else `None`
/// (registration never writes `false`; that value is the operator's).
pub fn mtp_from_header(path: &Path) -> Option<bool> {
    inspect_gguf_metadata(path)
        .ok()
        .filter(GgufMetadata::has_drafting_head)
        .map(|_| true)
}

/// Metadata field for an `<arch>.*` shape/drafting-head integer key, if any.
fn shape_slot<'a>(metadata: &'a mut GgufMetadata, key: &str) -> Option<&'a mut Option<u64>> {
    if is_arch_key(key, "nextn_predict_layers") {
        Some(&mut metadata.nextn_predict_layers)
    } else if is_arch_key(key, "attention.head_count_kv") {
        Some(&mut metadata.head_count_kv)
    } else if is_arch_key(key, "attention.head_count") {
        Some(&mut metadata.head_count)
    } else if is_arch_key(key, "embedding_length") {
        Some(&mut metadata.embedding_length)
    } else if is_arch_key(key, "attention.key_length") {
        Some(&mut metadata.key_length)
    } else if is_arch_key(key, "attention.value_length") {
        Some(&mut metadata.value_length)
    } else {
        None
    }
}

/// Cheap prefix-only validation: filename → header → architecture/type metadata.
pub fn validate_gguf_model(path: &Path) -> Result<GgufMetadata, GgufSkipReason> {
    if !is_discoverable_gguf_name(path) {
        return Err(GgufSkipReason::BadName);
    }
    let metadata = inspect_gguf_metadata(path)?;
    if let Some(reason) = metadata.loadable_skip_reason() {
        return Err(reason);
    }
    Ok(metadata)
}

/// Return true when the file looks like a standalone llama.cpp-loadable GGUF model.
fn is_llama_cpp_loadable_gguf(path: &Path) -> bool {
    match validate_gguf_model(path) {
        Ok(_) => true,
        Err(reason) => {
            tracing::debug!(
                path = %path.display(),
                reason = %reason,
                "Skipping file that is not a valid llama.cpp-loadable GGUF model"
            );
            false
        }
    }
}

/// Resolve every directory listed in `models_dir` (comma-separated).
/// Missing directories are skipped with a warning.
pub fn resolve_models_dirs(configured: &str) -> Result<Vec<PathBuf>, RuntimeError> {
    let dirs = parse_models_dirs(configured);
    if dirs.is_empty() {
        return Err(RuntimeError::ConfigError(
            "models_dir is empty; set defaults.models_dir in models.toml".to_string(),
        ));
    }

    let mut resolved = Vec::new();
    let mut missing = Vec::new();
    for dir in dirs {
        if dir.is_dir() {
            resolved.push(dir);
        } else {
            missing.push(dir.display().to_string());
        }
    }

    for path in &missing {
        tracing::warn!(
            configured = %configured,
            missing = %path,
            "Skipping models_dir entry because the directory does not exist"
        );
    }

    if resolved.is_empty() {
        return Err(RuntimeError::ConfigError(format!(
            "Models directory does not exist: {}",
            missing.join(", ")
        )));
    }

    Ok(resolved)
}

fn is_embedding_like_alias(alias: &str) -> bool {
    let lower = alias.to_ascii_lowercase();
    lower.contains("embed") || lower.contains("granite-embedding") || lower.contains("rerank")
}

fn infer_kind(alias: &str, file: &str) -> String {
    classify_model_kind(&format!("{alias} {file}")).to_string()
}

/// Classify a model name/filename into exactly one kind.
///
/// One model gets one kind — code-specialized models are `coder` only, never
/// also `chat` (they chat poorly, so clients grouping on `kind` show them
/// once, under Coder); decision models (`nimble`, `decision`, `systemone` —
/// served via llama.cpp's `/v1/systemone`, not chat) are `decision` only.
/// Priority: reranker > embedding > vision > decision > coder > chat.
pub(crate) fn classify_model_kind(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    let has_token = |w: &str| tokens.contains(&w);
    let token_contains = |s: &str| tokens.iter().any(|t| t.contains(s));
    let token_starts_with = |s: &str| tokens.iter().any(|t| t.starts_with(s));

    if token_contains("rerank") {
        return "reranker";
    }
    if token_contains("embed") {
        return "embedding";
    }
    // Vision / multimodal / video-diffusion weights — not chat LLMs.
    if has_token("vl")
        || has_token("vlm")
        || has_token("ti2v")
        || has_token("t2v")
        || has_token("i2v")
        || has_token("video")
        || has_token("diffusion")
        || token_contains("vision")
        || token_contains("mmproj")
        || token_starts_with("wan")
    {
        return "vision";
    }
    // Decision models answer typed choice/yes-no questions with probabilities
    // via `/v1/systemone` — chatting with them is meaningless.
    if token_contains("nimble") || token_contains("decision") || token_contains("systemone") {
        return "decision";
    }
    // Code-specialized models chat poorly — keep them `coder` only.
    if token_contains("coder")
        || has_token("code")
        || has_token("codes")
        || has_token("coding")
        || has_token("dev")
        || token_starts_with("codegeex")
        || token_starts_with("codestral")
        || token_starts_with("codegemma")
    {
        return "coder";
    }
    "chat"
}

fn dedupe_registry_entries(entries: &mut Vec<RegistryEntry>) {
    let mut by_file = HashMap::new();
    let mut without_file = Vec::new();
    for entry in entries.drain(..) {
        // Empty `file` means "no GGUF source" (vLLM-only entries carry theirs
        // in `vllm_file`). They must never share a file-dedupe key — an empty
        // key would fold every vLLM-only entry into one.
        if entry.file.is_empty() {
            without_file.push(entry);
            continue;
        }
        let key = file_dedupe_key(&entry.file);
        by_file
            .entry(key)
            .and_modify(|existing: &mut RegistryEntry| {
                merge_registry_entry(existing, &entry);
            })
            .or_insert(entry);
    }

    let mut by_alias = HashMap::new();
    for entry in by_file.into_values().chain(without_file) {
        let key = entry.alias.clone();
        by_alias
            .entry(key)
            .and_modify(|existing: &mut RegistryEntry| {
                merge_registry_entry(existing, &entry);
            })
            .or_insert(entry);
    }

    let mut deduped: Vec<RegistryEntry> = by_alias.into_values().collect();
    deduped.sort_by(|a, b| a.alias.cmp(&b.alias));
    *entries = deduped;
}

/// Normalize a file reference to a dedup key.
///
/// Pull stores bare filenames (`model.gguf`), auto-discover stores absolute
/// paths (`/models/model.gguf`).  We normalize to the lowercase filename so
/// both resolve to the same key.  If the path has no filename component we
/// fall back to the lowercased raw string.
fn file_dedupe_key(file: &str) -> String {
    Path::new(file)
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_else(|| file.to_ascii_lowercase())
}

/// Find the registry entry whose GGUF source is `path`.
///
/// Registry scans rewrite `file` to an absolute path when multiple model
/// directories are configured, while `models pull` stores a basename. Match
/// by resolved path so a repeat pull recognizes the existing registration
/// instead of creating a duplicate `-2` alias that the next refresh collapses.
pub(crate) fn find_gguf_entry_by_path<'a>(
    registry: &'a ModelsRegistry,
    models_dirs: &[PathBuf],
    path: &Path,
) -> Option<&'a RegistryEntry> {
    let path_str = path.to_string_lossy();
    let key = normalize_file_key(models_dirs, &path_str);
    let basename = file_dedupe_key(&path_str);
    registry.models.iter().find(|entry| {
        !entry.file.is_empty()
            && (normalize_file_key(models_dirs, &entry.file) == key
                || file_dedupe_key(&entry.file) == basename)
    })
}

fn assign_consecutive_ports(
    entries: &mut [RegistryEntry],
    base_port: u16,
) -> Result<(), RuntimeError> {
    let model_count = entries.len();
    for (index, entry) in entries.iter_mut().enumerate() {
        let offset = u16::try_from(index).map_err(|_| {
            RuntimeError::ConfigError(format!(
                "Model port range exhausted from base {base_port} for {model_count} models"
            ))
        })?;
        let port = base_port.checked_add(offset).ok_or_else(|| {
            RuntimeError::ConfigError(format!(
                "Model port range exhausted from base {base_port} for {model_count} models"
            ))
        })?;
        entry.port = Some(port);
    }
    Ok(())
}

fn merge_registry_entry(target: &mut RegistryEntry, incoming: &RegistryEntry) {
    if target.display_name.is_none() {
        target.display_name = incoming.display_name.clone();
    }
    if target.kind.is_none() {
        target.kind = incoming.kind.clone();
    }
    if target.port.is_none() {
        target.port = incoming.port;
    }
    if target.context_size.is_none() {
        target.context_size = incoming.context_size;
    }
    if target.ngl.is_none() {
        target.ngl = incoming.ngl;
    }
    if incoming.priority {
        target.priority = true;
    }
    if !incoming.enabled {
        target.enabled = false;
    }
    if target.extra_args.is_empty() {
        target.extra_args = incoming.extra_args.clone();
    }
    if target.description.is_none() {
        target.description = incoming.description.clone();
    }
    if target.max_context_length.is_none() {
        target.max_context_length = incoming.max_context_length;
    }
    if target.min_vram_gb.is_none() {
        target.min_vram_gb = incoming.min_vram_gb;
    }
    if target.capabilities.is_empty() {
        target.capabilities = incoming.capabilities.clone();
    }
    if target.hf_repo.is_none() {
        target.hf_repo = incoming.hf_repo.clone();
    }
    // One alias can carry both a GGUF source (`file`/`hf_repo`) and a vLLM
    // source (`vllm_file`/`vllm_hf_repo`, …) — fill whichever side is missing
    // so load-time dedupe never silently drops a serving source.
    if target.vllm_file.is_none() {
        target.vllm_file = incoming.vllm_file.clone();
    }
    if target.vllm_hf_repo.is_none() {
        target.vllm_hf_repo = incoming.vllm_hf_repo.clone();
    }
    if target.quantization.is_none() {
        target.quantization = incoming.quantization.clone();
    }
    if target.attention_backend.is_none() {
        target.attention_backend = incoming.attention_backend.clone();
    }
    if target.draft_model.is_none() {
        target.draft_model = incoming.draft_model.clone();
    }
    if target.num_speculative_tokens.is_none() {
        target.num_speculative_tokens = incoming.num_speculative_tokens;
    }
    if target.tensor_parallel_size.is_none() {
        target.tensor_parallel_size = incoming.tensor_parallel_size;
    }
    if target.gpu_memory_utilization.is_none() {
        target.gpu_memory_utilization = incoming.gpu_memory_utilization;
    }
    if target.served_model_name.is_none() {
        target.served_model_name = incoming.served_model_name.clone();
    }
    if target.mtp.is_none() {
        target.mtp = incoming.mtp;
    }
}

fn normalize_priority_entries(entries: &mut [RegistryEntry]) {
    let priority_indices: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.priority)
        .map(|(index, _)| index)
        .collect();

    if priority_indices.len() <= 1 {
        return;
    }

    tracing::warn!(
        count = priority_indices.len(),
        kept = priority_indices[0],
        "Multiple priority models configured; keeping only the first"
    );

    for (index, entry) in entries.iter_mut().enumerate() {
        if index != priority_indices[0] {
            entry.priority = false;
        }
    }
}

fn file_size_gb(path: &str) -> Option<f64> {
    crate::fit::path_size_bytes_including_split_shards(Path::new(path))
        .map(|bytes| bytes as f64 / 1_073_741_824.0)
}

/// Suggest a context window (`-c`) from available VRAM and model file size,
/// then apply `entry.ctx` as a floor so it can only raise the result, never
/// lower it below whatever the override/heuristics already picked.
pub fn suggest_context_size(
    vram_gb: u32,
    entry: &RegistryEntry,
    model_path: &str,
    default_context: u32,
) -> u32 {
    suggest_context_size_unfloored(vram_gb, entry, model_path, default_context)
        .max(entry.ctx.unwrap_or(0))
}

fn suggest_context_size_unfloored(
    vram_gb: u32,
    entry: &RegistryEntry,
    model_path: &str,
    default_context: u32,
) -> u32 {
    if let Some(context_size) = entry.context_size {
        return context_size;
    }

    let kind = entry.effective_kind();
    if kind == "embedding" || kind == "reranker" {
        return 8192.min(default_context);
    }

    let size_gb = file_size_gb(model_path).unwrap_or(5.0);
    let vram = f64::from(vram_gb.max(1));

    if size_gb >= 12.0 || entry.alias.contains("30b") || entry.alias.contains("70b") {
        return if vram <= 12.0 { 16384 } else { 32768 };
    }
    if size_gb >= 8.0 {
        return if vram <= 12.0 { 16384 } else { 32768 };
    }
    if vram <= 8.0 {
        return 16384;
    }
    if vram <= 12.0 {
        return 32768;
    }
    default_context.min(65536)
}

fn json_sibling_path(toml_path: &str) -> String {
    if let Some(idx) = toml_path.rfind(".toml") {
        format!("{}.json{}", &toml_path[..idx], &toml_path[idx + 5..])
    } else {
        format!("{toml_path}.json")
    }
}

fn tags_for_entry(entry: &RegistryEntry) -> Vec<String> {
    let mut tags = vec![entry.effective_kind()];
    if entry.priority {
        tags.push("priority".to_string());
    }
    if !entry.enabled {
        tags.push("disabled".to_string());
    }
    tags
}

fn priority_preference_score(alias: &str) -> u8 {
    if is_embedding_like_alias(alias) {
        return 0;
    }
    let lower = alias.to_ascii_lowercase();
    if lower.contains("gemma-4-e4b") {
        return 10;
    }
    if lower.contains("gemma") || lower.contains("qwen") || lower.contains("llama") {
        return 5;
    }
    1
}

fn default_priority_index(models: &[RegistryEntry]) -> Option<usize> {
    models
        .iter()
        .enumerate()
        .filter(|(_, entry)| priority_preference_score(&entry.alias) > 0)
        .max_by_key(|(_, entry)| priority_preference_score(&entry.alias))
        .map(|(index, _)| index)
}

fn assign_default_priority(
    registry: &mut ModelsRegistry,
    models_dirs: &[PathBuf],
    merge_from: Option<&ModelsRegistry>,
) {
    if registry.models.iter().any(|entry| entry.priority) {
        return;
    }

    if let Some(existing) = merge_from
        && let Some(prev_priority) = existing.models.iter().find(|entry| entry.priority)
    {
        let prev_key = normalize_file_key(models_dirs, &prev_priority.file);
        if let Some(entry) = registry
            .models
            .iter_mut()
            .find(|entry| normalize_file_key(models_dirs, &entry.file) == prev_key)
        {
            entry.priority = true;
            return;
        }
    }

    if let Some(index) = default_priority_index(&registry.models) {
        registry.models[index].priority = true;
        return;
    }

    if let Some(entry) = registry.models.first_mut() {
        entry.priority = true;
    }
}

pub(crate) fn resolve_model_path(
    models_dirs: &[PathBuf],
    file: &str,
) -> Result<String, RuntimeError> {
    let path = Path::new(file);
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else if models_dirs.len() == 1 {
        models_dirs[0].join(file)
    } else {
        models_dirs
            .iter()
            .map(|dir| dir.join(file))
            .find(|candidate| candidate.exists())
            .ok_or_else(|| {
                RuntimeError::ConfigError(format!(
                    "GGUF file not found for alias: '{file}' (searched {} models_dir entries)",
                    models_dirs.len()
                ))
            })?
    };

    let canonical = resolved.to_string_lossy().into_owned();
    if !Path::new(&canonical).exists() {
        return Err(RuntimeError::ConfigError(format!(
            "GGUF file not found for alias: '{canonical}'"
        )));
    }
    Ok(canonical)
}

fn build_existing_file_map(
    existing: &ModelsRegistry,
    models_dirs: &[PathBuf],
) -> HashMap<String, RegistryEntry> {
    existing
        .models
        .iter()
        .map(|entry| (normalize_file_key(models_dirs, &entry.file), entry.clone()))
        .collect()
}

/// True when a stored vLLM source still points at something servable:
/// a repo-only entry (no local dir) has nothing to validate, otherwise the
/// local directory must still exist (absolute, or relative to a scan dir).
fn vllm_source_present(models_dirs: &[PathBuf], entry: &RegistryEntry) -> bool {
    match entry.vllm_file.as_deref().map(str::trim) {
        None | Some("") => true,
        Some(dir) => {
            let path = Path::new(dir);
            if path.is_absolute() {
                return path.is_dir();
            }
            models_dirs.iter().any(|base| base.join(dir).is_dir())
        }
    }
}

impl ModelsRegistry {
    pub fn load(path: &str) -> Result<Self, RuntimeError> {
        if path.ends_with(".json") {
            return Self::load_json(path);
        }
        Self::load_toml(path)
    }

    fn load_toml(path: &str) -> Result<Self, RuntimeError> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to read models file '{path}': {e}"))
        })?;
        let mut registry: ModelsRegistry = toml::from_str(&content).map_err(RuntimeError::from)?;
        dedupe_registry_entries(&mut registry.models);
        normalize_priority_entries(&mut registry.models);
        Ok(registry)
    }

    fn load_json(path: &str) -> Result<Self, RuntimeError> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to read models file '{path}': {e}"))
        })?;
        let export: ModelsJsonExport =
            serde_json::from_str(&content).map_err(RuntimeError::from)?;
        Self::from_json_export(export)
    }

    pub fn from_json_export(export: ModelsJsonExport) -> Result<Self, RuntimeError> {
        let mut registry = ModelsRegistry {
            version: export.version,
            defaults: RegistryDefaults {
                models_dir: export.models_dir,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: export
                .models
                .into_iter()
                .map(|entry| RegistryEntry {
                    alias: entry.id,
                    file: entry.file,
                    display_name: Some(entry.display_name),
                    kind: Some(entry.kind),
                    enabled: entry.enabled,
                    priority: entry.priority,
                    port: None,
                    context_size: entry.context_size,
                    ngl: None,
                    extra_args: Vec::new(),
                    description: entry.description,
                    max_context_length: entry.max_context_length,
                    min_vram_gb: entry.min_vram_gb,
                    capabilities: entry.capabilities,
                    hf_repo: entry.hf_repo,
                    gpu_fit: None,
                    split_mode: None,
                    kv_cache_type: None,
                    batch_size: None,
                    ubatch_size: None,
                    chat_template_file: None,
                    reasoning_format: None,
                    ctx: None,
                    mtp: entry.mtp,
                    ..RegistryEntry::default()
                })
                .collect(),
        };
        dedupe_registry_entries(&mut registry.models);
        normalize_priority_entries(&mut registry.models);
        Ok(registry)
    }

    pub fn to_json_export(&self) -> ModelsJsonExport {
        ModelsJsonExport {
            version: self.version,
            models_dir: self.defaults.models_dir.clone(),
            models: self
                .models
                .iter()
                .map(|entry| ModelsJsonEntry {
                    id: entry.alias.clone(),
                    file: entry.file.clone(),
                    display_name: entry
                        .display_name
                        .clone()
                        .unwrap_or_else(|| display_name_from_alias(&entry.alias)),
                    kind: entry.effective_kind(),
                    enabled: entry.enabled,
                    priority: entry.priority,
                    context_size: entry.context_size,
                    description: entry.description.clone(),
                    max_context_length: entry.max_context_length,
                    min_vram_gb: entry.min_vram_gb,
                    capabilities: entry.capabilities.clone(),
                    hf_repo: entry.hf_repo.clone(),
                    tags: tags_for_entry(entry),
                    mtp: entry.mtp,
                })
                .collect(),
        }
    }

    pub fn write(&self, path: &str) -> Result<(), RuntimeError> {
        let content = toml::to_string_pretty(self).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to serialize models registry: {e}"))
        })?;
        std::fs::write(path, content).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to write models file '{path}': {e}"))
        })?;
        self.write_json(&json_sibling_path(path))?;
        Ok(())
    }

    pub fn write_json(&self, path: &str) -> Result<(), RuntimeError> {
        let content = serde_json::to_string_pretty(&self.to_json_export()).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to serialize models JSON: {e}"))
        })?;
        std::fs::write(path, content).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to write models JSON '{path}': {e}"))
        })?;
        Ok(())
    }

    /// Scan configured model directories for `.gguf` files and build a registry with generated aliases.
    #[allow(dead_code)] // thin wrapper; used by tests and as the no-merge discover entry point
    pub fn discover(dirs: &str) -> Result<Self, RuntimeError> {
        Self::discover_with_merge(dirs, None)
    }

    /// Scan configured model directories for `.gguf` files, optionally merging metadata from an existing registry.
    ///
    /// `dirs` may be a single path or comma-separated list (e.g. `"/models,/data/gguf"`).
    /// When merging, entries are matched by normalized `file` path. Existing
    /// `alias`, `display_name`, `priority`, and `context_size` are preserved.
    /// vLLM-only entries (`file` empty, `vllm_file`/`vllm_hf_repo` set) are
    /// carried over when their local directory still exists (or when they are
    /// repo-only with no local dir) — otherwise `register-all` and the server
    /// rescan would wipe previously registered vLLM models.
    /// Ports are normalized into a consecutive internal range.
    /// Entries whose files are gone are dropped (including when the scan finds zero GGUFs).
    pub fn discover_with_merge(
        dirs: &str,
        merge_from: Option<&Self>,
    ) -> Result<Self, RuntimeError> {
        let models_dirs = resolve_models_dirs(dirs)?;

        let mut files = discover_gguf_files(&models_dirs)?;
        files.sort();

        let base_defaults = merge_from
            .map(|existing| existing.defaults.clone())
            .unwrap_or_default();

        let llama_server = if let Some(existing) = merge_from {
            if existing.defaults.llama_server.is_empty() {
                detect_llama_server()
            } else {
                existing.defaults.llama_server.clone()
            }
        } else {
            detect_llama_server()
        };

        let mut registry = ModelsRegistry {
            defaults: {
                let mut defaults = base_defaults;
                defaults.models_dir = format_models_dirs(&models_dirs);
                defaults.llama_server = llama_server;
                defaults
            },
            version: merge_from.map(|e| e.version).unwrap_or(1),
            auto_discover: merge_from.map(|e| e.auto_discover).unwrap_or(true),
            models: Vec::new(),
        };

        if files.is_empty() {
            if let Some(existing) = merge_from {
                // No GGUFs on disk: keep defaults/settings plus any vLLM-only
                // entries whose directories still exist (repo-only entries
                // have nothing to validate, so keep them too).
                for entry in &existing.models {
                    if entry.has_vllm_source()
                        && vllm_source_present(&models_dirs, entry)
                        && !registry
                            .models
                            .iter()
                            .any(|m| m.alias.eq_ignore_ascii_case(&entry.alias))
                    {
                        let mut carried = entry.clone();
                        if !carried.file.is_empty()
                            && !resolve_model_path(&models_dirs, &carried.file)
                                .map(|p| Path::new(&p).is_file())
                                .unwrap_or(false)
                        {
                            carried.file = String::new();
                        }
                        registry.models.push(carried);
                    }
                }
                dedupe_registry_entries(&mut registry.models);
                assign_consecutive_ports(&mut registry.models, registry.defaults.base_port)?;
                assign_default_priority(&mut registry, &models_dirs, merge_from);
                normalize_priority_entries(&mut registry.models);
                return Ok(registry);
            }
            return Err(RuntimeError::ConfigError(format!(
                "No llama.cpp-loadable .gguf files found in '{dirs}'"
            )));
        }

        let existing_by_file = merge_from
            .map(|existing| build_existing_file_map(existing, &models_dirs))
            .unwrap_or_default();

        let mut used_aliases = HashSet::new();

        for path in files {
            let file = model_file_reference(&models_dirs, &path);
            let file_key = normalize_file_key(&models_dirs, &file);

            if let Some(existing) = existing_by_file.get(&file_key) {
                let alias = if used_aliases.contains(&existing.alias) {
                    dedupe_alias(&existing.alias, &mut used_aliases)
                } else {
                    used_aliases.insert(existing.alias.clone());
                    existing.alias.clone()
                };

                registry.models.push(RegistryEntry {
                    alias,
                    file,
                    display_name: existing.display_name.clone(),
                    kind: existing.kind.clone(),
                    enabled: existing.enabled,
                    priority: existing.priority,
                    port: existing.port,
                    context_size: existing.context_size,
                    ngl: existing.ngl,
                    extra_args: existing.extra_args.clone(),
                    description: existing.description.clone(),
                    max_context_length: existing.max_context_length,
                    min_vram_gb: existing.min_vram_gb,
                    capabilities: existing.capabilities.clone(),
                    hf_repo: existing.hf_repo.clone(),
                    gpu_fit: existing.gpu_fit.clone(),
                    split_mode: existing.split_mode.clone(),
                    kv_cache_type: existing.kv_cache_type.clone(),
                    batch_size: existing.batch_size,
                    ubatch_size: existing.ubatch_size,
                    max_num_batched_tokens: existing.max_num_batched_tokens,
                    chat_template_file: existing.chat_template_file.clone(),
                    reasoning_format: existing.reasoning_format.clone(),
                    ctx: existing.ctx,
                    backend: existing.backend.clone(),
                    vllm_file: existing.vllm_file.clone(),
                    vllm_hf_repo: existing.vllm_hf_repo.clone(),
                    quantization: existing.quantization.clone(),
                    attention_backend: existing.attention_backend.clone(),
                    draft_model: existing.draft_model.clone(),
                    num_speculative_tokens: existing.num_speculative_tokens,
                    tensor_parallel_size: existing.tensor_parallel_size,
                    gpu_memory_utilization: existing.gpu_memory_utilization,
                    served_model_name: existing.served_model_name.clone(),
                    // Keep an operator's choice; upgrade unset entries from the header.
                    mtp: existing.mtp.or_else(|| mtp_from_header(&path)),
                });
                continue;
            }

            let mut alias = alias_from_filename(&path);
            alias = dedupe_alias(&alias, &mut used_aliases);
            let kind = infer_kind(&alias, &file);

            registry.models.push(RegistryEntry {
                alias: alias.clone(),
                file,
                display_name: Some(display_name_from_alias(&alias)),
                kind: Some(kind),
                enabled: true,
                priority: false,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                mtp: mtp_from_header(&path),
                ..Default::default()
            });
        }

        // Preserve vLLM-only entries dropped by the GGUF-only scan above.
        // Dual-source entries (same GGUF file) already carried their vLLM
        // fields via `existing_by_file`; this handles the rest: entries with
        // no GGUF file, or whose GGUF file vanished while vLLM survives.
        if let Some(existing) = merge_from {
            for entry in &existing.models {
                if !entry.has_vllm_source() {
                    continue;
                }
                if !entry.file.is_empty() {
                    let key = normalize_file_key(&models_dirs, &entry.file);
                    if registry.models.iter().any(|m| {
                        !m.file.is_empty() && normalize_file_key(&models_dirs, &m.file) == key
                    }) {
                        continue; // dual-source already preserved
                    }
                }
                let lower = entry.alias.to_ascii_lowercase();
                if let Some(target) = registry
                    .models
                    .iter_mut()
                    .find(|m| m.alias.to_ascii_lowercase() == lower)
                {
                    // Alias collision between a discovered GGUF and a stored
                    // vLLM source: fold them into one dual-source entry rather
                    // than forking two entries with the same alias.
                    if target.vllm_file.is_none() && vllm_source_present(&models_dirs, entry) {
                        target.vllm_file = entry.vllm_file.clone();
                        if target.vllm_hf_repo.is_none() {
                            target.vllm_hf_repo = entry.vllm_hf_repo.clone();
                        }
                        if target.min_vram_gb.is_none() {
                            target.min_vram_gb = entry.min_vram_gb;
                        }
                    }
                    continue;
                }
                if !vllm_source_present(&models_dirs, entry) {
                    continue; // stale vLLM dir; don't resurrect it
                }
                let mut carried = entry.clone();
                if !carried.file.is_empty()
                    && !resolve_model_path(&models_dirs, &carried.file)
                        .map(|p| Path::new(&p).is_file())
                        .unwrap_or(false)
                {
                    carried.file = String::new();
                }
                used_aliases.insert(carried.alias.clone());
                registry.models.push(carried);
            }
        }

        dedupe_registry_entries(&mut registry.models);
        assign_consecutive_ports(&mut registry.models, registry.defaults.base_port)?;
        assign_default_priority(&mut registry, &models_dirs, merge_from);
        normalize_priority_entries(&mut registry.models);

        Ok(registry)
    }

    /// Resolve dirs (config/`MODELS_DIR` first, then common), discover, drop missing, merge, expand.
    ///
    /// When `override_dirs` is set, only those directories are scanned (no common-dir fallback).
    /// When unset, uses `merge_from.defaults.models_dir`, then `MODELS_DIR`, then common dirs.
    pub fn rescan(
        override_dirs: Option<&str>,
        merge_from: Option<&Self>,
        fallback_backend: &str,
        vram_gb: u32,
        vram_override: Option<u32>,
    ) -> Result<RescanResult, RuntimeError> {
        let previous_aliases: HashSet<String> = merge_from
            .map(|existing| existing.models.iter().map(|e| e.alias.clone()).collect())
            .unwrap_or_default();

        let dirs_str = if let Some(dirs) = override_dirs {
            let resolved = resolve_models_dirs(dirs)?;
            format_models_dirs(&resolved)
        } else {
            let mut configured = merge_from
                .map(|m| m.defaults.models_dir.clone())
                .unwrap_or_default();
            if let Ok(env_dirs) = std::env::var("MODELS_DIR") {
                let env_dirs = env_dirs.trim();
                if !env_dirs.is_empty() {
                    configured = if configured.is_empty() {
                        env_dirs.to_string()
                    } else {
                        format!("{env_dirs},{configured}")
                    };
                }
            }
            let resolved = resolve_models_dirs_with_fallback(&configured)?;
            format_models_dirs(&resolved)
        };

        let registry = Self::discover_with_merge(&dirs_str, merge_from)?;
        let models = registry.expand(fallback_backend, vram_gb, vram_override)?;
        let registry_json =
            serde_json::to_string_pretty(&registry.to_json_export()).map_err(|e| {
                RuntimeError::ConfigError(format!("Failed to serialize models JSON: {e}"))
            })?;

        let new_aliases: HashSet<String> =
            registry.models.iter().map(|e| e.alias.clone()).collect();
        let added = new_aliases.difference(&previous_aliases).count();
        let removed = previous_aliases.difference(&new_aliases).count();
        let total = registry.models.len();
        let models_dir = registry.defaults.models_dir.clone();

        Ok(RescanResult {
            registry,
            models,
            registry_json,
            added,
            removed,
            total,
            models_dir,
        })
    }

    /// Rescan, write `models_file` (+ JSON sibling), return the applied result.
    /// Fails before writing nothing on discover/expand errors; caller must not hot-swap on write failure.
    pub fn rescan_and_write(
        models_file: &str,
        override_dirs: Option<&str>,
        fallback_backend: &str,
        vram_gb: u32,
        vram_override: Option<u32>,
    ) -> Result<RescanResult, RuntimeError> {
        let merge_from = if Path::new(models_file).is_file() {
            Some(Self::load(models_file)?)
        } else {
            None
        };
        let result = Self::rescan(
            override_dirs,
            merge_from.as_ref(),
            fallback_backend,
            vram_gb,
            vram_override,
        )?;
        result.registry.write(models_file)?;
        Ok(result)
    }

    /// Expand registry entries into full `ModelConfig` map keyed by alias.
    pub fn expand(
        &self,
        fallback_backend: &str,
        vram_gb: u32,
        vram_override: Option<u32>,
    ) -> Result<HashMap<String, ModelConfig>, RuntimeError> {
        let models_dirs = resolve_models_dirs_with_fallback(&self.defaults.models_dir)?;

        let mut entries = Vec::new();
        let mut claimed_files = HashSet::new();

        for entry in &self.models {
            // One alias can carry both a GGUF source and a vLLM source (see
            // RegistryEntry::backend docs) — validate each independently and
            // drop whichever one doesn't check out, rather than rejecting the
            // whole entry. resolve_backend_and_weights() picks between
            // whatever survives.
            let mut candidate = entry.clone();

            if candidate.has_vllm_source()
                && let Some(vllm_file) = &candidate.vllm_file
            {
                let path = Path::new(vllm_file);
                let path = if path.is_absolute() {
                    path.to_path_buf()
                } else {
                    models_dirs
                        .first()
                        .map(|dir| dir.join(vllm_file))
                        .unwrap_or_else(|| path.to_path_buf())
                };
                if path.exists() {
                    claimed_files.insert(normalize_file_key(&models_dirs, vllm_file));
                } else {
                    tracing::warn!(
                        alias = %entry.alias,
                        vllm_file = %vllm_file,
                        "vLLM source path not found for this entry; dropping it \
                         (falling back to any GGUF source on the same alias)"
                    );
                    candidate.vllm_file = None;
                }
            }
            // vllm_hf_repo alone (no local dir) has nothing to validate — it's
            // resolved by vLLM itself at serve time.

            if candidate.has_gguf_source() {
                match resolve_model_path(&models_dirs, &candidate.file) {
                    Ok(path) if Path::new(&path).is_file() => {
                        if let Err(reason) = validate_gguf_model(Path::new(&path)) {
                            tracing::warn!(
                                alias = %entry.alias,
                                file = %candidate.file,
                                reason = %reason,
                                "GGUF file failed validation for this entry; dropping it \
                                 (falling back to any vLLM source on the same alias)"
                            );
                            candidate.file = String::new();
                        } else {
                            claimed_files.insert(normalize_file_key(&models_dirs, &candidate.file));
                        }
                    }
                    Ok(_) => {
                        tracing::warn!(
                            alias = %entry.alias,
                            file = %candidate.file,
                            "GGUF path is not a file for this entry; dropping it"
                        );
                        candidate.file = String::new();
                    }
                    Err(err) => {
                        tracing::warn!(
                            alias = %entry.alias,
                            file = %candidate.file,
                            error = %err,
                            "GGUF file not found for this entry; dropping it"
                        );
                        candidate.file = String::new();
                    }
                }
            }

            if !candidate.has_vllm_source() && !candidate.has_gguf_source() {
                tracing::warn!(
                    alias = %entry.alias,
                    "Skipping model entry: neither its GGUF nor vLLM source is usable"
                );
                continue;
            }

            entries.push(candidate);
        }

        if self.auto_discover {
            let mut discovered = discover_gguf_files(&models_dirs)?;
            discovered.sort();

            let mut used_aliases: HashSet<String> =
                entries.iter().map(|e| e.alias.clone()).collect();

            for path in discovered {
                let file = model_file_reference(&models_dirs, &path);
                let file_key = normalize_file_key(&models_dirs, &file);
                if claimed_files.contains(&file_key) {
                    continue;
                }
                claimed_files.insert(file_key);

                let mut alias = alias_from_filename(&path);
                alias = dedupe_alias(&alias, &mut used_aliases);
                let kind = infer_kind(&alias, &file);

                entries.push(RegistryEntry {
                    alias: alias.clone(),
                    file,
                    display_name: Some(display_name_from_alias(&alias)),
                    kind: Some(kind),
                    enabled: true,
                    priority: false,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                });
            }
        }

        entries.retain(|entry| entry.enabled);
        dedupe_registry_entries(&mut entries);
        normalize_priority_entries(&mut entries);

        if entries.is_empty() {
            return Err(RuntimeError::ConfigError(
                "Models registry defines no models (add [[models]] entries or enable auto_discover)"
                    .to_string(),
            ));
        }

        validate_unique_aliases(&entries)?;
        assign_consecutive_ports(&mut entries, self.defaults.base_port)?;

        let backend = if self.defaults.backend.is_empty() {
            fallback_backend.to_string()
        } else {
            self.defaults.backend.clone()
        };

        // Probed once per expand() call (not per model) — this is fit planning's
        // hard gate: a model whose weights cannot possibly fit in available
        // VRAM (+ system RAM for llama.cpp, which can offload) is excluded from
        // scheduling entirely rather than registered and left to OOM-loop on
        // every load attempt. This is deliberately coarse (raw weight size vs.
        // capacity, no KV cache/context math) — the real per-load fit ladders
        // (FitPlanner / VllmFitPlanner) still run and can further reduce
        // context; this only catches "no context size could ever make this work".
        let hardware_summary =
            crate::fit::HardwareSummary::probe_with_override(vram_gb, vram_override);

        let mut models = HashMap::new();
        for entry in &entries {
            let port = entry.port.ok_or_else(|| {
                RuntimeError::ConfigError(format!(
                    "Model '{}' has no assigned backend port",
                    entry.alias
                ))
            })?;

            // Preference decision: vLLM first when both sources are present
            // and vLLM's weights fit; GGUF/llama.cpp otherwise. See
            // RegistryEntry::backend docs for the full policy.
            let Some((entry_backend, weights_mb)) =
                resolve_backend_and_weights(entry, &backend, &models_dirs, &hardware_summary)
            else {
                tracing::warn!(
                    alias = %entry.alias,
                    "Skipping model: no usable source (vLLM or GGUF) fits this hardware"
                );
                continue;
            };
            if !crate::fit::hardware_can_possibly_serve(
                weights_mb,
                &hardware_summary,
                entry_backend != "vllm",
            ) {
                tracing::warn!(
                    alias = %entry.alias,
                    backend = %entry_backend,
                    weights_mb,
                    total_vram_mb = hardware_summary.total_vram_mb,
                    system_ram_mb = hardware_summary.system_ram_mb,
                    "Skipping model: this hardware cannot possibly serve it \
                     (weights exceed available VRAM, or VRAM+RAM for llama.cpp)"
                );
                continue;
            }

            let mut gguf_is_decision = false;
            let mut mtp = false;
            let mut kv_bytes = None;
            let (command, args, block_count, max_context_from_gguf, model_fingerprint) =
                if entry_backend == "vllm" {
                    build_vllm_args(entry, &self.defaults, &models_dirs, port)?
                } else {
                    let model_path = resolve_model_path(&models_dirs, &entry.file)?;
                    let context_size = suggest_context_size(
                        vram_gb,
                        entry,
                        &model_path,
                        self.defaults.context_size,
                    );
                    let ngl = entry.ngl.unwrap_or(self.defaults.ngl);
                    let extra = effective_extra_args(entry);
                    let gguf_meta = inspect_gguf_metadata(Path::new(&model_path)).ok();
                    gguf_is_decision = gguf_meta
                        .as_ref()
                        .is_some_and(|m| m.decision_type.is_some());
                    let block_count = gguf_meta
                        .as_ref()
                        .and_then(|m| m.block_count)
                        .and_then(|n| u32::try_from(n).ok());
                    let max_context_from_gguf = gguf_meta
                        .as_ref()
                        .and_then(|m| m.context_length)
                        .and_then(|n| u32::try_from(n).ok());
                    let model_fingerprint = {
                        let fname = std::path::Path::new(&model_path)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| model_path.clone());
                        let size_mb = std::fs::metadata(&model_path)
                            .map(|m| m.len() / (1024 * 1024))
                            .unwrap_or(0);
                        format!("{fname}:{size_mb}")
                    };

                    // `--flag=value` is split so the planner reads and rewrites
                    // the operator's value instead of adding a second flag.
                    let extra: Vec<String> = extra
                        .into_iter()
                        .flat_map(|arg| match arg.split_once('=') {
                            Some((flag, value))
                                if CONTEXT_FLAGS.contains(&flag) || NGL_FLAGS.contains(&flag) =>
                            {
                                vec![flag.to_string(), value.to_string()]
                            }
                            _ => vec![arg],
                        })
                        .collect();

                    let mut args = vec![
                        "-m".to_string(),
                        model_path,
                        "--host".to_string(),
                        self.defaults.host.clone(),
                        "--port".to_string(),
                        port.to_string(),
                    ];
                    if !args_have_flag(&extra, CONTEXT_FLAGS) {
                        args.extend(["-c".to_string(), context_size.to_string()]);
                    }
                    if !args_have_flag(&extra, NGL_FLAGS) {
                        args.extend(["-ngl".to_string(), ngl.to_string()]);
                    }
                    let effective_kind = entry.effective_kind();
                    let pooling = effective_kind == "embedding" || effective_kind == "reranker";
                    if pooling {
                        // Reranker (cross-encoder) models are served through llama-server's
                        // pooling/rerank path too, so they need the same `--embeddings`
                        // enablement plus the dedicated `--reranking` flag for `/rerank`.
                        args.push("--embeddings".to_string());
                        if effective_kind == "reranker" {
                            args.push("--reranking".to_string());
                        }
                    }
                    // Batch size flags. Pooling models always get planner/default
                    // values (llama.cpp embeds a sequence in one micro-batch, so a
                    // short `-ub` breaks every longer input). Generative/decision
                    // models get them only when an explicit pin or the adaptive
                    // pull/register probe (`batch_size`/`ubatch_size`) persisted a
                    // verified value; otherwise llama.cpp defaults remain.
                    if !crate::batch::has_batch_flags(&args) {
                        if pooling {
                            // Each override stands on its own: pinning only
                            // `batch_size` used to silently discard it and fall
                            // back to both defaults, because the old match
                            // required `ubatch_size` to be set as well.
                            let (default_batch, default_ubatch) =
                                crate::batch::embedding_batch_defaults();
                            let batch_size = entry.batch_size.unwrap_or(default_batch);
                            // llama-server rejects `-ub` larger than `-b`.
                            let ubatch_size =
                                entry.ubatch_size.unwrap_or(default_ubatch).min(batch_size);
                            args.push("-b".to_string());
                            args.push(batch_size.to_string());
                            args.push("-ub".to_string());
                            args.push(ubatch_size.to_string());
                        } else if entry.batch_size.is_some() || entry.ubatch_size.is_some() {
                            let batch_size = entry
                                .batch_size
                                .or(entry.ubatch_size)
                                .expect("checked at least one batch field");
                            let ubatch_size =
                                entry.ubatch_size.unwrap_or(batch_size).min(batch_size);
                            args.push("-b".to_string());
                            args.push(batch_size.to_string());
                            args.push("-ub".to_string());
                            args.push(ubatch_size.to_string());
                        }
                    }
                    // `extra` may repeat fit-managed flags already defaulted above
                    // (e.g. stale `-b`/`-ub` persisted by an older fit run). Drop
                    // those pairs so the command line has each flag exactly once;
                    // otherwise llama-server sees a bare positional value and
                    // exits with "error: invalid argument".
                    let mut extra = extra;
                    strip_fit_flag_pairs_from_slice(&mut extra);
                    args.extend(extra);
                    if let Some(cache_type) = &entry.kv_cache_type {
                        for flag in ["--cache-type-k", "--cache-type-v"] {
                            args.extend([flag.to_string(), cache_type.clone()]);
                        }
                    }

                    kv_bytes = gguf_meta.as_ref().and_then(kv_bytes_per_token);
                    let has_head = gguf_meta
                        .as_ref()
                        .is_some_and(GgufMetadata::has_drafting_head);
                    if !pooling && entry.mtp.unwrap_or(has_head) {
                        mtp = add_mtp_flags(&mut args);
                    }

                    (
                        self.defaults.llama_server.clone(),
                        args,
                        block_count,
                        max_context_from_gguf,
                        Some(model_fingerprint),
                    )
                };
            let ngl_pinned = entry_backend != "vllm"
                && (entry.ngl.is_some() || extra_args_pin_ngl(&effective_extra_args(entry)));

            // GGUF `{arch}.decision.type` is file ground truth (e.g. nimble):
            // a decision model stale-pinned as `chat` by an older pull is
            // corrected here at load — restart or POST /v1/models/refresh
            // picks it up, no models.toml edit needed. Explicit non-chat
            // pins are left alone.
            let mut kind = entry.effective_kind();
            if gguf_is_decision && (entry.kind.is_none() || entry.kind.as_deref() == Some("chat")) {
                kind = "decision".to_string();
            }

            let config = ModelConfig {
                backend: entry_backend.clone(),
                display_name: entry
                    .display_name
                    .clone()
                    .unwrap_or_else(|| display_name_from_alias(&entry.alias)),
                command,
                args,
                backend_url: format!("http://{}:{}/v1", self.defaults.host, port),
                health_url: format!("http://{}:{}/health", self.defaults.host, port),
                priority: entry.priority,
                kind,
                description: entry.description.clone(),
                max_context_length: entry.max_context_length.or(max_context_from_gguf),
                min_vram_gb: entry.min_vram_gb,
                capabilities: entry.capabilities.clone(),
                hf_repo: if entry_backend == "vllm" {
                    entry.vllm_hf_repo.clone().or_else(|| entry.hf_repo.clone())
                } else {
                    entry.hf_repo.clone()
                },
                ctx_floor: entry.ctx,
                block_count,
                ngl_pinned,
                model_fingerprint,
                // A `[defaults] context_size` the operator chose bounds auto
                // sizing; 16384 is the value older releases wrote themselves.
                max_context_from_gguf: match self.defaults.context_size {
                    ceiling if ceiling != default_context_size() => {
                        Some(max_context_from_gguf.map_or(ceiling, |m| m.min(ceiling)))
                    }
                    _ => max_context_from_gguf,
                },
                runtime_profile: None,
                mtp,
                batch_size: entry.batch_size,
                ubatch_size: entry.ubatch_size,
                context_auto: entry.context_size.is_none()
                    && !args_have_flag(&effective_extra_args(entry), CONTEXT_FLAGS),
                kv_bytes_per_token: kv_bytes,
            };
            models.insert(entry.alias.clone(), config);
        }

        Ok(models)
    }
}

/// Estimate a vLLM entry's weight size in MB: prefers the pull-time
/// `min_vram_gb` hint (set from the actual downloaded byte count), falling
/// back to scanning the local `vllm_file` directory. Returns 0 (unknown,
/// don't block on it) when serving straight from `vllm_hf_repo` with no
/// local copy and no hint.
fn vllm_weights_mb(entry: &RegistryEntry) -> u64 {
    entry
        .min_vram_gb
        .map(|gb| u64::from(gb) * 1024)
        .unwrap_or_else(|| {
            entry
                .vllm_file
                .as_deref()
                .filter(|f| !f.is_empty())
                .map(|f| {
                    let path = Path::new(f);
                    if path.is_absolute() {
                        crate::fit::sum_safetensors_mb(path)
                    } else {
                        0
                    }
                })
                .unwrap_or(0)
        })
}

/// Estimate a GGUF entry's weight size in MB from the resolved file's actual
/// size on disk. Returns 0 (unknown) when the file can't be resolved/read.
fn gguf_weights_mb(entry: &RegistryEntry, models_dirs: &[PathBuf]) -> u64 {
    resolve_model_path(models_dirs, &entry.file)
        .ok()
        .and_then(|p| std::fs::metadata(&p).ok())
        .map(|m| m.len() / (1024 * 1024))
        .unwrap_or(0)
}

/// Decide which backend serves `entry` and how big its weights are.
///
/// - An explicit `entry.backend` pin always wins (no fit-based override).
/// - Otherwise, when a vLLM source is present, prefer it — but only if its
///   weights fit this hardware (vLLM has no CPU offload). If they don't and a
///   GGUF source also exists, fall back to that instead.
/// - Otherwise, use whichever single source is present.
///
/// Returns `None` when nothing usable remains (caller skips the entry).
fn resolve_backend_and_weights(
    entry: &RegistryEntry,
    fallback_backend: &str,
    models_dirs: &[PathBuf],
    hardware: &crate::fit::HardwareSummary,
) -> Option<(String, u64)> {
    if let Some(pinned) = &entry.backend {
        let weights = if pinned == "vllm" {
            vllm_weights_mb(entry)
        } else {
            gguf_weights_mb(entry, models_dirs)
        };
        return Some((pinned.clone(), weights));
    }

    if entry.has_vllm_source() {
        let weights = vllm_weights_mb(entry);
        if crate::fit::hardware_can_possibly_serve(weights, hardware, false) {
            return Some(("vllm".to_string(), weights));
        }
        if !entry.has_gguf_source() {
            return None;
        }
        tracing::info!(
            alias = %entry.alias,
            vllm_weights_mb = weights,
            total_vram_mb = hardware.total_vram_mb,
            "vLLM source doesn't fit this hardware's VRAM; falling back to GGUF/llama.cpp \
             (this model has both sources registered under the same alias)"
        );
    }

    if entry.has_gguf_source() {
        let gguf_backend = if fallback_backend == "vllm" {
            "llama.cpp"
        } else {
            fallback_backend
        };
        return Some((
            gguf_backend.to_string(),
            gguf_weights_mb(entry, models_dirs),
        ));
    }

    None
}

/// Build the `uv run vllm serve ...` command/args for a vLLM-backed entry.
/// Returns `(command, args, block_count, max_context_from_gguf, model_fingerprint)`
/// — the last three mirror the llama.cpp branch's tuple shape but are always
/// `None` here: vLLM manages its own memory fitting (`--gpu-memory-utilization`)
/// rather than the GGUF-derived `auto_ngl`/fit-planner heuristics.
/// `(command, args, block_count, max_context_from_gguf, model_fingerprint)` —
/// shared by both the llama.cpp and vLLM branches of `expand()`'s per-entry
/// build step (the last three are always `None` for vLLM).
pub(crate) type BackendArgsResult = Result<
    (
        String,
        Vec<String>,
        Option<u32>,
        Option<u32>,
        Option<String>,
    ),
    RuntimeError,
>;

pub(crate) fn build_vllm_args(
    entry: &RegistryEntry,
    defaults: &RegistryDefaults,
    models_dirs: &[PathBuf],
    port: u16,
) -> BackendArgsResult {
    // Prefer a local safetensors directory; fall back to serving straight
    // from the HF repo id when no local copy was pulled.
    let model_ref = if let Some(vllm_file) = entry.vllm_file.as_deref().filter(|f| !f.is_empty()) {
        let path = Path::new(vllm_file);
        if path.is_absolute() {
            vllm_file.to_string()
        } else {
            models_dirs
                .first()
                .map(|dir| dir.join(vllm_file).to_string_lossy().into_owned())
                .unwrap_or_else(|| vllm_file.to_string())
        }
    } else if let Some(repo) = &entry.vllm_hf_repo {
        repo.clone()
    } else {
        return Err(RuntimeError::ConfigError(format!(
            "vLLM model '{}' has neither a local `vllm_file` path nor a `vllm_hf_repo` to serve",
            entry.alias
        )));
    };

    let served_name = entry
        .served_model_name
        .clone()
        .unwrap_or_else(|| entry.alias.clone());
    let context_size = entry
        .context_size
        .or(entry.ctx)
        .unwrap_or(defaults.context_size);

    let mut args = vec!["run".to_string()];
    if let Some(project) = &defaults.vllm_project {
        args.push("--project".to_string());
        args.push(project.clone());
    }
    args.extend([
        "vllm".to_string(),
        "serve".to_string(),
        model_ref,
        "--host".to_string(),
        defaults.host.clone(),
        "--port".to_string(),
        port.to_string(),
        "--served-model-name".to_string(),
        served_name,
        "--max-model-len".to_string(),
        context_size.to_string(),
    ]);
    if let Some(quant) = &entry.quantization {
        args.push("--quantization".to_string());
        args.push(quant.clone());
    }
    if let Some(attn) = &entry.attention_backend {
        args.push("--attention-backend".to_string());
        args.push(attn.clone());
    }
    if let Some(draft) = &entry.draft_model {
        args.push("--speculative-model".to_string());
        args.push(draft.clone());
        if let Some(n) = entry.num_speculative_tokens {
            args.push("--num-speculative-tokens".to_string());
            args.push(n.to_string());
        }
    }
    if let Some(tp) = entry.tensor_parallel_size {
        args.push("--tensor-parallel-size".to_string());
        args.push(tp.to_string());
    }
    if let Some(gmu) = entry.gpu_memory_utilization {
        args.push("--gpu-memory-utilization".to_string());
        args.push(gmu.to_string());
    }
    if let Some(max_batched) = entry.max_num_batched_tokens {
        args.push("--max-num-batched-tokens".to_string());
        args.push(max_batched.to_string());
    }
    args.extend(entry.extra_args.clone());

    Ok((defaults.vllm_command.clone(), args, None, None, None))
}

/// Flags that pin the serving context (llama.cpp and vLLM spellings).
const CONTEXT_FLAGS: &[&str] = &["-c", "--ctx-size", "--context-size", "--max-model-len"];
const NGL_FLAGS: &[&str] = &["-ngl", "--n-gpu-layers", "--gpu-layers"];

/// True when `args` contains any of `names`, as `--flag value` or `--flag=value`.
fn args_have_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|arg| {
        names.iter().any(|name| {
            arg == name
                || arg
                    .strip_prefix(name)
                    .is_some_and(|rest| rest.starts_with('='))
        })
    })
}

/// Append llama.cpp MTP self-speculation flags. Operator flags already in
/// `args` win: an explicit `--spec-type` leaves speculation entirely to the
/// operator (returns false); otherwise each of the draft-count, `--parallel`
/// and flash-attention flags is added only when absent. Returns true when
/// switchboard enabled MTP.
pub(crate) fn add_mtp_flags(args: &mut Vec<String>) -> bool {
    if args_have_flag(args, &["--spec-type"]) {
        return false;
    }
    let mut add = vec!["--spec-type".to_string(), "draft-mtp".to_string()];
    if !args_have_flag(
        args,
        &["--spec-draft-n-max", "--draft-max", "--draft-n", "--draft"],
    ) {
        add.extend(["--spec-draft-n-max".to_string(), "3".to_string()]);
    }
    if !args_have_flag(args, &["-np", "--parallel"]) {
        add.extend(["--parallel".to_string(), "1".to_string()]);
    }
    if !args_have_flag(args, &["-fa", "--flash-attn"]) {
        add.extend(["-fa".to_string(), "on".to_string()]);
    }
    args.extend(add);
    true
}

fn extra_args_pin_ngl(extra_args: &[String]) -> bool {
    extra_args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-ngl" | "--n-gpu-layers" | "--gpu-layers"))
}

/// Fit-managed flags that older releases persisted into `extra_args` (`--split-mode`,
/// `--tensor-split`, `--cache-type-k/v`, `-b`, `-ub`). Listed once so both the
/// expand-time dedup knows which flags take values.
fn fit_flag_names() -> &'static [&'static str] {
    &[
        "--split-mode",
        "--tensor-split",
        "--cache-type-k",
        "--cache-type-v",
        "-b",
        "-ub",
    ]
}

fn strip_fit_flag_pairs_from_slice(extra_args: &mut Vec<String>) {
    let fit_flags = fit_flag_names();
    let mut kept = Vec::with_capacity(extra_args.len());
    let mut skip_next = false;
    for arg in extra_args.iter() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if fit_flags.contains(&arg.as_str()) {
            skip_next = true;
            continue;
        }
        kept.push(arg.clone());
    }
    *extra_args = kept;
}

/// Llama 3.1 GGUFs often ship a tool-use chat template that makes the model
/// emit `{"name":...,"parameters":...}` even when the request has no tools.
/// Force llama.cpp's built-in `llama3` template unless the user already set
/// one — either via `extra_args` directly, or via the typed `chat_template_file`
/// field, which takes priority. Also appends `--reasoning-format` when set.
pub(crate) fn effective_extra_args(entry: &RegistryEntry) -> Vec<String> {
    let mut args = entry.extra_args.clone();

    if let Some(path) = &entry.chat_template_file {
        args.push("--chat-template-file".to_string());
        args.push(path.clone());
    } else if should_force_llama3_chat_template(entry, &args) {
        tracing::info!(
            alias = %entry.alias,
            "Applying --chat-template llama3 so Llama 3.1 answers in plain text (override via extra_args)"
        );
        args.push("--chat-template".to_string());
        args.push("llama3".to_string());
    }

    if let Some(format) = &entry.reasoning_format {
        args.push("--reasoning-format".to_string());
        args.push(format.clone());
    }

    args
}

fn should_force_llama3_chat_template(entry: &RegistryEntry, extra_args: &[String]) -> bool {
    if !is_llama_3_1_model(&entry.alias, &entry.file) {
        return false;
    }
    !extra_args.iter().any(|arg| {
        let lower = arg.to_ascii_lowercase();
        lower == "--chat-template"
            || lower == "--chat-template-file"
            || lower.starts_with("--chat-template=")
            || lower == "--jinja"
    })
}

fn is_llama_3_1_model(alias: &str, file: &str) -> bool {
    let hay = format!("{alias} {file}").to_ascii_lowercase();
    hay.contains("llama-3.1") || hay.contains("llama3.1") || hay.contains("meta-llama-3.1")
}

fn validate_unique_aliases(entries: &[RegistryEntry]) -> Result<(), RuntimeError> {
    let mut seen = HashSet::new();
    for entry in entries {
        if !seen.insert(entry.alias.clone()) {
            return Err(RuntimeError::ConfigError(format!(
                "Duplicate model alias: '{}'",
                entry.alias
            )));
        }
    }
    Ok(())
}

fn dedupe_alias(alias: &str, used: &mut HashSet<String>) -> String {
    if used.insert(alias.to_string()) {
        return alias.to_string();
    }

    let mut counter = 2;
    loop {
        let candidate = format!("{alias}-{counter}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        counter += 1;
    }
}

/// Generate a short API alias from a GGUF filename or path.
pub fn alias_from_filename(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default()
        .to_string();

    let mut alias = stem.to_ascii_lowercase();
    alias = strip_quant_suffix(&alias);
    alias = alias.replace('_', "-");
    sanitize_alias(&alias)
}

fn strip_quant_suffix(name: &str) -> String {
    let static_suffixes = ["-instruct", "-it", "-gguf", "-bf16", "-fp16", "-fp32"];

    let mut result = name.to_string();
    loop {
        let before = result.clone();

        for suffix in static_suffixes {
            if let Some(stripped) = result.strip_suffix(suffix) {
                result = stripped.to_string();
            }
        }

        if let Some(stripped) = strip_split_shard_suffix(&result) {
            result = stripped;
        }

        if let Some(stripped) = strip_dynamic_quant_suffix(&result) {
            result = stripped;
            // Unsloth Dynamic quants carry a `UD-` marker before the quant
            // label (`model-UD-Q5_K_M`); strip it with the quant suffix so the
            // alias stays `model`, matching the non-UD release.
            if let Some(stripped) = result.strip_suffix("-ud") {
                result = stripped.to_string();
            }
        }

        if result == before {
            break;
        }
    }
    result
}

/// Strip a llama.cpp split-shard marker (`-00001-of-00002`) from a stem.
fn strip_split_shard_suffix(name: &str) -> Option<String> {
    let (before_total, total) = name.rsplit_once("-of-")?;
    if total.is_empty() || !total.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (prefix, index) = before_total.rsplit_once('-')?;
    if prefix.is_empty() || index.is_empty() || !index.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(prefix.to_string())
}

fn strip_dynamic_quant_suffix(name: &str) -> Option<String> {
    let (prefix, suffix) = name.rsplit_once('-')?;
    let first = suffix.chars().next()?;
    if !matches!(first, 'q' | 'Q' | 'i' | 'I' | 'f' | 'F') {
        return None;
    }

    let digit_start = if first.eq_ignore_ascii_case(&'i') {
        suffix.chars().nth(1).filter(|c| c.is_ascii_digit())?;
        1
    } else {
        suffix.chars().nth(1).filter(|c| c.is_ascii_digit())?;
        1
    };

    let rest = &suffix[digit_start..];
    if !rest.is_empty() && !rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }

    if prefix.is_empty() {
        None
    } else {
        Some(prefix.to_string())
    }
}

fn sanitize_alias(alias: &str) -> String {
    let mut out = String::with_capacity(alias.len());
    for ch in alias.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '.' {
            out.push(ch);
        } else if ch == ' ' || ch == '_' {
            out.push('-');
        }
    }

    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed
    }
}

fn display_name_from_alias(alias: &str) -> String {
    alias
        .split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let rest: String = chars.collect();
                    format!("{}{}", first.to_ascii_uppercase(), rest)
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn discover_gguf_files(dirs: &[PathBuf]) -> Result<Vec<PathBuf>, RuntimeError> {
    let mut files = Vec::new();
    for dir in dirs {
        collect_gguf_files(dir, &mut files)?;
    }
    Ok(files)
}

fn collect_gguf_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), RuntimeError> {
    let entries = std::fs::read_dir(dir).map_err(|e| {
        RuntimeError::ConfigError(format!("Failed to read directory '{}': {e}", dir.display()))
    })?;

    for entry in entries {
        let entry = entry.map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to read directory entry: {e}"))
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(&path, out)?;
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && is_llama_cpp_loadable_gguf(&path)
        {
            out.push(path);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_ports_default_to_obscure_range() {
        assert_eq!(RegistryDefaults::default().base_port, 18081);
    }

    #[test]
    fn model_ports_are_consecutive_and_replace_existing_values() {
        let mut entries = vec![
            RegistryEntry {
                alias: "alpha".to_string(),
                port: Some(8081),
                ..Default::default()
            },
            RegistryEntry {
                alias: "beta".to_string(),
                port: None,
                ..Default::default()
            },
            RegistryEntry {
                alias: "gamma".to_string(),
                port: Some(65500),
                ..Default::default()
            },
        ];

        assign_consecutive_ports(&mut entries, 18081).unwrap();
        assert_eq!(
            entries.iter().map(|entry| entry.port).collect::<Vec<_>>(),
            vec![Some(18081), Some(18082), Some(18083)]
        );

        assign_consecutive_ports(&mut entries, 18081).unwrap();
        assert_eq!(
            entries.iter().map(|entry| entry.port).collect::<Vec<_>>(),
            vec![Some(18081), Some(18082), Some(18083)]
        );
    }

    #[test]
    fn model_ports_error_when_range_is_exhausted() {
        let mut entries = vec![RegistryEntry::default(), RegistryEntry::default()];

        let error = assign_consecutive_ports(&mut entries, u16::MAX).unwrap_err();
        assert!(matches!(error, RuntimeError::ConfigError(_)));
        assert!(error.to_string().contains("65535"));
        assert!(error.to_string().contains("2 models"));
    }

    fn write_gguf_string(buf: &mut Vec<u8>, value: &str) {
        buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buf.extend_from_slice(value.as_bytes());
    }

    fn write_minimal_gguf(path: &Path, architecture: &str) {
        write_gguf_fixture(path, 2, 1, architecture, None, None);
    }

    fn write_gguf_fixture(
        path: &Path,
        version: u32,
        tensor_count: u64,
        architecture: &str,
        file_type: Option<&str>,
        block_count: Option<u32>,
    ) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        let mut kv_count = 1u64;
        if file_type.is_some() {
            kv_count += 1;
        }
        if block_count.is_some() {
            kv_count += 1;
        }
        buf.extend_from_slice(&kv_count.to_le_bytes());
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
        write_gguf_string(&mut buf, architecture);
        if let Some(file_type) = file_type {
            write_gguf_string(&mut buf, "general.type");
            buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
            write_gguf_string(&mut buf, file_type);
        }
        if let Some(block_count) = block_count {
            let key = format!("{architecture}.block_count");
            write_gguf_string(&mut buf, &key);
            buf.extend_from_slice(&GGUF_METADATA_UINT32.to_le_bytes());
            buf.extend_from_slice(&block_count.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    }

    /// Extra `<arch>.<suffix>` KV values for `write_gguf_kv_fixture`.
    enum FixtureKv {
        U32(u32),
        U8(u8),
        ArrI32(Vec<i32>),
    }

    /// GGUF header with `general.architecture` plus arbitrary `<arch>.<suffix>`
    /// KV pairs (shape keys, drafting head, per-layer arrays).
    fn write_gguf_kv_fixture(path: &Path, architecture: &str, kvs: &[(&str, FixtureKv)]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(1 + kvs.len() as u64).to_le_bytes());
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
        write_gguf_string(&mut buf, architecture);
        for (suffix, value) in kvs {
            write_gguf_string(&mut buf, &format!("{architecture}.{suffix}"));
            match value {
                FixtureKv::U32(v) => {
                    buf.extend_from_slice(&GGUF_METADATA_UINT32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                FixtureKv::U8(v) => {
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    buf.push(*v);
                }
                FixtureKv::ArrI32(values) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&GGUF_METADATA_INT32.to_le_bytes());
                    buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for v in values {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    /// Qwen-style MTP model: 64 blocks, GQA 4 KV heads of 128, one drafting head.
    fn write_mtp_gguf(path: &Path) {
        write_gguf_kv_fixture(
            path,
            "qwen35",
            &[
                ("block_count", FixtureKv::U32(64)),
                ("attention.head_count_kv", FixtureKv::U32(4)),
                ("attention.key_length", FixtureKv::U32(128)),
                ("attention.value_length", FixtureKv::U32(128)),
                ("nextn_predict_layers", FixtureKv::U32(1)),
            ],
        );
    }

    fn mtp_test_registry(dir: &Path, entry: RegistryEntry) -> ModelsRegistry {
        ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9301,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![entry],
        }
    }

    fn mtp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("gguf-switchboard-mtp-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_nextn_and_kv_shape() {
        let dir = mtp_dir("reads-shape");
        let path = dir.join("qwen-mtp.gguf");
        write_mtp_gguf(&path);

        let meta = validate_gguf_model(&path).expect("loadable");
        assert_eq!(meta.nextn_predict_layers, Some(1));
        assert_eq!(meta.head_count_kv, Some(4));
        assert_eq!(meta.key_length, Some(128));
        assert_eq!(meta.value_length, Some(128));
        assert_eq!(kv_bytes_per_token(&meta), Some(64 * 4 * 256 * 2));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_nextn_from_small_integer_type() {
        let dir = mtp_dir("reads-u8");
        let path = dir.join("qwen-mtp-u8.gguf");
        write_gguf_kv_fixture(
            &path,
            "qwen35",
            &[("nextn_predict_layers", FixtureKv::U8(2))],
        );
        let meta = validate_gguf_model(&path).expect("loadable");
        assert_eq!(meta.nextn_predict_layers, Some(2));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn kv_bytes_falls_back_to_embedding_over_heads() {
        let meta = GgufMetadata {
            block_count: Some(32),
            head_count_kv: Some(8),
            head_count: Some(32),
            embedding_length: Some(4096),
            ..GgufMetadata::default()
        };
        // head dim = 4096 / 32 = 128 for both K and V.
        assert_eq!(kv_bytes_per_token(&meta), Some(32 * 8 * 256 * 2));
    }

    #[test]
    fn kv_shape_missing_returns_none() {
        let dir = mtp_dir("kv-missing");
        let path = dir.join("no-kv-heads.gguf");
        write_gguf_kv_fixture(
            &path,
            "llama",
            &[
                ("block_count", FixtureKv::U32(32)),
                ("attention.key_length", FixtureKv::U32(128)),
                ("attention.value_length", FixtureKv::U32(128)),
            ],
        );
        let meta = validate_gguf_model(&path).expect("loadable");
        assert_eq!(kv_bytes_per_token(&meta), None);

        // Per-layer (array-valued) head_count_kv is skipped, not misread.
        let arr = dir.join("array-kv-heads.gguf");
        write_gguf_kv_fixture(
            &arr,
            "llama",
            &[
                ("block_count", FixtureKv::U32(2)),
                ("attention.head_count_kv", FixtureKv::ArrI32(vec![4, 8])),
                ("attention.key_length", FixtureKv::U32(128)),
                ("attention.value_length", FixtureKv::U32(128)),
            ],
        );
        let meta = validate_gguf_model(&arr).expect("loadable");
        assert_eq!(meta.head_count_kv, None);
        assert_eq!(kv_bytes_per_token(&meta), None);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_adds_mtp_flags_for_head() {
        let dir = mtp_dir("expand-head");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen").unwrap();
        let args = &cfg.args;
        assert!(args.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "3"]));
        assert!(args.windows(2).any(|w| w == ["--parallel", "1"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
        assert!(cfg.mtp);
        assert_eq!(cfg.kv_bytes_per_token, Some(64 * 4 * 256 * 2));
        assert!(cfg.context_auto);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_operator_context_and_ngl_flags_appear_once() {
        let dir = mtp_dir("expand-operator-flags");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                extra_args: ["--ctx-size=4096", "-ngl", "20"].map(String::from).to_vec(),
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let args = &models.get("qwen").unwrap().args;
        let contexts = args
            .iter()
            .filter(|a| *a == "-c" || a.starts_with("--ctx-size"))
            .count();
        assert_eq!(contexts, 1, "{args:?}");
        assert_eq!(crate::context::get_context_size(args), Some(4096));
        assert_eq!(args.iter().filter(|a| *a == "-ngl").count(), 1, "{args:?}");
        assert_eq!(crate::ngl::get_ngl(args), Some(20));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_honours_operator_context_settings() {
        let dir = mtp_dir("expand-context-settings");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let mut registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                kv_cache_type: Some("q4_0".to_string()),
                ..Default::default()
            },
        );
        registry.defaults.context_size = 8192;
        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen").unwrap();
        assert_eq!(cfg.max_context_from_gguf, Some(8192));
        assert!(cfg.args.windows(2).any(|w| w == ["--cache-type-k", "q4_0"]));
        assert!(cfg.args.windows(2).any(|w| w == ["--cache-type-v", "q4_0"]));

        registry.models[0].extra_args = ["--context-size", "4096"].map(String::from).to_vec();
        let models = registry.expand("llama.cpp", 24, None).unwrap();
        assert!(!models.get("qwen").unwrap().context_auto);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_mtp_false_disables() {
        let dir = mtp_dir("expand-false");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                mtp: Some(false),
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen").unwrap();
        assert!(!cfg.args.iter().any(|a| a == "--spec-type"));
        assert!(!cfg.args.iter().any(|a| a == "--parallel"));
        assert!(!cfg.mtp);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_no_head_no_mtp_flags() {
        let dir = mtp_dir("expand-no-head");
        write_minimal_gguf(&dir.join("plain.gguf"), "llama");
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "plain".to_string(),
                file: "plain.gguf".to_string(),
                context_size: Some(8192),
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("plain").unwrap();
        assert!(!cfg.args.iter().any(|a| a == "--spec-type"));
        assert!(!cfg.args.iter().any(|a| a == "-fa"));
        assert!(!cfg.mtp);
        assert!(!cfg.context_auto);
        assert_eq!(cfg.kv_bytes_per_token, None);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_mtp_never_for_embedding_kind() {
        let dir = mtp_dir("expand-embedding");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen-embed".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                kind: Some("embedding".to_string()),
                mtp: Some(true),
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen-embed").unwrap();
        assert!(!cfg.args.iter().any(|a| a == "--spec-type"));
        assert!(!cfg.mtp);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_mtp_operator_flags_win() {
        let dir = mtp_dir("expand-operator");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                extra_args: vec![
                    "-np".to_string(),
                    "4".to_string(),
                    "--flash-attn".to_string(),
                    "off".to_string(),
                    "--ctx-size".to_string(),
                    "32768".to_string(),
                ],
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen").unwrap();
        let args = &cfg.args;
        assert!(!args.iter().any(|a| a == "--parallel"));
        assert!(!args.iter().any(|a| a == "-fa"));
        assert!(args.windows(2).any(|w| w == ["--spec-type", "draft-mtp"]));
        assert!(cfg.mtp);
        // A context flag in extra_args pins the context.
        assert!(!cfg.context_auto);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_mtp_operator_spec_type_left_alone() {
        let dir = mtp_dir("expand-spec-type");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        let registry = mtp_test_registry(
            &dir,
            RegistryEntry {
                alias: "qwen".to_string(),
                file: "qwen-mtp.gguf".to_string(),
                extra_args: vec!["--spec-type".to_string(), "ngram-simple".to_string()],
                ..Default::default()
            },
        );

        let models = registry.expand("llama.cpp", 24, None).unwrap();
        let cfg = models.get("qwen").unwrap();
        let args = &cfg.args;
        assert_eq!(args.iter().filter(|a| *a == "--spec-type").count(), 1);
        assert!(
            args.windows(2)
                .any(|w| w == ["--spec-type", "ngram-simple"])
        );
        assert!(!args.iter().any(|a| a == "--spec-draft-n-max"));
        assert!(!args.iter().any(|a| a == "--parallel"));
        assert!(!cfg.mtp);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_records_mtp_and_keeps_operator_false() {
        let dir = mtp_dir("discover");
        write_mtp_gguf(&dir.join("qwen-mtp.gguf"));
        write_minimal_gguf(&dir.join("plain.gguf"), "llama");

        let discovered = ModelsRegistry::discover(dir.to_str().unwrap()).unwrap();
        let entry = discovered
            .models
            .iter()
            .find(|e| e.file == "qwen-mtp.gguf")
            .unwrap();
        assert_eq!(entry.mtp, Some(true));
        let plain = discovered
            .models
            .iter()
            .find(|e| e.file == "plain.gguf")
            .unwrap();
        assert_eq!(plain.mtp, None);

        let mut existing = discovered.clone();
        for e in &mut existing.models {
            if e.file == "qwen-mtp.gguf" {
                e.mtp = Some(false);
            }
        }
        let rediscovered =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&existing)).unwrap();
        let rediscovered_with_false = rediscovered
            .models
            .iter()
            .find(|e| e.file == "qwen-mtp.gguf")
            .unwrap();
        assert_eq!(rediscovered_with_false.mtp, Some(false));

        // An entry from before this field existed (mtp = None) is upgraded.
        let mut legacy = discovered.clone();
        for e in &mut legacy.models {
            e.mtp = None;
        }
        let upgraded =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&legacy)).unwrap();
        assert_eq!(
            upgraded
                .models
                .iter()
                .find(|e| e.file == "qwen-mtp.gguf")
                .unwrap()
                .mtp,
            Some(true)
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mtp_survives_json_export_round_trip() {
        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults::default(),
            auto_discover: false,
            models: vec![
                RegistryEntry {
                    alias: "off".to_string(),
                    file: "off.gguf".to_string(),
                    mtp: Some(false),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "unset".to_string(),
                    file: "unset.gguf".to_string(),
                    ..Default::default()
                },
            ],
        };
        let json = serde_json::to_string(&registry.to_json_export()).unwrap();
        assert!(json.contains("\"mtp\":false"));
        // `None` stays out of the file.
        assert_eq!(json.matches("\"mtp\"").count(), 1);

        let export: ModelsJsonExport = serde_json::from_str(&json).unwrap();
        let back = ModelsRegistry::from_json_export(export).unwrap();
        let off = back.models.iter().find(|e| e.alias == "off").unwrap();
        assert_eq!(off.mtp, Some(false));
        let unset = back.models.iter().find(|e| e.alias == "unset").unwrap();
        assert_eq!(unset.mtp, None);
    }

    #[test]
    fn inspect_gguf_metadata_reads_decision_type() {
        let dir = std::env::temp_dir().join("gguf-switchboard-decision-type-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("Bespoke-Nimble-9B-v3-Q8_0.gguf");

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&427u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
        write_gguf_string(&mut buf, "qwen35");
        write_gguf_string(&mut buf, "qwen35.decision.type");
        buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
        write_gguf_string(&mut buf, "nimble");
        std::fs::write(&path, &buf).unwrap();

        let meta = validate_gguf_model(&path).expect("nimble header is loadable");
        assert_eq!(meta.architecture.as_deref(), Some("qwen35"));
        assert_eq!(meta.decision_type.as_deref(), Some("nimble"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_gguf_metadata_reads_prefix_only() {
        let dir = std::env::temp_dir().join("gguf-switchboard-inspect-prefix-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("huge-but-header-only.gguf");

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        write_gguf_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_METADATA_STRING.to_le_bytes());
        write_gguf_string(&mut buf, "llama");
        // Simulate multi-GB weights without writing multi-GB: sparse-ish padding.
        buf.resize(buf.len() + 8 * 1024 * 1024, 0);
        std::fs::write(&path, &buf).unwrap();

        let meta = inspect_gguf_metadata(&path).expect("prefix metadata");
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.tensor_count, 1);
        assert!(is_llama_cpp_loadable_gguf(&path));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_gguf_model_accepts_chat_and_embedding_arches() {
        let dir = std::env::temp_dir().join("gguf-switchboard-validate-accept-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let chat = dir.join("chat-model.gguf");
        write_minimal_gguf(&chat, "llama");
        assert!(validate_gguf_model(&chat).is_ok());

        let embed = dir.join("nomic-embed.gguf");
        write_minimal_gguf(&embed, "nomic-bert");
        assert!(validate_gguf_model(&embed).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_gguf_model_rejects_bad_name_magic_version_tensors_arch() {
        let dir = std::env::temp_dir().join("gguf-switchboard-validate-reject-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mmproj = dir.join("mmproj-model.gguf");
        write_minimal_gguf(&mmproj, "llama");
        assert_eq!(
            validate_gguf_model(&mmproj).unwrap_err(),
            GgufSkipReason::BadName
        );

        let projector = dir.join("vision-projector.gguf");
        write_minimal_gguf(&projector, "llama");
        assert_eq!(
            validate_gguf_model(&projector).unwrap_err(),
            GgufSkipReason::BadName
        );

        let bad_magic = dir.join("bad-magic.gguf");
        let mut bad = b"NOTG".to_vec();
        bad.extend_from_slice(&[0u8; 20]);
        std::fs::write(&bad_magic, bad).unwrap();
        assert_eq!(
            validate_gguf_model(&bad_magic).unwrap_err(),
            GgufSkipReason::BadMagic
        );

        let bad_version = dir.join("bad-version.gguf");
        write_gguf_fixture(&bad_version, 99, 1, "llama", None, None);
        assert_eq!(
            validate_gguf_model(&bad_version).unwrap_err(),
            GgufSkipReason::BadVersion
        );

        let no_tensors = dir.join("no-tensors.gguf");
        write_gguf_fixture(&no_tensors, 2, 0, "llama", None, None);
        assert_eq!(
            validate_gguf_model(&no_tensors).unwrap_err(),
            GgufSkipReason::NoTensors
        );

        let clip = dir.join("clip-encoder.gguf");
        write_minimal_gguf(&clip, "clip");
        assert_eq!(
            validate_gguf_model(&clip).unwrap_err(),
            GgufSkipReason::BadArch
        );

        let zero_blocks = dir.join("zero-blocks.gguf");
        write_gguf_fixture(&zero_blocks, 2, 1, "llama", None, Some(0));
        assert_eq!(
            validate_gguf_model(&zero_blocks).unwrap_err(),
            GgufSkipReason::ZeroBlockCount
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expand_skips_explicit_pin_that_fails_validation() {
        let dir = std::env::temp_dir().join("gguf-switchboard-explicit-skip-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let good = dir.join("good.gguf");
        let bad = dir.join("bad.gguf");
        write_minimal_gguf(&good, "llama");
        write_minimal_gguf(&bad, "clip");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![
                RegistryEntry {
                    alias: "good".to_string(),
                    file: "good.gguf".to_string(),
                    display_name: None,
                    kind: None,
                    enabled: true,
                    priority: false,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "bad".to_string(),
                    file: "bad.gguf".to_string(),
                    display_name: None,
                    kind: None,
                    enabled: true,
                    priority: false,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
            ],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        assert!(models.contains_key("good"));
        assert!(!models.contains_key("bad"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn alias_strips_ud_quant_and_split_shard_suffix() {
        assert_eq!(
            alias_from_filename(Path::new("Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf")),
            "qwen4-35b-a3b"
        );
        assert_eq!(
            alias_from_filename(Path::new("Qwen4-35B-A3B-UD-Q4_K_XL.gguf")),
            "qwen4-35b-a3b"
        );
    }

    #[test]
    fn alias_strips_quant_suffix() {
        assert_eq!(
            alias_from_filename(Path::new("Qwen3.5-9B-Q4_K_M.gguf")),
            "qwen3.5-9b"
        );
        assert_eq!(
            alias_from_filename(Path::new("gemma-3-4b-it-Q4_K_M.gguf")),
            "gemma-3-4b"
        );
    }

    #[test]
    fn display_name_title_cases_alias() {
        assert_eq!(display_name_from_alias("qwen3.5-9b"), "Qwen3.5 9b");
        assert_eq!(display_name_from_alias("gemma-code"), "Gemma Code");
    }

    #[test]
    fn discover_merge_preserves_customizations() {
        let dir = std::env::temp_dir().join("gguf-switchboard-merge-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("gemma-3-4b.gguf"), "gemma");
        write_minimal_gguf(&dir.join("qwen2.5-coder-7b.gguf"), "qwen2");

        let existing = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9000,
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![
                RegistryEntry {
                    alias: "gemma-code".to_string(),
                    file: "gemma-3-4b.gguf".to_string(),
                    display_name: Some("Gemma 3 Coding Model".to_string()),
                    kind: None,
                    enabled: true,
                    priority: true,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "legacy-missing".to_string(),
                    file: "removed.gguf".to_string(),
                    display_name: Some("Removed".to_string()),
                    kind: None,
                    enabled: true,
                    priority: false,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
            ],
        };

        let merged =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&existing)).unwrap();
        assert_eq!(merged.models.len(), 2);
        let gemma = merged
            .models
            .iter()
            .find(|entry| entry.file == "gemma-3-4b.gguf")
            .unwrap();
        assert_eq!(gemma.alias, "gemma-code");
        assert_eq!(gemma.display_name.as_deref(), Some("Gemma 3 Coding Model"));
        assert!(gemma.priority);
        assert!(
            merged
                .models
                .iter()
                .any(|entry| entry.alias == "qwen2.5-coder-7b")
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_merge_preserves_vllm_only_entries() {
        let dir = std::env::temp_dir().join("gguf-switchboard-merge-vllm-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("gemma-3-4b.gguf"), "gemma");
        // A real vLLM model dir on disk (config.json + *.safetensors).
        let vllm_dir = dir.join("Qwen__Qwen2.5-7B-Instruct");
        std::fs::create_dir_all(&vllm_dir).unwrap();
        std::fs::write(vllm_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(vllm_dir.join("model.safetensors"), vec![0u8; 1024]).unwrap();

        let existing = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9000,
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![
                RegistryEntry {
                    alias: "gemma-code".to_string(),
                    file: "gemma-3-4b.gguf".to_string(),
                    enabled: true,
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "qwen2.5-7b-instruct".to_string(),
                    file: String::new(),
                    enabled: true,
                    vllm_file: Some(vllm_dir.to_string_lossy().into_owned()),
                    vllm_hf_repo: Some("Qwen/Qwen2.5-7B-Instruct".to_string()),
                    ..Default::default()
                },
            ],
        };

        let merged =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&existing)).unwrap();
        assert!(
            merged
                .models
                .iter()
                .any(|e| e.alias == "qwen2.5-7b-instruct"),
            "vLLM-only entries must survive discover_with_merge; got {:?}",
            merged.models.iter().map(|e| &e.alias).collect::<Vec<_>>()
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_merge_drops_vllm_entries_whose_dir_is_gone() {
        let dir = std::env::temp_dir().join("gguf-switchboard-merge-vllm-stale-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("gemma-3-4b.gguf"), "gemma");

        let existing = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9000,
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![RegistryEntry {
                alias: "gone-vllm".to_string(),
                file: String::new(),
                enabled: true,
                vllm_file: Some("/nonexistent/vllm/Some__Model".to_string()),
                ..Default::default()
            }],
        };

        let merged =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&existing)).unwrap();
        assert!(
            !merged.models.iter().any(|e| e.alias == "gone-vllm"),
            "stale vLLM entries must be dropped; got {:?}",
            merged.models.iter().map(|e| &e.alias).collect::<Vec<_>>()
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_merge_drops_entries_when_no_gguf_found() {
        let dir = std::env::temp_dir().join("gguf-switchboard-merge-empty-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let existing = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: "/old".to_string(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "demo".to_string(),
                file: "demo.gguf".to_string(),
                display_name: Some("Demo".to_string()),
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            }],
        };

        let merged =
            ModelsRegistry::discover_with_merge(dir.to_str().unwrap(), Some(&existing)).unwrap();
        assert_eq!(merged.defaults.models_dir, dir.to_string_lossy());
        assert!(merged.models.is_empty());
        assert!(!merged.auto_discover);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_builds_backend_args() {
        let dir = std::env::temp_dir().join("gguf-switchboard-registry-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("test-model.gguf");
        write_minimal_gguf(&model_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9001,
                context_size: 4096,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "test".to_string(),
                file: "test-model.gguf".to_string(),
                display_name: Some("Test Model".to_string()),
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: Some(4096),
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let cfg = models.get("test").unwrap();
        assert_eq!(cfg.display_name, "Test Model");
        assert!(cfg.args.contains(&"-m".to_string()));
        assert!(cfg.args.contains(&model_path.to_string_lossy().to_string()));
        assert!(cfg.args.contains(&"9001".to_string()));
        assert!(cfg.args.contains(&"4096".to_string()));
        assert_eq!(cfg.backend_url, "http://127.0.0.1:9001/v1");
        assert!(!cfg.ngl_pinned);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_pins_ngl_when_model_sets_ngl() {
        let dir = std::env::temp_dir().join("gguf-switchboard-ngl-pin-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("test-model.gguf");
        write_minimal_gguf(&model_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9001,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "test".to_string(),
                file: "test-model.gguf".to_string(),
                ngl: Some(24),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let cfg = models.get("test").unwrap();
        assert!(cfg.ngl_pinned);
        assert!(cfg.args.windows(2).any(|w| w[0] == "-ngl" && w[1] == "24"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_adds_embeddings_flag_for_embedding_models() {
        let dir = std::env::temp_dir().join("gguf-switchboard-embeddings-flag-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let embed_path = dir.join("nomic-embed-text-v1.5.Q4_K_M.gguf");
        let chat_path = dir.join("chat-model.gguf");
        write_minimal_gguf(&embed_path, "nomic-bert");
        write_minimal_gguf(&chat_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9100,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![
                RegistryEntry {
                    alias: "nomic-embed-text-v1.5".to_string(),
                    file: "nomic-embed-text-v1.5.Q4_K_M.gguf".to_string(),
                    kind: Some("embedding".to_string()),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "chat-model".to_string(),
                    file: "chat-model.gguf".to_string(),
                    kind: Some("chat".to_string()),
                    ..Default::default()
                },
            ],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let embed_cfg = models.get("nomic-embed-text-v1.5").unwrap();
        assert!(
            embed_cfg.args.contains(&"--embeddings".to_string()),
            "Embedding model must have --embeddings flag"
        );

        // Verify batch size flags are added for embedding models
        assert!(
            embed_cfg.args.contains(&"-b".to_string()),
            "Embedding model must have -b (batch size) flag"
        );
        assert!(
            embed_cfg.args.contains(&"-ub".to_string()),
            "Embedding model must have -ub (micro-batch size) flag"
        );
        // Verify default batch sizes are 2048
        let b_idx = embed_cfg.args.iter().position(|a| a == "-b").unwrap();
        assert_eq!(
            embed_cfg.args[b_idx + 1],
            "2048",
            "Default batch size should be 2048"
        );
        let ub_idx = embed_cfg.args.iter().position(|a| a == "-ub").unwrap();
        assert_eq!(
            embed_cfg.args[ub_idx + 1],
            "2048",
            "Default ubatch size should be 2048"
        );

        let chat_cfg = models.get("chat-model").unwrap();
        assert!(
            !chat_cfg.args.contains(&"--embeddings".to_string()),
            "Chat model must NOT have --embeddings flag"
        );
        // Chat models should NOT have batch size flags
        assert!(
            !chat_cfg.args.contains(&"-b".to_string()),
            "Chat model must NOT have -b flag"
        );
        assert!(
            !chat_cfg.args.contains(&"-ub".to_string()),
            "Chat model must NOT have -ub flag"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_applies_probed_batch_flags_to_non_pooling_models() {
        let dir = std::env::temp_dir().join("gguf-switchboard-nonpool-batch-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let decision_path = dir.join("bespoke-nimble-9b-v3.gguf");
        let chat_path = dir.join("plain-chat.gguf");
        write_minimal_gguf(&decision_path, "llama");
        write_minimal_gguf(&chat_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9500,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![
                RegistryEntry {
                    alias: "bespoke-nimble-9b-v3".to_string(),
                    file: "bespoke-nimble-9b-v3.gguf".to_string(),
                    kind: Some("decision".to_string()),
                    batch_size: Some(4096),
                    ubatch_size: Some(4096),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "plain-chat".to_string(),
                    file: "plain-chat.gguf".to_string(),
                    kind: Some("chat".to_string()),
                    batch_size: Some(2048),
                    // `-ub` larger than `-b` is rejected by llama-server; clamp.
                    ubatch_size: Some(4096),
                    ..Default::default()
                },
            ],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let decision = models.get("bespoke-nimble-9b-v3").unwrap();
        assert!(
            decision
                .args
                .windows(2)
                .any(|w| w[0] == "-b" && w[1] == "4096"),
            "decision args: {:?}",
            decision.args
        );
        assert!(
            decision
                .args
                .windows(2)
                .any(|w| w[0] == "-ub" && w[1] == "4096"),
            "decision args: {:?}",
            decision.args
        );

        let chat = models.get("plain-chat").unwrap();
        assert!(chat.args.windows(2).any(|w| w[0] == "-b" && w[1] == "2048"));
        assert!(
            chat.args
                .windows(2)
                .any(|w| w[0] == "-ub" && w[1] == "2048"),
            "chat args: {:?}",
            chat.args
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_adds_reranking_flag_for_reranker_models() {
        let dir = std::env::temp_dir().join("gguf-switchboard-reranking-flag-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rerank_path = dir.join("bge-reranker-v2-m3.Q4_K_M.gguf");
        write_minimal_gguf(&rerank_path, "bert");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9200,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "bge-reranker-v2-m3".to_string(),
                file: "bge-reranker-v2-m3.Q4_K_M.gguf".to_string(),
                kind: Some("reranker".to_string()),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let rerank_cfg = models.get("bge-reranker-v2-m3").unwrap();
        assert!(
            rerank_cfg.args.contains(&"--embeddings".to_string()),
            "Reranker model must have --embeddings flag"
        );
        assert!(
            rerank_cfg.args.contains(&"--reranking".to_string()),
            "Reranker model must have --reranking flag"
        );
        assert!(
            rerank_cfg.args.contains(&"-b".to_string()),
            "Reranker model must have -b (batch size) flag"
        );
        assert_eq!(rerank_cfg.kind, "reranker");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn infer_kind_detects_reranker_from_alias_or_file() {
        assert_eq!(
            infer_kind("bge-reranker-v2-m3", "bge-reranker-v2-m3.gguf"),
            "reranker"
        );
        assert_eq!(
            infer_kind("some-model", "jina-reranker-v2.gguf"),
            "reranker"
        );
    }

    #[test]
    fn classify_model_kind_gives_coder_and_vision_their_own_single_kind() {
        // Coder-flavored models are `coder` only — never also `chat`.
        for name in [
            "deepseek-coder-v2-lite",
            "DeepSeek-Coder-V2-Lite-Q4_K_M.gguf",
            "kimi-dev-72b-iq4-xs",
            "Kimi-Dev-72B-Q4_K_M.gguf",
            "Qwen3-Coder-30B-Q4_K_M.gguf",
            "starcoder2-15b-Q8_0.gguf",
            "codestral-22b-v0.1-Q4_K_M.gguf",
            "codegeex4-9b-chat-Q4_K_M.gguf",
        ] {
            assert_eq!(classify_model_kind(name), "coder", "{name}");
        }
        // Vision / video-diffusion weights are `vision` only.
        for name in [
            "Qwen2.5-VL-7B-Q4_K_M.gguf",
            "wan2.2-ti2v-5b",
            "Wan2.2-TI2V-5B-Q4_K_M.gguf",
            "qwen3-vl-8b",
            "mmproj-Qwen2.5-VL-7B.gguf",
        ] {
            assert_eq!(classify_model_kind(name), "vision", "{name}");
        }
        // Plain chat stays chat; embedding/reranker untouched.
        assert_eq!(classify_model_kind("gemma-4-12b-it-qat"), "chat");
        assert_eq!(classify_model_kind("qwen-qwen3.5-9b"), "chat");
        // Decision models get their own kind — never chat.
        assert_eq!(classify_model_kind("bespoke-nimble-9b-v3"), "decision");
        assert_eq!(
            classify_model_kind("Bespoke-Nimble-9B-v3-Q8_0.gguf"),
            "decision"
        );
        assert_eq!(classify_model_kind("some-decision-model-7b"), "decision");
        assert_eq!(classify_model_kind("systemone-qa-8b"), "decision");
        assert_eq!(
            classify_model_kind("nomic-embed-text-v1.5.q4-k-m"),
            "embedding"
        );
        assert_eq!(
            classify_model_kind("bge-reranker-v2-m3-Q4_K_M.gguf"),
            "reranker"
        );
        // `code` as a substring of another word must not force coder …
        assert_eq!(classify_model_kind("encode-aromi-1b"), "chat");
        // … but an explicit coder alias still wins over the filename.
        assert_eq!(infer_kind("my-coder", "plain-model.gguf"), "coder");
    }

    #[test]
    fn expand_dedupes_stale_fit_flags_from_extra_args() {
        // Regression: stale fit flags in extra_args were appended after the
        // embedding defaults, producing `-b 2048 -ub 1024 ... -b 2048 -ub 1024`
        // plus orphaned positionals; llama-server then fails to start.
        let dir = std::env::temp_dir().join("gguf-switchboard-expand-dedupe-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("qwen3-embed.gguf");
        write_minimal_gguf(&model_path, "bert");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                base_port: 9300,
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "qwen3-embed".to_string(),
                file: "qwen3-embed.gguf".to_string(),
                kind: Some("embedding".to_string()),
                extra_args: vec![
                    "-b".to_string(),
                    "2048".to_string(),
                    "-ub".to_string(),
                    "1024".to_string(),
                ],
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        let cfg = models.get("qwen3-embed").unwrap();
        let b_count = cfg.args.iter().filter(|a| *a == "-b").count();
        let ub_count = cfg.args.iter().filter(|a| *a == "-ub").count();
        assert_eq!(b_count, 1, "duplicate -b in {:?}", cfg.args);
        assert_eq!(ub_count, 1, "duplicate -ub in {:?}", cfg.args);
        // Every flag-like token must be followed by a non-flag value; no
        // orphaned bare values may appear as positionals.
        for w in cfg.args.windows(2) {
            if w[0] == "-b" || w[0] == "-ub" {
                assert!(
                    w[1].parse::<u32>().is_ok(),
                    "flag {} followed by non-value {:?}",
                    w[0],
                    w[1]
                );
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_forces_llama3_chat_template_for_llama_3_1() {
        let dir = std::env::temp_dir().join("gguf-switchboard-llama31-template-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        write_minimal_gguf(&model_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "meta-llama-3.1-8b".to_string(),
                file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".to_string(),
                display_name: None,
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 0, None).unwrap();
        let cfg = models.get("meta-llama-3.1-8b").unwrap();
        assert!(
            cfg.args
                .windows(2)
                .any(|w| { w[0] == "--chat-template" && w[1] == "llama3" })
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_respects_explicit_jinja_for_llama_3_1() {
        let dir = std::env::temp_dir().join("gguf-switchboard-llama31-jinja-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        write_minimal_gguf(&model_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "meta-llama-3.1-8b".to_string(),
                file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".to_string(),
                display_name: None,
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: vec!["--jinja".to_string()],
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 0, None).unwrap();
        let cfg = models.get("meta-llama-3.1-8b").unwrap();
        assert!(cfg.args.contains(&"--jinja".to_string()));
        assert!(!cfg.args.iter().any(|a| a == "--chat-template"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_prefers_chat_template_file_over_llama3_for_llama_3_1() {
        let dir = std::env::temp_dir().join("gguf-switchboard-llama31-template-file-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf");
        write_minimal_gguf(&model_path, "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "meta-llama-3.1-8b".to_string(),
                file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf".to_string(),
                display_name: None,
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                chat_template_file: Some("/opt/templates/custom.jinja".to_string()),
                reasoning_format: Some("deepseek".to_string()),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 0, None).unwrap();
        let cfg = models.get("meta-llama-3.1-8b").unwrap();
        assert!(
            cfg.args.windows(2).any(|w| {
                w[0] == "--chat-template-file" && w[1] == "/opt/templates/custom.jinja"
            })
        );
        assert!(!cfg.args.iter().any(|a| a == "--chat-template"));
        assert!(
            cfg.args
                .windows(2)
                .any(|w| { w[0] == "--reasoning-format" && w[1] == "deepseek" })
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_skips_mmproj_and_vocab_artifacts() {
        let dir = std::env::temp_dir().join("gguf-switchboard-skip-artifacts-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("Qwen3.5-9B-Q4_K_M.gguf"), "qwen2");
        std::fs::write(dir.join("mmproj-Qwen3.5-9B.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("ggml-vocab-qwen3.gguf"), b"fake").unwrap();
        std::fs::write(dir.join("Gemma-4-12B-mmproj-bf16.gguf"), b"fake").unwrap();

        let registry = ModelsRegistry::discover(dir.to_str().unwrap()).unwrap();
        assert_eq!(registry.models.len(), 1);
        assert_eq!(registry.models[0].alias, "qwen3.5-9b");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn discover_registers_nested_relative_paths() {
        let dir = std::env::temp_dir().join("gguf-switchboard-nested-test");
        let nested = dir.join("lmstudio-community/Qwen3.5-9B-GGUF");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&nested).unwrap();
        write_minimal_gguf(&nested.join("Qwen3.5-9B-Q4_K_M.gguf"), "qwen2");

        let registry = ModelsRegistry::discover(dir.to_str().unwrap()).unwrap();
        assert_eq!(registry.models.len(), 1);
        // Separator-agnostic: discover joins with the platform separator.
        assert_eq!(
            registry.models[0].file.replace('\\', "/"),
            "lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_fit_gate_honours_vram_override() {
        let dir = std::env::temp_dir().join("gguf-switchboard-override-gate-test");
        let weights_dir = dir.join("Some__Model");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&weights_dir).unwrap();
        // Sparse 2 GiB file: only its length matters to the gate.
        std::fs::File::create(weights_dir.join("model.safetensors"))
            .unwrap()
            .set_len(2 * 1024 * 1024 * 1024)
            .unwrap();

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: false,
            models: vec![RegistryEntry {
                alias: "big".to_string(),
                enabled: true,
                vllm_file: Some(weights_dir.to_string_lossy().into_owned()),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, Some(1)).unwrap();
        assert!(
            !models.contains_key("big"),
            "2 GiB must not pass a 1 GB cap"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn expand_errors_when_no_model_directories_found() {
        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: "/nonexistent-models-root".to_string(),
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: Vec::new(),
        };

        let err = registry
            .expand("llama.cpp", 12, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("No model directories found"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn expand_skips_missing_explicit_entries_and_auto_discovers() {
        let dir = std::env::temp_dir().join("gguf-switchboard-skip-missing-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"), "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![RegistryEntry {
                alias: "llama-3".to_string(),
                file: "llama-3.2-3b.gguf".to_string(),
                display_name: Some("Llama 3.2 3B".to_string()),
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        assert_eq!(models.len(), 1);
        assert!(models.contains_key("meta-llama-3.1-8b"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn resolve_models_dirs_skips_missing_entries() {
        let home = std::env::temp_dir().join("gguf-switchboard-partial-models-dir");
        let existing = home.join("exists");
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&existing).unwrap();

        let configured = format!("/missing-models-dir,{}", existing.display());
        let resolved = resolve_models_dirs(&configured).unwrap();
        assert_eq!(resolved, vec![existing]);

        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn resolve_models_dirs_requires_existing_paths() {
        let home = std::env::temp_dir().join("gguf-switchboard-configured-dir");
        let configured = home.join("configured");
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&configured).unwrap();

        let resolved = resolve_models_dirs(configured.to_str().unwrap()).unwrap();
        assert_eq!(resolved, vec![configured]);

        let err = resolve_models_dirs("/definitely-missing-models-dir").unwrap_err();
        assert!(err.to_string().contains("does not exist"));

        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn discover_loads_from_comma_separated_models_dirs() {
        let root = std::env::temp_dir().join("gguf-switchboard-multi-dir-test");
        let first = root.join("first");
        let second = root.join("second");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&first).unwrap();
        std::fs::create_dir_all(&second).unwrap();
        write_minimal_gguf(&first.join("alpha.gguf"), "llama");
        write_minimal_gguf(&second.join("beta.gguf"), "llama");

        let configured = format!("{},{}", first.display(), second.display());
        let registry = ModelsRegistry::discover(&configured).unwrap();
        assert_eq!(registry.models.len(), 2);
        assert!(registry.models.iter().any(|entry| entry.alias == "alpha"));
        assert!(registry.models.iter().any(|entry| entry.alias == "beta"));
        assert!(
            registry
                .models
                .iter()
                .all(|entry| Path::new(&entry.file).is_absolute())
        );

        let expanded = registry.expand("llama.cpp", 12, None).unwrap();
        assert_eq!(expanded.len(), 2);

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn expand_auto_discover_adds_unlisted_nested_models() {
        let dir = std::env::temp_dir().join("gguf-switchboard-expand-nested-test");
        let nested = dir.join("nested");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&nested).unwrap();
        write_minimal_gguf(&dir.join("listed.gguf"), "llama");
        write_minimal_gguf(&nested.join("extra-model.gguf"), "llama");

        let registry = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![RegistryEntry {
                alias: "listed".to_string(),
                file: "listed.gguf".to_string(),
                display_name: Some("Listed".to_string()),
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            }],
        };

        let models = registry.expand("llama.cpp", 12, None).unwrap();
        assert_eq!(models.len(), 2);
        assert!(models.contains_key("listed"));
        assert!(models.contains_key("extra-model"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dedupe_registry_entries_by_alias_and_file() {
        let mut entries = vec![
            RegistryEntry {
                alias: "qwen3-vl-8b".to_string(),
                file: "Qwen3-VL-8B-Instruct-Q4_K_M.gguf".to_string(),
                display_name: Some("First".to_string()),
                kind: None,
                enabled: true,
                priority: false,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            },
            RegistryEntry {
                alias: "qwen3-vl-8b".to_string(),
                file: "Qwen3-VL-8B-Instruct-Q4_K_M.gguf".to_string(),
                display_name: Some("Duplicate".to_string()),
                kind: None,
                enabled: true,
                priority: true,
                port: None,
                context_size: None,
                ngl: None,
                extra_args: Vec::new(),
                ..Default::default()
            },
        ];

        dedupe_registry_entries(&mut entries);
        normalize_priority_entries(&mut entries);

        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].display_name.as_deref(), Some("First"));
        assert!(entries[0].priority);
    }

    #[test]
    fn find_gguf_entry_matches_absolute_registry_path_from_basename_pull() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        let vllm_dir = dir.path().join("vllm-models");
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::create_dir_all(&vllm_dir).unwrap();
        let model_path = models_dir.join("Model-Q4_K_M.gguf");
        std::fs::write(&model_path, b"stub").unwrap();

        let dirs = vec![models_dir.clone(), vllm_dir];
        let registry = ModelsRegistry {
            auto_discover: true,
            models: vec![RegistryEntry {
                alias: "model".to_string(),
                file: model_path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            }],
            ..Default::default()
        };

        let found = find_gguf_entry_by_path(&registry, &dirs, &model_path).unwrap();
        assert_eq!(found.alias, "model");

        // The refresh-stored absolute path is the same file as a basename
        // reference under the configured models dir.
        let basename_path = Path::new("Model-Q4_K_M.gguf");
        let relative_registry = ModelsRegistry {
            models: vec![RegistryEntry {
                alias: "model".to_string(),
                file: basename_path.to_string_lossy().into_owned(),
                enabled: true,
                ..Default::default()
            }],
            ..Default::default()
        };
        let found = find_gguf_entry_by_path(&relative_registry, &dirs, &model_path).unwrap();
        assert_eq!(found.alias, "model");
    }

    #[test]
    fn dedupe_normalizes_relative_and_absolute_paths() {
        let mut entries = vec![
            RegistryEntry {
                alias: "kimi-dev-72b-iq4-xs".to_string(),
                file: "kimi-dev-72b-iq4-xs.gguf".to_string(),
                display_name: Some("From pull".to_string()),
                enabled: true,
                ..Default::default()
            },
            RegistryEntry {
                alias: "kimi-dev-72b-iq4-xs".to_string(),
                file: "/models/kimi-dev-72b-iq4-xs.gguf".to_string(),
                display_name: Some("From auto-discover".to_string()),
                enabled: true,
                ..Default::default()
            },
        ];

        dedupe_registry_entries(&mut entries);

        assert_eq!(
            entries.len(),
            1,
            "relative + absolute path to same file should be deduplicated"
        );
    }

    #[test]
    fn dedupe_keeps_distinct_vllm_only_entries() {
        // Empty `file` means "no GGUF source". Two vLLM-only entries must not
        // fold into one through the shared empty key.
        let mut entries = vec![
            RegistryEntry {
                alias: "qwen2.5-7b-instruct".to_string(),
                vllm_file: Some("/vllm/Qwen__Qwen2.5-7B-Instruct".to_string()),
                enabled: true,
                ..Default::default()
            },
            RegistryEntry {
                alias: "customdir".to_string(),
                vllm_file: Some("/vllm/CustomDir".to_string()),
                enabled: true,
                ..Default::default()
            },
        ];

        dedupe_registry_entries(&mut entries);

        assert_eq!(entries.len(), 2);
        assert!(
            entries
                .iter()
                .all(|e| e.file.is_empty() && e.vllm_file.is_some()),
            "vLLM sources must survive load-time dedupe"
        );
    }

    #[test]
    fn merge_carries_vllm_source_across_same_alias() {
        let mut target = RegistryEntry {
            alias: "qwen2.5-7b-instruct".to_string(),
            file: "Qwen2.5-7B-Instruct-Q4_K_M.gguf".to_string(),
            enabled: true,
            ..Default::default()
        };
        let incoming = RegistryEntry {
            alias: "qwen2.5-7b-instruct".to_string(),
            vllm_file: Some("/vllm/Qwen__Qwen2.5-7B-Instruct".to_string()),
            vllm_hf_repo: Some("Qwen/Qwen2.5-7B-Instruct".to_string()),
            enabled: true,
            ..Default::default()
        };

        merge_registry_entry(&mut target, &incoming);

        assert_eq!(
            target.vllm_file.as_deref(),
            Some("/vllm/Qwen__Qwen2.5-7B-Instruct")
        );
        assert_eq!(
            target.vllm_hf_repo.as_deref(),
            Some("Qwen/Qwen2.5-7B-Instruct")
        );
        assert!(!target.file.is_empty(), "GGUF source must be kept");
    }

    #[test]
    fn suggest_context_size_uses_vram_for_small_models() {
        let entry = RegistryEntry {
            alias: "gemma-4-e4b".to_string(),
            file: "gemma-4-E4B-it-Q4_K_M.gguf".to_string(),
            display_name: None,
            kind: Some("chat".to_string()),
            enabled: true,
            priority: false,
            port: None,
            context_size: None,
            ngl: None,
            extra_args: Vec::new(),
            ..Default::default()
        };

        assert_eq!(
            suggest_context_size(12, &entry, "/tmp/gemma-4-E4B-it-Q4_K_M.gguf", 65536),
            32768
        );
    }

    #[test]
    fn suggest_context_size_ctx_floor_raises_heuristic_result() {
        let mut entry = RegistryEntry {
            alias: "gemma-4-e4b".to_string(),
            file: "gemma-4-E4B-it-Q4_K_M.gguf".to_string(),
            display_name: None,
            kind: Some("chat".to_string()),
            enabled: true,
            priority: false,
            port: None,
            context_size: None,
            ngl: None,
            extra_args: Vec::new(),
            ..Default::default()
        };

        // Heuristic alone picks 32768 for this shape (see the test above);
        // a higher ctx floor must raise the result.
        entry.ctx = Some(65536);
        assert_eq!(
            suggest_context_size(12, &entry, "/tmp/gemma-4-E4B-it-Q4_K_M.gguf", 65536),
            65536
        );

        // A floor lower than the heuristic result must not lower it.
        entry.ctx = Some(4096);
        assert_eq!(
            suggest_context_size(12, &entry, "/tmp/gemma-4-E4B-it-Q4_K_M.gguf", 65536),
            32768
        );
    }

    #[test]
    fn suggest_context_size_ctx_floor_raises_explicit_context_size_override() {
        let entry = RegistryEntry {
            alias: "gemma-4-e4b".to_string(),
            file: "gemma-4-E4B-it-Q4_K_M.gguf".to_string(),
            display_name: None,
            kind: Some("chat".to_string()),
            enabled: true,
            priority: false,
            port: None,
            context_size: Some(8192),
            ngl: None,
            extra_args: Vec::new(),
            ctx: Some(32768),
            ..Default::default()
        };

        // ctx is a floor even against an explicit context_size override.
        assert_eq!(
            suggest_context_size(12, &entry, "/tmp/gemma-4-E4B-it-Q4_K_M.gguf", 65536),
            32768
        );
    }

    #[test]
    fn resolve_models_dirs_with_fallback_prefers_configured_then_common() {
        let root = std::env::temp_dir().join("gguf-switchboard-fallback-order-test");
        let configured = root.join("configured");
        let common_home = root.join("home-models");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&configured).unwrap();
        std::fs::create_dir_all(&common_home).unwrap();
        write_minimal_gguf(&common_home.join("only-in-common.gguf"), "llama");

        // Empty configured dir still comes first; common with GGUF is appended.
        let resolved = resolve_models_dirs_with_fallback(configured.to_str().unwrap()).unwrap();
        assert_eq!(resolved[0], configured);
        // common_models_dir_candidates uses $HOME/models — not our temp path.
        // Verify configured-only when no GGUFs in configured and no overlap with real home.
        assert!(resolved.iter().any(|d| d == &configured));

        write_minimal_gguf(&configured.join("cfg.gguf"), "llama");
        let with_files = resolve_models_dirs_with_fallback(configured.to_str().unwrap()).unwrap();
        assert_eq!(with_files[0], configured);

        let joined = format_models_dirs(&with_files);
        assert!(joined.starts_with(&configured.to_string_lossy().into_owned()));

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn resolve_models_dirs_with_fallback_dedupes_configured() {
        let dir = std::env::temp_dir().join("gguf-switchboard-fallback-dedupe-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("a.gguf"), "llama");

        let path = dir.to_string_lossy().into_owned();
        let configured = format!("{path},{path}");
        let resolved = resolve_models_dirs_with_fallback(&configured).unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0], dir);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn vllm_probe_failure_classifier_detects_gpu_errors() {
        let nvml = classify_vllm_probe_failure(
            "torch/cuda/__init__.py: Can't initialize NVML\nRuntimeError: Failed to infer device type",
        )
        .expect("NVML output must classify as a GPU error");
        assert!(nvml.contains("nvidia-smi"));
        assert!(nvml.contains("torch.cuda.is_available"));

        let old_driver = classify_vllm_probe_failure(
            "CUDA driver version is insufficient for CUDA runtime version",
        )
        .expect("driver output must classify as a GPU error");
        assert!(old_driver.contains("driver"));

        assert!(classify_vllm_probe_failure("No module named 'vllm'").is_none());
        assert!(classify_vllm_probe_failure("").is_none());
    }

    #[test]
    fn rescan_appends_models_dir_and_reports_added_removed() {
        let dir = std::env::temp_dir().join("gguf-switchboard-rescan-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_minimal_gguf(&dir.join("alpha.gguf"), "llama");
        write_minimal_gguf(&dir.join("beta.gguf"), "llama");

        let existing = ModelsRegistry {
            version: 1,
            defaults: RegistryDefaults {
                models_dir: dir.to_string_lossy().into_owned(),
                ..RegistryDefaults::default()
            },
            auto_discover: true,
            models: vec![
                RegistryEntry {
                    alias: "alpha-custom".to_string(),
                    file: "alpha.gguf".to_string(),
                    display_name: Some("Alpha Custom".to_string()),
                    kind: None,
                    enabled: true,
                    priority: true,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
                RegistryEntry {
                    alias: "gone".to_string(),
                    file: "missing.gguf".to_string(),
                    display_name: Some("Gone".to_string()),
                    kind: None,
                    enabled: true,
                    priority: false,
                    port: None,
                    context_size: None,
                    ngl: None,
                    extra_args: Vec::new(),
                    ..Default::default()
                },
            ],
        };

        let result = ModelsRegistry::rescan(
            Some(dir.to_str().unwrap()),
            Some(&existing),
            "llama.cpp",
            12,
            None,
        )
        .unwrap();

        assert_eq!(result.removed, 1);
        assert_eq!(result.added, 1); // beta newly discovered
        assert_eq!(result.total, 2);
        assert!(result.registry.models.iter().any(
            |e| e.alias == "alpha-custom" && e.display_name.as_deref() == Some("Alpha Custom")
        ));
        assert!(!result.registry.models.iter().any(|e| e.alias == "gone"));
        assert_eq!(result.models_dir, dir.to_string_lossy());

        std::fs::remove_dir_all(&dir).ok();
    }
}
