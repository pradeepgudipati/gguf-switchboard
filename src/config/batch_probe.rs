//! Adaptive llama.cpp / vLLM batch-size probing for newly registered models.
//!
//! llama.cpp defaults the physical micro-batch (`-ub`) to 512 and vLLM defaults
//! `--max-num-batched-tokens` to 2048. Neither is a hardware limit, and a small
//! value can become a hard input ceiling (decision/systemone and embedding
//! endpoints reject payloads larger than one physical batch).
//!
//! At pull/register time this module launches a temporary backend, climbs an
//! increasing batch ladder up to the model/context ceiling, and exercises the
//! real endpoint request shapes for the model kind:
//!
//! - chat/coder/vision: OpenAI chat + completions, Anthropic messages
//!   (translated by [`crate::types::anthropic::to_openai_request`]) and
//!   OpenAI Responses (translated by [`crate::api::responses::to_chat_request`])
//! - decision: llama.cpp `/v1/systemone`
//! - embedding: `/v1/embeddings`
//! - reranker: `/v1/rerank`
//!
//! Each rung sends payloads sized to that rung (increasing token/payload sizes)
//! so the chosen value is the highest one this hardware actually serves through
//! every applicable request path. The result is persisted in the registry:
//! `batch_size`/`ubatch_size` for llama.cpp, `max_num_batched_tokens` for vLLM.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::process::{Child, Command};

use super::models_registry::{
    GgufMetadata, RegistryDefaults, RegistryEntry, add_mtp_flags, build_vllm_args,
    effective_extra_args,
};
use crate::fit::{
    FitConfig, FitPlanner, HardwareSummary, ModelSummary, VllmFitPlanner,
    vllm_gpu_memory_utilization_from_args, vllm_max_model_len_from_args,
    vllm_model_size_mb_from_args, vllm_tensor_parallel_size_from_args,
};
use crate::types::anthropic::{MessagesRequest, to_openai_request};
use crate::types::responses::ResponseRequest;

/// Candidate batch/token sizes, tested in ascending order.
pub(crate) const PROBE_CANDIDATES: &[u32] = &[512, 1024, 2048, 4096, 8192, 16384, 32768];
/// Highest batch size the probe will ever test/write.
pub(crate) const PROBE_MAX_BATCH: u32 = crate::batch::MAX_ADAPTIVE_BATCH;
/// llama.cpp's built-in physical batch when no `-ub` is passed.
const LLAMA_CPP_DEFAULT_UBATCH: u32 = 512;
const LOAD_TIMEOUT_LLAMA: Duration = Duration::from_secs(120);
const LOAD_TIMEOUT_VLLM: Duration = Duration::from_secs(300);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
const HEALTH_POLL: Duration = Duration::from_millis(200);
/// Fraction of each rung kept as extra token headroom on top of measured
/// request overhead, so tokenizer boundary effects cannot push a request up to
/// the batch limit.
const PROBE_TOKEN_HEADROOM_DIVISOR: u32 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProbeBackend {
    LlamaCpp,
    Vllm,
}

impl ProbeBackend {
    fn label(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Vllm => "vLLM",
        }
    }
}

/// Result persisted on the registry entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BatchProbeOutcome {
    pub backend: ProbeBackend,
    /// Chosen batch size: `-b`/`-ub` for llama.cpp, `--max-num-batched-tokens` for vLLM.
    pub value: u32,
    pub payload_tokens: u32,
}

impl BatchProbeOutcome {
    pub(crate) fn summary(&self) -> String {
        match self.backend {
            ProbeBackend::LlamaCpp => {
                format!(
                    "llama.cpp -b {} -ub {} (payload ~{} tokens)",
                    self.value, self.value, self.payload_tokens
                )
            }
            ProbeBackend::Vllm => {
                format!(
                    "vLLM --max-num-batched-tokens {} (payload ~{} tokens)",
                    self.value, self.payload_tokens
                )
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeModelKind {
    Chat,
    Decision,
    Embedding,
    Reranker,
}

impl ProbeModelKind {
    fn from_entry(entry: &RegistryEntry, decision_marker: bool) -> Self {
        let kind = entry.effective_kind();
        if decision_marker || kind == "decision" {
            Self::Decision
        } else if kind == "embedding" {
            Self::Embedding
        } else if kind == "reranker" {
            Self::Reranker
        } else {
            Self::Chat
        }
    }

    fn kind_name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Decision => "decision",
            Self::Embedding => "embedding",
            Self::Reranker => "reranker",
        }
    }

    fn is_pooling(self) -> bool {
        matches!(self, Self::Embedding | Self::Reranker)
    }

    /// Primary endpoint used for the increasing-payload sweep.
    fn primary_endpoint(self) -> ProbeEndpoint {
        match self {
            Self::Chat => ProbeEndpoint::OpenAiChat,
            Self::Decision => ProbeEndpoint::SystemOne,
            Self::Embedding => ProbeEndpoint::Embeddings,
            Self::Reranker => ProbeEndpoint::Rerank,
        }
    }

    /// Every request shape this model kind must serve.
    fn endpoints(self) -> &'static [ProbeEndpoint] {
        match self {
            Self::Chat => &[
                ProbeEndpoint::OpenAiChat,
                ProbeEndpoint::OpenAiCompletions,
                ProbeEndpoint::AnthropicMessages,
                ProbeEndpoint::OpenAiResponses,
            ],
            Self::Decision => &[ProbeEndpoint::SystemOne],
            Self::Embedding => &[ProbeEndpoint::Embeddings],
            Self::Reranker => &[ProbeEndpoint::Rerank],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeEndpoint {
    OpenAiChat,
    OpenAiCompletions,
    AnthropicMessages,
    OpenAiResponses,
    SystemOne,
    Embeddings,
    Rerank,
}

impl ProbeEndpoint {
    fn label(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiCompletions => "openai-completions",
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenAiResponses => "openai-responses",
            Self::SystemOne => "decision-systemone",
            Self::Embeddings => "openai-embeddings",
            Self::Rerank => "rerank",
        }
    }
}

/// Candidate ladder bounded by the model's serving context and the probe cap.
pub(crate) fn probe_candidates(max_batch: u32) -> Vec<u32> {
    let ceiling = max_batch.clamp(1, PROBE_MAX_BATCH);
    let mut out: Vec<u32> = PROBE_CANDIDATES
        .iter()
        .copied()
        .filter(|&candidate| candidate <= ceiling)
        .collect();
    if out.last().copied().unwrap_or(0) != ceiling {
        out.push(ceiling);
    }
    out
}

/// Content token budget for a rung after reserving the measured request
/// overhead (template/system/instructions) plus a small safety headroom.
///
/// The resulting request token count is strictly below `candidate`:
/// `budget + overhead <= candidate - headroom < candidate`. Returns 0 when
/// even a minimal request cannot fit below this rung.
pub(crate) fn payload_budget(candidate: u32, overhead_tokens: u32) -> u32 {
    let headroom = (candidate / PROBE_TOKEN_HEADROOM_DIVISOR).max(1);
    candidate.saturating_sub(overhead_tokens.saturating_add(headroom))
}

/// True when a llama.cpp entry has no explicit batch pin to preserve.
pub(crate) fn should_probe_llama(entry: &RegistryEntry) -> bool {
    entry.batch_size.is_none() && entry.ubatch_size.is_none()
}

/// True when a vLLM entry has no explicit batch-token pin to preserve.
pub(crate) fn should_probe_vllm(entry: &RegistryEntry) -> bool {
    if entry.max_num_batched_tokens.is_some() {
        return false;
    }
    !entry.extra_args.iter().any(|arg| {
        arg == "--max-num-batched-tokens" || arg.starts_with("--max-num-batched-tokens=")
    })
}

/// Human-readable endpoint labels the probe exercises for an entry/kind.
pub(crate) fn endpoint_labels(entry: &RegistryEntry, decision_marker: bool) -> Vec<&'static str> {
    ProbeModelKind::from_entry(entry, decision_marker)
        .endpoints()
        .iter()
        .map(|endpoint| endpoint.label())
        .collect()
}

/// Apply a successful probe result to a registry entry.
pub(crate) fn apply_outcome(entry: &mut RegistryEntry, outcome: &BatchProbeOutcome) {
    match outcome.backend {
        ProbeBackend::LlamaCpp => {
            entry.batch_size = Some(outcome.value);
            entry.ubatch_size = Some(outcome.value);
        }
        ProbeBackend::Vllm => {
            entry.max_num_batched_tokens = Some(outcome.value);
        }
    }
}

/// Probe a llama.cpp GGUF entry across all endpoints for its model kind.
pub(crate) async fn probe_llama_entry(
    entry: &RegistryEntry,
    model_path: &Path,
    gguf_meta: &GgufMetadata,
    defaults: &RegistryDefaults,
    force: bool,
) -> Result<Option<BatchProbeOutcome>, String> {
    if !force && !should_probe_llama(entry) {
        return Ok(None);
    }

    let config_path = super::models_cmd::resolve_config_toml_path();
    let (vram_gb, vram_override) = super::models_cmd::vram_from_config(&config_path);
    let hardware = HardwareSummary::probe_with_override(vram_gb, vram_override);
    let decision = gguf_meta.decision_type.is_some();
    let kind = ProbeModelKind::from_entry(entry, decision);
    let fit_kind = if decision {
        "decision".to_string()
    } else {
        entry.effective_kind()
    };
    let requested_ctx = entry.context_size.unwrap_or(defaults.context_size);
    let model = ModelSummary::from_file(
        &model_path.to_string_lossy(),
        gguf_meta.block_count.and_then(|n| u32::try_from(n).ok()),
        gguf_meta.architecture.clone(),
        gguf_meta.context_length.and_then(|n| u32::try_from(n).ok()),
        requested_ctx,
        entry.ngl.is_some(),
        entry.ngl,
    )
    .with_kind(&fit_kind)
    .with_pinned_batch(entry.batch_size, entry.ubatch_size);
    let planner = FitPlanner::new(hardware, model, FitConfig::default());
    let plan = planner.current_plan().clone();

    let mut base_args = vec![
        "-m".to_string(),
        model_path.to_string_lossy().into_owned(),
        "-c".to_string(),
        requested_ctx.to_string(),
        "-ngl".to_string(),
        entry.ngl.unwrap_or(defaults.ngl).to_string(),
    ];
    if kind.is_pooling() {
        base_args.push("--embeddings".to_string());
        if kind == ProbeModelKind::Reranker {
            base_args.push("--reranking".to_string());
        }
    }
    let mut base_args = FitPlanner::apply_plan_to_args(&base_args, &plan);
    let mut extra = effective_extra_args(entry);
    extra = crate::batch::without_batch_flags(&extra);
    base_args.extend(extra);
    if !kind.is_pooling() && entry.mtp.unwrap_or_else(|| gguf_meta.has_drafting_head()) {
        add_mtp_flags(&mut base_args);
    }
    let base_args = crate::batch::without_batch_flags(&base_args);

    if kind.is_pooling() {
        // Pooling models previously only got planner-derived batch values; the
        // probe now verifies the actual highest batch this hardware serves.
        println!(
            "  {} is a {} model: probing its planner-sized batch and endpoints too",
            entry.alias,
            kind.kind_name()
        );
    }

    let ceiling = plan.context_size.min(PROBE_MAX_BATCH);
    let candidates = probe_candidates(ceiling);
    let client = probe_client()?;
    let server = defaults.llama_server.clone();
    let model_name = entry.alias.clone();
    let probe_defaults = defaults.clone();
    let outcome = probe_ladder(
        &client,
        ProbeBackend::LlamaCpp,
        kind,
        &model_name,
        candidates,
        move |port, candidate| {
            let mut args = base_args.clone();
            args.extend([
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
                "-b".to_string(),
                candidate.to_string(),
                "-ub".to_string(),
                candidate.to_string(),
            ]);
            let _ = &probe_defaults;
            Ok((server.clone(), args))
        },
    )
    .await?;

    match outcome {
        Some(outcome) if outcome.value > LLAMA_CPP_DEFAULT_UBATCH => {
            println!("  ✓ Batch probe selected {}", outcome.summary());
            Ok(Some(outcome))
        }
        Some(_) => {
            println!(
                "  Batch probe: keeping llama.cpp default physical batch ({LLAMA_CPP_DEFAULT_UBATCH})"
            );
            Ok(None)
        }
        None => {
            println!("  Batch probe: no candidate answered; keeping llama.cpp defaults");
            Ok(None)
        }
    }
}

/// Probe a vLLM entry across all endpoints for its model kind.
pub(crate) async fn probe_vllm_entry(
    entry: &RegistryEntry,
    defaults: &RegistryDefaults,
    force: bool,
) -> Result<Option<BatchProbeOutcome>, String> {
    if !force && !should_probe_vllm(entry) {
        return Ok(None);
    }
    if !entry.has_vllm_source() {
        return Ok(None);
    }

    let config_path = super::models_cmd::resolve_config_toml_path();
    let (vram_gb, vram_override) = super::models_cmd::vram_from_config(&config_path);
    let hardware = HardwareSummary::probe_with_override(vram_gb, vram_override);
    let kind = ProbeModelKind::from_entry(entry, false);
    let models_dirs: Vec<PathBuf> = super::models_registry::parse_models_dirs(&defaults.models_dir);
    let mut probe_defaults = defaults.clone();
    probe_defaults.host = "127.0.0.1".to_string();

    // Build once to derive the fit plan inputs, then rebuild per candidate
    // with the real ephemeral port.
    let (_, probe_args, ..) = build_vllm_args(entry, &probe_defaults, &models_dirs, 0)
        .map_err(|e| format!("vLLM args: {e}"))?;
    let requested_ctx =
        vllm_max_model_len_from_args(&probe_args).unwrap_or(defaults.context_size.max(1));
    let model_size_mb = vllm_model_size_mb_from_args(&probe_args);
    let planner = VllmFitPlanner::new(
        &hardware,
        model_size_mb,
        requested_ctx,
        vllm_tensor_parallel_size_from_args(&probe_args),
        vllm_gpu_memory_utilization_from_args(&probe_args),
        &FitConfig::default(),
    );
    let plan = planner.current_plan().clone();
    let ceiling = plan
        .max_model_len
        .min(entry.max_context_length.unwrap_or(plan.max_model_len))
        .clamp(1, PROBE_MAX_BATCH);
    let candidates = probe_candidates(ceiling);
    let client = probe_client()?;
    let model_name = entry
        .served_model_name
        .clone()
        .unwrap_or_else(|| entry.alias.clone());
    let entry_owned = entry.clone();
    let probe_defaults_owned = probe_defaults.clone();
    let outcome = probe_ladder(
        &client,
        ProbeBackend::Vllm,
        kind,
        &model_name,
        candidates,
        move |port, candidate| {
            let (command, args, ..) =
                build_vllm_args(&entry_owned, &probe_defaults_owned, &models_dirs, port)
                    .map_err(|e| format!("vLLM args: {e}"))?;
            let mut args = VllmFitPlanner::apply_plan_to_args(&args, &plan);
            args.push("--max-num-batched-tokens".to_string());
            args.push(candidate.to_string());
            Ok((command, args))
        },
    )
    .await?;

    match outcome {
        Some(outcome) => {
            println!("  ✓ Batch probe selected {}", outcome.summary());
            Ok(Some(outcome))
        }
        None => {
            println!("  Batch probe: no vLLM candidate answered; keeping defaults");
            Ok(None)
        }
    }
}

fn probe_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(REQUEST_TIMEOUT)
        .build()
        .map_err(|e| format!("HTTP client: {e}"))
}

async fn probe_ladder<F>(
    client: &reqwest::Client,
    backend: ProbeBackend,
    kind: ProbeModelKind,
    model_name: &str,
    candidates: Vec<u32>,
    mut build_command: F,
) -> Result<Option<BatchProbeOutcome>, String>
where
    F: FnMut(u16, u32) -> Result<(String, Vec<String>), String>,
{
    println!(
        "  Probing {} {} endpoints on increasing batch ladder {:?}...",
        kind.kind_name(),
        backend.label(),
        candidates
    );
    let mut last_success: Option<BatchProbeOutcome> = None;
    let mut endpoint_overheads: Vec<(ProbeEndpoint, u32)> = Vec::new();
    for candidate in candidates {
        println!(
            "    Trying {} batch {} (endpoints: {})...",
            backend.label(),
            candidate,
            kind.endpoints()
                .iter()
                .map(|e| e.label())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let result = run_candidate(
            client,
            backend,
            kind,
            model_name,
            candidate,
            &mut build_command,
            &mut endpoint_overheads,
        )
        .await;
        if !record_candidate_result(backend, candidate, result, &mut last_success) {
            break;
        }
    }
    Ok(last_success)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CandidateSuccess {
    payload_tokens: u32,
    max_request_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CandidateError {
    /// The backend failed to build, spawn, or become healthy. Larger batch
    /// sizes cannot fix this, so the ladder stops.
    Backend(String),
    /// The backend was healthy but an endpoint rejected the probe request.
    /// A larger physical batch can make that same request succeed.
    Endpoint(String),
}

impl CandidateError {
    fn detail(&self) -> &str {
        match self {
            Self::Backend(detail) | Self::Endpoint(detail) => detail,
        }
    }
}

fn record_candidate_result(
    backend: ProbeBackend,
    candidate: u32,
    result: Result<CandidateSuccess, CandidateError>,
    last_success: &mut Option<BatchProbeOutcome>,
) -> bool {
    match result {
        Ok(success) => {
            println!(
                "    ✓ batch {candidate} passed every endpoint (payload ~{} tokens, max request ~{} tokens)",
                success.payload_tokens, success.max_request_tokens
            );
            *last_success = Some(BatchProbeOutcome {
                backend,
                value: candidate,
                payload_tokens: success.payload_tokens,
            });
            true
        }
        Err(error) => {
            println!("    ✗ batch {candidate} failed: {}", error.detail());
            // An endpoint rejection can be an input-limit error that a larger
            // physical batch fixes; keep climbing. A backend that failed to
            // start will not be rescued by an even larger batch.
            !matches!(error, CandidateError::Backend(_))
        }
    }
}

async fn run_candidate<F>(
    client: &reqwest::Client,
    backend: ProbeBackend,
    kind: ProbeModelKind,
    model_name: &str,
    candidate: u32,
    build_command: &mut F,
    endpoint_overheads: &mut Vec<(ProbeEndpoint, u32)>,
) -> Result<CandidateSuccess, CandidateError>
where
    F: FnMut(u16, u32) -> Result<(String, Vec<String>), String>,
{
    let load_timeout = match backend {
        ProbeBackend::LlamaCpp => LOAD_TIMEOUT_LLAMA,
        ProbeBackend::Vllm => LOAD_TIMEOUT_VLLM,
    };
    let port = pick_free_port().map_err(CandidateError::Backend)?;
    let base_url = format!("http://127.0.0.1:{port}");
    let (command, args) = build_command(port, candidate).map_err(CandidateError::Backend)?;
    let mut child = spawn_server(&command, &args).map_err(CandidateError::Backend)?;
    let result = async {
        wait_until_healthy(client, &mut child, &base_url, load_timeout)
            .await
            .map_err(CandidateError::Backend)?;
        exercise_endpoints(
            client,
            &base_url,
            backend,
            kind,
            model_name,
            candidate,
            endpoint_overheads,
        )
        .await
        .map_err(CandidateError::Endpoint)
    }
    .await;
    terminate_server(&mut child).await;
    result
}

fn spawn_server(command: &str, args: &[String]) -> Result<Child, String> {
    let mut cmd = Command::new(command);
    cmd.args(args);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        // Put the backend in its own process group so `uv run vllm serve`
        // children are torn down together and cannot leak GPU memory.
        cmd.process_group(0);
    }
    cmd.spawn()
        .map_err(|e| format!("could not start backend '{command}': {e}"))
}

async fn terminate_server(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        use nix::sys::signal::{Signal, kill};
        use nix::unistd::Pid;
        let group = Pid::from_raw(-(pid as i32));
        let _ = kill(group, Signal::SIGTERM);
        if tokio::time::timeout(Duration::from_secs(5), child.wait())
            .await
            .is_err()
        {
            let _ = kill(group, Signal::SIGKILL);
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
        }
        return;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

async fn wait_until_healthy(
    client: &reqwest::Client,
    child: &mut Child,
    base_url: &str,
    load_timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + load_timeout;
    let health_url = format!("{base_url}/health");
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Err(format!("backend exited before becoming healthy ({status})"));
            }
            Ok(None) => {}
            Err(e) => return Err(format!("could not check backend process: {e}")),
        }

        if let Ok(response) = client
            .get(&health_url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            && response.status().is_success()
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out after {}s waiting for /health",
                load_timeout.as_secs()
            ));
        }
        tokio::time::sleep(HEALTH_POLL).await;
    }
}

/// Exercise one rung: measure each endpoint's fixed request overhead, build a
/// payload whose *total* request size stays strictly below `candidate`, then
/// send it to the primary endpoint and every secondary endpoint once. Smaller
/// rungs were already verified by earlier ladder iterations and must not be
/// replayed.
async fn exercise_endpoints(
    client: &reqwest::Client,
    base_url: &str,
    backend: ProbeBackend,
    kind: ProbeModelKind,
    model_name: &str,
    candidate: u32,
    endpoint_overheads: &mut Vec<(ProbeEndpoint, u32)>,
) -> Result<CandidateSuccess, String> {
    for endpoint in kind.endpoints() {
        if endpoint_overheads
            .iter()
            .any(|(known, _)| known == endpoint)
        {
            continue;
        }
        let overhead =
            measure_endpoint_overhead(client, base_url, backend, *endpoint, model_name).await?;
        endpoint_overheads.push((*endpoint, overhead));
    }

    let overhead_for = |endpoint: ProbeEndpoint| {
        endpoint_overheads
            .iter()
            .find(|(known, _)| *known == endpoint)
            .map(|(_, overhead)| *overhead)
            .unwrap_or(0)
    };
    let max_overhead = kind
        .endpoints()
        .iter()
        .map(|endpoint| overhead_for(*endpoint))
        .max()
        .unwrap_or(0);
    let budget = payload_budget(candidate, max_overhead);
    if budget == 0 {
        return Err(format!(
            "request overhead ~{max_overhead} tokens leaves no payload below batch {candidate}"
        ));
    }

    let (text, payload_tokens) = build_payload_text(client, base_url, backend, budget).await;
    let primary = kind.primary_endpoint();
    let mut max_request_tokens = payload_tokens.saturating_add(max_overhead);
    let mut endpoints = vec![primary];
    endpoints.extend(
        kind.endpoints()
            .iter()
            .copied()
            .filter(|endpoint| *endpoint != primary),
    );
    for endpoint in endpoints {
        let call = build_probe_call(endpoint, model_name, &text)?;
        let body = send_probe_call(client, base_url, &call)
            .await
            .map_err(|e| {
                if endpoint == primary {
                    format!("{} at ~{payload_tokens} tokens: {e}", call.label)
                } else {
                    format!("{}: {e}", call.label)
                }
            })?;
        if let Some(observed) = prompt_tokens_from_response(&body) {
            max_request_tokens = max_request_tokens.max(observed);
            if observed >= candidate {
                return Err(format!(
                    "{} used {observed} input tokens, not below batch {candidate}",
                    call.label
                ));
            }
        }
    }
    Ok(CandidateSuccess {
        payload_tokens,
        max_request_tokens,
    })
}

/// Measure an endpoint's fixed input token overhead by sending a one-token
/// request and reading the backend-reported prompt token usage.
async fn measure_endpoint_overhead(
    client: &reqwest::Client,
    base_url: &str,
    backend: ProbeBackend,
    endpoint: ProbeEndpoint,
    model_name: &str,
) -> Result<u32, String> {
    const TINY: &str = "probe";
    let tiny_tokens = tokenize_count(client, base_url, backend, TINY)
        .await
        .unwrap_or(1)
        .max(1) as u32;
    let call = build_probe_call(endpoint, model_name, TINY)?;
    let body = send_probe_call(client, base_url, &call)
        .await
        .map_err(|e| format!("{} token measurement: {e}", call.label))?;
    let prompt_tokens = prompt_tokens_from_response(&body).ok_or_else(|| {
        format!(
            "{} did not report input token usage while measuring overhead",
            call.label
        )
    })?;
    Ok(prompt_tokens.saturating_sub(tiny_tokens))
}

fn prompt_tokens_from_response(body: &Value) -> Option<u32> {
    let usage = body.get("usage")?;
    for key in ["prompt_tokens", "input_tokens", "total_tokens"] {
        if let Some(tokens) = usage.get(key).and_then(Value::as_u64) {
            return u32::try_from(tokens).ok();
        }
    }
    None
}

/// Build a payload whose token count is at most `target_tokens` according to
/// the backend's own `/tokenize` endpoint (falls back to a word estimate).
async fn build_payload_text(
    client: &reqwest::Client,
    base_url: &str,
    backend: ProbeBackend,
    target_tokens: u32,
) -> (String, u32) {
    let target = target_tokens.max(1) as usize;
    let max_words = target.saturating_mul(3).max(1);
    let mut words = target;
    let mut text = "probe ".repeat(words);
    let mut measured: Option<usize> = None;
    for _ in 0..8 {
        let Some(count) = tokenize_count(client, base_url, backend, &text).await else {
            break;
        };
        if count == 0 {
            measured = Some(0);
            break;
        }
        measured = Some(count);
        if count == target {
            break;
        }
        let scaled = ((target as f64) * (words as f64) / (count as f64)).floor() as usize;
        let next = if count > target {
            scaled.min(words.saturating_sub(1)).max(1)
        } else {
            scaled.min(max_words).max(1)
        };
        if next == words {
            break;
        }
        words = next;
        text = "probe ".repeat(words);
        measured = None;
    }
    if measured.is_none() {
        measured = tokenize_count(client, base_url, backend, &text).await;
    }
    let mut tokens = measured.unwrap_or(words).max(1) as u32;
    // Final guard: never return text that tokenizes above the budget.
    for _ in 0..4 {
        if tokens <= target_tokens.max(1) {
            break;
        }
        let target_usize = target_tokens.max(1) as usize;
        let excess = (tokens as usize).saturating_sub(target_usize);
        let shrink = ((words * excess) / (tokens as usize)).max(1);
        words = words.saturating_sub(shrink).max(1);
        text = "probe ".repeat(words);
        tokens = tokenize_count(client, base_url, backend, &text)
            .await
            .unwrap_or(words)
            .max(1) as u32;
    }
    (text, tokens)
}

async fn tokenize_count(
    client: &reqwest::Client,
    base_url: &str,
    backend: ProbeBackend,
    text: &str,
) -> Option<usize> {
    let body = match backend {
        ProbeBackend::LlamaCpp => json!({
            "content": text,
            "add_special": false,
            "parse_special": false
        }),
        ProbeBackend::Vllm => json!({ "prompt": text }),
    };
    let response = client
        .post(format!("{base_url}/tokenize"))
        .timeout(Duration::from_secs(20))
        .json(&body)
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body: Value = response.json().await.ok()?;
    match backend {
        ProbeBackend::LlamaCpp => body.get("tokens")?.as_array().map(Vec::len),
        ProbeBackend::Vllm => body
            .get("count")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok()),
    }
}

struct ProbeCall {
    label: &'static str,
    path: &'static str,
    body: Value,
}

fn build_probe_call(
    endpoint: ProbeEndpoint,
    model_name: &str,
    text: &str,
) -> Result<ProbeCall, String> {
    let (path, body) = match endpoint {
        ProbeEndpoint::OpenAiChat => (
            "/v1/chat/completions",
            json!({
                "model": model_name,
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false
            }),
        ),
        ProbeEndpoint::OpenAiCompletions => (
            "/v1/completions",
            json!({
                "model": model_name,
                "prompt": text,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false
            }),
        ),
        ProbeEndpoint::AnthropicMessages => {
            let request: MessagesRequest = serde_json::from_value(json!({
                "model": model_name,
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": false,
                "system": "You are a concise assistant.",
                "messages": [{"role": "user", "content": text}]
            }))
            .map_err(|e| format!("anthropic request: {e}"))?;
            let mut chat = to_openai_request(&request);
            chat.max_tokens = Some(1);
            chat.stream = Some(false);
            let body =
                serde_json::to_value(&chat).map_err(|e| format!("anthropic translation: {e}"))?;
            ("/v1/chat/completions", body)
        }
        ProbeEndpoint::OpenAiResponses => {
            let request: ResponseRequest = serde_json::from_value(json!({
                "model": model_name,
                "input": text,
                "instructions": "You are a concise assistant.",
                "max_output_tokens": 1,
                "temperature": 0.0,
                "stream": false
            }))
            .map_err(|e| format!("responses request: {e}"))?;
            let mut chat = crate::api::responses::to_chat_request(&request)
                .map_err(|e| format!("responses translation: {e}"))?;
            chat.max_tokens = Some(1);
            chat.stream = Some(false);
            let body =
                serde_json::to_value(&chat).map_err(|e| format!("responses translation: {e}"))?;
            ("/v1/chat/completions", body)
        }
        ProbeEndpoint::SystemOne => (
            "/v1/systemone",
            json!({
                "model": model_name,
                "state": text,
                "questions": {
                    "probe": {
                        "type": "noul",
                        "instructions": "Is this test successful?"
                    }
                }
            }),
        ),
        ProbeEndpoint::Embeddings => (
            "/v1/embeddings",
            json!({ "model": model_name, "input": text }),
        ),
        ProbeEndpoint::Rerank => (
            "/v1/rerank",
            json!({
                "model": model_name,
                "query": "Is this document relevant?",
                "documents": [text],
                "return_documents": false
            }),
        ),
    };
    Ok(ProbeCall {
        label: endpoint.label(),
        path,
        body,
    })
}

async fn send_probe_call(
    client: &reqwest::Client,
    base_url: &str,
    call: &ProbeCall,
) -> Result<Value, String> {
    let response = client
        .post(format!("{base_url}{}", call.path))
        .json(&call.body)
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    let status = response.status();
    if status.is_success() {
        let raw = response.text().await.unwrap_or_default();
        return Ok(serde_json::from_str(&raw).unwrap_or(Value::Null));
    }
    let raw = response.text().await.unwrap_or_default();
    Err(format!("HTTP {status}: {}", brief_body(&raw)))
}

fn brief_body(raw: &str) -> String {
    let trimmed = raw.trim().replace('\n', " ");
    if trimmed.is_empty() {
        return "(empty body)".to_string();
    }
    let mut out: String = trimmed.chars().take(240).collect();
    if trimmed.chars().count() > 240 {
        out.push('…');
    }
    out
}

fn pick_free_port() -> Result<u16, String> {
    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("no free port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("no local addr: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Json as AxumJson;
    use std::sync::Arc;

    #[test]
    fn candidate_ladder_is_ascending_and_bounded() {
        assert_eq!(probe_candidates(8192), vec![512, 1024, 2048, 4096, 8192]);
        assert_eq!(probe_candidates(4096), vec![512, 1024, 2048, 4096]);
        assert_eq!(
            probe_candidates(100_000),
            vec![512, 1024, 2048, 4096, 8192, 16384, 32768]
        );
        assert_eq!(probe_candidates(512), vec![512]);
        assert_eq!(probe_candidates(256), vec![256]);
        assert_eq!(
            probe_candidates(12000),
            vec![512, 1024, 2048, 4096, 8192, 12000]
        );
    }

    #[test]
    fn payload_budget_reserves_overhead_and_stays_below_candidate() {
        let mut previous = 0;
        for candidate in [512, 1024, 2048, 4096, 8192, 16384, 32768] {
            let budget = payload_budget(candidate, 142);
            assert!(budget > 0, "{candidate} must leave payload room");
            assert!(
                budget + 142 < candidate,
                "{budget} + 142 overhead must stay below {candidate}"
            );
            assert!(
                budget > previous,
                "{budget} must exceed previous {previous}"
            );
            previous = budget;
        }
        // The clef-flash failure: batch 512 with ~142 tokens of template
        // overhead must still target total input below 512.
        let clef_budget = payload_budget(512, 142);
        assert!(clef_budget + 142 < 512);
        assert_eq!(payload_budget(512, 512), 0);
    }

    #[test]
    fn should_probe_respects_explicit_pins_for_both_backends() {
        let mut entry = RegistryEntry {
            alias: "model".to_string(),
            kind: Some("embedding".to_string()),
            ..Default::default()
        };
        assert!(should_probe_llama(&entry));
        assert!(should_probe_vllm(&entry));

        entry.batch_size = Some(2048);
        assert!(!should_probe_llama(&entry));
        // vLLM has its own pin.
        assert!(should_probe_vllm(&entry));

        entry.max_num_batched_tokens = Some(4096);
        assert!(!should_probe_vllm(&entry));

        let entry = RegistryEntry {
            alias: "model".to_string(),
            extra_args: vec!["--max-num-batched-tokens=4096".to_string()],
            ..Default::default()
        };
        assert!(!should_probe_vllm(&entry));
    }

    #[test]
    fn endpoint_matrix_covers_every_model_kind() {
        assert_eq!(ProbeModelKind::Chat.endpoints().len(), 4);
        assert!(
            ProbeModelKind::Chat
                .endpoints()
                .contains(&ProbeEndpoint::OpenAiChat)
        );
        assert!(
            ProbeModelKind::Chat
                .endpoints()
                .contains(&ProbeEndpoint::AnthropicMessages)
        );
        assert!(
            ProbeModelKind::Chat
                .endpoints()
                .contains(&ProbeEndpoint::OpenAiResponses)
        );
        assert!(
            ProbeModelKind::Chat
                .endpoints()
                .contains(&ProbeEndpoint::OpenAiCompletions)
        );
        assert_eq!(
            ProbeModelKind::Decision.endpoints(),
            &[ProbeEndpoint::SystemOne]
        );
        assert_eq!(
            ProbeModelKind::Embedding.endpoints(),
            &[ProbeEndpoint::Embeddings]
        );
        assert_eq!(
            ProbeModelKind::Reranker.endpoints(),
            &[ProbeEndpoint::Rerank]
        );
    }

    #[test]
    fn translated_endpoint_calls_use_chat_completions_shape() {
        let anthropic = build_probe_call(ProbeEndpoint::AnthropicMessages, "m", "hello").unwrap();
        assert_eq!(anthropic.path, "/v1/chat/completions");
        assert_eq!(anthropic.body["stream"], false);
        assert!(anthropic.body["messages"].is_array());

        let responses = build_probe_call(ProbeEndpoint::OpenAiResponses, "m", "hello").unwrap();
        assert_eq!(responses.path, "/v1/chat/completions");
        assert_eq!(responses.body["max_tokens"], 1);
        assert!(responses.body["messages"].is_array());
    }

    #[test]
    fn apply_outcome_writes_backend_specific_registry_fields() {
        let mut llama = RegistryEntry::default();
        apply_outcome(
            &mut llama,
            &BatchProbeOutcome {
                backend: ProbeBackend::LlamaCpp,
                value: 4096,
                payload_tokens: 3481,
            },
        );
        assert_eq!(llama.batch_size, Some(4096));
        assert_eq!(llama.ubatch_size, Some(4096));
        assert_eq!(llama.max_num_batched_tokens, None);

        let mut vllm = RegistryEntry::default();
        apply_outcome(
            &mut vllm,
            &BatchProbeOutcome {
                backend: ProbeBackend::Vllm,
                value: 8192,
                payload_tokens: 6963,
            },
        );
        assert_eq!(vllm.max_num_batched_tokens, Some(8192));
        assert_eq!(vllm.batch_size, None);
    }

    type SeenPayloads = Arc<std::sync::Mutex<Vec<usize>>>;

    async fn mock_tokenize(AxumJson(body): AxumJson<Value>) -> AxumJson<Value> {
        let text = body
            .get("content")
            .or_else(|| body.get("prompt"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let count = text.split_whitespace().count();
        AxumJson(json!({
            "tokens": (0..count as u32).collect::<Vec<u32>>(),
            "count": count
        }))
    }

    fn count_probe_payload_tokens(value: &Value) -> usize {
        match value {
            Value::String(text) => text.split_whitespace().filter(|w| *w == "probe").count(),
            Value::Array(items) => items.iter().map(count_probe_payload_tokens).sum(),
            Value::Object(map) => map.values().map(count_probe_payload_tokens).sum(),
            _ => 0,
        }
    }

    async fn mock_record_payload(
        axum::extract::State(seen): axum::extract::State<SeenPayloads>,
        AxumJson(body): AxumJson<Value>,
    ) -> AxumJson<Value> {
        let prompt_tokens = count_probe_payload_tokens(&body);
        seen.lock().unwrap().push(prompt_tokens);
        AxumJson(json!({
            "id": "probe",
            "choices": [],
            "usage": { "prompt_tokens": prompt_tokens }
        }))
    }

    async fn mock_systemone_with_overhead(
        axum::extract::State(seen): axum::extract::State<SeenPayloads>,
        AxumJson(body): AxumJson<Value>,
    ) -> AxumJson<Value> {
        let payload_tokens = count_probe_payload_tokens(&body);
        seen.lock().unwrap().push(payload_tokens);
        AxumJson(json!({
            "answers": {},
            "usage": { "input_tokens": payload_tokens + 142, "output_tokens": 0 }
        }))
    }

    #[tokio::test]
    async fn decision_overhead_is_reserved_below_the_rung() {
        use axum::Router;
        use axum::routing::post;

        let seen: SeenPayloads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let router = Router::new()
            .route("/tokenize", post(mock_tokenize))
            .route("/v1/systemone", post(mock_systemone_with_overhead))
            .with_state(seen.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = probe_client().unwrap();
        let mut overheads = Vec::new();

        let success = exercise_endpoints(
            &client,
            &base_url,
            ProbeBackend::LlamaCpp,
            ProbeModelKind::Decision,
            "candidate-model",
            512,
            &mut overheads,
        )
        .await
        .unwrap();
        server.abort();

        let expected = payload_budget(512, 142);
        assert_eq!(expected, 354);
        assert_eq!(overheads, vec![(ProbeEndpoint::SystemOne, 142)]);
        assert_eq!(success.payload_tokens, expected);
        assert_eq!(success.max_request_tokens, expected + 142);
        assert!(success.max_request_tokens < 512);
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen, vec![1, expected as usize]);
    }

    #[tokio::test]
    async fn each_rung_exercises_only_its_own_payload_size() {
        use axum::Router;
        use axum::routing::post;

        let seen: SeenPayloads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let router = Router::new()
            .route("/tokenize", post(mock_tokenize))
            .route("/v1/chat/completions", post(mock_record_payload))
            .route("/v1/completions", post(mock_record_payload))
            .with_state(seen.clone());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = probe_client().unwrap();
        let mut overheads = Vec::new();

        let success = exercise_endpoints(
            &client,
            &base_url,
            ProbeBackend::LlamaCpp,
            ProbeModelKind::Chat,
            "candidate-model",
            2048,
            &mut overheads,
        )
        .await
        .unwrap();
        server.abort();

        let seen = seen.lock().unwrap().clone();
        let expected = payload_budget(2048, 0) as usize;
        let probed: Vec<usize> = seen.into_iter().filter(|&tokens| tokens > 1).collect();
        assert_eq!(
            probed,
            vec![expected; 4],
            "each endpoint must receive only the candidate-sized payload once"
        );
        assert_eq!(success.payload_tokens, expected as u32);
        assert!(success.max_request_tokens < 2048);
    }

    #[test]
    fn endpoint_failure_does_not_stop_larger_rungs() {
        let ok = || CandidateSuccess {
            payload_tokens: 850,
            max_request_tokens: 992,
        };
        let mut last_success = None;
        assert!(
            record_candidate_result(
                ProbeBackend::LlamaCpp,
                512,
                Err(CandidateError::Endpoint(
                    "decision-systemone at ~435 tokens: input too large".to_string()
                )),
                &mut last_success,
            ),
            "a request rejected at a small rung must not abort the ladder"
        );
        assert_eq!(last_success, None);
        assert!(record_candidate_result(
            ProbeBackend::LlamaCpp,
            1024,
            Ok(ok()),
            &mut last_success,
        ));
        assert_eq!(last_success.as_ref().unwrap().value, 1024);
        assert!(
            !record_candidate_result(
                ProbeBackend::LlamaCpp,
                2048,
                Err(CandidateError::Backend(
                    "backend exited before healthy".into()
                )),
                &mut last_success,
            ),
            "a backend startup failure stops the ladder"
        );
        assert_eq!(last_success.as_ref().unwrap().value, 1024);
    }

    #[tokio::test]
    async fn tokenize_style_and_endpoint_requests_match_backend_contracts() {
        use axum::extract::Json as AxumJson;
        use axum::{Router, routing::post};

        let router = Router::new()
            .route(
                "/tokenize",
                post(|AxumJson(body): AxumJson<Value>| async move {
                    let text = body
                        .get("content")
                        .or_else(|| body.get("prompt"))
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let count = text.split_whitespace().count() as u32;
                    AxumJson(json!({
                        "tokens": (0..count).collect::<Vec<u32>>(),
                        "count": count
                    }))
                }),
            )
            .route(
                "/v1/systemone",
                post(|| async {
                    AxumJson(json!({
                        "model": "probe",
                        "answers": {},
                        "usage": { "input_tokens": 100, "output_tokens": 0 }
                    }))
                }),
            )
            .route(
                "/v1/embeddings",
                post(|| async {
                    AxumJson(json!({
                        "object": "list",
                        "data": [],
                        "model": "probe",
                        "usage": { "prompt_tokens": 100, "total_tokens": 100 }
                    }))
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = probe_client().unwrap();

        for backend in [ProbeBackend::LlamaCpp, ProbeBackend::Vllm] {
            let (text, tokens) = build_payload_text(&client, &base_url, backend, 100).await;
            assert_eq!(tokens, 100, "{backend:?}");
            assert_eq!(text.split_whitespace().count(), 100, "{backend:?}");
            for endpoint in [ProbeEndpoint::SystemOne, ProbeEndpoint::Embeddings] {
                let call = build_probe_call(endpoint, "probe", &text).unwrap();
                send_probe_call(&client, &base_url, &call).await.unwrap();
            }
        }
        server.abort();
    }
}
