//! KV-cache preflight guard.
//!
//! The load-time fit planner ([`crate::fit`]) sizes the context window once, when a
//! model is loaded. Nothing checks an individual request against that window. A
//! request whose prompt (plus requested output) outgrows the resident model's
//! per-slot KV capacity then fails late and opaquely in the backend — or, on engines
//! that mishandle it, stalls every other request.
//!
//! This module answers one question before a request is forwarded: *does it fit the
//! slot the loaded model was launched with?*
//!
//! * [`slot_capacity`] derives the per-slot token capacity from the model's launch
//!   profile (`-c`, `-np`, `--kv-unified`, KV cache types).
//! * [`PromptInput`] sizes the prompt with a cheap byte-based estimate. Only when the
//!   estimate says the request would not fit is the backend asked for the real count
//!   ([`Backend::count_prompt_tokens`], chat template included), so the common case
//!   costs no extra round trip.
//! * [`assess`] turns the numbers into a [`Verdict`]; [`admit`] applies the configured
//!   [`KvPreflightMode`], records metrics, and attaches an in-flight reservation to the
//!   request guard so occupancy is visible while the request runs.
//!
//! Policy: the guard never blocks on ignorance. A request is rejected only when the
//! prompt alone is confirmed (by the backend's tokenizer) to exceed the slot; estimates,
//! including the assumed cost of images, only ever warn. Output
//! overflow (`prompt + max_tokens > capacity`) only warns unless `strict_max_tokens`
//! is set, because generation normally stops at EOS long before `max_tokens`.

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

use crate::backend::{Backend, TokenCountInput};
use crate::config::ModelConfig;
use crate::context::get_context_size;
use crate::errors::RuntimeError;
use crate::metrics;
use crate::scheduler::RequestGuard;
use crate::types::chat::{ChatCompletionRequest, Content, ContentPart};
use crate::types::completions::{CompletionRequest, Prompt};

/// Tokens assumed per image part; the exact cost depends on the vision encoder.
const IMAGE_TOKENS: u32 = 1024;
/// Per-message chat-template overhead (role markers, separators).
const MESSAGE_OVERHEAD_TOKENS: u32 = 8;
/// Fixed overhead for BOS and the generation prompt.
const BASE_OVERHEAD_TOKENS: u32 = 16;
/// Bytes per token used for the cheap estimate. Deliberately low (real text is
/// ~4 bytes/token) so the estimate leans high and the exact count gets consulted.
const BYTES_PER_TOKEN_ESTIMATE: usize = 3;
/// Give up on the backend's token count after this long and forward unconfirmed.
const TOKEN_COUNT_TIMEOUT: Duration = Duration::from_secs(5);

// ── Config ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPreflightMode {
    /// No checks, no metrics.
    Off,
    /// Log, count and expose metrics; never block a request. Default.
    #[default]
    Warn,
    /// Reject requests whose prompt provably exceeds the slot (HTTP 400,
    /// `context_length_exceeded`); everything else behaves like `warn`.
    Reject,
}

/// `[kv_preflight]` section of `config.toml`.
#[derive(Debug, Clone, Deserialize)]
pub struct KvPreflightConfig {
    #[serde(default)]
    pub mode: KvPreflightMode,
    /// Utilisation (0–1) of the slot at which a request is counted as `tight`.
    #[serde(default = "default_tight_ratio")]
    pub tight_ratio: f64,
    /// Ask the backend for the real prompt token count when the cheap estimate
    /// exceeds the slot. Without it, `reject` mode never rejects.
    #[serde(default = "default_exact_count")]
    pub exact_count: bool,
    /// Also reject when `prompt + max_tokens` exceeds the slot even though the
    /// prompt itself fits. Off by default: generation usually ends before `max_tokens`.
    #[serde(default)]
    pub strict_max_tokens: bool,
}

fn default_tight_ratio() -> f64 {
    0.9
}

fn default_exact_count() -> bool {
    true
}

impl Default for KvPreflightConfig {
    fn default() -> Self {
        Self {
            mode: KvPreflightMode::default(),
            tight_ratio: default_tight_ratio(),
            exact_count: default_exact_count(),
            strict_max_tokens: false,
        }
    }
}

// ── Slot capacity ───────────────────────────────────────────────────────────

/// What one request may occupy in the resident model's KV cache.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotCapacity {
    /// Tokens (prompt + output) a single request can hold.
    pub tokens: u32,
    /// Actual KV bytes per token (cache types applied), when the GGUF shape is known.
    pub kv_bytes_per_token: Option<u64>,
}

/// Derive per-slot capacity from the model's launch profile. `None` means the
/// capacity is unknown (e.g. an external backend) and the request goes unchecked.
pub fn slot_capacity(cfg: &ModelConfig) -> Option<SlotCapacity> {
    match cfg.backend.as_str() {
        "vllm" => crate::fit::vllm_max_model_len_from_args(&cfg.args).map(|tokens| SlotCapacity {
            tokens,
            kv_bytes_per_token: None,
        }),
        "llama.cpp" => llama_slot_capacity(cfg),
        _ => None,
    }
}

fn llama_slot_capacity(cfg: &ModelConfig) -> Option<SlotCapacity> {
    // After a successful load the profile holds the context the planner actually
    // used (which may be lower than configured after an OOM fallback).
    let ctx = cfg
        .runtime_profile
        .as_ref()
        .map(|p| p.context_size)
        .filter(|&c| c > 0)
        .or_else(|| get_context_size(&cfg.args))?;

    // `-np N` splits `-c` between N slots unless the KV cache is unified.
    let slots = arg_value(&cfg.args, &["-np", "--parallel"])
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| n > 1)
        .unwrap_or(1);
    let unified = cfg.args.iter().any(|a| a == "--kv-unified" || a == "-kvu");
    let tokens = if unified { ctx } else { ctx / slots };
    if tokens == 0 {
        return None;
    }

    let k = cfg
        .runtime_profile
        .as_ref()
        .and_then(|p| p.cache_type_k.clone())
        .or_else(|| arg_value(&cfg.args, &["--cache-type-k", "-ctk"]).map(str::to_string));
    let v = cfg
        .runtime_profile
        .as_ref()
        .and_then(|p| p.cache_type_v.clone())
        .or_else(|| arg_value(&cfg.args, &["--cache-type-v", "-ctv"]).map(str::to_string));
    let factor = (kv_type_factor(k.as_deref()) + kv_type_factor(v.as_deref())) / 2.0;
    let kv_bytes_per_token = cfg
        .kv_bytes_per_token
        .map(|b| (b as f64 * factor).round() as u64);

    Some(SlotCapacity {
        tokens,
        kv_bytes_per_token,
    })
}

fn arg_value<'a>(args: &'a [String], flags: &[&str]) -> Option<&'a str> {
    let idx = args.iter().position(|a| flags.contains(&a.as_str()))?;
    args.get(idx + 1).map(String::as_str)
}

/// Size of a KV cache element type relative to f16 (`kv_bytes_per_token` is f16).
fn kv_type_factor(cache_type: Option<&str>) -> f64 {
    match cache_type {
        Some("f32") => 2.0,
        Some("q8_0") => 17.0 / 32.0,
        Some("q5_1") => 24.0 / 64.0,
        Some("q5_0") => 22.0 / 64.0,
        Some("q4_1") => 20.0 / 64.0,
        Some("q4_0" | "iq4_nl") => 18.0 / 64.0,
        // f16, bf16, unset (llama.cpp default f16) and anything unrecognised.
        _ => 1.0,
    }
}

// ── Prompt sizing ───────────────────────────────────────────────────────────

/// Everything the guard needs to know about a request, independent of the API
/// surface it arrived on.
#[derive(Debug, Clone)]
pub struct PromptInput<'a> {
    /// What the backend is asked to tokenize when the estimate is not enough.
    source: TokenCountInput<'a>,
    /// Bytes of prompt text (messages, tool definitions).
    text_bytes: usize,
    /// Number of chat messages (template overhead scales with it).
    messages: u32,
    /// Image parts; no backend reports their token cost up front.
    images: u32,
    /// Requested output budget, if the client set one.
    max_output: Option<u32>,
}

impl<'a> PromptInput<'a> {
    pub fn from_chat(request: &'a ChatCompletionRequest) -> Self {
        let mut text_bytes = 0;
        let mut images = 0;
        for message in &request.messages {
            match &message.content {
                Some(Content::Text(text)) => text_bytes += text.len(),
                Some(Content::Parts(parts)) => {
                    for part in parts {
                        match part {
                            ContentPart::Text { text } => text_bytes += text.len(),
                            ContentPart::ImageUrl { .. } => images += 1,
                        }
                    }
                }
                None => {}
            }
            text_bytes += message.reasoning_content.as_ref().map_or(0, String::len);
            text_bytes += message.tool_calls.as_ref().map_or(0, json_len);
        }
        text_bytes += request.tools.as_ref().map_or(0, json_len);
        Self {
            source: TokenCountInput::Chat(request),
            text_bytes,
            messages: u32::try_from(request.messages.len()).unwrap_or(u32::MAX),
            images,
            max_output: request.max_tokens,
        }
    }

    pub fn from_completion(request: &'a CompletionRequest) -> Self {
        let text = match &request.prompt {
            Prompt::Single(text) => text.as_str(),
            // Batched prompts run in separate slots; size against the largest.
            Prompt::Multiple(texts) => texts
                .iter()
                .max_by_key(|t| t.len())
                .map_or("", String::as_str),
        };
        Self {
            source: TokenCountInput::Text(text),
            text_bytes: text.len(),
            messages: 0,
            images: 0,
            max_output: request.max_tokens,
        }
    }

    fn image_tokens(&self) -> u32 {
        self.images.saturating_mul(IMAGE_TOKENS)
    }

    /// Cheap, deliberately high estimate of the prompt's token count.
    pub fn estimated_prompt_tokens(&self) -> u32 {
        u32::try_from(self.text_bytes.div_ceil(BYTES_PER_TOKEN_ESTIMATE))
            .unwrap_or(u32::MAX)
            .saturating_add(BASE_OVERHEAD_TOKENS)
            .saturating_add(self.messages.saturating_mul(MESSAGE_OVERHEAD_TOKENS))
            .saturating_add(self.image_tokens())
    }
}

/// Length of `value` as JSON, which is roughly how templates render it.
fn json_len<T: serde::Serialize>(value: &T) -> usize {
    serde_json::to_string(value).map_or(0, |json| json.len())
}

// ── Verdict ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Comfortably inside the slot.
    Fits,
    /// Fits, but above `tight_ratio` of the slot.
    Tight,
    /// Prompt fits, `prompt + max_tokens` does not: generation may be truncated.
    OutputOverflow,
    /// The prompt alone exceeds the slot.
    PromptOverflow,
}

impl Verdict {
    fn label(self) -> &'static str {
        match self {
            Verdict::Fits => "ok",
            Verdict::Tight => "tight",
            Verdict::OutputOverflow => "output_overflow",
            Verdict::PromptOverflow => "prompt_overflow",
        }
    }
}

/// Classify a request of `prompt` tokens (+ optional output budget) against a slot.
pub fn assess(prompt: u32, max_output: Option<u32>, capacity: u32, tight_ratio: f64) -> Verdict {
    if prompt > capacity {
        return Verdict::PromptOverflow;
    }
    let needed = prompt.saturating_add(max_output.unwrap_or(0));
    if needed > capacity {
        return Verdict::OutputOverflow;
    }
    if f64::from(needed) >= f64::from(capacity) * tight_ratio {
        return Verdict::Tight;
    }
    Verdict::Fits
}

/// Why a request of `prompt` confirmed tokens must be refused, `None` if it may run.
fn rejection_message(
    prompt: u32,
    max_output: Option<u32>,
    capacity: u32,
    strict_max_tokens: bool,
) -> Option<String> {
    if prompt > capacity {
        return Some(format!(
            "This model's maximum context length is {capacity} tokens. However, your messages \
             resulted in {prompt} tokens. Please reduce the length of the messages."
        ));
    }
    let output = max_output.unwrap_or(0);
    let needed = prompt.saturating_add(output);
    (strict_max_tokens && needed > capacity).then(|| {
        format!(
            "This model's maximum context length is {capacity} tokens. However, you requested \
             {needed} tokens ({prompt} in the messages, {output} in the completion). \
             Please reduce the length of the messages or max_tokens."
        )
    })
}

// ── Admission ───────────────────────────────────────────────────────────────

/// In-flight KV reservation. Holds the request's estimated tokens in the
/// occupancy gauge until dropped (end of request, or end of the SSE stream).
pub struct KvReservation {
    model: String,
    tokens: i64,
}

impl KvReservation {
    fn new(model: &str, tokens: u32) -> Self {
        let tokens = i64::from(tokens);
        metrics::KV_INFLIGHT_TOKENS
            .with_label_values(&[model])
            .add(tokens);
        Self {
            model: model.to_string(),
            tokens,
        }
    }
}

impl Drop for KvReservation {
    fn drop(&mut self) {
        metrics::KV_INFLIGHT_TOKENS
            .with_label_values(&[&self.model])
            .sub(self.tokens);
    }
}

/// The backend's own prompt token count, `None` when it cannot tell in time.
async fn backend_token_count(backend: &Arc<dyn Backend>, input: &PromptInput<'_>) -> Option<u32> {
    tokio::time::timeout(
        TOKEN_COUNT_TIMEOUT,
        backend.count_prompt_tokens(input.source),
    )
    .await
    .ok()
    .flatten()
}

/// Check `input` against the resident model's slot, record metrics, and — in
/// `reject` mode — refuse requests whose prompt provably cannot fit.
///
/// Call after `ensure_loaded` (so the effective launch profile is known) and with
/// the request's [`RequestGuard`], which carries the occupancy reservation.
pub async fn admit(
    config: &KvPreflightConfig,
    model_id: &str,
    model_cfg: &ModelConfig,
    backend: &Arc<dyn Backend>,
    input: &PromptInput<'_>,
    guard: &mut RequestGuard,
) -> Result<(), RuntimeError> {
    if config.mode == KvPreflightMode::Off {
        return Ok(());
    }
    let Some(capacity) = slot_capacity(model_cfg) else {
        count(model_id, "unchecked");
        return Ok(());
    };
    metrics::KV_SLOT_CAPACITY_TOKENS
        .with_label_values(&[model_id])
        .set(i64::from(capacity.tokens));

    let mut prompt = input.estimated_prompt_tokens();
    // Tokens the backend confirmed; images are not part of it.
    let mut counted = None;
    // The estimate leans high, so only an apparent overflow needs the real count.
    let apparent_overflow = prompt.saturating_add(input.max_output.unwrap_or(0)) > capacity.tokens;
    if apparent_overflow && config.exact_count {
        counted = backend_token_count(backend, input).await;
        if let Some(tokens) = counted {
            prompt = tokens.saturating_add(input.image_tokens());
        }
    }

    let verdict = assess(
        prompt,
        input.max_output,
        capacity.tokens,
        config.tight_ratio,
    );
    let needed = prompt.saturating_add(input.max_output.unwrap_or(0));
    let kv_mib = capacity
        .kv_bytes_per_token
        .map(|b| u64::from(needed) * b / (1024 * 1024));

    // Only a count confirmed by the backend proves a failure; estimates never reject.
    let rejection = counted
        .filter(|_| config.mode == KvPreflightMode::Reject)
        .and_then(|tokens| {
            rejection_message(
                tokens,
                input.max_output,
                capacity.tokens,
                config.strict_max_tokens,
            )
        });

    if matches!(
        verdict,
        Verdict::Tight | Verdict::OutputOverflow | Verdict::PromptOverflow
    ) {
        tracing::warn!(
            model = model_id,
            verdict = verdict.label(),
            prompt_tokens = prompt,
            max_output = input.max_output,
            slot_tokens = capacity.tokens,
            estimated_kv_mib = kv_mib,
            exact_count = counted.is_some(),
            rejected = rejection.is_some(),
            "request is close to or beyond the KV slot capacity"
        );
    }

    if let Some(message) = rejection {
        count(model_id, "rejected");
        return Err(RuntimeError::ContextLengthExceeded(message));
    }

    count(model_id, verdict.label());
    guard.attach(Box::new(KvReservation::new(model_id, needed)));
    Ok(())
}

fn count(model: &str, result: &str) {
    metrics::KV_PREFLIGHT_TOTAL
        .with_label_values(&[model, result])
        .inc();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    fn llama_cfg(list: &[&str], kv: Option<u64>) -> ModelConfig {
        ModelConfig {
            backend: "llama.cpp".to_string(),
            display_name: "m".to_string(),
            command: "llama-server".to_string(),
            args: args(list),
            backend_url: "http://127.0.0.1:1/v1".to_string(),
            health_url: "http://127.0.0.1:1/health".to_string(),
            priority: false,
            kind: "chat".to_string(),
            description: None,
            max_context_length: None,
            min_vram_gb: None,
            capabilities: vec![],
            hf_repo: None,
            ctx_floor: None,
            block_count: None,
            ngl_pinned: false,
            model_fingerprint: None,
            max_context_from_gguf: None,
            runtime_profile: None,
            mtp: false,
            context_auto: false,
            kv_bytes_per_token: kv,
            batch_size: None,
            ubatch_size: None,
        }
    }

    fn chat(text: &str, max_tokens: Option<u32>) -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
        }))
        .expect("chat request")
    }

    #[test]
    fn capacity_reads_context_flag() {
        let cap = slot_capacity(&llama_cfg(&["-c", "8192"], None)).unwrap();
        assert_eq!(cap.tokens, 8192);
        assert_eq!(cap.kv_bytes_per_token, None);
    }

    #[test]
    fn capacity_is_unknown_without_a_context() {
        assert!(slot_capacity(&llama_cfg(&["--jinja"], None)).is_none());
    }

    #[test]
    fn capacity_splits_context_across_parallel_slots() {
        let cap = slot_capacity(&llama_cfg(&["-c", "8192", "-np", "4"], None)).unwrap();
        assert_eq!(cap.tokens, 2048);
    }

    #[test]
    fn capacity_keeps_full_context_when_kv_is_unified() {
        let cap = slot_capacity(&llama_cfg(
            &["-c", "8192", "--parallel", "4", "--kv-unified"],
            None,
        ))
        .unwrap();
        assert_eq!(cap.tokens, 8192);
    }

    #[test]
    fn capacity_prefers_the_runtime_profile_context() {
        let mut cfg = llama_cfg(&["-c", "65536"], None);
        cfg.runtime_profile = Some(crate::config::RuntimeProfile {
            context_size: 16384,
            ngl: 99,
            split_mode: None,
            tensor_split: None,
            cache_type_k: None,
            cache_type_v: None,
            batch_size: None,
            ubatch_size: None,
            embedding_concurrency: None,
            reason: "test".to_string(),
            profile_source: "test".to_string(),
        });
        assert_eq!(slot_capacity(&cfg).unwrap().tokens, 16384);
    }

    #[test]
    fn kv_bytes_follow_the_cache_types() {
        let f16 = slot_capacity(&llama_cfg(&["-c", "4096"], Some(1000))).unwrap();
        assert_eq!(f16.kv_bytes_per_token, Some(1000));
        let q8 = slot_capacity(&llama_cfg(
            &[
                "-c",
                "4096",
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
            ],
            Some(1000),
        ))
        .unwrap();
        assert_eq!(q8.kv_bytes_per_token, Some(531));
        let mixed = slot_capacity(&llama_cfg(
            &["-c", "4096", "-ctk", "q8_0", "-ctv", "q4_0"],
            Some(1000),
        ))
        .unwrap();
        assert_eq!(mixed.kv_bytes_per_token, Some(406));
    }

    #[test]
    fn vllm_capacity_comes_from_max_model_len() {
        let mut cfg = llama_cfg(&["--max-model-len", "32768"], None);
        cfg.backend = "vllm".to_string();
        assert_eq!(slot_capacity(&cfg).unwrap().tokens, 32768);
    }

    #[test]
    fn unknown_backends_are_unchecked() {
        let mut cfg = llama_cfg(&["-c", "4096"], None);
        cfg.backend = "external_openai".to_string();
        assert!(slot_capacity(&cfg).is_none());
    }

    #[test]
    fn assess_classifies_each_band() {
        assert_eq!(assess(100, Some(100), 1000, 0.9), Verdict::Fits);
        assert_eq!(assess(500, Some(400), 1000, 0.9), Verdict::Tight);
        assert_eq!(assess(900, None, 1000, 0.9), Verdict::Tight);
        assert_eq!(assess(900, Some(200), 1000, 0.9), Verdict::OutputOverflow);
        assert_eq!(assess(1001, None, 1000, 0.9), Verdict::PromptOverflow);
        assert_eq!(assess(1001, Some(5), 1000, 0.9), Verdict::PromptOverflow);
        assert_eq!(assess(1000, None, 1000, 0.9), Verdict::Tight);
    }

    #[test]
    fn estimate_counts_text_overhead_and_images() {
        let request = chat(&"a".repeat(300), Some(50));
        let input = PromptInput::from_chat(&request);
        assert_eq!(input.max_output, Some(50));
        assert_eq!(input.messages, 1);
        // 300 bytes / 3 + 16 base + 8 per message.
        assert_eq!(input.estimated_prompt_tokens(), 100 + 16 + 8);

        let with_image: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}]
        }))
        .unwrap();
        let input = PromptInput::from_chat(&with_image);
        assert_eq!(input.images, 1);
        assert!(input.estimated_prompt_tokens() >= IMAGE_TOKENS);
    }

    #[test]
    fn tool_definitions_count_toward_the_prompt() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {
                "name": "lookup",
                "description": "x".repeat(900),
                "parameters": {"type": "object"}
            }}]
        }))
        .unwrap();
        let input = PromptInput::from_chat(&request);
        assert!(input.estimated_prompt_tokens() > 300);
    }

    #[test]
    fn completion_prompt_uses_the_longest_batch_entry() {
        let request: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": ["short", "a much longer prompt than the first one"],
            "max_tokens": 10
        }))
        .unwrap();
        let input = PromptInput::from_completion(&request);
        assert!(matches!(
            input.source,
            TokenCountInput::Text("a much longer prompt than the first one")
        ));
        assert_eq!(input.max_output, Some(10));
    }

    #[test]
    fn rejection_needs_a_confirmed_overflow() {
        assert!(rejection_message(1000, None, 1000, true).is_none());
        assert!(rejection_message(900, Some(200), 1000, false).is_none());
        assert!(rejection_message(900, Some(200), 1000, true).is_some());
        assert!(rejection_message(1001, None, 1000, false).is_some());
    }

    #[test]
    fn config_defaults_to_warn() {
        let cfg = KvPreflightConfig::default();
        assert_eq!(cfg.mode, KvPreflightMode::Warn);
        assert!(cfg.exact_count);
        assert!(!cfg.strict_max_tokens);
    }

    #[test]
    fn config_parses_from_toml() {
        let cfg: KvPreflightConfig =
            toml::from_str("mode = \"reject\"\ntight_ratio = 0.8\nstrict_max_tokens = true")
                .unwrap();
        assert_eq!(cfg.mode, KvPreflightMode::Reject);
        assert!((cfg.tight_ratio - 0.8).abs() < f64::EPSILON);
        assert!(cfg.strict_max_tokens);
    }
}
