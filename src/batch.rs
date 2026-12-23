//! Helpers for reading and adjusting llama-server batch size (`-b`) and micro-batch size (`-ub`).

const BATCH_FLAGS: &[&str] = &["-b", "--batch-size", "--batch"];
const UBATCH_FLAGS: &[&str] = &["-ub", "--ubatch-size", "--ubatch"];

/// Read the configured batch size from backend args, if present.
pub fn get_batch_size(args: &[String]) -> Option<u32> {
    let (_, value_idx) = batch_value_index(args)?;
    args.get(value_idx)?.parse().ok().filter(|&n| n > 0)
}

/// Return a copy of `args` with the batch size flag value set to `size`.
pub fn with_batch_size(args: &[String], size: u32) -> Vec<String> {
    let mut updated = args.to_vec();
    if let Some((_, value_idx)) = batch_value_index(&updated) {
        updated[value_idx] = size.to_string();
        return updated;
    }

    updated.push("-b".to_string());
    updated.push(size.to_string());
    updated
}

/// Read the configured micro-batch size from backend args, if present.
pub fn get_ubatch_size(args: &[String]) -> Option<u32> {
    let (_, value_idx) = ubatch_value_index(args)?;
    args.get(value_idx)?.parse().ok().filter(|&n| n > 0)
}

/// Return a copy of `args` with the micro-batch size flag value set to `size`.
pub fn with_ubatch_size(args: &[String], size: u32) -> Vec<String> {
    let mut updated = args.to_vec();
    if let Some((_, value_idx)) = ubatch_value_index(&updated) {
        updated[value_idx] = size.to_string();
        return updated;
    }

    updated.push("-ub".to_string());
    updated.push(size.to_string());
    updated
}

/// Floor for `-b`/`-ub` on pooling (embedding / reranker) models.
///
/// llama.cpp embeds a sequence in a single micro-batch, so `n_ubatch` is a hard
/// ceiling on the token count of one input — anything longer is rejected with
/// "input is too large to process. increase the physical batch size", and on
/// older builds trips a `GGML_ASSERT` that takes the server process down.
///
/// That makes `-ub` a correctness knob, not a throughput knob: shrinking it to
/// save VRAM buys a few hundred MB and permanently breaks every input longer
/// than the new value. 2048 covers the dense-markdown chunks RAG indexers
/// produce; VRAM pressure is relieved via context / KV quant / `-ngl` instead.
pub const EMBEDDING_BATCH_FLOOR: u32 = 2048;

/// Ceiling for adaptive batch/`max-num-batched-tokens` tuning at pull/register
/// time and at runtime. Higher values have diminishing returns and can exhaust
/// transient compute buffers on consumer GPUs.
pub const MAX_ADAPTIVE_BATCH: u32 = 32768;

/// Compute default batch and micro-batch sizes for embedding models.
///
/// Returns `(batch_size, ubatch_size)` suitable for Nomic, Qwen3-Embedding and
/// similar pooling models. Both default to [`EMBEDDING_BATCH_FLOOR`]; see that
/// constant for why `-ub` is never scaled down to fit VRAM.
pub fn embedding_batch_defaults() -> (u32, u32) {
    (EMBEDDING_BATCH_FLOOR, EMBEDDING_BATCH_FLOOR)
}

/// Clamp a planner-computed `(batch, ubatch)` pair to what a pooling model can
/// actually serve: both at least [`EMBEDDING_BATCH_FLOOR`], and `ubatch <= batch`.
///
/// Only for values derived from hardware. Explicit per-model pins in
/// `models.toml` are the operator's call and get the `ubatch <= batch` clamp
/// alone (llama-server rejects `-ub` larger than `-b`).
pub fn clamp_embedding_batch(batch: u32, ubatch: u32) -> (u32, u32) {
    let batch = batch.max(EMBEDDING_BATCH_FLOOR);
    let ubatch = ubatch.max(EMBEDDING_BATCH_FLOOR).min(batch);
    (batch, ubatch)
}

/// Return a copy of `args` with any existing `-b`/`-ub` pairs removed.
///
/// Used by the adaptive probe, which supplies its own candidate value and must
/// not leave a duplicate flag earlier on the command line.
pub fn without_batch_flags(args: &[String]) -> Vec<String> {
    let mut kept = Vec::with_capacity(args.len());
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if BATCH_FLAGS.contains(&arg.as_str()) || UBATCH_FLAGS.contains(&arg.as_str()) {
            skip_next = true;
            continue;
        }
        kept.push(arg.clone());
    }
    kept
}

const VLLM_MAX_BATCHED_TOKEN_FLAGS: &[&str] = &["--max-num-batched-tokens"];

/// Read vLLM's `--max-num-batched-tokens` from backend args.
pub fn get_vllm_max_num_batched_tokens(args: &[String]) -> Option<u32> {
    for (idx, arg) in args.iter().enumerate() {
        if VLLM_MAX_BATCHED_TOKEN_FLAGS.contains(&arg.as_str())
            && let Some(value) = args.get(idx + 1)
        {
            return value.parse().ok().filter(|&n| n > 0);
        }
        if let Some(rest) = arg.strip_prefix("--max-num-batched-tokens=") {
            return rest.parse().ok().filter(|&n| n > 0);
        }
    }
    None
}

/// Return a copy of vLLM args with `--max-num-batched-tokens` set to `size`.
pub fn with_vllm_max_num_batched_tokens(args: &[String], size: u32) -> Vec<String> {
    let mut updated = Vec::with_capacity(args.len() + 2);
    let mut idx = 0;
    let mut replaced = false;
    while idx < args.len() {
        let arg = &args[idx];
        if VLLM_MAX_BATCHED_TOKEN_FLAGS.contains(&arg.as_str()) {
            updated.push(arg.clone());
            updated.push(size.to_string());
            idx += 2;
            replaced = true;
            continue;
        }
        if arg.starts_with("--max-num-batched-tokens=") {
            updated.push(format!("--max-num-batched-tokens={size}"));
            idx += 1;
            replaced = true;
            continue;
        }
        updated.push(arg.clone());
        idx += 1;
    }
    if !replaced {
        updated.push("--max-num-batched-tokens".to_string());
        updated.push(size.to_string());
    }
    updated
}

/// True when a backend/client error indicates the configured batch/ubatch
/// limit was too small for the request payload (as opposed to a bad request or
/// a context-length overflow, which increasing batch cannot fix).
pub fn is_batch_size_failure(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "too large to process",
        "physical batch size",
        "physical batch",
        "max_num_batched_tokens",
        "max-num-batched-tokens",
        "max batched tokens",
        "n_ubatch",
        "ubatch size",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Next batch target after a request needed `required_tokens` under a current
/// limit. Doubles the current value at minimum, rounds the demand up to a power
/// of two, and caps at `ceiling` (context/hardware bound). Returns `None` when
/// no larger value is available.
pub fn next_batch_target(current: u32, required_tokens: u32, ceiling: u32) -> Option<u32> {
    let ceiling = ceiling.max(current).min(MAX_ADAPTIVE_BATCH);
    let demand = required_tokens
        .max(1)
        .checked_next_power_of_two()
        .unwrap_or(u32::MAX);
    let doubled = current.saturating_mul(2).max(1024);
    let target = demand.max(doubled).min(ceiling);
    (target > current).then_some(target)
}

/// Check if the args already have batch/ubatch flags configured.
pub fn has_batch_flags(args: &[String]) -> bool {
    get_batch_size(args).is_some() || get_ubatch_size(args).is_some()
}

fn batch_value_index(args: &[String]) -> Option<(usize, usize)> {
    for (idx, arg) in args.iter().enumerate() {
        if BATCH_FLAGS.contains(&arg.as_str()) && idx + 1 < args.len() {
            return Some((idx, idx + 1));
        }
    }
    None
}

fn ubatch_value_index(args: &[String]) -> Option<(usize, usize)> {
    for (idx, arg) in args.iter().enumerate() {
        if UBATCH_FLAGS.contains(&arg.as_str()) && idx + 1 < args.len() {
            return Some((idx, idx + 1));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_batch_flag() {
        let args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-b".to_string(),
            "2048".to_string(),
        ];
        assert_eq!(get_batch_size(&args), Some(2048));
    }

    #[test]
    fn reads_batch_size_flag() {
        let args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "--batch-size".to_string(),
            "1024".to_string(),
        ];
        assert_eq!(get_batch_size(&args), Some(1024));
    }

    #[test]
    fn reads_ubatch_flag() {
        let args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-ub".to_string(),
            "512".to_string(),
        ];
        assert_eq!(get_ubatch_size(&args), Some(512));
    }

    #[test]
    fn reads_ubatch_size_flag() {
        let args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "--ubatch-size".to_string(),
            "256".to_string(),
        ];
        assert_eq!(get_ubatch_size(&args), Some(256));
    }

    #[test]
    fn updates_existing_batch_flag() {
        let args = vec!["-b".to_string(), "1024".to_string()];
        let updated = with_batch_size(&args, 2048);
        assert_eq!(get_batch_size(&updated), Some(2048));
    }

    #[test]
    fn updates_existing_ubatch_flag() {
        let args = vec!["-ub".to_string(), "512".to_string()];
        let updated = with_ubatch_size(&args, 1024);
        assert_eq!(get_ubatch_size(&updated), Some(1024));
    }

    #[test]
    fn appends_batch_flag_when_missing() {
        let args = vec!["-m".to_string(), "model.gguf".to_string()];
        let updated = with_batch_size(&args, 2048);
        assert_eq!(get_batch_size(&updated), Some(2048));
    }

    #[test]
    fn appends_ubatch_flag_when_missing() {
        let args = vec!["-m".to_string(), "model.gguf".to_string()];
        let updated = with_ubatch_size(&args, 1024);
        assert_eq!(get_ubatch_size(&updated), Some(1024));
    }

    #[test]
    fn clamp_raises_small_pairs_to_the_floor() {
        // The VRAM tier that produced (512, 256) is what rejected a 530-token
        // chunk in production; both values must come back up to the floor.
        assert_eq!(clamp_embedding_batch(512, 256), (2048, 2048));
        assert_eq!(clamp_embedding_batch(256, 128), (2048, 2048));
    }

    #[test]
    fn clamp_keeps_headroom_above_the_floor() {
        assert_eq!(clamp_embedding_batch(4096, 4096), (4096, 4096));
    }

    #[test]
    fn without_batch_flags_removes_pairs_only() {
        let args = vec![
            "-m".to_string(),
            "model.gguf".to_string(),
            "-b".to_string(),
            "2048".to_string(),
            "-ub".to_string(),
            "1024".to_string(),
            "--jinja".to_string(),
        ];
        let cleaned = without_batch_flags(&args);
        assert_eq!(
            cleaned,
            vec!["-m", "model.gguf", "--jinja"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn vllm_max_num_batched_tokens_round_trip() {
        let args = vec![
            "serve".to_string(),
            "/models/m".to_string(),
            "--max-num-batched-tokens".to_string(),
            "4096".to_string(),
        ];
        assert_eq!(get_vllm_max_num_batched_tokens(&args), Some(4096));
        let updated = with_vllm_max_num_batched_tokens(&args, 8192);
        assert_eq!(get_vllm_max_num_batched_tokens(&updated), Some(8192));

        let appended = with_vllm_max_num_batched_tokens(&["serve".to_string()], 2048);
        assert_eq!(get_vllm_max_num_batched_tokens(&appended), Some(2048));
    }

    #[test]
    fn classifies_batch_failures_not_context_overflows() {
        assert!(is_batch_size_failure(
            "input is too large to process. increase the physical batch size"
        ));
        assert!(is_batch_size_failure(
            "input[0] is about 900 tokens, over the model's physical batch size of 512"
        ));
        assert!(is_batch_size_failure(
            "prompt exceeds max_num_batched_tokens"
        ));
        assert!(!is_batch_size_failure(
            "the request exceeds the available context size"
        ));
        assert!(!is_batch_size_failure("invalid api key"));
    }

    #[test]
    fn next_batch_target_rounds_up_and_caps() {
        assert_eq!(next_batch_target(512, 3300, 32768), Some(4096));
        assert_eq!(next_batch_target(512, 100, 32768), Some(1024));
        assert_eq!(next_batch_target(16384, 3300, 32768), Some(32768));
        assert_eq!(next_batch_target(32768, 3300, 32768), None);
        assert_eq!(next_batch_target(512, 100_000, 8192), Some(8192));
        assert_eq!(next_batch_target(8192, 100_000, 8192), None);
    }

    #[test]
    fn clamp_never_lets_ubatch_exceed_batch() {
        let (batch, ubatch) = clamp_embedding_batch(2048, 8192);
        assert_eq!((batch, ubatch), (2048, 2048));
        assert!(ubatch <= batch);
    }

    #[test]
    fn embedding_defaults_are_reasonable() {
        let (batch, ubatch) = embedding_batch_defaults();
        assert_eq!(batch, 2048);
        assert_eq!(ubatch, 2048);
        assert!(ubatch <= batch);
    }

    #[test]
    fn detects_batch_flags_present() {
        let with_batch = vec!["-b".to_string(), "2048".to_string()];
        assert!(has_batch_flags(&with_batch));

        let with_ubatch = vec!["-ub".to_string(), "1024".to_string()];
        assert!(has_batch_flags(&with_ubatch));

        let neither = vec!["-c".to_string(), "8192".to_string()];
        assert!(!has_batch_flags(&neither));
    }

    #[test]
    fn returns_none_when_no_batch_flag() {
        let args = vec!["-m".to_string(), "model.gguf".to_string()];
        assert_eq!(get_batch_size(&args), None);
        assert_eq!(get_ubatch_size(&args), None);
    }

    #[test]
    fn rejects_zero_batch_size() {
        let args = vec!["-b".to_string(), "0".to_string()];
        assert_eq!(get_batch_size(&args), None);
    }
}
