//! Read generation speed and draft acceptance from `llama-server` log lines.
//! One source covers every endpoint, streaming or not.

/// A value found in a `llama-server` timing line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogTiming {
    GenTokensPerSec(f64),
    DraftAcceptance(f64),
}

/// Parse one log line. Prompt-processing speed is deliberately ignored.
pub fn parse_timing_line(line: &str) -> Option<LogTiming> {
    if let Some((_, rest)) = line.split_once("draft acceptance =") {
        let value = rest.split_whitespace().next()?.parse().ok()?;
        return Some(LogTiming::DraftAcceptance(value));
    }
    if line.contains("prompt eval time") || !line.contains("eval time =") {
        return None;
    }
    let (before, _) = line.split_once("tokens per second")?;
    let value = before.split_whitespace().last()?.parse().ok()?;
    Some(LogTiming::GenTokensPerSec(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_lines_from_llama_server() {
        let eval = "0.25 I slot print_timing: id  0 | task 0 |        eval time =   13837.04 ms /  1024 tokens (   13.53 ms per token,    73.93 tokens per second)";
        assert!(matches!(parse_timing_line(eval),
            Some(LogTiming::GenTokensPerSec(v)) if (v - 73.93).abs() < 0.001));
        let draft =
            "... draft acceptance = 0.52561 (  626 accepted /  1191 generated), mean len =  2.58";
        assert!(matches!(parse_timing_line(draft),
            Some(LogTiming::DraftAcceptance(v)) if (v - 0.52561).abs() < 1e-6));
        let prompt = "... prompt eval time =     508.68 ms /    65 tokens ( 7.83 ms per token, 127.78 tokens per second)";
        assert!(parse_timing_line(prompt).is_none());
    }
}
