//! Structured request logging: access logs, failure logs, and daily file rotation.
//!
//! Every HTTP request gets:
//! - a `request_id` (`x-request-id` header, generated with UUID v4 when missing,
//!   echoed back on the response),
//! - the client IP (`x-forwarded-for` → `x-real-ip` → `"unknown"`),
//! - total latency (`latency_ms`),
//! - status classification (`info!` for 2xx/3xx, `warn!` for 4xx, `error!` for 5xx).
//!
//! Domain details (model, stream, endpoint) come from each handler's
//! `#[instrument(...)]` span; failures inside handlers are logged in
//! [`crate::errors::RuntimeError`] and in each SSE stream's error arm, so the
//! access-log line and the failure line correlate by timestamp + `request_id`.

use std::time::Instant;

use axum::extract::Request;
use axum::http::HeaderValue;
use axum::middleware::Next;
use axum::response::Response;
use tracing::Instrument;

use tracing_appender::{non_blocking, rolling};
use tracing_subscriber::{EnvFilter, fmt, prelude::*};

/// Held for the life of the process. Dropping a guard flushes/shuts down its
/// background logging thread, so `main` must keep this alive until shutdown.
/// `_file` is `None` when file logging was unavailable (e.g. the log
/// directory is not writable): the process keeps running on stdout-only
/// logging instead of panicking (systemd crash-looped on the old behaviour).
pub struct LogGuards {
    _stdout: non_blocking::WorkerGuard,
    _file: Option<non_blocking::WorkerGuard>,
}

/// Probe that `dir` is usable for log files: create and remove a temp file.
/// `create_dir_all` succeeding is not enough — the directory may exist but be
/// owned by another user (e.g. a root-owned `logs/` from a `sudo` run), in
/// which case `tracing_appender::rolling` panics on open with `EACCES`.
fn probe_dir_writable(dir: &str) -> std::io::Result<()> {
    let probe = std::path::Path::new(dir).join(format!(".write-probe-{}", std::process::id()));
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&probe)?;
    std::fs::remove_file(&probe)?;
    Ok(())
}

fn init_stdout_only() -> LogGuards {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let (stdout_writer, stdout_guard) = non_blocking(std::io::stdout());
    let stdout_layer = fmt::layer()
        .json()
        .with_target(true)
        .with_thread_ids(true)
        .with_file(true)
        .with_line_number(true)
        .with_writer(stdout_writer);

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(stdout_layer)
        .try_init();

    LogGuards {
        _stdout: stdout_guard,
        _file: None,
    }
}

/// Initialise global JSON logging to stdout **and** a daily-rotated file.
///
/// `log_dir` holds files named `gguf-switchboard.log.YYYY-MM-DD`; files older
/// than `retention_days` are deleted on startup. Level comes from `RUST_LOG`
/// (default `info`). Safe to call once per process; later calls are ignored.
///
/// File logging is best-effort: when the directory cannot be created, is not
/// writable, or the rolling appender itself fails (it panics internally on
/// `EACCES` instead of returning a `Result`), a warning goes to stderr and
/// the process continues with stdout-only logging rather than crashing.
pub fn init_logging(log_dir: &str, retention_days: u64) -> LogGuards {
    if let Err(e) = std::fs::create_dir_all(log_dir) {
        eprintln!(
            "warning: could not create log dir '{log_dir}': {e}; continuing with stdout-only logging"
        );
        return init_stdout_only();
    }
    if let Err(e) = probe_dir_writable(log_dir) {
        eprintln!(
            "warning: log dir '{log_dir}' is not writable ({e}); continuing with stdout-only logging"
        );
        return init_stdout_only();
    }
    cleanup_old_logs(log_dir, retention_days);

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    let file_appender = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rolling::daily(log_dir, "gguf-switchboard.log")
    })) {
        Ok(appender) => appender,
        Err(_) => {
            eprintln!(
                "warning: could not initialise log file in '{log_dir}'; continuing with stdout-only logging"
            );
            return init_stdout_only();
        }
    };
    let (file_writer, file_guard) = non_blocking(file_appender);
    let (stdout_writer, stdout_guard) = non_blocking(std::io::stdout());

    let file_layer = fmt::layer()
        .json()
        .with_ansi(false)
        .with_target(true)
        .with_thread_ids(true)
        .with_file(true)
        .with_line_number(true)
        .with_writer(file_writer);

    let stdout_layer = fmt::layer()
        .json()
        .with_target(true)
        .with_thread_ids(true)
        .with_file(true)
        .with_line_number(true)
        .with_writer(stdout_writer);

    let _ = tracing_subscriber::registry()
        .with(filter)
        .with(stdout_layer)
        .with(file_layer)
        .try_init();

    LogGuards {
        _stdout: stdout_guard,
        _file: Some(file_guard),
    }
}

/// Resolve `(log_dir, retention_days)` from explicit values, falling back to
/// `LOG_DIR` / `LOG_RETENTION_DAYS` env vars, then `logs` / 14 days.
pub fn resolve_log_config(
    config_dir: Option<&str>,
    config_retention: Option<u64>,
) -> (String, u64) {
    let log_dir = config_dir
        .map(str::to_string)
        .or_else(|| std::env::var("LOG_DIR").ok())
        .unwrap_or_else(|| "logs".to_string());
    let retention_days = config_retention
        .or_else(|| {
            std::env::var("LOG_RETENTION_DAYS")
                .ok()
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(14);
    (log_dir, retention_days)
}

/// Best-effort peek at `[logging]` in a config file before [`crate::Config`]
/// is loaded, so the global logger points at the right directory from the
/// first log line. Returns `(None, None)` when the file is missing/unparsable.
pub fn peek_log_config(config_path: &str) -> (Option<String>, Option<u64>) {
    let content = match std::fs::read_to_string(config_path) {
        Ok(c) => c,
        Err(_) => return (None, None),
    };
    let value: toml::Value = match toml::from_str(&content) {
        Ok(v) => v,
        Err(_) => return (None, None),
    };
    let logging = value.get("logging");
    let dir = logging
        .and_then(|l| l.get("log_dir"))
        .and_then(toml::Value::as_str)
        .map(str::to_string);
    let retention = logging
        .and_then(|l| l.get("retention_days"))
        .and_then(toml::Value::as_integer)
        .and_then(|v| u64::try_from(v).ok());
    (dir, retention)
}

/// Delete rotated files (`gguf-switchboard.log.YYYY-MM-DD`) older than
/// `retention_days`. Never deletes the active write target and never fails
/// startup: all errors are reported to stderr and ignored.
fn cleanup_old_logs(log_dir: &str, retention_days: u64) {
    let entries = match std::fs::read_dir(log_dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    let cutoff =
        chrono::Utc::now().checked_sub_signed(chrono::Duration::days(retention_days.max(1) as i64));
    let Some(cutoff) = cutoff else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(date_part) = name.strip_prefix("gguf-switchboard.log.") else {
            continue;
        };
        // rolling::daily appends `%Y-%m-%d`; skip anything else.
        let Ok(date) = chrono::NaiveDate::parse_from_str(date_part, "%Y-%m-%d") else {
            continue;
        };
        let file_time = date.and_hms_opt(0, 0, 0).map(|d| d.and_utc());
        if file_time.is_some_and(|t| t < cutoff)
            && let Err(e) = std::fs::remove_file(entry.path())
        {
            eprintln!(
                "warning: could not delete old log '{}': {e}",
                entry.path().display()
            );
        }
    }
}

/// Extract the client IP from proxy headers. Axum `ConnectInfo` is not wired
/// into `from_fn` middleware, so headers are the portable source; direct
/// connections without a proxy report `"unknown"`.
fn client_ip(req: &Request) -> String {
    if let Some(forwarded) = req
        .headers()
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
    {
        let first = forwarded.split(',').next().unwrap_or("").trim();
        if !first.is_empty() {
            return first.to_string();
        }
    }
    if let Some(real) = req.headers().get("x-real-ip").and_then(|v| v.to_str().ok())
        && !real.trim().is_empty()
    {
        return real.trim().to_string();
    }
    "unknown".to_string()
}

/// Access-log middleware. Measures total request time (routing → handler →
/// response headers), assigns/propagates `x-request-id`, and logs one
/// structured line per request:
///
/// - `info!` — 2xx/3xx `request completed`
/// - `warn!` — 4xx `request rejected`
/// - `error!` — 5xx `request failed`
///
/// Request bodies are intentionally **not** logged (size + privacy); domain
/// fields (model, stream, endpoint) are logged by each handler's
/// `#[instrument]` span and by [`crate::errors::RuntimeError`].
pub async fn request_logger(mut req: Request, next: Next) -> Response {
    let request_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        req.headers_mut().insert("x-request-id", value);
    }

    let method = req.method().clone();
    let full_path = req
        .uri()
        .path_and_query()
        .map(|pq| pq.to_string())
        .unwrap_or_else(|| req.uri().path().to_string());
    let user_agent = req
        .headers()
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string();
    let client_ip = client_ip(&req);
    let content_length = req
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string();
    let content_type = req
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string();

    let start = Instant::now();

    tracing::debug!(
        request_id = %request_id,
        method = %method,
        path = %full_path,
        client_ip = %client_ip,
        user_agent = %user_agent,
        content_type = %content_type,
        "request started"
    );

    let span = tracing::info_span!(
        "http_request",
        request_id = %request_id,
        method = %method,
        path = %full_path,
    );
    let mut response = next.run(req).instrument(span.clone()).await;

    let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
    let status = response.status();
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        response.headers_mut().insert("x-request-id", value);
    }
    let response_bytes = response
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string();

    let status_u16 = status.as_u16();
    span.in_scope(|| {
        if status.is_server_error() {
            tracing::error!(
                request_id = %request_id,
                method = %method,
                path = %full_path,
                status = status_u16,
                latency_ms = format!("{latency_ms:.2}"),
                client_ip = %client_ip,
                user_agent = %user_agent,
                request_bytes = %content_length,
                response_bytes = %response_bytes,
                "request failed"
            );
        } else if status.is_client_error() {
            tracing::warn!(
                request_id = %request_id,
                method = %method,
                path = %full_path,
                status = status_u16,
                latency_ms = format!("{latency_ms:.2}"),
                client_ip = %client_ip,
                user_agent = %user_agent,
                request_bytes = %content_length,
                "request rejected"
            );
        } else {
            tracing::info!(
                request_id = %request_id,
                method = %method,
                path = %full_path,
                status = status_u16,
                latency_ms = format!("{latency_ms:.2}"),
                client_ip = %client_ip,
                user_agent = %user_agent,
                request_bytes = %content_length,
                response_bytes = %response_bytes,
                "request completed"
            );
        }
    });

    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_prefers_config_over_env_and_defaults() {
        let (dir, retention) = resolve_log_config(Some("custom-logs"), Some(30));
        assert_eq!(dir, "custom-logs");
        assert_eq!(retention, 30);
    }

    #[test]
    fn peek_missing_file_returns_nones() {
        let (dir, retention) = peek_log_config("definitely-not-a-config.toml");
        assert!(dir.is_none());
        assert!(retention.is_none());
    }

    #[test]
    fn old_rotated_logs_are_deleted_and_recent_kept() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path().to_str().expect("utf8").to_string();
        let old = tmp.path().join("gguf-switchboard.log.2000-01-01");
        let recent_name = format!(
            "gguf-switchboard.log.{}",
            chrono::Utc::now().format("%Y-%m-%d")
        );
        let recent = tmp.path().join(&recent_name);
        std::fs::write(&old, "old").expect("write old");
        std::fs::write(&recent, "recent").expect("write recent");
        std::fs::write(tmp.path().join("other.txt"), "keep").expect("write other");

        cleanup_old_logs(&dir, 14);

        assert!(!old.exists(), "old rotated log should be deleted");
        assert!(recent.exists(), "today's log should be kept");
        assert!(tmp.path().join("other.txt").exists());
    }

    #[test]
    fn probe_detects_writable_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path().to_str().expect("utf8");
        assert!(probe_dir_writable(dir).is_ok());
        // No probe file is left behind.
        assert!(
            std::fs::read_dir(tmp.path())
                .expect("read dir")
                .next()
                .is_none()
        );
    }

    #[test]
    fn probe_fails_when_path_is_a_file() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("not-a-dir");
        std::fs::write(&file, "x").expect("write");
        assert!(probe_dir_writable(file.to_str().expect("utf8")).is_err());
    }

    #[test]
    fn client_ip_prefers_forwarded_for_first_entry() {
        let req = Request::builder()
            .uri("/v1/models")
            .header("x-forwarded-for", "203.0.113.7, 70.41.3.18")
            .body(axum::body::Body::empty())
            .expect("request");
        assert_eq!(client_ip(&req), "203.0.113.7");
    }
}
