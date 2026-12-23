//! Time-series metrics for the built-in Metrics page (`/swagger-ui/metrics.html`).
//!
//! Backed by the SQLite tables `TokenDb` already maintains (`token_usage`,
//! `model_throughput`) plus `request_outcomes`, which the [`record_outcome`]
//! middleware fills for inference endpoints. This is deliberately separate
//! from the Prometheus `/metrics` endpoint: no scraper or Grafana needed.

use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Query, Request, State};
use axum::http::Method;
use axum::middleware::Next;
use axum::response::{IntoResponse, Json, Response};
use serde::{Deserialize, Serialize};
use tracing::instrument;
use utoipa::{IntoParams, ToSchema};

use crate::db::{MetricsSummary, SeriesPoint};
use crate::errors::RuntimeError;
use crate::state::AppState;

/// Inference endpoints whose HTTP outcome is recorded. Anything else
/// (models, usage, conformance, health, swagger assets) is excluded so the
/// error rate reflects inference traffic only.
pub(crate) const TRACKED_PATHS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/responses",
    "/v1/systemone",
    "/v1/messages",
    "/v1/audio/transcriptions",
    "/v1/audio/speech",
];

const DEFAULT_WINDOW_SECS: i64 = 24 * 3600;
/// Matches the floor `TokenDb` applies, so responses report the real window.
const MIN_WINDOW_SECS: i64 = 60;
const MAX_WINDOW_SECS: i64 = 90 * 24 * 3600;
/// Aim for roughly this many points per chart.
const TARGET_POINTS: i64 = 96;
const BUCKET_STEPS: &[i64] = &[
    10, 30, 60, 300, 900, 1800, 3600, 7200, 21_600, 43_200, 86_400,
];

/// Parse `90s`, `5m`, `6h`, `7d` (a bare number means seconds).
pub fn parse_duration_secs(s: &str) -> Option<i64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()? {
        's' => (&s[..s.len() - 1], 1),
        'm' => (&s[..s.len() - 1], 60),
        'h' => (&s[..s.len() - 1], 3600),
        'd' => (&s[..s.len() - 1], 86_400),
        c if c.is_ascii_digit() => (s, 1),
        _ => return None,
    };
    let n: i64 = num.parse().ok()?;
    (n > 0).then(|| n.checked_mul(mult)).flatten()
}

fn window_secs(since: Option<&str>) -> Result<i64, RuntimeError> {
    match since {
        None => Ok(DEFAULT_WINDOW_SECS),
        Some(s) => parse_duration_secs(s)
            .map(|v| v.clamp(MIN_WINDOW_SECS, MAX_WINDOW_SECS))
            .ok_or_else(|| {
                RuntimeError::InvalidRequest(format!(
                    "invalid `since` '{s}' (use e.g. 1h, 24h, 7d)"
                ))
            }),
    }
}

/// Smallest standard bucket that keeps the chart at or under ~96 points.
fn auto_bucket(window: i64) -> i64 {
    BUCKET_STEPS
        .iter()
        .copied()
        .find(|b| window / b <= TARGET_POINTS)
        .unwrap_or(86_400)
}

#[derive(Debug, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct SummaryQuery {
    /// Look-back window: `1h`, `24h` (default), `7d`, `30d` (max 90d)
    #[param(example = "24h")]
    pub since: Option<String>,
}

#[derive(Debug, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct SeriesQuery {
    /// Look-back window: `1h`, `24h` (default), `7d`, `30d` (max 90d)
    #[param(example = "24h")]
    pub since: Option<String>,
    /// Bucket size such as `1m`, `5m`, `1h`. Chosen automatically when omitted.
    #[param(example = "5m")]
    pub bucket: Option<String>,
    /// Restrict tokens and throughput to one model (HTTP errors are global).
    pub model: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SeriesResponse {
    pub object: &'static str,
    pub window_secs: i64,
    pub bucket_secs: i64,
    pub model: Option<String>,
    pub data: Vec<SeriesPoint>,
}

/// Rollup of tokens, throughput, error rate and latency over a window.
#[utoipa::path(
    get,
    path = "/v1/metrics/summary",
    tag = "usage",
    params(SummaryQuery),
    responses(
        (status = 200, description = "Metrics rollup", body = MetricsSummary),
        (status = 400, description = "Invalid window"),
    )
)]
#[instrument(skip(state))]
pub async fn summary(
    State(state): State<Arc<AppState>>,
    Query(q): Query<SummaryQuery>,
) -> Result<impl IntoResponse, RuntimeError> {
    let window = window_secs(q.since.as_deref())?;
    Ok(Json(state.token_db.metrics_summary(window)?))
}

/// Time series of tokens, tokens/second and errors, bucketed for charting.
#[utoipa::path(
    get,
    path = "/v1/metrics/series",
    tag = "usage",
    params(SeriesQuery),
    responses(
        (status = 200, description = "Zero-filled time series", body = SeriesResponse),
        (status = 400, description = "Invalid window or bucket"),
    )
)]
#[instrument(skip(state))]
pub async fn series(
    State(state): State<Arc<AppState>>,
    Query(q): Query<SeriesQuery>,
) -> Result<impl IntoResponse, RuntimeError> {
    let window = window_secs(q.since.as_deref())?;
    let bucket = match q.bucket.as_deref() {
        None => auto_bucket(window),
        Some(b) => parse_duration_secs(b).ok_or_else(|| {
            RuntimeError::InvalidRequest(format!("invalid `bucket` '{b}' (use e.g. 1m, 5m, 1h)"))
        })?,
    };
    // Cap the number of points so a tiny bucket over a long window can't
    // return an unbounded response; a bucket never exceeds the window.
    let bucket = bucket.clamp((window / 1000).max(10), window);
    let model = q.model.as_deref().filter(|m| !m.is_empty());
    let data = state.token_db.metrics_series(window, bucket, model)?;
    Ok(Json(SeriesResponse {
        object: "metrics.series",
        window_secs: window,
        bucket_secs: bucket,
        model: model.map(str::to_string),
        data,
    }))
}

/// Middleware: record status + latency of inference-endpoint requests.
/// For SSE responses the latency is time-to-headers, not stream duration.
pub async fn record_outcome(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let tracked = req.method() == Method::POST && TRACKED_PATHS.contains(&req.uri().path());
    if !tracked {
        return next.run(req).await;
    }
    let path = req.uri().path().to_string();
    let started = Instant::now();
    let response = next.run(req).await;
    let _ = state.token_db.record_outcome(
        &path,
        response.status().as_u16(),
        started.elapsed().as_millis() as u64,
    );
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_durations() {
        assert_eq!(parse_duration_secs("90s"), Some(90));
        assert_eq!(parse_duration_secs("5m"), Some(300));
        assert_eq!(parse_duration_secs("24h"), Some(86_400));
        assert_eq!(parse_duration_secs("7d"), Some(604_800));
        assert_eq!(parse_duration_secs("60"), Some(60));
        assert_eq!(parse_duration_secs("0h"), None);
        assert_eq!(parse_duration_secs("abc"), None);
        assert_eq!(parse_duration_secs(""), None);
    }

    #[test]
    fn auto_bucket_keeps_points_bounded() {
        for window in [3600, 6 * 3600, 86_400, 7 * 86_400, 30 * 86_400, 90 * 86_400] {
            let b = auto_bucket(window);
            assert!(
                window / b <= TARGET_POINTS || b == 86_400,
                "{window} -> {b}"
            );
        }
        assert_eq!(auto_bucket(3600), 60);
        assert_eq!(auto_bucket(86_400), 900);
    }
}
