use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::{Duration, Utc};
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use tracing::info;

use crate::errors::RuntimeError;

/// How long per-request throughput samples are retained. Older rows are
/// pruned on open and opportunistically on insert.
pub const THROUGHPUT_RETENTION_DAYS: i64 = 90;

/// Recent-window (days) used for the single tok/s figure shown in the model
/// dropdown. Falls back to the full retention window when the recent window
/// has too few samples.
const THROUGHPUT_RECENT_DAYS: i64 = 14;

/// Minimum samples required in the recent window before it's trusted over
/// the full-history median.
const THROUGHPUT_MIN_RECENT_SAMPLES: usize = 3;

/// Requests below these thresholds are too small to yield a meaningful
/// tokens/second figure and are not recorded.
const THROUGHPUT_MIN_COMPLETION_TOKENS: u32 = 16;
const THROUGHPUT_MIN_ELAPSED_SECS: f64 = 0.05;

/// How long per-request HTTP outcomes (status + latency) are retained.
pub const OUTCOME_RETENTION_DAYS: i64 = 30;

/// One time bucket of the metrics series. Empty buckets are zero-filled so
/// charts get a continuous x axis.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct SeriesPoint {
    /// Bucket start, Unix seconds (UTC).
    pub t: i64,
    /// Recorded inference requests (token_usage rows) in the bucket.
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    /// Median generation tokens/second of the bucket's samples; `null` when none.
    pub tokens_per_sec: Option<f64>,
    pub tps_samples: i64,
    /// HTTP requests to inference endpoints (all models) in the bucket.
    pub http_requests: i64,
    /// Of those, responses with status >= 400.
    pub errors: i64,
}

/// Per-model rollup over a window.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ModelMetricsSummary {
    pub model: String,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    /// Median generation tokens/second; `null` when no samples in the window.
    pub tokens_per_sec: Option<f64>,
    pub tps_samples: i64,
}

/// Whole-window rollup returned by `/v1/metrics/summary`.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct MetricsSummary {
    pub window_secs: i64,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    /// Median generation tokens/second over every sample of every model;
    /// `null` when no samples in the window.
    pub tokens_per_sec: Option<f64>,
    pub tps_samples: i64,
    pub http_requests: i64,
    pub errors: i64,
    /// `errors / http_requests`, 0 when there were no requests.
    pub error_rate: f64,
    pub latency_ms_p50: Option<f64>,
    pub latency_ms_p95: Option<f64>,
    pub per_model: Vec<ModelMetricsSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenUsageRecord {
    pub id: i64,
    pub timestamp: String,
    pub model: String,
    pub endpoint: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub request_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelUsageSummary {
    pub model: String,
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_tokens: i64,
    pub first_request: String,
    pub last_request: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageStats {
    pub total_requests: i64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub total_tokens: i64,
    pub per_model: Vec<ModelUsageSummary>,
}

/// Aggregated throughput for one model over a time window.
#[derive(Debug, Clone, Serialize)]
pub struct ThroughputStat {
    pub model: String,
    /// Median generation throughput (completion tokens / wall-clock seconds).
    pub tokens_per_sec: f64,
    pub samples: usize,
    pub window_days: i64,
}

/// One point on a model's throughput trendline (one calendar day, UTC).
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ThroughputTrendPoint {
    /// `YYYY-MM-DD` (UTC).
    pub date: String,
    /// Median tokens/second across that day's samples.
    pub tokens_per_sec: f64,
    pub samples: usize,
}

pub struct TokenDb {
    conn: Arc<Mutex<Connection>>,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// Nearest-rank percentile of an unsorted slice; `None` when empty.
fn percentile(values: &mut [f64], pct: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((pct / 100.0) * values.len() as f64).ceil() as usize;
    Some(values[rank.clamp(1, values.len()) - 1])
}

impl TokenDb {
    pub fn open(path: &Path) -> Result<Self, RuntimeError> {
        let conn = Connection::open(path).map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to open token database: {e}"))
        })?;

        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS token_usage (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp     TEXT NOT NULL,
                model         TEXT NOT NULL,
                endpoint      TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens  INTEGER NOT NULL DEFAULT 0,
                request_id    TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_token_usage_model ON token_usage(model);
            CREATE INDEX IF NOT EXISTS idx_token_usage_timestamp ON token_usage(timestamp);

            CREATE TABLE IF NOT EXISTS model_throughput (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp         TEXT NOT NULL,
                model             TEXT NOT NULL,
                endpoint          TEXT NOT NULL,
                prompt_tokens     INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                elapsed_ms        INTEGER NOT NULL,
                tokens_per_second REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_model_throughput_model_ts
                ON model_throughput(model, timestamp);

            CREATE TABLE IF NOT EXISTS request_outcomes (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT NOT NULL,
                endpoint    TEXT NOT NULL,
                status      INTEGER NOT NULL,
                latency_ms  INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_request_outcomes_ts
                ON request_outcomes(timestamp);
            ",
        )
        .map_err(|e| {
            RuntimeError::ConfigError(format!("Failed to initialize token database schema: {e}"))
        })?;

        let cutoff = (Utc::now() - Duration::days(THROUGHPUT_RETENTION_DAYS)).to_rfc3339();
        let pruned = conn
            .execute(
                "DELETE FROM model_throughput WHERE timestamp < ?1",
                rusqlite::params![cutoff],
            )
            .unwrap_or(0);
        if pruned > 0 {
            info!(pruned, "Pruned expired model_throughput rows on open");
        }
        let outcome_cutoff = (Utc::now() - Duration::days(OUTCOME_RETENTION_DAYS)).to_rfc3339();
        let _ = conn.execute(
            "DELETE FROM request_outcomes WHERE timestamp < ?1",
            rusqlite::params![outcome_cutoff],
        );

        info!(path = %path.display(), "Token usage database opened");
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn record(
        &self,
        model: &str,
        endpoint: &str,
        prompt_tokens: u32,
        completion_tokens: u32,
        total_tokens: u32,
        request_id: Option<&str>,
    ) -> Result<(), RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let timestamp = Utc::now().to_rfc3339();

        conn.execute(
            "INSERT INTO token_usage (timestamp, model, endpoint, prompt_tokens, completion_tokens, total_tokens, request_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![timestamp, model, endpoint, prompt_tokens, completion_tokens, total_tokens, request_id],
        )
        .map_err(|e| RuntimeError::InternalError(format!("Failed to record token usage: {e}")))?;

        Ok(())
    }

    /// Record a per-request generation-throughput sample into the dedicated
    /// `model_throughput` table. `elapsed_secs` is wall-clock time for the
    /// backend call. Trivially small requests are ignored (they don't yield a
    /// meaningful tok/s). Errors are swallowed by callers — a missing sample
    /// must never fail a completion.
    pub fn record_throughput(
        &self,
        model: &str,
        endpoint: &str,
        prompt_tokens: u32,
        completion_tokens: u32,
        elapsed_secs: f64,
    ) -> Result<(), RuntimeError> {
        if completion_tokens < THROUGHPUT_MIN_COMPLETION_TOKENS
            || elapsed_secs < THROUGHPUT_MIN_ELAPSED_SECS
            || !elapsed_secs.is_finite()
        {
            return Ok(());
        }
        let tps = completion_tokens as f64 / elapsed_secs;
        if !tps.is_finite() || tps <= 0.0 {
            return Ok(());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let now = Utc::now();
        conn.execute(
            "INSERT INTO model_throughput
                (timestamp, model, endpoint, prompt_tokens, completion_tokens, elapsed_ms, tokens_per_second)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                now.to_rfc3339(),
                model,
                endpoint,
                prompt_tokens,
                completion_tokens,
                (elapsed_secs * 1000.0).round() as i64,
                tps,
            ],
        )
        .map_err(|e| {
            RuntimeError::InternalError(format!("Failed to record throughput sample: {e}"))
        })?;

        // Opportunistic prune (~1 in 64 inserts) to bound table growth
        // between restarts without paying the DELETE cost every request.
        if conn.last_insert_rowid() % 64 == 0 {
            let cutoff = (now - Duration::days(THROUGHPUT_RETENTION_DAYS)).to_rfc3339();
            let _ = conn.execute(
                "DELETE FROM model_throughput WHERE timestamp < ?1",
                rusqlite::params![cutoff],
            );
        }

        Ok(())
    }

    /// Median tokens/second per model for the dropdown label. Uses the recent
    /// window when it has enough samples, otherwise the full retention window.
    pub fn throughput_by_model(&self) -> Result<HashMap<String, ThroughputStat>, RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let full_cutoff = (Utc::now() - Duration::days(THROUGHPUT_RETENTION_DAYS)).to_rfc3339();
        let recent_cutoff = (Utc::now() - Duration::days(THROUGHPUT_RECENT_DAYS)).to_rfc3339();

        let mut stmt = conn
            .prepare(
                "SELECT model, timestamp, tokens_per_second
                 FROM model_throughput
                 WHERE timestamp >= ?1",
            )
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to prepare throughput query: {e}"))
            })?;

        let mut recent: HashMap<String, Vec<f64>> = HashMap::new();
        let mut full: HashMap<String, Vec<f64>> = HashMap::new();
        let rows = stmt
            .query_map(rusqlite::params![full_cutoff], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| RuntimeError::InternalError(format!("Failed to query throughput: {e}")))?;
        for row in rows {
            let (model, ts, tps) =
                row.map_err(|e| RuntimeError::InternalError(format!("throughput row: {e}")))?;
            if ts >= recent_cutoff {
                recent.entry(model.clone()).or_default().push(tps);
            }
            full.entry(model).or_default().push(tps);
        }

        let mut out = HashMap::new();
        for (model, mut full_vals) in full {
            let recent_vals = recent.remove(&model);
            let (mut vals, window_days) = match recent_vals {
                Some(mut r) if r.len() >= THROUGHPUT_MIN_RECENT_SAMPLES => {
                    let n = std::mem::take(&mut r);
                    (n, THROUGHPUT_RECENT_DAYS)
                }
                _ => (std::mem::take(&mut full_vals), THROUGHPUT_RETENTION_DAYS),
            };
            let samples = vals.len();
            if samples == 0 {
                continue;
            }
            out.insert(
                model.clone(),
                ThroughputStat {
                    model,
                    tokens_per_sec: median(&mut vals),
                    samples,
                    window_days,
                },
            );
        }
        Ok(out)
    }

    /// Per-day median throughput for one model over the last `days` days,
    /// oldest first. Days with no samples are omitted.
    pub fn throughput_trend(
        &self,
        model: &str,
        days: i64,
    ) -> Result<Vec<ThroughputTrendPoint>, RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let cutoff = (Utc::now() - Duration::days(days.max(1))).to_rfc3339();
        let mut stmt = conn
            .prepare(
                "SELECT substr(timestamp, 1, 10) AS day, tokens_per_second
                 FROM model_throughput
                 WHERE model = ?1 AND timestamp >= ?2
                 ORDER BY day ASC",
            )
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to prepare trend query: {e}"))
            })?;

        let rows = stmt
            .query_map(rusqlite::params![model, cutoff], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
            })
            .map_err(|e| RuntimeError::InternalError(format!("Failed to query trend: {e}")))?;

        // Rows arrive day-ordered; group consecutively.
        let mut points: Vec<ThroughputTrendPoint> = Vec::new();
        let mut cur_day: Option<String> = None;
        let mut bucket: Vec<f64> = Vec::new();
        for row in rows {
            let (day, tps) =
                row.map_err(|e| RuntimeError::InternalError(format!("trend row: {e}")))?;
            match &cur_day {
                Some(d) if d == &day => bucket.push(tps),
                _ => {
                    if let Some(d) = cur_day.take() {
                        points.push(ThroughputTrendPoint {
                            date: d,
                            tokens_per_sec: median(&mut bucket),
                            samples: bucket.len(),
                        });
                    }
                    cur_day = Some(day);
                    bucket = vec![tps];
                }
            }
        }
        if let Some(d) = cur_day {
            points.push(ThroughputTrendPoint {
                date: d,
                tokens_per_sec: median(&mut bucket),
                samples: bucket.len(),
            });
        }
        Ok(points)
    }

    /// Record the HTTP outcome of one inference-endpoint request. `latency_ms`
    /// is total time for non-streaming responses and time-to-headers for SSE.
    /// Errors are swallowed by callers — metrics must never fail a request.
    pub fn record_outcome(
        &self,
        endpoint: &str,
        status: u16,
        latency_ms: u64,
    ) -> Result<(), RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;
        let now = Utc::now();
        conn.execute(
            "INSERT INTO request_outcomes (timestamp, endpoint, status, latency_ms)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![now.to_rfc3339(), endpoint, status, latency_ms as i64],
        )
        .map_err(|e| RuntimeError::InternalError(format!("Failed to record outcome: {e}")))?;
        if conn.last_insert_rowid() % 256 == 0 {
            let cutoff = (now - Duration::days(OUTCOME_RETENTION_DAYS)).to_rfc3339();
            let _ = conn.execute(
                "DELETE FROM request_outcomes WHERE timestamp < ?1",
                rusqlite::params![cutoff],
            );
        }
        Ok(())
    }

    /// Time series over the last `window_secs`, grouped into `bucket_secs`
    /// buckets (oldest first, zero-filled). `model` filters tokens and
    /// throughput; HTTP outcomes carry no model and are always global.
    pub fn metrics_series(
        &self,
        window_secs: i64,
        bucket_secs: i64,
        model: Option<&str>,
    ) -> Result<Vec<SeriesPoint>, RuntimeError> {
        let window_secs = window_secs.max(60);
        let bucket_secs = bucket_secs.clamp(10, window_secs);
        let now = Utc::now();
        let start = ((now.timestamp() - window_secs) / bucket_secs) * bucket_secs;
        let end = (now.timestamp() / bucket_secs) * bucket_secs;
        let cutoff = chrono::DateTime::from_timestamp(start, 0)
            .unwrap_or(now)
            .to_rfc3339();

        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;
        let err = |what: &str, e: rusqlite::Error| {
            RuntimeError::InternalError(format!("metrics series ({what}): {e}"))
        };

        let mut points: std::collections::BTreeMap<i64, SeriesPoint> =
            std::collections::BTreeMap::new();
        let mut t = start;
        while t <= end {
            points.insert(
                t,
                SeriesPoint {
                    t,
                    requests: 0,
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    tokens_per_sec: None,
                    tps_samples: 0,
                    http_requests: 0,
                    errors: 0,
                },
            );
            t += bucket_secs;
        }

        // Tokens / request counts.
        let mut stmt = conn
            .prepare(
                "SELECT CAST(strftime('%s', timestamp) AS INTEGER) / ?1 * ?1 AS b,
                        COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0)
                 FROM token_usage
                 WHERE timestamp >= ?2 AND (?3 IS NULL OR model = ?3)
                 GROUP BY b",
            )
            .map_err(|e| err("tokens prepare", e))?;
        let rows = stmt
            .query_map(rusqlite::params![bucket_secs, cutoff, model], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| err("tokens query", e))?;
        for row in rows {
            let (b, n, p, c) = row.map_err(|e| err("tokens row", e))?;
            if let Some(pt) = points.get_mut(&b) {
                pt.requests = n;
                pt.prompt_tokens = p;
                pt.completion_tokens = c;
            }
        }
        drop(stmt);

        // Throughput samples → per-bucket median.
        let mut stmt = conn
            .prepare(
                "SELECT CAST(strftime('%s', timestamp) AS INTEGER) / ?1 * ?1 AS b, tokens_per_second
                 FROM model_throughput
                 WHERE timestamp >= ?2 AND (?3 IS NULL OR model = ?3)",
            )
            .map_err(|e| err("tps prepare", e))?;
        let rows = stmt
            .query_map(rusqlite::params![bucket_secs, cutoff, model], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| err("tps query", e))?;
        let mut tps: std::collections::HashMap<i64, Vec<f64>> = std::collections::HashMap::new();
        for row in rows {
            let (b, v) = row.map_err(|e| err("tps row", e))?;
            tps.entry(b).or_default().push(v);
        }
        drop(stmt);
        for (b, mut vals) in tps {
            if let Some(pt) = points.get_mut(&b) {
                pt.tps_samples = vals.len() as i64;
                pt.tokens_per_sec = Some(median(&mut vals));
            }
        }

        // HTTP outcomes (global).
        let mut stmt = conn
            .prepare(
                "SELECT CAST(strftime('%s', timestamp) AS INTEGER) / ?1 * ?1 AS b,
                        COUNT(*), COALESCE(SUM(status >= 400), 0)
                 FROM request_outcomes
                 WHERE timestamp >= ?2
                 GROUP BY b",
            )
            .map_err(|e| err("outcomes prepare", e))?;
        let rows = stmt
            .query_map(rusqlite::params![bucket_secs, cutoff], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })
            .map_err(|e| err("outcomes query", e))?;
        for row in rows {
            let (b, n, e) = row.map_err(|e| err("outcomes row", e))?;
            if let Some(pt) = points.get_mut(&b) {
                pt.http_requests = n;
                pt.errors = e;
            }
        }

        Ok(points.into_values().collect())
    }

    /// Rollup over the last `window_secs`: totals, error rate, latency
    /// percentiles and a per-model breakdown (busiest model first).
    pub fn metrics_summary(&self, window_secs: i64) -> Result<MetricsSummary, RuntimeError> {
        let window_secs = window_secs.max(60);
        let cutoff = (Utc::now() - Duration::seconds(window_secs)).to_rfc3339();
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;
        let err = |what: &str, e: rusqlite::Error| {
            RuntimeError::InternalError(format!("metrics summary ({what}): {e}"))
        };

        let mut per_model: Vec<ModelMetricsSummary> = Vec::new();
        let mut all_tps: Vec<f64> = Vec::new();
        {
            let mut stmt = conn
                .prepare(
                    "SELECT model, COUNT(*), COALESCE(SUM(prompt_tokens), 0),
                            COALESCE(SUM(completion_tokens), 0)
                     FROM token_usage WHERE timestamp >= ?1
                     GROUP BY model ORDER BY COUNT(*) DESC, model ASC",
                )
                .map_err(|e| err("models prepare", e))?;
            let rows = stmt
                .query_map(rusqlite::params![cutoff], |r| {
                    Ok(ModelMetricsSummary {
                        model: r.get(0)?,
                        requests: r.get(1)?,
                        prompt_tokens: r.get(2)?,
                        completion_tokens: r.get(3)?,
                        tokens_per_sec: None,
                        tps_samples: 0,
                    })
                })
                .map_err(|e| err("models query", e))?;
            for row in rows {
                per_model.push(row.map_err(|e| err("models row", e))?);
            }
        }
        {
            let mut stmt = conn
                .prepare(
                    "SELECT model, tokens_per_second FROM model_throughput WHERE timestamp >= ?1",
                )
                .map_err(|e| err("tps prepare", e))?;
            let rows = stmt
                .query_map(rusqlite::params![cutoff], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
                })
                .map_err(|e| err("tps query", e))?;
            let mut by_model: HashMap<String, Vec<f64>> = HashMap::new();
            for row in rows {
                let (m, v) = row.map_err(|e| err("tps row", e))?;
                by_model.entry(m).or_default().push(v);
                all_tps.push(v);
            }
            for (m, mut vals) in by_model {
                let stat = (vals.len() as i64, median(&mut vals));
                match per_model.iter_mut().find(|x| x.model == m) {
                    Some(x) => {
                        x.tps_samples = stat.0;
                        x.tokens_per_sec = Some(stat.1);
                    }
                    None => per_model.push(ModelMetricsSummary {
                        model: m,
                        requests: 0,
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        tokens_per_sec: Some(stat.1),
                        tps_samples: stat.0,
                    }),
                }
            }
        }

        let mut latencies: Vec<f64> = Vec::new();
        let mut http_requests = 0i64;
        let mut errors = 0i64;
        {
            let mut stmt = conn
                .prepare("SELECT status, latency_ms FROM request_outcomes WHERE timestamp >= ?1")
                .map_err(|e| err("outcomes prepare", e))?;
            let rows = stmt
                .query_map(rusqlite::params![cutoff], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
                })
                .map_err(|e| err("outcomes query", e))?;
            for row in rows {
                let (status, ms) = row.map_err(|e| err("outcomes row", e))?;
                http_requests += 1;
                if status >= 400 {
                    errors += 1;
                }
                latencies.push(ms as f64);
            }
        }

        Ok(MetricsSummary {
            window_secs,
            requests: per_model.iter().map(|m| m.requests).sum(),
            prompt_tokens: per_model.iter().map(|m| m.prompt_tokens).sum(),
            completion_tokens: per_model.iter().map(|m| m.completion_tokens).sum(),
            tps_samples: all_tps.len() as i64,
            tokens_per_sec: (!all_tps.is_empty()).then(|| median(&mut all_tps)),
            http_requests,
            errors,
            error_rate: if http_requests > 0 {
                errors as f64 / http_requests as f64
            } else {
                0.0
            },
            latency_ms_p50: percentile(&mut latencies, 50.0),
            latency_ms_p95: percentile(&mut latencies, 95.0),
            per_model,
        })
    }

    pub fn get_usage_stats(&self) -> Result<UsageStats, RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        // Total stats
        let (total_requests, total_prompt, total_completion, total_total): (i64, i64, i64, i64) =
            conn.query_row(
                "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(total_tokens), 0) FROM token_usage",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .map_err(|e| RuntimeError::InternalError(format!("Failed to query usage stats: {e}")))?;

        // Per-model stats
        let mut stmt = conn
            .prepare(
                "SELECT model,
                        COUNT(*) as total_requests,
                        COALESCE(SUM(prompt_tokens), 0) as total_prompt,
                        COALESCE(SUM(completion_tokens), 0) as total_completion,
                        COALESCE(SUM(total_tokens), 0) as total_total,
                        MIN(timestamp) as first_req,
                        MAX(timestamp) as last_req
                 FROM token_usage
                 GROUP BY model
                 ORDER BY total_total DESC",
            )
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to prepare model stats query: {e}"))
            })?;

        let per_model = stmt
            .query_map([], |row| {
                Ok(ModelUsageSummary {
                    model: row.get(0)?,
                    total_requests: row.get(1)?,
                    total_prompt_tokens: row.get(2)?,
                    total_completion_tokens: row.get(3)?,
                    total_tokens: row.get(4)?,
                    first_request: row.get(5)?,
                    last_request: row.get(6)?,
                })
            })
            .map_err(|e| RuntimeError::InternalError(format!("Failed to query model stats: {e}")))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to collect model stats: {e}"))
            })?;

        Ok(UsageStats {
            total_requests,
            total_prompt_tokens: total_prompt,
            total_completion_tokens: total_completion,
            total_tokens: total_total,
            per_model,
        })
    }

    pub fn get_model_usage(&self, model: &str) -> Result<Option<ModelUsageSummary>, RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let mut stmt = conn
            .prepare(
                "SELECT model,
                        COUNT(*) as total_requests,
                        COALESCE(SUM(prompt_tokens), 0) as total_prompt,
                        COALESCE(SUM(completion_tokens), 0) as total_completion,
                        COALESCE(SUM(total_tokens), 0) as total_total,
                        MIN(timestamp) as first_req,
                        MAX(timestamp) as last_req
                 FROM token_usage
                 WHERE model = ?1
                 GROUP BY model",
            )
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to prepare model usage query: {e}"))
            })?;

        let result = stmt
            .query_row(rusqlite::params![model], |row| {
                Ok(ModelUsageSummary {
                    model: row.get(0)?,
                    total_requests: row.get(1)?,
                    total_prompt_tokens: row.get(2)?,
                    total_completion_tokens: row.get(3)?,
                    total_tokens: row.get(4)?,
                    first_request: row.get(5)?,
                    last_request: row.get(6)?,
                })
            })
            .optional()
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to query model usage: {e}"))
            })?;

        Ok(result)
    }

    pub fn get_recent_records(&self, limit: u32) -> Result<Vec<TokenUsageRecord>, RuntimeError> {
        let conn = self
            .conn
            .lock()
            .map_err(|e| RuntimeError::InternalError(format!("Database lock poisoned: {e}")))?;

        let mut stmt = conn
            .prepare(
                "SELECT id, timestamp, model, endpoint, prompt_tokens, completion_tokens, total_tokens, request_id
                 FROM token_usage
                 ORDER BY id DESC
                 LIMIT ?1",
            )
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to prepare recent records query: {e}"))
            })?;

        let records = stmt
            .query_map(rusqlite::params![limit], |row| {
                Ok(TokenUsageRecord {
                    id: row.get(0)?,
                    timestamp: row.get(1)?,
                    model: row.get(2)?,
                    endpoint: row.get(3)?,
                    prompt_tokens: row.get(4)?,
                    completion_tokens: row.get(5)?,
                    total_tokens: row.get(6)?,
                    request_id: row.get(7)?,
                })
            })
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to query recent records: {e}"))
            })?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                RuntimeError::InternalError(format!("Failed to collect recent records: {e}"))
            })?;

        Ok(records)
    }
}

#[cfg(test)]
mod throughput_tests {
    use super::*;
    use rusqlite::params;

    fn db() -> (TokenDb, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = TokenDb::open(&dir.path().join("throughput.db")).unwrap();
        (db, dir)
    }

    /// Insert a throughput row at an explicit timestamp (bypasses the
    /// live-clock insert in `record_throughput`).
    fn insert_at(db: &TokenDb, model: &str, ts: &str, tps: f64) {
        let conn = db.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO model_throughput
                (timestamp, model, endpoint, prompt_tokens, completion_tokens, elapsed_ms, tokens_per_second)
             VALUES (?1, ?2, '/v1/chat/completions', 10, 100, 1000, ?3)",
            params![ts, model, tps],
        )
        .unwrap();
    }

    #[test]
    fn ignores_trivial_requests() {
        let (db, _guard) = db();
        db.record_throughput("m", "/v1/chat/completions", 10, 5, 1.0)
            .unwrap();
        db.record_throughput("m", "/v1/chat/completions", 10, 100, 0.001)
            .unwrap();
        assert!(db.throughput_by_model().unwrap().is_empty());
    }

    #[test]
    fn records_and_computes_tps() {
        let (db, _guard) = db();
        // 100 tokens in 2s => 50 tok/s
        db.record_throughput("m", "/v1/chat/completions", 10, 100, 2.0)
            .unwrap();
        let stat = &db.throughput_by_model().unwrap()["m"];
        assert!((stat.tokens_per_sec - 50.0).abs() < 0.001);
        assert_eq!(stat.samples, 1);
    }

    #[test]
    fn recent_window_median_wins_when_enough_samples() {
        let (db, _guard) = db();
        let now = Utc::now();
        // 3 recent samples (median 20) + old samples (would pull toward 100)
        for tps in [10.0, 20.0, 30.0] {
            insert_at(&db, "m", &now.to_rfc3339(), tps);
        }
        for _ in 0..10 {
            let old = (now - Duration::days(30)).to_rfc3339();
            insert_at(&db, "m", &old, 100.0);
        }
        let stat = &db.throughput_by_model().unwrap()["m"];
        assert_eq!(stat.window_days, THROUGHPUT_RECENT_DAYS);
        assert!((stat.tokens_per_sec - 20.0).abs() < 0.001);
    }

    #[test]
    fn falls_back_to_full_history_when_recent_sparse() {
        let (db, _guard) = db();
        let now = Utc::now();
        insert_at(&db, "m", &now.to_rfc3339(), 20.0); // 1 recent < min
        for _ in 0..5 {
            insert_at(&db, "m", &(now - Duration::days(30)).to_rfc3339(), 100.0);
        }
        let stat = &db.throughput_by_model().unwrap()["m"];
        assert_eq!(stat.window_days, THROUGHPUT_RETENTION_DAYS);
        assert!((stat.tokens_per_sec - 100.0).abs() < 0.001);
    }

    #[test]
    fn trend_buckets_by_day() {
        let (db, _guard) = db();
        insert_at(&db, "m", "2026-01-01T01:00:00+00:00", 10.0);
        insert_at(&db, "m", "2026-01-01T05:00:00+00:00", 30.0);
        insert_at(&db, "m", "2026-01-02T05:00:00+00:00", 40.0);
        insert_at(&db, "other", "2026-01-01T05:00:00+00:00", 999.0);
        let trend = db.throughput_trend("m", 100_000).unwrap();
        assert_eq!(trend.len(), 2);
        assert_eq!(trend[0].date, "2026-01-01");
        assert!((trend[0].tokens_per_sec - 20.0).abs() < 0.001);
        assert_eq!(trend[0].samples, 2);
        assert_eq!(trend[1].date, "2026-01-02");
    }

    #[test]
    fn prunes_rows_past_retention_on_open() {
        let f = tempfile::NamedTempFile::new().unwrap();
        {
            let db = TokenDb::open(f.path()).unwrap();
            let ancient = (Utc::now() - Duration::days(THROUGHPUT_RETENTION_DAYS + 5)).to_rfc3339();
            insert_at(&db, "m", &ancient, 42.0);
            insert_at(&db, "m", &Utc::now().to_rfc3339(), 42.0);
        }
        let db = TokenDb::open(f.path()).unwrap();
        let conn = db.conn.lock().unwrap();
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM model_throughput", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
    }
}

#[cfg(test)]
mod metrics_series_tests {
    use super::*;
    use rusqlite::params;

    fn db() -> (TokenDb, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = TokenDb::open(&dir.path().join("series.db")).unwrap();
        (db, dir)
    }

    fn usage_at(db: &TokenDb, model: &str, ts: chrono::DateTime<Utc>, p: i64, c: i64) {
        let conn = db.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO token_usage (timestamp, model, endpoint, prompt_tokens, completion_tokens, total_tokens)
             VALUES (?1, ?2, '/v1/chat/completions', ?3, ?4, ?5)",
            params![ts.to_rfc3339(), model, p, c, p + c],
        )
        .unwrap();
    }

    fn tps_at(db: &TokenDb, model: &str, ts: chrono::DateTime<Utc>, tps: f64) {
        let conn = db.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO model_throughput
                (timestamp, model, endpoint, prompt_tokens, completion_tokens, elapsed_ms, tokens_per_second)
             VALUES (?1, ?2, '/v1/chat/completions', 1, 100, 1000, ?3)",
            params![ts.to_rfc3339(), model, tps],
        )
        .unwrap();
    }

    fn outcome_at(db: &TokenDb, ts: chrono::DateTime<Utc>, status: i64, ms: i64) {
        let conn = db.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO request_outcomes (timestamp, endpoint, status, latency_ms)
             VALUES (?1, '/v1/chat/completions', ?2, ?3)",
            params![ts.to_rfc3339(), status, ms],
        )
        .unwrap();
    }

    #[test]
    fn series_is_zero_filled_and_ordered() {
        let (db, _g) = db();
        let pts = db.metrics_series(3600, 600, None).unwrap();
        assert!(pts.len() >= 6 && pts.len() <= 8, "got {}", pts.len());
        assert!(pts.windows(2).all(|w| w[1].t - w[0].t == 600));
        assert!(
            pts.iter()
                .all(|p| p.requests == 0 && p.tokens_per_sec.is_none())
        );
    }

    #[test]
    fn series_buckets_tokens_tps_and_errors() {
        let (db, _g) = db();
        let now = Utc::now();
        let recent = now - Duration::seconds(5);
        usage_at(&db, "a", recent, 10, 100);
        usage_at(&db, "a", recent, 20, 200);
        usage_at(&db, "b", recent, 1, 1);
        tps_at(&db, "a", recent, 10.0);
        tps_at(&db, "a", recent, 30.0);
        outcome_at(&db, recent, 200, 100);
        outcome_at(&db, recent, 502, 300);
        // Older than the window: must not appear.
        usage_at(&db, "a", now - Duration::hours(5), 999, 999);

        let pts = db.metrics_series(3600, 600, Some("a")).unwrap();
        let sum = |f: fn(&SeriesPoint) -> i64| pts.iter().map(f).sum::<i64>();
        assert_eq!(sum(|p| p.requests), 2);
        assert_eq!(sum(|p| p.prompt_tokens), 30);
        assert_eq!(sum(|p| p.completion_tokens), 300);
        assert_eq!(sum(|p| p.http_requests), 2);
        assert_eq!(sum(|p| p.errors), 1);
        let tps: Vec<f64> = pts.iter().filter_map(|p| p.tokens_per_sec).collect();
        assert_eq!(tps.len(), 1);
        assert!((tps[0] - 20.0).abs() < 1e-9);

        // No model filter includes model "b" too.
        let all = db.metrics_series(3600, 600, None).unwrap();
        assert_eq!(all.iter().map(|p| p.requests).sum::<i64>(), 3);
    }

    #[test]
    fn summary_rolls_up_models_errors_and_latency() {
        let (db, _g) = db();
        let now = Utc::now() - Duration::seconds(5);
        usage_at(&db, "a", now, 10, 100);
        usage_at(&db, "a", now, 10, 100);
        usage_at(&db, "b", now, 5, 50);
        // Skewed sample counts: the overall median is over samples, not models.
        for (model, tps) in [("a", 40.0), ("a", 40.0), ("b", 10.0)] {
            tps_at(&db, model, now, tps);
        }
        for (status, ms) in [(200, 100), (200, 200), (200, 300), (500, 400)] {
            outcome_at(&db, now, status, ms);
        }
        let s = db.metrics_summary(3600).unwrap();
        assert_eq!(s.requests, 3);
        assert_eq!(s.completion_tokens, 250);
        assert_eq!(s.http_requests, 4);
        assert_eq!(s.errors, 1);
        assert!((s.error_rate - 0.25).abs() < 1e-9);
        assert_eq!(s.latency_ms_p50, Some(200.0));
        assert_eq!(s.latency_ms_p95, Some(400.0));
        assert_eq!(s.per_model[0].model, "a");
        assert_eq!(s.per_model[0].tokens_per_sec, Some(40.0));
        assert_eq!(s.per_model[1].tokens_per_sec, Some(10.0));
        assert_eq!((s.tokens_per_sec, s.tps_samples), (Some(40.0), 3));
    }

    #[test]
    fn record_outcome_round_trips() {
        let (db, _g) = db();
        db.record_outcome("/v1/chat/completions", 404, 12).unwrap();
        let s = db.metrics_summary(3600).unwrap();
        assert_eq!((s.http_requests, s.errors), (1, 1));
    }

    #[test]
    fn percentile_nearest_rank() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentile(&mut v, 50.0), Some(2.0));
        assert_eq!(percentile(&mut v, 95.0), Some(4.0));
        assert_eq!(percentile(&mut [], 50.0), None);
    }
}
