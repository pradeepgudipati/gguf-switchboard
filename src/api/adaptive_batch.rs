//! Runtime adaptive-batch feedback middleware.
//!
//! Listens to inference endpoint responses. When a request fails because the
//! backend's configured batch/micro-batch window is too small (for example
//! llama.cpp's "input is too large to process. increase the physical batch
//! size" or an embedding preflight rejection), it estimates the payload's
//! token demand, raises the model's batch limit, unloads the stale process, and
//! persists the new value so the next request starts with the larger flags.
//!
//! This complements the pull/register-time adaptive probe: the probe sets a
//! hardware-appropriate starting point, and this listener handles workloads
//! that turn out larger than the probe anticipated without requiring a manual
//! restart or `models.toml` edit.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use serde_json::Value;

use crate::api::usage_metrics::TRACKED_PATHS;
use crate::state::AppState;

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Observe inference requests and adapt batch limits on batch-related failures.
pub async fn adapt_on_failure(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let tracked =
        req.method() == axum::http::Method::POST && TRACKED_PATHS.contains(&req.uri().path());
    if !tracked {
        return next.run(req).await;
    }

    let (parts, body) = req.into_parts();
    let Ok(bytes) = to_bytes(body, MAX_REQUEST_BYTES).await else {
        return Response::builder()
            .status(StatusCode::PAYLOAD_TOO_LARGE)
            .body(Body::from("request body too large"))
            .unwrap_or_else(|_| Response::new(Body::empty()));
    };
    let parsed: Option<Value> = serde_json::from_slice(&bytes).ok();
    let model = parsed
        .as_ref()
        .and_then(|value| value.get("model"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let required_tokens = parsed.as_ref().map(estimate_required_tokens).unwrap_or(1);
    let req = Request::from_parts(parts, Body::from(bytes));
    let response = next.run(req).await;

    if !(response.status().is_client_error() || response.status().is_server_error()) {
        return response;
    }

    let (mut parts, body) = response.into_parts();
    let Ok(body_bytes) = to_bytes(body, MAX_ERROR_BODY_BYTES).await else {
        return Response::from_parts(parts, Body::empty());
    };
    let text = String::from_utf8_lossy(&body_bytes);
    if crate::batch::is_batch_size_failure(&text)
        && let Some(model_id) = model
        && let Some((_, new_limit)) = state
            .adapt_batch_from_failure(&model_id, required_tokens)
            .await
        && let Ok(value) = HeaderValue::from_str(&new_limit.to_string())
    {
        parts.headers.insert("x-ggs-batch-adapted", value);
    }
    Response::from_parts(parts, Body::from(body_bytes))
}

/// Rough token demand from all textual fields in a JSON request body. Over-
/// counting is safe: the scheduler rounds up to the next batch size / power of
/// two, and a second failure still doubles from there.
fn estimate_required_tokens(body: &Value) -> u32 {
    let mut text_bytes = 0usize;
    collect_text_bytes(body, &mut text_bytes);
    let tokens = text_bytes.div_ceil(4).saturating_add(64);
    u32::try_from(tokens).unwrap_or(u32::MAX)
}

fn collect_text_bytes(value: &Value, out: &mut usize) {
    match value {
        Value::String(text) => {
            if !text.starts_with("data:") {
                *out = out.saturating_add(text.len());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_text_bytes(item, out);
            }
        }
        Value::Object(map) => {
            for (key, value) in map {
                if matches!(key.as_str(), "model" | "images" | "files") {
                    continue;
                }
                collect_text_bytes(value, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn estimates_chat_payload_tokens() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "word ".repeat(3300)}],
        });
        let tokens = estimate_required_tokens(&body);
        assert!((3300..=5000).contains(&tokens), "{tokens}");
    }

    #[test]
    fn estimates_anthropic_system_and_messages() {
        let body = json!({
            "model": "m",
            "system": "word ".repeat(500),
            "messages": [{"role": "user", "content": "word ".repeat(1000)}],
        });
        let tokens = estimate_required_tokens(&body);
        assert!(tokens >= 1500, "{tokens}");
    }

    #[test]
    fn skips_model_and_inline_image_data() {
        let body = json!({
            "model": "a-very-long-model-name-that-does-not-add-tokens",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }]
        });
        let tokens = estimate_required_tokens(&body);
        assert!(tokens < 100, "{tokens}");
    }
}
