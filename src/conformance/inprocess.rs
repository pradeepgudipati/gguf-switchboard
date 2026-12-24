//! In-process HTTP runner for conformance suites that must exercise the real
//! `/v1/chat/completions` and `/v1/messages` handlers without opening a TCP
//! port or going through the network.

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use axum::routing::post;
use tower::ServiceExt;

use crate::state::AppState;

#[derive(Debug, Clone)]
pub struct InProcessResponse {
    pub status: StatusCode,
    pub content_type: String,
    pub body: String,
}

impl InProcessResponse {
    pub fn is_success(&self) -> bool {
        self.status.is_success()
    }

    pub fn json(&self) -> Result<serde_json::Value, String> {
        serde_json::from_str(&self.body)
            .map_err(|e| format!("invalid JSON response: {e}; body: {}", self.snippet()))
    }

    pub fn snippet(&self) -> String {
        const LIMIT: usize = 300;
        if self.body.chars().count() <= LIMIT {
            self.body.clone()
        } else {
            let mut snippet: String = self.body.chars().take(LIMIT).collect();
            snippet.push('…');
            snippet
        }
    }
}

fn inprocess_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route(
            "/v1/chat/completions",
            post(crate::api::chat::chat_completions),
        )
        .route("/v1/messages", post(crate::api::anthropic::messages))
        .with_state(state)
}

/// POST a JSON body to a real Switchboard handler in-process and collect the
/// full response (including the complete SSE body for streaming requests).
pub async fn post_in_process(
    state: &Arc<AppState>,
    path: &str,
    body: &serde_json::Value,
) -> Result<InProcessResponse, String> {
    let payload = serde_json::to_vec(body).map_err(|e| format!("serialize request: {e}"))?;
    let request = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload))
        .map_err(|e| format!("build request: {e}"))?;
    let response = inprocess_router(Arc::clone(state))
        .oneshot(request)
        .await
        .map_err(|e| format!("in-process request failed: {e}"))?;
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .map_err(|e| format!("read response body: {e}"))?;
    Ok(InProcessResponse {
        status,
        content_type,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    })
}
