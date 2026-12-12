use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Backend error: {0}")]
    BackendError(String),

    #[error("Backend not healthy: {0}")]
    _BackendNotHealthy(String),

    #[error("Model loading failed: {0}")]
    ModelLoadingFailed(String),

    #[error("Model loading timeout: {0}")]
    ModelLoadingTimeout(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Proxy error: {0}")]
    ProxyError(String),

    #[error("Serialization error: {0}")]
    SerializationError(String),

    #[error("Internal error: {0}")]
    InternalError(String),

    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Model busy: {0}")]
    ModelBusy(String),

    /// The prompt (or prompt + requested output) cannot fit the resident
    /// model's KV slot. Surfaced with the OpenAI `context_length_exceeded` code.
    #[error("{0}")]
    ContextLengthExceeded(String),

    #[error("Embedding queue timed out; retry later")]
    EmbeddingQueueTimeout { retry_after_secs: u64 },

    #[error("Authentication required")]
    _Unauthorized,

    #[error("Rate limit exceeded")]
    _RateLimitExceeded,

    #[error("Service unavailable: {0}")]
    _ServiceUnavailable(String),
}

#[derive(Serialize)]
struct OpenAIErrorResponse {
    error: OpenAIError,
}

#[derive(Serialize)]
struct OpenAIError {
    message: String,
    #[serde(rename = "type")]
    error_type: String,
    param: Option<String>,
    code: Option<String>,
}

impl IntoResponse for RuntimeError {
    fn into_response(self) -> Response {
        let retry_after = match &self {
            RuntimeError::EmbeddingQueueTimeout { retry_after_secs } => {
                Some(retry_after_secs.to_string())
            }
            _ => None,
        };
        let (status, error_type, code) = match &self {
            RuntimeError::ModelNotFound(_) => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_found",
            ),
            RuntimeError::BackendError(_) => {
                (StatusCode::BAD_GATEWAY, "server_error", "backend_error")
            }
            RuntimeError::_BackendNotHealthy(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "backend_not_healthy",
            ),
            RuntimeError::ModelLoadingFailed(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "model_loading_failed",
            ),
            RuntimeError::ModelLoadingTimeout(_) => (
                StatusCode::GATEWAY_TIMEOUT,
                "server_error",
                "model_loading_timeout",
            ),
            RuntimeError::ConfigError(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "config_error",
            ),
            RuntimeError::ProxyError(_) => (StatusCode::BAD_GATEWAY, "server_error", "proxy_error"),
            RuntimeError::SerializationError(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "serialization_error",
            ),
            RuntimeError::InternalError(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "internal_error",
            ),
            RuntimeError::InvalidRequest(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
            ),
            RuntimeError::ModelBusy(_) => {
                (StatusCode::CONFLICT, "invalid_request_error", "model_busy")
            }
            RuntimeError::ContextLengthExceeded(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
            ),
            RuntimeError::EmbeddingQueueTimeout { .. } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "embedding_queue_timeout",
            ),
            RuntimeError::_Unauthorized => (
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "unauthorized",
            ),
            RuntimeError::_RateLimitExceeded => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "rate_limit_exceeded",
            ),
            RuntimeError::_ServiceUnavailable(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "service_unavailable",
            ),
        };

        let message = self.to_string();
        // Failure log: runs inside the handler's `#[instrument]` span, so the
        // model/stream fields are attached automatically. The access-log line
        // in `logging::request_logger` carries the request_id + latency.
        if status.is_server_error() {
            tracing::error!(
                status = status.as_u16(),
                error_type = error_type,
                code = code,
                error = %message,
                "api request failed"
            );
        } else if status.is_client_error() {
            tracing::warn!(
                status = status.as_u16(),
                error_type = error_type,
                code = code,
                error = %message,
                "api request rejected"
            );
        }

        let body = OpenAIErrorResponse {
            error: OpenAIError {
                message,
                error_type: error_type.to_string(),
                param: None,
                code: Some(code.to_string()),
            },
        };

        let mut response = (status, axum::Json(body)).into_response();
        if let Some(value) = retry_after
            && let Ok(value) = value.parse()
        {
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, value);
        }
        response
    }
}

impl From<reqwest::Error> for RuntimeError {
    fn from(err: reqwest::Error) -> Self {
        RuntimeError::ProxyError(err.to_string())
    }
}

impl From<serde_json::Error> for RuntimeError {
    fn from(err: serde_json::Error) -> Self {
        RuntimeError::SerializationError(err.to_string())
    }
}

impl From<std::io::Error> for RuntimeError {
    fn from(err: std::io::Error) -> Self {
        RuntimeError::InternalError(err.to_string())
    }
}

impl From<toml::de::Error> for RuntimeError {
    fn from(err: toml::de::Error) -> Self {
        RuntimeError::ConfigError(err.to_string())
    }
}
