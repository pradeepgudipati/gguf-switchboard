use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use futures::{Stream, StreamExt};
use tracing::instrument;

use crate::errors::RuntimeError;
use crate::kind_guard::{CHAT_KINDS, require_kind};
use crate::metrics::{ACTIVE_REQUESTS, InferenceTimer, REQUEST_TOTAL, STREAMING_REQUESTS};
use crate::proxy::GuardedStream;
use crate::sanitize::sanitize_chat_request;
use crate::state::AppState;
use crate::types::anthropic::{
    MessagesRequest, MessagesResponse, StreamEvent, to_anthropic_response, to_openai_request,
};
use crate::types::anthropic_stream::AnthropicStreamEncoder;
use crate::types::chat::ChatCompletionChunk;

struct ActiveGuard;
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        ACTIVE_REQUESTS.dec();
    }
}

struct StreamingGuard;
impl Drop for StreamingGuard {
    fn drop(&mut self) {
        STREAMING_REQUESTS.dec();
    }
}

/// Anthropic Messages API endpoint.
#[utoipa::path(
    post,
    path = "/v1/messages",
    tag = "Anthropic",
    request_body(
        content = MessagesRequest,
        example = json!({
            "model": "claude-3-5-sonnet-20241022",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Hello, Claude!"}]
        })
    ),
    responses(
        (status = 200, description = "Anthropic message response", body = MessagesResponse),
        (status = 400, description = "Invalid request"),
        (status = 404, description = "Model not found"),
        (status = 502, description = "Backend error")
    )
)]
#[instrument(skip(state, request), fields(model = %request.model, stream = request.stream.unwrap_or(false)))]
pub async fn messages(
    State(state): State<Arc<AppState>>,
    Json(request): Json<MessagesRequest>,
) -> Response {
    match handle_messages(state, request).await {
        Ok(response) => response,
        Err(err) => anthropic_error_response(err),
    }
}

async fn handle_messages(
    state: Arc<AppState>,
    request: MessagesRequest,
) -> Result<Response, RuntimeError> {
    REQUEST_TOTAL.inc();
    ACTIVE_REQUESTS.inc();
    // Created immediately so early returns (`?`) below cannot leak the gauge.
    let active_guard = ActiveGuard;

    let model_id = request.model.clone();
    let stream = request.stream == Some(true);

    // Validate model exists and is a chat model
    let cfg = state
        .scheduler
        .model_config(&model_id)
        .ok_or_else(|| RuntimeError::ModelNotFound(model_id.clone()))?;
    require_kind(&model_id, &cfg, CHAT_KINDS, "/v1/messages")?;

    // Convert Anthropic request → OpenAI request and apply the same
    // sanitization + tool-capability gate as /v1/chat/completions.
    let mut openai_req = sanitize_chat_request(to_openai_request(&request));
    openai_req.stream = Some(stream);
    if let Some(err) = crate::api::chat::check_tool_capability_gate(
        &openai_req,
        state.scheduler.tool_capability(&model_id).await,
    ) {
        return Err(err);
    }

    let backend = state.scheduler.ensure_loaded(&model_id).await?;
    let mut request_guard = state.scheduler.track_request(&model_id);
    let loaded_cfg = state.scheduler.model_config(&model_id).unwrap_or(cfg);
    crate::kv_preflight::admit(
        &state.kv_preflight,
        &model_id,
        &loaded_cfg,
        &backend,
        &crate::kv_preflight::PromptInput::from_chat(&openai_req),
        &mut request_guard,
    )
    .await?;
    // Inference timer starts once the model is resident; load/switch time is
    // reported separately via gguf_switchboard_request_model_wait_seconds.
    let inference_timer = InferenceTimer::start();

    if stream {
        STREAMING_REQUESTS.inc();
        let streaming_guard = StreamingGuard;

        let openai_stream = backend.chat_stream(openai_req).await?;

        // Capture terminal usage chunks; the recorder guard writes them to
        // the token DB when the stream completes (or the client disconnects).
        let stream_usage = crate::stream_usage::StreamUsage::new();
        let usage_recorder = crate::stream_usage::StreamUsageRecorder::new(
            Arc::clone(&stream_usage),
            Arc::clone(&state.token_db),
            &model_id,
            "/v1/messages",
        );
        let openai_stream = openai_stream.map(move |chunk| {
            if let Ok(chunk) = &chunk
                && let Some(usage) = &chunk.usage
            {
                stream_usage.capture(usage);
            }
            chunk
        });
        let mapped = AnthropicSseStream::new(openai_stream, model_id.clone());

        let guarded = GuardedStream::new(
            mapped,
            vec![
                Box::new(request_guard),
                Box::new(active_guard),
                Box::new(streaming_guard),
                Box::new(inference_timer),
                Box::new(usage_recorder),
            ],
        );

        let body = Body::from_stream(guarded.map(|s: Result<String, _>| s.map(bytes::Bytes::from)));

        Ok(Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .header("x-accel-buffering", "no")
            .body(body)
            .unwrap())
    } else {
        let _guard = active_guard;
        let _request_guard = request_guard;
        let _inference_timer = inference_timer;

        let started = std::time::Instant::now();
        let openai_response = backend.chat(openai_req).await?;
        let elapsed = started.elapsed().as_secs_f64();
        let anthropic_response = to_anthropic_response(&model_id, &openai_response);

        // Record token usage
        let _ = state.token_db.record(
            &model_id,
            "/v1/messages",
            anthropic_response.usage.input_tokens,
            anthropic_response.usage.output_tokens,
            anthropic_response.usage.input_tokens + anthropic_response.usage.output_tokens,
            None,
        );
        let _ = state.token_db.record_throughput(
            &model_id,
            "/v1/messages",
            anthropic_response.usage.input_tokens,
            anthropic_response.usage.output_tokens,
            elapsed,
        );

        Ok(Json(anthropic_response).into_response())
    }
}

/// Anthropic-shaped error envelope for `/v1/messages` failures.
fn anthropic_error_response(err: RuntimeError) -> Response {
    let (status, error_type) = anthropic_error_status_and_type(&err);
    let message = err.to_string();
    if status.is_server_error() {
        tracing::error!(
            status = status.as_u16(),
            error_type,
            error = %message,
            "api request failed"
        );
    } else if status.is_client_error() {
        tracing::warn!(
            status = status.as_u16(),
            error_type,
            error = %message,
            "api request rejected"
        );
    }
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": error_type,
            "message": message,
        }
    });
    (status, Json(body)).into_response()
}

fn anthropic_error_status_and_type(err: &RuntimeError) -> (StatusCode, &'static str) {
    match err {
        RuntimeError::ModelNotFound(_) => (StatusCode::NOT_FOUND, "not_found_error"),
        RuntimeError::InvalidRequest(_) | RuntimeError::ContextLengthExceeded(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        RuntimeError::BackendError(_) | RuntimeError::ProxyError(_) => {
            (StatusCode::BAD_GATEWAY, "api_error")
        }
        RuntimeError::ModelBusy(_) => (StatusCode::CONFLICT, "overloaded_error"),
        RuntimeError::ModelLoadingTimeout(_) => (StatusCode::GATEWAY_TIMEOUT, "overloaded_error"),
        RuntimeError::ModelLoadingFailed(_)
        | RuntimeError::_BackendNotHealthy(_)
        | RuntimeError::_ServiceUnavailable(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error")
        }
        RuntimeError::EmbeddingQueueTimeout { .. } | RuntimeError::_RateLimitExceeded => {
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error")
        }
        RuntimeError::_Unauthorized => (StatusCode::UNAUTHORIZED, "authentication_error"),
        RuntimeError::ConfigError(_)
        | RuntimeError::SerializationError(_)
        | RuntimeError::InternalError(_) => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
    }
}

/// SSE stream adapter: drives the encoder per backend chunk and emits the
/// deferred terminal events when the backend stream ends cleanly.
struct AnthropicSseStream {
    inner: Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, RuntimeError>> + Send>>,
    encoder: AnthropicStreamEncoder,
    model: String,
    done: bool,
    errored: bool,
}

impl AnthropicSseStream {
    fn new(
        inner: impl Stream<Item = Result<ChatCompletionChunk, RuntimeError>> + Send + 'static,
        model: String,
    ) -> Self {
        Self {
            inner: Box::pin(inner),
            encoder: AnthropicStreamEncoder::new(model.clone()),
            model,
            done: false,
            errored: false,
        }
    }
}

impl Stream for AnthropicSseStream {
    type Item = Result<String, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if self.done {
                return Poll::Ready(None);
            }
            match self.inner.as_mut().poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(chunk))) => {
                    let events = self.encoder.push_chunk(&chunk);
                    if events.is_empty() {
                        continue;
                    }
                    return Poll::Ready(Some(Ok(render_events(&events))));
                }
                Poll::Ready(Some(Err(e))) => {
                    self.done = true;
                    self.errored = true;
                    tracing::error!(
                        model = %self.model,
                        endpoint = "/v1/messages",
                        error = %e,
                        "stream chunk failed"
                    );
                    return Poll::Ready(Some(Ok(render_error_frame(&e.to_string()))));
                }
                Poll::Ready(None) => {
                    self.done = true;
                    if self.errored {
                        return Poll::Ready(None);
                    }
                    let events = self.encoder.finish();
                    if events.is_empty() {
                        return Poll::Ready(None);
                    }
                    return Poll::Ready(Some(Ok(render_events(&events))));
                }
            }
        }
    }
}

fn render_events(events: &[StreamEvent]) -> String {
    events
        .iter()
        .map(|ev| {
            let json = serde_json::to_string(ev).unwrap_or_default();
            format!(
                "event: {event_type}\ndata: {json}\n\n",
                event_type = event_type_name(ev)
            )
        })
        .collect()
}

fn render_error_frame(message: &str) -> String {
    let err_json = serde_json::json!({
        "type": "error",
        "error": {"type": "api_error", "message": message}
    });
    format!("event: error\ndata: {err_json}\n\n")
}

/// Get the SSE event type name for an Anthropic stream event.
fn event_type_name(event: &StreamEvent) -> &'static str {
    match event {
        StreamEvent::MessageStart { .. } => "message_start",
        StreamEvent::ContentBlockStart { .. } => "content_block_start",
        StreamEvent::ContentBlockDelta { .. } => "content_block_delta",
        StreamEvent::ContentBlockStop { .. } => "content_block_stop",
        StreamEvent::MessageDelta { .. } => "message_delta",
        StreamEvent::MessageStop { .. } => "message_stop",
        StreamEvent::Ping { .. } => "ping",
    }
}
