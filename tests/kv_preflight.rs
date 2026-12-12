//! KV preflight guard, driven through the HTTP API against a fake backend whose
//! tokenizer counts one token per whitespace-separated word.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use gguf_switchboard::api;
use gguf_switchboard::backend::vllm::VllmBackend;
use gguf_switchboard::backend::{Backend, TokenCountInput};
use gguf_switchboard::config::Config;
use gguf_switchboard::conformance::ConformanceHistory;
use gguf_switchboard::db::TokenDb;
use gguf_switchboard::errors::RuntimeError;
use gguf_switchboard::kv_preflight::{PromptInput, admit};
use gguf_switchboard::metrics::{KV_INFLIGHT_TOKENS, KV_PREFLIGHT_TOTAL};
use gguf_switchboard::scheduler::Scheduler;
use gguf_switchboard::state::AppState;
use gguf_switchboard::types::chat::ChatCompletionRequest;
use serde_json::{Value, json};
use tower::ServiceExt;

/// Slot size every test model is launched with.
const SLOT: usize = 100;
/// Words the fake chat template adds around the messages.
const TEMPLATE_WORDS: usize = 2;

struct Fake {
    root: String,
    /// `(path, body)` of every POST, in order.
    calls: Arc<Mutex<Vec<(String, Value)>>>,
    tokenizer_ok: Arc<AtomicBool>,
}

impl Fake {
    async fn start() -> Self {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let tokenizer_ok = Arc::new(AtomicBool::new(true));
        let handler = {
            let calls = Arc::clone(&calls);
            let tokenizer_ok = Arc::clone(&tokenizer_ok);
            move |uri: axum::http::Uri, Json(body): Json<Value>| {
                calls
                    .lock()
                    .unwrap()
                    .push((uri.path().to_string(), body.clone()));
                let ok = tokenizer_ok.load(Ordering::SeqCst);
                async move { reply(uri.path(), &body, ok) }
            }
        };
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/{*path}", post(handler));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let root = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self {
            root,
            calls,
            tokenizer_ok,
        }
    }

    fn calls_to(&self, path: &str) -> Vec<Value> {
        let calls = self.calls.lock().unwrap();
        calls
            .iter()
            .filter(|(p, _)| p == path)
            .map(|(_, body)| body.clone())
            .collect()
    }
}

fn render(messages: &Value) -> String {
    let mut words = vec!["<user>".to_string()];
    for message in messages.as_array().unwrap() {
        match &message["content"] {
            Value::String(text) => words.push(text.clone()),
            Value::Array(parts) => {
                for part in parts {
                    assert_eq!(part["type"], "text", "images must not reach the tokenizer");
                    words.push(part["text"].as_str().unwrap().to_string());
                }
            }
            _ => {}
        }
    }
    words.push("<assistant>".to_string());
    words.join(" ")
}

fn reply(path: &str, body: &Value, tokenizer_ok: bool) -> Response {
    let words = |text: &str| text.split_whitespace().count();
    match path {
        "/tokenize" if !tokenizer_ok => StatusCode::NOT_FOUND.into_response(),
        "/apply-template" => Json(json!({ "prompt": render(&body["messages"]) })).into_response(),
        // llama-server takes `content`; vLLM takes `messages` or `prompt`.
        "/tokenize" => match body["content"].as_str() {
            Some(text) => Json(json!({ "tokens": vec![1; words(text)] })).into_response(),
            None => {
                let count = match body["prompt"].as_str() {
                    Some(text) => words(text),
                    None => words(&render(&body["messages"])),
                };
                Json(json!({ "count": count, "tokens": vec![1; count] })).into_response()
            }
        },
        "/v1/chat/completions" if body["stream"] == true => {
            let chunk = json!({
                "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]
            });
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                format!("data: {chunk}\n\ndata: [DONE]\n\n"),
            )
                .into_response()
        }
        "/v1/chat/completions" => Json(json!({
            "id": "c", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }))
        .into_response(),
        "/v1/completions" => Json(json!({
            "id": "c", "object": "text_completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        }))
        .into_response(),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

/// A server with one llama.cpp model. `model` must be unique per test, because the
/// metrics it is asserted on are process-wide.
struct Harness {
    router: Router,
    scheduler: Arc<Scheduler>,
    config: Config,
    fake: Fake,
    model: String,
    _dir: tempfile::TempDir,
}

impl Harness {
    async fn start(model: &str, preflight: &str) -> Self {
        let fake = Fake::start().await;
        let dir = tempfile::TempDir::new().unwrap();
        // Stands in for llama-server: accepts any flags and just stays alive.
        let command = dir.path().join("fake-llama-server");
        std::fs::write(&command, "#!/bin/sh\nexec sleep 3600\n").unwrap();
        std::fs::set_permissions(&command, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            format!(
                r#"
bind = "127.0.0.1:9090"
startup_timeout = 10
idle_timeout = 600
default_backend = "llama.cpp"

[kv_preflight]
{preflight}

[models.{model}]
backend = "llama.cpp"
display_name = "M"
command = "{command}"
args = ["-c", "{SLOT}"]
backend_url = "{root}/v1"
health_url = "{root}/health"
"#,
                command = command.display(),
                root = fake.root,
            ),
        )
        .unwrap();
        let config = Config::load(path.to_str().unwrap()).unwrap();
        let scheduler = Arc::new(Scheduler::new(config.clone()).await.unwrap());
        let token_db = Arc::new(TokenDb::open(&dir.path().join("usage.db")).unwrap());
        let history = Arc::new(ConformanceHistory::open(&dir.path().join("conf.db")).unwrap());
        let router = api::create_router(Arc::new(AppState::new(
            config.clone(),
            Arc::clone(&scheduler),
            token_db,
            history,
        )));
        Self {
            router,
            scheduler,
            config,
            fake,
            model: model.to_string(),
            _dir: dir,
        }
    }

    async fn post(&self, path: &str, mut body: Value) -> Response {
        body["model"] = json!(self.model);
        self.router
            .clone()
            .oneshot(
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn chat(&self, words: usize) -> Response {
        self.post("/v1/chat/completions", chat_body(words)).await
    }

    fn outcomes(&self, result: &str) -> u64 {
        KV_PREFLIGHT_TOTAL
            .with_label_values(&[self.model.as_str(), result])
            .get()
    }

    fn inflight(&self) -> i64 {
        KV_INFLIGHT_TOKENS
            .with_label_values(&[self.model.as_str()])
            .get()
    }
}

/// A chat prompt of `words` long words: the byte estimate far exceeds the real count.
fn text(words: usize) -> String {
    vec!["abcdefghi"; words].join(" ")
}

fn chat_body(words: usize) -> Value {
    json!({ "messages": [{"role": "user", "content": text(words)}] })
}

async fn json_body(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

#[tokio::test]
async fn confirmed_prompt_overflow_is_rejected_with_context_length_exceeded() {
    let h = Harness::start("kv-reject", "mode = \"reject\"").await;

    let response = h.chat(SLOT).await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = json_body(response).await;
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("102 tokens"), "{message}");
    assert!(h.fake.calls_to("/v1/chat/completions").is_empty());
    assert_eq!(h.outcomes("rejected"), 1);
    assert_eq!(h.inflight(), 0);
    assert_eq!(h.scheduler.active_requests_for(&h.model), 0);
    h.scheduler.shutdown().await.unwrap();
}

/// Regression: guessed template overhead used to be added to the tokenizer's count,
/// refusing prompts that were within a few tokens of the slot but did fit.
#[tokio::test]
async fn prompt_that_exactly_fills_the_slot_is_not_rejected() {
    let h = Harness::start("kv-exact-fit", "mode = \"reject\"").await;

    let response = h.chat(SLOT - TEMPLATE_WORDS).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(h.fake.calls_to("/tokenize").len(), 1);
    assert_eq!(h.outcomes("tight"), 1);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn small_prompt_skips_the_tokenizer() {
    let h = Harness::start("kv-small", "mode = \"reject\"").await;

    assert_eq!(h.chat(3).await.status(), StatusCode::OK);

    assert!(h.fake.calls_to("/tokenize").is_empty());
    assert_eq!(h.outcomes("ok"), 1);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn warn_mode_forwards_an_overflowing_prompt() {
    let h = Harness::start("kv-warn", "mode = \"warn\"").await;

    assert_eq!(h.chat(SLOT).await.status(), StatusCode::OK);

    assert_eq!(h.outcomes("prompt_overflow"), 1);
    assert_eq!(h.outcomes("rejected"), 0);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn unavailable_tokenizer_never_rejects() {
    let h = Harness::start("kv-no-tokenizer", "mode = \"reject\"").await;
    h.fake.tokenizer_ok.store(false, Ordering::SeqCst);

    assert_eq!(h.chat(SLOT * 10).await.status(), StatusCode::OK);

    assert_eq!(h.fake.calls_to("/tokenize").len(), 1);
    assert_eq!(h.outcomes("prompt_overflow"), 1);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn assumed_image_cost_never_rejects() {
    let h = Harness::start("kv-image", "mode = \"reject\"").await;
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
    let body = |words| {
        json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": text(words)}, image
        ]}]})
    };

    let fits = h.post("/v1/chat/completions", body(5)).await;
    assert_eq!(fits.status(), StatusCode::OK);
    // The text alone overflows, so the image's real cost does not matter.
    let overflows = h.post("/v1/chat/completions", body(SLOT)).await;
    assert_eq!(overflows.status(), StatusCode::BAD_REQUEST);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn output_overflow_is_rejected_only_when_strict() {
    let request = || {
        let mut body = chat_body(10);
        body["max_tokens"] = json!(SLOT);
        body
    };
    let lax = Harness::start("kv-lax", "mode = \"reject\"").await;
    let response = lax.post("/v1/chat/completions", request()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(lax.outcomes("output_overflow"), 1);
    lax.scheduler.shutdown().await.unwrap();

    let strict = Harness::start("kv-strict", "mode = \"reject\"\nstrict_max_tokens = true").await;
    let response = strict.post("/v1/chat/completions", request()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    strict.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn every_text_endpoint_is_guarded() {
    let h = Harness::start("kv-endpoints", "mode = \"reject\"").await;
    let long = text(SLOT + 1);
    let requests = [
        ("/v1/completions", json!({ "prompt": long })),
        ("/v1/responses", json!({ "input": long })),
        (
            "/v1/messages",
            json!({ "max_tokens": 5, "messages": [{"role": "user", "content": long}] }),
        ),
    ];
    for (path, body) in requests {
        let response = h.post(path, body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
    }
    assert_eq!(h.outcomes("rejected"), 3);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_reservation_is_held_until_the_stream_ends() {
    let h = Harness::start("kv-stream", "mode = \"warn\"").await;
    let mut body = chat_body(3);
    body["stream"] = json!(true);

    let response = h.post("/v1/chat/completions", body.clone()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(h.inflight() > 0);
    to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(h.inflight(), 0);

    // A client that disconnects drops the body unread.
    let response = h.post("/v1/chat/completions", body).await;
    assert!(h.inflight() > 0);
    drop(response);
    assert_eq!(h.inflight(), 0);
    h.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn vllm_overflow_is_confirmed_by_its_own_tokenizer() {
    let h = Harness::start("kv-vllm", "mode = \"reject\"").await;
    let mut cfg = h.config.models[&h.model].clone();
    cfg.backend = "vllm".to_string();
    cfg.args = vec!["--max-model-len".to_string(), SLOT.to_string()];
    let backend: Arc<dyn Backend> = Arc::new(VllmBackend::new(&h.model, &cfg));

    for (words, fits) in [(SLOT - TEMPLATE_WORDS, true), (SLOT, false)] {
        let mut body = chat_body(words);
        body["model"] = json!(h.model);
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let mut guard = h.scheduler.track_request(&h.model);
        let result = admit(
            &h.config.kv_preflight,
            &h.model,
            &cfg,
            &backend,
            &PromptInput::from_chat(&request),
            &mut guard,
        )
        .await;
        match result {
            Ok(()) => assert!(fits, "{words} words should be rejected"),
            Err(RuntimeError::ContextLengthExceeded(_)) => {
                assert!(!fits, "{words} words should fit");
            }
            Err(other) => panic!("unexpected error: {other}"),
        }
    }
    // Served at the root, not under /v1.
    assert_eq!(h.fake.calls_to("/tokenize").len(), 2);
    let count = backend
        .count_prompt_tokens(TokenCountInput::Text("one two three"))
        .await;
    assert_eq!(count, Some(3));
}
