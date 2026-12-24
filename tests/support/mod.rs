#![allow(dead_code)]

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::http::{Response, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use gguf_switchboard::config::Config;
use gguf_switchboard::scheduler::Scheduler;
use serde_json::json;
use std::io::Write;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FakeChatMode {
    ToolCall,
    Text,
    ReasoningText,
    ReasoningToolCall,
    ParallelTools,
}

pub struct FakeLlamaServer {
    pub health_url: String,
    pub backend_url: String,
    pub healthy: Arc<AtomicBool>,
    pub fail_systemone: Arc<AtomicBool>,
    pub requests: Arc<Mutex<Vec<serde_json::Value>>>,
    chat_mode: Arc<Mutex<FakeChatMode>>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeLlamaServer {
    pub async fn start() -> Self {
        let healthy = Arc::new(AtomicBool::new(true));
        let healthy_check = Arc::clone(&healthy);
        let fail_systemone = Arc::new(AtomicBool::new(false));
        let systemone_failing = Arc::clone(&fail_systemone);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured_requests = Arc::clone(&requests);
        let chat_mode = Arc::new(Mutex::new(FakeChatMode::ToolCall));
        let chat_mode_for_route = Arc::clone(&chat_mode);
        let captured_systemone_requests = Arc::clone(&requests);
        let app = Router::new()
            .route(
                "/health",
                get(move || {
                    let healthy_check = Arc::clone(&healthy_check);
                    async move {
                        if healthy_check.load(Ordering::SeqCst) {
                            (StatusCode::OK, Json(json!({ "status": "ok" }))).into_response()
                        } else {
                            StatusCode::SERVICE_UNAVAILABLE.into_response()
                        }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<serde_json::Value>| {
                    let captured_requests = Arc::clone(&captured_requests);
                    let chat_mode = Arc::clone(&chat_mode_for_route);
                    async move {
                        let stream = body["stream"].as_bool() == Some(true);
                        let has_tools = body["tools"].as_array().is_some_and(|t| !t.is_empty());
                        let has_tool_history = body["messages"]
                            .as_array()
                            .is_some_and(|msgs| msgs.iter().any(|m| m["role"] == "tool"));
                        let thinking = body["chat_template_kwargs"]["enable_thinking"] == true;
                        let last_text = body["messages"]
                            .as_array()
                            .and_then(|msgs| msgs.last())
                            .and_then(|m| m["content"].as_str())
                            .unwrap_or("");
                        let parallel_hint = last_text.contains("Paris") && last_text.contains("Tokyo");
                        let configured = *chat_mode.lock().unwrap();
                        let mode = match configured {
                            FakeChatMode::ToolCall if has_tool_history => FakeChatMode::Text,
                            FakeChatMode::ToolCall if thinking && has_tools => FakeChatMode::ReasoningToolCall,
                            FakeChatMode::ToolCall if thinking => FakeChatMode::ReasoningText,
                            FakeChatMode::ToolCall if has_tools && parallel_hint => FakeChatMode::ParallelTools,
                            FakeChatMode::ToolCall if has_tools => FakeChatMode::ToolCall,
                            FakeChatMode::ToolCall => FakeChatMode::Text,
                            other => other,
                        };
                        captured_requests.lock().unwrap().push(body);
                        let tool_call = |id: &str, name: &str, args: &str| {
                            json!({
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": args}
                            })
                        };
                        if stream {
                            let chunk = |delta: serde_json::Value, finish: Option<&str>, usage: Option<serde_json::Value>| {
                                let mut c = json!({
                                    "id": if mode == FakeChatMode::Text { "chatcmpl_text" } else { "chatcmpl_tool" },
                                    "object": "chat.completion.chunk",
                                    "created": 1_700_000_000,
                                    "model": "model-a",
                                    "choices": [{
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": finish
                                    }]
                                });
                                if let Some(u) = usage {
                                    c["usage"] = u;
                                }
                                c
                            };
                            let u = json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15});
                            let chunks: Vec<serde_json::Value> = match mode {
                                FakeChatMode::ToolCall => vec![
                                    chunk(json!({"role": "assistant", "tool_calls": [{
                                        "index": 0, "id": "call_weather", "type": "function",
                                        "function": {"name": "get_weather", "arguments": "{\"loc"}
                                    }]}), None, None),
                                    chunk(json!({"tool_calls": [{
                                        "index": 0, "id": "", "type": "",
                                        "function": {"name": "", "arguments": "ation\":\"Pune\"}"}
                                    }]}), Some("tool_calls"), Some(u)),
                                ],
                                FakeChatMode::Text => vec![
                                    chunk(json!({"role": "assistant", "content": "Hello "}), None, None),
                                    chunk(json!({"content": "from fake model."}), Some("stop"), Some(u)),
                                ],
                                FakeChatMode::ReasoningText => vec![
                                    chunk(json!({"role": "assistant", "reasoning_content": "Let me "}), None, None),
                                    chunk(json!({"reasoning_content": "think."}), None, None),
                                    chunk(json!({"content": "The answer is 42."}), Some("stop"), Some(u)),
                                ],
                                FakeChatMode::ReasoningToolCall => vec![
                                    chunk(json!({"role": "assistant", "reasoning_content": "Need "}), None, None),
                                    chunk(json!({"reasoning_content": "weather."}), None, None),
                                    chunk(json!({"tool_calls": [{
                                        "index": 0, "id": "call_weather", "type": "function",
                                        "function": {"name": "get_weather", "arguments": "{\"location\":"}
                                    }]}), None, None),
                                    chunk(json!({"tool_calls": [{
                                        "index": 0, "id": "", "type": "",
                                        "function": {"name": "", "arguments": "\"Pune\"}"}
                                    }]}), Some("tool_calls"), Some(u)),
                                ],
                                FakeChatMode::ParallelTools => vec![
                                    chunk(json!({"role": "assistant", "tool_calls": [{
                                        "index": 0, "id": "call_paris", "type": "function",
                                        "function": {"name": "get_weather", "arguments": "{\"location\":\"Par"}
                                    }]}), None, None),
                                    chunk(json!({"tool_calls": [{
                                        "index": 1, "id": "call_tokyo", "type": "function",
                                        "function": {"name": "get_weather", "arguments": "{\"location\":\"Tokyo\"}"}
                                    }]}), None, None),
                                    chunk(json!({"tool_calls": [{
                                        "index": 0, "id": "", "type": "",
                                        "function": {"name": "", "arguments": "is\"}"}
                                    }]}), Some("tool_calls"), Some(u)),
                                ],
                            };
                            let mut payload = chunks
                                .iter()
                                .map(|c| format!("data: {c}\n\n"))
                                .collect::<String>();
                            payload.push_str("data: [DONE]\n\n");
                            return Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, "text/event-stream")
                                .body(Body::from(payload))
                                .unwrap();
                        }
                        let u = json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15});
                        let (message, finish, id) = match mode {
                            FakeChatMode::ToolCall => (json!({
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [tool_call("call_weather", "get_weather", "{\"location\":\"Pune\"}")]
                            }), "tool_calls", "chatcmpl_tool"),
                            FakeChatMode::Text => (json!({
                                "role": "assistant",
                                "content": "Hello from fake model."
                            }), "stop", "chatcmpl_text"),
                            FakeChatMode::ReasoningText => (json!({
                                "role": "assistant",
                                "content": "The answer is 42.",
                                "reasoning_content": "Let me think."
                            }), "stop", "chatcmpl_text"),
                            FakeChatMode::ReasoningToolCall => (json!({
                                "role": "assistant",
                                "content": null,
                                "reasoning_content": "Need weather.",
                                "tool_calls": [tool_call("call_weather", "get_weather", "{\"location\":\"Pune\"}")]
                            }), "tool_calls", "chatcmpl_tool"),
                            FakeChatMode::ParallelTools => (json!({
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [
                                    tool_call("call_paris", "get_weather", "{\"location\":\"Paris\"}"),
                                    tool_call("call_tokyo", "get_weather", "{\"location\":\"Tokyo\"}")
                                ]
                            }), "tool_calls", "chatcmpl_tool"),
                        };
                        Json(json!({
                            "id": id,
                            "object": "chat.completion",
                            "created": 1_700_000_000,
                            "model": "model-a",
                            "choices": [{
                                "index": 0,
                                "message": message,
                                "finish_reason": finish
                            }],
                            "usage": u
                        }))
                        .into_response()
                    }
                }),
            )
            .route(
                "/v1/completions",
                post(move |Json(body): Json<serde_json::Value>| async move {
                    let stream = body["stream"].as_bool() == Some(true);
                    if stream {
                        let chunk = json!({
                            "id": "cmpl-1",
                            "object": "text_completion.chunk",
                            "created": 1_700_000_000,
                            "model": "model-a",
                            "choices": [{
                                "index": 0,
                                "text": " hello",
                                "finish_reason": null
                            }]
                        });
                        let payload = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream")
                            .body(Body::from(payload))
                            .unwrap();
                    }
                    Json(json!({
                        "id": "cmpl-1",
                        "object": "text_completion",
                        "created": 1_700_000_000,
                        "model": "model-a",
                        "choices": [{
                            "index": 0,
                            "text": " hello world",
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 2,
                            "total_tokens": 7
                        }
                    }))
                    .into_response()
                }),
            )
            .route(
                "/v1/systemone",
                post(move |Json(body): Json<serde_json::Value>| {
                    let captured_systemone_requests = Arc::clone(&captured_systemone_requests);
                    let systemone_failing = Arc::clone(&systemone_failing);
                    async move {
                        if systemone_failing.load(Ordering::SeqCst) {
                            return (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                Json(json!({ "error": "systemone backend down" })),
                            )
                                .into_response();
                        }
                        captured_systemone_requests.lock().unwrap().push(body);
                        Json(json!({
                            "model": "backend-decision-model",
                            "answers": {
                                "route": {
                                    "type": "choice",
                                    "choice": "billing",
                                    "probabilities": {
                                        "billing": 0.9,
                                        "shipping": 0.1
                                    }
                                },
                                "angry": {
                                    "type": "noul",
                                    "noul": 0.8208
                                }
                            },
                            "usage": {
                                "input_tokens": 130,
                                "output_tokens": 0
                            }
                        }))
                        .into_response()
                    }
                }),
            )
            .route(
                "/v1/embeddings",
                post(move |Json(body): Json<serde_json::Value>| async move {
                    let count = body["input"]
                        .as_array()
                        .map(|a| a.len())
                        .or_else(|| body["input"].as_str().map(|_| 1))
                        .unwrap_or(1);
                    let data: Vec<serde_json::Value> = (0..count)
                        .map(|i| {
                            json!({
                                "object": "embedding",
                                "index": i,
                                "embedding": [0.1, 0.2, 0.3]
                            })
                        })
                        .collect();
                    Json(json!({
                        "object": "list",
                        "data": data,
                        "model": "model-a",
                        "usage": {
                            "prompt_tokens": 4,
                            "total_tokens": 4
                        }
                    }))
                    .into_response()
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fake llama-server");
        let addr = listener.local_addr().expect("local addr");
        let health_url = format!("http://{addr}/health");
        let backend_url = format!("http://{addr}/v1");
        let (shutdown, rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await
                .expect("serve fake llama-server");
        });
        Self {
            health_url,
            backend_url,
            healthy,
            fail_systemone,
            requests,
            chat_mode,
            shutdown: Some(shutdown),
            task,
        }
    }

    pub fn set_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::SeqCst);
    }

    pub fn set_systemone_failing(&self, failing: bool) {
        self.fail_systemone.store(failing, Ordering::SeqCst);
    }

    pub fn set_chat_mode(&self, mode: FakeChatMode) {
        *self.chat_mode.lock().unwrap() = mode;
    }
}

impl Drop for FakeLlamaServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        self.task.abort();
    }
}

/// Handle for a scheduler test config: owns both the directory containing
/// `config.toml` and the parsed path. The config lives in a dedicated temp
/// directory (not the shared temp root) because `Config::resolve_models`
/// auto-loads a sibling `models.toml` — a stray one in the shared temp dir
/// would hijack the inline models below and fail the load.
pub struct SchedulerConfigDir {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
}

impl SchedulerConfigDir {
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

pub fn write_scheduler_config(
    fake_a: &FakeLlamaServer,
    fake_b: &FakeLlamaServer,
) -> SchedulerConfigDir {
    write_scheduler_config_with(fake_a, fake_b, "")
}

/// Like [`write_scheduler_config`] but appends `extra_toml` to the top-level section
/// (e.g. `switch_strategy = "load_first"`).
pub fn write_scheduler_config_with(
    fake_a: &FakeLlamaServer,
    fake_b: &FakeLlamaServer,
    extra_toml: &str,
) -> SchedulerConfigDir {
    let dir = tempfile::TempDir::new().expect("temp config dir");
    let path = dir.path().join("config.toml");
    let mut file = std::fs::File::create(&path).expect("create temp config");
    write!(
        file,
        r#"
bind = "127.0.0.1:9090"
startup_timeout = 10
idle_timeout = 600
default_backend = "llama.cpp"
switch_drain_timeout_secs = 2
priority_load_cooldown_secs = 60
{extra_toml}

[models.model-a]
backend = "llama.cpp"
display_name = "Model A"
command = "sleep"
args = ["3600"]
backend_url = "{a_backend}"
health_url = "{a_health}"

[models.model-b]
backend = "llama.cpp"
display_name = "Model B"
command = "/definitely/missing/llama-server"
args = []
backend_url = "{b_backend}"
health_url = "{b_health}"

[models.model-emb]
backend = "llama.cpp"
display_name = "Embedding Model"
command = "sleep"
args = ["3600"]
backend_url = "{a_backend}"
health_url = "{a_health}"
kind = "embedding"

[models.model-dec]
backend = "llama.cpp"
display_name = "Decision Model"
command = "sleep"
args = ["3600"]
backend_url = "{a_backend}"
health_url = "{a_health}"
kind = "decision"
"#,
        extra_toml = extra_toml,
        a_backend = fake_a.backend_url,
        a_health = fake_a.health_url,
        b_backend = fake_b.backend_url,
        b_health = fake_b.health_url,
    )
    .expect("write config");
    SchedulerConfigDir { _dir: dir, path }
}

pub async fn scheduler_from_config(file: &SchedulerConfigDir) -> Scheduler {
    let path = file.path().to_str().expect("utf8 path");
    let config = Config::load(path).expect("load config");
    Scheduler::new(config).await.expect("scheduler")
}
