//! Anthropic Messages endpoint conformance: tool blocks, thinking blocks,
//! history conversion, streaming deltas, and Anthropic error envelopes.

mod support;

use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use gguf_switchboard::api;
use gguf_switchboard::config::Config;
use gguf_switchboard::conformance::ConformanceHistory;
use gguf_switchboard::db::TokenDb;
use gguf_switchboard::scheduler::Scheduler;
use gguf_switchboard::state::AppState;
use serde_json::{Value, json};
use support::{FakeChatMode, FakeLlamaServer, write_scheduler_config};
use tower::ServiceExt;

async fn anthropic_server() -> (Router, Arc<Scheduler>, FakeLlamaServer, FakeLlamaServer) {
    let fake_a = FakeLlamaServer::start().await;
    let fake_b = FakeLlamaServer::start().await;
    let config_file = write_scheduler_config(&fake_a, &fake_b);
    let config = Config::load(config_file.path().to_str().unwrap()).unwrap();
    let scheduler = Arc::new(Scheduler::new(config.clone()).await.unwrap());
    let token_db = Arc::new(TokenDb::open(std::path::Path::new(":memory:")).unwrap());
    let conformance_history =
        Arc::new(ConformanceHistory::open(std::path::Path::new(":memory:")).unwrap());
    let state = Arc::new(AppState::new(
        config,
        Arc::clone(&scheduler),
        token_db,
        conformance_history,
    ));
    let server = api::create_router(state);
    (server, scheduler, fake_a, fake_b)
}

async fn post_messages(server: Router, body: Value) -> (StatusCode, Value, Vec<(String, String)>) {
    let response = server
        .oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let headers = response
        .headers()
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();
    let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json, headers)
}

async fn post_messages_stream(
    server: Router,
    body: Value,
) -> (StatusCode, String, Vec<(String, String)>) {
    let response = server
        .oneshot(
            Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let headers = response
        .headers()
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();
    let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(raw.to_vec()).unwrap(), headers)
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> &'a str {
    headers
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
        .unwrap_or("")
}

fn parse_sse(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let mut event = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(v) = line.strip_prefix("event: ") {
                    event = v.to_string();
                } else if let Some(v) = line.strip_prefix("data: ") {
                    data = v.to_string();
                }
            }
            let json: Value = serde_json::from_str(&data)
                .unwrap_or_else(|e| panic!("invalid SSE data {data:?}: {e}\nframe: {frame}"));
            (event, json)
        })
        .collect()
}

fn get_weather_tool() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Look up weather",
        "input_schema": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"]
        }
    }])
}

#[tokio::test]
async fn non_stream_tool_use_returns_tool_use_block_and_stop_reason() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    let (status, body, _) = post_messages(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Weather in Pune?"}],
            "tools": get_weather_tool(),
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true}
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["stop_reason"], "tool_use");
    assert_eq!(body["usage"]["input_tokens"], 10);
    assert_eq!(body["usage"]["output_tokens"], 5);
    let blocks = body["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "tool_use");
    assert_eq!(blocks[0]["id"], "call_weather");
    assert_eq!(blocks[0]["name"], "get_weather");
    assert_eq!(blocks[0]["input"]["location"], "Pune");

    let request = {
        let captured = fake_a.requests.lock().unwrap();
        captured.last().cloned().expect("backend request")
    };
    assert_eq!(request["tool_choice"], json!({"type": "required"}));
    assert_eq!(request["parallel_tool_calls"], json!(false));

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn assistant_tool_use_and_tool_result_history_reach_backend() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    let (status, body, _) = post_messages(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 128,
            "tools": get_weather_tool(),
            "messages": [
                {"role": "user", "content": "Weather in Pune?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"location": "Pune"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                            {"type": "text", "text": "Sunny"},
                            {"type": "text", "text": "25C"}
                        ], "is_error": false}
                    ]
                }
            ]
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    let messages = {
        let captured = fake_a.requests.lock().unwrap();
        captured.last().unwrap()["messages"]
            .as_array()
            .unwrap()
            .clone()
    };
    // user, assistant (thinking + tool_call), tool result
    assert_eq!(messages.len(), 3, "{messages:?}");
    let assistant = &messages[1];
    assert_eq!(assistant["role"], "assistant");
    assert_eq!(assistant["reasoning_content"], "plan");
    assert_eq!(assistant["tool_calls"][0]["id"], "toolu_1");
    assert_eq!(
        assistant["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        serde_json::from_str::<Value>(
            assistant["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
        )
        .unwrap()["location"],
        "Pune"
    );
    let tool_msg = &messages[2];
    assert_eq!(tool_msg["role"], "tool");
    assert_eq!(tool_msg["tool_call_id"], "toolu_1");
    assert_eq!(tool_msg["content"], "Sunny\n25C");

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn thinking_request_and_response_blocks_round_trip() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    fake_a.set_chat_mode(FakeChatMode::ReasoningText);
    let (status, body, _) = post_messages(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "messages": [{"role": "user", "content": "What is the answer?"}]
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    let blocks = body["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 2, "{blocks:?}");
    assert_eq!(blocks[0]["type"], "thinking");
    assert_eq!(blocks[0]["thinking"], "Let me think.");
    assert_eq!(blocks[0]["signature"], "");
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(blocks[1]["text"], "The answer is 42.");

    let request = {
        let captured = fake_a.requests.lock().unwrap();
        captured.last().cloned().unwrap()
    };
    assert_eq!(request["chat_template_kwargs"]["enable_thinking"], true);

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn stream_text_emits_content_block_lifecycle_and_usage() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    fake_a.set_chat_mode(FakeChatMode::Text);
    let (status, body, headers) = post_messages_stream(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(header(&headers, "content-type").starts_with("text/event-stream"));
    assert!(!body.contains("[DONE]"));
    let events = parse_sse(&body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "ping",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ],
        "{body}"
    );
    assert_eq!(events[2].1["content_block"]["type"], "text");
    assert_eq!(events[3].1["delta"]["type"], "text_delta");
    assert_eq!(events[3].1["delta"]["text"], "Hello ");
    assert_eq!(events[4].1["delta"]["text"], "from fake model.");
    assert_eq!(events[6].1["delta"]["stop_reason"], "end_turn");
    assert_eq!(events[6].1["usage"]["input_tokens"], 10);
    assert_eq!(events[6].1["usage"]["output_tokens"], 5);

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn stream_tool_use_emits_input_json_deltas() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    let (status, body, _) = post_messages_stream(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 128,
            "stream": true,
            "messages": [{"role": "user", "content": "Weather in Pune?"}],
            "tools": get_weather_tool()
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    let events = parse_sse(&body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "ping",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ],
        "{body}"
    );
    assert_eq!(events[2].1["content_block"]["type"], "tool_use");
    assert_eq!(events[2].1["content_block"]["id"], "call_weather");
    assert_eq!(events[2].1["content_block"]["name"], "get_weather");
    let mut args = String::new();
    for (_, ev) in events
        .iter()
        .filter(|(name, _)| name == "content_block_delta")
    {
        assert_eq!(ev["delta"]["type"], "input_json_delta");
        args.push_str(ev["delta"]["partial_json"].as_str().unwrap());
    }
    assert_eq!(args, r#"{"location":"Pune"}"#);
    assert_eq!(events[6].1["delta"]["stop_reason"], "tool_use");

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn stream_thinking_emits_thinking_deltas_without_duplicate_text() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;
    fake_a.set_chat_mode(FakeChatMode::ReasoningText);
    let (status, body, _) = post_messages_stream(
        server,
        json!({
            "model": "model-a",
            "max_tokens": 256,
            "stream": true,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "What is the answer?"}]
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    let events = parse_sse(&body);
    let text_deltas: Vec<String> = events
        .iter()
        .filter(|(name, ev)| name == "content_block_delta" && ev["delta"]["type"] == "text_delta")
        .map(|(_, ev)| ev["delta"]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(text_deltas, vec!["The answer is 42."]);
    let thinking_deltas: Vec<String> = events
        .iter()
        .filter(|(name, ev)| {
            name == "content_block_delta" && ev["delta"]["type"] == "thinking_delta"
        })
        .map(|(_, ev)| ev["delta"]["thinking"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(thinking_deltas, vec!["Let me ", "think."]);

    let block_starts: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| name == "content_block_start")
        .map(|(_, ev)| ev)
        .collect();
    assert_eq!(block_starts.len(), 2);
    assert_eq!(block_starts[0]["content_block"]["type"], "thinking");
    assert_eq!(block_starts[1]["content_block"]["type"], "text");
    let stops: Vec<i64> = events
        .iter()
        .filter(|(name, _)| name == "content_block_stop")
        .map(|(_, ev)| ev["index"].as_i64().unwrap())
        .collect();
    assert_eq!(stops, vec![0, 1]);

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn messages_errors_use_anthropic_envelope() {
    let (server, scheduler, fake_a, fake_b) = anthropic_server().await;

    let (status, body, _) = post_messages(
        server.clone(),
        json!({
            "model": "no-such-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "not_found_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no-such-model")
    );
    assert!(
        body["error"].get("code").is_none(),
        "must not be OpenAI envelope: {body}"
    );

    // Non-chat model kind is rejected with the Anthropic invalid request envelope.
    let (status, body, _) = post_messages(
        server,
        json!({
            "model": "model-dec",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("kind=decision")
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/messages")
    );

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}
