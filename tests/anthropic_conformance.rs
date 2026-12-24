//! Conformance endpoint tests for the Messages battery and OpenAI ↔
//! Anthropic parity suites.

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

async fn conformance_server() -> (Router, Arc<Scheduler>, FakeLlamaServer, FakeLlamaServer) {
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

async fn post(
    server: Router,
    path: &str,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let mut builder = Request::post(path).header(header::CONTENT_TYPE, "application/json");
    for (name, value) in extra_headers {
        builder = builder.header(*name, *value);
    }
    let response = server
        .oneshot(
            builder
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json)
}

async fn get(server: Router, path: &str) -> (StatusCode, Value) {
    let response = server
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test]
async fn messages_battery_reports_all_cases_and_records_history() {
    let (server, scheduler, fake_a, fake_b) = conformance_server().await;
    let (status, report) = post(
        server.clone(),
        "/v1/conformance/messages/model-a",
        json!({}),
        &[],
    )
    .await;

    assert_eq!(status, StatusCode::OK, "report: {report}");
    assert_eq!(report["model"], "model-a");
    let cases = report["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 7, "{report}");
    let names: Vec<&str> = cases.iter().map(|c| c["case"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec![
            "tool_use",
            "parallel_tool_uses",
            "tool_use_history",
            "thinking_block",
            "stream_text_deltas",
            "stream_tool_use",
            "stream_thinking_deltas"
        ]
    );
    for case in cases {
        assert_eq!(
            case["pass"], true,
            "case failed: {} reason={:?}",
            case["case"], case["reason"]
        );
    }
    assert_eq!(report["overall_pass"], true);

    let (status, history) = get(server.clone(), "/v1/conformance/history?kind=messages").await;
    assert_eq!(status, StatusCode::OK);
    let rows = history.as_array().expect("history array");
    assert_eq!(rows.len(), 1, "{history}");
    assert_eq!(rows[0]["kind"], "messages");
    assert_eq!(rows[0]["model"], "model-a");
    assert_eq!(rows[0]["summary"], "7/7 pass");
    assert_eq!(rows[0]["passed"], true);
    let id = rows[0]["id"].as_i64().unwrap();
    let (status, detail) = get(server, &format!("/v1/conformance/history/{id}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detail["detail"]["cases"].as_array().unwrap().len(), 7);

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn messages_battery_reports_case_failure_when_backend_has_no_reasoning() {
    let (server, scheduler, fake_a, fake_b) = conformance_server().await;
    fake_a.set_chat_mode(FakeChatMode::Text);
    let (status, report) = post(
        server.clone(),
        "/v1/conformance/messages/model-a",
        json!({}),
        &[],
    )
    .await;

    assert_eq!(status, StatusCode::OK, "report: {report}");
    assert_eq!(report["overall_pass"], false);
    let cases = report["cases"].as_array().unwrap();
    let thinking = cases
        .iter()
        .find(|c| c["case"] == "thinking_block")
        .expect("thinking_block case");
    assert_eq!(thinking["pass"], false);
    assert!(
        thinking["reason"]
            .as_str()
            .unwrap()
            .contains("no non-empty thinking block"),
        "{thinking}"
    );

    let (_, history) = get(server, "/v1/conformance/history?kind=messages").await;
    let rows = history.as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["passed"], false);
    assert!(rows[0]["summary"].as_str().unwrap().contains("pass"));

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn parity_battery_reports_all_cases_and_records_history() {
    let (server, scheduler, fake_a, fake_b) = conformance_server().await;
    let (status, report) = post(
        server.clone(),
        "/v1/conformance/parity/model-a",
        json!({}),
        &[],
    )
    .await;

    assert_eq!(status, StatusCode::OK, "report: {report}");
    assert_eq!(report["model"], "model-a");
    let cases = report["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 5, "{report}");
    let names: Vec<&str> = cases.iter().map(|c| c["case"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec![
            "tool_use",
            "thinking",
            "stream_text",
            "stream_tool_use",
            "stream_thinking"
        ]
    );
    for case in cases {
        assert_eq!(
            case["pass"], true,
            "case failed: {} reason={:?}",
            case["case"], case["reason"]
        );
        assert!(case["openai"].is_object(), "{case}");
        assert!(case["anthropic"].is_object(), "{case}");
    }
    assert_eq!(report["overall_pass"], true);

    let (_, history) = get(server, "/v1/conformance/history?kind=parity").await;
    let rows = history.as_array().unwrap();
    assert_eq!(rows.len(), 1, "{history}");
    assert_eq!(rows[0]["kind"], "parity");
    assert_eq!(rows[0]["model"], "model-a");
    assert_eq!(rows[0]["summary"], "5/5 pass");
    assert_eq!(rows[0]["passed"], true);

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}

#[tokio::test]
async fn messages_and_parity_reject_external_target_headers() {
    let (server, scheduler, fake_a, fake_b) = conformance_server().await;
    for (path, kind) in [
        ("/v1/conformance/messages/model-a", "messages"),
        ("/v1/conformance/parity/model-a", "parity"),
    ] {
        let (status, body) = post(
            server.clone(),
            path,
            json!({}),
            &[("x-conformance-base-url", "http://127.0.0.1:9999/v1")],
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_eq!(body["error"]["code"], "invalid_request");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("managed models only"),
            "{body}"
        );
        let (_, history) = get(
            server.clone(),
            &format!("/v1/conformance/history?kind={kind}"),
        )
        .await;
        let rows = history.as_array().unwrap();
        assert_eq!(rows.len(), 1, "{history}");
        assert_eq!(rows[0]["passed"], false);
    }
    assert!(
        fake_a.requests.lock().unwrap().is_empty(),
        "rejected external target must not call the backend"
    );

    scheduler.shutdown().await.unwrap();
    drop((fake_a, fake_b));
}
