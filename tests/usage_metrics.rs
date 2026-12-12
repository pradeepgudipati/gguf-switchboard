//! End-to-end checks for the persistent metrics endpoints and the page that
//! charts them: real requests go through the router and the fake llama
//! server, then `/v1/metrics/{summary,series}` must add up.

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
use support::{FakeLlamaServer, write_scheduler_config};
use tower::ServiceExt;

struct TestServer {
    router: Router,
    scheduler: Arc<Scheduler>,
    // Held so the databases and fake backends outlive the requests.
    _data: tempfile::TempDir,
    _fakes: (FakeLlamaServer, FakeLlamaServer),
}

impl TestServer {
    async fn start() -> Self {
        let fakes = (
            FakeLlamaServer::start().await,
            FakeLlamaServer::start().await,
        );
        let config_file = write_scheduler_config(&fakes.0, &fakes.1);
        let config = Config::load(config_file.path().to_str().unwrap()).unwrap();
        let scheduler = Arc::new(Scheduler::new(config.clone()).await.unwrap());
        let data = tempfile::tempdir().unwrap();
        let state = Arc::new(AppState::new(
            config,
            Arc::clone(&scheduler),
            Arc::new(TokenDb::open(&data.path().join("usage.db")).unwrap()),
            Arc::new(ConformanceHistory::open(&data.path().join("conformance.db")).unwrap()),
        ));
        Self {
            router: api::create_router(state),
            scheduler,
            _data: data,
            _fakes: fakes,
        }
    }

    async fn send(&self, request: Request<Body>) -> (StatusCode, String) {
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let raw = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(raw.to_vec()).unwrap())
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, String) {
        let request = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.send(request).await
    }

    async fn get(&self, path: &str) -> (StatusCode, String) {
        self.send(Request::get(path).body(Body::empty()).unwrap())
            .await
    }

    async fn get_ok(&self, path: &str) -> Value {
        let (status, body) = self.get(path).await;
        assert_eq!(status, StatusCode::OK, "{path}: {body}");
        serde_json::from_str(&body).unwrap()
    }
}

fn chat(model: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "Say hi"}],
        "stream": stream
    })
}

fn series_total(series: &Value, field: &str) -> i64 {
    series["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| point[field].as_i64().unwrap())
        .sum()
}

#[tokio::test]
async fn summary_and_series_add_up_after_ok_and_error_requests() {
    let server = TestServer::start().await;

    // Three successes: chat is 10/5 tokens, legacy completions 5/2.
    for _ in 0..2 {
        let (status, _) = server
            .post("/v1/chat/completions", chat("model-a", false))
            .await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, _) = server
        .post(
            "/v1/completions",
            json!({"model": "model-a", "prompt": "Say hello"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // One error.
    let (status, _) = server
        .post("/v1/chat/completions", chat("no-such-model", false))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // Not inference traffic, so neither may count as an HTTP request.
    server.get_ok("/v1/models").await;
    let (status, _) = server.get("/v1/models/no-such-model").await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let usage_before = server.get_ok("/v1/usage").await;

    let summary = server.get_ok("/v1/metrics/summary?since=1h").await;
    assert_eq!(summary["window_secs"], 3600);
    assert_eq!(summary["requests"], 3);
    assert_eq!(summary["prompt_tokens"], 25);
    assert_eq!(summary["completion_tokens"], 12);
    assert_eq!(summary["http_requests"], 4);
    assert_eq!(summary["errors"], 1);
    assert_eq!(summary["error_rate"], 0.25);
    assert!(summary["latency_ms_p95"].as_f64().is_some());
    let per_model = summary["per_model"].as_array().unwrap();
    assert_eq!(per_model.len(), 1, "the failed model has no usage row");
    assert_eq!(per_model[0]["model"], "model-a");
    assert_eq!(per_model[0]["requests"], 3);

    let series = server.get_ok("/v1/metrics/series?since=1h").await;
    assert_eq!(series["object"], "metrics.series");
    assert_eq!(series["bucket_secs"], 60);
    for field in [
        "requests",
        "prompt_tokens",
        "completion_tokens",
        "http_requests",
        "errors",
    ] {
        assert_eq!(
            series_total(&series, field),
            summary[field].as_i64().unwrap(),
            "series and summary disagree on {field}"
        );
    }

    // The model filter narrows tokens but HTTP outcomes stay global.
    let filtered = server
        .get_ok("/v1/metrics/series?since=1h&model=model-a")
        .await;
    assert_eq!(filtered["model"], "model-a");
    assert_eq!(series_total(&filtered, "completion_tokens"), 12);
    let other = server
        .get_ok("/v1/metrics/series?since=1h&model=model-b")
        .await;
    assert_eq!(series_total(&other, "requests"), 0);
    assert_eq!(series_total(&other, "errors"), 1);

    // /v1/usage keeps its contract: successes only, untouched by metrics reads.
    let usage = server.get_ok("/v1/usage").await;
    assert_eq!(usage, usage_before);
    assert_eq!(usage["object"], "usage");
    assert_eq!(usage["data"]["total_requests"], 3);
    assert_eq!(usage["data"]["total_prompt_tokens"], 25);
    assert_eq!(usage["data"]["total_completion_tokens"], 12);
    assert_eq!(usage["data"]["total_tokens"], 37);

    server.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn streaming_request_is_counted_once_and_passes_through_intact() {
    let server = TestServer::start().await;
    let (status, body) = server
        .post("/v1/chat/completions", chat("model-a", true))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");

    let summary = server.get_ok("/v1/metrics/summary").await;
    assert_eq!(summary["window_secs"], 86_400, "24h is the default window");
    assert_eq!(summary["http_requests"], 1);
    assert_eq!(summary["errors"], 0);

    server.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn empty_database_and_bad_parameters() {
    let server = TestServer::start().await;

    let summary = server.get_ok("/v1/metrics/summary").await;
    assert_eq!(summary["http_requests"], 0);
    assert_eq!(summary["error_rate"], 0.0);
    assert!(summary["tokens_per_sec"].is_null());
    assert!(summary["latency_ms_p95"].is_null());

    for path in [
        "/v1/metrics/summary?since=yesterday",
        "/v1/metrics/series?since=0h",
        "/v1/metrics/series?bucket=fast",
    ] {
        let (status, _) = server.get(path).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
    }

    // Out-of-range buckets are clamped, and the response reports what was used.
    let wide = server.get_ok("/v1/metrics/series?since=1h&bucket=7d").await;
    assert_eq!(wide["bucket_secs"], 3600);
    let narrow = server
        .get_ok("/v1/metrics/series?since=30d&bucket=1s")
        .await;
    assert_eq!(narrow["bucket_secs"], 2592);
    assert!(narrow["data"].as_array().unwrap().len() <= 1002);

    server.scheduler.shutdown().await.unwrap();
}

#[tokio::test]
async fn metrics_page_is_served_and_linked_from_swagger() {
    let server = TestServer::start().await;

    let (status, html) = server.get("/swagger-ui/metrics.html").await;
    assert_eq!(status, StatusCode::OK);
    for asset in ["conformance.css", "metrics.css", "metrics.js"] {
        assert!(html.contains(&format!("\"./{asset}\"")), "{asset}");
        let (status, _) = server.get(&format!("/swagger-ui/{asset}")).await;
        assert_eq!(status, StatusCode::OK, "{asset}");
    }
    assert!(!html.contains("https://"), "the page must not need a CDN");

    let (_, initializer) = server.get("/swagger-ui/swagger-initializer.js").await;
    assert!(initializer.contains("'./metrics.html'"));

    server.scheduler.shutdown().await.unwrap();
}
