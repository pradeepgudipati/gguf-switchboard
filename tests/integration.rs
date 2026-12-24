use gguf_switchboard::config::{Config, ModelsRegistry};
use gguf_switchboard::types::audio::{SpeechRequest, TranscriptionRequest};
use gguf_switchboard::types::chat::{ChatCompletionRequest, ChatMessage, Content, Role};
use gguf_switchboard::types::completions::{CompletionRequest, Prompt};
use gguf_switchboard::types::embeddings::{EmbeddingInput, EmbeddingRequest};
use gguf_switchboard::types::responses::{ResponseInput, ResponseRequest};
use gguf_switchboard::types::{ListModelsResponse, ModelInfo, Usage};
use std::path::Path;

fn write_test_gguf(path: &Path, architecture: &str) {
    let mut buf = Vec::new();
    buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count > 0 required for loadable GGUFs
    buf.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(architecture.len() as u64).to_le_bytes());
    buf.extend_from_slice(architecture.as_bytes());
    std::fs::write(path, buf).unwrap();
}

#[test]
fn swagger_and_conformance_console_use_product_brand_assets() {
    let initializer = include_str!("../swagger-ui-overrides/swagger-initializer.js");
    let conformance = include_str!("../swagger-ui-overrides/conformance.html");
    let css = include_str!("../swagger-ui-overrides/conformance.css");

    assert!(initializer.contains("'./gguf-switchboard-logo-on-dark.svg'"));
    assert!(initializer.contains("'./gguf-switchboard-mark.svg'"));
    assert!(conformance.contains("\"./gguf-switchboard-logo-on-dark.svg\""));
    assert!(conformance.contains("\"./gguf-switchboard-mark.svg\""));
    assert!(!initializer.contains("./brand/"));
    assert!(!conformance.contains("./brand/"));
    assert!(css.contains("--brand-font"));
}

#[test]
fn test_config_load_from_str() {
    let toml = r#"
bind = "127.0.0.1:8080"
startup_timeout = 30
idle_timeout = 300
default_backend = "llama.cpp"

[models.test-model]
backend = "llama.cpp"
display_name = "Test Model"
command = "/usr/bin/echo"
args = ["hello"]
backend_url = "http://127.0.0.1:9999/v1"
health_url = "http://127.0.0.1:9999/health"
priority = true
"#;

    // Write temp file and load. Uses an isolated directory (not the shared
    // temp root): Config::resolve_models auto-loads a sibling models.toml,
    // and a stray one in the shared temp dir would hijack the inline model.
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("test-gguf-switchboard-config.toml");
    std::fs::write(&path, toml).unwrap();

    let config = Config::load(path.to_str().unwrap()).unwrap();
    assert_eq!(config.bind, "127.0.0.1:8080");
    assert_eq!(config.startup_timeout, 30);
    assert_eq!(config.idle_timeout, 300);
    assert_eq!(config.default_backend, "llama.cpp");
    assert_eq!(config.models.len(), 1);

    let model = config.models.get("test-model").unwrap();
    assert_eq!(model.display_name, "Test Model");
    assert_eq!(model.command, "/usr/bin/echo");
    assert_eq!(model.args, vec!["hello"]);
    assert!(model.priority);

    assert_eq!(config.priority_model_id(), Some("test-model".to_string()));
}

#[test]
fn test_config_rejects_empty_models() {
    let toml = r#"
bind = "127.0.0.1:8080"
default_backend = "llama.cpp"
"#;

    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("test-gguf-switchboard-empty.toml");
    std::fs::write(&path, toml).unwrap();

    let result = Config::load(path.to_str().unwrap());
    assert!(result.is_err());
}

#[test]
fn test_chat_request_serialization() {
    let request = ChatCompletionRequest {
        model: "test-model".to_string(),
        messages: vec![ChatMessage {
            role: Role::User,
            content: Some(Content::Text("Hello".to_string())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }],
        temperature: Some(0.7),
        top_p: None,
        n: None,
        stream: Some(false),
        stop: None,
        max_tokens: Some(100),
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        user: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        seed: None,
        response_format: None,
        grammar: None,
        json_schema: None,
        chat_template_kwargs: None,
        stream_options: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"model\":\"test-model\""));
    assert!(json.contains("\"role\":\"user\""));
    assert!(json.contains("\"content\":\"Hello\""));
    assert!(json.contains("\"max_tokens\":100"));

    // Round-trip
    let deserialized: ChatCompletionRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.model, "test-model");
    assert_eq!(deserialized.max_tokens, Some(100));
}

#[test]
fn test_completion_request_serialization() {
    let request = CompletionRequest {
        model: "test-model".to_string(),
        prompt: Prompt::Single("fn main() {".to_string()),
        suffix: None,
        max_tokens: Some(256),
        temperature: Some(0.2),
        top_p: None,
        n: None,
        stream: None,
        logprobs: None,
        echo: None,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        best_of: None,
        logit_bias: None,
        user: None,
        seed: None,
        stream_options: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"prompt\":\"fn main() {\""));
    assert!(json.contains("\"max_tokens\":256"));
}

#[test]
fn test_embedding_request_serialization() {
    let request = EmbeddingRequest {
        model: "test-model".to_string(),
        input: EmbeddingInput::Multiple(vec!["hello".to_string(), "world".to_string()]),
        encoding_format: "float".to_string(),
        dimensions: None,
        user: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"input\":[\"hello\",\"world\"]"));
}

#[test]
fn test_chat_swagger_example_deserialization() {
    let example = r#"{
        "model": "gemma-4-e4b",
        "messages": [{"role": "user", "content": "Is Rust faster than Python for backend services? Explain briefly."}],
        "max_tokens": 2048,
        "stream": false
    }"#;

    let request: ChatCompletionRequest = serde_json::from_str(example).unwrap();
    assert_eq!(request.model, "gemma-4-e4b");
    assert_eq!(request.messages.len(), 1);
    assert_eq!(request.max_tokens, Some(2048));
    assert_eq!(request.stream, Some(false));
}

#[test]
fn test_completion_swagger_example_deserialization() {
    let example = r#"{
        "model": "gemma-4-e4b",
        "prompt": "Say hello in one sentence.",
        "max_tokens": 512
    }"#;

    let request: CompletionRequest = serde_json::from_str(example).unwrap();
    assert_eq!(request.model, "gemma-4-e4b");
    assert!(
        matches!(request.prompt, Prompt::Single(ref text) if text == "Say hello in one sentence.")
    );
    assert_eq!(request.max_tokens, Some(512));
}

#[test]
fn test_embedding_swagger_example_deserialization() {
    let example = r#"{
        "model": "gemma-4-e4b",
        "input": "The quick brown fox jumps over the lazy dog."
    }"#;

    let request: EmbeddingRequest = serde_json::from_str(example).unwrap();
    assert_eq!(request.model, "gemma-4-e4b");
    assert!(matches!(
        request.input,
        EmbeddingInput::Single(ref text) if text == "The quick brown fox jumps over the lazy dog."
    ));
}

#[test]
fn test_response_request_serialization() {
    let request = ResponseRequest {
        model: "gemma-4-e4b".to_string(),
        input: ResponseInput::Text("What is the capital of France?".to_string()),
        instructions: Some("Answer concisely in one sentence.".to_string()),
        temperature: None,
        top_p: None,
        max_output_tokens: Some(512),
        stream: Some(false),
        tools: None,
        tool_choice: None,
        response_format: None,
        grammar: None,
        user: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"model\":\"gemma-4-e4b\""));
    assert!(json.contains("\"input\":\"What is the capital of France?\""));
    assert!(json.contains("\"instructions\":\"Answer concisely in one sentence.\""));
    assert!(json.contains("\"max_output_tokens\":512"));

    let deserialized: ResponseRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.model, "gemma-4-e4b");
    assert_eq!(deserialized.max_output_tokens, Some(512));
}

#[test]
fn test_response_swagger_example_deserialization() {
    let example = r#"{
        "model": "gemma-4-e4b",
        "input": "What is the capital of France?",
        "instructions": "Answer concisely in one sentence.",
        "max_output_tokens": 512,
        "stream": false
    }"#;

    let request: ResponseRequest = serde_json::from_str(example).unwrap();
    assert_eq!(request.model, "gemma-4-e4b");
    assert!(
        matches!(request.input, ResponseInput::Text(ref text) if text == "What is the capital of France?")
    );
    assert_eq!(
        request.instructions.as_deref(),
        Some("Answer concisely in one sentence.")
    );
}

#[test]
fn test_transcription_request_serialization() {
    let request = TranscriptionRequest {
        model: "gemma-4-e4b".to_string(),
        file: "sample.wav".to_string(),
        response_format: Some("json".to_string()),
        language: Some("en".to_string()),
        prompt: None,
        temperature: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"file\":\"sample.wav\""));
    assert!(json.contains("\"response_format\":\"json\""));

    let deserialized: TranscriptionRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(deserialized.file, "sample.wav");
}

#[test]
fn test_speech_request_serialization() {
    let request = SpeechRequest {
        model: "gemma-4-e4b".to_string(),
        input: "Hello from the GGUF Switchboard speech API.".to_string(),
        voice: Some("alloy".to_string()),
        response_format: Some("mp3".to_string()),
        speed: None,
    };

    let json = serde_json::to_string(&request).unwrap();
    assert!(json.contains("\"voice\":\"alloy\""));
    assert!(json.contains("\"response_format\":\"mp3\""));

    let deserialized: SpeechRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(
        deserialized.input,
        "Hello from the GGUF Switchboard speech API."
    );
}

#[test]
fn test_model_info_serialization() {
    let model = ModelInfo::new("local-gemma-code");
    assert_eq!(model.id, "local-gemma-code");
    assert_eq!(model.object, "model");
    assert_eq!(model.owned_by, "local");

    let response = ListModelsResponse::new(vec![model]);
    assert_eq!(response.object, "list");
    assert_eq!(response.data.len(), 1);
    assert_eq!(response.data[0].id, "local-gemma-code");
}

#[test]
fn test_usage_serialization() {
    let usage = Usage {
        prompt_tokens: 10,
        completion_tokens: 20,
        total_tokens: 30,
    };
    let json = serde_json::to_string(&usage).unwrap();
    assert!(json.contains("\"prompt_tokens\":10"));
    assert!(json.contains("\"total_tokens\":30"));
}

#[test]
fn test_models_registry_discover_and_expand() {
    let dir = std::env::temp_dir().join("gguf-switchboard-discover-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_test_gguf(&dir.join("Qwen3.5-9B-Q4_K_M.gguf"), "qwen2");
    write_test_gguf(&dir.join("gemma-3-4b.gguf"), "gemma");

    let registry = ModelsRegistry::discover(dir.to_str().unwrap()).unwrap();
    assert_eq!(registry.models.len(), 2);
    assert!(registry.models.iter().any(|m| m.alias == "qwen3.5-9b"));
    assert!(registry.models.iter().any(|m| m.alias == "gemma-3-4b"));

    let expanded = registry.expand("llama.cpp", 12, None).unwrap();
    assert_eq!(expanded.len(), 2);
    assert!(expanded.contains_key("qwen3.5-9b"));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_config_loads_models_file() {
    let dir = std::env::temp_dir().join("gguf-switchboard-models-file-test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_test_gguf(&dir.join("demo.gguf"), "llama");

    let models_toml = format!(
        r#"
[defaults]
models_dir = "{}"
llama_server = "/usr/bin/echo"
base_port = 9100
context_size = 2048

[[models]]
alias = "demo"
file = "demo.gguf"
display_name = "Demo Model"
priority = true
"#,
        // Escape backslashes so Windows paths stay valid TOML basic strings.
        dir.to_string_lossy().replace('\\', "\\\\")
    );

    let config_toml = r#"
bind = "127.0.0.1:8080"
default_backend = "llama.cpp"
models_file = "models.toml"
"#;

    let config_path = dir.join("config.toml");
    let models_path = dir.join("models.toml");
    std::fs::write(&config_path, config_toml).unwrap();
    std::fs::write(&models_path, models_toml).unwrap();

    let config = Config::load(config_path.to_str().unwrap()).unwrap();
    assert_eq!(config.models.len(), 1);
    let model = config.models.get("demo").unwrap();
    assert_eq!(model.display_name, "Demo Model");
    assert_eq!(model.command, "/usr/bin/echo");
    assert!(model.args.contains(&"9100".to_string()));
    assert!(model.priority);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_chat_request_forwards_grammar_and_response_format() {
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_object", "schema": {"type": "object"}},
        "grammar": "root ::= \"a\"",
        "json_schema": {"type": "object"}
    });
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let out = serde_json::to_value(&request).unwrap();
    assert_eq!(out["response_format"]["type"], "json_object");
    assert_eq!(out["response_format"]["schema"]["type"], "object");
    assert_eq!(out["grammar"], "root ::= \"a\"");
    assert_eq!(out["json_schema"]["type"], "object");
}

#[test]
fn test_responses_request_accepts_grammar() {
    let body = serde_json::json!({"model": "m", "input": "hi", "grammar": "root ::= \"a\""});
    let request: ResponseRequest = serde_json::from_value(body).unwrap();
    assert_eq!(request.grammar.as_deref(), Some("root ::= \"a\""));
}
