pub mod external_openai;
pub mod llama_cpp;
pub mod timings;
pub mod tool_probe;
pub mod vllm;

use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;

use crate::config::ModelConfig;
use crate::errors::RuntimeError;
use crate::types::chat::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Content,
    ContentPart,
};
use crate::types::completions::{CompletionChunk, CompletionRequest, CompletionResponse};
use crate::types::embeddings::{EmbeddingRequest, EmbeddingResponse};
use crate::types::rerank::{RerankRequest, RerankResponse};

/// A prompt whose tokens should be counted by [`Backend::count_prompt_tokens`].
#[derive(Debug, Clone, Copy)]
pub enum TokenCountInput<'a> {
    /// Chat messages and tools, counted after the model's chat template is applied.
    Chat(&'a ChatCompletionRequest),
    /// A raw text prompt (`/v1/completions`).
    Text(&'a str),
}

/// Trait implemented by every inference backend (llama.cpp, vLLM, etc.).
#[async_trait]
pub trait Backend: Send + Sync {
    /// Start the backend process / connect to the remote server.
    async fn load(&self) -> Result<(), RuntimeError>;
    /// Stop the backend and release resources.
    async fn unload(&self) -> Result<(), RuntimeError>;
    /// Return `true` when the backend is ready to accept requests.
    async fn health(&self) -> Result<bool, RuntimeError>;
    /// Non-streaming chat completion.
    async fn chat(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, RuntimeError>;
    /// Streaming chat completion.
    async fn chat_stream(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, RuntimeError>> + Send>>,
        RuntimeError,
    >;
    /// Non-streaming text completion.
    async fn completions(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResponse, RuntimeError>;
    /// Streaming text completion.
    async fn completions_stream(
        &self,
        request: CompletionRequest,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<CompletionChunk, RuntimeError>> + Send>>,
        RuntimeError,
    >;
    /// Embeddings.
    async fn embeddings(
        &self,
        request: EmbeddingRequest,
    ) -> Result<EmbeddingResponse, RuntimeError>;
    /// Rerank (cross-encoder relevance scoring) via llama-server's `--reranking` endpoint.
    async fn rerank(&self, request: RerankRequest) -> Result<RerankResponse, RuntimeError>;
    /// The model id this backend serves.
    fn _name(&self) -> &str;
    /// The engine type (e.g. "llama.cpp").
    fn _backend_type(&self) -> &str;
    /// The base URL for the backend's OpenAI-compatible API.
    fn backend_url(&self) -> &str;
    /// The health-check URL.
    fn _health_url(&self) -> &str;
    /// Return `false` when the backend process has exited unexpectedly.
    async fn process_running(&self) -> bool {
        true
    }
    /// Recent stderr from the backend process during startup (llama.cpp).
    async fn take_startup_stderr(&self) -> String {
        String::new()
    }
    /// Reported llama-server version, if detected.
    async fn server_version(&self) -> Option<String> {
        None
    }
    /// Count the prompt's tokens as the engine would when serving it, without
    /// running inference. Image parts are left out, so for multimodal requests the
    /// result is a lower bound. `None` when the backend cannot tell.
    async fn count_prompt_tokens(&self, _input: TokenCountInput<'_>) -> Option<u32> {
        None
    }
    /// Best-effort raw passthrough to a backend-native diagnostic endpoint
    /// (e.g. llama-server's `/props`). Not part of the OpenAI-compatible
    /// surface; used by the conformance console. Backends that don't expose
    /// anything equivalent should leave the default error in place.
    async fn raw_get(&self, path: &str) -> Result<serde_json::Value, RuntimeError> {
        Err(RuntimeError::InvalidRequest(format!(
            "raw_get not supported by this backend for {path}"
        )))
    }
    /// Best-effort raw passthrough for a backend-native POST endpoint (e.g.
    /// llama-server's `/apply-template`). See `raw_get`.
    async fn raw_post(
        &self,
        path: &str,
        _body: serde_json::Value,
    ) -> Result<serde_json::Value, RuntimeError> {
        Err(RuntimeError::InvalidRequest(format!(
            "raw_post not supported by this backend for {path}"
        )))
    }
}

/// Messages with image parts removed, for token counting: the engines' tokenize
/// endpoints do not report image tokens, and the payloads can be megabytes.
fn messages_without_images(request: &ChatCompletionRequest) -> Vec<ChatMessage> {
    let mut messages = request.messages.clone();
    for message in &mut messages {
        if let Some(Content::Parts(parts)) = &mut message.content {
            parts.retain(|part| !matches!(part, ContentPart::ImageUrl { .. }));
        }
    }
    messages
}

/// Create a concrete backend for the given model id and config.
pub fn create_backend(model_id: &str, config: &ModelConfig) -> Box<dyn Backend> {
    match config.backend.as_str() {
        "llama.cpp" => Box::new(llama_cpp::LlamaCppBackend::new(model_id, config)),
        "vllm" => Box::new(vllm::VllmBackend::new(model_id, config)),
        other => {
            tracing::warn!(
                backend = other,
                "Unknown backend type, falling back to llama.cpp"
            );
            Box::new(llama_cpp::LlamaCppBackend::new(model_id, config))
        }
    }
}
