use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

// ── Request ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct MessagesRequest {
    pub model: String,
    /// Max tokens to generate (required by Anthropic API).
    pub max_tokens: u32,
    pub messages: Vec<Message>,
    /// System prompt (string or array of text blocks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<SystemPrompt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDefinition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
}

/// Extended thinking configuration. `budget_tokens` is accepted but not
/// enforced by Switchboard.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingConfig {
    Enabled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        budget_tokens: Option<u32>,
    },
    Disabled {},
}

/// System prompt: either a plain string or an array of text blocks.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<SystemBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct SystemBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct Message {
    pub role: Role,
    /// Message content: string or array of content blocks.
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// Anthropic message content can be a plain string or an array of typed blocks.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

/// Content blocks in a message.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<ToolResultContent>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    Image {
        source: ImageSource,
    },
}

/// `tool_result.content` may be a plain string or an array of blocks.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Blocks(Vec<ToolResultBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolResultBlock {
    Text { text: String },
    Image { source: ImageSource },
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ImageSource {
    #[serde(rename = "type")]
    pub source_type: String,
    pub media_type: String,
    pub data: String,
}

/// Tool definition in Anthropic format.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: serde_json::Value,
}

/// Tool choice configuration.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    Auto {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    Any {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
    Tool {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        disable_parallel_tool_use: Option<bool>,
    },
}

impl ToolChoice {
    fn disable_parallel_tool_use(&self) -> Option<bool> {
        match self {
            ToolChoice::Auto {
                disable_parallel_tool_use,
            }
            | ToolChoice::Any {
                disable_parallel_tool_use,
            }
            | ToolChoice::Tool {
                disable_parallel_tool_use,
                ..
            } => *disable_parallel_tool_use,
        }
    }
}

// ── Response ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: String,
    pub role: Role,
    pub content: Vec<ResponseBlock>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

// ── Streaming events ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    MessageStart {
        message: MessagesResponse,
    },
    ContentBlockStart {
        index: usize,
        content_block: ResponseBlock,
    },
    ContentBlockDelta {
        index: usize,
        delta: ContentDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDeltaBody,
        usage: Usage,
    },
    MessageStop {},
    Ping {},
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentDelta {
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageDeltaBody {
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
}

// ── Conversion helpers ───────────────────────────────────────────────────────

use crate::types::StopSequence;
use crate::types::chat::{
    ChatCompletionRequest, ChatMessage, Content, FunctionDefinition, Role as OpenAIRole,
    Tool as OpenAITool,
};
use crate::types::{FunctionCall, ToolCall};

/// Extract system prompt text from the Anthropic system field.
fn extract_system_text(system: &SystemPrompt) -> String {
    match system {
        SystemPrompt::Text(s) => s.clone(),
        SystemPrompt::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.block_type == "text" {
                    Some(b.text.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

fn tool_result_text(content: Option<&ToolResultContent>) -> String {
    match content {
        None => String::new(),
        Some(ToolResultContent::Text(s)) => s.clone(),
        Some(ToolResultContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(|b| match b {
                ToolResultBlock::Text { text } => Some(text.as_str()),
                ToolResultBlock::Image { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn content_text(content: Option<&Content>) -> String {
    match content {
        None => String::new(),
        Some(Content::Text(s)) => s.clone(),
        Some(Content::Parts(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                crate::types::chat::ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

/// Convert an Anthropic MessagesRequest to an OpenAI ChatCompletionRequest.
pub fn to_openai_request(req: &MessagesRequest) -> ChatCompletionRequest {
    let mut messages = Vec::new();

    // System prompt → system message
    if let Some(system) = &req.system {
        messages.push(ChatMessage {
            role: OpenAIRole::System,
            content: Some(Content::Text(extract_system_text(system))),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    for msg in &req.messages {
        match &msg.content {
            MessageContent::Text(text) => {
                messages.push(ChatMessage {
                    role: match msg.role {
                        Role::User => OpenAIRole::User,
                        Role::Assistant => OpenAIRole::Assistant,
                    },
                    content: Some(Content::Text(text.clone())),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            MessageContent::Blocks(blocks) => match msg.role {
                Role::User => {
                    // User blocks: text blocks in one message, tool_results each become tool messages
                    let mut text_parts = Vec::new();
                    for block in blocks {
                        match block {
                            ContentBlock::Text { text } => text_parts.push(text.as_str()),
                            ContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                ..
                            } => {
                                messages.push(ChatMessage {
                                    role: OpenAIRole::Tool,
                                    content: Some(Content::Text(tool_result_text(
                                        content.as_ref(),
                                    ))),
                                    name: None,
                                    tool_calls: None,
                                    tool_call_id: Some(tool_use_id.clone()),
                                    reasoning_content: None,
                                });
                            }
                            ContentBlock::Image { .. }
                            | ContentBlock::ToolUse { .. }
                            | ContentBlock::Thinking { .. } => {}
                        }
                    }
                    if !text_parts.is_empty() {
                        messages.push(ChatMessage {
                            role: OpenAIRole::User,
                            content: Some(Content::Text(text_parts.join("\n"))),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                        });
                    }
                }
                Role::Assistant => {
                    // Assistant blocks: text in content, tool_uses in tool_calls,
                    // thinking blocks in reasoning_content.
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for block in blocks {
                        match block {
                            ContentBlock::Text { text } => text_parts.push(text.as_str()),
                            ContentBlock::Thinking { thinking, .. } => {
                                thinking_parts.push(thinking.as_str())
                            }
                            ContentBlock::ToolUse { id, name, input } => {
                                let index = tool_calls.len();
                                tool_calls.push(ToolCall {
                                    index: Some(index),
                                    id: id.clone(),
                                    r#type: "function".to_string(),
                                    function: FunctionCall {
                                        name: name.clone(),
                                        arguments: serde_json::to_string(input)
                                            .unwrap_or_else(|_| "{}".to_string()),
                                    },
                                });
                            }
                            ContentBlock::ToolResult { .. } | ContentBlock::Image { .. } => {}
                        }
                    }
                    messages.push(ChatMessage {
                        role: OpenAIRole::Assistant,
                        content: if text_parts.is_empty() {
                            None
                        } else {
                            Some(Content::Text(text_parts.join("\n")))
                        },
                        name: None,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        tool_call_id: None,
                        reasoning_content: if thinking_parts.is_empty() {
                            None
                        } else {
                            Some(thinking_parts.join("\n"))
                        },
                    });
                }
            },
        }
    }

    let chat_template_kwargs = req.thinking.as_ref().map(|thinking| match thinking {
        ThinkingConfig::Enabled { .. } => serde_json::json!({ "enable_thinking": true }),
        ThinkingConfig::Disabled {} => serde_json::json!({ "enable_thinking": false }),
    });
    let parallel_tool_calls = match req
        .tool_choice
        .as_ref()
        .and_then(ToolChoice::disable_parallel_tool_use)
    {
        Some(true) => Some(false),
        _ => None,
    };

    ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        n: None,
        stream: req.stream,
        stop: req.stop_sequences.as_ref().map(|s| {
            if s.len() == 1 {
                StopSequence::Single(s[0].clone())
            } else {
                StopSequence::Multiple(s.clone())
            }
        }),
        max_tokens: Some(req.max_tokens),
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        user: None,
        tools: req.tools.as_ref().map(|tools| {
            tools
                .iter()
                .map(|t| OpenAITool {
                    r#type: "function".to_string(),
                    function: FunctionDefinition {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: Some(t.input_schema.clone()),
                        strict: None,
                    },
                })
                .collect()
        }),
        tool_choice: req.tool_choice.as_ref().map(|tc| match tc {
            ToolChoice::Auto { .. } => serde_json::json!("auto"),
            ToolChoice::Any { .. } => serde_json::json!({ "type": "required" }),
            ToolChoice::Tool { name, .. } => serde_json::json!({
                "type": "function",
                "function": { "name": name }
            }),
        }),
        parallel_tool_calls,
        seed: None,
        response_format: None,
        grammar: None,
        json_schema: None,
        chat_template_kwargs,
        stream_options: None,
    }
}

/// Convert an OpenAI ChatCompletionResponse to an Anthropic MessagesResponse.
pub fn to_anthropic_response(
    model: &str,
    resp: &crate::types::chat::ChatCompletionResponse,
) -> MessagesResponse {
    let choice = resp.choices.first();
    let message = choice.map(|c| &c.message);

    let mut content_blocks = Vec::new();

    if let Some(msg) = message {
        let text_str = content_text(msg.content.as_ref());
        let reasoning = msg.reasoning_content.as_deref().filter(|r| !r.is_empty());

        if let Some(reasoning) = reasoning {
            content_blocks.push(ResponseBlock::Thinking {
                thinking: reasoning.to_string(),
                signature: String::new(),
            });
        }

        // The runtime promotes reasoning into content when the model exhausts
        // the budget while thinking; do not emit the same text twice.
        let promoted_duplicate = reasoning.is_some_and(|r| text_str == r);
        if !promoted_duplicate && !text_str.is_empty() {
            content_blocks.push(ResponseBlock::Text { text: text_str });
        }

        // Tool calls
        if let Some(tool_calls) = &msg.tool_calls {
            for tc in tool_calls {
                let input: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
                content_blocks.push(ResponseBlock::ToolUse {
                    id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    input,
                });
            }
        }
    }

    // Map finish_reason to Anthropic stop_reason
    let stop_reason = choice
        .and_then(|c| c.finish_reason.as_deref())
        .map(map_finish_reason);

    MessagesResponse {
        id: resp.id.clone(),
        response_type: "message".to_string(),
        role: Role::Assistant,
        content: content_blocks,
        model: model.to_string(),
        stop_reason,
        stop_sequence: None,
        usage: Usage {
            input_tokens: resp.usage.prompt_tokens,
            output_tokens: resp.usage.completion_tokens,
        },
    }
}

pub(crate) fn map_finish_reason(reason: &str) -> String {
    match reason {
        "stop" => "end_turn".to_string(),
        "length" => "max_tokens".to_string(),
        "tool_calls" => "tool_use".to_string(),
        other => other.to_string(),
    }
}

/// Map an Anthropic stop_reason back to OpenAI finish_reason.
pub fn map_stop_reason_to_finish(reason: &str) -> String {
    match reason {
        "end_turn" => "stop".to_string(),
        "max_tokens" => "length".to_string(),
        "tool_use" => "tool_calls".to_string(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Usage as ChatUsage;
    use crate::types::chat::{
        ChatChoice, ChatCompletionResponse, ChatMessage, Content, Role as OpenAIRole,
    };

    fn request(body: serde_json::Value) -> MessagesRequest {
        serde_json::from_value(body).unwrap()
    }

    fn response_with(msg: ChatMessage, finish_reason: &str) -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "chatcmpl_1".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "m".to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: msg,
                finish_reason: Some(finish_reason.to_string()),
            }],
            usage: ChatUsage {
                prompt_tokens: 11,
                completion_tokens: 7,
                total_tokens: 18,
            },
            system_fingerprint: None,
        }
    }

    #[test]
    fn thinking_request_maps_to_chat_template_kwargs() {
        let req = request(serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 128}
        }));
        let openai = to_openai_request(&req);
        assert_eq!(
            openai.chat_template_kwargs,
            Some(serde_json::json!({"enable_thinking": true}))
        );

        let disabled = request(serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"}
        }));
        assert_eq!(
            to_openai_request(&disabled).chat_template_kwargs,
            Some(serde_json::json!({"enable_thinking": false}))
        );
    }

    #[test]
    fn disable_parallel_tool_use_maps_to_openai_parallel_tool_calls_false() {
        let req = request(serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}
        }));
        let openai = to_openai_request(&req);
        assert_eq!(openai.parallel_tool_calls, Some(false));
        assert_eq!(openai.tool_choice, Some(serde_json::json!("auto")));
    }

    #[test]
    fn assistant_tool_use_and_thinking_history_convert() {
        let req = request(serde_json::json!({
            "model": "m",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "need weather"},
                        {"type": "text", "text": "Checking."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                            {"type": "text", "text": "Sunny"},
                            {"type": "text", "text": "25C"}
                        ], "is_error": true}
                    ]
                }
            ]
        }));
        let openai = to_openai_request(&req);
        assert_eq!(openai.messages.len(), 3);
        let assistant = &openai.messages[1];
        assert_eq!(assistant.role, OpenAIRole::Assistant);
        assert_eq!(assistant.reasoning_content.as_deref(), Some("need weather"));
        assert_eq!(content_text(assistant.content.as_ref()), "Checking.");
        let calls = assistant.tool_calls.as_ref().expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city": "Paris"})
        );

        let tool = &openai.messages[2];
        assert_eq!(tool.role, OpenAIRole::Tool);
        assert_eq!(tool.tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(content_text(tool.content.as_ref()), "Sunny\n25C");
    }

    #[test]
    fn response_includes_thinking_before_text_and_tool_use() {
        let resp = response_with(
            ChatMessage {
                role: OpenAIRole::Assistant,
                content: Some(Content::Text("Calling".to_string())),
                name: None,
                tool_calls: Some(vec![ToolCall {
                    index: None,
                    id: "call_1".to_string(),
                    r#type: "function".to_string(),
                    function: FunctionCall {
                        name: "get_weather".to_string(),
                        arguments: "{\"city\":\"Paris\"}".to_string(),
                    },
                }]),
                tool_call_id: None,
                reasoning_content: Some("thinking...".to_string()),
            },
            "tool_calls",
        );
        let out = to_anthropic_response("m", &resp);
        assert_eq!(out.stop_reason.as_deref(), Some("tool_use"));
        assert_eq!(out.content.len(), 3);
        assert!(matches!(
            &out.content[0],
            ResponseBlock::Thinking { thinking, signature } if thinking == "thinking..." && signature.is_empty()
        ));
        assert!(matches!(&out.content[1], ResponseBlock::Text { text } if text == "Calling"));
        assert!(
            matches!(&out.content[2], ResponseBlock::ToolUse { name, .. } if name == "get_weather")
        );
    }

    #[test]
    fn promoted_reasoning_does_not_duplicate_as_text() {
        let resp = response_with(
            ChatMessage {
                role: OpenAIRole::Assistant,
                content: Some(Content::Text("Rust is fast.".to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: Some("Rust is fast.".to_string()),
            },
            "stop",
        );
        let out = to_anthropic_response("m", &resp);
        assert_eq!(out.content.len(), 1);
        assert!(matches!(
            &out.content[0],
            ResponseBlock::Thinking { thinking, .. } if thinking == "Rust is fast."
        ));
    }

    #[test]
    fn response_usage_and_stop_reason_map() {
        let resp = response_with(
            ChatMessage {
                role: OpenAIRole::Assistant,
                content: Some(Content::Text("hi".to_string())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            "length",
        );
        let out = to_anthropic_response("m", &resp);
        assert_eq!(out.stop_reason.as_deref(), Some("max_tokens"));
        assert_eq!(out.usage.input_tokens, 11);
        assert_eq!(out.usage.output_tokens, 7);
    }
}
