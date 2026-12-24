//! Messages-specific conformance battery: exercises the real `/v1/messages`
//! handler in-process for tool calls, thinking blocks, and streaming deltas.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use utoipa::ToSchema;

use crate::conformance::inprocess::post_in_process;
use crate::state::AppState;
use crate::types::anthropic::{ContentDelta, ResponseBlock, StreamEvent};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum MessagesCase {
    ToolUse,
    ParallelToolUses,
    ToolUseHistory,
    ThinkingBlock,
    StreamTextDeltas,
    StreamToolUse,
    StreamThinkingDeltas,
}

impl MessagesCase {
    pub fn all() -> [Self; 7] {
        [
            Self::ToolUse,
            Self::ParallelToolUses,
            Self::ToolUseHistory,
            Self::ThinkingBlock,
            Self::StreamTextDeltas,
            Self::StreamToolUse,
            Self::StreamThinkingDeltas,
        ]
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub struct MessagesCaseVerdict {
    pub case: MessagesCase,
    pub pass: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Value>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct MessagesReport {
    pub model: String,
    pub run_at: String,
    pub cases: Vec<MessagesCaseVerdict>,
    pub overall_pass: bool,
}

fn weather_tool() -> Value {
    json!({
        "name": "get_weather",
        "description": "Get current weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
        }
    })
}

fn stream_event_name(event: &StreamEvent) -> &'static str {
    match event {
        StreamEvent::MessageStart { .. } => "message_start",
        StreamEvent::ContentBlockStart { .. } => "content_block_start",
        StreamEvent::ContentBlockDelta { .. } => "content_block_delta",
        StreamEvent::ContentBlockStop { .. } => "content_block_stop",
        StreamEvent::MessageDelta { .. } => "message_delta",
        StreamEvent::MessageStop {} => "message_stop",
        StreamEvent::Ping {} => "ping",
    }
}

/// Parse Anthropic SSE frames and verify the `event:` label matches the
/// payload's `type` field.
pub(crate) fn parse_anthropic_sse(body: &str) -> Result<Vec<(String, StreamEvent)>, String> {
    let mut events = Vec::new();
    for frame in body.split("\n\n") {
        let frame = frame.trim();
        if frame.is_empty() {
            continue;
        }
        let mut label: Option<String> = None;
        let mut data: Option<String> = None;
        for line in frame.lines() {
            if let Some(v) = line.strip_prefix("event:") {
                label = Some(v.trim().to_string());
            } else if let Some(v) = line.strip_prefix("data:") {
                data = Some(v.trim().to_string());
            }
        }
        let label = label.ok_or_else(|| format!("SSE frame missing event label: {frame:?}"))?;
        let data = data.ok_or_else(|| format!("SSE frame missing data: {frame:?}"))?;
        let event: StreamEvent = serde_json::from_str(&data)
            .map_err(|e| format!("invalid Anthropic SSE JSON (event={label}): {e}; data={data}"))?;
        let type_name = stream_event_name(&event);
        if type_name != label {
            return Err(format!(
                "SSE event label '{label}' does not match payload type '{type_name}'"
            ));
        }
        events.push((label, event));
    }
    if events.is_empty() {
        return Err("empty SSE stream".to_string());
    }
    Ok(events)
}

fn event_names(events: &[(String, StreamEvent)]) -> Vec<String> {
    events.iter().map(|(label, _)| label.clone()).collect()
}

fn expect_http_ok(res: &crate::conformance::inprocess::InProcessResponse) -> Result<Value, String> {
    if !res.is_success() {
        return Err(format!(
            "HTTP {} from /v1/messages: {}",
            res.status.as_u16(),
            res.snippet()
        ));
    }
    res.json()
}

fn require_message_shape(json: &Value) -> Result<&Vec<Value>, String> {
    if json["type"] != "message" {
        return Err(format!("response type is not 'message': {json}"));
    }
    json["content"]
        .as_array()
        .ok_or_else(|| format!("response content is not an array: {json}"))
}

fn check_tool_use_json(json: &Value) -> Result<Value, String> {
    if json["stop_reason"] != "tool_use" {
        return Err(format!(
            "expected stop_reason 'tool_use', got {:?}",
            json["stop_reason"]
        ));
    }
    let content = require_message_shape(json)?;
    let tool = content.iter().find(|block| {
        block["type"] == "tool_use"
            && block["name"] == "get_weather"
            && block["input"]
                .as_object()
                .is_some_and(|obj| !obj.is_empty())
    });
    let tool = tool.ok_or_else(|| {
        format!("expected a tool_use block for get_weather with object input: {json}")
    })?;
    Ok(json!({
        "stop_reason": json["stop_reason"],
        "tool_use": tool,
        "usage": json["usage"],
    }))
}

fn check_parallel_tool_uses_json(json: &Value) -> Result<Value, String> {
    if json["stop_reason"] != "tool_use" {
        return Err(format!(
            "expected stop_reason 'tool_use', got {:?}",
            json["stop_reason"]
        ));
    }
    let content = require_message_shape(json)?;
    let tools: Vec<&Value> = content
        .iter()
        .filter(|block| block["type"] == "tool_use" && block["name"] == "get_weather")
        .collect();
    let distinct: BTreeSet<String> = tools
        .iter()
        .filter_map(|block| serde_json::to_string(&block["input"]).ok())
        .collect();
    if tools.len() < 2 || distinct.len() < 2 {
        return Err(format!(
            "expected >=2 distinct get_weather tool_use inputs, got {} blocks / {} distinct: {json}",
            tools.len(),
            distinct.len()
        ));
    }
    Ok(json!({
        "stop_reason": json["stop_reason"],
        "tool_use_count": tools.len(),
        "distinct_inputs": distinct.len(),
        "usage": json["usage"],
    }))
}

fn check_tool_use_history_json(json: &Value) -> Result<Value, String> {
    let content = require_message_shape(json)?;
    let text: String = content
        .iter()
        .filter(|block| block["type"] == "text")
        .filter_map(|block| block["text"].as_str())
        .collect::<Vec<_>>()
        .join("");
    if text.trim().is_empty() {
        return Err(format!(
            "expected non-empty final text after tool_result history: {json}"
        ));
    }
    Ok(json!({
        "stop_reason": json["stop_reason"],
        "text_length": text.len(),
        "usage": json["usage"],
    }))
}

fn check_thinking_block_json(json: &Value) -> Result<Value, String> {
    let content = require_message_shape(json)?;
    let thinking_pos = content.iter().position(|block| {
        block["type"] == "thinking"
            && block["thinking"]
                .as_str()
                .is_some_and(|t| !t.trim().is_empty())
    });
    let Some(thinking_pos) = thinking_pos else {
        return Err(format!(
            "response contained no non-empty thinking block (backend returned no reasoning): {json}"
        ));
    };
    let earlier_content = content[..thinking_pos]
        .iter()
        .any(|block| block["type"] == "text" || block["type"] == "tool_use");
    if earlier_content {
        return Err(format!(
            "thinking block must appear before text/tool_use blocks: {json}"
        ));
    }
    Ok(json!({
        "stop_reason": json["stop_reason"],
        "content_types": content.iter().map(|b| b["type"].clone()).collect::<Vec<_>>(),
        "usage": json["usage"],
    }))
}

fn parse_stream_response(
    res: &crate::conformance::inprocess::InProcessResponse,
) -> Result<Vec<(String, StreamEvent)>, String> {
    if !res.is_success() {
        return Err(format!(
            "HTTP {} from /v1/messages stream: {}",
            res.status.as_u16(),
            res.snippet()
        ));
    }
    if !res.content_type.starts_with("text/event-stream") {
        return Err(format!(
            "expected text/event-stream content-type, got '{}'",
            res.content_type
        ));
    }
    parse_anthropic_sse(&res.body).map_err(|e| format!("{e}; body: {}", res.snippet()))
}

fn check_stream_text_deltas(events: &[(String, StreamEvent)]) -> Result<Value, String> {
    if !matches!(
        events.first().map(|(_, e)| e),
        Some(StreamEvent::MessageStart { .. })
    ) {
        return Err(format!(
            "stream must start with message_start, got {:?}",
            event_names(events)
        ));
    }
    if !matches!(
        events.last().map(|(_, e)| e),
        Some(StreamEvent::MessageStop {})
    ) {
        return Err(format!(
            "stream must end with message_stop, got {:?}",
            event_names(events)
        ));
    }
    let (text_index, start_pos) = events
        .iter()
        .enumerate()
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStart {
                index,
                content_block: ResponseBlock::Text { .. },
            } => Some((*index, pos)),
            _ => None,
        })
        .ok_or_else(|| {
            format!(
                "stream had no text content_block_start; events: {:?}",
                event_names(events)
            )
        })?;
    let stop_pos = events
        .iter()
        .enumerate()
        .skip(start_pos + 1)
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStop { index } if *index == text_index => Some(pos),
            _ => None,
        })
        .ok_or_else(|| format!("text block {text_index} was never stopped"))?;
    let mut text = String::new();
    for (pos, (_, event)) in events.iter().enumerate() {
        if pos <= start_pos || pos >= stop_pos {
            continue;
        }
        if let StreamEvent::ContentBlockDelta {
            index,
            delta: ContentDelta::TextDelta { text: piece },
        } = event
            && *index == text_index
        {
            text.push_str(piece);
        }
    }
    if text.trim().is_empty() {
        return Err(format!(
            "text deltas reconstructed empty text; events: {:?}",
            event_names(events)
        ));
    }
    let delta = events
        .iter()
        .find_map(|(_, event)| match event {
            StreamEvent::MessageDelta { delta, usage } => Some((delta, usage)),
            _ => None,
        })
        .ok_or_else(|| "stream missing message_delta".to_string())?;
    if delta.0.stop_reason.as_deref() != Some("end_turn") {
        return Err(format!(
            "expected message_delta stop_reason 'end_turn', got {:?}",
            delta.0.stop_reason
        ));
    }
    Ok(json!({
        "events": event_names(events),
        "text": text,
        "usage": delta.1,
    }))
}

fn check_stream_tool_use(events: &[(String, StreamEvent)]) -> Result<Value, String> {
    if !matches!(
        events.first().map(|(_, e)| e),
        Some(StreamEvent::MessageStart { .. })
    ) {
        return Err(format!(
            "stream must start with message_start, got {:?}",
            event_names(events)
        ));
    }
    if !matches!(
        events.last().map(|(_, e)| e),
        Some(StreamEvent::MessageStop {})
    ) {
        return Err(format!(
            "stream must end with message_stop, got {:?}",
            event_names(events)
        ));
    }
    let (block_index, start_pos) = events
        .iter()
        .enumerate()
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStart {
                index,
                content_block: ResponseBlock::ToolUse { id, name, .. },
            } if !id.is_empty() && !name.is_empty() => Some((*index, pos)),
            _ => None,
        })
        .ok_or_else(|| {
            format!(
                "stream had no tool_use content_block_start with id/name; events: {:?}",
                event_names(events)
            )
        })?;
    let stop_pos = events
        .iter()
        .enumerate()
        .skip(start_pos + 1)
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStop { index } if *index == block_index => Some(pos),
            _ => None,
        })
        .ok_or_else(|| format!("tool block {block_index} was never stopped"))?;
    let mut args = String::new();
    let mut deltas = 0usize;
    for (pos, (_, event)) in events.iter().enumerate() {
        if pos <= start_pos || pos >= stop_pos {
            continue;
        }
        if let StreamEvent::ContentBlockDelta {
            index,
            delta: ContentDelta::InputJsonDelta { partial_json },
        } = event
            && *index == block_index
        {
            deltas += 1;
            args.push_str(partial_json);
        }
    }
    if deltas == 0 {
        return Err("tool_use stream had no input_json_delta events".to_string());
    }
    let parsed: Value = serde_json::from_str(&args).map_err(|e| {
        format!("tool_use input deltas did not form valid JSON: {e}; args={args:?}")
    })?;
    if !parsed.is_object() {
        return Err(format!("tool_use input is not a JSON object: {parsed}"));
    }
    let delta = events
        .iter()
        .find_map(|(_, event)| match event {
            StreamEvent::MessageDelta { delta, usage } => Some((delta, usage)),
            _ => None,
        })
        .ok_or_else(|| "stream missing message_delta".to_string())?;
    if delta.0.stop_reason.as_deref() != Some("tool_use") {
        return Err(format!(
            "expected message_delta stop_reason 'tool_use', got {:?}",
            delta.0.stop_reason
        ));
    }
    Ok(json!({
        "events": event_names(events),
        "input": parsed,
        "deltas": deltas,
        "usage": delta.1,
    }))
}

fn check_stream_thinking_deltas(events: &[(String, StreamEvent)]) -> Result<Value, String> {
    if !matches!(
        events.first().map(|(_, e)| e),
        Some(StreamEvent::MessageStart { .. })
    ) {
        return Err(format!(
            "stream must start with message_start, got {:?}",
            event_names(events)
        ));
    }
    if !matches!(
        events.last().map(|(_, e)| e),
        Some(StreamEvent::MessageStop {})
    ) {
        return Err(format!(
            "stream must end with message_stop, got {:?}",
            event_names(events)
        ));
    }
    let (block_index, start_pos) = events
        .iter()
        .enumerate()
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStart {
                index,
                content_block: ResponseBlock::Thinking { .. },
            } => Some((*index, pos)),
            _ => None,
        })
        .ok_or_else(|| {
            format!(
                "stream had no thinking content_block_start (backend returned no reasoning): {:?}",
                event_names(events)
            )
        })?;
    let stop_pos = events
        .iter()
        .enumerate()
        .skip(start_pos + 1)
        .find_map(|(pos, (_, event))| match event {
            StreamEvent::ContentBlockStop { index } if *index == block_index => Some(pos),
            _ => None,
        })
        .ok_or_else(|| format!("thinking block {block_index} was never stopped"))?;
    let mut thinking = String::new();
    for (pos, (_, event)) in events.iter().enumerate() {
        if pos <= start_pos || pos >= stop_pos {
            continue;
        }
        if let StreamEvent::ContentBlockDelta {
            index,
            delta: ContentDelta::ThinkingDelta { thinking: piece },
        } = event
            && *index == block_index
        {
            thinking.push_str(piece);
        }
    }
    if thinking.trim().is_empty() {
        return Err(format!(
            "stream had no non-empty thinking_delta events; events: {:?}",
            event_names(events)
        ));
    }
    let delta = events
        .iter()
        .find_map(|(_, event)| match event {
            StreamEvent::MessageDelta { delta, usage } => Some((delta, usage)),
            _ => None,
        })
        .ok_or_else(|| "stream missing message_delta".to_string())?;
    Ok(json!({
        "events": event_names(events),
        "thinking_length": thinking.chars().count(),
        "stop_reason": delta.0.stop_reason,
        "usage": delta.1,
    }))
}

async fn run_case(state: &Arc<AppState>, model: &str, case: MessagesCase) -> MessagesCaseVerdict {
    let outcome: Result<Value, String> = match case {
        MessagesCase::ToolUse => {
            let body = json!({
                "model": model,
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "What is the weather in Pune?"}],
                "tools": [weather_tool()],
                "tool_choice": {"type": "any"}
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => expect_http_ok(&res).and_then(|json| check_tool_use_json(&json)),
                Err(e) => Err(e),
            }
        }
        MessagesCase::ParallelToolUses => {
            let body = json!({
                "model": model,
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "What is the weather in Paris and Tokyo?"}],
                "tools": [weather_tool()],
                "tool_choice": {"type": "any"}
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => {
                    expect_http_ok(&res).and_then(|json| check_parallel_tool_uses_json(&json))
                }
                Err(e) => Err(e),
            }
        }
        MessagesCase::ToolUseHistory => {
            let body = json!({
                "model": model,
                "max_tokens": 256,
                "tools": [weather_tool()],
                "messages": [
                    {"role": "user", "content": "What is the weather in Pune?"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_hist", "name": "get_weather", "input": {"location": "Pune"}}
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_hist", "content": [{"type": "text", "text": "Sunny, 25C"}]}
                        ]
                    }
                ]
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => expect_http_ok(&res).and_then(|json| check_tool_use_history_json(&json)),
                Err(e) => Err(e),
            }
        }
        MessagesCase::ThinkingBlock => {
            let body = json!({
                "model": model,
                "max_tokens": 512,
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "messages": [{"role": "user", "content": "What is 6 * 7? Think it through."}]
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => expect_http_ok(&res).and_then(|json| check_thinking_block_json(&json)),
                Err(e) => Err(e),
            }
        }
        MessagesCase::StreamTextDeltas => {
            let body = json!({
                "model": model,
                "max_tokens": 128,
                "stream": true,
                "messages": [{"role": "user", "content": "Say hello."}]
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => parse_stream_response(&res).and_then(|ev| check_stream_text_deltas(&ev)),
                Err(e) => Err(e),
            }
        }
        MessagesCase::StreamToolUse => {
            let body = json!({
                "model": model,
                "max_tokens": 256,
                "stream": true,
                "messages": [{"role": "user", "content": "What is the weather in Pune?"}],
                "tools": [weather_tool()],
                "tool_choice": {"type": "any"}
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => parse_stream_response(&res).and_then(|ev| check_stream_tool_use(&ev)),
                Err(e) => Err(e),
            }
        }
        MessagesCase::StreamThinkingDeltas => {
            let body = json!({
                "model": model,
                "max_tokens": 512,
                "stream": true,
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "messages": [{"role": "user", "content": "What is 6 * 7? Think it through."}]
            });
            match post_in_process(state, "/v1/messages", &body).await {
                Ok(res) => {
                    parse_stream_response(&res).and_then(|ev| check_stream_thinking_deltas(&ev))
                }
                Err(e) => Err(e),
            }
        }
    };

    match outcome {
        Ok(detail) => MessagesCaseVerdict {
            case,
            pass: true,
            reason: None,
            detail: Some(detail),
        },
        Err(reason) => MessagesCaseVerdict {
            case,
            pass: false,
            reason: Some(reason),
            detail: None,
        },
    }
}

pub async fn run_messages_battery(state: &Arc<AppState>, model: &str) -> MessagesReport {
    let mut cases = Vec::new();
    for case in MessagesCase::all() {
        cases.push(run_case(state, model, case).await);
    }
    let overall_pass = cases.iter().all(|case| case.pass);
    MessagesReport {
        model: model.to_string(),
        run_at: chrono::Utc::now().timestamp().to_string(),
        cases,
        overall_pass,
    }
}
