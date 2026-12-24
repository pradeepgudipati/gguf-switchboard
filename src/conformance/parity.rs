//! OpenAI ↔ Anthropic parity battery: runs equivalent requests through the
//! real `/v1/chat/completions` and `/v1/messages` handlers for the same
//! managed model and compares normalized semantic outcomes.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use utoipa::ToSchema;

use crate::conformance::inprocess::{InProcessResponse, post_in_process};
use crate::conformance::messages::parse_anthropic_sse;
use crate::state::AppState;
use crate::types::anthropic::{ContentDelta, ResponseBlock, StreamEvent, map_finish_reason};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParityCase {
    ToolUse,
    Thinking,
    StreamText,
    StreamToolUse,
    StreamThinking,
}

impl ParityCase {
    pub fn all() -> [Self; 5] {
        [
            Self::ToolUse,
            Self::Thinking,
            Self::StreamText,
            Self::StreamToolUse,
            Self::StreamThinking,
        ]
    }

    pub fn is_stream(self) -> bool {
        matches!(
            self,
            Self::StreamText | Self::StreamToolUse | Self::StreamThinking
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct NormalizedToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ToSchema)]
pub struct NormalizedOutcome {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub thinking_present: bool,
    pub tool_calls: Vec<NormalizedToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ParityCaseResult {
    pub case: ParityCase,
    pub pass: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai: Option<NormalizedOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic: Option<NormalizedOutcome>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ParityReport {
    pub model: String,
    pub run_at: String,
    pub cases: Vec<ParityCaseResult>,
    pub overall_pass: bool,
}

fn normalize_text(text: &str) -> Option<String> {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!collapsed.is_empty()).then_some(collapsed)
}

fn normalize_tool_calls(mut calls: Vec<NormalizedToolCall>) -> Vec<NormalizedToolCall> {
    calls.sort_by(|a, b| {
        (a.name.as_str(), a.arguments.to_string()).cmp(&(b.name.as_str(), b.arguments.to_string()))
    });
    calls
}

fn parse_arguments(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn normalize_openai_response(json: &Value) -> Result<NormalizedOutcome, String> {
    let choice = json["choices"]
        .as_array()
        .and_then(|choices| choices.first())
        .ok_or_else(|| format!("OpenAI response has no choices: {json}"))?;
    let message = &choice["message"];
    let content = match &message["content"] {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    let reasoning = message["reasoning_content"].as_str().unwrap_or("");
    let thinking_present = !reasoning.trim().is_empty();
    let text = if reasoning.is_empty() || content != reasoning {
        normalize_text(&content)
    } else {
        // Promoted reasoning duplicated into content by the runtime.
        None
    };
    let tool_calls = message["tool_calls"]
        .as_array()
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    let name = call["function"]["name"].as_str()?.to_string();
                    let args = call["function"]["arguments"].as_str().unwrap_or("{}");
                    Some(NormalizedToolCall {
                        name,
                        arguments: parse_arguments(args),
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let stop_reason = choice["finish_reason"].as_str().map(map_finish_reason);
    Ok(NormalizedOutcome {
        text,
        thinking_present,
        tool_calls: normalize_tool_calls(tool_calls),
        stop_reason,
    })
}

fn normalize_anthropic_response(json: &Value) -> Result<NormalizedOutcome, String> {
    let content = json["content"]
        .as_array()
        .ok_or_else(|| format!("Anthropic response has no content array: {json}"))?;
    let mut text = String::new();
    let mut thinking_present = false;
    let mut tool_calls = Vec::new();
    for block in content {
        match block["type"].as_str() {
            Some("text") => {
                if let Some(t) = block["text"].as_str() {
                    text.push_str(t);
                }
            }
            Some("thinking") => {
                if block["thinking"]
                    .as_str()
                    .is_some_and(|t| !t.trim().is_empty())
                {
                    thinking_present = true;
                }
            }
            Some("tool_use") => {
                if let Some(name) = block["name"].as_str() {
                    tool_calls.push(NormalizedToolCall {
                        name: name.to_string(),
                        arguments: block["input"].clone(),
                    });
                }
            }
            _ => {}
        }
    }
    Ok(NormalizedOutcome {
        text: normalize_text(&text),
        thinking_present,
        tool_calls: normalize_tool_calls(tool_calls),
        stop_reason: json["stop_reason"].as_str().map(str::to_string),
    })
}

#[derive(Default)]
struct OpenAiStreamReconstruction {
    content: String,
    reasoning: String,
    tools: BTreeMap<usize, (String, String)>,
    finish_reason: Option<String>,
}

fn reconstruct_openai_stream(body: &str) -> Result<NormalizedOutcome, String> {
    let mut recon = OpenAiStreamReconstruction::default();
    let mut saw_frame = false;
    for frame in body.split("\n\n") {
        let frame = frame.trim();
        if frame.is_empty() {
            continue;
        }
        let data = frame
            .lines()
            .find_map(|line| line.strip_prefix("data:").map(str::trim))
            .ok_or_else(|| format!("OpenAI SSE frame missing data line: {frame:?}"))?;
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data)
            .map_err(|e| format!("invalid OpenAI SSE JSON: {e}; data={data}"))?;
        saw_frame = true;
        let Some(choice) = chunk["choices"].as_array().and_then(|c| c.first()) else {
            // Usage-only trailing chunk.
            continue;
        };
        let delta = &choice["delta"];
        if let Some(reasoning) = delta["reasoning_content"].as_str()
            && !reasoning.is_empty()
        {
            recon.reasoning.push_str(reasoning);
        }
        if let Some(content) = delta["content"].as_str()
            && !content.is_empty()
            && delta["reasoning_content"].as_str() != Some(content)
        {
            recon.content.push_str(content);
        }
        if let Some(tool_calls) = delta["tool_calls"].as_array() {
            for call in tool_calls {
                let index = call["index"].as_u64().unwrap_or(0) as usize;
                let state = recon.tools.entry(index).or_default();
                if let Some(name) = call["function"]["name"].as_str()
                    && !name.is_empty()
                {
                    state.0 = name.to_string();
                }
                if let Some(args) = call["function"]["arguments"].as_str()
                    && !args.is_empty()
                {
                    state.1.push_str(args);
                }
            }
        }
        if let Some(finish_reason) = choice["finish_reason"].as_str() {
            recon.finish_reason = Some(map_finish_reason(finish_reason));
        }
    }
    if !saw_frame {
        return Err(format!("OpenAI stream contained no data chunks: {body:?}"));
    }
    let tool_calls = recon
        .tools
        .into_values()
        .map(|(name, args)| NormalizedToolCall {
            name,
            arguments: parse_arguments(&args),
        })
        .collect();
    Ok(NormalizedOutcome {
        text: normalize_text(&recon.content),
        thinking_present: !recon.reasoning.trim().is_empty(),
        tool_calls: normalize_tool_calls(tool_calls),
        stop_reason: recon.finish_reason,
    })
}

fn reconstruct_anthropic_stream(body: &str) -> Result<NormalizedOutcome, String> {
    let events = parse_anthropic_sse(body)?;
    let mut text = String::new();
    let mut thinking = String::new();
    let mut tools: BTreeMap<usize, (String, String)> = BTreeMap::new();
    let mut stop_reason = None;
    for (_, event) in &events {
        match event {
            StreamEvent::ContentBlockStart {
                index,
                content_block: ResponseBlock::ToolUse { name, .. },
            } => {
                tools.entry(*index).or_default().0 = name.clone();
            }
            StreamEvent::ContentBlockDelta { index, delta } => match delta {
                ContentDelta::TextDelta { text: piece } => text.push_str(piece),
                ContentDelta::ThinkingDelta { thinking: piece } => thinking.push_str(piece),
                ContentDelta::InputJsonDelta { partial_json } => {
                    tools.entry(*index).or_default().1.push_str(partial_json);
                }
                ContentDelta::SignatureDelta { .. } => {}
            },
            StreamEvent::MessageDelta { delta, .. } => {
                stop_reason = delta.stop_reason.clone();
            }
            _ => {}
        }
    }
    let tool_calls = tools
        .into_values()
        .map(|(name, args)| NormalizedToolCall {
            name,
            arguments: parse_arguments(&args),
        })
        .collect();
    Ok(NormalizedOutcome {
        text: normalize_text(&text),
        thinking_present: !thinking.trim().is_empty(),
        tool_calls: normalize_tool_calls(tool_calls),
        stop_reason,
    })
}

fn compare_outcomes(
    openai: &NormalizedOutcome,
    anthropic: &NormalizedOutcome,
) -> Result<(), String> {
    let mut diffs = Vec::new();
    if openai.text != anthropic.text {
        diffs.push(format!(
            "text mismatch: openai={:?} anthropic={:?}",
            openai.text, anthropic.text
        ));
    }
    if openai.thinking_present != anthropic.thinking_present {
        diffs.push(format!(
            "thinking_present mismatch: openai={} anthropic={}",
            openai.thinking_present, anthropic.thinking_present
        ));
    }
    if openai.tool_calls != anthropic.tool_calls {
        diffs.push(format!(
            "tool_calls mismatch: openai={:?} anthropic={:?}",
            openai.tool_calls, anthropic.tool_calls
        ));
    }
    if openai.stop_reason != anthropic.stop_reason {
        diffs.push(format!(
            "stop_reason mismatch: openai={:?} anthropic={:?}",
            openai.stop_reason, anthropic.stop_reason
        ));
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(diffs.join("; "))
    }
}

fn tool_choices() -> (Value, Value) {
    let schema = json!({
        "type": "object",
        "properties": {"location": {"type": "string", "description": "City name"}},
        "required": ["location"]
    });
    let openai_tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": schema
        }
    }]);
    let anthropic_tools = json!([{
        "name": "get_weather",
        "description": "Get current weather for a city",
        "input_schema": schema
    }]);
    (openai_tools, anthropic_tools)
}

fn equivalent_bodies(case: ParityCase, model: &str) -> (Value, Value) {
    let (openai_tools, anthropic_tools) = tool_choices();
    let stream = case.is_stream();
    match case {
        ParityCase::ToolUse | ParityCase::StreamToolUse => (
            json!({
                "model": model,
                "max_tokens": 256,
                "temperature": 0,
                "stream": stream,
                "messages": [{"role": "user", "content": "What is the weather in Pune?"}],
                "tools": openai_tools,
                "tool_choice": "required"
            }),
            json!({
                "model": model,
                "max_tokens": 256,
                "temperature": 0,
                "stream": stream,
                "messages": [{"role": "user", "content": "What is the weather in Pune?"}],
                "tools": anthropic_tools,
                "tool_choice": {"type": "any"}
            }),
        ),
        ParityCase::Thinking | ParityCase::StreamThinking => (
            json!({
                "model": model,
                "max_tokens": 512,
                "temperature": 0,
                "stream": stream,
                "chat_template_kwargs": {"enable_thinking": true},
                "messages": [{"role": "user", "content": "What is 6 * 7? Think it through."}]
            }),
            json!({
                "model": model,
                "max_tokens": 512,
                "temperature": 0,
                "stream": stream,
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "messages": [{"role": "user", "content": "What is 6 * 7? Think it through."}]
            }),
        ),
        ParityCase::StreamText => (
            json!({
                "model": model,
                "max_tokens": 128,
                "temperature": 0,
                "stream": true,
                "messages": [{"role": "user", "content": "Say hello."}]
            }),
            json!({
                "model": model,
                "max_tokens": 128,
                "temperature": 0,
                "stream": true,
                "messages": [{"role": "user", "content": "Say hello."}]
            }),
        ),
    }
}

fn normalize_http_response(
    case: ParityCase,
    label: &str,
    res: &InProcessResponse,
    is_openai: bool,
) -> Result<NormalizedOutcome, String> {
    if !res.is_success() {
        return Err(format!(
            "{label} HTTP {}: {}",
            res.status.as_u16(),
            res.snippet()
        ));
    }
    if case.is_stream() {
        if !res.content_type.starts_with("text/event-stream") {
            return Err(format!(
                "{label} expected text/event-stream, got '{}'",
                res.content_type
            ));
        }
        if is_openai {
            reconstruct_openai_stream(&res.body)
        } else {
            reconstruct_anthropic_stream(&res.body)
        }
    } else {
        let json = res
            .json()
            .map_err(|e| format!("{label} {}, body: {}", e, res.snippet()))?;
        if is_openai {
            normalize_openai_response(&json)
        } else {
            normalize_anthropic_response(&json)
        }
    }
}

async fn run_case(state: &Arc<AppState>, model: &str, case: ParityCase) -> ParityCaseResult {
    let (openai_body, anthropic_body) = equivalent_bodies(case, model);
    let openai_res = post_in_process(state, "/v1/chat/completions", &openai_body).await;
    let anthropic_res = post_in_process(state, "/v1/messages", &anthropic_body).await;

    let openai_outcome = match &openai_res {
        Ok(res) => normalize_http_response(case, "OpenAI", res, true),
        Err(e) => Err(format!("OpenAI request failed: {e}")),
    };
    let anthropic_outcome = match &anthropic_res {
        Ok(res) => normalize_http_response(case, "Anthropic", res, false),
        Err(e) => Err(format!("Anthropic request failed: {e}")),
    };

    match (openai_outcome, anthropic_outcome) {
        (Ok(openai), Ok(anthropic)) => match compare_outcomes(&openai, &anthropic) {
            Ok(()) => ParityCaseResult {
                case,
                pass: true,
                reason: None,
                openai: Some(openai),
                anthropic: Some(anthropic),
            },
            Err(reason) => ParityCaseResult {
                case,
                pass: false,
                reason: Some(reason),
                openai: Some(openai),
                anthropic: Some(anthropic),
            },
        },
        (openai, anthropic) => {
            let mut errors = Vec::new();
            if let Err(e) = &openai {
                errors.push(e.clone());
            }
            if let Err(e) = &anthropic {
                errors.push(e.clone());
            }
            ParityCaseResult {
                case,
                pass: false,
                reason: Some(errors.join("; ")),
                openai: openai.ok(),
                anthropic: anthropic.ok(),
            }
        }
    }
}

pub async fn run_parity_battery(state: &Arc<AppState>, model: &str) -> ParityReport {
    let mut cases = Vec::new();
    for case in ParityCase::all() {
        cases.push(run_case(state, model, case).await);
    }
    let overall_pass = cases.iter().all(|case| case.pass);
    ParityReport {
        model: model.to_string(),
        run_at: chrono::Utc::now().timestamp().to_string(),
        cases,
        overall_pass,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_and_ids_are_ignored_in_normalization() {
        let openai = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "  Hello   world ",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"location\":\"Pune\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let anthropic = json!({
            "content": [
                {"type": "text", "text": "Hello world"},
                {"type": "tool_use", "id": "toolu_different", "name": "get_weather", "input": {"location": "Pune"}}
            ],
            "stop_reason": "tool_use"
        });
        let a = normalize_openai_response(&openai).unwrap();
        let b = normalize_anthropic_response(&anthropic).unwrap();
        assert!(compare_outcomes(&a, &b).is_ok(), "{a:?} vs {b:?}");

        // Stop reason mismatch is reported.
        let mut wrong = b.clone();
        wrong.stop_reason = Some("end_turn".to_string());
        let reason = compare_outcomes(&a, &wrong).unwrap_err();
        assert!(reason.contains("stop_reason mismatch"), "{reason}");
    }

    #[test]
    fn thinking_text_is_not_compared_only_presence() {
        let openai = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Answer",
                    "reasoning_content": "Let me think one way."
                },
                "finish_reason": "stop"
            }]
        });
        let anthropic = json!({
            "content": [
                {"type": "thinking", "thinking": "A different chain of thought", "signature": ""},
                {"type": "text", "text": "Answer"}
            ],
            "stop_reason": "end_turn"
        });
        let a = normalize_openai_response(&openai).unwrap();
        let b = normalize_anthropic_response(&anthropic).unwrap();
        assert!(a.thinking_present);
        assert!(b.thinking_present);
        assert!(compare_outcomes(&a, &b).is_ok(), "{a:?} vs {b:?}");
    }

    #[test]
    fn promoted_reasoning_is_not_treated_as_openai_text() {
        let openai = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "same reasoning",
                    "reasoning_content": "same reasoning"
                },
                "finish_reason": "stop"
            }]
        });
        let out = normalize_openai_response(&openai).unwrap();
        assert_eq!(out.text, None);
        assert!(out.thinking_present);
    }

    #[test]
    fn stream_reconstructions_match_after_normalization() {
        let openai_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"location\\\":\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Pune\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let anthropic_sse = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"model-a\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"location\\\":\\\"Pune\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":10,\"output_tokens\":5}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        let a = reconstruct_openai_stream(openai_sse).unwrap();
        let b = reconstruct_anthropic_stream(anthropic_sse).unwrap();
        assert!(compare_outcomes(&a, &b).is_ok(), "{a:?} vs {b:?}");
    }
}
