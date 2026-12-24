use std::collections::{BTreeMap, HashSet};

use crate::types::anthropic::{
    ContentDelta, MessageDeltaBody, MessagesResponse, ResponseBlock, Role, StreamEvent, Usage,
    map_finish_reason,
};
use crate::types::chat::ChatCompletionChunk;

/// Stateful OpenAI-chunk → Anthropic SSE event encoder.
///
/// Converts a single-choice OpenAI streaming response into Anthropic
/// `message_start` / `content_block_*` / `message_delta` / `message_stop`
/// events. Terminal events are deferred until [`Self::finish`] so trailing
/// usage-only chunks are captured in `message_delta.usage`.
#[derive(Debug)]
pub struct AnthropicStreamEncoder {
    model: String,
    message_id: String,
    started: bool,
    finalized: bool,
    next_block_index: usize,
    active_text_or_thinking: Option<ActiveBlock>,
    tools: BTreeMap<usize, ToolState>,
    stopped_blocks: HashSet<usize>,
    usage: Usage,
    finish_reason: Option<String>,
}

#[derive(Debug, Clone, Copy)]
enum ActiveBlock {
    Thinking(usize),
    Text(usize),
}

#[derive(Debug, Default)]
struct ToolState {
    block_index: Option<usize>,
    id: String,
    name: String,
    buffered_args: Vec<String>,
}

impl AnthropicStreamEncoder {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            message_id: String::new(),
            started: false,
            finalized: false,
            next_block_index: 0,
            active_text_or_thinking: None,
            tools: BTreeMap::new(),
            stopped_blocks: HashSet::new(),
            usage: Usage {
                input_tokens: 0,
                output_tokens: 0,
            },
            finish_reason: None,
        }
    }

    pub fn push_chunk(&mut self, chunk: &ChatCompletionChunk) -> Vec<StreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        if !chunk.id.is_empty() {
            self.message_id = chunk.id.clone();
        }
        if let Some(usage) = &chunk.usage
            && (usage.prompt_tokens > 0 || usage.completion_tokens > 0)
        {
            self.usage = Usage {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
            };
        }

        let Some(choice) = chunk.choices.first() else {
            return Vec::new();
        };

        let mut events = Vec::new();
        let reasoning = choice
            .delta
            .reasoning_content
            .as_deref()
            .filter(|s| !s.is_empty());
        let content = choice.delta.content.as_deref().filter(|s| !s.is_empty());

        // The runtime promotes reasoning into content when content is empty
        // (normalize_chat_chunk). Suppress that duplicate text delta so the
        // thinking block is the only place it appears.
        let promoted_duplicate = reasoning.is_some() && content == reasoning;

        if let Some(thinking) = reasoning {
            self.ensure_started(&mut events);
            if !matches!(self.active_text_or_thinking, Some(ActiveBlock::Thinking(_))) {
                self.close_text_or_thinking(&mut events);
                let index = self.allocate_block_index();
                self.active_text_or_thinking = Some(ActiveBlock::Thinking(index));
                events.push(StreamEvent::ContentBlockStart {
                    index,
                    content_block: ResponseBlock::Thinking {
                        thinking: String::new(),
                        signature: String::new(),
                    },
                });
            }
            if let Some(ActiveBlock::Thinking(index)) = self.active_text_or_thinking {
                events.push(StreamEvent::ContentBlockDelta {
                    index,
                    delta: ContentDelta::ThinkingDelta {
                        thinking: thinking.to_string(),
                    },
                });
            }
        }

        if let Some(text) = content
            && !promoted_duplicate
        {
            self.ensure_started(&mut events);
            if !matches!(self.active_text_or_thinking, Some(ActiveBlock::Text(_))) {
                self.close_text_or_thinking(&mut events);
                self.close_open_tools(&mut events);
                let index = self.allocate_block_index();
                self.active_text_or_thinking = Some(ActiveBlock::Text(index));
                events.push(StreamEvent::ContentBlockStart {
                    index,
                    content_block: ResponseBlock::Text {
                        text: String::new(),
                    },
                });
            }
            if let Some(ActiveBlock::Text(index)) = self.active_text_or_thinking {
                events.push(StreamEvent::ContentBlockDelta {
                    index,
                    delta: ContentDelta::TextDelta {
                        text: text.to_string(),
                    },
                });
            }
        }

        if let Some(tool_calls) = &choice.delta.tool_calls {
            for tc in tool_calls {
                let tool_key = tc.index.unwrap_or(0);
                {
                    let state = self.tools.entry(tool_key).or_default();
                    if !tc.id.is_empty() {
                        state.id = tc.id.clone();
                    }
                    if !tc.function.name.is_empty() {
                        state.name = tc.function.name.clone();
                    }
                }

                let block_index = self.tools.get(&tool_key).and_then(|s| s.block_index);
                if let Some(index) = block_index {
                    if !tc.function.arguments.is_empty() {
                        events.push(StreamEvent::ContentBlockDelta {
                            index,
                            delta: ContentDelta::InputJsonDelta {
                                partial_json: tc.function.arguments.clone(),
                            },
                        });
                    }
                    continue;
                }

                let startable = self.tools.get(&tool_key).is_some_and(ToolState::startable);
                if !tc.function.arguments.is_empty()
                    && let Some(state) = self.tools.get_mut(&tool_key)
                {
                    state.buffered_args.push(tc.function.arguments.clone());
                }
                if !startable {
                    continue;
                }

                self.ensure_started(&mut events);
                self.close_text_or_thinking(&mut events);
                let index = self.allocate_block_index();
                let (id, name, buffered) = {
                    let state = self.tools.get_mut(&tool_key).unwrap();
                    state.block_index = Some(index);
                    (
                        state.id.clone(),
                        state.name.clone(),
                        std::mem::take(&mut state.buffered_args),
                    )
                };
                events.push(StreamEvent::ContentBlockStart {
                    index,
                    content_block: ResponseBlock::ToolUse {
                        id,
                        name,
                        input: serde_json::json!({}),
                    },
                });
                for fragment in buffered {
                    events.push(StreamEvent::ContentBlockDelta {
                        index,
                        delta: ContentDelta::InputJsonDelta {
                            partial_json: fragment,
                        },
                    });
                }
            }
        }

        if let Some(finish_reason) = &choice.finish_reason
            && self.finish_reason.is_none()
        {
            self.finish_reason = Some(map_finish_reason(finish_reason));
        }

        events
    }

    /// Emit any pending block stops plus `message_delta` and `message_stop`.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        if self.finalized {
            return Vec::new();
        }
        self.finalized = true;
        let mut events = Vec::new();
        self.ensure_started(&mut events);
        self.close_all_open_blocks(&mut events);
        events.push(StreamEvent::MessageDelta {
            delta: MessageDeltaBody {
                stop_reason: self.finish_reason.clone(),
                stop_sequence: None,
            },
            usage: self.usage.clone(),
        });
        events.push(StreamEvent::MessageStop {});
        events
    }

    fn ensure_started(&mut self, events: &mut Vec<StreamEvent>) {
        if self.started {
            return;
        }
        self.started = true;
        events.push(StreamEvent::MessageStart {
            message: MessagesResponse {
                id: self.message_id.clone(),
                response_type: "message".to_string(),
                role: Role::Assistant,
                content: Vec::new(),
                model: self.model.clone(),
                stop_reason: None,
                stop_sequence: None,
                usage: Usage {
                    input_tokens: 0,
                    output_tokens: 0,
                },
            },
        });
        events.push(StreamEvent::Ping {});
    }

    fn allocate_block_index(&mut self) -> usize {
        let index = self.next_block_index;
        self.next_block_index += 1;
        index
    }

    fn close_text_or_thinking(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(active) = self.active_text_or_thinking.take() {
            let index = match active {
                ActiveBlock::Thinking(index) | ActiveBlock::Text(index) => index,
            };
            self.emit_block_stop(index, events);
        }
    }

    fn close_open_tools(&mut self, events: &mut Vec<StreamEvent>) {
        let mut indices: Vec<usize> = self
            .tools
            .values()
            .filter_map(|state| state.block_index)
            .collect();
        indices.sort_unstable();
        for index in indices {
            self.emit_block_stop(index, events);
        }
    }

    fn close_all_open_blocks(&mut self, events: &mut Vec<StreamEvent>) {
        self.close_text_or_thinking(events);
        self.close_open_tools(events);
        let mut remaining: Vec<usize> = (0..self.next_block_index)
            .filter(|index| !self.stopped_blocks.contains(index))
            .collect();
        remaining.sort_unstable();
        for index in remaining {
            self.emit_block_stop(index, events);
        }
    }

    fn emit_block_stop(&mut self, index: usize, events: &mut Vec<StreamEvent>) {
        if self.stopped_blocks.insert(index) {
            events.push(StreamEvent::ContentBlockStop { index });
        }
    }
}

impl ToolState {
    fn startable(&self) -> bool {
        !self.id.is_empty() && !self.name.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::anthropic::ContentDelta;

    fn chunk(value: serde_json::Value) -> ChatCompletionChunk {
        serde_json::from_value(value).unwrap()
    }

    fn types(events: &[StreamEvent]) -> Vec<&'static str> {
        events
            .iter()
            .map(|e| match e {
                StreamEvent::MessageStart { .. } => "message_start",
                StreamEvent::ContentBlockStart { .. } => "content_block_start",
                StreamEvent::ContentBlockDelta { .. } => "content_block_delta",
                StreamEvent::ContentBlockStop { .. } => "content_block_stop",
                StreamEvent::MessageDelta { .. } => "message_delta",
                StreamEvent::MessageStop {} => "message_stop",
                StreamEvent::Ping {} => "ping",
            })
            .collect()
    }

    #[test]
    fn text_stream_emits_ordered_blocks_and_terminal_events() {
        let mut enc = AnthropicStreamEncoder::new("m");
        let mut events = enc.push_chunk(&chunk(serde_json::json!({
            "id": "chatcmpl_1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}, "finish_reason": null}]
        })));
        events.extend(enc.push_chunk(&chunk(serde_json::json!({
            "id": "chatcmpl_1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }))));
        events.extend(enc.finish());

        assert_eq!(
            types(&events),
            vec![
                "message_start",
                "ping",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        let mut text = String::new();
        for ev in &events {
            if let StreamEvent::ContentBlockDelta {
                delta: ContentDelta::TextDelta { text: t },
                ..
            } = ev
            {
                text.push_str(t);
            }
        }
        assert_eq!(text, "Hello world");
        let StreamEvent::MessageDelta { delta, usage } = &events[events.len() - 2] else {
            panic!("expected message_delta");
        };
        assert_eq!(delta.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(usage.input_tokens, 3);
        assert_eq!(usage.output_tokens, 2);
    }

    #[test]
    fn promotion_duplicate_emits_thinking_only_then_real_text() {
        let mut enc = AnthropicStreamEncoder::new("m");
        let mut events = enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "think", "reasoning_content": "think"}, "finish_reason": null}]
        })));
        // A chunk with genuine content distinct from reasoning closes thinking and opens text.
        events.extend(enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}]
        }))));
        events.extend(enc.finish());

        let mut thinking = String::new();
        let mut text = String::new();
        for ev in &events {
            match ev {
                StreamEvent::ContentBlockDelta {
                    delta: ContentDelta::ThinkingDelta { thinking: t },
                    ..
                } => thinking.push_str(t),
                StreamEvent::ContentBlockDelta {
                    delta: ContentDelta::TextDelta { text: t },
                    ..
                } => text.push_str(t),
                _ => {}
            }
        }
        assert_eq!(thinking, "think");
        assert_eq!(text, "answer");
        assert_eq!(
            types(&events),
            vec![
                "message_start",
                "ping",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
    }

    #[test]
    fn buffers_tool_fragments_until_id_and_name_are_known() {
        let mut enc = AnthropicStreamEncoder::new("m");
        let first = enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "", "type": "", "function": {"name": "", "arguments": "{\"city\":"}}]}, "finish_reason": null}]
        })));
        assert!(
            first.is_empty(),
            "fragment before id/name must not start a block"
        );

        let second = enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "\"Paris\"}"}}]}, "finish_reason": "tool_calls"}]
        })));
        let mut events = first;
        events.extend(second);
        events.extend(enc.finish());

        let start = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::ContentBlockStart {
                    index,
                    content_block: ResponseBlock::ToolUse { id, name, .. },
                } => Some((index, id, name)),
                _ => None,
            })
            .expect("tool block start");
        assert_eq!(start.0, &0);
        assert_eq!(start.1, "call_1");
        assert_eq!(start.2, "get_weather");

        let mut args = String::new();
        for ev in &events {
            if let StreamEvent::ContentBlockDelta {
                delta: ContentDelta::InputJsonDelta { partial_json },
                ..
            } = ev
            {
                args.push_str(partial_json);
            }
        }
        assert_eq!(args, "{\"city\":\"Paris\"}");
        let finish = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::MessageDelta { delta, .. } => Some(delta.stop_reason.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(finish.as_deref(), Some("tool_use"));
    }

    #[test]
    fn parallel_tool_blocks_close_in_index_order_and_capture_trailing_usage() {
        let mut enc = AnthropicStreamEncoder::new("m");
        let mut events = enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 1, "id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}},
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
            ]}, "finish_reason": "tool_calls"}]
        })));
        // Trailing usage-only chunk after finish_reason.
        events.extend(enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
        }))));
        events.extend(enc.finish());

        let starts: Vec<(usize, String)> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentBlockStart {
                    index,
                    content_block: ResponseBlock::ToolUse { id, .. },
                } => Some((*index, id.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            starts,
            vec![(0, "call_b".to_string()), (1, "call_a".to_string())]
        );
        let stops: Vec<usize> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ContentBlockStop { index } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(stops, vec![0, 1]);
        let StreamEvent::MessageDelta { usage, .. } = &events[events.len() - 2] else {
            panic!()
        };
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 4);
    }

    #[test]
    fn stream_without_finish_reason_still_finalizes_once() {
        let mut enc = AnthropicStreamEncoder::new("m");
        let mut events = enc.push_chunk(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": null}]
        })));
        events.extend(enc.finish());
        assert!(enc.finish().is_empty());
        assert_eq!(types(&events).last(), Some(&"message_stop"));
        let StreamEvent::MessageDelta { delta, .. } = &events[events.len() - 2] else {
            panic!()
        };
        assert_eq!(delta.stop_reason, None);
    }
}
