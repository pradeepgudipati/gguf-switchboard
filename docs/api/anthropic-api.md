# Anthropic Messages API

> [← Back to README](../../README.md)

GGUF Switchboard translates the Anthropic Messages API onto the loaded llama.cpp / vLLM OpenAI backend. Streaming, tool calling (including streamed `tool_use` input deltas), thinking blocks, and assistant `tool_use` / `tool_result` history are supported.

## Non-streaming

```bash
curl http://localhost:9090/v1/messages \
    -H "Content-Type: application/json" \
    -H "x-api-key: not-needed" \
    -H "anthropic-version: 2023-06-01" \
    -d '{
        "model": "gemma-4-e4b",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "Explain the difference between threads and processes."}
        ]
    }'
```

## Streaming

```bash
curl http://localhost:9090/v1/messages \
    -H "Content-Type: application/json" \
    -H "x-api-key: not-needed" \
    -H "anthropic-version: 2023-06-01" \
    -d '{
        "model": "gemma-4-e4b",
        "max_tokens": 1024,
        "stream": true,
        "messages": [
            {"role": "user", "content": "Write a haiku about Rust programming."}
        ]
    }'
```

## Tool calling

```bash
curl http://localhost:9090/v1/messages \
    -H "Content-Type: application/json" \
    -H "x-api-key: not-needed" \
    -H "anthropic-version: 2023-06-01" \
    -d '{
        "model": "gemma-4-e4b",
        "max_tokens": 1024,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get the weather for a location",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "What is the weather in San Francisco?"}
        ]
    }'
```

The request is translated to OpenAI format, forwarded to `llama-server`, and the response is translated back to Anthropic format. Tool definitions, tool calls, and content blocks are mapped bidirectionally.

## Thinking blocks

Pass Anthropic's `thinking` object to enable or disable thinking on managed backends:

```json
"thinking": {"type": "enabled", "budget_tokens": 512}
```

- `enabled` / `disabled` map to `chat_template_kwargs: {"enable_thinking": true|false}` for the managed backend.
- `budget_tokens` is accepted but not enforced.
- When the backend returns `reasoning_content`, the response contains a `thinking` block (with a `signature` field, empty when the backend does not supply one) before any text or `tool_use` blocks. Streaming emits `content_block_start` → `thinking_delta` → `content_block_stop`.
- When the runtime promotes reasoning into `content` as a budget fallback, Messages does not duplicate it as a text block.

## History and tool results

Assistant messages may include `thinking` and `tool_use` blocks; user messages may include `tool_result` blocks whose `content` is a string or an array of text blocks. They are translated to OpenAI assistant `tool_calls` / `reasoning_content` and `role: tool` messages respectively. `is_error` on `tool_result` is accepted and does not change the OpenAI tool message semantics.

`tool_choice` accepts `disable_parallel_tool_use: true`, which maps to OpenAI `parallel_tool_calls: false`.

## Streaming events

Anthropic SSE framing is `event: <type>\ndata: <json>\n\n` and ends with `message_stop` (no `[DONE]`). The stream emits a lazy `message_start`, then per block `content_block_start` / `content_block_delta` (`text_delta`, `thinking_delta`, or `input_json_delta` for streamed tool-call arguments) / `content_block_stop`, then a deferred `message_delta` carrying the mapped `stop_reason` and final usage, then `message_stop`.

## Errors

Errors on `/v1/messages` use the Anthropic envelope:

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

Error types include `invalid_request_error`, `not_found_error`, `overloaded_error`, `rate_limit_error`, `authentication_error`, and `api_error`. Streaming errors emit an `event: error` frame.

## Notes

- The `x-api-key` header is required by the Anthropic SDK but not validated by GGUF Switchboard. Any non-empty string works.
- The `anthropic-version` header should be set to `2023-06-01`.
- The model name should match an alias configured in `models.toml`.
