# vLLM Runtime

> [← Back to README](../../README.md)

SafeTensors models are served through vLLM.

## Overview

vLLM provides:

- Higher-throughput GPU inference
- Modern transformer architectures
- AWQ/GPTQ/FP8 quantization support
- Multi-GPU execution (tensor parallelism)

## Configuration

vLLM models are configured in `models.toml`:

```toml
[[models]]
alias = "qwen2-5-7b-instruct"
file = ""
display_name = "Qwen 2.5 7B Instruct"
kind = "chat"
backend = "vllm"
vllm_file = "/var/lib/gguf-switchboard/vllm-models/Qwen--Qwen2.5-7B-Instruct"
vllm_hf_repo = "Qwen/Qwen2.5-7B-Instruct"
```

### Key parameters

| Parameter | Description |
|-----------|-------------|
| `vllm_file` | Path to SafeTensors model directory |
| `vllm_hf_repo` | Hugging Face repository ID |
| `quantization` | Quantization format (awq, gptq, fp8) |
| `tensor_parallel_size` | Number of GPUs for tensor parallelism |
| `gpu_memory_utilization` | GPU memory utilization (0.0-1.0) |
| `max_model_len` | Maximum model context length |
| `max_num_batched_tokens` | vLLM `--max-num-batched-tokens`; persisted by the adaptive pull/register probe |
| `attention_backend` | Attention backend (FLASH_ATTN, etc.) |

## uv-managed environment

vLLM runs through a uv-managed Python environment:

```
GGUF Switchboard
      │
      ▼
detect SafeTensors model
      │
      ▼
ensure uv/vLLM runtime
      │
      ▼
launch isolated vLLM process
      │
      ▼
health check
      │
      ▼
route OpenAI-compatible traffic
```

### Why uv is used

- Isolated Python environment for vLLM
- No conflicts with system Python
- Pinned vLLM version
- Reproducible builds

### Environment location

The uv environment is created at:

```
/opt/vllm/
```

`deploy.sh` owns the project files (`pyproject.toml`, `uv.lock`) and copies
them from the checkout on every run; `uv` owns `.venv`. An explicit
`VLLM_PROJECT_DIR` environment variable overrides the location.

Older deploys kept the runtime inside the install tree
(`/opt/gguf-switchboard/vllm-runtime/.venv`). Once the replacement runtime
passes its import probe, deploy deletes that superseded venv — the same
"verify, then remove the old copy" contract used for the llama.cpp tree — and
repoints a stale `vllm_project` entry in `models.toml` at `/opt/vllm`. If the
new runtime is not verified, the old install is left in place as a fallback.

### Managing the environment

```bash
# Check vLLM version (import probe: safe without a GPU; `vllm --version`
# infers the device type at startup and crashes on driver-less hosts)
/usr/local/bin/uv run --project /opt/vllm python -c "import importlib.metadata; print(importlib.metadata.version('vllm'))"

# Recreate environment
rm -rf /opt/vllm/.venv
/usr/local/bin/uv sync --project /opt/vllm
```

## GPU selection

vLLM uses all available GPUs by default. For multi-GPU setups:

```toml
[[models]]
alias = "my-model"
tensor_parallel_size = 2
```

## Health checks

vLLM exposes a health endpoint at `/health`. GGUF Switchboard polls this endpoint until the model is healthy or timeout.

## Troubleshooting

See [vLLM Troubleshooting](../troubleshooting/vllm.md) for common issues.
