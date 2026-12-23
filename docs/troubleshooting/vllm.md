# vLLM Troubleshooting

> [← Back to README](../../README.md)

vLLM-specific errors and uv environment issues.

## vLLM process exited before healthy

**Error:** `vLLM process exited before healthy`

**Causes:**

- vLLM not installed
- CUDA version mismatch
- Model incompatible with vLLM
- Insufficient VRAM

**Solutions:**

1. Check vLLM installation (import probe — safe without a GPU): `/usr/local/bin/uv run --project /opt/vllm python -c "import importlib.metadata; print(importlib.metadata.version('vllm'))"`
2. Check CUDA: `nvcc --version`
3. Check model compatibility
4. Check logs: `ggs logs`

## `Can't initialize NVML` / `Failed to infer device type`

**Cause:** torch cannot see an NVIDIA driver/GPU, so vLLM's device
inference fails during CLI startup — even for version checks. The
import probe above still succeeds; only `vllm serve` (and the old
`vllm --version` check) crash.

**Solutions:**

1. `nvidia-smi -L` must list a GPU; `ls -l /dev/nvidia*` must exist.
2. Unset an empty `CUDA_VISIBLE_DEVICES` (it hides all GPUs).
3. Confirm torch sees CUDA: `/usr/local/bin/uv run --project /opt/vllm python -c "import torch; print(torch.cuda.is_available())"`.
4. vLLM requires a CUDA GPU — there is no CPU fallback for serving.

## FlashInfer JIT fails: `nvcc fatal: Unknown option '--compress-mode=size'`

**Cause:** vLLM ≥ 0.29 pulls flashinfer ≥ 0.6.18, which JIT-compiles kernels
at serve time with flags requiring nvcc from CUDA ≥ 12.9. The distro toolkit
can be older (e.g. Ubuntu's 12.4 `nvidia-cuda-toolkit`).

**Solutions:**

1. `deploy.sh` prefers the vLLM runtime venv's bundled CUDA toolkit
   (`nvidia-cuda-nvcc` via `humming-kernels[cu13]`, installed under
   `.venv/lib/python*/site-packages/nvidia/cu*/`) and writes that path as
   `Environment=CUDA_HOME=...` in the systemd unit. No system toolkit is
   required when the bundled one is present.
2. With no bundled toolkit, `deploy.sh` installs a newer nvcc side-by-side
   (driver untouched), e.g. on Ubuntu 26.04:
   `sudo apt install -y cuda-nvcc-13-1` (lands at `/usr/local/cuda-13.1`).
   If the apt archive does not provide those packages, add NVIDIA's CUDA
   repository or install a CUDA ≥ 12.9 toolkit manually, then re-run
   `./deploy.sh`.
3. For manual setups, point `CUDA_HOME` at the toolkit root (`bin/nvcc`
   inside it) in the service environment and run
   `systemctl daemon-reload && systemctl restart gguf-switchboard`.

## Unexpected dependency upgrades (tokenspeed-triton, xgrammar, ...)

**Cause:** without a lockfile, `uv sync` re-resolves floating
transitive pins on every deploy.

**Solutions:**

1. Deploys sync `--frozen` against the committed `vllm-runtime/uv.lock`.
   Refresh it deliberately with `uv lock --project vllm-runtime --python 3.12`
   (Python is capped at `<3.13`: torch/vLLM wheels lag new CPython releases).
2. Verify drift with `./deploy.sh` (the locked fast path re-syncs to the lock).

## `models.toml vllm_project is stale` / deploy demands a working vLLM runtime

**Cause:** the runtime moved to `/opt/vllm`, but `models.toml` still names an
older project path (for example `/opt/gguf-switchboard/vllm-runtime`, or a
`~/…` form the service cannot expand because it spawns without a shell). The
old tree keeps its `pyproject.toml` after the venv is gone, so the path looks
valid but the import probe fails.

**Related:** `ERROR: ggs cannot execute uv` means `vllm_command` is the bare
name `uv` that model discovery writes. The service unit starts without a login
shell and the access check uses `test -x` (no PATH lookup), so a bare name is
fragile even when it resolves in your interactive shell.

**Related:** `ERROR: vLLM runtime check failed as ggs` right after the repair
lines, while the deploy user's own probe passed. The venv interpreter was a
uv-managed CPython under `/home/<deployer>/.local/share/uv/python`, and Ubuntu
homes are `0750`, so `ggs` dies with `failed to canonicalize path
.../.venv/bin/python3: Permission denied` even though the project itself is
group-readable. Diagnose with `namei -l "$(readlink -f
/opt/vllm/.venv/bin/python)"` — any `drwx------`/`drwxr-x---` above the
interpreter owned by someone else is the blocker.

**Solutions:**

1. Re-run `./deploy.sh`. A bare `vllm_command` is pinned to the absolute uv
   path deploy manages, a registered project that fails its import probe is
   repointed at `/opt/vllm` automatically, and the superseded in-tree venv is
   deleted once the new runtime verifies. If the venv interpreter lives under
   a deployer's home, deploy rebuilds it once with managed CPython under
   `/opt/vllm/.python` so the service user can execute it. The access check
   runs with the unit's `HOME` and prints uv's error instead of swallowing it.
   Working custom paths are preserved.
2. Inspect the exact values deploy used — the failure message prints
   `vllm_command`, `vllm_project`, and which half failed.
3. Pin a different location deliberately with `vllm_project = "/path/to/project"`
   (absolute path, no `~`) and `VLLM_PROJECT_DIR=/path/to/project ./deploy.sh`.

## uv environment creation failed

**Error:** `uv environment creation failed`

**Causes:**

- Python not installed
- uv not installed
- Network issues

**Solutions:**

1. Install Python 3.10-3.14
2. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. Check network connectivity

## `Can't load image processor` / missing `preprocessor_config.json`

**Error:** `OSError: Can't load image processor for '/var/lib/gguf-switchboard/vllm-models/...' ... make sure ... is the correct path to a directory containing a preprocessor_config.json file`

**Cause:** the model is multimodal (for example `Qwen3_5ForConditionalGeneration`), and
vLLM builds its multimodal budget during engine initialization even for text-only
traffic. Older pulls only fetched text tokenizer/config files and skipped the
processor configs, so the local model directory is incomplete.

**Solutions:**

1. Re-pull the model with the current build so the processor files are fetched:
   `ggs models pull vllm <repo-id> --force` (already-downloaded weight shards are skipped).
2. Or update the incomplete directory in place: `ggs models check-updates` should
   report the missing processor files, and `ggs models update <alias> --yes` fetches them.
3. Verify `preprocessor_config.json` (and `video_preprocessor_config.json` when the
   repo ships one) exist in the model directory before retrying the load.

## SafeTensors architecture unsupported

**Error:** `SafeTensors architecture unsupported by vLLM`

**Cause:** Model architecture not supported by vLLM.

**Solutions:**

1. Check vLLM supported models: https://docs.vllm.ai/en/latest/models/supported_models.html
2. Use a supported model architecture
3. Use GGUF format with llama.cpp instead

## CUDA version mismatch

**Error:** CUDA version mismatch between vLLM and driver.

**Solutions:**

1. Check driver CUDA version: `nvidia-smi`
2. Reinstall vLLM with matching CUDA version
3. Update NVIDIA driver

## Recreating the uv environment

If the environment is corrupted:

```bash
rm -rf /opt/vllm/.venv
/usr/local/bin/uv sync --project /opt/vllm
```

## See also

- [Model Loading](model-loading.md) — general loading troubleshooting
- [vLLM Runtime](../runtimes/vllm.md) — vLLM backend details
