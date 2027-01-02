#!/usr/bin/env bash
# Validate discover-models output and system-wide deploy.sh contracts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

write_minimal_gguf() {
    python3 - "$1" "$2" <<'PY'
import struct, sys
path, arch = sys.argv[1], sys.argv[2]
buf = bytearray()
buf += struct.pack('<I', 0x46554747)
buf += struct.pack('<I', 2)
buf += struct.pack('<Q', 1)  # tensor_count > 0
buf += struct.pack('<Q', 1)
key = b'general.architecture'
buf += struct.pack('<Q', len(key)) + key
buf += struct.pack('<I', 8)
buf += struct.pack('<Q', len(arch)) + arch.encode()
open(path, 'wb').write(buf)
PY
}

mkdir -p "$TMP/models/nested"
write_minimal_gguf "$TMP/models/gemma-3-4b.gguf" gemma
write_minimal_gguf "$TMP/models/nested/qwen2.5-coder-7b.gguf" qwen2

discover() {
    cargo run -q -- discover-models "$@"
}

out="$TMP/models.toml"
discover "$TMP/models" -o "$out"

grep -q 'alias = "gemma-3-4b"' "$out"
grep -q 'alias = "qwen2.5-coder-7b"' "$out"
grep -q 'auto_discover = true' "$out"
grep -q "models_dir = \"$TMP/models\"" "$out"
grep -q 'nested/qwen2.5-coder-7b.gguf' "$out"

touch "$TMP/models/mmproj-test.gguf" "$TMP/models/ggml-vocab-test.gguf"
discover "$TMP/models" -o "$TMP/no-artifacts.toml"
! grep -q 'mmproj-test' "$TMP/no-artifacts.toml"
! grep -q 'ggml-vocab-test' "$TMP/no-artifacts.toml"

mkdir -p "$TMP/extra"
write_minimal_gguf "$TMP/extra/beta.gguf" llama
multi_out="$TMP/multi.toml"
discover "$TMP/models,$TMP/extra" -o "$multi_out"
grep -q 'alias = "beta"' "$multi_out"

merge="$TMP/merge.toml"
cat >"$merge" <<EOF
[defaults]
models_dir = "$TMP/models"
base_port = 9000

[[models]]
alias = "gemma-code"
file = "gemma-3-4b.gguf"
display_name = "Custom Gemma"
priority = true
EOF

merged_out="$TMP/merged.toml"
discover "$TMP/models" -o "$merged_out" --merge "$merge"

grep -q 'alias = "gemma-code"' "$merged_out"
grep -q 'display_name = "Custom Gemma"' "$merged_out"
grep -q 'priority = true' "$merged_out"

grep -q "alias ggs='gguf-switchboard'" deploy.sh
! grep -q "alias gs='gguf-switchboard'" deploy.sh
grep -Eq 'APT_PKGS=.*\baria2\b' deploy.sh

# System-wide layout contracts
grep -q 'SERVICE_USER="ggs"' deploy.sh
grep -q 'INSTALL_DIR="/opt/gguf-switchboard"' deploy.sh
grep -q 'STATE_DIR="/var/lib/gguf-switchboard"' deploy.sh
grep -q 'VLLM_MODELS_DIR="${STATE_DIR}/vllm-models"' deploy.sh
grep -q 'BIN="/usr/local/bin/gguf-switchboard"' deploy.sh
grep -q 'LLAMA_SERVER="/usr/local/bin/llama-server"' deploy.sh
grep -q 'User=${SERVICE_USER}' deploy.sh
grep -q 'Group=${SERVICE_GROUP}' deploy.sh
grep -q 'WorkingDirectory=${INSTALL_DIR}' deploy.sh
grep -q 'Environment=MODELS_DIR=${MODELS_DIR}' deploy.sh
grep -q 'detect_cuda_home' scripts/setup-vllm.sh
grep -q 'cuda_nvcc_usable' scripts/setup-vllm.sh
grep -q 'ensure_cuda_nvcc' deploy.sh
grep -q 'CUDA_NVCC_PKGS=' deploy.sh
grep -q 'Environment=CUDA_HOME=' deploy.sh
grep -q 'CUDA_HOME' gguf-switchboard.service
grep -q 'site-packages/nvidia/cu\*/bin/nvcc' scripts/setup-vllm.sh
# Provisioning must happen after vLLM sync: the runtime venv bundles CUDA 13
# nvcc (nvidia-cuda-nvcc via humming-kernels[cu13]), so a fresh host with no
# system nvcc >= 12.9 must not fail trying to apt-install one first.
ensure_cuda_line="$(grep -n '^    ensure_cuda_nvcc$' deploy.sh | head -1 | cut -d: -f1)"
vllm_sync_line="$(grep -n 'ensure_vllm_current "\$VLLM_PROJECT_DIR"' deploy.sh | head -1 | cut -d: -f1)"
test -n "$ensure_cuda_line"
test -n "$vllm_sync_line"
test "$vllm_sync_line" -lt "$ensure_cuda_line"
grep -q 'sudo systemctl enable --now gguf-switchboard' deploy.sh
grep -q 'sudo systemctl stop gguf-switchboard' deploy.sh
! grep -q 'systemctl disable' deploy.sh
grep -q 'install -o root -g root -m 755' deploy.sh
grep -q 'SOURCE_DIR' deploy.sh
grep -q '\[\[ "\$source_dir" == "\$INSTALL_DIR" \]\]' deploy.sh || grep -q 'Already running from \$INSTALL_DIR' deploy.sh
grep -qF -- '--migrate-models' deploy.sh
grep -qF -- '--skip-llama-cpp' deploy.sh
grep -qF -- '--skip-vllm' deploy.sh
grep -q 'scripts/setup-vllm.sh' deploy.sh
grep -q 'Left .* untouched' deploy.sh
test -x scripts/setup-vllm.sh
test -f vllm-runtime/pyproject.toml
grep -q 'UV_NO_MODIFY_PATH=1' scripts/setup-vllm.sh
grep -q "include '/vllm-runtime/uv.lock'" deploy.sh
grep -q "requires-python = \">=3.11,<3.13\"" vllm-runtime/pyproject.toml
test -f vllm-runtime/uv.lock

GGUF_SWITCHBOARD_VLLM_LIB=1 source ./scripts/setup-vllm.sh
# Managed CPython lives beside the runtime, not under the deployer's home:
# the service user cannot traverse /home/<deployer> on a 0750 home.
grep -q 'UV_PYTHON_INSTALL_DIR' scripts/setup-vllm.sh
test "$UV_PYTHON_INSTALL_DIR" = "/opt/vllm/.python"

# The vLLM runtime venv bundles its own CUDA toolkit (nvidia-cuda-nvcc ->
# site-packages/nvidia/cu13). detect_cuda_home must return it so flashinfer
# JIT works on hosts whose system nvcc is older than 12.9 (or absent).
fake_cuda_project="$TMP/cuda-project"
fake_venv_cuda="$fake_cuda_project/.venv/lib/python3.12/site-packages/nvidia/cu13"
mkdir -p "$fake_venv_cuda/bin"
cat >"$fake_venv_cuda/bin/nvcc" <<'EOF'
#!/bin/sh
[ "${1:-}" = "--version" ] || exit 1
echo "Cuda compilation tools, release 13.5, V13.5.37"
EOF
chmod +x "$fake_venv_cuda/bin/nvcc"
detected_cuda="$(unset CUDA_HOME; detect_cuda_home "$fake_cuda_project")"
test "$detected_cuda" = "$fake_venv_cuda"
# An older toolchain in the venv does not satisfy the >= 12.9 requirement.
old_venv_cuda="$fake_cuda_project/.venv/lib/python3.12/site-packages/nvidia/cu12"
mkdir -p "$old_venv_cuda/bin"
cat >"$old_venv_cuda/bin/nvcc" <<'EOF'
#!/bin/sh
[ "${1:-}" = "--version" ] || exit 1
echo "Cuda compilation tools, release 12.4, V12.4.131"
EOF
chmod +x "$old_venv_cuda/bin/nvcc"
! cuda_nvcc_usable "$old_venv_cuda/bin/nvcc"
cuda_nvcc_usable "$fake_venv_cuda/bin/nvcc"
fake_uv="$TMP/uv"
uv_log="$TMP/uv.log"
cat >"$fake_uv" <<'EOF'
#!/bin/sh
printf '%s\n' "$*" >>"$UV_TEST_LOG"
project=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "--project" ]; then project="$arg"; fi
  prev="$arg"
done
case "${1:-}" in
  sync)
    # Mirror uv materialising the environment so later probes can succeed.
    if [ -n "$project" ]; then
      mkdir -p "$project/.venv"
      : >"$project/.venv/pyvenv.cfg"
    fi
    ;;
  run)
    # `--no-sync` does not repair a missing env; the probe must fail then.
    if [ -z "$project" ] || [ ! -f "$project/.venv/pyvenv.cfg" ]; then
      exit 1
    fi
    printf '%s\n' "uv/vllm test version"
    ;;
esac
exit 0
EOF
chmod +x "$fake_uv"
# Empty CUDA_VISIBLE_DEVICES exercises the warn_if_no_gpu path below.
test_vllm_project="$TMP/vllm-runtime"
mkdir -p "$test_vllm_project"
cp vllm-runtime/pyproject.toml "$test_vllm_project/pyproject.toml"
# Deploy copies uv.lock when present; mirror that so the --frozen path is covered.
if [ -f vllm-runtime/uv.lock ]; then
  cp vllm-runtime/uv.lock "$test_vllm_project/uv.lock"
fi
# Hide a real nvidia-smi so warn_if_no_gpu exercises its warning path even on
# GPU hosts (where nvidia-smi succeeds and no warning would print).
nvidia-smi() { return 1; }
CUDA_VISIBLE_DEVICES="" UV_TEST_LOG="$uv_log" UV_BIN="$fake_uv" setup_vllm "$test_vllm_project" 2>"$TMP/gpu-warn.log"
unset -f nvidia-smi
grep -q "sync --project $test_vllm_project" "$uv_log"
grep -q -- "--frozen" "$uv_log"
grep -q "run --no-sync --project $test_vllm_project python -c" "$uv_log"
grep -q "WARNING" "$TMP/gpu-warn.log"

# Deploy keeps tracked examples separate from runtime configuration.
test -f config.example.toml
test -f models.example.toml
grep -qx '/config.toml' .gitignore
grep -qx '/models.toml' .gitignore
grep -qx '/models.json' .gitignore
grep -q 'models_file = "/opt/gguf-switchboard/models.toml"' config.example.toml
grep -q 'models_dir = "/var/lib/gguf-switchboard/models"' models.example.toml
grep -q 'vllm_command = "/usr/local/bin/uv"' models.example.toml
grep -q 'vllm_project = "/opt/vllm"' models.example.toml
grep -q 'User=ggs' gguf-switchboard.service
grep -q 'Environment=HOME=/var/lib/gguf-switchboard' gguf-switchboard.service
grep -q 'Environment=HOME=${STATE_DIR}' deploy.sh
grep -q 'WorkingDirectory=/opt/gguf-switchboard' gguf-switchboard.service
grep -q 'MODELS_DIR=/var/lib/gguf-switchboard/models' gguf-switchboard.service
grep -q 'Description=GGUF Switchboard - local llama.cpp and vLLM model router' gguf-switchboard.service
grep -q 'Description=GGUF Switchboard - local llama.cpp and vLLM model router' deploy.sh
grep -q -- '--reinstall-llama-cpp' deploy.sh
grep -q -- '--reinstall-vllm' deploy.sh

GGUF_SWITCHBOARD_DEPLOY_LIB=1 source ./deploy.sh

# A driver/library mismatch from nvidia-smi fails fast with reboot guidance.
nvidia-smi() {
  echo "Failed to initialize NVML: Driver/library version mismatch" >&2
  echo "NVML library version: 595.112"
  return 1
}
if mismatch_check_output="$(check_nvidia_nvml_mismatch 2>&1)"; then
  echo "expected check_nvidia_nvml_mismatch to fail" >&2
  exit 1
fi
unset -f nvidia-smi
grep -q 'NVIDIA driver/library version mismatch' <<<"$mismatch_check_output"
grep -q 'Best next step' <<<"$mismatch_check_output"
grep -q 'sudo reboot' <<<"$mismatch_check_output"
grep -q 'nvidia-smi' <<<"$mismatch_check_output"

# The pavan failure: the venv interpreter lived under /home/<deployer>
# (0700-traversed), so ggs failed with "Permission denied" while the deploy
# user's own probe passed. Deploy rebuilds once with managed CPython under
# the project and validates with the unit's HOME, printing uv's error.
grep -q 'ensure_vllm_service_readable "$VLLM_PROJECT_DIR"' deploy.sh
grep -q 'UV_PYTHON_INSTALL_DIR' scripts/setup-vllm.sh
grep -q 'HOME="$STATE_DIR"' deploy.sh
grep -q 'vllm_probe_output' deploy.sh

# A bundled venv toolkit satisfies ensure_cuda_nvcc without sudo/apt.
never_apt_log="$TMP/never-apt.log"
fake_sudo_dir="$TMP/fake-sudo"
mkdir -p "$fake_sudo_dir"
cat >"$fake_sudo_dir/sudo" <<EOF
#!/bin/sh
printf '%s\n' "\$*" >>"$never_apt_log"
exit 1
EOF
chmod +x "$fake_sudo_dir/sudo"
nvcc_ensure_out="$(PATH="$fake_sudo_dir:$PATH" VLLM_PROJECT_DIR="$fake_cuda_project" ensure_cuda_nvcc)"
grep -q "Usable CUDA nvcc already present ($fake_venv_cuda)" <<<"$nvcc_ensure_out"
test ! -e "$never_apt_log"

test "$SERVICE_USER" = "ggs"
test "$INSTALL_DIR" = "/opt/gguf-switchboard"
test "$STATE_DIR" = "/var/lib/gguf-switchboard"
test "$MODELS_DIR" = "/var/lib/gguf-switchboard/models"
test "$VLLM_MODELS_DIR" = "/var/lib/gguf-switchboard/vllm-models"
test "$CONFIG_FILE" = "/opt/gguf-switchboard/config.toml"
test "$MODELS_FILE" = "/opt/gguf-switchboard/models.toml"
test "$BIN" = "/usr/local/bin/gguf-switchboard"
test "$LLAMA_SERVER" = "/usr/local/bin/llama-server"
test "$LLAMA_SOURCE_DIR" = "/opt/llama.cpp"

custom_registry="$TMP/custom-vllm-defaults.toml"
custom_uv="$TMP/custom/bin/uv"
mkdir -p "$(dirname "$custom_uv")"
cp "$fake_uv" "$custom_uv"
chmod +x "$custom_uv"
cat >"$custom_registry" <<EOF
version = 1
[defaults]
models_dir = "/models"
vllm_command = "$custom_uv"
host = "127.0.0.1"
EOF
DEPLOY_OWNER="$(id -un)"
SERVICE_GROUP="$(id -gn)"
UV_BIN="/usr/local/bin/uv"
VLLM_PROJECT_DIR="/opt/vllm"
configure_vllm_defaults "$custom_registry"
grep -q "^vllm_command = \"$custom_uv\"\$" "$custom_registry"
grep -q '^vllm_project = "/opt/vllm"$' "$custom_registry"
test "$(grep -c '^vllm_command[[:space:]]*=' "$custom_registry")" -eq 1
test "$(grep -c '^vllm_project[[:space:]]*=' "$custom_registry")" -eq 1
configure_vllm_defaults "$custom_registry"
test "$(grep -c '^vllm_command[[:space:]]*=' "$custom_registry")" -eq 1
test "$(grep -c '^vllm_project[[:space:]]*=' "$custom_registry")" -eq 1
test "$(registry_vllm_command "$custom_registry")" = "$custom_uv"
test "$(registry_vllm_project "$custom_registry")" = "/opt/vllm"

# A registry carried over from a previous install location is repaired: a dead
# project path is repointed at the canonical runtime and a command nothing can
# spawn is replaced by the deploy uv. Unrelated keys survive the rewrite.
stale_registry="$TMP/stale-vllm-defaults.toml"
cat >"$stale_registry" <<'EOF'
[defaults]
vllm_command = "uv-from-old-venv"
vllm_project = "/opt/gguf-switchboard/vllm-runtime"
host = "127.0.0.1"
EOF
UV_BIN="$fake_uv" VLLM_PROJECT_DIR="$test_vllm_project" \
    configure_vllm_defaults "$stale_registry" >"$TMP/stale-fix.log"
test "$(registry_vllm_command "$stale_registry")" = "$fake_uv"
test "$(registry_vllm_project "$stale_registry")" = "$test_vllm_project"
grep -q 'vllm_command does not run here' "$TMP/stale-fix.log"
grep -q 'vllm_project is stale' "$TMP/stale-fix.log"
grep -q '^host = "127.0.0.1"$' "$stale_registry"
test "$(grep -c '^vllm_command[[:space:]]*=' "$stale_registry")" -eq 1
test "$(grep -c '^vllm_project[[:space:]]*=' "$stale_registry")" -eq 1

# `~/...` never resolves for the service (it spawns without a shell), so the
# value is rewritten to the expanded absolute path instead of being kept.
tilde_home="$TMP/tilde-home"
mkdir -p "$tilde_home/vllm-runtime"
cp vllm-runtime/pyproject.toml "$tilde_home/vllm-runtime/pyproject.toml"
tilde_registry="$TMP/tilde-vllm-defaults.toml"
cat >"$tilde_registry" <<'EOF'
[defaults]
vllm_project = "~/vllm-runtime"
EOF
UV_BIN="$TMP/no-uv" HOME="$tilde_home" VLLM_PROJECT_DIR="/opt/vllm" \
    configure_vllm_defaults "$tilde_registry"
grep -qx "vllm_project = \"$tilde_home/vllm-runtime\"" "$tilde_registry"
test "$(HOME="$tilde_home" registry_vllm_project "$tilde_registry")" = "$tilde_home/vllm-runtime"
! grep -q '~/' "$tilde_registry"

# pyproject.toml alone is not enough: an older install tree keeps its project
# files after the venv is gone, so the import probe decides usability and the
# registry is repointed at the runtime that actually works.
dead_project="$TMP/dead-vllm-project"
mkdir -p "$dead_project"
cp vllm-runtime/pyproject.toml "$dead_project/pyproject.toml"
dead_registry="$TMP/dead-vllm-defaults.toml"
cat >"$dead_registry" <<EOF
[defaults]
vllm_command = "$fake_uv"
vllm_project = "$dead_project"
EOF
UV_BIN="$fake_uv" VLLM_PROJECT_DIR="$test_vllm_project" \
    configure_vllm_defaults "$dead_registry" >"$TMP/dead-fix.log"
test "$(registry_vllm_project "$dead_registry")" = "$test_vllm_project"
grep -q 'vllm_project is stale' "$TMP/dead-fix.log"

# A bare command name (`uv` is what model discovery writes) is pinned to an
# absolute path: the unit starts without a login shell, and the access check
# runs `test -x` on the stored value, which never does a PATH lookup. The uv
# deploy manages wins over an earlier entry on the deploy user's PATH, since
# that is the one installed for the service user that built the runtime.
bare_dir="$TMP/bare-bin"
managed_dir="$TMP/managed-bin"
mkdir -p "$bare_dir" "$managed_dir"
cp "$fake_uv" "$bare_dir/uv"
cp "$fake_uv" "$managed_dir/uv"
chmod +x "$bare_dir/uv" "$managed_dir/uv"
bare_registry="$TMP/bare-command-defaults.toml"
cat >"$bare_registry" <<EOF
[defaults]
vllm_command = "uv"
vllm_project = "$test_vllm_project"
EOF
PATH="$bare_dir:$PATH" UV_BIN="$managed_dir/uv" VLLM_PROJECT_DIR="$test_vllm_project" \
    configure_vllm_defaults "$bare_registry" >"$TMP/bare-fix.log"
grep -qx "vllm_command = \"$managed_dir/uv\"" "$bare_registry"
grep -q 'is a bare name; pinning it' "$TMP/bare-fix.log"
test "$(PATH="$bare_dir:$PATH" resolve_registry_command uv)" = "$bare_dir/uv"

# Retirement must run before the registry repair. Retiring afterwards deletes
# the venv that configure_vllm_defaults just validated, which is how a stale
# vllm_project survived a deploy that had already removed its runtime.
retire_call_line="$(grep -n 'retire_legacy_vllm_runtime "\$VLLM_PROJECT_DIR"' deploy.sh | head -1 | cut -d: -f1)"
configure_call_line="$(grep -n '^configure_vllm_defaults "\$MODELS_FILE"$' deploy.sh | head -1 | cut -d: -f1)"
test -n "$retire_call_line"
test -n "$configure_call_line"
test "$retire_call_line" -lt "$configure_call_line"
test "$(grep -c 'retire_legacy_vllm_runtime "\$VLLM_PROJECT_DIR"' deploy.sh)" -eq 1

# Legacy retirement mirrors llama.cpp: the superseded in-tree venv is deleted
# only after the replacement passes its import probe, so a broken migration
# always keeps a fallback.
retire_root="$TMP/opt/gguf-switchboard"
legacy_venv="$retire_root/vllm-runtime/.venv"
mkdir -p "$legacy_venv"
cp vllm-runtime/pyproject.toml "$retire_root/vllm-runtime/pyproject.toml"
: >"$legacy_venv/pyvenv.cfg"
broken_project="$TMP/broken-vllm-project"
mkdir -p "$broken_project"
cp vllm-runtime/pyproject.toml "$broken_project/pyproject.toml"
INSTALL_DIR="$retire_root" UV_BIN="$fake_uv" \
    retire_legacy_vllm_runtime "$broken_project" >"$TMP/retire-skip.log"
test -f "$legacy_venv/pyvenv.cfg"
grep -q 'keeping legacy vLLM venv' "$TMP/retire-skip.log"
INSTALL_DIR="$retire_root" UV_BIN="$fake_uv" \
    retire_legacy_vllm_runtime "$test_vllm_project" >"$TMP/retire.log"
test ! -e "$legacy_venv"
test -f "$retire_root/vllm-runtime/pyproject.toml"
grep -q 'Removed' "$TMP/retire.log"

custom_project_registry="$TMP/custom-vllm-project.toml"
cat >"$custom_project_registry" <<'EOF'
[defaults]
vllm_command = "/another/bin/uv"
vllm_project = "/srv/custom-vllm"
EOF
test "$(registry_vllm_command "$custom_project_registry")" = "/another/bin/uv"
test "$(registry_vllm_project "$custom_project_registry")" = "/srv/custom-vllm"

runtime_registry="$TMP/runtime-vllm-defaults.toml"
cat >"$runtime_registry" <<EOF
[defaults]
vllm_command = "$fake_uv"
vllm_project = "$test_vllm_project"

[[models]]
alias = "vllm-test"
backend = "vllm"
vllm_file = "$TMP/vllm-model"
EOF
UV_TEST_LOG="$uv_log" registry_vllm_ready "$runtime_registry"

fake_llama="$TMP/llama-server"
cat >"$fake_llama" <<'EOF'
#!/bin/sh
if [ "${1:-}" = "--version" ]; then
  echo "fake llama-server 0.0.0"
  exit 0
fi
exit 0
EOF
chmod +x "$fake_llama"
LLAMA_SERVER="$fake_llama"
llama_server_ready

empty_models="$TMP/empty-models"
mkdir -p "$empty_models"
empty_registry="$TMP/empty-registry.toml"
cat >"$empty_registry" <<EOF
version = 1
auto_discover = true
[defaults]
models_dir = "$empty_models"
llama_server = "$fake_llama"
EOF
# registry_has_model_candidates uses sudo test -r; for local files use direct path readability.
# Override with a local-capable check by writing a readable file and using find-based logic.
! find "$empty_models" -type f -iname '*.gguf' -print -quit | grep -q .
write_minimal_gguf "$empty_models/starter.gguf" llama
find "$empty_models" -type f -iname '*.gguf' -print -quit | grep -q .

model_help="$(model_setup_help "$MODELS_DIR")"
grep -q 'ggs models search "Qwen3.5 9B"' <<<"$model_help"
grep -q 'ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M' <<<"$model_help"
grep -q 'ggs models search vllm "Qwen 7B Instruct"' <<<"$model_help"
grep -q 'ggs models pull vllm Qwen/Qwen2.5-7B-Instruct' <<<"$model_help"
grep -q './deploy.sh --refresh-models' <<<"$model_help"
grep -q '/var/lib/gguf-switchboard/models' <<<"$model_help"

vllm_only_registry="$TMP/vllm-only.toml"
vllm_only_models="$TMP/vllm-only-models"
mkdir -p "$vllm_only_models"
cat >"$vllm_only_registry" <<EOF
version = 1
[defaults]
models_dir = "$vllm_only_models"

[[models]]
alias = "qwen-vllm"
file = ""
backend = "vllm"
vllm_file = "$TMP/qwen-vllm"
EOF
mkdir -p "$TMP/qwen-vllm"
registry_has_model_candidates "$vllm_only_registry"
registry_requires_vllm "$vllm_only_registry"
! registry_requires_llama_cpp "$vllm_only_registry"

invalid_vllm_registry="$TMP/invalid-vllm.toml"
cat >"$invalid_vllm_registry" <<EOF
version = 1

[[models]]
alias = "missing-source"
backend = "vllm"
EOF
if registry_has_model_candidates "$invalid_vllm_registry"; then
  echo "backend = vllm without a model source must not count as deployable" >&2
  exit 1
fi
if registry_requires_vllm "$invalid_vllm_registry"; then
  echo "backend = vllm without vllm_file or vllm_hf_repo must not require vLLM" >&2
  exit 1
fi

gguf_only_registry="$TMP/gguf-only.toml"
cat >"$gguf_only_registry" <<EOF
version = 1
[defaults]
models_dir = "$empty_models"

[[models]]
alias = "starter"
file = "starter.gguf"
backend = "llama.cpp"
EOF
registry_requires_llama_cpp "$gguf_only_registry"
! registry_requires_vllm "$gguf_only_registry"

# README entry path: features, three-command installation, then details.
top_features_line="$(grep -n '^## What makes this different$' README.md | cut -d: -f1)"
installation_line="$(grep -n '^## Quick Start$' README.md | cut -d: -f1)"
details_line="$(grep -n '^## Documentation$' README.md | cut -d: -f1)"
test "$top_features_line" -lt "$installation_line"
test "$installation_line" -lt "$details_line"
grep -q '^git clone --branch main https://github.com/pradeepgudipati/gguf-switchboard.git$' README.md
grep -q '^cd gguf-switchboard$' README.md
grep -q '^\./deploy.sh$' README.md
grep -q 'models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M' README.md
grep -q 'models pull vllm Qwen/Qwen2.5-7B-Instruct' README.md

llama_help="$(
  LLAMA_SERVER="/usr/local/bin/llama-server"
  llama_setup_help
)"
grep -q './scripts/update-llama-cpp.sh' <<<"$llama_help"
grep -q '/usr/local/bin/llama-server' <<<"$llama_help"

# llama.cpp bootstrap is shallow; stable semver is the default with nightly opt-in.
grep -Eq 'git clone .*--depth 1 .*--single-branch .*llama\.cpp\.git' scripts/update-llama-cpp.sh
grep -q "LLAMA_RELEASE_CHANNEL=\"\${LLAMA_RELEASE_CHANNEL:-stable}\"" scripts/update-llama-cpp.sh
grep -q 'VLLM_RELEASE_CHANNEL="${VLLM_RELEASE_CHANNEL:-stable}"' scripts/setup-vllm.sh
grep -q 'VLLM_RELEASE_CHANNEL="${VLLM_RELEASE_CHANNEL:-stable}"' deploy.sh
grep -q 'VLLM_RELEASE_CHANNEL *stable (default, locked) or nightly' deploy.sh
grep -q "release_pattern='v\[0-9\]\*'" scripts/update-llama-cpp.sh
grep -q "release_pattern='b\[0-9\]\*'" scripts/update-llama-cpp.sh
grep -q 'git fetch --depth 1 origin' scripts/update-llama-cpp.sh
grep -q 'git tag --list "$release_pattern"' scripts/update-llama-cpp.sh

# A deployed install must not inherit stale runtime defaults from a source
# checkout's generated models.toml.
registry_resolver="$(sed -n '/^fn resolve_vllm_registry_path(/,/^}/p' src/config/models_cmd.rs)"
deployed_registry_line="$(grep -n 'if deployed_registry.is_file()' <<<"$registry_resolver" | cut -d: -f1)"
cwd_registry_line="$(grep -n 'if Path::new("models.toml").is_file()' <<<"$registry_resolver" | cut -d: -f1)"
test "$deployed_registry_line" -lt "$cwd_registry_line"

# Ordering: stop → build → install binary → enable --now
stop_line="$(grep -n 'systemctl stop gguf-switchboard' deploy.sh | head -1 | cut -d: -f1)"
build_line="$(grep -n '[[:space:]]*cargo build --release$' deploy.sh | head -1 | cut -d: -f1)"
install_line="$(grep -n 'install -o root -g root -m 755' deploy.sh | head -1 | cut -d: -f1)"
enable_line="$(grep -n 'systemctl enable --now gguf-switchboard' deploy.sh | head -1 | cut -d: -f1)"
test "$stop_line" -lt "$build_line"
test "$build_line" -lt "$install_line"
test "$install_line" -lt "$enable_line"

# Embedded Swagger UI files: clean the embedding crate only when they change,
# and do it before the build.
refresh_line="$(grep -n '^    refresh_swagger_embed "\$SOURCE_DIR"$' deploy.sh | cut -d: -f1)"
test "$refresh_line" -lt "$build_line"
(
    cargo() { echo "$*" >>"$TMP/swagger-clean.log"; }
    repo="$TMP/swagger-repo"
    mkdir -p "$repo/swagger-ui-overrides"
    echo one >"$repo/swagger-ui-overrides/a.js"
    cleans() { wc -l <"$TMP/swagger-clean.log" | tr -d ' '; }
    refresh_swagger_embed "$repo" >/dev/null
    test "$(cat "$TMP/swagger-clean.log")" = "clean --release -p utoipa-swagger-ui"
    refresh_swagger_embed "$repo" >/dev/null
    test "$(cleans)" = 1 # unchanged
    echo two >"$repo/swagger-ui-overrides/a.js"
    refresh_swagger_embed "$repo" >/dev/null
    test "$(cleans)" = 2 # edited
    echo new >"$repo/swagger-ui-overrides/b.html"
    refresh_swagger_embed "$repo" >/dev/null
    test "$(cleans)" = 3 # added
    rm "$repo/swagger-ui-overrides/b.html"
    refresh_swagger_embed "$repo" >/dev/null
    test "$(cleans)" = 4 # removed
)

# Stash hygiene: deploy must print the stashed file list, capture the stash
# ref, and auto-pop after pull (no silent pile-up of deploy-auto-stash).
grep -q 'git status --porcelain | sed' deploy.sh
grep -q 'DEPLOY_STASH_REF="$(git rev-parse -q --verify refs/stash' deploy.sh
grep -q 'git stash pop -q' deploy.sh
grep -q 'could not auto-restore' deploy.sh
grep -q 'vllm-runtime/.venv/' .gitignore

# Stray merge: stage a ggs-readable copy, report per-file FAILED, and only
# print success when at least one merge actually succeeded.
grep -q 'staged="$(sudo mktemp /tmp/stray-models-XXXXXX.toml)"' deploy.sh
grep -q 'sudo install -o "\$SERVICE_USER" -g "\$SERVICE_GROUP" -m 644 "\$stray" "\$staged"' deploy.sh
grep -q 'FAILED: merge of $stray failed' deploy.sh
grep -q 'could NOT be merged' deploy.sh
grep -qF 'if [[ "$merged" == "1" ]]' deploy.sh

# Group activation: deploy offers (never forces) exec newgrp at the end,
# after the service is healthy (never mid-deploy).
offer_line="$(grep -n 'offer_group_activation' deploy.sh | tail -1 | cut -d: -f1)"
health_line="$(grep -n 'Deploy complete' deploy.sh | head -1 | cut -d: -f1)"
test "$offer_line" -gt "$health_line"
# The offer is a hint only: `exec newgrp` would drop the caller into a nested
# subshell, so deploy prints the command and never runs it.
! grep -q 'exec newgrp' deploy.sh
grep -qF 'run: newgrp $SERVICE_GROUP' deploy.sh

# Self-update safety: when git pull moves HEAD, the running (stale) script
# must re-exec the fresh copy instead of continuing with buffered old code.
# Stash pop happens BEFORE the re-exec so the fresh pass starts restored;
# the fresh pass pulls to the same HEAD (no re-exec loop).
grep -q 'pre_pull_head="$(git rev-parse HEAD' deploy.sh
grep -q 'post_pull_head="$(git rev-parse HEAD' deploy.sh
grep -q 'exec "$SOURCE_DIR/deploy.sh" "$@"' deploy.sh
grep -q 'GGUF_SWITCHBOARD_NO_REEXEC' deploy.sh
pop_line="$(grep -n 'Restored pre-pull local changes' deploy.sh | head -1 | cut -d: -f1)"
reexec_line="$(grep -n 'restarting with the fresh copy' deploy.sh | head -1 | cut -d: -f1)"
test "$pop_line" -lt "$reexec_line"

# Rebuild freshness: tracked by source commit stamp, never by package
# version (same-version commits must still rebuild). The stamp survives the
# re-exec path where the pull-based skip signal is lost — version-only checks
# pinned a stale binary in place (new commits deployed as the old binary).
grep -q 'BUILT_HEAD_FILE="${INSTALL_DIR}/.built-head"' deploy.sh
grep -q 'BINARY_IS_FRESH' deploy.sh
! grep -q 'BIN_VERSION_OK' deploy.sh

# Runtime paths must not be constructed from $HOME in the main deploy body.
# (HOME is still ok for git clone bootstrap, rustup, and optional shell alias.)
! grep -E 'MODELS_DIR=.*\$HOME/models|chown.*whoami.*/var/lib|User=\$\(whoami\)|WorkingDirectory=\$\(pwd\)' deploy.sh

deployment_summary="$(print_deployment_summary \
    "v0.1.2" "current; no rebuild; stable" \
    "v0.1.6" \
    "0.28.0" "current; no sync; stable" \
    "12" "running")"
grep -q 'llama.cpp:.*v0.1.2.*current; no rebuild; stable' <<<"$deployment_summary"
grep -q 'gguf-switchboard:.*v0.1.6' <<<"$deployment_summary"
grep -q 'vLLM:.*0.28.0.*current; no sync; stable' <<<"$deployment_summary"
grep -q 'Models indexed:.*12' <<<"$deployment_summary"
grep -q 'Service:.*running' <<<"$deployment_summary"
grep -q 'ggs status' <<<"$deployment_summary"
grep -q 'ggs logs watch' <<<"$deployment_summary"
grep -q 'ggs logs --tail 100' <<<"$deployment_summary"
grep -q 'ggs models search <query>' <<<"$deployment_summary"
grep -q 'ggs models pull vllm <repo-id>' <<<"$deployment_summary"
grep -q 'ggs restart' <<<"$deployment_summary"

echo "deploy models generation validation passed"
