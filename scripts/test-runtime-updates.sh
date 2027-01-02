#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=runtime-update-lib.sh
source "$ROOT/scripts/runtime-update-lib.sh"

assert_eq() {
    local expected="$1"
    local actual="$2"
    local label="$3"
    if [[ "$actual" != "$expected" ]]; then
        echo "$label: expected '$expected', got '$actual'" >&2
        exit 1
    fi
}

latest_llama="$({
    printf '%s\n' b999 b1001 b1000 v0.1.2 invalid b1001
} | latest_numbered_llama_tag)"
assert_eq "b1001" "$latest_llama" "latest numbered llama.cpp tag"

latest_stable_llama="$({
    printf '%s\n' v0.1.2 v0.1.10 v0.2.0-rc1 b1001 invalid v0.1.9
} | latest_semver_llama_tag)"
assert_eq "v0.1.10" "$latest_stable_llama" "latest semantic llama.cpp release"

stable_desc="$({
    printf '%s\n' v0.1.2 v0.1.10 v0.2.0-rc1 b1001 invalid v0.1.9 v0.1.10
} | list_semver_llama_tags_desc | tr '\n' ' ')"
assert_eq "v0.1.10 v0.1.9 v0.1.2 " "$stable_desc" "stable tags listed newest-first deduped"

numbered_desc="$({
    printf '%s\n' b999 b1001 b1000 v0.1.2 invalid b1001
} | list_numbered_llama_tags_desc | tr '\n' ' ')"
assert_eq "b1001 b1000 b999 " "$numbered_desc" "numbered tags listed newest-first deduped"

llama_tag_version_gt "v0.1.10" "v0.1.9"
! llama_tag_version_gt "v0.1.9" "v0.1.10"
! llama_tag_version_gt "v0.1.10" "v0.1.10"
llama_tag_version_gt "b1001" "b1000"
! llama_tag_version_gt "" "b1000"

llama_update_required "b1000" "b1001" true
! llama_update_required "b1001" "b1001" true
llama_update_required "b1001" "b1001" false
llama_update_required "" "b1001" true

nvml_mismatch_output="$(printf '%s\n' \
    'Failed to initialize NVML: Driver/library version mismatch' \
    'NVML library version: 595.112')"
is_nvml_driver_library_mismatch "$nvml_mismatch_output"
! is_nvml_driver_library_mismatch "GPU 0: Test GPU (UUID: GPU-test)"

vllm_json='{
  "releases": {
    "0.27.4": [{"yanked": false}],
    "0.28.0": [{"yanked": false}],
    "0.28.1": [{"yanked": true}],
    "0.28.2": [{"yanked": false}],
    "0.29.0": [{"yanked": false}],
    "0.28.3rc1": [{"yanked": false}]
  }
}'
latest_vllm="$(printf '%s\n' "$vllm_json" | latest_stable_vllm_version "0.28" "0.29")"
assert_eq "0.28.2" "$latest_vllm" "latest compatible vLLM release"

vllm_update_required "0.28.0" "0.28.2" true
! vllm_update_required "0.28.2" "0.28.2" true
vllm_update_required "0.28.2" "0.28.2" false
vllm_update_required "" "0.28.2" true

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bin" "$TMP/project"
printf '%s\n' '[project]' >"$TMP/project/pyproject.toml"

cat >"$TMP/bin/curl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
output=""
while [[ "$#" -gt 0 ]]; do
    if [[ "$1" == "-o" ]]; then
        output="$2"
        shift 2
    else
        shift
    fi
done
cat >"$output" <<'INSTALLER'
#!/usr/bin/env sh
cat >"$UV_INSTALL_DIR/uv" <<'UV'
#!/usr/bin/env sh
if [ "${1:-}" = "run" ]; then
    echo "0.28.2"
fi
exit 0
UV
chmod +x "$UV_INSTALL_DIR/uv"
INSTALLER
EOF
chmod +x "$TMP/bin/curl"

cat >"$TMP/bin/sudo" <<'EOF'
#!/usr/bin/env sh
exec "$@"
EOF
chmod +x "$TMP/bin/sudo"

GGUF_SWITCHBOARD_VLLM_LIB=1 source "$ROOT/scripts/setup-vllm.sh"
PATH="$TMP/bin:$PATH"
UV_BIN="$TMP/bin/uv"
UV_INSTALL_URL="https://example.invalid/uv-installer.sh"
setup_vllm "$TMP/project" >/dev/null

cat >"$TMP/project/pyproject.toml" <<'EOF'
[project]
dependencies = ["vllm>=0.28,<0.29"]
EOF
cat >"$TMP/bin/curl" <<EOF
#!/usr/bin/env sh
printf '%s\n' '$vllm_json'
EOF
chmod +x "$TMP/bin/curl"
cat >"$TMP/bin/uv" <<'EOF'
#!/usr/bin/env sh
printf '%s\n' "$*" >>"$UV_TEST_LOG"
if [ "${1:-}" = "run" ]; then
    echo "0.28.2"
fi
# Locked fast path: `sync --locked --check` succeeds -> locked already current.
if [ "${1:-}" = "sync" ] && [ "${2:-}" = "--locked" ]; then
    exit 0
fi
exit 0
EOF
chmod +x "$TMP/bin/uv"
cat >"$TMP/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env sh
echo "GPU 0: Test GPU (UUID: GPU-test)"
EOF
chmod +x "$TMP/bin/nvidia-smi"
: >"$TMP/current-uv.log"
printf '%s\n' 'name = "vllm"' 'version = "0.28.2"' >"$TMP/project/uv.lock"
current_vllm_output="$(
    PATH="$TMP/bin:$PATH" \
    UV_BIN="$TMP/bin/uv" \
    UV_TEST_LOG="$TMP/current-uv.log" \
    CUDA_VISIBLE_DEVICES="0" \
    ensure_vllm_current "$TMP/project"
)"
grep -q 'already current (0.28.2, locked, stable channel); skipping sync' <<<"$current_vllm_output"
! grep -q '^sync --project' "$TMP/current-uv.log"
# The import probe (not `vllm --version`) must drive readiness checks.
grep -q 'vllm_ready probe' "$TMP/current-uv.log"
! grep -q 'vllm --version' "$TMP/current-uv.log"

# Nightly channel skips the locked fast path and re-resolves against PyPI.
: >"$TMP/nightly-uv.log"
nightly_vllm_output="$(
    PATH="$TMP/bin:$PATH" \
    UV_BIN="$TMP/bin/uv" \
    UV_TEST_LOG="$TMP/nightly-uv.log" \
    CUDA_VISIBLE_DEVICES="0" \
    VLLM_RELEASE_CHANNEL=nightly \
    ensure_vllm_current "$TMP/project"
)"
grep -q 'already current (0.28.2, nightly channel); skipping sync' <<<"$nightly_vllm_output"
! grep -q 'locked' <<<"$nightly_vllm_output"

# Invalid channel fails fast.
if PATH="$TMP/bin:$PATH" UV_BIN="$TMP/bin/uv" CUDA_VISIBLE_DEVICES="0" \
    VLLM_RELEASE_CHANNEL=beta ensure_vllm_current "$TMP/project" >/dev/null 2>&1; then
    echo "VLLM_RELEASE_CHANNEL=beta must be rejected" >&2
    exit 1
fi
rm -f "$TMP/project/uv.lock"

mkdir -p "$TMP/llama-source/.git/objects" "$TMP/llama-prefix/bin" \
    "$TMP/llama-prefix/share/gguf-switchboard"
cat >"$TMP/bin/git" <<'EOF'
#!/usr/bin/env sh
if [ "${1:-}" = "ls-remote" ]; then
    printf '%s\trefs/tags/b1000\n' aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    printf '%s\trefs/tags/b1001\n' bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
    printf '%s\trefs/tags/v0.1.1\n' cccccccccccccccccccccccccccccccccccccccc
    printf '%s\trefs/tags/v0.1.2\n' dddddddddddddddddddddddddddddddddddddddd
    exit 0
fi
exit 1
EOF
chmod +x "$TMP/bin/git"
cat >"$TMP/llama-prefix/bin/llama-server" <<'EOF'
#!/usr/bin/env sh
if [ "${1:-}" = "--version" ]; then
    echo "version: 1001 (test)"
fi
exit 0
EOF
chmod +x "$TMP/llama-prefix/bin/llama-server"
printf '%s\n' v0.1.2 >"$TMP/llama-prefix/share/gguf-switchboard/llama-cpp-release"

llama_output="$(
    PATH="$TMP/bin:$PATH" \
    LLAMA_DIR="$TMP/llama-source" \
    PREFIX="$TMP/llama-prefix" \
    SKIP_SERVICE=1 \
    "$ROOT/scripts/update-llama-cpp.sh"
)"
grep -q 'already current (v0.1.2, stable channel); skipping rebuild' <<<"$llama_output"
! grep -q 'Configuring CUDA build' <<<"$llama_output"

printf '%s\n' b1001 >"$TMP/llama-prefix/share/gguf-switchboard/llama-cpp-release"
nightly_llama_output="$(
    PATH="$TMP/bin:$PATH" \
    LLAMA_DIR="$TMP/llama-source" \
    PREFIX="$TMP/llama-prefix" \
    LLAMA_RELEASE_CHANNEL=nightly \
    SKIP_SERVICE=1 \
    "$ROOT/scripts/update-llama-cpp.sh"
)"
grep -q 'already current (b1001, nightly channel); skipping rebuild' <<<"$nightly_llama_output"
! grep -q 'Configuring CUDA build' <<<"$nightly_llama_output"

for tool in cmake nproc readelf ldd; do
    cat >"$TMP/bin/$tool" <<'EOF'
#!/usr/bin/env sh
exit 0
EOF
    chmod +x "$TMP/bin/$tool"
done
cat >"$TMP/bin/nvcc" <<'EOF'
#!/usr/bin/env sh
if [ "${1:-}" = "--version" ]; then
    echo "Cuda compilation tools, release 12.4, V12.4.131"
fi
exit 0
EOF
chmod +x "$TMP/bin/nvcc"
cat >"$TMP/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env sh
echo "Failed to initialize NVML: Driver/library version mismatch" >&2
echo "NVML library version: 595.112"
exit 1
EOF
chmod +x "$TMP/bin/nvidia-smi"
if PATH="$TMP/bin:$PATH" \
    LLAMA_DIR="$TMP/llama-source" \
    PREFIX="$TMP/llama-prefix" \
    LLAMA_CUDA=ON \
    FORCE_REBUILD=1 \
    SKIP_SERVICE=1 \
    "$ROOT/scripts/update-llama-cpp.sh" >"$TMP/llama-mismatch.log" 2>&1; then
    echo "expected update-llama-cpp.sh to fail on NVML mismatch" >&2
    exit 1
fi
grep -q 'NVIDIA driver/library version mismatch detected' "$TMP/llama-mismatch.log"
grep -q 'Failed to initialize NVML' "$TMP/llama-mismatch.log"
grep -q 'Best next step' "$TMP/llama-mismatch.log"
grep -q 'sudo reboot' "$TMP/llama-mismatch.log"
grep -q 'nvidia-smi' "$TMP/llama-mismatch.log"
! grep -q 'Configuring CUDA build' "$TMP/llama-mismatch.log"

echo "runtime update decision validation passed"
