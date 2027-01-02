#!/usr/bin/env bash
# Idempotent CUDA (or CPU fallback) build + install of llama.cpp's llama-server
# into PREFIX. On hosts without an NVIDIA CUDA toolchain (no nvcc/nvidia-smi,
# e.g. Intel-only NUCs) it builds a CPU-only binary instead of aborting.
# Restarts gguf-switchboard when the systemd unit exists; otherwise ignores it.
#
# Usage (as your normal user — script sudo's only where needed):
#   ./scripts/update-llama-cpp.sh
#
# Env overrides:
#   LLAMA_CUDA=auto|ON|OFF  Backend to build (default auto: ON when nvcc +
#                            nvidia-smi are present, else OFF for CPU-only)
#   LLAMA_DIR   Source tree (default: $HOME/llama.cpp standalone; deploy.sh uses /opt/llama.cpp)
#   PREFIX      Install prefix (default: /usr/local)
#   SERVICE     systemd unit name (default: gguf-switchboard)
#   SKIP_PULL=1 Skip git pull
#   SKIP_SERVICE=1  Never touch systemd
#   FORCE_REBUILD=1 Rebuild even when the installed release is current
#   LLAMA_RELEASE_CHANNEL=stable  Track manual vMAJOR.MINOR.PATCH releases (default)
#   LLAMA_RELEASE_CHANNEL=nightly Track automated bNNNNN snapshots
#   LLAMA_MAX_CANDIDATES=N        How many recent releases to try newest-first before
#                                 giving up (default 5). When the newest stable tag is
#                                 broken upstream, the script falls back to the previous
#                                 stable tag automatically instead of aborting.
#   LLAMA_BUILD_UI=ON             Build the bundled llama-server web UI (default OFF —
#                                 the switchboard proxies the API and serves its own UI, so the
#                                 embedded one is dead weight; OFF also dodges upstream
#                                 UI-asset provisioning failures, e.g. v1.0.0 #32780)
#   LLAMA_USE_PREBUILT_UI=ON      Embed prebuilt UI assets from tools/ui/dist (default OFF)
set -euo pipefail

# If invoked via sudo, keep the invoking user's home for LLAMA_DIR defaults.
if [[ -n "${SUDO_USER:-}" && "${EUID}" -eq 0 ]]; then
  _home="$(getent passwd "$SUDO_USER" | cut -d: -f6 || true)"
  if [[ -n "${_home}" ]]; then
    HOME="${_home}"
  fi
fi

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
PREFIX="${PREFIX:-/usr/local}"
SERVICE="${SERVICE:-gguf-switchboard}"
INSTALLED_BIN="${PREFIX}/bin/llama-server"
RELEASE_MARKER="${LLAMA_RELEASE_MARKER:-${PREFIX}/share/gguf-switchboard/llama-cpp-release}"
LLAMA_RELEASE_CHANNEL="${LLAMA_RELEASE_CHANNEL:-stable}"
LLAMA_CUDA="${LLAMA_CUDA:-auto}"
case "$LLAMA_CUDA" in
  auto)
    if command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
      LLAMA_CUDA="ON"
    else
      LLAMA_CUDA="OFF"
    fi
    ;;
  ON|OFF|1|0) ;;
  *)
    echo "ERROR: LLAMA_CUDA must be 'auto', 'ON', or 'OFF'." >&2
    exit 2
    ;;
esac
# Normalize 1/0 to ON/OFF for the cmake flag.
if [[ "$LLAMA_CUDA" == "1" ]]; then LLAMA_CUDA="ON"; fi
if [[ "$LLAMA_CUDA" == "0" ]]; then LLAMA_CUDA="OFF"; fi
if [[ "$LLAMA_CUDA" == "OFF" ]]; then
  echo "==> No CUDA toolchain detected (or LLAMA_CUDA=OFF); building CPU-only llama-server."
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=runtime-update-lib.sh
source "$SCRIPT_DIR/runtime-update-lib.sh"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: missing required command: $1" >&2
    exit 1
  }
}

service_installed() {
  systemctl cat "${SERVICE}.service" >/dev/null 2>&1
}

need git

case "$LLAMA_RELEASE_CHANNEL" in
  stable)
    release_pattern='v[0-9]*'
    ;;
  nightly)
    release_pattern='b[0-9]*'
    ;;
  *)
    echo "ERROR: LLAMA_RELEASE_CHANNEL must be 'stable' or 'nightly'." >&2
    exit 2
    ;;
esac

LLAMA_MAX_CANDIDATES="${LLAMA_MAX_CANDIDATES:-5}"

echo "==> Checking llama.cpp ${LLAMA_RELEASE_CHANNEL} release at ${LLAMA_DIR}"
if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  mkdir -p "$(dirname "$LLAMA_DIR")"
  git clone --depth 1 --single-branch https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cd "$LLAMA_DIR"
release_check_failed=false
all_tags=""
if [[ "${SKIP_PULL:-0}" != "1" ]]; then
  if ! remote_tags="$(git ls-remote --tags --refs origin "$release_pattern")"; then
    release_check_failed=true
  else
    all_tags="$(printf '%s\n' "$remote_tags" | awk -F/ '{ print $3 }')"
  fi
else
  all_tags="$(git tag --list "$release_pattern")"
fi

candidates=()
if [[ "$release_check_failed" != "true" && -n "$all_tags" ]]; then
  if [[ "$LLAMA_RELEASE_CHANNEL" == "stable" ]]; then
    while IFS= read -r line; do
      [[ -n "$line" ]] && candidates+=("$line")
    done < <(printf '%s\n' "$all_tags" | list_semver_llama_tags_desc | head -n "$LLAMA_MAX_CANDIDATES")
  else
    while IFS= read -r line; do
      [[ -n "$line" ]] && candidates+=("$line")
    done < <(printf '%s\n' "$all_tags" | list_numbered_llama_tags_desc | head -n "$LLAMA_MAX_CANDIDATES")
  fi
fi
latest_release=""
if [[ "${#candidates[@]}" -gt 0 ]]; then
  latest_release="${candidates[0]}"
fi

runtime_ready=false
if [[ -x "$INSTALLED_BIN" ]] && "$INSTALLED_BIN" --version >/dev/null 2>&1; then
  if [[ "$LLAMA_CUDA" == "ON" ]]; then
    if "$INSTALLED_BIN" --list-devices >/dev/null 2>&1; then
      runtime_ready=true
    fi
  else
    runtime_ready=true
  fi
fi

installed_release=""
if [[ -r "$RELEASE_MARKER" ]]; then
  installed_release="$(tr -d '[:space:]' <"$RELEASE_MARKER")"
elif [[ "$runtime_ready" == "true" ]]; then
  installed_build="$("$INSTALLED_BIN" --version 2>&1 | sed -nE 's/.*version:[[:space:]]*([0-9]+).*/\1/p' | head -n 1)"
  [[ -n "$installed_build" ]] && installed_release="b${installed_build}"
fi

if [[ "$release_check_failed" == "true" ]]; then
  if [[ "$runtime_ready" == "true" ]]; then
    echo "WARNING: llama.cpp release check failed; keeping ${installed_release:-installed runtime}." >&2
    exit 0
  fi
  echo "ERROR: llama.cpp release check failed and no working runtime is installed." >&2
  exit 1
fi

if [[ -z "$latest_release" ]]; then
  if [[ "$runtime_ready" == "true" ]]; then
    echo "WARNING: Could not determine the latest llama.cpp ${LLAMA_RELEASE_CHANNEL} release; keeping ${installed_release:-installed runtime}." >&2
    exit 0
  fi
  echo "ERROR: Could not determine the latest llama.cpp ${LLAMA_RELEASE_CHANNEL} release and no working runtime is installed." >&2
  exit 1
fi

if [[ "${FORCE_REBUILD:-0}" != "1" ]] && ! llama_update_required "$installed_release" "$latest_release" "$runtime_ready"; then
  if [[ ! -r "$RELEASE_MARKER" ]]; then
    marker_tmp="$(mktemp)"
    printf '%s\n' "$latest_release" >"$marker_tmp"
    sudo mkdir -p "$(dirname "$RELEASE_MARKER")"
    sudo install -o root -g root -m 644 "$marker_tmp" "$RELEASE_MARKER"
    rm -f "$marker_tmp"
  fi
  echo "==> llama.cpp already current ($latest_release, ${LLAMA_RELEASE_CHANNEL} channel); skipping rebuild."
  exit 0
fi

# A prior sudo run in this tree leaves .git/objects root-owned and `git
# stash` then dies with `insufficient permission ... .git/objects`.
# Self-heal ownership (same class of issue as the root-owned build/ dir).
# Probe .git/objects too, not just top-level .git: in the observed failure the
# top-level dir was still writable, so a top-level-only probe missed it and
# the stash died on the first object write.
if [[ -d "${LLAMA_DIR}/.git" ]] && ! { touch "${LLAMA_DIR}/.git/.deploy-writability-check-$$" 2>/dev/null && touch "${LLAMA_DIR}/.git/objects/.deploy-writability-check-$$" 2>/dev/null; }; then
  LLAMA_OWNER="${SUDO_USER:-$(id -un)}"
  echo "==> ${LLAMA_DIR}/.git not fully writable (likely root-owned from a prior sudo run); fixing ownership to ${LLAMA_OWNER} with sudo..."
  sudo chown -R "$LLAMA_OWNER" "${LLAMA_DIR}/.git"
  rm -f "${LLAMA_DIR}/.git/.deploy-writability-check-$$" "${LLAMA_DIR}/.git/objects/.deploy-writability-check-$$" 2>/dev/null || true
else
  rm -f "${LLAMA_DIR}/.git/.deploy-writability-check-$$" "${LLAMA_DIR}/.git/objects/.deploy-writability-check-$$" 2>/dev/null || true
fi
# A dirty build tree must never abort the deploy — but someone's local work
# must never be silently discarded either. Stash (incl. untracked) and build
# from the clean tag; the stash stays for manual recovery (no auto-pop: it
# could conflict with the new tag and re-dirty the tree).
if [[ -n "$(git status --porcelain)" ]]; then
  LLAMA_STASH_LABEL="llama-cpp-local-$(date +%Y%m%d-%H%M%S)"
  echo "==> Local changes in ${LLAMA_DIR}; stashing as '$LLAMA_STASH_LABEL' (build uses clean tag):"
  git status --porcelain | sed 's/^/    /'
  if ! git stash push --include-untracked --message "$LLAMA_STASH_LABEL" >/dev/null; then
    echo "ERROR: could not stash local changes in ${LLAMA_DIR}." >&2
    echo "       Check ownership: ls -ld ${LLAMA_DIR}/.git ${LLAMA_DIR}/.git/objects" >&2
    echo "       Fix: sudo chown -R $(id -un) ${LLAMA_DIR}/.git" >&2
    exit 1
  fi
  LLAMA_STASH_REF="$(git rev-parse -q --verify refs/stash || true)"
  echo "    Stashed. (Recover: git stash show --name-only ${LLAMA_STASH_REF:-stash@{0}} / git stash pop)"
fi

if [[ "$LLAMA_CUDA" == "ON" ]]; then
  echo "==> Checking CUDA toolchain"
  need nvcc
  need nvidia-smi
  need cmake
  need nproc
  need readelf
  need ldd
  nvcc --version
  nvidia_smi_output=""
  if nvidia_smi_output="$(nvidia-smi 2>&1)"; then
    nvidia_smi_ok=true
  else
    nvidia_smi_ok=false
  fi
  if is_nvml_driver_library_mismatch "$nvidia_smi_output"; then
    printf '%s\n' "$nvidia_smi_output" >&2
    echo "ERROR: NVIDIA driver/library version mismatch detected." >&2
    print_nvml_mismatch_help
    exit 3
  fi
  if [[ "$nvidia_smi_ok" != "true" ]]; then
    printf '%s\n' "$nvidia_smi_output" >&2
    echo "ERROR: nvidia-smi failed; cannot verify the CUDA/GPU toolchain." >&2
    exit 1
  fi
  printf '%s\n' "$nvidia_smi_output"
else
  echo "==> Checking CPU build toolchain"
  need cmake
  need nproc
  need readelf
  need ldd
fi

# ccache turns tag-to-tag llama.cpp rebuilds from from-scratch into
# incremental (only changed translation units recompile). deploy.sh installs
# it; standalone runs without it simply don't get the cache. An explicit
# GGML_CCACHE=0 opts out.
if command -v ccache >/dev/null 2>&1; then
  export GGML_CCACHE="${GGML_CCACHE:-ON}"
fi

echo "==> Latest ${LLAMA_RELEASE_CHANNEL} release is $latest_release; trying up to ${#candidates[@]} candidate(s) newest-first."
built_release=""
failed_candidates=()
for idx in "${!candidates[@]}"; do
  candidate="${candidates[$idx]}"
  # Never downgrade past the installed release on a normal run: once the
  # loop reaches the installed (working) version, newer candidates have all
  # failed, so keep it without rebuilding. FORCE_REBUILD=1 opts out.
  if [[ "${FORCE_REBUILD:-0}" != "1" && -n "$installed_release" && "$candidate" == "$installed_release" ]]; then
    if [[ "$runtime_ready" == "true" ]]; then
      if [[ "${#failed_candidates[@]}" -gt 0 ]]; then
        echo "WARNING: newer ${LLAMA_RELEASE_CHANNEL} candidate(s) ${failed_candidates[*]} failed to build; keeping existing runtime ${installed_release}." >&2
      fi
      echo "==> llama.cpp already at newest buildable release ($installed_release); skipping rebuild."
      exit 0
    fi
  fi
  if [[ "${FORCE_REBUILD:-0}" != "1" && -n "$installed_release" && "$candidate" != "$installed_release" ]]; then
    same_channel=false
    if [[ "$candidate" == v* && "$installed_release" == v* ]]; then same_channel=true; fi
    if [[ "$candidate" == b* && "$installed_release" == b* ]]; then same_channel=true; fi
    if [[ "$same_channel" == "true" ]] && llama_tag_version_gt "$installed_release" "$candidate"; then
      # Remaining candidates are all older than what is installed: stop.
      if [[ "${#failed_candidates[@]}" -gt 0 ]]; then
        echo "WARNING: newer ${LLAMA_RELEASE_CHANNEL} candidate(s) ${failed_candidates[*]} failed to build; keeping existing runtime ${installed_release}." >&2
      fi
      echo "==> llama.cpp already at newest buildable release ($installed_release); skipping rebuild."
      exit 0
    fi
  fi

  echo "==> Trying llama.cpp candidate $candidate ($((idx + 1))/${#candidates[@]})..."
  if ! git rev-parse --verify --quiet "refs/tags/$candidate" >/dev/null; then
    if ! git fetch --depth 1 origin "refs/tags/$candidate:refs/tags/$candidate"; then
      echo "WARNING: could not fetch tag $candidate; trying previous release..." >&2
      failed_candidates+=("$candidate")
      continue
    fi
  fi
  if ! git checkout --quiet --detach "$candidate"; then
    echo "WARNING: could not check out $candidate; trying previous release..." >&2
    failed_candidates+=("$candidate")
    continue
  fi
  # A previous `sudo cmake --build` (or sudo invocation of this script) leaves a
  # root-owned build/ tree that a plain `rm -rf` cannot remove (Permission
  # denied). Retry with sudo so a normal-user re-run self-heals instead of
  # failing mid-deploy.
  if [[ -d build ]]; then
    if ! rm -rf build 2>/dev/null; then
      echo "==> build/ not writable (likely root-owned from a prior sudo build); removing with sudo..."
      sudo rm -rf build
    fi
  fi
  echo "==> Configuring build (CUDA=${LLAMA_CUDA}, $candidate)"
  if ! cmake -B build \
    -DGGML_CUDA="${LLAMA_CUDA}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_UI="${LLAMA_BUILD_UI:-OFF}" \
    -DLLAMA_USE_PREBUILT_UI="${LLAMA_USE_PREBUILT_UI:-OFF}"; then
    echo "WARNING: llama.cpp $candidate failed to configure; trying previous release..." >&2
    failed_candidates+=("$candidate")
    continue
  fi
  echo "==> Building ($candidate)"
  if ! cmake --build build -j"$(nproc)"; then
    echo "WARNING: llama.cpp $candidate failed to build; trying previous release..." >&2
    failed_candidates+=("$candidate")
    continue
  fi
  # If this script was run via sudo, the fresh build/ tree is root-owned and the
  # next normal-user run would hit Permission denied again. Hand it back to the
  # invoking user so normal-user re-runs keep working.
  if [[ "${EUID:-$(id -u)}" -eq 0 && -n "${SUDO_USER:-}" ]] && id "$SUDO_USER" >/dev/null 2>&1; then
    echo "==> Restoring build/ ownership to ${SUDO_USER} (script was run via sudo)..."
    chown -R "$SUDO_USER" build
  fi
  if [[ "$LLAMA_CUDA" == "ON" ]]; then
    echo "==> Verifying CUDA backend (build tree, $candidate)"
    if ! ./build/bin/llama-server --list-devices >/dev/null 2>&1; then
      echo "WARNING: llama.cpp $candidate built but CUDA verification failed; trying previous release..." >&2
      failed_candidates+=("$candidate")
      continue
    fi
  else
    echo "==> Verifying CPU backend (build tree, $candidate)"
    if ! ./build/bin/llama-server --version >/dev/null 2>&1; then
      echo "WARNING: llama.cpp $candidate built but version check failed; trying previous release..." >&2
      failed_candidates+=("$candidate")
      continue
    fi
  fi
  built_release="$candidate"
  break
done

if [[ -z "$built_release" ]]; then
  if [[ "$runtime_ready" == "true" ]]; then
    echo "WARNING: all ${#candidates[@]} ${LLAMA_RELEASE_CHANNEL} candidate(s) failed to build; keeping existing runtime ${installed_release:-installed}." >&2
    exit 0
  fi
  echo "ERROR: all ${#candidates[@]} ${LLAMA_RELEASE_CHANNEL} candidate(s) failed to build and no working runtime is installed." >&2
  exit 1
fi

if [[ "$built_release" != "$latest_release" ]]; then
  echo "WARNING: latest ${LLAMA_RELEASE_CHANNEL} release $latest_release failed to build (tried: ${failed_candidates[*]}); installed $built_release instead." >&2
fi
echo "==> Updating llama.cpp ${installed_release:-not installed} → $built_release (latest ${LLAMA_RELEASE_CHANNEL} is $latest_release)"

service_was_active=0
if [[ "${SKIP_SERVICE:-0}" != "1" ]] && service_installed; then
  echo "==> Stopping ${SERVICE}"
  if systemctl is-active --quiet "$SERVICE"; then
    service_was_active=1
  fi
  sudo systemctl stop "$SERVICE" || true
elif [[ "${SKIP_SERVICE:-0}" != "1" ]]; then
  echo "==> ${SERVICE} not installed — skipping stop/start"
fi

echo "==> Installing to ${PREFIX}"
sudo cmake --install build --prefix "$PREFIX"

echo "==> Fixing llama-server RUNPATH if needed"
if readelf -d "$INSTALLED_BIN" | grep -qE 'RPATH|RUNPATH'; then
  if command -v patchelf >/dev/null 2>&1; then
    sudo patchelf --remove-rpath "$INSTALLED_BIN"
  else
    echo "ERROR: patchelf missing (needed to strip RPATH/RUNPATH from ${INSTALLED_BIN})" >&2
    echo "Install with: sudo apt install patchelf" >&2
    exit 1
  fi
fi

echo "==> Refreshing linker cache"
sudo ldconfig

echo "==> Verifying installed libraries"
ldd "$INSTALLED_BIN" | grep -E 'ggml|llama|mtmd' || {
  echo "ERROR: installed llama-server does not link expected ggml/llama libs" >&2
  exit 1
}

# Fail if the installed binary still resolves libs from the source build tree.
if ldd "$INSTALLED_BIN" | grep -F "${LLAMA_DIR}/build"; then
  echo "ERROR: llama-server still resolves libraries from build directory (${LLAMA_DIR}/build)" >&2
  exit 1
fi

if [[ "$LLAMA_CUDA" == "ON" ]]; then
  echo "==> Verifying installed CUDA backend"
  "$INSTALLED_BIN" --list-devices
else
  echo "==> Verifying installed CPU backend"
  "$INSTALLED_BIN" --version
fi

marker_tmp="$(mktemp)"
printf '%s\n' "$built_release" >"$marker_tmp"
sudo mkdir -p "$(dirname "$RELEASE_MARKER")"
sudo install -o root -g root -m 644 "$marker_tmp" "$RELEASE_MARKER"
rm -f "$marker_tmp"

if [[ "${SKIP_SERVICE:-0}" != "1" ]] && service_installed; then
  echo "==> Starting ${SERVICE}"
  sudo systemctl start "$SERVICE"
  echo "==> Service status"
  sudo systemctl --no-pager --full status "$SERVICE" || true
elif [[ "${service_was_active}" -eq 1 ]]; then
  echo "WARNING: ${SERVICE} was active before upgrade but unit disappeared" >&2
fi

echo
if [[ "$LLAMA_CUDA" == "ON" ]]; then
  echo "DONE: ${INSTALLED_BIN} refreshed (CUDA) at $built_release"
else
  echo "DONE: ${INSTALLED_BIN} refreshed (CPU) at $built_release"
fi
