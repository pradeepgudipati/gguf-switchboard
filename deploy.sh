#!/usr/bin/env bash
# Deploy gguf-switchboard as a system-wide systemd service.
#
# Runtime layout (not under the invoking user's $HOME):
#   /opt/gguf-switchboard/          project + config.toml + models.toml
#   /var/lib/gguf-switchboard/      models/ + usage.db
#   /usr/local/bin/gguf-switchboard
#   /usr/local/bin/llama-server     (required; install via scripts/update-llama-cpp.sh)
#   /opt/llama.cpp                  llama.cpp source checkout + build
#   /opt/vllm                       vLLM uv project + venv
#   /etc/systemd/system/gguf-switchboard.service  (User=ggs)
#
# Flags:
#   --refresh-models   Regenerate models.toml from disk (merge existing pins)
#   --skip-pull        Rebuild + reinstall without git fetch/pull
#   --migrate-models   Copy legacy ~/models into /var/lib/gguf-switchboard/models
#   --skip-llama-cpp   Keep the installed llama.cpp runtime without rebuilding it
#   --skip-vllm        Keep the installed vLLM runtime without synchronizing it
#   --reinstall-llama-cpp  Wipe /opt/llama.cpp and rebuild from a clean clone
#   --reinstall-vllm       Wipe the vLLM venv and re-sync from the lockfile
#
set -euo pipefail

# Shared runtime-update helpers (NVML diagnostics, llama.cpp tag logic).
_DEPLOY_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/runtime-update-lib.sh
source "$_DEPLOY_SCRIPT_DIR/scripts/runtime-update-lib.sh"

# Group-writable by default so files created during deploy stay rw for ggs.
umask 0002

# ─── Fixed system paths (never derived from $HOME for runtime) ────────────────
SERVICE_USER="ggs"
SERVICE_GROUP="ggs"
INSTALL_DIR="/opt/gguf-switchboard"
STATE_DIR="/var/lib/gguf-switchboard"
VLLM_MODELS_DIR="${STATE_DIR}/vllm-models"
# Canonical runtime models dir (never $HOME). Capture env override for discover only.
DISCOVER_MODELS_DIR="${MODELS_DIR:-}"
MODELS_DIR="${STATE_DIR}/models"
CONFIG_FILE="${INSTALL_DIR}/config.toml"
MODELS_FILE="${INSTALL_DIR}/models.toml"
# Canonical file-log directory (service default). The legacy relative
# `logs/` under $INSTALL_DIR is kept working for older configs that still
# point there — both are provisioned writable for $SERVICE_USER below.
LOG_DIR="${STATE_DIR}/logs"
LEGACY_LOG_DIR="${INSTALL_DIR}/logs"
BIN="/usr/local/bin/gguf-switchboard"
GGS_SHIM="/usr/local/bin/ggs"
LLAMA_SERVER="/usr/local/bin/llama-server"
LLAMA_RELEASE_CHANNEL="${LLAMA_RELEASE_CHANNEL:-stable}"
LLAMA_CUDA="${LLAMA_CUDA:-auto}"
VLLM_RELEASE_CHANNEL="${VLLM_RELEASE_CHANNEL:-stable}"
SERVICE_FILE="/etc/systemd/system/gguf-switchboard.service"
ETC_DIR="/etc/gguf-switchboard"

# System-wide llama.cpp source checkout: a peer of the install dir, never
# under a user's $HOME — the service must not depend on a login account
# surviving. (Nesting it inside $INSTALL_DIR would be worse: that tree is an
# rsync target and a git checkout that deploy auto-stashes with
# --include-untracked, so a multi-GB source+build tree would get swept into
# the app's own stash/sync.) An explicit LLAMA_DIR in the environment still
# wins (e.g. standalone dev checkouts); only the deploy default moves here.
LLAMA_SOURCE_DIR="/opt/llama.cpp"
LLAMA_DIR_MANAGED=false
if [[ -z "${LLAMA_DIR:-}" ]]; then
    LLAMA_DIR="$LLAMA_SOURCE_DIR"
    LLAMA_DIR_MANAGED=true
fi

# System-wide vLLM runtime project: same reasoning as the llama.cpp tree above.
# It is a peer of the install dir, not a child of it — $INSTALL_DIR is an rsync
# target, so a multi-GB venv nested there rides along on every sync and is easy
# to clobber. deploy only seeds pyproject.toml/uv.lock here; uv owns .venv.
# An explicit VLLM_PROJECT_DIR in the environment still wins.
VLLM_PROJECT_SOURCE_DIR="/opt/vllm"
if [[ -z "${VLLM_PROJECT_DIR:-}" ]]; then
    VLLM_PROJECT_DIR="$VLLM_PROJECT_SOURCE_DIR"
fi

REPO_URL="https://github.com/pradeepgudipati/gguf-switchboard.git"
# Source checkout only (build/rsync). Runtime never lives here.
REPO_DIR="${GGUF_SWITCHBOARD_DIR:-$HOME/gguf-switchboard}"
BRANCH="main"
CONFIG_TEMPLATE="config.example.toml"
MODELS_TEMPLATE="models.example.toml"

DEPLOY_OWNER="${SUDO_USER:-${USER:-$(id -un)}}"

read_config() {
    if [[ -r "$1" ]]; then
        cat "$1"
    else
        sudo cat "$1"
    fi
}

print_models_from_config() {
    local file="$1"
    local config
    config="$(read_config "$file")"

    local models_path=""
    models_path="$(printf '%s\n' "$config" | awk -F'"' '/^models_file\s*=/ { print $2; exit }')"
    if [[ -z "$models_path" ]]; then
        local config_dir
        config_dir="$(dirname "$file")"
        if [[ -f "$config_dir/models.toml" ]]; then
            models_path="$config_dir/models.toml"
        fi
    elif [[ "$models_path" != /* ]]; then
        models_path="$(dirname "$file")/$models_path"
    fi

    echo "==> Available models:"
    echo ""
    printf "  %-24s %-30s %s\n" "MODEL ID" "DISPLAY NAME" "STATE"

    if [[ -n "$models_path" ]] && { [[ -r "$models_path" ]] || sudo test -r "$models_path"; }; then
        local models_content
        models_content="$(read_config "$models_path")"
        while IFS= read -r block; do
            [[ -z "$block" ]] && continue
            local alias display_name priority state=""
            alias="$(printf '%s\n' "$block" | awk -F'"' '/^alias = / { print $2; exit }')"
            display_name="$(printf '%s\n' "$block" | awk -F'"' '/^display_name = / { print $2; exit }')"
            priority="$(printf '%s\n' "$block" | awk '/^priority = / { print $3; exit }' | tr -d ' ')"
            [[ "$priority" == "true" ]] && state="priority"
            [[ -n "$alias" ]] && printf "  %-24s %-30s %s\n" "$alias" "${display_name:-—}" "$state"
        done < <(printf '%s\n' "$models_content" | awk '
            BEGIN { block = "" }
            /^\[\[models\]\]/ {
                if (block != "") { print block; block = "" }
                next
            }
            /^alias = / || /^display_name = / || /^priority = / {
                block = block $0 "\n"
            }
            END { if (block != "") print block }
        ')
        echo ""
        return
    fi

    while IFS= read -r section; do
        local id="${section#[models.}"
        id="${id%]}"
        local display_name priority state=""
        display_name="$(printf '%s\n' "$config" | awk -v section="$section" '
            $0 == section { found=1; next }
            found && /^display_name/ { gsub(/^[^"]*"/, ""); gsub(/".*/, ""); print; exit }
            found && /^\[/ { exit }
        ')"
        priority="$(printf '%s\n' "$config" | awk -v section="$section" '
            $0 == section { found=1; next }
            found && /^priority/ { gsub(/^[^=]*=\s*/, ""); gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print; exit }
            found && /^\[/ { exit }
        ')"
        [[ "$priority" == "true" ]] && state="priority"
        printf "  %-24s %-30s %s\n" "$id" "${display_name:-—}" "$state"
    done < <(printf '%s\n' "$config" | grep -E '^\[models\.')
    echo ""
}

read_models_dir_from_toml() {
    local file="$1"
    [[ -r "$file" ]] || sudo test -r "$file" || return 1
    read_config "$file" | awk -F'"' '/^models_dir[[:space:]]*=/ { print $2; exit }'
}

print_models_dir_hints() {
    echo "    Canonical models_dir: $MODELS_DIR"
    echo "    To regenerate models.toml from disk:"
    echo "    ./deploy.sh --refresh-models"
}

ensure_service_account() {
    if ! id "$SERVICE_USER" >/dev/null 2>&1; then
        echo "==> Creating system user $SERVICE_USER..."
        sudo useradd \
            --system \
            --home "$STATE_DIR" \
            --shell /usr/sbin/nologin \
            "$SERVICE_USER"
    else
        echo "==> Service account $SERVICE_USER already exists."
    fi
    # NVIDIA / DRM device access (ignore if groups absent)
    sudo usermod -aG video,render "$SERVICE_USER" 2>/dev/null || true
}

ensure_system_directories() {
    echo "==> Ensuring system directories..."
    sudo mkdir -p \
        "$INSTALL_DIR" \
        "$MODELS_DIR" \
        "$VLLM_MODELS_DIR" \
        "$LOG_DIR" \
        "$LEGACY_LOG_DIR" \
        "$ETC_DIR"

    # STATE_DIR (usage.db): owned by service user, writable by owner only.
    sudo chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "$STATE_DIR"
    sudo chmod 755 "$STATE_DIR"

    # Model directories: shared between service user and deploy user via ggs group.
    #   2775 = rwxrwsr-x  (setgid ensures new files inherit the ggs group)
    #   664 for files     (group-writable so deploy user can download models)
    sudo chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "$MODELS_DIR" "$VLLM_MODELS_DIR"
    sudo find "$MODELS_DIR" "$VLLM_MODELS_DIR" -type d -exec chmod 2775 {} \;
    sudo find "$MODELS_DIR" "$VLLM_MODELS_DIR" -type f -exec chmod 664 {} \;

    # Log directories: the service (ggs) must always be able to create/append
    # the daily-rotated file. A root-owned logs/ dir or file here used to
    # crash the service in a restart loop (tracing-appender EACCES panic).
    # Canonical dir is service-owned; the legacy dir under $INSTALL_DIR stays
    # deploy-owner-owned but group-writable so ggs can write via the group.
    sudo chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "$LOG_DIR"
    sudo chmod 2775 "$LOG_DIR"
    sudo find "$LOG_DIR" -type d -exec chmod 2775 {} \; 2>/dev/null || true
    sudo find "$LOG_DIR" -type f -exec chmod 664 {} \; 2>/dev/null || true
    sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$LEGACY_LOG_DIR" 2>/dev/null || true
    sudo chmod 2775 "$LEGACY_LOG_DIR" 2>/dev/null || true
}

# Every sudo-capable user should be able to run deploy and `ggs` model
# commands without hitting ownership walls. Shared trees are group-writable
# for $SERVICE_GROUP with setgid (see ensure_system_directories /
# fix_install_ownership), but that only helps users who are actually *in*
# the group — so enrol all of them here. Safe to re-run: only adds missing
# memberships, never removes.
ensure_ggs_group_for_sudo_users() {
    echo "==> Ensuring sudo users are in the $SERVICE_GROUP group..."
    local -a candidates=()
    if getent group sudo >/dev/null 2>&1; then
        local members
        members="$(getent group sudo | cut -d: -f4 | tr ',' ' ')"
        for u in $members; do
            [[ -n "$u" ]] && candidates+=("$u")
        done
    fi
    candidates+=("$DEPLOY_OWNER")
    [[ -n "${SUDO_USER:-}" ]] && candidates+=("$SUDO_USER")
    # Deduplicate.
    local -a unique=()
    local u seen seen_u
    for u in "${candidates[@]}"; do
        seen=false
        for seen_u in ${unique[@]+"${unique[@]}"}; do
            [[ "$seen_u" == "$u" ]] && { seen=true; break; }
        done
        [[ "$seen" == "true" ]] || unique+=("$u")
    done
    for u in ${unique[@]+"${unique[@]}"}; do
        if id "$u" >/dev/null 2>&1; then
            if id -nG "$u" 2>/dev/null | tr ' ' '\n' | grep -qx "$SERVICE_GROUP"; then
                echo "    $u already in $SERVICE_GROUP"
            else
                echo "    Adding $u to $SERVICE_GROUP..."
                sudo usermod -aG "$SERVICE_GROUP" "$u" || echo "    WARNING: could not add $u to $SERVICE_GROUP" >&2
            fi
        fi
    done
}

# Shared project tree: deploy owner + ggs group (setgid dirs).
fix_install_ownership() {
    sudo chown -R "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$INSTALL_DIR"
    sudo chmod -R g+rwX "$INSTALL_DIR"
    sudo find "$INSTALL_DIR" -type d -exec chmod g+s {} \;
}

# System llama.cpp source dir: created once with deploy-owner ownership so
# normal-user git/build works without sudo. Only manages the default system
# path — an explicit LLAMA_DIR override is the caller's responsibility.
ensure_llama_source_dir() {
    [[ "$LLAMA_DIR_MANAGED" == "true" ]] || return 0
    if [[ ! -d "$LLAMA_DIR" ]]; then
        echo "==> Creating llama.cpp source dir $LLAMA_DIR..."
        sudo mkdir -p "$LLAMA_DIR"
    fi
    sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$LLAMA_DIR"
    sudo chmod 2775 "$LLAMA_DIR"
    # Point out the legacy checkout; the new tree clones fresh on first use.
    # The old dir is left untouched (never deleted) — remove it manually once
    # the new tree has built, carrying over any stashes/patches you still need.
    local owner_home=""
    owner_home="$(getent passwd "$DEPLOY_OWNER" | cut -d: -f6 2>/dev/null || true)"
    if [[ -n "$owner_home" && -d "${owner_home}/llama.cpp" && "${owner_home}/llama.cpp" != "$LLAMA_DIR" ]]; then
        echo "    NOTE: legacy checkout at ${owner_home}/llama.cpp is no longer used by deploy."
        echo "          After a successful build from $LLAMA_DIR, remove it (or keep it for reference)."
    fi
}

# Seed the system-wide vLLM project from the deployed checkout. uv syncs the
# environment into $VLLM_PROJECT_DIR/.venv; deploy only owns the two project
# files so a repo change (vLLM version range, refreshed uv.lock) reaches the
# runtime without hand-editing /opt.
ensure_vllm_project_dir() {
    local source_project="$1"
    [[ -f "$source_project/pyproject.toml" ]] || {
        echo "ERROR: vLLM runtime project missing: $source_project/pyproject.toml" >&2
        return 1
    }

    if [[ ! -d "$VLLM_PROJECT_DIR" ]]; then
        echo "==> Creating vLLM runtime project dir $VLLM_PROJECT_DIR..."
        sudo mkdir -p "$VLLM_PROJECT_DIR"
    fi
    sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$VLLM_PROJECT_DIR"
    sudo chmod 2775 "$VLLM_PROJECT_DIR"
    sudo install -o "${DEPLOY_OWNER}" -g "${SERVICE_GROUP}" -m 664 \
        "$source_project/pyproject.toml" "$VLLM_PROJECT_DIR/pyproject.toml"
    if [[ -f "$source_project/uv.lock" ]]; then
        sudo install -o "${DEPLOY_OWNER}" -g "${SERVICE_GROUP}" -m 664 \
            "$source_project/uv.lock" "$VLLM_PROJECT_DIR/uv.lock"
    fi

    # Older deploys kept the runtime inside the install tree. Its venv is large
    # and now dead weight; retire_legacy_vllm_runtime removes it once the
    # replacement is verified, so a failed migration always keeps a fallback.
    local legacy="${INSTALL_DIR}/vllm-runtime"
    if [[ -f "$legacy/.venv/pyvenv.cfg" ]]; then
        echo "    NOTE: legacy vLLM venv at $legacy/.venv is superseded by $VLLM_PROJECT_DIR"
        echo "          and will be removed once the new runtime passes its import probe."
    fi
}

# The service runs uv and the venv interpreter as $SERVICE_USER, but uv
# downloads managed CPython into the deploy user's home by default
# (~/.local/share/uv/python). Such a venv is healthy for the deployer and
# unusable for ggs. Rebuild it once with the interpreter under the project.
ensure_vllm_service_readable() {
    local project="$1" python_bin
    [[ -f "$project/.venv/pyvenv.cfg" ]] || return 0
    python_bin="$(readlink -f "$project/.venv/bin/python" 2>/dev/null)"
    [[ -n "$python_bin" ]] || return 0
    sudo -u "$SERVICE_USER" test -x "$python_bin" 2>/dev/null && return 0

    echo "==> vLLM interpreter is not executable by $SERVICE_USER ($python_bin); rebuilding the environment..."
    rm -rf "$project/.venv" 2>/dev/null || sudo rm -rf "$project/.venv"
    setup_vllm "$project"
}

# Same contract as the llama.cpp tree: superseded copies are deleted only after
# the replacement is proven usable, so a failed migration always leaves a
# working install behind. The in-tree venv is deploy-owned (--reinstall-vllm
# wipes it too), so it is retired without a prompt; user-home installs stay
# with prompt_cleanup_legacy_installs, which asks before deleting.
retire_legacy_vllm_runtime() {
    local new_project="${1:-$VLLM_PROJECT_DIR}"
    local in_tree="${INSTALL_DIR}/vllm-runtime"

    [[ -d "$in_tree/.venv" ]] || return 0
    [[ "$in_tree" != "$new_project" ]] || return 0

    if ! vllm_ready "$new_project"; then
        echo "    NOTE: keeping legacy vLLM venv; $new_project failed its import probe."
        return 0
    fi

    echo "==> Removing superseded vLLM venv → $in_tree/.venv..."
    rm -rf "$in_tree/.venv" 2>/dev/null || sudo rm -rf "$in_tree/.venv"
    echo "    Removed $in_tree/.venv ($new_project is verified)"
    return 0
}

# Forced clean reinstall of the managed llama.cpp source tree. Refuses when
# the tree holds stashed work (rm -rf would destroy the recovery data);
# with an explicit LLAMA_DIR override it does nothing (caller's tree).
reinstall_llama_source() {
    [[ "$REINSTALL_LLAMA_CPP" == "true" ]] || return 0
    if [[ "$LLAMA_DIR_MANAGED" != "true" ]]; then
        echo "==> --reinstall-llama-cpp ignores explicit LLAMA_DIR=$LLAMA_DIR (remove it manually)." >&2
        return 0
    fi
    if [[ -d "$LLAMA_DIR/.git" ]] && git -C "$LLAMA_DIR" stash list 2>/dev/null | grep -q .; then
        echo "ERROR: $LLAMA_DIR has stashed changes (--reinstall would destroy them)." >&2
        echo "       Recover or drop them first: git -C $LLAMA_DIR stash list" >&2
        exit 1
    fi
    if [[ -d "$LLAMA_DIR" ]]; then
        echo "==> Removing $LLAMA_DIR for a clean reinstall..."
        rm -rf "$LLAMA_DIR" 2>/dev/null || sudo rm -rf "$LLAMA_DIR"
    fi
    LLAMA_FORCE_REBUILD=1
}

# True when $1 looks like a vLLM install: a venv containing the vllm package,
# or a uv project depending on vllm. Guards the legacy-cleanup prompt so a
# generic ~/.venv belonging to something else is never offered for deletion.
looks_like_vllm_install() {
    local dir="$1"
    [[ -d "$dir" ]] || return 1
    if [[ -f "$dir/pyvenv.cfg" ]] && compgen -G "$dir/lib/python*/site-packages/vllm" >/dev/null; then
        return 0
    fi
    if [[ -f "$dir/pyproject.toml" ]] && grep -qi 'vllm' "$dir/pyproject.toml" 2>/dev/null; then
        return 0
    fi
    return 1
}

# Offer to delete superseded installs once the /opt trees are verified good.
# Non-interactive shells only get a report (never delete). Destructive, so the
# default is No; the managed /opt trees themselves are never candidates.
prompt_cleanup_legacy_installs() {
    local owner_home=""
    owner_home="$(getent passwd "$DEPLOY_OWNER" | cut -d: -f6 2>/dev/null || true)"
    local legacy_llama=""
    if [[ -n "$owner_home" && -d "${owner_home}/llama.cpp" && "${owner_home}/llama.cpp" != "$LLAMA_DIR" ]]; then
        legacy_llama="${owner_home}/llama.cpp"
    fi
    local -a legacy_vllm=()
    # `/opt/vllm` is the managed runtime now, so it must never be a candidate.
    local -a candidates=(/usr/local/vllm)
    if [[ -n "$owner_home" ]]; then
        candidates+=("${owner_home}/vllm" "${owner_home}/vllm-runtime" "${owner_home}/.venv")
    fi
    local candidate=""
    for candidate in ${candidates[@]+"${candidates[@]}"}; do
        [[ -d "$candidate" ]] || continue
        [[ "$candidate" != "$VLLM_PROJECT_DIR" ]] || continue
        if looks_like_vllm_install "$candidate"; then
            legacy_vllm+=("$candidate")
        fi
    done

    if [[ -z "$legacy_llama" && "${#legacy_vllm[@]}" -eq 0 ]]; then
        return 0
    fi

    echo "==> Legacy installs found (superseded by the /opt trees):"
    if [[ -n "$legacy_llama" ]]; then
        echo "    llama.cpp source: $legacy_llama ($(sudo du -sh "$legacy_llama" 2>/dev/null | cut -f1))"
    fi
    for candidate in ${legacy_vllm[@]+"${legacy_vllm[@]}"}; do
        echo "    vLLM install:     $candidate ($(sudo du -sh "$candidate" 2>/dev/null | cut -f1))"
    done
    if [[ ! -t 0 ]]; then
        echo "    (Non-interactive shell: leaving them in place. Re-run interactively to remove.)"
        return 0
    fi
    local reply=""
    read -r -p "Delete the legacy installs above? [y/N] " reply || true
    if [[ "${reply:-N}" =~ ^[Yy]$ ]]; then
        if [[ -n "$legacy_llama" ]]; then
            sudo rm -rf "$legacy_llama"
            echo "    Removed $legacy_llama"
        fi
        for candidate in ${legacy_vllm[@]+"${legacy_vllm[@]}"}; do
            sudo rm -rf "$candidate"
            echo "    Removed $candidate"
        done
    else
        echo "    Keeping legacy installs."
    fi
    return 0
}

# Root-owned files (from `sudo` runs) break the ggs service user at runtime.
# Repair ownership on exactly the paths ggs touches, touching only mismatches
# (`find ! -user/! -group`): state, models, install tree (config / registry /
# vllm-runtime), both log dirs, plus a custom VLLM_PROJECT_DIR when it lives
# outside the install tree. Binaries stay root-owned (ggs only needs execute).
# Group-writability is (re-)asserted on every shared dir/file so a file
# created by one sudo user (umask 022, wrong group) does not lock out ggs or
# the next sudo user. Runs right before validate_runtime_access so validation
# verifies the repaired state.
repair_runtime_ownership() {
    echo "==> Repairing ownership on service paths..."
    sudo mkdir -p "$LOG_DIR" "$LEGACY_LOG_DIR" 2>/dev/null || true
    sudo find "$STATE_DIR" "$MODELS_DIR" "$VLLM_MODELS_DIR" \
        \( ! -user "$SERVICE_USER" -o ! -group "$SERVICE_GROUP" \) \
        -exec chown "${SERVICE_USER}:${SERVICE_GROUP}" {} + 2>/dev/null || true
    # Log files must be service-writable even when a prior `sudo` run left
    # root-owned dirs/files behind (the old EACCES crash-loop).
    sudo find "$LOG_DIR" \
        \( ! -user "$SERVICE_USER" -o ! -group "$SERVICE_GROUP" \) \
        -exec chown "${SERVICE_USER}:${SERVICE_GROUP}" {} + 2>/dev/null || true
    sudo find "$LEGACY_LOG_DIR" -maxdepth 0 \
        \( ! -group "$SERVICE_GROUP" \) \
        -exec chgrp "$SERVICE_GROUP" {} + 2>/dev/null || true
    sudo find "$LEGACY_LOG_DIR" -mindepth 1 \
        \( ! -user "$DEPLOY_OWNER" -o ! -group "$SERVICE_GROUP" \) \
        -exec chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" {} + 2>/dev/null || true
    sudo find "$INSTALL_DIR" \
        \( ! -user "$DEPLOY_OWNER" -o ! -group "$SERVICE_GROUP" \) \
        -exec chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" {} + 2>/dev/null || true
    # Re-assert shared writability (dirs setgid so new files inherit ggs).
    sudo find "$MODELS_DIR" "$VLLM_MODELS_DIR" "$LOG_DIR" "$LEGACY_LOG_DIR" -type d \
        -exec chmod 2775 {} + 2>/dev/null || true
    sudo find "$MODELS_DIR" "$VLLM_MODELS_DIR" "$LOG_DIR" "$LEGACY_LOG_DIR" -type f \
        ! -perm -g+rw -exec chmod g+rw {} + 2>/dev/null || true
    sudo find "$INSTALL_DIR" -type d -exec chmod g+rwX {} + 2>/dev/null || true
    sudo find "$INSTALL_DIR" -type d -exec chmod g+s {} + 2>/dev/null || true
    sudo find "$INSTALL_DIR" -type f ! -perm -g+r \
        -exec chmod g+r {} + 2>/dev/null || true
    if [[ -n "${VLLM_PROJECT_DIR:-}" && -d "$VLLM_PROJECT_DIR" ]] && [[ "$(readlink -f "$VLLM_PROJECT_DIR")" != "$(readlink -f "$INSTALL_DIR")"* ]]; then
        sudo find "$VLLM_PROJECT_DIR" \
            \( ! -user "$DEPLOY_OWNER" -o ! -group "$SERVICE_GROUP" \) \
            -exec chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" {} + 2>/dev/null || true
        # The service executes uv and the venv interpreter as ggs, so the tree
        # must be traversable (dirs) and the interpreter runnable (files) by
        # group — `g+r` alone leaves a 0700 venv or a downloaded CPython
        # unusable even though the deploy user's own probe succeeds.
        sudo find "$VLLM_PROJECT_DIR" -type d ! -perm -g+rx \
            -exec chmod g+rx {} + 2>/dev/null || true
        sudo find "$VLLM_PROJECT_DIR" -type f ! -perm -g+r \
            -exec chmod g+r {} + 2>/dev/null || true
        sudo find "$VLLM_PROJECT_DIR" -type f -perm -u+x ! -perm -g+x \
            -exec chmod g+x {} + 2>/dev/null || true
    fi
}

sync_project_to_install() {
    local source_dir="$1"
    if [[ "$source_dir" == "$INSTALL_DIR" ]]; then
        echo "==> Already running from $INSTALL_DIR; skipping rsync."
        fix_install_ownership
        return 0
    fi

    echo "==> Syncing project → $INSTALL_DIR..."
    sudo rsync -aH \
        --exclude target/ \
        --exclude .git/ \
        --exclude '/config.toml' \
        --exclude '/models.toml' \
        --exclude '/models.json' \
        --exclude '/logs/' \
        --exclude 'logs/' \
        --include '/vllm-runtime/uv.lock' \
        --exclude '/vllm-runtime/.venv/' \
        "${source_dir}/" \
        "${INSTALL_DIR}/"

    # First system install: seed live config from the checkout if /opt lacks it.
    if [[ ! -f "$CONFIG_FILE" && -f "${source_dir}/config.toml" ]]; then
        echo "==> Seeding $CONFIG_FILE from checkout..."
        sudo cp "${source_dir}/config.toml" "$CONFIG_FILE"
    fi
    if [[ ! -f "$MODELS_FILE" && -f "${source_dir}/models.toml" ]]; then
        echo "==> Seeding $MODELS_FILE from checkout..."
        sudo cp "${source_dir}/models.toml" "$MODELS_FILE"
        if [[ -f "${source_dir}/models.json" ]]; then
            sudo cp "${source_dir}/models.json" "${MODELS_FILE%.toml}.json"
        fi
    fi

    fix_install_ownership
}

write_system_config() {
    local tmp
    tmp="$(mktemp)"
    cat >"$tmp" <<EOF
# GGUF Switchboard configuration (system install)
bind = "0.0.0.0:9090"
startup_timeout = 60
idle_timeout = 600
default_backend = "llama.cpp"
auto_ngl = false
switch_drain_timeout_secs = 120
priority_autoload = false
priority_load_cooldown_secs = 300
models_rescan_interval_secs = 86400
database_path = "${STATE_DIR}/usage.db"
models_file = "${MODELS_FILE}"

[logging]
log_dir = "${LOG_DIR}"
retention_days = 14
EOF

    if [[ ! -f "$CONFIG_FILE" ]]; then
        echo "==> Writing $CONFIG_FILE..."
        sudo install -o "$DEPLOY_OWNER" -g "$SERVICE_GROUP" -m 664 "$tmp" "$CONFIG_FILE"
        CONFIG_CREATED=true
    else
        echo "==> Keeping existing $CONFIG_FILE (ensuring absolute paths)..."
        # Absolute paths so the unit does not depend on WorkingDirectory for models_file.
        if sudo grep -q '^models_file[[:space:]]*=' "$CONFIG_FILE"; then
            sudo sed -i.bak -e "s|^models_file[[:space:]]*=.*|models_file = \"${MODELS_FILE}\"|" "$CONFIG_FILE"
        else
            echo "models_file = \"${MODELS_FILE}\"" | sudo tee -a "$CONFIG_FILE" >/dev/null
        fi
        if sudo grep -q '^database_path[[:space:]]*=' "$CONFIG_FILE"; then
            sudo sed -i.bak -e "s|^database_path[[:space:]]*=.*|database_path = \"${STATE_DIR}/usage.db\"|" "$CONFIG_FILE"
        else
            echo "database_path = \"${STATE_DIR}/usage.db\"" | sudo tee -a "$CONFIG_FILE" >/dev/null
        fi
        # File logging must never resolve to an unprovisioned relative dir.
        # Fresh installs get [logging] above; here, backfill it when missing
        # and migrate the fragile bare `log_dir = "logs"` to the canonical
        # service-owned dir. Custom absolute paths are left untouched.
        if sudo grep -q '^[[:space:]]*log_dir[[:space:]]*=' "$CONFIG_FILE"; then
            sudo sed -i.bak -e "s|^[[:space:]]*log_dir[[:space:]]*=[[:space:]]*\"logs\"[[:space:]]*$|log_dir = \"${LOG_DIR}\"|" "$CONFIG_FILE"
        elif sudo grep -q '^\[logging\]' "$CONFIG_FILE"; then
            echo "log_dir = \"${LOG_DIR}\"" | sudo tee -a "$CONFIG_FILE" >/dev/null
        else
            {
                echo ""
                echo "[logging]"
                echo "log_dir = \"${LOG_DIR}\""
                echo "retention_days = 14"
            } | sudo tee -a "$CONFIG_FILE" >/dev/null
        fi
        sudo rm -f "${CONFIG_FILE}.bak"
        sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$CONFIG_FILE"
        sudo chmod 664 "$CONFIG_FILE"
    fi
    rm -f "$tmp"
}

# Ensure the configured log dir exists with service-writable ownership.
# Reads log_dir from $CONFIG_FILE (absolute or relative-to-$INSTALL_DIR) and
# falls back to both well-known dirs. Called after write_system_config so a
# custom absolute log_dir is honoured instead of silently ignored.
ensure_configured_log_dir() {
    local log_dir=""
    log_dir="$(sudo grep -E '^[[:space:]]*log_dir[[:space:]]*=' "$CONFIG_FILE" 2>/dev/null | tail -n 1 | sed -E 's/^[^"]*"([^"]*)".*/\1/')"
    local -a dirs=("$LOG_DIR" "$LEGACY_LOG_DIR")
    if [[ -n "$log_dir" ]]; then
        if [[ "$log_dir" == /* ]]; then
            dirs+=("$log_dir")
        else
            dirs+=("$INSTALL_DIR/$log_dir")
        fi
    fi
    local d seen_d seen
    local -a done_dirs=()
    for d in ${dirs[@]+"${dirs[@]}"}; do
        seen_d=false
        for seen in ${done_dirs[@]+"${done_dirs[@]}"}; do
            [[ "$seen" == "$d" ]] && { seen_d=true; break; }
        done
        [[ "$seen_d" == "true" ]] && continue
        done_dirs+=("$d")
        sudo mkdir -p "$d" 2>/dev/null || true
        if [[ "$d" == "$LEGACY_LOG_DIR" || "$d" == "$INSTALL_DIR/"* ]]; then
            sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$d" 2>/dev/null || sudo chown "${SERVICE_USER}:${SERVICE_GROUP}" "$d" 2>/dev/null || true
        else
            sudo chown "${SERVICE_USER}:${SERVICE_GROUP}" "$d" 2>/dev/null || true
        fi
        sudo chmod 2775 "$d" 2>/dev/null || true
    done
}

legacy_models_dir() {
    if [[ -n "${SUDO_USER:-}" && -d "/home/${SUDO_USER}/models" ]]; then
        printf '%s\n' "/home/${SUDO_USER}/models"
        return 0
    fi
    if [[ -n "${HOME:-}" && -d "${HOME}/models" && "${HOME}/models" != "$MODELS_DIR" ]]; then
        printf '%s\n' "${HOME}/models"
        return 0
    fi
    return 1
}

legacy_has_gguf() {
    local dir="$1"
    [[ -d "$dir" ]] && find "$dir" -type f -iname '*.gguf' -print -quit 2>/dev/null | grep -q .
}

maybe_migrate_legacy_models() {
    local force="${1:-false}"
    local legacy=""
    legacy="$(legacy_models_dir || true)"
    [[ -n "$legacy" ]] || return 0
    legacy_has_gguf "$legacy" || return 0

    if [[ "$force" != "true" ]] && legacy_has_gguf "$MODELS_DIR"; then
        echo "==> Legacy models at $legacy (canonical dir already has GGUFs; skipping copy)."
        echo "    To merge anyway: ./deploy.sh --migrate-models"
        return 0
    fi

    if [[ "$force" != "true" ]] && ! legacy_has_gguf "$MODELS_DIR"; then
        echo "==> Legacy models detected at $legacy."
        echo "    Migrating (copy) to $MODELS_DIR..."
    else
        echo "==> Migrating legacy models from $legacy → $MODELS_DIR (copy only)..."
    fi

    sudo rsync -aH "${legacy}/" "${MODELS_DIR}/"
    sudo chown -R "${SERVICE_USER}:${SERVICE_GROUP}" "$STATE_DIR"
    echo "==> Copied. Left $legacy untouched (not deleted)."
}

maybe_migrate_legacy_etc_config() {
    [[ -d "$ETC_DIR" ]] || return 0
    if [[ ! -f "$MODELS_FILE" && -r "$ETC_DIR/models.toml" ]]; then
        echo "==> Migrating $ETC_DIR/models.toml → $MODELS_FILE"
        sudo cp "$ETC_DIR/models.toml" "$MODELS_FILE"
        sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$MODELS_FILE"
        sudo chmod 664 "$MODELS_FILE"
    fi
    if [[ ! -f "$CONFIG_FILE" && -r "$ETC_DIR/config.toml" ]]; then
        echo "==> Migrating $ETC_DIR/config.toml → $CONFIG_FILE"
        sudo cp "$ETC_DIR/config.toml" "$CONFIG_FILE"
        sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$CONFIG_FILE"
        sudo chmod 664 "$CONFIG_FILE"
    fi
}

llama_server_ready() {
    [[ -x "$LLAMA_SERVER" ]] || return 1
    "$LLAMA_SERVER" --version >/dev/null 2>&1
}

registry_has_model_candidates() {
    local registry="$1"
    [[ -r "$registry" ]] || sudo test -r "$registry" || return 1

    registry_requires_llama_cpp "$registry" || registry_requires_vllm "$registry"
}

registry_requires_vllm() {
    local registry="$1" content
    [[ -r "$registry" ]] || sudo test -r "$registry" || return 1
    content="$(read_config "$registry")"
    printf '%s\n' "$content" | grep -Eq \
        '^vllm_(file|hf_repo)[[:space:]]*=[[:space:]]*"[^"]+'
}

registry_requires_llama_cpp() {
    local registry="$1" content dirs dir
    [[ -r "$registry" ]] || sudo test -r "$registry" || return 1
    content="$(read_config "$registry")"

    if printf '%s\n' "$content" | grep -Eq '^file[[:space:]]*=[[:space:]]*"[^"]+'; then
        return 0
    fi

    dirs="$(printf '%s\n' "$content" | awk -F'"' '/^models_dir[[:space:]]*=/ { print $2; exit }')"
    [[ -n "$dirs" ]] || return 1
    IFS=',' read -r -a model_dirs <<<"$dirs"
    for dir in "${model_dirs[@]}"; do
        if [[ -d "$dir" ]] && find "$dir" -type f -iname '*.gguf' -print -quit | grep -q .; then
            return 0
        fi
    done
    return 1
}

model_setup_help() {
    local models_dir="$1"
    cat <<EOF
==> gguf-switchboard installed. No GGUF models are available yet.

Search for a model:
  ggs models search "Qwen3.5 9B"

Download a recommended quantization:
  ggs models pull lmstudio-community/Qwen3.5-9B-GGUF --quant Q4_K_M --dir "$models_dir"

Then finish service setup:
  ./deploy.sh --refresh-models

Or download a Safetensors model for vLLM:
  ggs models search vllm "Qwen 7B Instruct"
  ggs models pull vllm Qwen/Qwen2.5-7B-Instruct --registry "$MODELS_FILE"

Then start the configured service:
  ./deploy.sh --skip-llama-cpp --skip-vllm
EOF
}

llama_setup_help() {
    cat <<EOF
==> gguf-switchboard installed, but $LLAMA_SERVER was not found (or is broken).

gguf-switchboard is a swap proxy — it needs llama.cpp's llama-server before models can load.

Recommended (NVIDIA / CUDA Linux):
  ./scripts/update-llama-cpp.sh

That installs llama-server to $LLAMA_SERVER, then re-run:
  ./deploy.sh
EOF
}

generate_models_toml() {
    local refresh="${1:-false}"
    local merge_source=""
    local -a discover_cmd
    local discover_models_dir="${DISCOVER_MODELS_DIR:-$MODELS_DIR}"

    if [[ "$refresh" != "true" ]] && sudo test -f "$MODELS_FILE"; then
        echo "==> Keeping existing $MODELS_FILE (pass --refresh-models to regenerate from disk)."
        echo "==> Registering any unregistered GGUF files in $MODELS_DIR..."
        sudo -u "$SERVICE_USER" "$BIN" models register --registry "$MODELS_FILE" --dir "$MODELS_DIR" \
            || echo "==> Warning: models register failed; run 'ggs models register' manually."
        print_models_dir_hints
        return 0
    fi

    if sudo test -f "$MODELS_FILE"; then
        merge_source="$MODELS_FILE"
    elif [[ -f "$INSTALL_DIR/$MODELS_TEMPLATE" ]]; then
        merge_source="$INSTALL_DIR/$MODELS_TEMPLATE"
    elif [[ -f "$MODELS_TEMPLATE" ]]; then
        merge_source="$MODELS_TEMPLATE"
    fi

    echo "==> Generating $MODELS_FILE via discover-models..."
    discover_cmd=(sudo -u "$SERVICE_USER" "$BIN" discover-models "$discover_models_dir" -o "$MODELS_FILE")
    if [[ -n "$merge_source" ]]; then
        discover_cmd+=(--merge "$merge_source")
    fi

    if "${discover_cmd[@]}"; then
        sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "$MODELS_FILE"
        sudo chmod 664 "$MODELS_FILE"
        if sudo test -f "${MODELS_FILE%.toml}.json"; then
            sudo chown "${DEPLOY_OWNER}:${SERVICE_GROUP}" "${MODELS_FILE%.toml}.json"
            sudo chmod 664 "${MODELS_FILE%.toml}.json"
        fi
        # Ensure defaults point at the system layout.
        sudo sed -i.bak \
            -e "s|^models_dir[[:space:]]*=.*|models_dir = \"${MODELS_DIR}\"|" \
            -e "s|^llama_server[[:space:]]*=.*|llama_server = \"${LLAMA_SERVER}\"|" \
            "$MODELS_FILE"
        sudo rm -f "${MODELS_FILE}.bak"
        echo "==> Installed $MODELS_FILE"
        return 0
    fi

    echo "==> Warning: discover-models failed; seeding defaults if missing."
    if ! sudo test -f "$MODELS_FILE"; then
        local tmp
        tmp="$(mktemp)"
        cat >"$tmp" <<EOF
version = 1
auto_discover = true

[defaults]
models_dir = "${MODELS_DIR}"
llama_server = "${LLAMA_SERVER}"
host = "127.0.0.1"
base_port = 18081
ngl = 999
backend = "llama.cpp"
EOF
        sudo install -o "$DEPLOY_OWNER" -g "$SERVICE_GROUP" -m 664 "$tmp" "$MODELS_FILE"
        rm -f "$tmp"
        MODELS_CREATED=true
    fi
}

# Fold stray models.toml files outside the install dir into the canonical
# registry. `ggs models pull` run from a source checkout or $HOME writes
# there, and the running service never sees those entries.
#
# The merge runs as $SERVICE_USER, which often cannot read the stray file
# (e.g. owner-only mode under another $HOME) — the observed `Permission
# denied (os error 13)` failure. So the stray is first staged into a
# ggs-readable temp copy; the original is only moved aside after a
# successful merge, and per-file ok/fail is reported (no blanket
# "merged" message when a merge actually failed).
check_stray_registries() {
    local canonical="$MODELS_FILE"
    local -a candidates=(
        "${REPO_DIR}/models.toml"
        "${DEPLOY_OWNER:+/home/${DEPLOY_OWNER}/gguf-switchboard/models.toml}"
        "${DEPLOY_OWNER:+/home/${DEPLOY_OWNER}/Projects/gguf-switchboard/models.toml}"
        "${DEPLOY_OWNER:+/home/${DEPLOY_OWNER}/models/models.toml}"
        "${DISCOVER_MODELS_DIR:+${DISCOVER_MODELS_DIR}/models.toml}"
    )
    local canon_real stray_real found=0 merged=0 failed=0
    canon_real="$(readlink -f "$canonical" 2>/dev/null || echo "$canonical")"
    for stray in "${candidates[@]}"; do
        [[ -n "$stray" && -f "$stray" ]] || continue
        stray_real="$(readlink -f "$stray" 2>/dev/null || echo "$stray")"
        [[ "$stray_real" == "$canon_real" ]] && continue
        found=1
        echo "==> Stray registry: $stray (not read by the service)"
        # Stage a ggs-readable copy: the merge child runs as $SERVICE_USER
        # and cannot read owner-only files under another home directory.
        # Single `install` (not `cat` + redirect + `chown`): a `>` redirect
        # runs as the invoking user, which cannot write a root-owned 600
        # mktemp file — `install` reads as root and sets owner/mode at once.
        staged="$(sudo mktemp /tmp/stray-models-XXXXXX.toml)"
        if ! sudo install -o "$SERVICE_USER" -g "$SERVICE_GROUP" -m 644 "$stray" "$staged" 2>/dev/null; then
            echo "    FAILED: could not stage $stray for reading as $SERVICE_USER (check permissions)." >&2
            sudo rm -f "$staged"
            failed=1
            continue
        fi
        echo "    Merging its pins into $canonical ..."
        if sudo -u "$SERVICE_USER" "$BIN" discover-models "$MODELS_DIR" \
            -o "$MODELS_FILE" --merge "$staged"; then
            sudo rm -f "$staged"
            sudo mv "$stray" "${stray}.merged-$(date +%Y%m%d%H%M%S)"
            echo "    Merged; original moved aside."
            merged=1
        else
            echo "    FAILED: merge of $stray failed; original left untouched." >&2
            sudo rm -f "$staged"
            failed=1
        fi
    done
    if [[ "$merged" == "1" ]]; then
        echo "    Stray registries merged into $canonical."
    fi
    if [[ "$failed" == "1" ]]; then
        echo "    Some stray registries could NOT be merged (see FAILED lines above)." >&2
        echo "    Fix: sudo chmod 644 <stray>  or remove it: rm <stray>" >&2
        return 1
    fi
    return 0
}

# A script cannot change its parent shell's groups, and `exec newgrp` drops
# the user into a nested subshell they then have to `exit` — more annoying
# than helpful. So just print the hint and leave the shell alone.
offer_group_activation() {
    [[ "$DEPLOY_OWNER" != "root" ]] || return 0
    id "$DEPLOY_OWNER" >/dev/null 2>&1 || return 0
    id -nG "$DEPLOY_OWNER" 2>/dev/null | tr ' ' '\n' | grep -qx "$SERVICE_GROUP" || return 0
    id -nG 2>/dev/null | tr ' ' '\n' | grep -qx "$SERVICE_GROUP" && return 0
    echo "==> NOTE: '$SERVICE_GROUP' group is not active in this shell; run: newgrp $SERVICE_GROUP  (or log out and back in)"
}

# models.toml stores vllm_command/vllm_project verbatim and the service spawns
# them without a shell, so a hand-written `~/...` or `$HOME/...` would reach the
# command literally and never resolve. Expand those prefixes like a shell would.
# shellcheck disable=SC2088  # `~/` is a literal prefix to match, not a path
expand_registry_value() {
    local value="$1"
    case "$value" in
        "~") printf '%s\n' "$HOME" ;;
        "~/"*) printf '%s\n' "$HOME/${value:2}" ;;
        '$HOME') printf '%s\n' "$HOME" ;;
        '$HOME/'*) printf '%s\n' "${value/\$HOME/$HOME}" ;;
        *) printf '%s\n' "$value" ;;
    esac
}

# Can the configured command be spawned here? Bare names (`uv` is the
# discover-models default) resolve through PATH; absolute paths must exist.
registry_command_resolves() {
    local command="$1"
    [[ -n "$command" ]] || return 1
    if [[ "$command" == /* ]]; then
        [[ -x "$command" ]]
    else
        command -v "$command" >/dev/null 2>&1
    fi
}

# Resolve a bare command name the way this shell would, so models.toml can
# store an absolute path. `uv` is the registry default written by model
# discovery, and the service starts without a login shell.
resolve_registry_command() {
    local command="$1" resolved
    [[ -n "$command" ]] || return 1
    if [[ "$command" == /* ]]; then
        printf '%s\n' "$command"
        return 0
    fi
    resolved="$(command -v "$command" 2>/dev/null)" || return 1
    [[ -n "$resolved" ]] || return 1
    printf '%s\n' "$resolved"
}

registry_project_ready() {
    local project="$1"
    [[ -n "$project" && -r "$project/pyproject.toml" ]]
}

# A readable pyproject.toml alone proves nothing: an older install tree keeps
# its project files after the venv is gone, so the project looks ready while
# `uv run --no-sync` has nothing to run. Treat a project as usable only when
# the import probe also succeeds.
registry_vllm_project_usable() {
    local project="$1" command="${2:-$UV_BIN}"
    registry_project_ready "$project" || return 1
    registry_command_resolves "$command" || return 1
    # Import probe, not `vllm --version`: the CLI entrypoint infers the
    # device type at startup and crashes on GPU-less/driver-broken hosts
    # (`Can't initialize NVML` / `Failed to infer device type`) even when
    # the install is fine.
    "$command" run --no-sync --project "$project" python -c \
        "import importlib.metadata, sys; print(importlib.metadata.version('vllm'))" >/dev/null 2>&1
}

configure_vllm_defaults() {
    local file="$1"
    [[ -r "$file" ]] || sudo test -r "$file" || return 1

    local content current_command current_project
    content="$(read_config "$file")"
    current_command="$(printf '%s\n' "$content" | awk -F'"' '/^vllm_command[[:space:]]*=/ { print $2; exit }')"
    current_project="$(printf '%s\n' "$content" | awk -F'"' '/^vllm_project[[:space:]]*=/ { print $2; exit }')"

    # Repair instead of clobber. A value is rewritten only when it cannot work
    # on this host — a `~/`/`$HOME/` form the service would not expand, a
    # command nothing can spawn, or a project dir whose import probe fails (a
    # `.venv` lost to a previous install location, the usual case when
    # models.toml was carried over from an older deploy) — and the deploy's
    # canonical runtime does work. A custom value that resolves here is left
    # exactly as the user set it.
    local command_value="" project_value=""
    local need_command=false need_project=false command_normalized=false

    if [[ -n "$current_command" ]]; then
        local expanded_command resolved_command
        command_value="$current_command"
        expanded_command="$(expand_registry_value "$current_command")"
        if [[ "$expanded_command" != "$current_command" ]]; then
            command_value="$expanded_command"
            need_command=true
        fi
        if registry_command_resolves "$command_value"; then
            # Pin a bare name (`uv` is the discover-models default) to an
            # absolute path. The unit starts without a login shell, and
            # validate_runtime_access runs `test -x` on the stored value,
            # which does no PATH lookup — so a bare name is fragile even when
            # it happens to resolve today. Prefer the uv deploy manages (the
            # one that built this runtime, installed for the service user)
            # over whatever happens to be first on the deploy user's PATH.
            if [[ "$command_value" != /* && "$(basename "$UV_BIN")" == "$command_value" ]] \
                && registry_command_resolves "$UV_BIN"; then
                resolved_command="$UV_BIN"
            else
                resolved_command="$(resolve_registry_command "$command_value")" || resolved_command=""
            fi
            if [[ -n "$resolved_command" && "$resolved_command" != "$command_value" ]]; then
                command_value="$resolved_command"
                need_command=true
                command_normalized=true
            fi
        elif registry_command_resolves "$UV_BIN"; then
            command_value="$UV_BIN"
            need_command=true
        fi
    else
        command_value="$UV_BIN"
        need_command=true
    fi

    if [[ -n "$current_project" ]]; then
        local expanded_project probe_command=""
        expanded_project="$(expand_registry_value "$current_project")"
        if registry_command_resolves "$command_value"; then
            probe_command="$command_value"
        elif registry_command_resolves "$UV_BIN"; then
            probe_command="$UV_BIN"
        fi
        if [[ "$expanded_project" != "$current_project" ]]; then
            project_value="$expanded_project"
            need_project=true
        fi
        if ! registry_vllm_project_usable "$expanded_project" "${probe_command:-$UV_BIN}" \
            && registry_vllm_project_usable "$VLLM_PROJECT_DIR" "${probe_command:-$UV_BIN}"; then
            project_value="$VLLM_PROJECT_DIR"
            need_project=true
        fi
    else
        project_value="$VLLM_PROJECT_DIR"
        need_project=true
    fi

    if [[ "$need_command" == "true" && -n "$current_command" \
        && "$command_value" != "$current_command" ]]; then
        if [[ "$command_normalized" == "true" ]]; then
            echo "==> models.toml vllm_command '$current_command' is a bare name; pinning it to '$command_value'."
        else
            echo "==> models.toml vllm_command does not run here ('$current_command'); using '$command_value'."
        fi
    fi
    if [[ "$need_project" == "true" && -n "$current_project" \
        && "$project_value" != "$current_project" ]]; then
        echo "==> models.toml vllm_project is stale ('$current_project'); using '$project_value'."
    fi

    if [[ "$need_command" == "false" && "$need_project" == "false" ]]; then
        return 0
    fi

    local tmp
    tmp="$(mktemp)"
    printf '%s\n' "$content" | awk \
        -v command_value="$command_value" \
        -v project_value="$project_value" \
        -v set_command="$need_command" \
        -v set_project="$need_project" '
        function flush_missing() {
            if (emitted) return
            if (set_command == "true" && !seen_command) print "vllm_command = \"" command_value "\""
            if (set_project == "true" && !seen_project) print "vllm_project = \"" project_value "\""
            emitted = 1
        }
        /^\[defaults\]$/ { in_defaults = 1; found_defaults = 1; print; next }
        /^\[/ && in_defaults { flush_missing(); in_defaults = 0 }
        in_defaults && /^vllm_command[[:space:]]*=/ {
            seen_command = 1
            if (set_command == "true") { print "vllm_command = \"" command_value "\""; next }
        }
        in_defaults && /^vllm_project[[:space:]]*=/ {
            seen_project = 1
            if (set_project == "true") { print "vllm_project = \"" project_value "\""; next }
        }
        { print }
        END {
            if (in_defaults) flush_missing()
            if (!found_defaults) {
                print ""
                print "[defaults]"
                flush_missing()
            }
        }
    ' >"$tmp"
    if [[ -w "$file" ]]; then
        install -m 664 "$tmp" "$file"
    else
        sudo install -o "$DEPLOY_OWNER" -g "$SERVICE_GROUP" -m 664 "$tmp" "$file"
    fi
    rm -f "$tmp"
}

registry_vllm_command() {
    local file="$1" value
    value="$(read_config "$file" | awk -F'"' '/^vllm_command[[:space:]]*=/ { print $2; exit }')"
    value="$(expand_registry_value "$value")"
    printf '%s\n' "${value:-$UV_BIN}"
}

registry_vllm_project() {
    local file="$1" value
    value="$(read_config "$file" | awk -F'"' '/^vllm_project[[:space:]]*=/ { print $2; exit }')"
    value="$(expand_registry_value "$value")"
    printf '%s\n' "${value:-$VLLM_PROJECT_DIR}"
}

registry_vllm_ready() {
    local file="$1" command project
    command="$(registry_vllm_command "$file")"
    project="$(registry_vllm_project "$file")"
    registry_command_resolves "$command" || return 1
    registry_vllm_project_usable "$project" "$command"
}

# Fail fast when nvidia-smi reports a driver/library version mismatch. That
# state cannot be fixed by rebuilding llama.cpp or vLLM (usually it needs a
# reboot), so stop before stopping the service or changing runtimes.
check_nvidia_nvml_mismatch() {
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    local output=""
    if output="$(nvidia-smi -L 2>&1)"; then
        return 0
    fi
    if is_nvml_driver_library_mismatch "$output"; then
        echo "ERROR: NVIDIA driver/library version mismatch detected:" >&2
        printf '%s\n' "$output" | sed 's/^/    /' >&2
        print_nvml_mismatch_help
        return 1
    fi
    return 0
}

# Non-fatal GPU preflight: `vllm serve` needs a CUDA driver, while the
# import probe above passes without one — so warn here instead of letting
# the first serve crash with a bare `Failed to infer device type`.
warn_if_no_gpu() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local smi_output=""
        if ! smi_output="$(nvidia-smi -L 2>&1)"; then
            if is_nvml_driver_library_mismatch "$smi_output"; then
                echo "WARNING: NVIDIA driver/library version mismatch detected; reboot before serving with vLLM." >&2
                print_nvml_mismatch_help
            else
                echo "WARNING: nvidia-smi lists no GPUs; vLLM serve will likely fail device detection." >&2
            fi
        fi
    else
        echo "WARNING: nvidia-smi not found; vLLM requires a CUDA GPU + driver." >&2
    fi
}

# Ordered nvcc packages to try (newest first). Ubuntu's archive and NVIDIA's
# CUDA repo use per-release names (cuda-nvcc-13-1, cuda-nvcc-12-9, ...).
CUDA_NVCC_PKGS=(cuda-nvcc-13-1 cuda-nvcc-13-0 cuda-nvcc-12-9 cuda-nvcc-12-8)

# Ensure an nvcc new enough for vLLM's flashinfer JIT (>= 12.9; see
# detect_cuda_home in scripts/setup-vllm.sh). No-op when a usable toolkit
# already exists — including the vLLM venv's bundled nvidia-cuda-nvcc — or
# no NVIDIA GPU is present. Fails only when a GPU is present, apt is
# available, and no usable nvcc can be installed — continuing would break
# vLLM >= 0.29 at serve time.
ensure_cuda_nvcc() {
    local detected=""
    if detected="$(detect_cuda_home "$VLLM_PROJECT_DIR")"; then
        echo "==> Usable CUDA nvcc already present ($detected)."
        return 0
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "==> No NVIDIA GPU detected; skipping CUDA nvcc setup (vLLM serve requires a CUDA GPU)."
        return 0
    fi
    local smi_output=""
    if ! smi_output="$(nvidia-smi -L 2>&1)"; then
        if is_nvml_driver_library_mismatch "$smi_output"; then
            echo "ERROR: NVIDIA driver/library version mismatch detected." >&2
            print_nvml_mismatch_help
            return 1
        fi
        echo "==> No NVIDIA GPU detected; skipping CUDA nvcc setup (vLLM serve requires a CUDA GPU)."
        return 0
    fi
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "WARNING: vLLM >= 0.29 needs nvcc from CUDA >= 12.9 for flashinfer JIT and no usable nvcc was found;" >&2
        echo "WARNING: no apt-get to install one — install a CUDA >= 12.9 toolkit manually (see docs/troubleshooting/vllm.md)." >&2
        return 0
    fi
    echo "==> No usable CUDA nvcc (>= 12.9) found; installing via apt..."
    sudo apt-get update -qq
    # NOTE: no `apt-cache ... | grep -q` pipe here — under `set -o pipefail`
    # grep -q's early exit makes the writer die with SIGPIPE (141), which
    # reads as "no match". Match in pure bash instead.
    local pkg policy candidate=""
    for pkg in "${CUDA_NVCC_PKGS[@]}"; do
        policy="$(apt-cache policy "$pkg" 2>/dev/null)"
        if [[ "$policy" =~ Candidate:\ [0-9] ]]; then
            candidate="$pkg"
            break
        fi
    done
    if [[ -z "$candidate" ]]; then
        echo "ERROR: no installable CUDA nvcc package (${CUDA_NVCC_PKGS[*]}) — vLLM >= 0.29 requires nvcc from CUDA >= 12.9." >&2
        echo "       Add NVIDIA's CUDA repo or install a toolkit manually (docs/troubleshooting/vllm.md), then re-run ./deploy.sh." >&2
        return 1
    fi
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "$candidate"
    if detected="$(detect_cuda_home "$VLLM_PROJECT_DIR")"; then
        echo "==> CUDA nvcc ready ($detected)."
        return 0
    fi
    echo "ERROR: installed $candidate but no usable nvcc (>= 12.9) detected." >&2
    return 1
}

write_systemd_unit() {
    echo "==> Installing systemd unit ($SERVICE_FILE)..."
    local cuda_home_line=""
    local detected_cuda_home=""
    if detected_cuda_home="$(detect_cuda_home "$VLLM_PROJECT_DIR")"; then
        echo "==> Using CUDA_HOME=$detected_cuda_home for vLLM flashinfer JIT."
        cuda_home_line="Environment=CUDA_HOME=${detected_cuda_home}"
    fi
    sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=GGUF Switchboard - local llama.cpp and vLLM model router
After=network.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${INSTALL_DIR}
Environment=RUST_LOG=info
Environment=MODELS_DIR=${MODELS_DIR}
Environment=HOME=${STATE_DIR}
${cuda_home_line}
ExecStart=${BIN} ${CONFIG_FILE}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
}

# `test -w` under `sudo -u <user>` can report a false negative on
# group-writable directories (observed: pradeep in ggs, dir ggs:ggs 2775,
# `touch` succeeds but `test -w` returns 1). Probe with a real file
# create/remove instead — that is exactly what interactive pulls need.
deploy_user_can_write() {
    local user="$1"
    local dir="$2"
    local probe
    probe="${dir}/.deploy-write-probe-$$"
    sudo -u "$user" touch "$probe" 2>/dev/null || return 1
    sudo -u "$user" rm -f "$probe" 2>/dev/null || true
    return 0
}

validate_runtime_access() {
    echo "==> Validating runtime access as $SERVICE_USER..."
    local failed=0 effective_vllm_command effective_vllm_project configured_log_dir sudo_members sudo_user resolved_vllm_command vllm_probe_output
    sudo -u "$SERVICE_USER" test -r "$CONFIG_FILE" || {
        echo "ERROR: $SERVICE_USER cannot read $CONFIG_FILE" >&2
        failed=1
    }
    sudo -u "$SERVICE_USER" test -r "$MODELS_FILE" || {
        echo "ERROR: $SERVICE_USER cannot read $MODELS_FILE" >&2
        failed=1
    }
    sudo -u "$SERVICE_USER" test -x "$BIN" || {
        echo "ERROR: $SERVICE_USER cannot execute $BIN" >&2
        failed=1
    }
    if registry_requires_llama_cpp "$MODELS_FILE"; then
        sudo -u "$SERVICE_USER" test -x "$LLAMA_SERVER" || {
            echo "ERROR: $SERVICE_USER cannot execute $LLAMA_SERVER" >&2
            failed=1
        }
    fi
    if registry_requires_vllm "$MODELS_FILE"; then
        effective_vllm_command="$(registry_vllm_command "$MODELS_FILE")"
        effective_vllm_project="$(registry_vllm_project "$MODELS_FILE")"
        # `test -x` does no PATH lookup, so resolve a bare name first —
        # otherwise a working `vllm_command = "uv"` in a hand-edited registry
        # is reported as "cannot execute uv".
        if resolved_vllm_command="$(resolve_registry_command "$effective_vllm_command")"; then
            effective_vllm_command="$resolved_vllm_command"
        fi
        sudo -u "$SERVICE_USER" test -x "$effective_vllm_command" || {
            echo "ERROR: $SERVICE_USER cannot execute $effective_vllm_command" >&2
            failed=1
        }
        sudo -u "$SERVICE_USER" test -r "$effective_vllm_project/pyproject.toml" || {
            echo "ERROR: $SERVICE_USER cannot read $effective_vllm_project/pyproject.toml" >&2
            failed=1
        }
        # Reproduce the unit's environment: systemd sets HOME from the passwd
        # entry, while `sudo -u` may keep the caller's. uv initialises a cache
        # under HOME even for `run --no-sync`, so a root/deployer HOME turns a
        # healthy runtime into a permission-denied probe. Print what uv said
        # instead of swallowing it — the cause is otherwise invisible.
        if ! vllm_probe_output="$(sudo -u "$SERVICE_USER" env -u VIRTUAL_ENV HOME="$STATE_DIR" \
            "$effective_vllm_command" run --no-sync --project "$effective_vllm_project" \
            python -c "import importlib.metadata; print(importlib.metadata.version('vllm'))" 2>&1)"; then
            echo "ERROR: vLLM runtime check failed as $SERVICE_USER" >&2
            [[ -n "$vllm_probe_output" ]] \
                && printf '%s\n' "$vllm_probe_output" | tail -n 15 | sed 's/^/       /' >&2
            failed=1
        fi
        warn_if_no_gpu
    fi
    sudo -u "$SERVICE_USER" test -r "$MODELS_DIR" || {
        echo "ERROR: $SERVICE_USER cannot read $MODELS_DIR" >&2
        failed=1
    }
    sudo -u "$SERVICE_USER" test -w "$MODELS_DIR" || {
        echo "ERROR: $SERVICE_USER cannot write $MODELS_DIR" >&2
        failed=1
    }
    sudo -u "$SERVICE_USER" test -w "$VLLM_MODELS_DIR" || {
        echo "ERROR: $SERVICE_USER cannot write $VLLM_MODELS_DIR" >&2
        failed=1
    }
    # usage.db parent must be writable for SQLite create/open
    sudo -u "$SERVICE_USER" test -w "$STATE_DIR" || {
        echo "ERROR: $SERVICE_USER cannot write $STATE_DIR (usage.db)" >&2
        failed=1
    }
    # File logging must never crash the service: probe-create a file as ggs
    # in every log dir the service might use (canonical, legacy relative,
    # and the configured one). This is the check that would have caught the
    # EACCES restart-loop before the service was started.
    service_user_can_write() {
        local dir="$1"
        local probe
        probe="${dir}/.service-write-probe-$$"
        sudo -u "$SERVICE_USER" touch "$probe" 2>/dev/null || return 1
        sudo -u "$SERVICE_USER" rm -f "$probe" 2>/dev/null || true
        return 0
    }
    service_user_can_write "$LOG_DIR" || {
        echo "ERROR: $SERVICE_USER cannot write $LOG_DIR (file logging)" >&2
        failed=1
    }
    service_user_can_write "$LEGACY_LOG_DIR" || {
        echo "ERROR: $SERVICE_USER cannot write $LEGACY_LOG_DIR (legacy file logging)" >&2
        failed=1
    }
    configured_log_dir="$(sudo grep -E '^[[:space:]]*log_dir[[:space:]]*=' "$CONFIG_FILE" 2>/dev/null | tail -n 1 | sed -E 's/^[^"]*"([^"]*)".*/\1/')"
    if [[ -n "${configured_log_dir:-}" && "$configured_log_dir" != "$LOG_DIR" && "$configured_log_dir" != "$LEGACY_LOG_DIR" ]]; then
        if [[ "$configured_log_dir" == /* ]]; then
            service_user_can_write "$configured_log_dir" || {
                echo "ERROR: $SERVICE_USER cannot write configured log_dir $configured_log_dir" >&2
                failed=1
            }
        else
            service_user_can_write "$INSTALL_DIR/$configured_log_dir" || {
                echo "ERROR: $SERVICE_USER cannot write configured log_dir $INSTALL_DIR/$configured_log_dir" >&2
                failed=1
            }
        fi
    fi
    # Deploy-user write access is convenient for interactive model pulls,
    # but is not required for the system service to run. Check every sudo
    # user (not just $DEPLOY_OWNER) so `ggs models pull` works for the whole
    # admin team regardless of who ran deploy.
    if getent group sudo >/dev/null 2>&1; then
        sudo_members="$(getent group sudo | cut -d: -f4 | tr ',' ' ')"
        for sudo_user in $sudo_members; do
            [[ -n "$sudo_user" ]] || continue
            id "$sudo_user" >/dev/null 2>&1 || continue
            [[ "$sudo_user" == "$SERVICE_USER" ]] && continue
            deploy_user_can_write "$sudo_user" "$MODELS_DIR" || {
                echo "WARNING: $sudo_user cannot write $MODELS_DIR (interactive model pulls may fail)" >&2
                echo "         Run as $sudo_user: newgrp $SERVICE_GROUP  (or log out and back in)" >&2
            }
        done
    fi
    if [[ "$DEPLOY_OWNER" != "root" ]] && id "$DEPLOY_OWNER" >/dev/null 2>&1; then
        deploy_user_can_write "$DEPLOY_OWNER" "$MODELS_DIR" || {
            echo "WARNING: $DEPLOY_OWNER cannot write $MODELS_DIR (interactive model pulls may fail)" >&2
            echo "         Run: newgrp $SERVICE_GROUP  (or log out and back in)" >&2
        }
        deploy_user_can_write "$DEPLOY_OWNER" "$VLLM_MODELS_DIR" || {
            echo "WARNING: $DEPLOY_OWNER cannot write $VLLM_MODELS_DIR (interactive vLLM pulls may fail)" >&2
            echo "         Run: newgrp $SERVICE_GROUP  (or log out and back in)" >&2
        }
    fi
    return "$failed"
}

# System-wide `ggs` shortcut: a symlink in /usr/local/bin works for every
# user on PATH (unlike a shell-rc alias, which only covers the deploying
# user). Keeps backward compat with the existing `alias ggs=...` offer.
install_ggs_shim() {
    echo "==> Installing system-wide ggs shortcut ($GGS_SHIM)..."
    sudo ln -sf "$(basename "$BIN")" "$GGS_SHIM"
}

print_models_from_status() {
    local base_url="$1"
    local status_json loaded priority

    status_json="$(curl -sf "${base_url}/status")"
    loaded="$(printf '%s' "$status_json" | jq -r '.loaded_model // empty')"
    priority="$(printf '%s' "$status_json" | jq -r '.priority_model // empty')"

    echo "==> Available models:"
    echo ""
    printf "  %-24s %-30s %s\n" "MODEL ID" "DISPLAY NAME" "STATE"
    while IFS=$'\t' read -r id name state; do
        printf "  %-24s %-30s %s\n" "$id" "$name" "$state"
    done < <(printf '%s' "$status_json" | jq -r --arg loaded "$loaded" --arg priority "$priority" '
        .configured_models[]
        | [
            .id,
            (if .display_name != "" then .display_name else "—" end),
            ([
              (if .id == $priority then "priority" else empty end),
              (if .id == $loaded then "loaded" else empty end)
            ] | map(select(. != "")) | join(", "))
          ] | @tsv
    ')
    echo ""
}

print_deploy_checklist() {
    local models_ok="✗" db_ok="✗" svc_enabled="✗" svc_active="✗" http_ok="✗" spawn_ok="✗" logs_ok="✗"
    id "$SERVICE_USER" >/dev/null 2>&1 && echo "✓ $SERVICE_USER service account exists" || echo "✗ $SERVICE_USER service account missing"
    [[ -d "$INSTALL_DIR" && -d "$MODELS_DIR" && -d "$VLLM_MODELS_DIR" ]] && echo "✓ shared directories created" || echo "✗ shared directories missing"
    [[ -x "$BIN" ]] && echo "✓ binary installed ($BIN)" || echo "✗ binary missing"
    [[ -x "$LLAMA_SERVER" ]] && echo "✓ llama-server detected ($LLAMA_SERVER)" || echo "✗ llama-server missing"
    sudo test -f "$MODELS_FILE" && echo "✓ models registry generated" || echo "✗ models registry missing"
    sudo -u "$SERVICE_USER" test -r "$MODELS_DIR" && models_ok="✓"
    echo "$models_ok models readable by $SERVICE_USER"
    sudo -u "$SERVICE_USER" test -w "$STATE_DIR" && db_ok="✓"
    echo "$db_ok usage.db directory writable by $SERVICE_USER"
    if sudo -u "$SERVICE_USER" touch "$LOG_DIR/.deploy-check-$$" 2>/dev/null; then
        sudo -u "$SERVICE_USER" rm -f "$LOG_DIR/.deploy-check-$$" 2>/dev/null || true
        logs_ok="✓"
    fi
    echo "$logs_ok log directory writable by $SERVICE_USER ($LOG_DIR)"
    [[ -x "$GGS_SHIM" || -L "$GGS_SHIM" ]] && echo "✓ ggs shortcut available system-wide ($GGS_SHIM)" || echo "✗ ggs shortcut missing ($GGS_SHIM)"
    systemctl is-enabled --quiet gguf-switchboard 2>/dev/null && svc_enabled="✓"
    echo "$svc_enabled service enabled"
    systemctl is-active --quiet gguf-switchboard 2>/dev/null && svc_active="✓"
    echo "$svc_active service running"
    if curl -fsS http://127.0.0.1:9090/health >/dev/null 2>&1; then
        http_ok="✓"
    fi
    echo "$http_ok HTTP endpoint responding"
    if sudo -u "$SERVICE_USER" find "$MODELS_DIR" -type f -iname '*.gguf' -print -quit 2>/dev/null | grep -q .; then
        spawn_ok="✓"
    fi
    echo "$spawn_ok model files present under $MODELS_DIR"
}

print_deployment_summary() {
    local llama_version="$1"
    local llama_status="$2"
    local switchboard_version="$3"
    local vllm_version="$4"
    local vllm_status="$5"
    local model_count="$6"
    local service_status="$7"

    cat <<EOF

Deployment summary
  llama.cpp:         ${llama_version:-unknown} (${llama_status})
  gguf-switchboard:  ${switchboard_version:-unknown}
  vLLM:              ${vllm_version:-unknown} (${vllm_status})
  Models indexed:    ${model_count}
  Service:           ${service_status}

Available commands
  ggs status
  ggs logs
  ggs logs watch
  ggs logs --tail 100
  ggs models search <query>
  ggs models search vllm <query>
  ggs models files <repo-id>
  ggs models pull <repo-id> --quant Q4_K_M
  ggs models pull vllm <repo-id>
  ggs stop
  ggs restart
  ggs help
EOF
}

installed_llama_release() {
    local marker="/usr/local/share/gguf-switchboard/llama-cpp-release"
    if [[ -r "$marker" ]]; then
        tr -d '[:space:]' <"$marker"
        return
    fi
    if [[ -x "$LLAMA_SERVER" ]]; then
        local build
        build="$("$LLAMA_SERVER" --version 2>&1 | sed -nE 's/.*version:[[:space:]]*([0-9]+).*/\1/p' | head -n 1)"
        [[ -n "$build" ]] && printf 'b%s\n' "$build"
    fi
}

indexed_model_count() {
    local registry="$1"
    if [[ ! -r "$registry" ]] && ! sudo test -r "$registry"; then
        printf '0\n'
        return
    fi
    read_config "$registry" | awk '
        /^\[\[models\]\]$/ || /^\[models\.[^]]+\]$/ { count++ }
        END { print count + 0 }
    '
}

switchboard_package_version() {
    awk -F'"' '/^version[[:space:]]*=/ { print "v" $2; exit }' "$SOURCE_DIR/Cargo.toml"
}

print_current_deployment_summary() {
    local service_status="$1"
    local llama_version vllm_version model_count
    llama_version="$(installed_llama_release)"
    vllm_version="$(installed_vllm_version "$VLLM_PROJECT_DIR" 2>/dev/null || true)"
    model_count="$(indexed_model_count "$MODELS_FILE")"
    print_deployment_summary \
        "${llama_version:-unavailable}" "$LLAMA_DEPLOY_STATUS" \
        "$(switchboard_package_version)" \
        "${vllm_version:-unavailable}" "$VLLM_DEPLOY_STATUS" \
        "$model_count" "$service_status"
}

# swagger-ui-overrides/ is embedded by the build script of the
# utoipa-swagger-ui dependency, which cargo does not re-run when those files
# change (our own build.rs `rerun-if-changed` only covers this crate). Without
# this, an incremental build serves stale pages and 404s on new ones. Clean
# that one crate, and only when the files differ from the last build: a forced
# clean would cost every deploy a dependency rebuild.
refresh_swagger_embed() {
    local overrides="$1/swagger-ui-overrides"
    local stamp="$1/target/release/.swagger-ui-overrides.sha256"
    local current
    current="$(cd "$overrides" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum)"
    if [[ -f "$stamp" && "$(cat "$stamp")" == "$current" ]]; then
        return 0
    fi
    echo "==> Swagger UI files changed; rebuilding the embedded copy..."
    (cd "$1" && cargo clean --release -p utoipa-swagger-ui)
    mkdir -p "${stamp%/*}"
    printf '%s\n' "$current" >"$stamp"
}

in_repo() {
    [[ -f "$1/Cargo.toml" ]] && grep -q 'name = "gguf-switchboard"' "$1/Cargo.toml" 2>/dev/null
}

ensure_repo() {
    local script_dir=""
    if [[ -n "${BASH_SOURCE[0]:-}" && "${BASH_SOURCE[0]}" != "bash" && "${BASH_SOURCE[0]}" != "-" ]]; then
        script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        if in_repo "$script_dir"; then
            cd "$script_dir"
            return 0
        fi
    fi

    if in_repo "$(pwd)"; then
        return 0
    fi

    if [[ -d "$REPO_DIR/.git" ]] && in_repo "$REPO_DIR"; then
        cd "$REPO_DIR"
        return 0
    fi

    echo "==> Cloning $REPO_URL (branch: $BRANCH) into $REPO_DIR..."
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
    cd "$REPO_DIR"
    exec "$REPO_DIR/deploy.sh" "$@"
}

if [[ "${GGUF_SWITCHBOARD_DEPLOY_LIB:-0}" == "1" ]]; then
    return 0 2>/dev/null || exit 0
fi

ensure_repo
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SOURCE_DIR"

GGUF_SWITCHBOARD_VLLM_LIB=1 source "$SOURCE_DIR/scripts/setup-vllm.sh"
# shellcheck source=scripts/config-migrate-lib.sh
source "$SOURCE_DIR/scripts/config-migrate-lib.sh"

REFRESH_MODELS=false
SKIP_PULL=false
MIGRATE_MODELS=false
SKIP_LLAMA_CPP=false
SKIP_VLLM=false
REINSTALL_LLAMA_CPP=false
REINSTALL_VLLM=false
LLAMA_FORCE_REBUILD=0
for arg in "$@"; do
    case "$arg" in
        --refresh-models)
            REFRESH_MODELS=true
            ;;
        --skip-pull)
            SKIP_PULL=true
            ;;
        --migrate-models)
            MIGRATE_MODELS=true
            ;;
        --skip-llama-cpp)
            SKIP_LLAMA_CPP=true
            ;;
        --skip-vllm)
            SKIP_VLLM=true
            ;;
        --reinstall-llama-cpp)
            REINSTALL_LLAMA_CPP=true
            ;;
        --reinstall-vllm)
            REINSTALL_VLLM=true
            ;;
        -h|--help)
            cat <<EOF
Usage: ./deploy.sh [--refresh-models] [--skip-pull] [--migrate-models]
                   [--skip-llama-cpp] [--skip-vllm]

Deploy gguf-switchboard system-wide (Linux + systemd).

Layout:
  $INSTALL_DIR
  $STATE_DIR/models
  $BIN
  $SERVICE_FILE  (User=$SERVICE_USER)

Options:
  --refresh-models   Regenerate models.toml from GGUF files on disk (merge)
  --skip-pull        Rebuild + reinstall without git fetch/checkout/pull
  --migrate-models   Copy legacy ~/models into $MODELS_DIR (never deletes)
  --skip-llama-cpp   Do not build/update llama.cpp during this deployment
  --skip-vllm        Do not install/update the isolated vLLM environment
  --reinstall-llama-cpp  Wipe /opt/llama.cpp and rebuild from a clean clone
                         (implies FORCE_REBUILD=1 unless overridden)
  --reinstall-vllm   Wipe the vLLM venv and re-sync from the lockfile

Environment:
  MODELS_DIR / DISCOVER_MODELS_DIR   Override discover scan dirs (comma-separated)
  GGUF_SWITCHBOARD_DIR               Source checkout for clone/bootstrap only
  LLAMA_RELEASE_CHANNEL              stable (default) or nightly
  LLAMA_BUILD_UI / LLAMA_USE_PREBUILT_UI  ON to embed llama-server's web UI (default OFF)
  VLLM_RELEASE_CHANNEL               stable (default, locked) or nightly (re-resolve vs PyPI)

Post-install:
  Adds a 'ggs' alias to your shell rc file (bash/zsh) when accepted.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $arg (try --help)" >&2
            exit 1
            ;;
    esac
done

# Discover may scan an override path; registry defaults still use canonical MODELS_DIR.
if [[ -z "${DISCOVER_MODELS_DIR:-}" || "$DISCOVER_MODELS_DIR" == "$MODELS_DIR" ]]; then
    DISCOVER_MODELS_DIR="$MODELS_DIR"
fi

echo "==> Source:  $SOURCE_DIR"
echo "==> Install: $INSTALL_DIR"
echo "==> State:   $STATE_DIR"
echo "==> Models:  $MODELS_DIR"
echo "==> Service user: $SERVICE_USER"

if ! check_nvidia_nvml_mismatch; then
    echo "Aborting deploy until the NVIDIA driver is fixed." >&2
    exit 1
fi

git_pull_has_changes=false
if [[ "$SKIP_PULL" != "true" ]]; then
    if [[ -d "$SOURCE_DIR/.git" ]]; then
        # Avoid "dubious ownership" errors when the deploy user differs from
        # the repo owner (e.g. root-owned checkout, ggs running deploy).
        git config --global --add safe.directory "$SOURCE_DIR" 2>/dev/null || true

        echo "==> Checking out $BRANCH..."
        git fetch origin "$BRANCH" 2>/dev/null || true
        git checkout "$BRANCH" 2>/dev/null || git checkout -B "$BRANCH" "origin/$BRANCH"

        DEPLOY_STASH_REF=""
        if [[ -n "$(git status --porcelain)" ]]; then
            STASH_LABEL="deploy-auto-stash-$(date +%Y%m%d-%H%M%S)"
            echo "==> Local changes detected; stashing as '$STASH_LABEL':"
            git status --porcelain | sed 's/^/    /'
            git stash push --include-untracked --message "$STASH_LABEL" >/dev/null
            DEPLOY_STASH_REF="$(git rev-parse -q --verify refs/stash || true)"
            echo "    Stashed. (Recover: git stash show --name-only ${DEPLOY_STASH_REF:-stash@{0}} / git stash pop)"
        fi

        echo "==> Pulling latest changes..."
        pre_pull_head="$(git rev-parse HEAD 2>/dev/null || true)"
        git pull origin "$BRANCH"
        post_pull_head="$(git rev-parse HEAD 2>/dev/null || true)"

        # Restore what we stashed once the pull landed: the pull
        # fast-forwarded (or was already current), so the pre-pull dirt —
        # usually live config/models.toml, not real code edits — belongs
        # back. On conflict, leave the stash in place and say so loudly
        # instead of silently piling up another deploy-auto-stash entry.
        # This runs BEFORE the re-exec check below, so the fresh process
        # starts with the dirt already restored (its own pull is a no-op
        # and its own stash block sees a clean tree).
        if [[ -n "${DEPLOY_STASH_REF:-}" ]]; then
            if git stash pop -q 2>/dev/null; then
                echo "==> Restored pre-pull local changes (stash popped)."
            else
                echo "WARNING: could not auto-restore $STASH_LABEL (pull touched the same files)." >&2
                echo "         Inspect with: git stash show --name-only ${DEPLOY_STASH_REF}" >&2
                echo "         Then: git stash pop  (resolve conflicts)  or: git stash drop ${DEPLOY_STASH_REF}" >&2
            fi
        fi

        # A running bash script executes the bytes it already buffered: if
        # the pull just moved HEAD, the rest of THIS process is stale code.
        # Re-exec the fresh script instead of continuing half-old.
        # GGUF_SWITCHBOARD_NO_REEXEC=1 is the escape hatch (tests).
        # No loop risk: the fresh process pulls to the same HEAD
        # (pre == post) and continues normally.
        if [[ -n "$pre_pull_head" && -n "$post_pull_head" \
            && "$pre_pull_head" != "$post_pull_head" \
            && "${GGUF_SWITCHBOARD_NO_REEXEC:-0}" != "1" ]]; then
            echo "==> Deploy script updated by pull; restarting with the fresh copy..."
            exec "$SOURCE_DIR/deploy.sh" "$@"
        fi
        if [[ -n "$(git status --porcelain)" ]]; then
            git_pull_has_changes=true
        fi
    else
        echo "==> No .git in source tree; skipping pull."
    fi
else
    echo "==> Skipping git pull (--skip-pull)."
fi

if [[ "$git_pull_has_changes" != "true" && "$SKIP_PULL" != "true" ]]; then
    echo "==> No changes in git pull; skipping ggs installation."
    SKIP_GGS_INSTALL=true
else
    SKIP_GGS_INSTALL=false
fi

CONFIG_CREATED=false
MODELS_CREATED=false

# Stop before replacing binaries/config (do not disable).
echo "==> Stopping service (if running)..."
sudo systemctl stop gguf-switchboard 2>/dev/null || true

ensure_service_account
ensure_system_directories
ensure_ggs_group_for_sudo_users

# Add the deploying user to the ggs group so they can write to MODELS_DIR.
# (ensure_ggs_group_for_sudo_users above already covers all sudo users; this
# keeps the explicit NOTE for the common single-admin case.)
if [[ "$DEPLOY_OWNER" != "root" ]] && id "$DEPLOY_OWNER" >/dev/null 2>&1; then
    if ! id -nG "$DEPLOY_OWNER" 2>/dev/null | tr ' ' '\n' | grep -qx "$SERVICE_GROUP"; then
        echo "==> Adding $DEPLOY_OWNER to the $SERVICE_GROUP group..."
        sudo usermod -aG "$SERVICE_GROUP" "$DEPLOY_OWNER"
        echo "    NOTE: Group membership changes require logout/login."
        echo "          Alternatively run: newgrp $SERVICE_GROUP"
    fi
fi

maybe_migrate_legacy_etc_config
maybe_migrate_legacy_models "$MIGRATE_MODELS"

if command -v apt-get >/dev/null 2>&1; then
    APT_PKGS=(ca-certificates libssl-dev pkg-config build-essential cmake curl git jq aria2 patchelf ccache)
    NEED_APT=false
    for pkg in "${APT_PKGS[@]}"; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            NEED_APT=true
            break
        fi
    done
    if [[ "$NEED_APT" == "true" ]]; then
        echo "==> Installing build dependencies..."
        sudo apt-get update -qq
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${APT_PKGS[@]}"
    else
        echo "==> Build dependencies already installed."
    fi
fi

if [[ "$SKIP_LLAMA_CPP" != "true" ]]; then
    reinstall_llama_source
    ensure_llama_source_dir
    echo "==> Checking llama.cpp release (CUDA=${LLAMA_CUDA:-auto})..."
    # A prior `sudo cmake --build` in the llama.cpp tree leaves a root-owned
    # build/ dir that dies with `rm: ... Permission denied`. update-llama-cpp.sh
    # self-heals this, but pre-clean here too so an older checked-out copy
    # invoked by deploy still recovers. Touch-test only: never delete a
    # writable tree, so the no-rebuild fast path keeps its cache.
    LLAMA_SRC_DIR="${LLAMA_DIR:-${HOME}/llama.cpp}"
    if [[ -d "${LLAMA_SRC_DIR}/build" ]]; then
        if touch "${LLAMA_SRC_DIR}/build/.deploy-writability-check-$$" 2>/dev/null; then
            rm -f "${LLAMA_SRC_DIR}/build/.deploy-writability-check-$$"
        else
            echo "==> llama.cpp build/ not writable (likely root-owned); removing with sudo..."
            sudo rm -rf "${LLAMA_SRC_DIR}/build"
        fi
    fi
    llama_skip_pull=0
    [[ "$SKIP_PULL" == "true" ]] && llama_skip_pull=1
    LLAMA_DEPLOY_LOG="$(mktemp)"
    if SKIP_SERVICE=1 SKIP_PULL="$llama_skip_pull" LLAMA_RELEASE_CHANNEL="$LLAMA_RELEASE_CHANNEL" \
        LLAMA_CUDA="$LLAMA_CUDA" \
        LLAMA_DIR="$LLAMA_DIR" FORCE_REBUILD="${FORCE_REBUILD:-$LLAMA_FORCE_REBUILD}" \
        "$SOURCE_DIR/scripts/update-llama-cpp.sh" 2>&1 | tee "$LLAMA_DEPLOY_LOG"; then
        if grep -q 'already current' "$LLAMA_DEPLOY_LOG"; then
            LLAMA_DEPLOY_STATUS="current; no rebuild; $LLAMA_RELEASE_CHANNEL"
        elif grep -q 'release check failed; keeping' "$LLAMA_DEPLOY_LOG"; then
            LLAMA_DEPLOY_STATUS="retained; update check unavailable; $LLAMA_RELEASE_CHANNEL"
        elif grep -q 'keeping existing runtime' "$LLAMA_DEPLOY_LOG"; then
            LLAMA_DEPLOY_STATUS="failed; kept existing; $LLAMA_RELEASE_CHANNEL"
        elif grep -q 'failed to build (tried:' "$LLAMA_DEPLOY_LOG"; then
            LLAMA_DEPLOY_STATUS="updated with fallback; $LLAMA_RELEASE_CHANNEL"
        else
            LLAMA_DEPLOY_STATUS="updated; $LLAMA_RELEASE_CHANNEL"
        fi
    else
        if grep -qi 'Driver/library version mismatch' "$LLAMA_DEPLOY_LOG" 2>/dev/null; then
            echo "ERROR: NVIDIA driver/library version mismatch detected; aborting deploy." >&2
            echo "       Best next step: reboot this host (sudo reboot), verify with nvidia-smi, then re-run ./deploy.sh." >&2
            rm -f "$LLAMA_DEPLOY_LOG"
            exit 1
        fi
        if llama_server_ready; then
            echo "WARNING: llama.cpp update failed (see above)." >&2
            echo "    Existing runtime still works: ${LLAMA_SERVER} ($(installed_llama_release || echo unknown))." >&2
            LLAMA_PROCEED=""
            if [[ -t 0 ]]; then
                read -r -p "Proceed without updating llama.cpp (keep existing runtime)? [y/N] " LLAMA_PROCEED || true
            fi
            if [[ "${LLAMA_PROCEED:-N}" =~ ^[Yy]$ ]]; then
                echo "==> Keeping existing llama.cpp runtime."
                LLAMA_DEPLOY_STATUS="failed; kept existing; $LLAMA_RELEASE_CHANNEL"
            else
                echo "Aborting deploy (re-run with --skip-llama-cpp to skip the update, or fix the failure above)." >&2
                rm -f "$LLAMA_DEPLOY_LOG"
                exit 1
            fi
        else
            echo "ERROR: llama.cpp update failed and no working $LLAMA_SERVER is installed; cannot proceed." >&2
            rm -f "$LLAMA_DEPLOY_LOG"
            exit 1
        fi
    fi
    rm -f "$LLAMA_DEPLOY_LOG"
else
    echo "==> Skipping llama.cpp setup (--skip-llama-cpp)."
    LLAMA_DEPLOY_STATUS="skipped; $LLAMA_RELEASE_CHANNEL"
fi

if ! command -v cargo >/dev/null 2>&1; then
    echo "==> Installing Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
fi

echo "==> Building release..."
export SWAGGER_UI_OVERWRITE_FOLDER="${SOURCE_DIR}/swagger-ui-overrides"
# Same root-owned-trap as the llama.cpp build tree: a prior `sudo cargo build`
# leaves target/ unwritable and the release build dies on permission errors.
# Touch-test only, so a healthy incremental cache is preserved.
if [[ -d "${SOURCE_DIR}/target" ]]; then
    if touch "${SOURCE_DIR}/target/.deploy-writability-check-$$" 2>/dev/null; then
        rm -f "${SOURCE_DIR}/target/.deploy-writability-check-$$"
    else
        echo "==> target/ not writable (likely root-owned); removing with sudo..."
        sudo rm -rf "${SOURCE_DIR}/target"
    fi
fi
# Skip rebuild AND reinstall when the installed binary was already built from
# the current source HEAD and a cached artifact exists. Freshness is tracked
# by commit, not package version: same-version commits (the common case) must
# still rebuild, and a bare `Cargo.toml` version comparison (0.2.0 == 0.2.0)
# wrongly reports "current" forever. A stamp file records the HEAD the
# installed binary was built from; it survives the re-exec path above, where
# the fresh process's own `git pull` is a no-op and `git status` is clean —
# so the pull-based skip signal is lost and version-only checks pin a stale
# binary in place (observed: new commits deployed as the old binary).
BUILT_HEAD_FILE="${INSTALL_DIR}/.built-head"
built_head=""
if sudo test -r "$BUILT_HEAD_FILE" 2>/dev/null; then
    built_head="$(sudo cat "$BUILT_HEAD_FILE" 2>/dev/null | tr -d '[:space:]')"
fi
head_now="$(git rev-parse HEAD 2>/dev/null || true)"
BINARY_IS_FRESH=false
if [[ -n "$head_now" && "$built_head" == "$head_now" && -x "$BIN" && -f "${SOURCE_DIR}/target/release/gguf-switchboard" ]]; then
    BINARY_IS_FRESH=true
fi
if [[ "$SKIP_GGS_INSTALL" == "true" && "$BINARY_IS_FRESH" == "true" ]]; then
    echo "==> Installed binary already built from HEAD ($head_now); skipping rebuild."
else
    refresh_swagger_embed "$SOURCE_DIR"
    cargo build --release
    echo "==> Installing binary → $BIN..."
    sudo install -o root -g root -m 755 \
        "${SOURCE_DIR}/target/release/gguf-switchboard" \
        "$BIN"
    if [[ -n "$head_now" ]]; then
        printf '%s\n' "$head_now" | sudo tee "$BUILT_HEAD_FILE" >/dev/null
        sudo chmod 644 "$BUILT_HEAD_FILE"
    fi
fi

sync_project_to_install "$SOURCE_DIR"
write_system_config
ensure_configured_log_dir
install_ggs_shim

if [[ "$SKIP_VLLM" != "true" ]]; then
    ensure_vllm_project_dir "$SOURCE_DIR/vllm-runtime"
    echo "==> Checking vLLM ${VLLM_RELEASE_CHANNEL} release at ${VLLM_PROJECT_DIR}..."
    if [[ "$REINSTALL_VLLM" == "true" && -d "$VLLM_PROJECT_DIR/.venv" ]]; then
        echo "==> Removing $VLLM_PROJECT_DIR/.venv for a clean reinstall..."
        rm -rf "$VLLM_PROJECT_DIR/.venv" 2>/dev/null || sudo rm -rf "$VLLM_PROJECT_DIR/.venv"
    fi
    VLLM_DEPLOY_LOG="$(mktemp)"
    VLLM_RELEASE_CHANNEL="$VLLM_RELEASE_CHANNEL" \
        ensure_vllm_current "$VLLM_PROJECT_DIR" 2>&1 | tee "$VLLM_DEPLOY_LOG"
    if grep -q 'already current' "$VLLM_DEPLOY_LOG"; then
        VLLM_DEPLOY_STATUS="current; no sync; $VLLM_RELEASE_CHANNEL"
    elif grep -q 'release check failed; keeping' "$VLLM_DEPLOY_LOG"; then
        VLLM_DEPLOY_STATUS="retained; update check unavailable; $VLLM_RELEASE_CHANNEL"
    elif grep -q 'Updating vLLM' "$VLLM_DEPLOY_LOG"; then
        VLLM_DEPLOY_STATUS="updated; $VLLM_RELEASE_CHANNEL"
    else
        VLLM_DEPLOY_STATUS="installed; $VLLM_RELEASE_CHANNEL"
    fi
    rm -f "$VLLM_DEPLOY_LOG"
    ensure_vllm_service_readable "$VLLM_PROJECT_DIR"
    # vLLM 0.34 ships nvidia-cuda-nvcc inside the runtime venv; detect that
    # toolkit before falling back to an apt install. Runs after sync so a
    # fresh venv is present.
    ensure_cuda_nvcc
    # Retire the old in-tree venv before the registry is repaired: a stale
    # vllm_project must look stale by the time configure_vllm_defaults probes
    # it, otherwise it is still "usable" and deploy then deletes its venv out
    # from under the registry it just validated.
    retire_legacy_vllm_runtime "$VLLM_PROJECT_DIR"
else
    echo "==> Skipping vLLM setup (--skip-vllm)."
    VLLM_DEPLOY_STATUS="skipped; $VLLM_RELEASE_CHANNEL"
fi

if [[ "$MODELS_CREATED" == "true" ]] || ! sudo test -f "$MODELS_FILE"; then
    generate_models_toml true
else
    generate_models_toml "$REFRESH_MODELS"
fi

configure_vllm_defaults "$MODELS_FILE"

# Drop values earlier deploys wrote. vram_gb stays when no GPU can be queried.
if nvidia-smi -L >/dev/null 2>&1; then
    MIGRATE_SUDO=sudo migrate_vram_gb "$CONFIG_FILE"
fi
MIGRATE_SUDO=sudo migrate_default_context "$MODELS_FILE"
if MIGRATE_SUDO=sudo fit_explicitly_disabled "$CONFIG_FILE"; then
    echo "==> Note: [fit] enabled = false in $CONFIG_FILE; automatic context sizing and load reduction stay off."
fi

if registry_requires_llama_cpp "$MODELS_FILE" && ! llama_server_ready; then
    echo "ERROR: registered GGUF models require a working $LLAMA_SERVER." >&2
    llama_setup_help
    exit 1
fi
if registry_requires_vllm "$MODELS_FILE" && ! registry_vllm_ready "$MODELS_FILE"; then
    vllm_command_probe="$(registry_vllm_command "$MODELS_FILE")"
    vllm_project_probe="$(registry_vllm_project "$MODELS_FILE")"
    echo "ERROR: registered Safetensors models require a working vLLM runtime." >&2
    echo "       vllm_command: $vllm_command_probe" >&2
    echo "       vllm_project: $vllm_project_probe" >&2
    if ! registry_command_resolves "$vllm_command_probe"; then
        echo "       -> '$vllm_command_probe' cannot be executed here (is uv installed at that path?)." >&2
    elif ! registry_project_ready "$vllm_project_probe"; then
        echo "       -> no readable pyproject.toml under the vllm_project directory." >&2
    else
        echo "       -> the uv import probe for vllm failed; the env may be unsynced or broken." >&2
    fi
    echo "       Re-run ./deploy.sh without --skip-vllm (or with --reinstall-vllm)." >&2
    exit 1
fi

write_systemd_unit
sudo systemctl daemon-reload

if ! registry_has_model_candidates "$MODELS_FILE"; then
    echo ""
    model_setup_help "$MODELS_DIR"
    echo ""
    echo "==> Service unit installed but not started (no models yet)."
    echo "    After pulling models: ./deploy.sh --refresh-models"
    print_current_deployment_summary "stopped; no models indexed"
    prompt_cleanup_legacy_installs || true
    exit 0
fi

repair_runtime_ownership

validate_runtime_access || {
    echo "==> FAILED: runtime access validation" >&2
    exit 1
}

echo "==> Enabling and starting service..."
sudo systemctl enable --now gguf-switchboard

# Offer to add the ggs shell alias for the deploying user
SHELL_RC=""
if [[ "${SHELL:-}" == */zsh ]]; then
    SHELL_RC="${HOME}/.zshrc"
elif [[ "${SHELL:-}" == */bash ]]; then
    SHELL_RC="${HOME}/.bashrc"
fi

if [[ -n "$SHELL_RC" ]]; then
    _changed=false

    if ! grep -q "alias ggs='gguf-switchboard'" "$SHELL_RC" 2>/dev/null; then
        read -r -p "Add 'ggs' alias to $SHELL_RC? [Y/n] " REPLY
        REPLY="${REPLY:-Y}"
        if [[ "$REPLY" =~ ^[Yy]$ ]]; then
            echo "" >> "$SHELL_RC"
            echo "# gguf-switchboard shortcut" >> "$SHELL_RC"
            echo "alias ggs='gguf-switchboard'" >> "$SHELL_RC"
            _changed=true
        fi
    fi

    if ! grep -q 'umask 0002' "$SHELL_RC" 2>/dev/null; then
        read -r -p "Add 'umask 0002' to $SHELL_RC? (keeps group-writable new files) [Y/n] " REPLY
        REPLY="${REPLY:-Y}"
        if [[ "$REPLY" =~ ^[Yy]$ ]]; then
            echo "" >> "$SHELL_RC"
            echo "# gguf-switchboard: group-writable files for ggs collaboration" >> "$SHELL_RC"
            echo "umask 0002" >> "$SHELL_RC"
            _changed=true
        fi
    fi

    if [[ "$_changed" == "true" ]]; then
        echo "==> Updated $SHELL_RC (run 'source $SHELL_RC' or open a new terminal)"
    fi
fi

BASE_URL="http://127.0.0.1:9090"

echo "==> Waiting for health check..."
for i in {1..30}; do
    sleep 1
    if curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; then
        if ! systemctl is-active --quiet gguf-switchboard; then
            echo "==> FAILED: service is not active"
            sudo journalctl -u gguf-switchboard -n 100 --no-pager
            exit 1
        fi
        echo ""
        echo "==> Deploy complete."
        echo ""
        echo "  Install dir:   $INSTALL_DIR"
        echo "  Models dir:    $MODELS_DIR"
        echo "  Config:        $CONFIG_FILE"
        echo "  Registry:      $MODELS_FILE"
        echo "  Swagger UI:    ${BASE_URL}/swagger-ui/"
        echo "  Health:        ${BASE_URL}/health"
        echo "  Status:        ${BASE_URL}/status"
        echo ""
        echo "==> Health: $(curl -fsS "${BASE_URL}/health")"
        if command -v jq >/dev/null 2>&1; then
            print_models_from_status "$BASE_URL"
        else
            print_models_from_config "$CONFIG_FILE"
        fi
        check_stray_registries || true
        offer_group_activation
        echo "==> Checklist:"
        print_deploy_checklist
        if [[ "$REFRESH_MODELS" == "true" ]]; then
            echo "==> models.toml was regenerated from disk."
            echo "    Edit aliases / priority in $MODELS_FILE as needed, then:"
            echo "    ggs restart   (or: sudo systemctl restart gguf-switchboard)"
        fi
        print_current_deployment_summary "running"
        prompt_cleanup_legacy_installs || true
        exit 0
    fi
    echo "    waiting... ($i/30)"
done

echo "==> FAILED: service did not become healthy in 30s"
sudo journalctl -u gguf-switchboard -n 100 --no-pager
exit 1
