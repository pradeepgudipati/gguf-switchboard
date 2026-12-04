#!/usr/bin/env bash
# Removes host-specific values that earlier deploys wrote, so VRAM and context
# are detected at runtime. Only the exact written lines are removed; anything an
# operator changed or annotated is kept. Set MIGRATE_SUDO=sudo for root-owned files.

# _config_rewrite <file> <awk program>; succeeds only when the file changed.
_config_rewrite() {
    local file="$1" program="$2" tmp changed=1
    ${MIGRATE_SUDO:-} test -f "$file" || return 1
    tmp="$(mktemp)"
    if ${MIGRATE_SUDO:-} cat "$file" | awk "$program" >"$tmp" &&
        ! ${MIGRATE_SUDO:-} cmp -s "$tmp" "$file"; then
        # Write a copy (same owner and mode), then rename over the original so
        # an interrupted deploy never leaves a half-written config.
        ${MIGRATE_SUDO:-} cp -p "$file" "$file.new" &&
            ${MIGRATE_SUDO:-} tee "$file.new" <"$tmp" >/dev/null &&
            ${MIGRATE_SUDO:-} mv "$file.new" "$file" && changed=0
    fi
    rm -f "$tmp"
    return "$changed"
}

# Top-level `vram_gb = 12` in config.toml.
migrate_vram_gb() {
    if _config_rewrite "$1" '
        /^[[:space:]]*\[/ { section = 1 }
        !section && /^[[:space:]]*vram_gb[[:space:]]*=[[:space:]]*12[[:space:]]*$/ { next }
        { print }'; then
        echo "==> Removed 'vram_gb = 12' from $1 (VRAM is now detected from the GPUs)."
    fi
}

# `context_size = 16384` inside [defaults] in models.toml.
migrate_default_context() {
    if _config_rewrite "$1" '
        /^[[:space:]]*\[/ { defaults = ($0 ~ /^[[:space:]]*\[defaults\][[:space:]]*$/) }
        defaults && /^[[:space:]]*context_size[[:space:]]*=[[:space:]]*16384[[:space:]]*$/ { next }
        { print }'; then
        echo "==> Removed [defaults] 'context_size = 16384' from $1."
    fi
}

# True when config.toml turns the fit planner off by name.
fit_explicitly_disabled() {
    ${MIGRATE_SUDO:-} cat "$1" 2>/dev/null | awk '
        /^[[:space:]]*\[/ { fit = ($0 ~ /^[[:space:]]*\[fit\][[:space:]]*$/) }
        fit && /^[[:space:]]*enabled[[:space:]]*=[[:space:]]*false([[:space:]]|#|$)/ { found = 1 }
        END { exit !found }'
}
