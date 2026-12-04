#!/usr/bin/env bash

latest_numbered_llama_tag() {
    grep -E '^b[0-9]+$' | sort -Vu | tail -n 1
}

latest_semver_llama_tag() {
    grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -Vu | tail -n 1
}

# Newest-first candidate lists for fallback builds (one tag per line).
# Callers typically pipe `head -n "$LLAMA_MAX_CANDIDATES"` after these.
list_numbered_llama_tags_desc() {
    grep -E '^b[0-9]+$' | sort -Vur
}

list_semver_llama_tags_desc() {
    grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -Vur
}

# True when version $1 is strictly newer than $2 (sort -V comparison).
llama_tag_version_gt() {
    local a="${1:-}" b="${2:-}"
    [[ -n "$a" && -n "$b" && "$a" != "$b" ]] || return 1
    [[ "$(printf '%s\n%s\n' "$a" "$b" | sort -V | head -n 1)" == "$b" ]]
}

llama_update_required() {
    local installed_tag="${1:-}"
    local latest_tag="${2:-}"
    local runtime_ready="${3:-false}"
    [[ "$runtime_ready" != "true" || -z "$installed_tag" || "$installed_tag" != "$latest_tag" ]]
}

latest_stable_vllm_version() {
    local minimum_minor="$1"
    local maximum_minor="$2"
    jq -r --arg minimum "$minimum_minor" --arg maximum "$maximum_minor" '
        .releases
        | to_entries[]
        | select(.key | test("^[0-9]+\\.[0-9]+\\.[0-9]+$"))
        | select(.key | startswith($minimum + "."))
        | select(.key | startswith($maximum + ".") | not)
        | select(any(.value[]; .yanked != true))
        | .key
    ' | sort -V | tail -n 1
}

vllm_update_required() {
    local installed_version="${1:-}"
    local latest_version="${2:-}"
    local runtime_ready="${3:-false}"
    [[ "$runtime_ready" != "true" || -z "$installed_version" || "$installed_version" != "$latest_version" ]]
}
