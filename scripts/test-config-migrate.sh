#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=config-migrate-lib.sh
source "$ROOT/scripts/config-migrate-lib.sh"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

assert_file() {
    local expected="$1" file="$2" label="$3"
    if [[ "$(cat "$file")" != "$expected" ]]; then
        echo "$label: unexpected contents:" >&2
        cat "$file" >&2
        exit 1
    fi
}

printf 'bind = "x"\nvram_gb = 12\nauto_ngl = false\n' >"$work/config.toml"
migrate_vram_gb "$work/config.toml" >/dev/null
assert_file $'bind = "x"\nauto_ngl = false' "$work/config.toml" "written vram_gb = 12 removed"

printf 'vram_gb = 8\n' >"$work/config.toml"
migrate_vram_gb "$work/config.toml" >/dev/null
assert_file 'vram_gb = 8' "$work/config.toml" "operator vram_gb kept"

printf 'vram_gb = 12 # capped on purpose\n' >"$work/config.toml"
migrate_vram_gb "$work/config.toml" >/dev/null
assert_file 'vram_gb = 12 # capped on purpose' "$work/config.toml" "annotated vram_gb kept"

printf '[defaults]\ncontext_size = 16384\nngl = 999\n\n[[models]]\ncontext_size = 16384\n' >"$work/models.toml"
migrate_default_context "$work/models.toml" >/dev/null
assert_file $'[defaults]\nngl = 999\n\n[[models]]\ncontext_size = 16384' "$work/models.toml" "only the [defaults] context removed"

printf '[defaults]\ncontext_size = 32768\n' >"$work/models.toml"
migrate_default_context "$work/models.toml" >/dev/null
assert_file $'[defaults]\ncontext_size = 32768' "$work/models.toml" "operator default context kept"

printf '[fit]\nenabled = false\n' >"$work/config.toml"
fit_explicitly_disabled "$work/config.toml"
printf '[fit]\nenabled = true\n[embedding_fit]\nenabled = false\n' >"$work/config.toml"
! fit_explicitly_disabled "$work/config.toml"

printf 'vram_gb = 12\n' >"$work/config.toml"
chmod 640 "$work/config.toml"
migrate_vram_gb "$work/config.toml" >/dev/null
[[ ! -e "$work/config.toml.new" ]]
[[ "$(ls -l "$work/config.toml")" == -rw-r-----* ]]

echo "config migration tests passed"
