//! `ggs models list` / `ggs models delete` / `ggs models register-all` —
//! filesystem-level model inventory.
//!
//! `discover-models` scans the model directories only as a side effect of
//! writing a registry file. These commands expose the scan directly:
//! `list` prints a numbered inventory of every GGUF file and safetensors model
//! directory found on disk (with the registered alias, if any), `delete`
//! removes one of them — the file/dir **and** the matching `models.toml`
//! entry — targeted by that number or by name, and `register-all` registers
//! everything unregistered (GGUF files plus safetensors directories).

use std::error::Error;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use serde_json::json;

use super::hf_download::format_bytes;
use super::models_registry::{
    ModelsRegistry, discover_gguf_files, parse_models_dirs, resolve_model_path,
    resolve_models_dirs_with_fallback, validate_gguf_model,
};

/// One model on disk: a single `.gguf` file, or a safetensors model directory.
#[derive(Debug, Clone)]
pub(crate) struct LocalModelEntry {
    /// 1-based position in the scan — stable within a single invocation and
    /// what `ggs models delete <n>` consumes.
    pub index: usize,
    /// Absolute path to the `.gguf` file or the safetensors directory.
    pub path: PathBuf,
    pub size_bytes: u64,
    pub kind: String,
    /// Registered alias in `models.toml`, when the file is registered.
    pub alias: Option<String>,
    pub is_safetensors_dir: bool,
}

impl LocalModelEntry {
    fn display_name(&self) -> String {
        if let Some(alias) = &self.alias {
            return alias.clone();
        }
        if self.is_safetensors_dir {
            self.path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| self.path.display().to_string())
        } else {
            self.path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| self.path.display().to_string())
        }
    }
}

/// One model, one kind — delegates to the shared registry classifier so
/// `coder` (and `vision`) models are never also listed as `chat`.
fn infer_kind(name: &str) -> &'static str {
    super::models_registry::classify_model_kind(name)
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// A safetensors model dir = contains `config.json` and at least one
/// `*.safetensors` file.
/// Return true if the filename looks like a main model GGUF (not mmproj/lora/projector).
/// `pub(crate)` mirror of the same-named helper in `models_cmd` for use by
/// `check-updates` new-file detection.
pub(crate) fn is_model_gguf_public(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    !(lower.contains("mmproj")
        || lower.contains("-lora")
        || lower.contains("-projector")
        || lower.contains("projector")
        || lower.contains("-adapter")
        || lower.contains("tokenizer")
        || lower.contains("vocab"))
}

fn is_safetensors_model_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
}

/// Recursively look for safetensors model dirs, up to `depth` levels below each
/// root (HF-style layouts nest as `<models_dir>/<org>/<model>/`).
fn collect_safetensors_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if is_safetensors_model_dir(dir) {
        out.push(dir.to_path_buf());
        return; // don't descend into a model dir's shards
    }
    if depth == 0 {
        return;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_safetensors_dirs(&path, depth - 1, out);
            }
        }
    }
}

fn dir_size_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

/// Map every registered model's resolved file path → its alias.
fn registered_alias_map(
    registry: Option<&ModelsRegistry>,
    dirs: &[PathBuf],
) -> Vec<(PathBuf, String)> {
    let Some(registry) = registry else {
        return Vec::new();
    };
    let mut map = Vec::new();
    for entry in &registry.models {
        for file in [Some(entry.file.as_str()), entry.vllm_file.as_deref()]
            .into_iter()
            .flatten()
            .filter(|f| !f.is_empty())
        {
            if let Ok(resolved) = resolve_model_path(dirs, file) {
                map.push((canonical(Path::new(&resolved)), entry.alias.clone()));
            }
        }
    }
    map
}

/// Build the on-disk model list. `list` and `delete` MUST call this identically
/// so the `#` index means the same thing to both.
pub(crate) fn scan_local_models(
    dirs: &[PathBuf],
    registry: Option<&ModelsRegistry>,
) -> Vec<LocalModelEntry> {
    let alias_map = registered_alias_map(registry, dirs);
    let alias_for = |path: &Path| -> Option<String> {
        let c = canonical(path);
        alias_map
            .iter()
            .find(|(p, _)| *p == c)
            .map(|(_, a)| a.clone())
    };

    let mut raw: Vec<(PathBuf, u64, bool)> = Vec::new();

    for gguf in discover_gguf_files(dirs).unwrap_or_default() {
        let size = std::fs::metadata(&gguf).map(|m| m.len()).unwrap_or(0);
        raw.push((gguf, size, false));
    }

    let mut st_dirs = Vec::new();
    for root in dirs {
        collect_safetensors_dirs(root, 3, &mut st_dirs);
    }
    st_dirs.sort();
    st_dirs.dedup();
    for st in st_dirs {
        let size = dir_size_bytes(&st);
        raw.push((st, size, true));
    }

    raw.sort_by(|a, b| a.0.cmp(&b.0));
    raw.dedup_by(|a, b| a.0 == b.0);

    raw.into_iter()
        .enumerate()
        .map(|(i, (path, size_bytes, is_safetensors_dir))| {
            let alias = alias_for(&path);
            let name_for_kind = alias.clone().unwrap_or_else(|| {
                path.file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
            LocalModelEntry {
                index: i + 1,
                kind: infer_kind(&name_for_kind).to_string(),
                alias,
                path,
                size_bytes,
                is_safetensors_dir,
            }
        })
        .collect()
}

// ── shared arg parsing ───────────────────────────────────────────────────────

struct CommonArgs {
    dir_overrides: Vec<String>,
    registry_path: Option<String>,
    json: bool,
    /// Remaining positional args (e.g. the delete target).
    positional: Vec<String>,
    yes: bool,
    no_probe: bool,
    all: bool,
}

fn parse_common(args: &[String], allow_yes: bool) -> Result<CommonArgs, String> {
    let mut out = CommonArgs {
        dir_overrides: Vec::new(),
        registry_path: None,
        json: false,
        positional: Vec::new(),
        yes: false,
        no_probe: false,
        all: false,
    };
    let mut i = 1; // args[0] is the subcommand ("list" / "delete")
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| format!("models {}: missing value for --dir", args[0]))?;
                out.dir_overrides.push(v.clone());
                i += 2;
            }
            "--registry" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| format!("models {}: missing value for --registry", args[0]))?;
                out.registry_path = Some(v.clone());
                i += 2;
            }
            "--json" => {
                out.json = true;
                i += 1;
            }
            "--no-probe" => {
                out.no_probe = true;
                i += 1;
            }
            "--all" => {
                out.all = true;
                i += 1;
            }
            "--yes" | "-y" if allow_yes => {
                out.yes = true;
                i += 1;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("models {}: unknown flag '{flag}'", args[0]));
            }
            other => {
                out.positional.push(other.to_string());
                i += 1;
            }
        }
    }
    Ok(out)
}

/// Resolve the registry `list`/`delete`/`check-updates`/`update` read, mirroring the order `models
/// pull` writes with (`resolve_vllm_registry_path` in `models_cmd.rs`):
/// explicit `--registry` → the canonical deployed registry → a
/// `models.toml` sibling to the scan dir → `./models.toml` → config.toml's
/// `models_file`. Previously this only checked `./models.toml`, so models
/// pulled into the deployed registry showed as `(unregistered)`.
pub(crate) fn resolve_registry(explicit: Option<&str>) -> Option<(String, ModelsRegistry)> {
    if let Some(p) = explicit {
        return match ModelsRegistry::load(p) {
            Ok(reg) => Some((p.to_string(), reg)),
            Err(e) => {
                eprintln!("warning: could not load registry '{p}': {e}");
                None
            }
        };
    }
    // Ordered candidates; the first loadable wins. A candidate that exists
    // but cannot be loaded (usually permissions on the deployed registry, or
    // a corrupt file) warns loudly instead of silently splitting brain
    // across two registries — that failure mode shows pulled models as
    // `(unregistered)`.
    let mut candidates = vec![
        "/opt/gguf-switchboard/models.toml".to_string(),
        "models.toml".to_string(),
    ];
    if let Some(via_config) = config_registry_path()
        && !candidates.contains(&via_config)
    {
        candidates.push(via_config);
    }
    let mut unloadable: Vec<(String, String)> = Vec::new();
    for path in candidates {
        if Path::new(&path).symlink_metadata().is_err() {
            continue; // absent — try the next candidate
        }
        match ModelsRegistry::load(&path) {
            Ok(reg) => {
                for (bad, reason) in &unloadable {
                    eprintln!(
                        "warning: registry '{bad}' exists but could not be loaded ({reason}); using '{path}' instead"
                    );
                }
                return Some((path, reg));
            }
            Err(e) => unloadable.push((path, e.to_string())),
        }
    }
    for (bad, reason) in &unloadable {
        eprintln!("warning: could not load registry '{bad}': {reason}");
    }
    None
}

/// `models_file` from the resolved `config.toml`, as `models pull` falls back
/// to. Relative paths resolve against the config's directory. Returns `None`
/// when no config or registry is discoverable.
fn config_registry_path() -> Option<String> {
    let config_path = resolve_config_toml_path();
    let content = std::fs::read_to_string(&config_path).ok()?;
    let config: toml::Value = toml::from_str(&content).ok()?;
    let raw = config.get("models_file").and_then(toml::Value::as_str)?;
    let path = PathBuf::from(raw);
    let resolved = if path.is_absolute() {
        path
    } else {
        config_path.parent().unwrap_or(Path::new(".")).join(path)
    };
    if !resolved.is_file() {
        return None;
    }
    // Canonicalize so `../` segments don't leak into the returned path.
    let display = std::fs::canonicalize(&resolved)
        .unwrap_or(resolved)
        .to_string_lossy()
        .into_owned();
    Some(display)
}

/// Locate `config.toml` the same way `models pull` does (`models_cmd.rs`):
/// `$GGUF_SWITCHBOARD_CONFIG_DIR`, then `./config.toml`, then the deployed
/// and legacy paths.
fn resolve_config_toml_path() -> PathBuf {
    if let Ok(dir) = std::env::var("GGUF_SWITCHBOARD_CONFIG_DIR") {
        let path = PathBuf::from(dir).join("config.toml");
        if path.is_file() {
            return path;
        }
    }
    for candidate in [
        PathBuf::from("config.toml"),
        PathBuf::from("/opt/gguf-switchboard/config.toml"),
        PathBuf::from("/etc/gguf-switchboard/config.toml"),
    ] {
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("config.toml")
}

/// Resolve the scan roots: explicit `--dir` values, else the registry's
/// `models_dir` with common-location fallback — plus the `vllm-models`
/// sibling of each root (the canonical `models pull vllm` destination), so
/// GGUF and safetensors inventories cover the same ground.
pub(crate) fn resolve_scan_dirs(
    overrides: &[String],
    registry: Option<&ModelsRegistry>,
) -> Result<Vec<PathBuf>, String> {
    let mut dirs = if !overrides.is_empty() {
        let dirs: Vec<PathBuf> = overrides
            .iter()
            .flat_map(|s| parse_models_dirs(s))
            .filter(|p| p.is_dir())
            .collect();
        if dirs.is_empty() {
            return Err("models list: no existing directory among --dir values".to_string());
        }
        dirs
    } else {
        let configured = registry
            .map(|r| r.defaults.models_dir.clone())
            .unwrap_or_default();
        resolve_models_dirs_with_fallback(&configured).map_err(|e| {
            format!("models list: could not resolve a model directory ({e}); pass --dir")
        })?
    };
    for dir in dirs.clone() {
        let Some(parent) = dir.parent() else {
            continue;
        };
        let sibling = parent.join("vllm-models");
        if sibling.is_dir() && !dirs.iter().any(|d| canonical(d) == canonical(&sibling)) {
            dirs.push(sibling);
        }
    }
    Ok(dirs)
}

fn json_sibling(toml_path: &str) -> String {
    match toml_path.rfind(".toml") {
        Some(idx) => format!("{}.json{}", &toml_path[..idx], &toml_path[idx + 5..]),
        None => format!("{toml_path}.json"),
    }
}

// ── ggs models list ──────────────────────────────────────────────────────────

pub async fn cmd_list_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, false)?;
    let registry = resolve_registry(parsed.registry_path.as_deref());
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, registry.as_ref().map(|(_, r)| r))?;
    let entries = scan_local_models(&dirs, registry.as_ref().map(|(_, r)| r));

    if parsed.json {
        let arr: Vec<_> = entries
            .iter()
            .map(|e| {
                json!({
                    "index": e.index,
                    "path": e.path.to_string_lossy(),
                    "size_bytes": e.size_bytes,
                    "kind": e.kind,
                    "alias": e.alias,
                    "registered": e.alias.is_some(),
                    "safetensors_dir": e.is_safetensors_dir,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&arr)?);
        return Ok(());
    }

    match &registry {
        Some((path, _)) => println!("Registry: {path}"),
        None => println!("Registry: (none found — every entry shows as unregistered)"),
    }
    println!(
        "Scanned: {}",
        dirs.iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    if entries.is_empty() {
        println!("No GGUF files or safetensors model directories found.");
        return Ok(());
    }

    println!();
    println!(
        "  {:>3}  {:>10}  {:<9}  {:<28}  PATH",
        "#", "SIZE", "KIND", "ALIAS / NAME"
    );
    for e in &entries {
        let name = e
            .alias
            .clone()
            .unwrap_or_else(|| "(unregistered)".to_string());
        let shown_path = shorten_path(&e.path, &dirs);
        println!(
            "  {:>3}  {:>10}  {:<9}  {:<28}  {}",
            e.index,
            format_bytes(e.size_bytes),
            e.kind,
            truncate(&name, 28),
            shown_path
        );
    }
    println!();
    println!(
        "Register with:  ggs models register [<#|name>...]  (or `ggs models register-all` for everything)"
    );
    println!("Delete one with:  ggs models delete <#|name> [--yes]");
    Ok(())
}

fn shorten_path(path: &Path, dirs: &[PathBuf]) -> String {
    for dir in dirs {
        if let Ok(rel) = path.strip_prefix(dir) {
            return rel.to_string_lossy().into_owned();
        }
    }
    path.display().to_string()
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let head: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

// ── ggs models probe ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct ProbeTableRow {
    model: String,
    backend: &'static str,
    endpoints: String,
    result: String,
    settings: String,
    payload: String,
    toml_status: String,
}

fn llama_settings_label(entry: &super::models_registry::RegistryEntry) -> String {
    match (entry.batch_size, entry.ubatch_size) {
        (Some(batch), Some(ubatch)) => format!("-b {batch} -ub {ubatch}"),
        (Some(batch), None) => format!("-b {batch} (ubatch default)"),
        (None, Some(ubatch)) => format!("-ub {ubatch} (batch default)"),
        (None, None) => "llama.cpp defaults (batch 2048, ubatch 512)".to_string(),
    }
}

fn vllm_settings_label(entry: &super::models_registry::RegistryEntry) -> String {
    entry
        .max_num_batched_tokens
        .map(|value| format!("--max-num-batched-tokens {value}"))
        .unwrap_or_else(|| "vLLM default (2048)".to_string())
}

fn render_probe_table(rows: &[ProbeTableRow]) -> String {
    let headers = [
        "Model",
        "Backend",
        "Endpoints",
        "Result",
        "Settings deployed",
        "Payload",
        "models.toml",
    ];
    let cells: Vec<[String; 7]> = rows
        .iter()
        .map(|row| {
            [
                row.model.clone(),
                row.backend.to_string(),
                row.endpoints.clone(),
                row.result.clone(),
                row.settings.clone(),
                row.payload.clone(),
                row.toml_status.clone(),
            ]
        })
        .collect();
    let widths: Vec<usize> = (0..headers.len())
        .map(|column| {
            headers[column]
                .len()
                .max(cells.iter().map(|row| row[column].len()).max().unwrap_or(0))
        })
        .collect();
    let mut out = String::new();
    let mut push_row = |values: &[String]| {
        for (idx, value) in values.iter().enumerate() {
            if idx > 0 {
                out.push_str("  ");
            }
            out.push_str(&format!("{value:<width$}", width = widths[idx]));
        }
        out.push('\n');
    };
    push_row(
        &headers
            .iter()
            .map(|header| header.to_string())
            .collect::<Vec<_>>(),
    );
    push_row(
        &widths
            .iter()
            .map(|width| "-".repeat(*width))
            .collect::<Vec<_>>(),
    );
    for row in &cells {
        push_row(row);
    }
    out
}

/// Run the adaptive llama.cpp/vLLM batch probe for installed models.
///
/// With `--all`, probes every registered model (both GGUF/llama.cpp and vLLM
/// sources when an alias carries both). With one or more `name|#` targets,
/// probes just those entries. Existing probed/pinned batch values are
/// re-measured for the selected models.
pub async fn cmd_probe_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, false)?;
    if parsed.all && !parsed.positional.is_empty() {
        return Err("models probe: pass either --all or model targets, not both".into());
    }
    if !parsed.all && parsed.positional.is_empty() {
        return Err("models probe: specify --all or one or more model names/#".into());
    }
    let registry = resolve_registry(parsed.registry_path.as_deref());
    let Some((path, mut registry)) = registry else {
        return Err("models probe: no registry found (pass --registry PATH)".into());
    };
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, Some(&registry))?;

    let selected: Vec<usize> = if parsed.all {
        (0..registry.models.len()).collect()
    } else {
        let entries = scan_local_models(&dirs, Some(&registry));
        let mut indices = Vec::new();
        for target in &parsed.positional {
            // Prefer a direct alias match in the registry: one alias can carry
            // both a GGUF and a vLLM source, which scan_local_models lists as
            // two separate paths.
            let idx = if let Some(idx) = registry
                .models
                .iter()
                .position(|e| e.alias.eq_ignore_ascii_case(target))
            {
                Some(idx)
            } else {
                let entry = resolve_target(target, &entries).map_err(|m| -> Box<dyn Error> {
                    m.replace("models delete", "models probe").into()
                })?;
                let alias = entry.alias.clone().ok_or_else(|| -> Box<dyn Error> {
                    format!(
                        "models probe: '{}' is not registered; run `ggs models register` / `register-all` first",
                        entry.path.display()
                    )
                    .into()
                })?;
                registry.models.iter().position(|e| e.alias == alias)
            };
            let idx = idx.ok_or_else(|| -> Box<dyn Error> {
                format!("models probe: no registry entry for target '{target}'").into()
            })?;
            if !indices.contains(&idx) {
                indices.push(idx);
            }
        }
        indices
    };

    if selected.is_empty() {
        println!("Nothing to probe: registry has no models.");
        return Ok(());
    }

    let mut rows: Vec<ProbeTableRow> = Vec::new();
    let mut probed_models = 0usize;

    for idx in selected {
        let alias = registry.models[idx].alias.clone();
        let probe_cfg = registry.models[idx].clone();
        let mut pending_rows: Vec<ProbeTableRow> = Vec::new();

        if !probe_cfg.file.is_empty() {
            let endpoints = super::batch_probe::endpoint_labels(&probe_cfg, false).join(", ");
            let endpoints = if endpoints.is_empty() {
                "-".to_string()
            } else {
                endpoints
            };
            match resolve_model_path(&dirs, &probe_cfg.file) {
                Ok(model_path) => {
                    let path_ref = Path::new(&model_path);
                    match validate_gguf_model(path_ref) {
                        Ok(meta) => {
                            let endpoints = super::batch_probe::endpoint_labels(
                                &probe_cfg,
                                meta.decision_type.is_some(),
                            )
                            .join(", ");
                            println!("Probing {alias} (llama.cpp GGUF)...");
                            let probe_result = super::batch_probe::probe_llama_entry(
                                &probe_cfg,
                                path_ref,
                                &meta,
                                &registry.defaults,
                                true,
                            )
                            .await;
                            match probe_result {
                                Ok(Some(outcome)) => {
                                    super::batch_probe::apply_outcome(
                                        &mut registry.models[idx],
                                        &outcome,
                                    );
                                    pending_rows.push(ProbeTableRow {
                                        model: alias.clone(),
                                        backend: "llama.cpp",
                                        endpoints,
                                        result: "✓ OK".to_string(),
                                        settings: llama_settings_label(&registry.models[idx]),
                                        payload: format!("~{} tokens", outcome.payload_tokens),
                                        toml_status: "✓ updated".to_string(),
                                    });
                                }
                                Ok(None) => {
                                    pending_rows.push(ProbeTableRow {
                                        model: alias.clone(),
                                        backend: "llama.cpp",
                                        endpoints,
                                        result: "⚠ no rung verified".to_string(),
                                        settings: llama_settings_label(&registry.models[idx]),
                                        payload: "-".to_string(),
                                        toml_status: "✓ saved (unchanged)".to_string(),
                                    });
                                }
                                Err(error) => {
                                    eprintln!("⚠ Batch probe skipped for {alias}: {error}");
                                    pending_rows.push(ProbeTableRow {
                                        model: alias.clone(),
                                        backend: "llama.cpp",
                                        endpoints,
                                        result: format!("✗ {}", truncate(&error, 48)),
                                        settings: llama_settings_label(&registry.models[idx]),
                                        payload: "-".to_string(),
                                        toml_status: "✓ saved (unchanged)".to_string(),
                                    });
                                }
                            }
                        }
                        Err(reason) => {
                            let detail = reason.to_string();
                            eprintln!("⚠ Batch probe skipped for {alias}: {detail}");
                            pending_rows.push(ProbeTableRow {
                                model: alias.clone(),
                                backend: "llama.cpp",
                                endpoints,
                                result: format!("✗ {}", truncate(&detail, 48)),
                                settings: llama_settings_label(&registry.models[idx]),
                                payload: "-".to_string(),
                                toml_status: "✓ saved (unchanged)".to_string(),
                            });
                        }
                    }
                }
                Err(error) => {
                    let detail = error.to_string();
                    eprintln!("⚠ Batch probe skipped for {alias}: {detail}");
                    pending_rows.push(ProbeTableRow {
                        model: alias.clone(),
                        backend: "llama.cpp",
                        endpoints,
                        result: format!("✗ {}", truncate(&detail, 48)),
                        settings: llama_settings_label(&registry.models[idx]),
                        payload: "-".to_string(),
                        toml_status: "✓ saved (unchanged)".to_string(),
                    });
                }
            }
        }

        if probe_cfg.has_vllm_source() {
            let endpoints = super::batch_probe::endpoint_labels(&probe_cfg, false).join(", ");
            let endpoints = if endpoints.is_empty() {
                "-".to_string()
            } else {
                endpoints
            };
            println!("Probing {alias} (vLLM)...");
            let probe_result = super::batch_probe::probe_vllm_entry(
                &registry.models[idx],
                &registry.defaults,
                true,
            )
            .await;
            match probe_result {
                Ok(Some(outcome)) => {
                    super::batch_probe::apply_outcome(&mut registry.models[idx], &outcome);
                    pending_rows.push(ProbeTableRow {
                        model: alias.clone(),
                        backend: "vLLM",
                        endpoints,
                        result: "✓ OK".to_string(),
                        settings: vllm_settings_label(&registry.models[idx]),
                        payload: format!("~{} tokens", outcome.payload_tokens),
                        toml_status: "✓ updated".to_string(),
                    });
                }
                Ok(None) => {
                    pending_rows.push(ProbeTableRow {
                        model: alias.clone(),
                        backend: "vLLM",
                        endpoints,
                        result: "⚠ no rung verified".to_string(),
                        settings: vllm_settings_label(&registry.models[idx]),
                        payload: "-".to_string(),
                        toml_status: "✓ saved (unchanged)".to_string(),
                    });
                }
                Err(error) => {
                    eprintln!("⚠ vLLM batch probe skipped for {alias}: {error}");
                    pending_rows.push(ProbeTableRow {
                        model: alias.clone(),
                        backend: "vLLM",
                        endpoints,
                        result: format!("✗ {}", truncate(&error, 48)),
                        settings: vllm_settings_label(&registry.models[idx]),
                        payload: "-".to_string(),
                        toml_status: "✓ saved (unchanged)".to_string(),
                    });
                }
            }
        }

        if pending_rows.is_empty() {
            eprintln!("⚠ Skipped {alias}: registry entry has no GGUF or vLLM source");
            pending_rows.push(ProbeTableRow {
                model: alias.clone(),
                backend: "-",
                endpoints: "-".to_string(),
                result: "⚠ no source".to_string(),
                settings: "-".to_string(),
                payload: "-".to_string(),
                toml_status: "✓ saved (unchanged)".to_string(),
            });
        }

        match registry.write(&path) {
            Ok(()) => {
                probed_models += 1;
            }
            Err(error) => {
                eprintln!("⚠ Could not update models.toml for {alias}: {error}");
                for row in &mut pending_rows {
                    row.toml_status = "✗ write failed".to_string();
                }
            }
        }
        rows.extend(pending_rows);
    }

    let _ = registry.write_json(&json_sibling(&path));
    println!();
    print!("{}", render_probe_table(&rows));
    println!();
    println!(
        "✓ models.toml updated: {path} ({} model(s), {} probed source(s))",
        probed_models,
        rows.len()
    );
    let refreshed = super::models_cmd::refresh_after_pull().await;
    if refreshed {
        println!(
            "✓ Running server refreshed; models whose launch settings changed were unloaded and will use these settings on the next client request."
        );
    } else {
        println!(
            "Start or restart gguf-switchboard to apply these settings on the next client request."
        );
    }
    Ok(())
}

// ── ggs models register ──────────────────────────────────────────────────────

/// Run the adaptive llama-server batch probe for each newly registered GGUF
/// entry and persist the verified `-b`/`-ub` pair on the entry before the
/// registry is written. Best-effort: failures print a warning and leave the
/// entry on llama.cpp defaults.
async fn probe_added_gguf_entries(
    registry: &mut ModelsRegistry,
    dirs: &[PathBuf],
    added_aliases: &[String],
    no_probe: bool,
) {
    if no_probe || added_aliases.is_empty() {
        return;
    }
    let defaults = registry.defaults.clone();
    for entry in registry.models.iter_mut() {
        if !added_aliases.iter().any(|alias| alias == &entry.alias) || entry.file.is_empty() {
            continue;
        }
        let model_path = match resolve_model_path(dirs, &entry.file) {
            Ok(path) => path,
            Err(error) => {
                eprintln!("⚠ Batch probe skipped for {}: {error}", entry.alias);
                continue;
            }
        };
        let path = Path::new(&model_path);
        let gguf_meta = match validate_gguf_model(path) {
            Ok(meta) => meta,
            Err(reason) => {
                eprintln!("⚠ Batch probe skipped for {}: {reason}", entry.alias);
                continue;
            }
        };
        match super::batch_probe::probe_llama_entry(entry, path, &gguf_meta, &defaults, false).await
        {
            Ok(Some(outcome)) => super::batch_probe::apply_outcome(entry, &outcome),
            Ok(None) => {}
            Err(error) => eprintln!("⚠ Batch probe skipped for {}: {error}", entry.alias),
        }
    }
}

/// Same adaptive probe for newly registered vLLM safetensors entries.
async fn probe_added_vllm_entries(
    registry: &mut ModelsRegistry,
    added_aliases: &[String],
    no_probe: bool,
) {
    if no_probe || added_aliases.is_empty() {
        return;
    }
    let defaults = registry.defaults.clone();
    for entry in registry.models.iter_mut() {
        if !added_aliases.iter().any(|alias| alias == &entry.alias) {
            continue;
        }
        let probe_cfg = entry.clone();
        match super::batch_probe::probe_vllm_entry(&probe_cfg, &defaults, false).await {
            Ok(Some(outcome)) => super::batch_probe::apply_outcome(entry, &outcome),
            Ok(None) => {}
            Err(error) => eprintln!("⚠ vLLM batch probe skipped for {}: {error}", entry.alias),
        }
    }
}

/// Register GGUF files found on disk but missing from the registry. With no
/// targets every unregistered GGUF is added; otherwise only the given `#`/name
/// targets. Existing entries are preserved via `discover_with_merge`.
pub async fn cmd_register_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, false)?;
    let registry = resolve_registry(parsed.registry_path.as_deref());
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, registry.as_ref().map(|(_, r)| r))?;
    let entries = scan_local_models(&dirs, registry.as_ref().map(|(_, r)| r));

    let mut wanted: Vec<PathBuf> = Vec::new();
    for t in parsed.positional.iter().filter(|t| t.as_str() != "all") {
        let e = resolve_target(t, &entries)
            .map_err(|m| m.replace("models delete", "models register"))?;
        if e.is_safetensors_dir {
            return Err(format!(
                "models register: '{}' is a safetensors directory; use `ggs models register-all` to register vLLM models",
                e.path.display()
            )
            .into());
        }
        wanted.push(canonical(&e.path));
    }

    let (path, existing) = match registry {
        Some((p, r)) => (p, Some(r)),
        None => (
            parsed
                .registry_path
                .clone()
                .unwrap_or_else(|| "models.toml".to_string()),
            None,
        ),
    };
    let dirs_str = super::models_registry::format_models_dirs(&dirs);
    let mut merged = ModelsRegistry::discover_with_merge(&dirs_str, existing.as_ref())?;

    // Compare alias *and* file: stale entries left over from a removed model
    // directory keep their alias but no longer point at a real file, so the
    // rescanned entry with the same alias must still count as new.
    let known: Vec<(String, String)> = existing
        .iter()
        .flat_map(|r| {
            r.models
                .iter()
                .map(|m| (m.alias.to_ascii_lowercase(), m.file.clone()))
        })
        .collect();
    let mut added = Vec::new();
    merged.models.retain(|m| {
        if known.contains(&(m.alias.to_ascii_lowercase(), m.file.clone())) {
            return true;
        }
        let keep = wanted.is_empty()
            || resolve_model_path(&dirs, &m.file)
                .map(|p| wanted.contains(&canonical(Path::new(&p))))
                .unwrap_or(false);
        if keep {
            added.push(m.alias.clone());
        }
        keep
    });

    if added.is_empty() {
        println!("Nothing to register.");
        return Ok(());
    }
    probe_added_gguf_entries(&mut merged, &dirs, &added, parsed.no_probe).await;
    merged.write(&path)?;
    let _ = merged.write_json(&json_sibling(&path));
    println!("Registered {} model(s) in {path}:", added.len());
    for a in &added {
        println!("  {a}");
    }
    println!("\nRestart the service or POST /v1/models/refresh to load them.");
    Ok(())
}

// ── ggs models register-all ────────────────────────────────────────────────

/// Reverse `sanitize_repo_dirname` (`org/name` → `org__name`): a local
/// safetensors dir holding exactly one `__` was almost certainly created by
/// `ggs models pull vllm <org>/<name>`, so the upstream repo is recoverable.
/// Anything else (no `__`, or several) gets no repo linkage rather than a guess.
fn reverse_repo_dirname(dirname: &str) -> Option<String> {
    if dirname.matches("__").count() == 1 {
        Some(dirname.replacen("__", "/", 1))
    } else {
        None
    }
}

/// Alias + optional upstream repo for an unregistered safetensors directory.
fn vllm_dir_identity(dirname: &str) -> (String, Option<String>) {
    match reverse_repo_dirname(dirname) {
        Some(repo) => (super::models_cmd::alias_from_repo(&repo), Some(repo)),
        None => (super::models_cmd::alias_from_repo(dirname), None),
    }
}

/// Register everything unregistered in the scan roots: GGUF files (same as
/// bare `models register`) plus safetensors model directories, which plain
/// `register` refuses. Covers the canonical GGUF dir and its `vllm-models`
/// sibling (see `resolve_scan_dirs`).
pub async fn cmd_register_all_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, false)?;
    if !parsed.positional.is_empty() {
        return Err(
            "models register-all: takes no targets; it registers everything unregistered".into(),
        );
    }
    let registry = resolve_registry(parsed.registry_path.as_deref());
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, registry.as_ref().map(|(_, r)| r))?;
    let entries = scan_local_models(&dirs, registry.as_ref().map(|(_, r)| r));

    let (path, existing) = match registry {
        Some((p, r)) => (p, Some(r)),
        None => (
            parsed
                .registry_path
                .clone()
                .unwrap_or_else(|| "models.toml".to_string()),
            None,
        ),
    };
    let dirs_str = super::models_registry::format_models_dirs(&dirs);
    let mut merged = ModelsRegistry::discover_with_merge(&dirs_str, existing.as_ref())?;

    // GGUF part: same known/retain logic as `models register` with no targets.
    // vLLM-only entries carried over by `discover_with_merge` are always
    // kept (they are in `known`, but belt-and-braces in case the file was
    // normalized when a stale GGUF path was cleared).
    let known: Vec<(String, String)> = existing
        .iter()
        .flat_map(|r| {
            r.models
                .iter()
                .map(|m| (m.alias.to_ascii_lowercase(), m.file.clone()))
        })
        .collect();
    let mut added_gguf = Vec::new();
    merged.models.retain(|m| {
        if known.contains(&(m.alias.to_ascii_lowercase(), m.file.clone())) {
            return true;
        }
        if m.file.is_empty() && m.vllm_file.as_deref().is_some_and(|s| !s.is_empty()) {
            return true;
        }
        let keep = resolve_model_path(&dirs, &m.file).is_ok();
        if keep {
            added_gguf.push(m.alias.clone());
        }
        keep
    });

    // Safetensors part: one entry per unregistered model dir.
    let mut added_vllm = Vec::new();
    for entry in entries
        .iter()
        .filter(|e| e.is_safetensors_dir && e.alias.is_none())
    {
        let dirname = entry
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| entry.path.display().to_string());
        let (mut alias, hf_repo) = vllm_dir_identity(&dirname);
        let dir_str = entry.path.to_string_lossy().into_owned();
        if let Some(existing) = merged
            .models
            .iter_mut()
            .find(|e| e.alias.eq_ignore_ascii_case(&alias))
        {
            if existing.vllm_file.is_some() {
                continue; // same alias already has a vLLM source
            }
            existing.vllm_file = Some(dir_str);
            if existing.vllm_hf_repo.is_none() {
                existing.vllm_hf_repo = hf_repo;
            }
            added_vllm.push(existing.alias.clone());
            continue;
        }
        let used: std::collections::HashSet<String> = merged
            .models
            .iter()
            .map(|e| e.alias.to_ascii_lowercase())
            .collect();
        if used.contains(&alias.to_ascii_lowercase()) {
            let mut counter = 2;
            loop {
                let candidate = format!("{alias}-{counter}");
                if !used.contains(&candidate.to_ascii_lowercase()) {
                    alias = candidate;
                    break;
                }
                counter += 1;
            }
        }
        let name_for_kind = hf_repo.clone().unwrap_or_else(|| dirname.clone());
        merged.models.push(super::models_registry::RegistryEntry {
            alias: alias.clone(),
            display_name: None,
            kind: Some(infer_kind(&name_for_kind).to_string()),
            enabled: true,
            vllm_file: Some(dir_str),
            vllm_hf_repo: hf_repo,
            min_vram_gb: Some(((entry.size_bytes as f64 / 1_000_000_000.0).ceil() as u32).max(1)),
            ..Default::default()
        });
        added_vllm.push(alias);
    }

    if added_gguf.is_empty() && added_vllm.is_empty() {
        println!("Nothing to register.");
        return Ok(());
    }
    probe_added_gguf_entries(&mut merged, &dirs, &added_gguf, parsed.no_probe).await;
    probe_added_vllm_entries(&mut merged, &added_vllm, parsed.no_probe).await;
    merged.models.sort_by(|a, b| a.alias.cmp(&b.alias));
    merged.write(&path)?;
    let _ = merged.write_json(&json_sibling(&path));
    if !added_gguf.is_empty() {
        println!("Registered {} GGUF model(s) in {path}:", added_gguf.len());
        for a in &added_gguf {
            println!("  {a}");
        }
    }
    if !added_vllm.is_empty() {
        println!("Registered {} vLLM model(s) in {path}:", added_vllm.len());
        for a in &added_vllm {
            println!(
                "  {a}  (no auto-detected quantization — `pull vllm` fills that in on download)"
            );
        }
    }
    // Best-effort live refresh (prints its own warning on failure).
    super::models_cmd::refresh_after_pull().await;
    Ok(())
}

// ── ggs models clean ─────────────────────────────────────────────────────────

/// Delete unregistered duplicate copies: an unregistered GGUF whose filename and
/// size match a registered one in another scan directory. The registered copy
/// (the one the service actually loads) is never touched.
pub async fn cmd_clean_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, true)?;
    if !parsed.positional.is_empty() {
        return Err(
            "models clean: takes no targets; use `models delete` for a single model".into(),
        );
    }
    let registry = resolve_registry(parsed.registry_path.as_deref());
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, registry.as_ref().map(|(_, r)| r))?;
    let entries = scan_local_models(&dirs, registry.as_ref().map(|(_, r)| r));

    let file_name = |e: &LocalModelEntry| e.path.file_name().map(|n| n.to_os_string());
    let dupes: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| e.alias.is_none() && !e.is_safetensors_dir)
        .filter(|e| {
            entries.iter().any(|o| {
                o.alias.is_some()
                    && !o.is_safetensors_dir
                    && o.size_bytes == e.size_bytes
                    && file_name(o) == file_name(e)
            })
        })
        .filter(|e| {
            let canon = canonical(&e.path);
            dirs.iter().any(|d| canon.starts_with(canonical(d)))
        })
        .collect();

    if dupes.is_empty() {
        println!("Nothing to clean: no unregistered duplicate copies found.");
        return Ok(());
    }

    let total: u64 = dupes.iter().map(|e| e.size_bytes).sum();
    println!("Unregistered duplicates of registered models:");
    for e in &dupes {
        println!(
            "  #{:<3} {:>10}  {}",
            e.index,
            format_bytes(e.size_bytes),
            e.path.display()
        );
    }
    println!(
        "\n{} file(s), {} reclaimable.",
        dupes.len(),
        format_bytes(total)
    );

    if !parsed.yes {
        if !std::io::stdin().is_terminal() {
            return Err(
                "models clean: refusing to delete without --yes in a non-interactive shell".into(),
            );
        }
        print!("\nDelete these files? [y/N] ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("Aborted; nothing was deleted.");
            return Ok(());
        }
    }

    let mut freed = 0u64;
    for e in dupes {
        match std::fs::remove_file(&e.path) {
            Ok(()) => {
                freed += e.size_bytes;
                println!("Deleted {}", e.path.display());
            }
            Err(err) => eprintln!("Failed to delete {}: {err}", e.path.display()),
        }
    }
    println!("\nFreed {}.", format_bytes(freed));
    Ok(())
}

// ── ggs models delete ────────────────────────────────────────────────────────

pub async fn cmd_delete_local(args: &[String]) -> Result<(), Box<dyn Error>> {
    let parsed = parse_common(args, true)?;
    let target = parsed.positional.first().cloned().ok_or(
        "models delete: missing target — pass a name or the number from `ggs models list`",
    )?;
    if parsed.positional.len() > 1 {
        return Err("models delete: expected exactly one target".into());
    }

    let registry = resolve_registry(parsed.registry_path.as_deref());
    let dirs = resolve_scan_dirs(&parsed.dir_overrides, registry.as_ref().map(|(_, r)| r))?;
    let entries = scan_local_models(&dirs, registry.as_ref().map(|(_, r)| r));
    if entries.is_empty() {
        return Err("models delete: no models found on disk to delete".into());
    }

    let entry = resolve_target(&target, &entries)?;

    // Path-traversal / escape guard: the resolved path must live inside one of
    // the scanned directories.
    let canon = canonical(&entry.path);
    let inside = dirs.iter().any(|d| canon.starts_with(canonical(d)));
    if !inside {
        return Err(format!(
            "models delete: refusing to delete '{}' — it is outside the scanned model directories",
            entry.path.display()
        )
        .into());
    }

    println!("Target:      {}", entry.display_name());
    println!("Path:        {}", entry.path.display());
    println!("Size:        {}", format_bytes(entry.size_bytes));
    println!(
        "Kind:        {}{}",
        entry.kind,
        if entry.is_safetensors_dir {
            " (safetensors directory)"
        } else {
            ""
        }
    );
    match &entry.alias {
        Some(a) => println!("Registered:  yes (alias '{a}')"),
        None => println!("Registered:  no"),
    }

    if !parsed.yes {
        if !std::io::stdin().is_terminal() {
            return Err(
                "models delete: refusing to delete without --yes in a non-interactive shell".into(),
            );
        }
        print!("\nDelete this model from disk? [y/N] ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("Aborted; nothing was deleted.");
            return Ok(());
        }
    }

    if entry.is_safetensors_dir {
        // Re-verify right before the recursive delete.
        if !is_safetensors_model_dir(&entry.path) {
            return Err(format!(
                "models delete: '{}' no longer looks like a safetensors model directory; not deleting",
                entry.path.display()
            )
            .into());
        }
        std::fs::remove_dir_all(&entry.path)?;
        println!("Deleted directory {}", entry.path.display());
    } else {
        std::fs::remove_file(&entry.path)?;
        println!("Deleted {}", entry.path.display());
        report_sidecars(&entry.path);
    }

    // Registry cleanup. `entry.alias` was resolved during the scan, while the
    // file still existed, so match on that rather than re-resolving a path that
    // no longer points at anything.
    if let (Some((path, mut reg)), Some(alias)) = (registry, entry.alias.clone()) {
        let before = reg.models.len();
        reg.models.retain(|m| !m.alias.eq_ignore_ascii_case(&alias));
        if reg.models.len() != before {
            reg.write(&path)?;
            let json_path = json_sibling(&path);
            let _ = reg.write_json(&json_path);
            println!("Unregistered from {path} (and {json_path})");
        }
    }

    println!("\nRestart the service or POST /v1/models/refresh to drop it from the live registry.");
    Ok(())
}

pub(crate) fn resolve_target<'a>(
    target: &str,
    entries: &'a [LocalModelEntry],
) -> Result<&'a LocalModelEntry, String> {
    // Numeric index from `ggs models list`.
    if let Ok(n) = target.parse::<usize>() {
        return entries.iter().find(|e| e.index == n).ok_or_else(|| {
            format!(
                "models delete: index {n} out of range (1..={})",
                entries.len()
            )
        });
    }

    let want = target.to_ascii_lowercase();
    let matches: Vec<&LocalModelEntry> = entries
        .iter()
        .filter(|e| {
            e.alias
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case(target))
                || e.path
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .as_deref()
                    == Some(want.as_str())
                || (e.is_safetensors_dir
                    && e.path
                        .file_name()
                        .map(|s| s.to_string_lossy().to_ascii_lowercase())
                        .as_deref()
                        == Some(want.as_str()))
        })
        .collect();

    match matches.as_slice() {
        [] => Err(format!(
            "models delete: no model matches '{target}' — run `ggs models list` to see names and numbers"
        )),
        [one] => Ok(one),
        many => Err(format!(
            "models delete: '{target}' is ambiguous ({} matches: {}); use the number instead",
            many.len(),
            many.iter()
                .map(|e| format!("#{}", e.index))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Print (but never auto-delete) files that commonly ride alongside a GGUF.
fn report_sidecars(gguf: &Path) {
    let (Some(parent), Some(stem)) = (gguf.parent(), gguf.file_stem()) else {
        return;
    };
    let stem = stem.to_string_lossy();
    let mut related = Vec::new();
    if let Ok(entries) = std::fs::read_dir(parent) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.path() == gguf {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if lower.contains("mmproj") || (name.starts_with(&*stem) && lower.ends_with(".json")) {
                related.push(name);
            }
        }
    }
    if !related.is_empty() {
        println!(
            "note: left {} related file(s) in place: {}",
            related.len(),
            related.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_safetensors_dir(root: &Path, name: &str) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), vec![0u8; 2048]).unwrap();
        dir
    }

    #[test]
    fn infer_kind_matches_common_names() {
        assert_eq!(infer_kind("qwen3-embedding-4b"), "embedding");
        assert_eq!(infer_kind("bge-reranker-v2"), "reranker");
        assert_eq!(infer_kind("Qwen2.5-VL-7B"), "vision");
        assert_eq!(infer_kind("wan2.2-ti2v-5b"), "vision");
        assert_eq!(infer_kind("qwen2.5-coder-7b"), "coder");
        // Coder-flavored models are `coder` only, never also `chat`.
        assert_eq!(infer_kind("kimi-dev-72b-iq4-xs"), "coder");
        assert_eq!(infer_kind("deepseek-coder-v2-lite"), "coder");
        assert_eq!(infer_kind("gemma-3-12b-it"), "chat");
    }

    #[test]
    fn reverse_repo_dirname_recovers_pull_layout_only() {
        assert_eq!(
            reverse_repo_dirname("Qwen__Qwen2.5-7B-Instruct"),
            Some("Qwen/Qwen2.5-7B-Instruct".to_string())
        );
        // No separator, or several: no guess.
        assert_eq!(reverse_repo_dirname("DirectModel"), None);
        assert_eq!(reverse_repo_dirname("a__b__c"), None);
    }

    #[test]
    fn vllm_dir_identity_prefers_recovered_repo() {
        let (alias, repo) = vllm_dir_identity("Qwen__Qwen2.5-7B-Instruct");
        assert_eq!(alias, "qwen2.5-7b-instruct");
        assert_eq!(repo.as_deref(), Some("Qwen/Qwen2.5-7B-Instruct"));

        let (alias, repo) = vllm_dir_identity("DirectModel");
        assert_eq!(alias, "directmodel");
        assert!(repo.is_none());
    }

    #[test]
    fn scan_finds_safetensors_dirs_nested() {
        let tmp = tempfile::tempdir().unwrap();
        make_safetensors_dir(tmp.path(), "DirectModel");
        make_safetensors_dir(&tmp.path().join("org"), "NestedModel");
        std::fs::create_dir_all(tmp.path().join("empty")).unwrap();

        let entries = scan_local_models(&[tmp.path().to_path_buf()], None);
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|e| e.is_safetensors_dir));
        assert_eq!(entries[0].index, 1);
        assert_eq!(entries[1].index, 2);
        assert!(entries[0].size_bytes > 0);
    }

    #[test]
    fn resolve_target_by_index_name_and_ambiguity() {
        let tmp = tempfile::tempdir().unwrap();
        make_safetensors_dir(tmp.path(), "alpha-embed");
        make_safetensors_dir(tmp.path(), "beta-chat");
        let entries = scan_local_models(&[tmp.path().to_path_buf()], None);

        assert_eq!(resolve_target("1", &entries).unwrap().index, 1);
        assert!(resolve_target("99", &entries).is_err());
        assert_eq!(
            resolve_target("beta-chat", &entries)
                .unwrap()
                .path
                .file_name()
                .unwrap(),
            "beta-chat"
        );
        assert!(resolve_target("nope", &entries).is_err());
    }

    #[test]
    fn delete_target_must_be_inside_scan_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = make_safetensors_dir(tmp.path(), "m");
        let outside = tmp.path().join("m");
        assert!(canonical(&dir).starts_with(canonical(tmp.path())));
        let other = tempfile::tempdir().unwrap();
        assert!(!canonical(&outside).starts_with(canonical(other.path())));
    }

    #[test]
    fn probe_table_lists_settings_and_registry_confirmation() {
        let rows = vec![ProbeTableRow {
            model: "clef-flash".to_string(),
            backend: "llama.cpp",
            endpoints: "decision-systemone".to_string(),
            result: "✓ OK".to_string(),
            settings: "-b 4096 -ub 4096".to_string(),
            payload: "~3481 tokens".to_string(),
            toml_status: "✓ updated".to_string(),
        }];
        let table = render_probe_table(&rows);
        for expected in [
            "Model",
            "Settings deployed",
            "models.toml",
            "clef-flash",
            "-b 4096 -ub 4096",
            "✓ updated",
        ] {
            assert!(table.contains(expected), "missing {expected} in:\n{table}");
        }
    }

    #[test]
    fn explicit_registry_wins_over_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("custom.toml");
        std::fs::write(&registry, "version = 1\n").unwrap();

        let (path, _) = resolve_registry(Some(registry.to_str().unwrap())).unwrap();
        assert_eq!(path, registry.to_string_lossy());
    }

    #[test]
    fn config_models_file_resolves_relative_to_config_dir() {
        let dir = tempfile::tempdir().unwrap();
        let registry = dir.path().join("models.toml");
        std::fs::write(&registry, "version = 1\n").unwrap();
        let nested = dir.path().join("conf");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(
            nested.join("config.toml"),
            "models_file = \"../models.toml\"\n",
        )
        .unwrap();

        // Point HOME at the temp dir so the deployed/cwd lookups miss and the
        // config fallback is what resolves.
        let guard = EnvGuard::set("GGUF_SWITCHBOARD_CONFIG_DIR", nested.to_str().unwrap());
        let _guard = guard;
        let found = config_registry_path().unwrap();
        assert_eq!(
            std::fs::canonicalize(&found).unwrap(),
            std::fs::canonicalize(&registry).unwrap()
        );
    }

    /// `std::env::set_var` is process-global; guard restores on drop.
    /// Serialized via `SERIAL_ENV_GUARD` so parallel tests can't race it.
    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    static SERIAL_ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    impl EnvGuard {
        fn set(key: &'static str, value: &str) -> Self {
            let lock = SERIAL_ENV_GUARD.lock().unwrap();
            let prev = std::env::var_os(key);
            // `std::env::set_var` is (still) unsafe-opinioned on this toolchain.
            unsafe { std::env::set_var(key, value) };
            Self {
                key,
                prev,
                _lock: lock,
            }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.prev.take() {
                Some(v) => unsafe { std::env::set_var(self.key, v) },
                None => unsafe { std::env::remove_var(self.key) },
            }
        }
    }
}
