//! Local .tarkh / .gguf model bundle scanner, 3-tier classifier, curated catalog,
//! auto-companion detector, and safe delete/move manager.
//! Zero external crates.

use crate::ed25519;
use crate::json::{self, Json};
use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

static MOVING_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn unique_tmp_path_for(dst: &Path, suffix: &str) -> PathBuf {
    let fname = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let seq = MOVING_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.{}.{}.{}", fname, std::process::id(), seq, suffix);
    match dst.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileRole {
    PrimaryModel,
    DrafterMtp,
    DrafterDflash2,
    DrafterDspark,
    DrafterEagle3,
    DrafterSelfspec,
    Prefetch,
    VisionMmproj,
    PleTable,
    SteerVector,
}

impl FileRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            FileRole::PrimaryModel => "model",
            FileRole::DrafterMtp => "drafter_mtp",
            FileRole::DrafterDflash2 => "drafter_dflash2",
            FileRole::DrafterDspark => "drafter_dspark",
            FileRole::DrafterEagle3 => "drafter_eagle3",
            FileRole::DrafterSelfspec => "drafter_selfspec",
            FileRole::Prefetch => "prefetch",
            FileRole::VisionMmproj => "vision_mmproj",
            FileRole::PleTable => "ple_table",
            FileRole::SteerVector => "steer_vector",
        }
    }

    pub fn cli_flag(&self) -> Option<&'static str> {
        match self {
            FileRole::DrafterMtp => Some("--draft-model"),
            FileRole::DrafterDflash2 => Some("--dflash2"),
            FileRole::DrafterDspark => Some("--dspark"),
            FileRole::DrafterEagle3 => Some("--eagle3"),
            FileRole::DrafterSelfspec => Some("--selfspec-lora"),
            FileRole::Prefetch => Some("--prefetch-pred"),
            FileRole::VisionMmproj => Some("--mmproj"),
            FileRole::PleTable => Some("--ple-file"),
            FileRole::SteerVector => Some("--steer"),
            FileRole::PrimaryModel => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BundleFile {
    pub name: String,
    pub path: PathBuf,
    pub role: FileRole,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ModelBundle {
    pub primary_path: PathBuf,
    pub name: String,
    pub file_name: String,
    pub format: &'static str,
    pub tarkh_tier: &'static str,
    pub drafter_kind: Option<&'static str>,
    pub dir: PathBuf,
    pub primary_size_bytes: u64,
    pub total_size_bytes: u64,
    pub files: Vec<BundleFile>,
    pub badges: Vec<String>,
    pub drafter_path: Option<PathBuf>,
    pub drafter_flag: Option<&'static str>,
    pub mmproj_path: Option<PathBuf>,
    pub prefetch_path: Option<PathBuf>,
    pub ple_path: Option<PathBuf>,
    pub steer_path: Option<PathBuf>,
    pub in_models_dir: bool,
}

#[derive(Debug, Clone, Default)]
pub struct AutoCompanions {
    pub drafter: Option<(&'static str, PathBuf)>,
    pub mmproj: Option<PathBuf>,
    pub prefetch: Option<PathBuf>,
    pub ple: Option<PathBuf>,
    pub steer: Option<PathBuf>,
}

pub fn classify_filename(name: &str) -> Option<FileRole> {
    let low = name.to_ascii_lowercase();
    if low.ends_with(".steer") {
        return Some(FileRole::SteerVector);
    }
    if low.ends_with(".dspk") {
        return Some(FileRole::DrafterDspark);
    }
    if low.ends_with(".ple") {
        return Some(FileRole::PleTable);
    }
    if low.ends_with(".tarkh") {
        if low.contains("_ple.")
            || low.contains("-ple.")
            || low.starts_with("ple_")
            || low.starts_with("ple-")
            || low.ends_with("_ple.tarkh")
            || low.ends_with("-ple.tarkh")
        {
            return Some(FileRole::PleTable);
        }
        return Some(FileRole::PrimaryModel);
    }
    if low.ends_with(".gguf") {
        if low.starts_with("mmproj")
            || low.contains("-mmproj")
            || low.contains("_mmproj")
            || (low.contains("minicpm") && low.contains("vision"))
        {
            return Some(FileRole::VisionMmproj);
        }
        if low.contains("dspark") {
            return Some(FileRole::DrafterDspark);
        }
        if low.starts_with("mtp-") || low.starts_with("mtp_") || low.contains("-mtp-") || low.contains("_mtp_") {
            return Some(FileRole::DrafterMtp);
        }
        if low.contains("selfspec") {
            return Some(FileRole::DrafterSelfspec);
        }
        return Some(FileRole::PrimaryModel);
    }
    if low.ends_with(".pack") {
        if low.contains("dspark") {
            return Some(FileRole::DrafterDspark);
        }
        if low.contains("dflash2") || low.contains("df2") || low.contains("-5l-") {
            return Some(FileRole::DrafterDflash2);
        }
        if low.contains("eagle3") {
            return Some(FileRole::DrafterEagle3);
        }
        if low.contains("selfspec") {
            return Some(FileRole::DrafterSelfspec);
        }
    }
    if low.ends_with(".bin") {
        if low.contains("dspark") {
            return Some(FileRole::DrafterDspark);
        }
        if low.contains("eagle3") {
            return Some(FileRole::DrafterEagle3);
        }
    }
    if low.ends_with(".safetensors") && low.contains("prefetch") {
        return Some(FileRole::Prefetch);
    }
    None
}

pub fn detect_model_format(name_or_path: &str) -> &'static str {
    let low = name_or_path.trim().to_ascii_lowercase();
    if low.ends_with(".tarkh") {
        "tarkh"
    } else if low.ends_with(".gguf") {
        "gguf"
    } else if low.contains(".tarkh") {
        "tarkh"
    } else {
        "gguf"
    }
}

fn is_generic_dir_name(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    low.is_empty()
        || matches!(
            low.as_str(),
            "models"
                | "model"
                | "gguf"
                | "tarkh"
                | "models_root"
                | "models_moved"
                | "downloads"
                | "download"
                | "tmp"
                | "temp"
                | "home"
                | "root"
                | "local"
                | "share"
                | "var"
        )
}

fn is_generic_model_filename(name: &str) -> bool {
    let low = name.trim().to_ascii_lowercase();
    matches!(
        low.as_str(),
        "model"
            | "model.tarkh"
            | "model.gguf"
            | "weights"
            | "weights.tarkh"
            | "weights.gguf"
    )
}

/// Resolves a clean display name for a local model file.
/// If the file itself is generically named (`model.tarkh`, `model.gguf`, `model`),
/// uses its immediate parent directory name (e.g. `Qwen4-35B-A3B-Tarkh-v2`) instead of `"model"`.
pub fn resolve_display_name(primary_path: &Path, raw_filename: &str) -> String {
    let trimmed = raw_filename.trim();
    if is_generic_model_filename(trimmed) {
        if let Some(parent_name) = primary_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
        {
            let clean = parent_name.trim();
            if !is_generic_dir_name(clean) {
                return clean.to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Resolves a clean display name from an arbitrary model ID or path string (e.g. from upstream `/v1/models`).
pub fn resolve_display_name_str(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let p = Path::new(trimmed);
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(trimmed);
    resolve_display_name(p, fname)
}

/// Classifies any model into Tarkh's unified 3-tier hierarchy:
/// - `"tarkh_native"` : Native `.tarkh` fastest TARKH-VQ engine models (Tier 1)
/// - `"tarkh_sauce"`  : Tarkh-tuned quantizations & speculative GGUF packages (Tier 2)
/// - `"gguf_standard"`: Generic / standard community GGUF models (Tier 3)
pub fn classify_tarkh_tier(
    format: &str,
    display_name: &str,
    file_name: &str,
    extra_meta: &str,
    has_drafter_or_prefetch: bool,
) -> &'static str {
    let fmt = format.trim().to_ascii_lowercase();
    if fmt == "tarkh" {
        return "tarkh_native";
    }
    let f_low = file_name.trim().to_ascii_lowercase();
    if f_low.ends_with(".tarkh") {
        return "tarkh_native";
    }
    if has_drafter_or_prefetch {
        return "tarkh_sauce";
    }
    let hay = format!(
        "{} {} {}",
        display_name.to_ascii_lowercase(),
        f_low,
        extra_meta.to_ascii_lowercase()
    );
    const SAUCE_TOKENS: &[&str] = &[
        "tarkh",
        "rco",
        "gsq",
        "boost",
        "apex",
        "super20",
        "turbo20",
        "ultra20",
        "quanta",
        "rtorney",
        "dflash2",
        "dflash",
        "dspark",
        "eagle3",
        "eagle-3",
        "selfspec",
        "symq2",
        "perblockpv",
        "prism-max",
        "distillv5",
        "qat-v5",
    ];
    if SAUCE_TOKENS.iter().any(|tok| hay.contains(tok)) {
        return "tarkh_sauce";
    }
    "gguf_standard"
}

pub fn tier_rank(tier: &str) -> u8 {
    match tier {
        "tarkh_native" => 1,
        "tarkh_sauce" => 2,
        _ => 3,
    }
}

pub fn drafter_flag_for_path(path: &str) -> &'static str {
    let name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    match classify_filename(name) {
        Some(role) => role.cli_flag().unwrap_or("--draft-model"),
        None => {
            let low = name.to_ascii_lowercase();
            if low.contains("dflash2") || low.contains("df2") {
                "--dflash2"
            } else if low.contains("eagle3") {
                "--eagle3"
            } else if low.contains("dspark") {
                "--dspark"
            } else if low.contains("selfspec") {
                "--selfspec-lora"
            } else {
                "--draft-model"
            }
        }
    }
}

pub fn detect_family(name: &str) -> &'static str {
    let low = name.to_ascii_lowercase();
    if low.contains("qwen4")
        || low.contains("qwen-4")
        || low.contains("qwen_4")
        || ((low.contains("qwen3.5") || low.contains("qwen3_5")) && low.contains("35b"))
    {
        "qwen4"
    } else if low.contains("qwen3.5") || low.contains("qwen3_5") {
        "qwen35"
    } else if low.contains("qwen3") || low.contains("qwen-3") {
        "qwen3"
    } else if low.contains("minicpm-o")
        || low.contains("minicpm_o")
        || low.contains("minicpmo")
    {
        "minicpm-o"
    } else if low.contains("minicpm5")
        || low.contains("minicpm-5")
        || low.contains("minicpm_5")
        || low.contains("minicpm")
    {
        "minicpm5"
    } else if low.contains("nanbeige") {
        "nanbeige"
    } else if low.contains("inkling") {
        "inkling"
    } else if low.contains("tarkh-agent") || low.contains("tarkh_agent") {
        "tarkh-agent"
    } else if low.contains("gemma") {
        "gemma"
    } else if low.contains("deepseek") {
        "deepseek"
    } else if low.contains("mistral") {
        "mistral"
    } else if low.contains("phi") {
        "phi"
    } else {
        ""
    }
}

/// Returns true for MiniCPM-o 5.5 HQ tiers (`v2-L` 13.93 GiB / `v2-XL` 22.66 GiB),
/// which should preserve full native K=8 MoE routing instead of compact-tier K=6 renorm.
pub fn is_minicpm_o_hq_tier(model_path: &str) -> bool {
    let base = Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model_path)
        .to_ascii_lowercase();
    if base.contains("-v2-l.")
        || base.contains("_v2_l.")
        || base.contains("-v2-xl.")
        || base.contains("_v2_xl.")
        || base.ends_with("-l.tarkh")
        || base.ends_with("_l.tarkh")
        || base.ends_with("-xl.tarkh")
        || base.ends_with("_xl.tarkh")
        || base.contains("-l-hq")
        || base.contains("-xl-hq")
    {
        return true;
    }
    fs::metadata(model_path)
        .map(|m| m.len() >= 12_348_030_976)
        .unwrap_or(false)
}

fn normalized_stem(name: &str) -> String {
    let low = name.to_ascii_lowercase();
    let stripped = low
        .trim_start_matches("mtp-")
        .trim_start_matches("mtp_")
        .trim_start_matches("mmproj-")
        .trim_start_matches("mmproj_");
    stripped
        .split('.')
        .next()
        .unwrap_or(stripped)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn is_tarkh_only_companion(role: FileRole, comp_name: &str) -> bool {
    let low = comp_name.to_ascii_lowercase();
    if role == FileRole::PleTable
        || low.ends_with(".tarkh")
        || low.ends_with(".ple")
        || low.ends_with(".dspk")
    {
        return true;
    }
    if matches!(
        role,
        FileRole::DrafterDflash2 | FileRole::DrafterDspark | FileRole::DrafterEagle3
    ) && (low.contains("tarkh-v2")
        || low.contains("tarkh_v2")
        || low.contains("tarkh-v1")
        || low.contains("tarkh_v1")
        || low.contains("tarkh-sel")
        || low.contains("tarkh_sel")
        || low.contains("tarkh-q4")
        || low.contains("tarkh_q4")
        || low.contains("-tarkh.")
        || low.contains("_tarkh.")
        || low.contains("apex20")
        || low.contains("turbo20")
        || low.contains("ultra20"))
    {
        return true;
    }
    false
}

fn is_gguf_only_companion(role: FileRole, comp_name: &str) -> bool {
    let low = comp_name.to_ascii_lowercase();
    matches!(
        role,
        FileRole::DrafterMtp | FileRole::DrafterSelfspec | FileRole::Prefetch
    ) || (low.ends_with(".gguf")
        && role != FileRole::VisionMmproj
        && role != FileRole::DrafterDspark)
}

fn companion_matches_primary(
    comp_name: &str,
    comp_role: FileRole,
    prim_name: &str,
    is_tarkh: bool,
    allow_single_primary_wildcard: bool,
) -> bool {
    if !is_tarkh && is_tarkh_only_companion(comp_role, comp_name) {
        return false;
    }
    if is_tarkh && is_gguf_only_companion(comp_role, comp_name) {
        return false;
    }
    let cf = detect_family(comp_name);
    let pf = detect_family(prim_name);
    if !cf.is_empty() && !pf.is_empty() {
        return cf == pf;
    }
    if !cf.is_empty() && pf.is_empty() {
        return false;
    }
    if allow_single_primary_wildcard {
        return true;
    }
    let cs = normalized_stem(comp_name);
    let ps = normalized_stem(prim_name);
    let prefix_len = cs
        .bytes()
        .zip(ps.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    prefix_len >= 5
}

fn is_zero_pruned_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    if low.contains("unpruned") || low.contains("0pct") || low.contains("0%") {
        return true;
    }
    if low.contains("pruned") || low.contains("reap") {
        return false;
    }
    low.contains("256e")
        || low.contains("160e")
        || low.contains("prism-max")
        || low.contains("nanbeige")
}

fn is_allowed_model_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("tarkh" | "gguf" | "pack" | "dspk" | "safetensors" | "bin" | "steer")
    )
}

fn should_skip_model_subdir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target" | "node_modules" | "build" | "dist" | "out" | "__pycache__" | "venv"
        )
}

pub fn candidate_scan_dirs(models_dir: &str, workspace: &Path, quanta_model: &str) -> Vec<PathBuf> {
    let mut raw: Vec<PathBuf> = Vec::new();
    if !models_dir.trim().is_empty() {
        raw.push(PathBuf::from(models_dir.trim()));
    }
    if !quanta_model.trim().is_empty() {
        let qp = Path::new(quanta_model.trim());
        if qp.is_dir() {
            raw.push(qp.to_path_buf());
        } else if let Some(parent) = qp.parent() {
            if !parent.as_os_str().is_empty() {
                raw.push(parent.to_path_buf());
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        raw.push(PathBuf::from(home).join("models"));
    }
    raw.push(PathBuf::from("./models"));
    raw.push(workspace.join("models"));

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    for dir in raw {
        if !dir.is_dir() {
            continue;
        }
        let canon = fs::canonicalize(&dir).unwrap_or(dir);
        if seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    out
}

fn read_dir_classified(dir: &Path) -> (Vec<BundleFile>, Vec<BundleFile>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (Vec::new(), Vec::new());
    };
    let mut primaries: Vec<BundleFile> = Vec::new();
    let mut companions: Vec<BundleFile> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(role) = classify_filename(&name) else {
            continue;
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let canon = fs::canonicalize(&path).unwrap_or(path);
        let bf = BundleFile {
            name,
            path: canon,
            role,
            size_bytes,
        };
        if role == FileRole::PrimaryModel {
            primaries.push(bf);
        } else {
            companions.push(bf);
        }
    }

    primaries.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    companions.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    (primaries, companions)
}

fn drafter_lang_bonus_with_env(fname: &str, explicit_lang: Option<&str>) -> Option<u8> {
    let low = fname.to_ascii_lowercase();
    let known = ["fr", "en", "es", "de", "ja", "zh"];
    let tag = known.iter().copied().find(|l| {
        low.contains(&format!("-{l}-8k"))
            || low.contains(&format!("-{l}-12k"))
            || low.contains(&format!("-{l}-s8k"))
            || low.contains(&format!("-{l}.pack"))
    });
    match (tag, explicit_lang) {
        (Some(t), Some(req)) if t == req => Some(10),
        (Some(_), Some(_)) => None,
        (None, _) => Some(5),      // official multilingual+code drafter (default)
        (Some(_), None) => Some(0), // fallback only if no official general drafter exists
    }
}

fn tarkh_drafter_version_bonus(fname: &str, is_tarkh: bool) -> u8 {
    let low = fname.to_ascii_lowercase();
    if is_tarkh {
        if low.ends_with(".dspk") || low.contains("dspark") {
            let ext_base: u8 = if low.ends_with(".dspk") {
                80
            } else if low.ends_with(".pack") {
                60
            } else {
                40
            };
            let tier_add: u8 = if low.contains("hot24k") {
                20
            } else if low.contains("hot16k") {
                15
            } else if low.contains("d2t12k") {
                10
            } else {
                0
            };
            return ext_base + tier_add;
        }
        if low.ends_with(".pack")
            && (low.contains("prexon-v9")
                || low.contains("prexon_v9")
                || low.contains("tarkh-sel")
                || low.contains("tarkh_sel")
                || low.contains("v2.6")
                || low.contains("v2_6"))
        {
            55
        } else if low.ends_with(".pack")
            && (low.contains("tarkh-v2.5") || low.contains("tarkh_v2.5") || low.contains("v2.5"))
        {
            40
        } else if low.ends_with(".pack")
            && (low.contains("tarkh-v2.1") || low.contains("tarkh_v2.1") || low.contains("v21-onpolicy"))
        {
            25
        } else if low.ends_with(".pack") && (low.contains("tarkh-v2") || low.contains("tarkh_v2")) {
            20
        } else if low.ends_with(".pack")
            && (low.contains("tarkh-v1")
                || low.contains("tarkh_v1")
                || low.contains("-tarkh.")
                || low.contains("_tarkh.")
                || low.contains("apex20")
                || low.contains("turbo20")
                || low.contains("ultra20"))
        {
            10
        } else if low.ends_with(".pack") {
            4
        } else {
            1
        }
    } else if low.ends_with(".gguf") {
        4
    } else {
        2
    }
}

fn drafter_kind_for_flag(flag: &'static str) -> Option<&'static str> {
    match flag {
        "--dflash2" => Some("DFLASH-2"),
        "--dspark" => Some("DSpark-Q4"),
        "--eagle3" => Some("EAGLE-3"),
        "--draft-model" => Some("MTP"),
        "--selfspec-lora" => Some("SELF-SPEC"),
        _ => None,
    }
}

struct SelectedCompanions {
    matched_same_dir: Vec<BundleFile>,
    drafter: Option<(&'static str, PathBuf)>,
    mmproj: Option<PathBuf>,
    prefetch: Option<PathBuf>,
    ple: Option<PathBuf>,
    steer: Option<PathBuf>,
    has_mtp: bool,
    has_df2: bool,
    has_dspark: bool,
    has_e3: bool,
    has_selfspec: bool,
}

fn select_companions_for_primary(
    display_name: &str,
    is_tarkh: bool,
    same_dir_primaries: usize,
    candidates: &[(BundleFile, bool)], // (companion, is_same_dir)
) -> SelectedCompanions {
    // Prefer official multilingual+code drafters by default so non-chat workloads
    // never regress; only prioritize a language-specific pack if TARKH_DRAFTER_LANG is explicitly set.
    let explicit_lang = std::env::var("TARKH_DRAFTER_LANG")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .map(|v| v.chars().take(2).collect::<String>());
    let prim_family = detect_family(display_name);

    let mut matched_same_dir = Vec::new();
    // Priority tuple: (lang_bonus, role_prio, version_bonus, same_dir_bonus)
    let mut best_drafter: Option<((u8, u8, u8, u8), &'static str, PathBuf)> = None;
    let mut mmproj: Option<(bool, PathBuf)> = None;
    let mut prefetch: Option<(bool, PathBuf)> = None;
    let mut ple: Option<(bool, PathBuf)> = None;
    let mut steer: Option<(bool, PathBuf)> = None;
    let mut has_mtp = false;
    let mut has_df2 = false;
    let mut has_dspark = false;
    let mut has_e3 = false;
    let mut has_selfspec = false;

    for (comp, is_same_dir) in candidates {
        let allow_wildcard = *is_same_dir && same_dir_primaries == 1;
        if !companion_matches_primary(&comp.name, comp.role, display_name, is_tarkh, allow_wildcard)
        {
            continue;
        }
        if *is_same_dir {
            matched_same_dir.push(comp.clone());
        }
        let sd_bonus: u8 = if *is_same_dir { 1 } else { 0 };
        let ver_bonus = tarkh_drafter_version_bonus(&comp.name, is_tarkh);
        match comp.role {
            FileRole::DrafterMtp => {
                has_mtp = true;
                let role_prio = if !is_tarkh && prim_family == "qwen4" { 5 } else { 4 };
                let prio = (5, role_prio, ver_bonus, sd_bonus);
                if best_drafter.as_ref().map(|(p, _, _)| prio > *p).unwrap_or(true) {
                    best_drafter = Some((prio, "--draft-model", comp.path.clone()));
                }
            }
            FileRole::DrafterDflash2 => {
                if let Some(lang_bonus) =
                    drafter_lang_bonus_with_env(&comp.name, explicit_lang.as_deref())
                {
                    has_df2 = true;
                    // For MiniCPM5 & MiniCPM-o 5.5 .tarkh, Official DSpark-Q4 > EAGLE-3 > DFLASH-2
                    let role_prio = if is_tarkh && (prim_family == "minicpm5" || prim_family == "minicpm-o") { 2 } else { 4 };
                    let prio = (lang_bonus, role_prio, ver_bonus, sd_bonus);
                    if best_drafter.as_ref().map(|(p, _, _)| prio > *p).unwrap_or(true) {
                        best_drafter = Some((prio, "--dflash2", comp.path.clone()));
                    }
                }
            }
            FileRole::DrafterDspark => {
                if let Some(lang_bonus) =
                    drafter_lang_bonus_with_env(&comp.name, explicit_lang.as_deref())
                {
                    has_dspark = true;
                    let role_prio = if is_tarkh && (prim_family == "minicpm5" || prim_family == "minicpm-o") { 6 } else { 3 };
                    let prio = (lang_bonus, role_prio, ver_bonus, sd_bonus);
                    if best_drafter.as_ref().map(|(p, _, _)| prio > *p).unwrap_or(true) {
                        best_drafter = Some((prio, "--dspark", comp.path.clone()));
                    }
                }
            }
            FileRole::DrafterEagle3 => {
                if let Some(lang_bonus) =
                    drafter_lang_bonus_with_env(&comp.name, explicit_lang.as_deref())
                {
                    has_e3 = true;
                    let role_prio = if is_tarkh && prim_family == "minicpm5" { 4 } else { 2 };
                    let prio = (lang_bonus, role_prio, ver_bonus, sd_bonus);
                    if best_drafter.as_ref().map(|(p, _, _)| prio > *p).unwrap_or(true) {
                        best_drafter = Some((prio, "--eagle3", comp.path.clone()));
                    }
                }
            }
            FileRole::DrafterSelfspec => {
                has_selfspec = true;
                let prio = (5, 1, ver_bonus, sd_bonus);
                if best_drafter.as_ref().map(|(p, _, _)| prio > *p).unwrap_or(true) {
                    best_drafter = Some((prio, "--selfspec-lora", comp.path.clone()));
                }
            }
            FileRole::VisionMmproj => {
                let mm_score = |p: &Path, sd: bool| -> (u8, u8, u8) {
                    let low = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                    let pad32 = if low.contains("pad32") { 2 } else { 0 };
                    let q8 = if low.contains("q8_0") || low.contains("q8") { 1 } else { 0 };
                    (if sd { 1 } else { 0 }, pad32, q8)
                };
                let cur_sc = mm_score(&comp.path, *is_same_dir);
                let better = mmproj
                    .as_ref()
                    .map(|(prev_sd, prev_p)| cur_sc > mm_score(prev_p, *prev_sd))
                    .unwrap_or(true);
                if better {
                    mmproj = Some((*is_same_dir, comp.path.clone()));
                }
            }
            FileRole::Prefetch => {
                let better = prefetch
                    .as_ref()
                    .map(|(prev_sd, _)| *is_same_dir && !*prev_sd)
                    .unwrap_or(true);
                if better {
                    prefetch = Some((*is_same_dir, comp.path.clone()));
                }
            }
            FileRole::PleTable => {
                let better = ple
                    .as_ref()
                    .map(|(prev_sd, _)| *is_same_dir && !*prev_sd)
                    .unwrap_or(true);
                if better {
                    ple = Some((*is_same_dir, comp.path.clone()));
                }
            }
            FileRole::SteerVector => {
                let better = steer
                    .as_ref()
                    .map(|(prev_sd, _)| *is_same_dir && !*prev_sd)
                    .unwrap_or(true);
                if better {
                    steer = Some((*is_same_dir, comp.path.clone()));
                }
            }
            FileRole::PrimaryModel => {}
        }
    }

    SelectedCompanions {
        matched_same_dir,
        drafter: best_drafter.map(|(_, flag, p)| (flag, p)),
        mmproj: mmproj.map(|(_, p)| p),
        prefetch: prefetch.map(|(_, p)| p),
        ple: ple.map(|(_, p)| p),
        steer: steer.map(|(_, p)| p),
        has_mtp,
        has_df2,
        has_dspark,
        has_e3,
        has_selfspec,
    }
}

fn companion_search_dirs_for_model(model_path: &Path) -> Vec<(PathBuf, bool)> {
    let Some(dir) = model_path.parent() else {
        return Vec::new();
    };
    if !dir.is_dir() {
        return Vec::new();
    }
    let mut out: Vec<(PathBuf, bool)> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut push_dir = |p: PathBuf, is_same_dir: bool| {
        if !p.is_dir() {
            return;
        }
        let canon = fs::canonicalize(&p).unwrap_or(p);
        if seen.insert(canon.clone()) {
            out.push((canon, is_same_dir));
        }
    };

    push_dir(dir.to_path_buf(), true);
    push_dir(dir.join("drafters"), false);

    if let Some(parent) = dir.parent() {
        // Avoid scanning filesystem root `/`
        if parent.parent().is_some() {
            push_dir(parent.to_path_buf(), false);
            push_dir(parent.join("drafters"), false);
        }
    }
    out
}

fn scan_single_dir(dir: &Path, canon_models_dir: Option<&Path>) -> Vec<ModelBundle> {
    let (primaries, companions) = read_dir_classified(dir);
    let total_prim = primaries.len();
    let same_dir_candidates: Vec<(BundleFile, bool)> =
        companions.into_iter().map(|c| (c, true)).collect();
    let mut bundles = Vec::with_capacity(total_prim);

    for prim in primaries {
        let display_name = resolve_display_name(&prim.path, &prim.name);
        let format = detect_model_format(&prim.name);
        let is_tarkh = format == "tarkh";
        let sel = select_companions_for_primary(
            &display_name,
            is_tarkh,
            total_prim,
            &same_dir_candidates,
        );

        let mut files = vec![prim.clone()];
        let mut total_size = prim.size_bytes;
        for c in sel.matched_same_dir {
            total_size = total_size.saturating_add(c.size_bytes);
            files.push(c);
        }

        let (drafter_flag, drafter_path) = match sel.drafter {
            Some((flag, p)) => (Some(flag), Some(p)),
            None => (None, None),
        };
        let drafter_kind = drafter_flag.and_then(drafter_kind_for_flag);
        let has_drafter_or_prefetch = drafter_kind.is_some() || sel.prefetch.is_some();
        let tarkh_tier = classify_tarkh_tier(
            format,
            &display_name,
            &prim.name,
            "",
            has_drafter_or_prefetch,
        );

        let mut badges = Vec::new();
        if is_zero_pruned_name(&display_name) {
            badges.push("0%-pruned".to_string());
        }
        if sel.has_mtp {
            badges.push("MTP".to_string());
        }
        if sel.has_df2 {
            badges.push("DFlash2".to_string());
        }
        if sel.has_dspark {
            badges.push("DSpark-Q4".to_string());
        }
        if sel.has_e3 {
            badges.push("EAGLE-3".to_string());
        }
        if sel.has_selfspec {
            badges.push("Self-Spec".to_string());
        }
        if sel.has_mtp || sel.has_df2 || sel.has_dspark || sel.has_e3 || sel.has_selfspec {
            badges.push("drafter".to_string());
        }
        if sel.mmproj.is_some() {
            badges.push("vision".to_string());
        }
        if sel.prefetch.is_some() {
            badges.push("prefetch".to_string());
        }
        if sel.steer.is_some() {
            badges.push("steer".to_string());
        }

        let in_models_dir = canon_models_dir
            .map(|root| prim.path.starts_with(root))
            .unwrap_or(false);

        bundles.push(ModelBundle {
            primary_path: prim.path,
            name: display_name,
            file_name: prim.name,
            format,
            tarkh_tier,
            drafter_kind,
            dir: dir.to_path_buf(),
            primary_size_bytes: prim.size_bytes,
            total_size_bytes: total_size,
            files,
            badges,
            drafter_path,
            drafter_flag,
            mmproj_path: sel.mmproj,
            prefetch_path: sel.prefetch,
            ple_path: sel.ple,
            steer_path: sel.steer,
            in_models_dir,
        });
    }

    bundles
}

pub fn scan_local_bundles(
    models_dir: &str,
    workspace: &Path,
    quanta_model: &str,
) -> (Vec<PathBuf>, Vec<ModelBundle>) {
    let root_dirs = candidate_scan_dirs(models_dir, workspace, quanta_model);
    let canon_models_dir = if !models_dir.trim().is_empty() {
        fs::canonicalize(models_dir.trim()).ok()
    } else {
        None
    };

    // Expand each root directory to include its immediate non-hidden model subdirectories
    // (e.g. ~/models/Qwen4-35B-A3B-Tarkh-v2/model.tarkh or ~/models/nanbeige43-3b/*.gguf).
    let mut scan_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    for d in &root_dirs {
        if seen_dirs.insert(d.clone()) {
            scan_dirs.push(d.clone());
        }
        if let Ok(entries) = fs::read_dir(d) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    if !p.is_dir() {
                        return None;
                    }
                    let name = e.file_name().to_string_lossy().into_owned();
                    if should_skip_model_subdir(&name) {
                        return None;
                    }
                    Some(p)
                })
                .collect();
            subdirs.sort();
            for sub in subdirs {
                let canon_sub = fs::canonicalize(&sub).unwrap_or(sub);
                if seen_dirs.insert(canon_sub.clone()) {
                    scan_dirs.push(canon_sub);
                }
            }
        }
    }

    let mut bundles = Vec::new();
    let mut seen_primaries: HashSet<PathBuf> = HashSet::new();
    for d in &scan_dirs {
        for mut b in scan_single_dir(d, canon_models_dir.as_deref()) {
            if seen_primaries.insert(b.primary_path.clone()) {
                // Also discover shared companions in parent / sibling `drafters/` folders
                // without pulling external files into `b.files` (keeping delete/move scoped to `b.dir`).
                let ext = detect_companions_for_model(&b.primary_path);
                if let Some((flag, path)) = ext.drafter {
                    b.drafter_flag = Some(flag);
                    b.drafter_path = Some(path);
                    b.drafter_kind = drafter_kind_for_flag(flag);
                    if !b.badges.iter().any(|x| x == "drafter") {
                        b.badges.push("drafter".to_string());
                    }
                }
                if b.mmproj_path.is_none() && ext.mmproj.is_some() {
                    b.mmproj_path = ext.mmproj;
                    if !b.badges.iter().any(|x| x == "vision") {
                        b.badges.push("vision".to_string());
                    }
                }
                if b.prefetch_path.is_none() && ext.prefetch.is_some() {
                    b.prefetch_path = ext.prefetch;
                    if !b.badges.iter().any(|x| x == "prefetch") {
                        b.badges.push("prefetch".to_string());
                    }
                }
                if b.ple_path.is_none() && ext.ple.is_some() {
                    b.ple_path = ext.ple;
                }
                if b.steer_path.is_none() && ext.steer.is_some() {
                    b.steer_path = ext.steer;
                    if !b.badges.iter().any(|x| x == "steer") {
                        b.badges.push("steer".to_string());
                    }
                }
                bundles.push(b);
            }
        }
    }
    bundles.sort_by(|a, b| {
        tier_rank(a.tarkh_tier)
            .cmp(&tier_rank(b.tarkh_tier))
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    (root_dirs, bundles)
}

pub fn detect_companions_for_model(model_path: &Path) -> AutoCompanions {
    let search_dirs = companion_search_dirs_for_model(model_path);
    if search_dirs.is_empty() {
        return AutoCompanions::default();
    }
    let target_fname = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if target_fname.is_empty() {
        return AutoCompanions::default();
    }
    let display_name = resolve_display_name(model_path, target_fname);
    let is_tarkh = detect_model_format(target_fname) == "tarkh";

    let mut same_dir_primaries = 0usize;
    let mut candidates: Vec<(BundleFile, bool)> = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();

    for (dir, is_same_dir) in search_dirs {
        let (prims, comps) = read_dir_classified(&dir);
        if is_same_dir {
            same_dir_primaries = prims.len();
        }
        for c in comps {
            if seen_paths.insert(c.path.clone()) {
                candidates.push((c, is_same_dir));
            }
        }
    }

    let sel = select_companions_for_primary(&display_name, is_tarkh, same_dir_primaries, &candidates);
    AutoCompanions {
        drafter: sel.drafter,
        mmproj: sel.mmproj,
        prefetch: sel.prefetch,
        ple: sel.ple,
        steer: sel.steer,
    }
}

struct CatalogCompanionDef {
    file_name: &'static str,
    url: &'static str,
    size_gb: f64,
    kind: &'static str, // "ple" | "drafter" | "vision"
    label: &'static str,
    optional: bool,
}

struct CatalogEntryDef {
    id: &'static str,
    name: &'static str,
    file_name: &'static str,
    provider: &'static str,
    params: &'static str,
    quant: &'static str,
    size_gb: f64,
    min_ram_gb: u32,
    badge: &'static str,
    url: &'static str,
    download_url: &'static str,
    bundle_subdir: &'static str,
    drafter_kind: &'static str,
    has_vision: bool,
    is_unpruned: bool,
    match_tokens: &'static [&'static str],
    companions: &'static [CatalogCompanionDef],
}

const DESKTOP_CATALOG: &[CatalogEntryDef] = &[
    // Tier 1: Tarkh v2.1 Native (.tarkh): Self-contained TARKH001 flagships (0% pruned, exact full-vocab)
    CatalogEntryDef {
        id: "qwen4_35b_tarkh_v2",
        name: "Qwen4-35B-A3B · Tarkh v2.1",
        file_name: "Qwen4-35B-A3B-Tarkh-v2.tarkh",
        provider: "Alibaba Qwen · Tarkh Native",
        params: "35B-A3B MoE",
        quant: "TARKH-VQ · 2.15 bpw",
        size_gb: 8.79,
        min_ram_gb: 12,
        badge: "0% pruned · Auto Vulkan + Quanta Pool · 256K · Vision · up to 50.2 t/s",
        url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh",
        bundle_subdir: "Qwen4-35B-A3B-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: true,
        is_unpruned: true,
        match_tokens: &["qwen4", "tarkh-v2", "!tarkh-v2-l", "!tarkh-v2-xl"],
        companions: &[
            CatalogCompanionDef {
                file_name: "qwen4_ple.tarkh",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh",
                size_gb: 5.07,
                kind: "ple",
                label: "PLE pread Table",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                size_gb: 0.21,
                kind: "drafter",
                label: "DFLASH-2 v2.4 (Prexon v9 + TarkhSel)",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                size_gb: 0.57,
                kind: "vision",
                label: "Vision module (mmproj Q8_0)",
                optional: true,
            },
        ],
    },
    CatalogEntryDef {
        id: "qwen4_35b_tarkh_v2_l",
        name: "Qwen4-35B-A3B · Tarkh v2.1-L",
        file_name: "Qwen4-35B-A3B-Tarkh-v2-L.tarkh",
        provider: "Alibaba Qwen · Tarkh Native",
        params: "35B-A3B MoE",
        quant: "TARKH-VQ L · 2.77 bpw",
        size_gb: 11.33,
        min_ram_gb: 16,
        badge: "0% pruned · 98.0% BF16 · 83% GSM8K · 72.6% HumanEval · 16/16 TC",
        url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-L.tarkh",
        bundle_subdir: "Qwen4-35B-A3B-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: true,
        is_unpruned: true,
        match_tokens: &["qwen4", "tarkh-v2-l"],
        companions: &[
            CatalogCompanionDef {
                file_name: "qwen4_ple.tarkh",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh",
                size_gb: 5.07,
                kind: "ple",
                label: "PLE pread Table",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                size_gb: 0.21,
                kind: "drafter",
                label: "DFLASH-2 v2.4 (Prexon v9 + TarkhSel)",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                size_gb: 0.57,
                kind: "vision",
                label: "Vision module (mmproj Q8_0)",
                optional: true,
            },
        ],
    },
    CatalogEntryDef {
        id: "qwen4_35b_tarkh_v2_xl",
        name: "Qwen4-35B-A3B · Tarkh v2.1-XL",
        file_name: "Qwen4-35B-A3B-Tarkh-v2-XL.tarkh",
        provider: "Alibaba Qwen · Tarkh Native",
        params: "35B-A3B MoE",
        quant: "TARKH-VQ XL · 3.63 bpw",
        size_gb: 14.84,
        min_ram_gb: 24,
        badge: "0% pruned · 99.2% BF16 · 85.5% GSM8K · 81.7% HumanEval · 16/16 TC",
        url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-XL.tarkh",
        bundle_subdir: "Qwen4-35B-A3B-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: true,
        is_unpruned: true,
        match_tokens: &["qwen4", "tarkh-v2-xl"],
        companions: &[
            CatalogCompanionDef {
                file_name: "qwen4_ple.tarkh",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh",
                size_gb: 5.07,
                kind: "ple",
                label: "PLE pread Table",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                size_gb: 0.21,
                kind: "drafter",
                label: "DFLASH-2 v2.4 (Prexon v9 + TarkhSel)",
                optional: false,
            },
            CatalogCompanionDef {
                file_name: "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                size_gb: 0.57,
                kind: "vision",
                label: "Vision module (mmproj Q8_0)",
                optional: true,
            },
        ],
    },
    CatalogEntryDef {
        id: "minicpm5_15b_tarkh_v2_s",
        name: "MiniCPM5-15B-A2.5B · Tarkh v2.1-S",
        file_name: "MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh",
        provider: "OpenBMB · Tarkh Native",
        params: "15B-A2.5B MoE",
        quant: "TARKH-VQ S · 1.98 bpw",
        size_gb: 3.66,
        min_ram_gb: 6,
        badge: "40.4 t/s S24U (153 pp) · 25.5 t/s Pi 5 · 0% pruned · DSpark-Q4",
        url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh",
        bundle_subdir: "MiniCPM5-15B-A2.5B-Tarkh-v2",
        drafter_kind: "DSpark-Q4",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["minicpm5", "tarkh-v2-s"],
        companions: &[CatalogCompanionDef {
            file_name: "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            size_gb: 0.26,
            kind: "drafter",
            label: "DSpark-Q4 Hot-16K Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "minicpm5_15b_tarkh_v2_l",
        name: "MiniCPM5-15B-A2.5B · Tarkh v2.1-L",
        file_name: "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh",
        provider: "OpenBMB · Tarkh Native",
        params: "15B-A2.5B MoE",
        quant: "TARKH-VQ L · 3.12 bpw",
        size_gb: 5.65,
        min_ram_gb: 8,
        badge: "36.3 t/s S24U · 66.6% 4-Bench (96.8% BF16) · 0% pruned · DSpark-Q4",
        url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh",
        bundle_subdir: "MiniCPM5-15B-A2.5B-Tarkh-v2",
        drafter_kind: "DSpark-Q4",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["minicpm5", "tarkh-v2-l"],
        companions: &[CatalogCompanionDef {
            file_name: "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            size_gb: 0.26,
            kind: "drafter",
            label: "DSpark-Q4 Hot-16K Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "minicpm5_15b_tarkh_v2",
        name: "MiniCPM5-15B-A2.5B · Tarkh v2.0",
        file_name: "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh",
        provider: "OpenBMB · Tarkh Native",
        params: "15B-A2.5B MoE",
        quant: "TARKH-VQ · 2.31 bpw",
        size_gb: 4.04,
        min_ram_gb: 8,
        badge: "0% pruned · 58.6 t/s · 42.3 @ 128K · DSpark-Q4",
        url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh",
        bundle_subdir: "MiniCPM5-15B-A2.5B-Tarkh-v2",
        drafter_kind: "DSpark-Q4",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["minicpm5", "tarkh-v2", "!tarkh-v2-s", "!tarkh-v2-l"],
        companions: &[CatalogCompanionDef {
            file_name: "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            url: "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            size_gb: 0.26,
            kind: "drafter",
            label: "DSpark-Q4 Hot-16K Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "inkling_2_mini_tarkh_v2_s",
        name: "Inkling-2-Mini · Tarkh v2.1-S",
        file_name: "Inkling-2-Mini-Tarkh-v2-S.tarkh",
        provider: "Thinking Machines · Tarkh Native",
        params: "26.1B 3-Loop MoE",
        quant: "TARKH-VQ S · 1.85 bpw",
        size_gb: 5.79,
        min_ram_gb: 8,
        badge: "5.79 GiB · 69.7% 4-Bench · WT2 8.11 · 6.58 t/s Pi 5 · DFLASH-2",
        url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-S.tarkh",
        bundle_subdir: "Inkling-2-Mini-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["inkling", "tarkh-v2-s"],
        companions: &[CatalogCompanionDef {
            file_name: "inkling2-mini-dflash2-tarkh-v2.pack",
            url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack",
            size_gb: 0.21,
            kind: "drafter",
            label: "DFLASH-2 16K QAT Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "inkling_2_mini_tarkh_v2_l",
        name: "Inkling-2-Mini · Tarkh v2.1-L",
        file_name: "Inkling-2-Mini-Tarkh-v2-L.tarkh",
        provider: "Thinking Machines · Tarkh Native",
        params: "26.1B 3-Loop MoE",
        quant: "TARKH-VQ L · 3.00 bpw",
        size_gb: 9.36,
        min_ram_gb: 16,
        badge: "98.75% BF16 · 74.0% 4-Bench · 5.84 t/s Pi 5 · DFLASH-2",
        url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-L.tarkh",
        bundle_subdir: "Inkling-2-Mini-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["inkling", "tarkh-v2-l"],
        companions: &[CatalogCompanionDef {
            file_name: "inkling2-mini-dflash2-tarkh-v2.pack",
            url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack",
            size_gb: 0.21,
            kind: "drafter",
            label: "DFLASH-2 16K QAT Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "inkling_2_mini_tarkh_v2",
        name: "Inkling-2-Mini · Tarkh v2.0",
        file_name: "Inkling-2-Mini-Tarkh-v2.tarkh",
        provider: "Thinking Machines · Tarkh Native",
        params: "26.1B 3-Loop MoE",
        quant: "TARKH-VQ · 2.18 bpw",
        size_gb: 6.63,
        min_ram_gb: 12,
        badge: "0% pruned · 14/16 TC · KL 0.135 · 27.2 t/s",
        url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2.tarkh",
        bundle_subdir: "Inkling-2-Mini-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["inkling", "tarkh-v2", "!tarkh-v2-s", "!tarkh-v2-l"],
        companions: &[CatalogCompanionDef {
            file_name: "inkling2-mini-dflash2-tarkh-v2.pack",
            url: "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack",
            size_gb: 0.21,
            kind: "drafter",
            label: "DFLASH-2 16K QAT Drafter",
            optional: false,
        }],
    },
    CatalogEntryDef {
        id: "nanbeige_4_3_tarkh_v2",
        name: "Nanbeige4.3-3B · Tarkh v2.0",
        file_name: "Nanbeige4.3-3B-Tarkh-v2.tarkh",
        provider: "Nanbeige · Tarkh Native",
        params: "4.17B Looped 44L",
        quant: "TARKH-VQ · 3.40 bpw",
        size_gb: 1.65,
        min_ram_gb: 6,
        badge: "0% pruned · 16/16 TC (100%) · 22.6 t/s",
        url: "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2",
        download_url: "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/Nanbeige4.3-3B-Tarkh-v2.tarkh",
        bundle_subdir: "Nanbeige4.3-3B-Tarkh-v2",
        drafter_kind: "DFLASH-2",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["nanbeige", "tarkh-v2"],
        companions: &[CatalogCompanionDef {
            file_name: "nanbeige43-3b-dflash2-tarkh-v2.pack",
            url: "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/nanbeige43-3b-dflash2-tarkh-v2.pack",
            size_gb: 0.26,
            kind: "drafter",
            label: "DFLASH-2 16K Drafter",
            optional: false,
        }],
    },
    // Tier 2: Tarkh Sauce: Verified RTorney compact & agentic GGUF bundles
    CatalogEntryDef {
        id: "nanbeige_4_3_3b",
        name: "Nanbeige4.3-3B · Tarkh Boost",
        file_name: "Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf",
        provider: "Nanbeige · Tarkh Engine",
        params: "3B Looped 44L",
        quant: "GSQ-Q4_0",
        size_gb: 2.46,
        min_ram_gb: 6,
        badge: "80.4% Macro · 19.9 tok/s (+DFlash2)",
        url: "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF",
        download_url: "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf",
        bundle_subdir: "Nanbeige4.3-3B-Tarkh-Boost-GGUF",
        drafter_kind: "DFLASH-2",
        has_vision: false,
        is_unpruned: true,
        match_tokens: &["nanbeige", "tarkh"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_4b_tarkh_apex",
        name: "Qwen3-4B · Tarkh Apex RCO",
        file_name: "Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf",
        provider: "Alibaba Qwen · Tarkh",
        params: "4B Dense",
        quant: "RCO-Q4_0",
        size_gb: 2.30,
        min_ram_gb: 6,
        badge: "95.5 TPAI · +13.4 vs Unsloth",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3-4b", "apex"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_5_4b",
        name: "Qwen3.5-4B · Tarkh QAT-V5",
        file_name: "Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf",
        provider: "Alibaba Qwen · Tarkh",
        params: "4B Hybrid",
        quant: "Q4_0 QAT",
        size_gb: 2.55,
        min_ram_gb: 8,
        badge: "94.8 TPAI · PPL 8.40",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3.5-4b", "tarkh"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "ministral_3_3b",
        name: "Ministral-3-3B · Tarkh DistillV5",
        file_name: "Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf",
        provider: "Mistral AI · Tarkh",
        params: "3B Dense",
        quant: "Q4_K_M",
        size_gb: 2.15,
        min_ram_gb: 6,
        badge: "94.0 TPAI · PPL 8.07",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["ministral-3-3b", "tarkh"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_8b_tarkh",
        name: "Qwen3-8B · Tarkh DistillV5",
        file_name: "Qwen3-8B-Tarkh-DistillV5-Soup50-Q4_K_M.gguf",
        provider: "Alibaba Qwen · Tarkh",
        params: "8B Dense",
        quant: "Q4_K_M",
        size_gb: 5.03,
        min_ram_gb: 12,
        badge: "93.2 TPAI · PPL 7.84",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-8B-Tarkh-DistillV5-Soup50-Q4_K_M.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3-8b", "tarkh"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_1_7b_rco_09g",
        name: "Qwen3-1.7B · Tarkh RCO-0.9G",
        file_name: "Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf",
        provider: "Alibaba Qwen · Tarkh",
        params: "1.7B Dense",
        quant: "RCO-IQ3",
        size_gb: 0.84,
        min_ram_gb: 4,
        badge: "74.5 TPAI · 841 MB",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3-1.7b", "rco"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_5_0_8b",
        name: "Qwen3-0.6B · Tarkh Ultra-Hybrid",
        file_name: "Qwen3-0.6B-Tarkh-Ultra-Hybrid-Soup-Q4_K_M.gguf",
        provider: "Alibaba Qwen · Tarkh",
        params: "0.6B Dense",
        quant: "Q4_K_M",
        size_gb: 0.40,
        min_ram_gb: 4,
        badge: "68.8 TPAI · 62 t/s (S24U)",
        url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF",
        download_url: "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-0.6B-Tarkh-Ultra-Hybrid-Soup-Q4_K_M.gguf",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3-0.6b", "tarkh"],
        companions: &[],
    },
    // Tier 3: Standard Community GGUF Models
    CatalogEntryDef {
        id: "gemma_4_e2b",
        name: "Gemma 4 E2B",
        file_name: "gemma-4-E2B-Q4_K_M.gguf",
        provider: "Google",
        params: "E2B Dense",
        quant: "Q4_K_M",
        size_gb: 2.80,
        min_ram_gb: 8,
        badge: "Community GGUF · 8 GB+",
        url: "https://huggingface.co/models?search=gemma-4-E2B+GGUF&sort=downloads",
        download_url: "",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["gemma", "e2b"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "gemma_4_e4b",
        name: "Gemma 4 E4B",
        file_name: "gemma-4-E4B-Q4_K_M.gguf",
        provider: "Google",
        params: "E4B Dense",
        quant: "Q4_K_M",
        size_gb: 4.80,
        min_ram_gb: 12,
        badge: "Community GGUF · 12 GB+",
        url: "https://huggingface.co/models?search=gemma-4-E4B+GGUF&sort=downloads",
        download_url: "",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["gemma", "e4b"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "ministral_3_8b",
        name: "Ministral 3 8B",
        file_name: "Ministral-3-8B-Q4_K_M.gguf",
        provider: "Mistral AI",
        params: "8B Dense",
        quant: "Q4_K_M",
        size_gb: 5.00,
        min_ram_gb: 12,
        badge: "Community GGUF · 12 GB+",
        url: "https://huggingface.co/models?search=Ministral-3-8B+GGUF&sort=downloads",
        download_url: "",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["ministral", "8b"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_5_9b",
        name: "Qwen3.5-9B",
        file_name: "Qwen3.5-9B-Q4_K_M.gguf",
        provider: "Alibaba Qwen",
        params: "9B Dense",
        quant: "Q4_K_M",
        size_gb: 5.70,
        min_ram_gb: 12,
        badge: "Community GGUF · 12 GB+",
        url: "https://huggingface.co/models?search=Qwen3.5-9B+GGUF&sort=downloads",
        download_url: "",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3.5-9b"],
        companions: &[],
    },
    CatalogEntryDef {
        id: "qwen3_5_35b_a3b",
        name: "Qwen3.5-35B-A3B",
        file_name: "Qwen3.5-35B-A3B-Q4_K_M.gguf",
        provider: "Alibaba Qwen",
        params: "35B-A3B MoE",
        quant: "IQ3 / Q4",
        size_gb: 14.50,
        min_ram_gb: 20,
        badge: "Community GGUF · 20 GB+",
        url: "https://huggingface.co/models?search=Qwen3.5-35B-A3B+GGUF&sort=downloads",
        download_url: "",
        bundle_subdir: "",
        drafter_kind: "",
        has_vision: false,
        is_unpruned: false,
        match_tokens: &["qwen3.5-35b"],
        companions: &[],
    },
];

pub const TARKH_CATALOG_PUBKEY_HEX: &str =
    "d2bade84fb18c074fbd0e3b629b4b57e88f45512c1cf87e79f1d09341bde8aa5";
pub const TARKH_CATALOG_PRIMARY_JSON_URL: &str =
    "https://raw.githubusercontent.com/RubenTorney/tarkh/main/catalog/tarkh-catalog-v2.json";
pub const TARKH_CATALOG_PRIMARY_SIG_URL: &str =
    "https://raw.githubusercontent.com/RubenTorney/tarkh/main/catalog/tarkh-catalog-v2.sig";
pub const TARKH_CATALOG_MIRROR_JSON_URL: &str =
    "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/tarkh-catalog-v2.json";
pub const TARKH_CATALOG_MIRROR_SIG_URL: &str =
    "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/tarkh-catalog-v2.sig";
pub const TARKH_DESKTOP_ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

const EMBEDDED_CATALOG_JSON: &[u8] = include_bytes!("../../catalog/tarkh-catalog-v2.json");
const EMBEDDED_CATALOG_SIG: &str = include_str!("../../catalog/tarkh-catalog-v2.sig");

const CATALOG_CACHE_TTL_SECS: u64 = 6 * 3600;
const ALLOWED_CATALOG_URL_PREFIXES: &[&str] = &[
    "https://huggingface.co/RTorney/",
    "https://huggingface.co/Qwen/",
    "https://huggingface.co/unsloth/",
    "https://huggingface.co/bartowski/",
    "https://huggingface.co/OpenBMB/",
];

#[derive(Debug, Clone)]
pub struct DynamicCatalogCompanion {
    pub file_name: String,
    pub url: String,
    pub size_gb: f64,
    pub kind: String,
    pub label: String,
    pub optional: bool,
}

#[derive(Debug, Clone)]
pub struct DynamicCatalogEntry {
    pub id: String,
    pub name: String,
    pub file_name: String,
    pub provider: String,
    pub params: String,
    pub quant: String,
    pub size_gb: f64,
    pub min_ram_gb: u32,
    pub badge: String,
    pub url: String,
    pub download_url: String,
    pub bundle_subdir: String,
    pub drafter_kind: String,
    pub has_vision: bool,
    pub is_unpruned: bool,
    pub tarkh_native: bool,
    pub match_tokens: Vec<String>,
    pub companions: Vec<DynamicCatalogCompanion>,
}

impl DynamicCatalogEntry {
    fn from_static(def: &CatalogEntryDef) -> Self {
        Self {
            id: def.id.to_string(),
            name: def.name.to_string(),
            file_name: def.file_name.to_string(),
            provider: def.provider.to_string(),
            params: def.params.to_string(),
            quant: def.quant.to_string(),
            size_gb: def.size_gb,
            min_ram_gb: def.min_ram_gb,
            badge: def.badge.to_string(),
            url: def.url.to_string(),
            download_url: def.download_url.to_string(),
            bundle_subdir: def.bundle_subdir.to_string(),
            drafter_kind: def.drafter_kind.to_string(),
            has_vision: def.has_vision,
            is_unpruned: def.is_unpruned,
            tarkh_native: def.file_name.to_ascii_lowercase().ends_with(".tarkh"),
            match_tokens: def.match_tokens.iter().map(|s| s.to_string()).collect(),
            companions: def
                .companions
                .iter()
                .map(|c| DynamicCatalogCompanion {
                    file_name: c.file_name.to_string(),
                    url: c.url.to_string(),
                    size_gb: c.size_gb,
                    kind: c.kind.to_string(),
                    label: c.label.to_string(),
                    optional: c.optional,
                })
                .collect(),
        }
    }
}

static DYNAMIC_CATALOG_OVERRIDE: OnceLock<Mutex<Option<Vec<DynamicCatalogEntry>>>> = OnceLock::new();

fn dynamic_store() -> &'static Mutex<Option<Vec<DynamicCatalogEntry>>> {
    DYNAMIC_CATALOG_OVERRIDE.get_or_init(|| Mutex::new(None))
}

/// Layer 2: Strict HTTPS URL allowlist for signed dynamic catalog entries.
pub fn is_allowed_catalog_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains('\\') {
        return false;
    }
    if trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return false;
    }
    ALLOWED_CATALOG_URL_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

/// Layer 3: Semver comparison (`major.minor.patch`) for `minEngineVersion` gating.
pub fn compare_semver(a: &str, b: &str) -> CmpOrdering {
    let parse = |v: &str| -> [u64; 3] {
        let clean = v
            .trim()
            .trim_start_matches('v')
            .split(|c| c == '-' || c == '+')
            .next()
            .unwrap_or("");
        let mut out = [0u64; 3];
        for (i, part) in clean.split('.').take(3).enumerate() {
            out[i] = part.parse::<u64>().unwrap_or(0);
        }
        out
    };
    parse(a).cmp(&parse(b))
}

fn infer_repo_url_from_download(dl_url: &str) -> String {
    if let Some(idx) = dl_url.find("/resolve/") {
        dl_url[..idx].to_string()
    } else {
        dl_url.to_string()
    }
}

fn infer_bundle_subdir_from_download(dl_url: &str, file_name: &str) -> String {
    let repo_url = infer_repo_url_from_download(dl_url);
    if let Some(repo_name) = repo_url.rsplit('/').next() {
        if !repo_name.is_empty()
            && repo_name != "Tarkh-Agent-Mobile-GGUF"
            && file_name.to_ascii_lowercase().ends_with(".tarkh")
        {
            return repo_name.to_string();
        }
    }
    String::new()
}

fn infer_drafter_kind(companions: &[DynamicCatalogCompanion]) -> String {
    for c in companions {
        if c.kind == "drafter" {
            let low = format!("{} {}", c.file_name, c.label).to_ascii_lowercase();
            if low.contains("dspark") || c.file_name.to_ascii_lowercase().ends_with(".dspk") {
                return "DSpark-Q4".to_string();
            }
            if low.contains("dflash2") || low.contains("df2") {
                return "DFLASH-2".to_string();
            }
            if low.contains("eagle3") || low.contains("eagle-3") {
                return "EAGLE-3".to_string();
            }
            return "SPEC".to_string();
        }
    }
    String::new()
}

/// Verifies Ed25519 signature over exact raw UTF-8 catalog bytes, enforces strict
/// HTTPS URL allowlist, filters deprecated entries, and gates `minEngineVersion`.
pub fn verify_and_parse_dynamic_catalog(
    raw_json_bytes: &[u8],
    sig_hex: &str,
    pubkey_hex: &str,
    engine_version: &str,
) -> Result<(Vec<DynamicCatalogEntry>, usize), String> {
    // Layer 1: Verify Ed25519 signature over raw bytes BEFORE JSON parsing.
    if !ed25519::verify_ed25519_hex(raw_json_bytes, sig_hex, pubkey_hex) {
        return Err("ed25519_signature_invalid".into());
    }
    let text = std::str::from_utf8(raw_json_bytes).map_err(|_| "invalid_utf8".to_string())?;
    let root = json::parse(text).map_err(|e| format!("invalid_json: {}", e))?;
    let schema = root.get("schemaVersion").and_then(|x| x.as_u64()).unwrap_or(0);
    if schema != 2 {
        return Err(format!("unsupported_schema_version: {}", schema));
    }
    let models_arr = match root.get("models") {
        Some(Json::Arr(a)) if !a.is_empty() => a,
        _ => return Err("missing_or_empty_models".into()),
    };

    let mut parsed = Vec::new();
    let mut skipped_incompatible = 0usize;

    for m in models_arr {
        let id = m.get("id").and_then(|x| x.as_str()).unwrap_or("").trim();
        let name = m.get("name").and_then(|x| x.as_str()).unwrap_or("").trim();
        let dl_url = m.get("downloadUrl").and_then(|x| x.as_str()).unwrap_or("").trim();
        if id.is_empty() || name.is_empty() || !is_allowed_catalog_url(dl_url) {
            return Err(format!("disallowed_or_invalid_entry: {}", id));
        }

        let mut comps = Vec::new();
        if let Some(Json::Arr(c_arr)) = m.get("companions") {
            for c in c_arr {
                let c_fname = c.get("fileName").and_then(|x| x.as_str()).unwrap_or("").trim();
                let c_url = c.get("downloadUrl").and_then(|x| x.as_str()).unwrap_or("").trim();
                let c_kind = c.get("kind").and_then(|x| x.as_str()).unwrap_or("").trim();
                let c_label = c.get("labelEn").and_then(|x| x.as_str()).unwrap_or(c_fname).trim();
                let c_size = c.get("sizeGb").and_then(|x| x.as_f64()).unwrap_or(0.0);
                if c_fname.is_empty() || !is_allowed_catalog_url(c_url) {
                    return Err(format!("disallowed_companion_url: {}", c_fname));
                }
                comps.push(DynamicCatalogCompanion {
                    file_name: c_fname.to_string(),
                    url: c_url.to_string(),
                    size_gb: c_size,
                    kind: c_kind.to_string(),
                    label: c_label.to_string(),
                    optional: c_kind == "vision",
                });
            }
        }
        if let Some(opt_vis) = m.get("optionalVisionCompanion") {
            let v_url = opt_vis.get("downloadUrl").and_then(|x| x.as_str()).unwrap_or("").trim();
            if !v_url.is_empty() && !is_allowed_catalog_url(v_url) {
                return Err("disallowed_optional_vision_url".into());
            }
        }

        // Layer 5: Skip deprecated entries.
        if m.get("deprecated").and_then(|x| x.as_bool()).unwrap_or(false) {
            continue;
        }

        // Layer 3: Semver minEngineVersion gating.
        if let Some(min_eng) = m.get("minEngineVersion").and_then(|x| x.as_str()) {
            if !min_eng.trim().is_empty()
                && compare_semver(min_eng, engine_version) == CmpOrdering::Greater
            {
                skipped_incompatible += 1;
                continue;
            }
        }

        let file_name = dl_url.rsplit('/').next().unwrap_or("").to_string();
        if file_name.is_empty() {
            return Err(format!("missing_filename_in_url: {}", id));
        }
        let provider = m.get("provider").and_then(|x| x.as_str()).unwrap_or("Tarkh").to_string();
        let params = m.get("paramsLabel").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let quant = m.get("quantLabel").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let size_gb = m.get("sizeGb").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let min_ram_gb = m.get("minRamGb").and_then(|x| x.as_u64()).unwrap_or(8) as u32;
        let badge = m
            .get("benchmarkBadgeEn")
            .or_else(|| m.get("summaryEn"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let has_vision = comps.iter().any(|c| c.kind == "vision")
            || m.get("optionalVisionCompanion").is_some();
        let is_unpruned = m.get("isUnpruned").and_then(|x| x.as_bool()).unwrap_or(false);
        let tarkh_native = m.get("tarkhNative").and_then(|x| x.as_bool()).unwrap_or(false);
        let mut match_tokens = Vec::new();
        if let Some(Json::Arr(mt)) = m.get("matchTokens") {
            for t in mt {
                if let Some(s) = t.as_str() {
                    // Use the first token rule split on '+' so simple AND matching works cleanly
                    if match_tokens.is_empty() {
                        for p in s.split('+') {
                            let pt = p.trim();
                            if !pt.is_empty() {
                                match_tokens.push(pt.to_ascii_lowercase());
                            }
                        }
                    }
                }
            }
        }
        if match_tokens.is_empty() {
            match_tokens.push(file_name.to_ascii_lowercase());
        }
        let bundle_subdir = infer_bundle_subdir_from_download(dl_url, &file_name);
        let drafter_kind = infer_drafter_kind(&comps);

        parsed.push(DynamicCatalogEntry {
            id: id.to_string(),
            name: name.to_string(),
            file_name,
            provider,
            params,
            quant,
            size_gb,
            min_ram_gb,
            badge,
            url: infer_repo_url_from_download(dl_url),
            download_url: dl_url.to_string(),
            bundle_subdir,
            drafter_kind,
            has_vision,
            is_unpruned,
            tarkh_native,
            match_tokens,
            companions: comps,
        });
    }

    Ok((parsed, skipped_incompatible))
}

fn catalog_cache_dir() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t).join("tarkh"));
        }
    }
    env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h.trim()).join(".cache").join("tarkh"))
}

fn curl_fetch_bytes(url: &str) -> Option<Vec<u8>> {
    let out = Command::new("curl")
        .args(["-sSL", "--fail", "--max-time", "8", url])
        .output()
        .ok()?;
    if out.status.success() && !out.stdout.is_empty() {
        Some(out.stdout)
    } else {
        None
    }
}

pub fn set_dynamic_catalog_override(entries: Option<Vec<DynamicCatalogEntry>>) {
    if let Ok(mut g) = dynamic_store().lock() {
        *g = entries.filter(|v| !v.is_empty());
    }
}

/// Loads cached signed catalog (~/.cache/tarkh/catalog-v2.json) if fresh,
/// otherwise fetches & verifies via Ed25519 from GitHub raw with HF mirror fallback.
pub fn refresh_dynamic_catalog(force: bool) -> bool {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cache_dir = catalog_cache_dir();

    // Try verified cache first when not forced and within 6h TTL.
    if let Some(ref cdir) = cache_dir {
        let json_p = cdir.join("catalog-v2.json");
        let sig_p = cdir.join("catalog-v2.sig");
        let ts_p = cdir.join("catalog-v2.ts");
        if let (Ok(raw), Ok(sig)) = (fs::read(&json_p), fs::read_to_string(&sig_p)) {
            if let Ok((entries, _)) = verify_and_parse_dynamic_catalog(
                &raw,
                sig.trim(),
                TARKH_CATALOG_PUBKEY_HEX,
                TARKH_DESKTOP_ENGINE_VERSION,
            ) {
                let ts = fs::read_to_string(&ts_p)
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                set_dynamic_catalog_override(Some(entries));
                if !force && ts > 0 && now_secs.saturating_sub(ts) < CATALOG_CACHE_TTL_SECS {
                    return true;
                }
            }
        }
    }

    for (j_url, s_url) in [
        (TARKH_CATALOG_PRIMARY_JSON_URL, TARKH_CATALOG_PRIMARY_SIG_URL),
        (TARKH_CATALOG_MIRROR_JSON_URL, TARKH_CATALOG_MIRROR_SIG_URL),
    ] {
        let (Some(raw), Some(sig_bytes)) = (curl_fetch_bytes(j_url), curl_fetch_bytes(s_url)) else {
            continue;
        };
        let sig_str = match std::str::from_utf8(&sig_bytes) {
            Ok(s) => s.trim(),
            Err(_) => continue,
        };
        if let Ok((entries, _)) = verify_and_parse_dynamic_catalog(
            &raw,
            sig_str,
            TARKH_CATALOG_PUBKEY_HEX,
            TARKH_DESKTOP_ENGINE_VERSION,
        ) {
            if let Some(ref cdir) = cache_dir {
                if fs::create_dir_all(cdir).is_ok() {
                    let _ = fs::write(cdir.join("catalog-v2.json"), &raw);
                    let _ = fs::write(cdir.join("catalog-v2.sig"), sig_str);
                    let _ = fs::write(cdir.join("catalog-v2.ts"), now_secs.to_string());
                }
            }
            set_dynamic_catalog_override(Some(entries));
            return true;
        }
    }
    false
}

/// Returns effective catalog entries: verified signed dynamic catalog (or compiled-in signed v2.5
/// catalog baseline when offline) merged with Tier-3 community search entries.
pub fn active_catalog_entries() -> Vec<DynamicCatalogEntry> {
    if let Ok(g) = dynamic_store().lock() {
        if let Some(ref dyn_entries) = *g {
            let mut out = dyn_entries.clone();
            let seen: HashSet<String> = out.iter().map(|e| e.id.clone()).collect();
            for def in DESKTOP_CATALOG {
                if !seen.contains(def.id) && def.download_url.is_empty() {
                    out.push(DynamicCatalogEntry::from_static(def));
                }
            }
            return out;
        }
    }
    if let Ok((mut out, _)) = verify_and_parse_dynamic_catalog(
        EMBEDDED_CATALOG_JSON,
        EMBEDDED_CATALOG_SIG.trim(),
        TARKH_CATALOG_PUBKEY_HEX,
        TARKH_DESKTOP_ENGINE_VERSION,
    ) {
        let seen: HashSet<String> = out.iter().map(|e| e.id.clone()).collect();
        for def in DESKTOP_CATALOG {
            if !seen.contains(def.id) && def.download_url.is_empty() {
                out.push(DynamicCatalogEntry::from_static(def));
            }
        }
        return out;
    }
    DESKTOP_CATALOG
        .iter()
        .map(DynamicCatalogEntry::from_static)
        .collect()
}

/// Checks whether a bundle file is already present and plausibly complete (`>= 90%` of
/// expected size, with no active `.tarkh_part` sibling) in `bundle_dest`, `models_root`,
/// `models_root/drafters`, or a direct 1-level subfolder of `models_root`.
pub fn find_existing_complete_bundle_file(
    models_root: &Path,
    bundle_dest: &Path,
    file_name: &str,
    expected_bytes: u64,
) -> Option<PathBuf> {
    if file_name.is_empty() {
        return None;
    }
    let min_complete = if file_name.to_ascii_lowercase().ends_with(".steer") {
        // TSTEER01 steering vectors are ~100-300 KiB even when catalog sizeGb rounds to 0.001 (~1 MiB).
        1024
    } else if expected_bytes > 0 {
        ((expected_bytes as u128 * 90) / 100).max(1) as u64
    } else {
        1
    };
    let is_complete = |p: &Path| -> bool {
        if !p.is_file() {
            return false;
        }
        let Ok(md) = fs::metadata(p) else {
            return false;
        };
        if md.len() < min_complete {
            return false;
        }
        if let Some(parent) = p.parent() {
            let part = parent.join(format!(".{}.tarkh_part", file_name));
            if part.is_file() {
                return false;
            }
        }
        true
    };

    let direct = bundle_dest.join(file_name);
    if is_complete(&direct) {
        return Some(direct);
    }
    let in_root = models_root.join(file_name);
    if is_complete(&in_root) {
        return Some(in_root);
    }
    let in_drafters = models_root.join("drafters").join(file_name);
    if is_complete(&in_drafters) {
        return Some(in_drafters);
    }
    if let Ok(rd) = fs::read_dir(models_root) {
        for entry in rd.flatten() {
            let sub = entry.path();
            if sub.is_dir() {
                let cand = sub.join(file_name);
                if is_complete(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Strictly idempotent filter returning ONLY missing/incomplete files from a download plan.
pub fn filter_missing_bundle_files(
    plan: &BundleDownloadPlan,
    models_root: &Path,
    bundle_dest: &Path,
) -> Vec<BundleDownloadFile> {
    plan.files
        .iter()
        .filter(|f| {
            find_existing_complete_bundle_file(
                models_root,
                bundle_dest,
                &f.file_name,
                f.expected_bytes,
            )
            .is_none()
        })
        .cloned()
        .collect()
}

#[derive(Debug, Clone)]
pub struct BundleDownloadFile {
    pub file_name: String,
    pub url: String,
    pub expected_bytes: u64,
    pub kind: String,
}

#[derive(Debug, Clone)]
pub struct BundleDownloadPlan {
    pub catalog_id: String,
    pub name: String,
    pub bundle_subdir: String,
    pub primary_file_name: String,
    pub files: Vec<BundleDownloadFile>,
    pub total_expected_bytes: u64,
}

pub fn catalog_download_plan(catalog_id: &str, include_optional: bool) -> Option<BundleDownloadPlan> {
    let entries = active_catalog_entries();
    let entry = entries.iter().find(|e| e.id == catalog_id.trim())?;
    if entry.download_url.is_empty() {
        return None;
    }
    const GIB: f64 = 1073741824.0;
    let primary_bytes = (entry.size_gb * GIB).round().max(1.0) as u64;
    let mut files = vec![BundleDownloadFile {
        file_name: entry.file_name.clone(),
        url: entry.download_url.clone(),
        expected_bytes: primary_bytes,
        kind: "model".to_string(),
    }];
    for c in &entry.companions {
        if c.optional && !include_optional {
            continue;
        }
        if c.url.is_empty() {
            continue;
        }
        files.push(BundleDownloadFile {
            file_name: c.file_name.clone(),
            url: c.url.clone(),
            expected_bytes: (c.size_gb * GIB).round().max(1.0) as u64,
            kind: c.kind.clone(),
        });
    }
    let total_expected_bytes = files.iter().map(|f| f.expected_bytes).sum();
    Some(BundleDownloadPlan {
        catalog_id: entry.id.clone(),
        name: entry.name.clone(),
        bundle_subdir: entry.bundle_subdir.clone(),
        primary_file_name: entry.file_name.clone(),
        files,
        total_expected_bytes,
    })
}

pub fn is_validated_catalog_download_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return false;
    }
    for entry in active_catalog_entries() {
        if !entry.download_url.is_empty() && entry.download_url == trimmed {
            return true;
        }
        for c in &entry.companions {
            if !c.url.is_empty() && c.url == trimmed {
                return true;
            }
        }
    }
    false
}

pub fn build_catalog_json(bundles: &[ModelBundle]) -> Vec<Json> {
    let entries = active_catalog_entries();
    let mut rows: Vec<(u8, u32, String, Json)> = entries
        .into_iter()
        .map(|entry| {
            let format = detect_model_format(&entry.file_name);
            let has_drafter = !entry.drafter_kind.is_empty();
            let extra = format!("{} {} {}", entry.id, entry.provider, entry.url);
            let tier = classify_tarkh_tier(format, &entry.name, &entry.file_name, &extra, has_drafter);
            let rank = tier_rank(tier);
            let matched = bundles.iter().find(|b| {
                if b.format != format {
                    return false;
                }
                let hay = format!(
                    "{} {}",
                    b.name.to_ascii_lowercase(),
                    b.file_name.to_ascii_lowercase()
                )
                .replace(|c: char| !c.is_ascii_alphanumeric(), " ");
                entry.match_tokens.iter().all(|tok| {
                    let norm_tok = tok
                        .trim_start_matches('!')
                        .to_ascii_lowercase()
                        .replace(|c: char| !c.is_ascii_alphanumeric(), " ");
                    if tok.starts_with('!') {
                        !hay.contains(&norm_tok)
                    } else {
                        hay.contains(&norm_tok)
                    }
                })
            });
            let installed_path = matched
                .map(|b| b.primary_path.to_string_lossy().into_owned())
                .unwrap_or_default();
            let installed_drafter = matched
                .and_then(|b| b.drafter_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let installed_ple = matched
                .and_then(|b| b.ple_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let installed_mmproj = matched
                .and_then(|b| b.mmproj_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let installed_steer = matched
                .and_then(|b| b.steer_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let low_meta = format!("{} {} {}", entry.id, entry.name, entry.file_name).to_ascii_lowercase();
            let is_abliterated = low_meta.contains("abliterated") || low_meta.contains("uncensored");
            let has_steer = entry.companions.iter().any(|c| c.kind == "steer")
                || !installed_steer.is_empty();
            let companions_json: Vec<Json> = entry
                .companions
                .iter()
                .map(|c| {
                    Json::obj(vec![
                        ("file_name", Json::Str(c.file_name.clone())),
                        ("url", Json::Str(c.url.clone())),
                        ("size_gb", Json::Num(c.size_gb)),
                        ("kind", Json::Str(c.kind.clone())),
                        ("label", Json::Str(c.label.clone())),
                        ("optional", Json::Bool(c.optional)),
                    ])
                })
                .collect();
            let req_comp_gb: f64 = entry
                .companions
                .iter()
                .filter(|c| !c.optional)
                .map(|c| c.size_gb)
                .sum();
            let total_bundle_size_gb = ((entry.size_gb + req_comp_gb) * 100.0).round() / 100.0;
            let sort_name = entry.name.clone();
            let obj = Json::obj(vec![
                ("id", Json::Str(entry.id)),
                ("name", Json::Str(entry.name)),
                ("file_name", Json::Str(entry.file_name)),
                ("provider", Json::Str(entry.provider)),
                ("params", Json::Str(entry.params)),
                ("quant", Json::Str(entry.quant)),
                ("size_gb", Json::Num(entry.size_gb)),
                ("total_bundle_size_gb", Json::Num(total_bundle_size_gb)),
                ("min_ram_gb", Json::Num(entry.min_ram_gb as f64)),
                ("badge", Json::Str(entry.badge)),
                ("url", Json::Str(entry.url)),
                ("download_url", Json::Str(entry.download_url.clone())),
                ("bundle_subdir", Json::Str(entry.bundle_subdir)),
                ("supports_direct_download", Json::Bool(!entry.download_url.is_empty())),
                ("format", Json::Str(format.to_string())),
                ("tarkh_tier", Json::Str(tier.to_string())),
                ("tarkh_tier_rank", Json::Num(rank as f64)),
                ("drafter_kind", Json::Str(entry.drafter_kind)),
                ("has_drafter", Json::Bool(has_drafter)),
                ("has_vision", Json::Bool(entry.has_vision)),
                ("has_steer", Json::Bool(has_steer)),
                ("is_abliterated", Json::Bool(is_abliterated)),
                ("is_unpruned", Json::Bool(entry.is_unpruned)),
                ("tarkh_native", Json::Bool(entry.tarkh_native)),
                ("installed_path", Json::Str(installed_path)),
                ("installed_drafter", Json::Str(installed_drafter)),
                ("installed_ple", Json::Str(installed_ple)),
                ("installed_mmproj", Json::Str(installed_mmproj)),
                ("installed_steer", Json::Str(installed_steer)),
                ("companions", Json::Arr(companions_json)),
            ]);
            (rank, entry.min_ram_gb, sort_name, obj)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    rows.into_iter().map(|(_, _, _, j)| j).collect()
}

/// Verified 1-tap downloadable `mmproj` Vision module descriptors matching Mobile & Android.
pub fn vision_companion_for(model_name: &str) -> Option<(&'static str, &'static str, f64)> {
    let norm: String = model_name
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { ' ' })
        .collect();
    if norm.contains("qwen4") || norm.contains("qwen 4") {
        return Some((
            "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            0.57,
        ));
    }
    if norm.contains("qwen3.5") || norm.contains("qwen3 5") {
        if norm.contains("9b") {
            return Some((
                "mmproj-Qwen3.5-9B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf",
                0.86,
            ));
        }
        if norm.contains("4b") {
            return Some((
                "mmproj-Qwen3.5-4B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf",
                0.63,
            ));
        }
        if norm.contains("2b") {
            return Some((
                "mmproj-Qwen3.5-2B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
                0.62,
            ));
        }
    }
    if norm.contains("gemma 4") || norm.contains("gemma4") {
        if norm.contains("e4b") {
            return Some((
                "mmproj-Gemma-4-E4B-F16.gguf",
                "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf",
                0.92,
            ));
        }
        if norm.contains("e2b") {
            return Some((
                "mmproj-Gemma-4-E2B-F16.gguf",
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf",
                0.92,
            ));
        }
    }
    if norm.contains("ministral 3") && norm.contains("3b") {
        return Some((
            "mmproj-Ministral-3-3B-F16.gguf",
            "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/mmproj-F16.gguf",
            0.78,
        ));
    }
    None
}

fn vision_companion_json(model_name: &str) -> Json {
    match vision_companion_for(model_name) {
        Some((file_name, url, size_gb)) => Json::obj(vec![
            ("file_name", Json::Str(file_name.to_string())),
            ("url", Json::Str(url.to_string())),
            ("size_gb", Json::Num(size_gb)),
        ]),
        None => Json::Null,
    }
}

pub fn bundles_to_json(models_dir: &str, scanned_dirs: &[PathBuf], bundles: &[ModelBundle]) -> Json {
    let b_json: Vec<Json> = bundles
        .iter()
        .map(|b| {
            let files: Vec<Json> = b
                .files
                .iter()
                .map(|f| {
                    Json::obj(vec![
                        ("name", Json::Str(f.name.clone())),
                        ("path", Json::Str(f.path.to_string_lossy().into_owned())),
                        ("role", Json::Str(f.role.as_str().to_string())),
                        ("size_bytes", Json::Num(f.size_bytes as f64)),
                    ])
                })
                .collect();
            let badges: Vec<Json> = b.badges.iter().map(|x| Json::Str(x.clone())).collect();
            let rank = tier_rank(b.tarkh_tier);
            Json::obj(vec![
                ("id", Json::Str(b.primary_path.to_string_lossy().into_owned())),
                ("name", Json::Str(b.name.clone())),
                ("file_name", Json::Str(b.file_name.clone())),
                ("format", Json::Str(b.format.to_string())),
                ("tarkh_tier", Json::Str(b.tarkh_tier.to_string())),
                ("tarkh_tier_rank", Json::Num(rank as f64)),
                (
                    "drafter_kind",
                    Json::Str(b.drafter_kind.unwrap_or("").to_string()),
                ),
                ("has_drafter", Json::Bool(b.drafter_kind.is_some())),
                ("dir", Json::Str(b.dir.to_string_lossy().into_owned())),
                ("primary_path", Json::Str(b.primary_path.to_string_lossy().into_owned())),
                ("primary_size_bytes", Json::Num(b.primary_size_bytes as f64)),
                ("total_size_bytes", Json::Num(b.total_size_bytes as f64)),
                ("files", Json::Arr(files)),
                ("badges", Json::Arr(badges)),
                (
                    "drafter_path",
                    b.drafter_path
                        .as_ref()
                        .map(|p| Json::Str(p.to_string_lossy().into_owned()))
                        .unwrap_or(Json::Str(String::new())),
                ),
                (
                    "drafter_flag",
                    b.drafter_flag
                        .map(|f| Json::Str(f.to_string()))
                        .unwrap_or(Json::Str(String::new())),
                ),
                (
                    "mmproj_path",
                    b.mmproj_path
                        .as_ref()
                        .map(|p| Json::Str(p.to_string_lossy().into_owned()))
                        .unwrap_or(Json::Str(String::new())),
                ),
                ("has_vision", Json::Bool(b.mmproj_path.is_some())),
                (
                    "steer_path",
                    b.steer_path
                        .as_ref()
                        .map(|p| Json::Str(p.to_string_lossy().into_owned()))
                        .unwrap_or(Json::Str(String::new())),
                ),
                ("has_steer", Json::Bool(b.steer_path.is_some())),
                (
                    "is_abliterated",
                    Json::Bool({
                        let low_b = format!("{} {}", b.name, b.file_name).to_ascii_lowercase();
                        low_b.contains("abliterated") || low_b.contains("uncensored")
                    }),
                ),
                (
                    "missing_vision",
                    if b.mmproj_path.is_none() {
                        vision_companion_json(&b.name)
                    } else {
                        Json::Null
                    },
                ),
                ("in_models_dir", Json::Bool(b.in_models_dir)),
            ])
        })
        .collect();

    let catalog = build_catalog_json(bundles);

    Json::obj(vec![
        ("models_dir", Json::Str(models_dir.to_string())),
        (
            "scanned_dirs",
            Json::Arr(
                scanned_dirs
                    .iter()
                    .map(|p| Json::Str(p.to_string_lossy().into_owned()))
                    .collect(),
            ),
        ),
        ("bundles", Json::Arr(b_json)),
        ("catalog", Json::Arr(catalog)),
    ])
}

/// Collects canonicalized allowed root directories (user HOME, configured models_dir, workspace)
/// for local model scanning and safe bundle move destinations.
pub fn allowed_model_roots(cfg_models_dir: &str, workspace: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();
    let mut push_root = |p: PathBuf| {
        if let Ok(canon) = fs::canonicalize(&p) {
            if canon.is_dir() && canon.parent().is_some() && seen.insert(canon.clone()) {
                roots.push(canon);
            }
        }
    };
    if !cfg_models_dir.trim().is_empty() {
        push_root(PathBuf::from(cfg_models_dir.trim()));
    }
    if !workspace.as_os_str().is_empty() {
        push_root(workspace.to_path_buf());
    }
    if let Ok(home) = env::var("HOME") {
        let h = home.trim();
        if !h.is_empty() && h != "/" {
            push_root(PathBuf::from(h));
        }
    }
    roots
}

/// Validates a user-supplied directory override for `/api/models/local?dir=`.
/// Canonicalized target MUST reside inside the user's home, configured models_dir, or workspace directory;
/// arbitrary filesystem paths such as `/` or `/etc` are rejected with HTTP 403.
pub fn validate_scan_dir(
    requested_dir: &str,
    cfg_models_dir: &str,
    workspace: &Path,
) -> Result<PathBuf, (u16, String)> {
    let trimmed = requested_dir.trim();
    if trimmed.is_empty() {
        return Err((400, "dir parameter is empty".into()));
    }
    let roots = allowed_model_roots(cfg_models_dir, workspace);
    let canon = fs::canonicalize(trimmed)
        .map_err(|_| (403, "directory not accessible or outside allowed roots".into()))?;
    if !canon.is_dir() {
        return Err((400, "requested path is not a directory".into()));
    }
    if !roots.iter().any(|r| canon.starts_with(r)) {
        return Err((
            403,
            "directory is outside allowed home/models/workspace directories".into(),
        ));
    }
    Ok(canon)
}

fn verify_inside_models_dir(models_dir: &str, target: &Path) -> Result<(PathBuf, PathBuf), (u16, String)> {
    if models_dir.trim().is_empty() {
        return Err((400, "models_dir is not configured; set Models Directory first".into()));
    }
    let canon_root = fs::canonicalize(models_dir.trim())
        .map_err(|e| (400, format!("models_dir invalid: {}", e)))?;
    if !canon_root.is_dir() {
        return Err((400, "models_dir is not a directory".into()));
    }
    let canon_target = fs::canonicalize(target)
        .map_err(|_| (403, "target file not found or inaccessible".into()))?;
    if !canon_target.starts_with(&canon_root) {
        return Err((403, "path escapes configured models_dir".into()));
    }
    if !canon_target.is_file() || !is_allowed_model_ext(&canon_target) {
        return Err((403, "target is not an allowed model bundle file".into()));
    }
    Ok((canon_root, canon_target))
}

fn companion_shared_with_siblings(dir: &Path, target_primary: &Path, comp_path: &Path) -> bool {
    let bundles = scan_single_dir(dir, None);
    for b in bundles {
        if b.primary_path == target_primary {
            continue;
        }
        if b.files.iter().any(|f| f.path == comp_path) {
            return true;
        }
    }
    false
}

pub fn delete_bundle(
    models_dir: &str,
    primary_path_str: &str,
    include_companions: bool,
) -> Result<(Vec<String>, u64), (u16, String)> {
    let (canon_root, canon_primary) = verify_inside_models_dir(models_dir, Path::new(primary_path_str))?;
    let dir = canon_primary
        .parent()
        .ok_or((400, "invalid model path".to_string()))?;

    let mut to_delete: Vec<PathBuf> = vec![canon_primary.clone()];
    if include_companions {
        let bundles = scan_single_dir(dir, Some(&canon_root));
        if let Some(b) = bundles.into_iter().find(|b| b.primary_path == canon_primary) {
            for f in b.files {
                if f.path == canon_primary {
                    continue;
                }
                if companion_shared_with_siblings(dir, &canon_primary, &f.path) {
                    continue;
                }
                if let Ok((_, canon_c)) = verify_inside_models_dir(models_dir, &f.path) {
                    to_delete.push(canon_c);
                }
            }
        }
    }

    let mut deleted = Vec::new();
    let mut freed_bytes = 0u64;
    for p in to_delete {
        let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        fs::remove_file(&p).map_err(|e| (500, format!("failed deleting {}: {}", p.display(), e)))?;
        freed_bytes = freed_bytes.saturating_add(sz);
        deleted.push(p.to_string_lossy().into_owned());
    }
    Ok((deleted, freed_bytes))
}

fn copy_and_verify(src: &Path, dst: &Path) -> io::Result<u64> {
    let src_len = fs::metadata(src)?.len();
    let mut tmp = unique_tmp_path_for(dst, "tarkh_moving");
    if tmp == dst {
        tmp = dst.with_file_name(format!(".tarkh_moving_{}", std::process::id()));
    }
    let res = (|| -> io::Result<u64> {
        let copied = fs::copy(src, &tmp)?;
        if copied != src_len {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("short copy: expected {} bytes, wrote {}", src_len, copied),
            ));
        }
        let tmp_len = fs::metadata(&tmp)?.len();
        if tmp_len != src_len {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("verified size mismatch: expected {}, got {}", src_len, tmp_len),
            ));
        }
        if let Ok(f) = fs::OpenOptions::new().read(true).open(&tmp) {
            let _ = f.sync_all();
        }
        fs::rename(&tmp, dst)?;
        Ok(src_len)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn move_file_safe(src: &Path, dst: &Path) -> io::Result<u64> {
    let src_len = fs::metadata(src)?.len();
    if let Ok(cdst) = fs::canonicalize(dst) {
        if cdst == src {
            return Ok(src_len);
        }
    }
    if dst.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("destination already exists: {}", dst.display()),
        ));
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(src_len),
        Err(_) => {
            let verified = copy_and_verify(src, dst)?;
            fs::remove_file(src)?;
            Ok(verified)
        }
    }
}

pub fn move_bundle(
    models_dir: &str,
    workspace: &Path,
    primary_path_str: &str,
    dest_dir_str: &str,
    include_companions: bool,
) -> Result<Vec<(String, String, u64)>, (u16, String)> {
    let dest_trim = dest_dir_str.trim();
    if dest_trim.is_empty() {
        return Err((400, "dest_dir is required".into()));
    }
    let (canon_root, canon_primary) = verify_inside_models_dir(models_dir, Path::new(primary_path_str))?;
    let src_dir = canon_primary
        .parent()
        .ok_or((400, "invalid model path".to_string()))?;

    let dest_dir = PathBuf::from(dest_trim);
    // Validate nearest existing ancestor of dest_dir is inside allowed roots before creating directories
    let roots = allowed_model_roots(models_dir, workspace);
    let mut probe = dest_dir.as_path();
    let mut ancestor_ok = false;
    while !probe.as_os_str().is_empty() {
        if probe.exists() {
            if let Ok(ca) = fs::canonicalize(probe) {
                ancestor_ok = roots.iter().any(|r| ca.starts_with(r));
            }
            break;
        }
        match probe.parent() {
            Some(p) if p != probe => probe = p,
            _ => break,
        }
    }
    if !ancestor_ok {
        return Err((403, "dest_dir escapes allowed home/models/workspace directories".into()));
    }
    fs::create_dir_all(&dest_dir)
        .map_err(|e| (400, format!("cannot create destination directory: {}", e)))?;
    let canon_dest = fs::canonicalize(&dest_dir)
        .map_err(|e| (400, format!("invalid destination directory: {}", e)))?;
    if !canon_dest.is_dir() {
        return Err((400, "dest_dir is not a directory".into()));
    }
    if !roots.iter().any(|r| canon_dest.starts_with(r)) {
        return Err((403, "dest_dir escapes allowed home/models/workspace directories".into()));
    }
    if canon_dest == fs::canonicalize(src_dir).unwrap_or_else(|_| src_dir.to_path_buf()) {
        return Err((400, "destination directory is the same as source directory".into()));
    }

    let mut plan: Vec<(PathBuf, bool)> = vec![(canon_primary.clone(), false)]; // (path, copy_only)
    if include_companions {
        let bundles = scan_single_dir(src_dir, Some(&canon_root));
        if let Some(b) = bundles.into_iter().find(|b| b.primary_path == canon_primary) {
            for f in b.files {
                if f.path == canon_primary {
                    continue;
                }
                if let Ok((_, canon_c)) = verify_inside_models_dir(models_dir, &f.path) {
                    let shared = companion_shared_with_siblings(src_dir, &canon_primary, &canon_c);
                    plan.push((canon_c, shared));
                }
            }
        }
    }

    // Preserve dedicated model folder when moving generically named `model.tarkh` / `model.gguf`
    let target_dir = if let Some(prim_fname) = canon_primary.file_name().and_then(|s| s.to_str()) {
        if is_generic_model_filename(prim_fname) {
            if let Some(parent_name) = src_dir.file_name().and_then(|s| s.to_str()) {
                if !is_generic_dir_name(parent_name) {
                    let sub = canon_dest.join(parent_name);
                    fs::create_dir_all(&sub)
                        .map_err(|e| (500, format!("cannot create model subfolder {}: {}", sub.display(), e)))?;
                    sub
                } else {
                    canon_dest.clone()
                }
            } else {
                canon_dest.clone()
            }
        } else {
            canon_dest.clone()
        }
    } else {
        canon_dest.clone()
    };

    let mut moved = Vec::new();
    for (src, copy_only) in plan {
        let fname = src
            .file_name()
            .ok_or((400, "invalid source filename".to_string()))?;
        let dst = target_dir.join(fname);
        let sz = if copy_only {
            if dst.exists() {
                fs::metadata(&dst).map(|m| m.len()).unwrap_or(0)
            } else {
                copy_and_verify(&src, &dst)
                    .map_err(|e| (500, format!("failed copying {}: {}", src.display(), e)))?
            }
        } else {
            move_file_safe(&src, &dst)
                .map_err(|e| (500, format!("failed moving {}: {}", src.display(), e)))?
        };
        moved.push((
            src.to_string_lossy().into_owned(),
            dst.to_string_lossy().into_owned(),
            sz,
        ));
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn classify_and_family_matching() {
        assert_eq!(classify_filename("Qwen4-35B-A3B-256E-Unpruned.gguf"), Some(FileRole::PrimaryModel));
        assert_eq!(classify_filename("model.tarkh"), Some(FileRole::PrimaryModel));
        assert_eq!(classify_filename("Qwen3-0.6B.tarkh"), Some(FileRole::PrimaryModel));
        assert_eq!(classify_filename("mtp-Qwen4-35B-A3B-Q40.gguf"), Some(FileRole::DrafterMtp));
        assert_eq!(classify_filename("nanbeige43-dflash2-q4.pack"), Some(FileRole::DrafterDflash2));
        assert_eq!(classify_filename("qwen4-eagle3.bin"), Some(FileRole::DrafterEagle3));
        assert_eq!(classify_filename("mmproj-Qwen4-35B-A3B-Q8_0.gguf"), Some(FileRole::VisionMmproj));
        assert_eq!(
            classify_filename("MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors"),
            Some(FileRole::Prefetch)
        );
        assert_eq!(detect_family("Qwen4-35B-A3B.gguf"), "qwen4");
        assert_eq!(detect_family("mtp-Qwen4-35B.gguf"), "qwen4");
        assert_eq!(detect_family("nanbeige43-dflash2-q4.pack"), "nanbeige");
        assert!(is_zero_pruned_name("Qwen4-35B-A3B-256E-Unpruned.gguf"));
        assert!(is_zero_pruned_name("Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf"));
        assert!(!is_zero_pruned_name("Qwen4-35B-A3B-96E-BF16-BalREAP.gguf"));
    }

    #[test]
    fn resolves_parent_folder_for_generic_model_filenames_and_classifies_3_tiers() {
        let p_tarkh = Path::new("/home/user/models/Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh");
        assert_eq!(
            resolve_display_name(p_tarkh, "model.tarkh"),
            "Qwen4-35B-A3B-Tarkh-v1-Apex20"
        );
        assert_eq!(detect_model_format("model.tarkh"), "tarkh");
        assert_eq!(
            classify_tarkh_tier("tarkh", "Qwen4-35B-A3B-Tarkh-v1-Apex20", "model.tarkh", "", false),
            "tarkh_native"
        );

        let p_weights = Path::new("/home/user/models/Qwen3-0.6B-Tarkh-V2/weights.tarkh");
        assert_eq!(resolve_display_name(p_weights, "weights.tarkh"), "Qwen3-0.6B-Tarkh-V2");
        assert_eq!(detect_model_format("weights.tarkh"), "tarkh");
        assert_eq!(
            classify_tarkh_tier("tarkh", "Qwen3-0.6B-Tarkh-V2", "weights.tarkh", "", false),
            "tarkh_native"
        );

        // Generic parent dir `models` must not replace filename with "models"
        let p_flat = Path::new("/home/user/models/model.tarkh");
        assert_eq!(resolve_display_name(p_flat, "model.tarkh"), "model.tarkh");

        // Tier 2 (Tarkh Sauce) tokens + drafter pairing
        for sample in [
            "Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf",
            "Qwen3-4B-Apex-RCO-Q4_0.gguf",
            "Qwen4-Super20-Q4.gguf",
            "Qwen4-Turbo20-Q4.gguf",
            "Qwen4-Ultra20-Q4.gguf",
            "Quanta-Model-Q4.gguf",
            "RTorney-Custom-Q4.gguf",
        ] {
            assert_eq!(
                classify_tarkh_tier("gguf", sample, sample, "", false),
                "tarkh_sauce",
                "expected tarkh_sauce for {}",
                sample
            );
        }
        assert_eq!(
            classify_tarkh_tier("gguf", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf", "", true),
            "tarkh_sauce"
        );

        // Tier 3 (Standard community GGUF: never falsely matched by ancestor path containing "tarkh")
        assert_eq!(
            classify_tarkh_tier("gguf", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q4_K_M.gguf", "", false),
            "gguf_standard"
        );
        assert_eq!(
            classify_tarkh_tier("gguf", "gemma-4-E2B-Q4_K_M.gguf", "gemma-4-E2B-Q4_K_M.gguf", "", false),
            "gguf_standard"
        );
    }

    #[test]
    fn subdir_scan_discovers_tarkh_and_sorts_by_tier() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = env::temp_dir().join(format!("tarkh_models_tier_test_{}", ts));
        let apex_dir = root.join("Qwen4-35B-A3B-Tarkh-v1-Apex20");
        let minicpm5_dir = root.join("MiniCPM5-15B-Tarkh");
        fs::create_dir_all(&apex_dir).unwrap();
        fs::create_dir_all(&minicpm5_dir).unwrap();
        fs::write(apex_dir.join("model.tarkh"), b"TARKH001").unwrap();
        fs::write(apex_dir.join("qwen4-dflash2-q4.pack"), b"DF2").unwrap();
        fs::write(minicpm5_dir.join("model.tarkh"), b"TARKH001").unwrap();
        fs::write(root.join("Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf"), b"GGUF").unwrap();
        fs::write(root.join("Qwen3.5-9B-Q4_K_M.gguf"), b"GGUF").unwrap();

        let (_dirs, bundles) = scan_local_bundles(root.to_str().unwrap(), &root, "");
        let _ = fs::remove_dir_all(&root);

        let our_bundles: Vec<&ModelBundle> = bundles
            .iter()
            .filter(|b| b.in_models_dir)
            .collect();
        assert_eq!(our_bundles.len(), 4);
        assert_eq!(our_bundles[0].tarkh_tier, "tarkh_native");
        assert_eq!(our_bundles[1].tarkh_tier, "tarkh_native");
        assert_eq!(our_bundles[2].tarkh_tier, "tarkh_sauce");
        assert_eq!(our_bundles[3].tarkh_tier, "gguf_standard");

        let apex = our_bundles
            .iter()
            .find(|b| b.name == "Qwen4-35B-A3B-Tarkh-v1-Apex20")
            .unwrap();
        assert_eq!(apex.format, "tarkh");
        assert_eq!(apex.file_name, "model.tarkh");
        assert_eq!(apex.drafter_kind, Some("DFLASH-2"));

        let minicpm5 = our_bundles
            .iter()
            .find(|b| b.name == "MiniCPM5-15B-Tarkh")
            .unwrap();
        assert_eq!(minicpm5.format, "tarkh");
        assert_eq!(minicpm5.file_name, "model.tarkh");
    }

    #[test]
    fn ple_table_classified_as_companion_and_vision_companion_resolved() {
        assert_eq!(classify_filename("qwen4_ple.tarkh"), Some(FileRole::PleTable));
        assert_eq!(FileRole::PleTable.cli_flag(), Some("--ple-file"));
        assert_eq!(classify_filename("Qwen4-35B-A3B-Tarkh-v2.steer"), Some(FileRole::SteerVector));
        assert_eq!(FileRole::SteerVector.cli_flag(), Some("--steer"));
        let (fname, url, sz) = vision_companion_for("Qwen4-35B-A3B-Tarkh-v2-PV").unwrap();
        assert_eq!(fname, "mmproj-Qwen4-35B-A3B-Q8_0.gguf");
        assert!(url.starts_with("https://huggingface.co/"));
        assert!(sz > 0.4 && sz < 1.0);
        assert!(vision_companion_for("MiniCPM5-15B-A2.5B-Tarkh-v2-PV").is_none());
    }

    #[test]
    fn companion_detection_prevents_tarkh_gguf_cross_contamination_and_prefers_v2_pack() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = env::temp_dir().join(format!("tarkh_cross_contam_test_{}", ts));
        let sub = root.join("qwen4");
        fs::create_dir_all(&sub).unwrap();

        let q4_tarkh = sub.join("Qwen4-35B-A3B-Tarkh-v2.tarkh");
        let q4_gguf = sub.join("Qwen4-35B-A3B-256E-Unpruned.gguf");
        let q4_ple = sub.join("qwen4_ple.tarkh");
        let q4_df2_v2 = sub.join("qwen4-35b-dflash2-tarkh-v2.pack");
        let q4_df2_old = sub.join("qwen4-dflash2-q4.pack");
        let q4_mtp = sub.join("mtp-Qwen4-35B-A3B-Q40.gguf");
        let q4_mm = sub.join("mmproj-Qwen4-35B-A3B-Q8_0.gguf");

        for p in [
            &q4_tarkh,
            &q4_gguf,
            &q4_ple,
            &q4_df2_v2,
            &q4_df2_old,
            &q4_mtp,
            &q4_mm,
        ] {
            fs::write(p, b"DATA").unwrap();
        }

        let gguf_comp = detect_companions_for_model(&q4_gguf);
        assert!(
            gguf_comp.ple.is_none(),
            "legacy Qwen4 .gguf must NEVER pick up qwen4_ple.tarkh: {:?}",
            gguf_comp.ple
        );
        let (gguf_flag, gguf_drafter) = gguf_comp.drafter.expect("legacy Qwen4 .gguf should pick MTP drafter");
        assert_eq!(gguf_flag, "--draft-model");
        assert!(
            gguf_drafter.ends_with("mtp-Qwen4-35B-A3B-Q40.gguf"),
            "legacy Qwen4 .gguf must pick MTP instead of .tarkh drafter: {:?}",
            gguf_drafter
        );
        assert!(gguf_comp.mmproj.as_ref().unwrap().ends_with("mmproj-Qwen4-35B-A3B-Q8_0.gguf"));

        let tarkh_comp = detect_companions_for_model(&q4_tarkh);
        assert!(
            tarkh_comp.ple.as_ref().unwrap().ends_with("qwen4_ple.tarkh"),
            "Qwen4 .tarkh must pick qwen4_ple.tarkh"
        );
        let (tarkh_flag, tarkh_drafter) = tarkh_comp.drafter.expect("Qwen4 .tarkh should pick v2 .pack drafter");
        assert_eq!(tarkh_flag, "--dflash2");
        assert!(
            tarkh_drafter.ends_with("qwen4-35b-dflash2-tarkh-v2.pack"),
            "Qwen4 .tarkh must prefer tarkh-v2 .pack over older .pack: {:?}",
            tarkh_drafter
        );
        assert!(tarkh_comp.mmproj.as_ref().unwrap().ends_with("mmproj-Qwen4-35B-A3B-Q8_0.gguf"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn detect_companions_scans_parent_dir_and_sibling_drafters_folder() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = env::temp_dir().join(format!("tarkh_parent_scan_test_{}", ts));
        let q4_sub = root.join("Qwen4-35B-A3B-Tarkh-v2");
        let cpm_sub = root.join("MiniCPM5-15B-A2.5B-Tarkh-v2");
        let drafters_dir = root.join("drafters");
        fs::create_dir_all(&q4_sub).unwrap();
        fs::create_dir_all(&cpm_sub).unwrap();
        fs::create_dir_all(&drafters_dir).unwrap();

        let q4_model = q4_sub.join("model.tarkh");
        let cpm_model = cpm_sub.join("model.tarkh");
        fs::write(&q4_model, b"TARKH001").unwrap();
        fs::write(&cpm_model, b"TARKH001").unwrap();
        // Shared companions in parent dir and sibling `drafters/` dir
        fs::write(root.join("qwen4_ple.tarkh"), b"PLE").unwrap();
        fs::write(root.join("mmproj-Qwen4-35B-A3B-Q8_0.gguf"), b"MM").unwrap();
        fs::write(drafters_dir.join("qwen4-35b-dflash2-tarkh-v2.pack"), b"DF2").unwrap();
        fs::write(drafters_dir.join("minicpm5-15b-eagle3-tarkh-v2.pack"), b"E3").unwrap();

        let q4_comp = detect_companions_for_model(&q4_model);
        assert!(q4_comp.ple.as_ref().unwrap().ends_with("qwen4_ple.tarkh"));
        assert!(q4_comp.mmproj.as_ref().unwrap().ends_with("mmproj-Qwen4-35B-A3B-Q8_0.gguf"));
        let (q4_flag, q4_dr) = q4_comp.drafter.expect("should find Qwen4 drafter in sibling drafters/");
        assert_eq!(q4_flag, "--dflash2");
        assert!(q4_dr.ends_with("qwen4-35b-dflash2-tarkh-v2.pack"));

        let cpm_comp = detect_companions_for_model(&cpm_model);
        assert!(cpm_comp.ple.is_none(), "MiniCPM5 must not pick up qwen4_ple.tarkh");
        assert!(cpm_comp.mmproj.is_none(), "MiniCPM5 must not pick up Qwen4 mmproj");
        let (cpm_flag, cpm_dr) = cpm_comp.drafter.expect("should find MiniCPM5 EAGLE-3 in sibling drafters/");
        assert_eq!(cpm_flag, "--eagle3");
        assert!(cpm_dr.ends_with("minicpm5-15b-eagle3-tarkh-v2.pack"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn desktop_catalog_tarkh_v2_specs_and_companions_complete() {
        let cat = build_catalog_json(&[]);
        let find_entry = |id: &str| {
            cat.iter()
                .find(|j| j.get("id").and_then(|x| x.as_str()) == Some(id))
                .unwrap_or_else(|| panic!("missing catalog entry {}", id))
        };

        let cpm = find_entry("minicpm5_15b_tarkh_v2");
        assert_eq!(cpm.get("quant").and_then(|x| x.as_str()), Some("TARKH-VQ · 2.31 bpw"));
        assert_eq!(cpm.get("size_gb").and_then(|x| x.as_f64()), Some(4.04));
        assert_eq!(cpm.get("drafter_kind").and_then(|x| x.as_str()), Some("DSpark-Q4"));
        assert!(
            !cpm.get("badge").and_then(|x| x.as_str()).unwrap_or("").is_empty(),
            "minicpm5_15b_tarkh_v2 must expose a non-empty benchmark badge"
        );

        let q4 = find_entry("qwen4_35b_tarkh_v2");
        let q4_comps = match q4.get("companions") {
            Some(Json::Arr(a)) => a,
            other => panic!("qwen4_35b_tarkh_v2 missing companions array: {:?}", other),
        };
        let q4_names: Vec<&str> = q4_comps
            .iter()
            .filter_map(|c| c.get("file_name").and_then(|x| x.as_str()))
            .collect();
        assert!(q4_names.contains(&"qwen4_ple.tarkh"));
        assert!(q4_names.contains(&"qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack"));
        assert!(q4_names.contains(&"mmproj-Qwen4-35B-A3B-Q8_0.gguf"));

        for tier_id in ["qwen4_35b_tarkh_v2_l", "qwen4_35b_tarkh_v2_xl"] {
            let te = find_entry(tier_id);
            let tcomps = match te.get("companions") {
                Some(Json::Arr(a)) => a,
                other => panic!("{} missing companions array: {:?}", tier_id, other),
            };
            assert!(tcomps.iter().any(|c| c.get("file_name").and_then(|x| x.as_str()) == Some("qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack")));
            assert!(tcomps.iter().any(|c| c.get("file_name").and_then(|x| x.as_str()) == Some("qwen4_ple.tarkh")));
        }

        for (id, expected_pack) in [
            ("inkling_2_mini_tarkh_v2", "inkling2-mini-dflash2-tarkh-v2.pack"),
            ("minicpm5_15b_tarkh_v2", "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"),
            ("nanbeige_4_3_tarkh_v2", "nanbeige43-3b-dflash2-tarkh-v2.pack"),
        ] {
            let entry = find_entry(id);
            let comps = match entry.get("companions") {
                Some(Json::Arr(a)) => a,
                other => panic!("{} missing companions array: {:?}", id, other),
            };
            assert!(
                comps
                    .iter()
                    .any(|c| c.get("file_name").and_then(|x| x.as_str()) == Some(expected_pack)),
                "{} missing expected companion {}",
                id,
                expected_pack
            );
        }
    }

    #[test]
    fn unique_tmp_path_preserves_extension_and_avoids_same_stem_collisions() {
        let a = unique_tmp_path_for(Path::new("/tmp/foo.tarkh"), "tarkh_moving");
        let b = unique_tmp_path_for(Path::new("/tmp/foo.gguf"), "tarkh_moving");
        let c = unique_tmp_path_for(Path::new("/tmp/foo.tarkh"), "tarkh_moving");
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert!(a.file_name().unwrap().to_string_lossy().contains("foo.tarkh"));
        assert!(b.file_name().unwrap().to_string_lossy().contains("foo.gguf"));
    }

    #[test]
    fn catalog_download_plans_expose_direct_hf_urls_and_companions() {
        let cpm = catalog_download_plan("minicpm5_15b_tarkh_v2", false)
            .expect("minicpm5_15b_tarkh_v2 must have a direct bundle download plan");
        assert!(cpm.bundle_subdir.starts_with("MiniCPM5-15B-A2.5B-Tarkh"));
        assert!(cpm.files.len() >= 2 && cpm.files.len() <= 3);
        assert_eq!(cpm.files[0].file_name, "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh");
        assert!(cpm.files[0].url.starts_with("https://huggingface.co/RTorney/"));
        assert!(cpm.files.iter().any(|f| f.file_name == "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"));
        assert!(is_validated_catalog_download_url(&cpm.files[0].url));
        assert!(is_validated_catalog_download_url(&cpm.files[1].url));

        let q4_req = catalog_download_plan("qwen4_35b_tarkh_v2", false).unwrap();
        assert!(q4_req.files.len() >= 3, "Qwen4 v2 required bundle = model + PLE + DFLASH-2 (+ optional steer)");
        assert!(q4_req.files.iter().any(|f| f.file_name == "qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack"));
        let q4_all = catalog_download_plan("qwen4_35b_tarkh_v2", true).unwrap();
        assert!(q4_all.files.len() >= q4_req.files.len());

        // Community Tier-3 search entry must NOT expose a direct download plan
        assert!(catalog_download_plan("gemma_4_e2b", false).is_none());
        assert!(!is_validated_catalog_download_url("https://huggingface.co/evil/repo/resolve/main/a.tarkh"));

        // MiniCPM-o 5.5 must be in embedded v2.5 catalog and strictly isolated from minicpm5 family!
        assert_eq!(detect_family("MiniCPM-o-5_5-Tarkh-v2-M.tarkh"), "minicpm-o");
        assert_eq!(detect_family("MiniCPM-o-5_5-Abliterated-Tarkh-v2-S.tarkh"), "minicpm-o");
        assert_eq!(detect_family("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh"), "minicpm5");
        let o55_plan = catalog_download_plan("minicpm_o_5_5_tarkh_v2_m", false)
            .expect("MiniCPM-o 5.5 must be in compiled-in v2.5 catalog");
        assert_eq!(o55_plan.files[0].file_name, "MiniCPM-o-5_5-Tarkh-v2-M.tarkh");
        let o55_l_plan = catalog_download_plan("minicpm_o_5_5_tarkh_v2_l", false)
            .expect("MiniCPM-o 5.5 v2-L HQ must be in compiled-in v2.5 catalog");
        assert_eq!(o55_l_plan.files[0].file_name, "MiniCPM-o-5_5-Tarkh-v2-L.tarkh");
        let o55_xl_plan = catalog_download_plan("minicpm_o_5_5_tarkh_v2_xl", false)
            .expect("MiniCPM-o 5.5 v2-XL HQ must be in compiled-in v2.5 catalog");
        assert_eq!(o55_xl_plan.files[0].file_name, "MiniCPM-o-5_5-Tarkh-v2-XL.tarkh");

        let cat = build_catalog_json(&[]);
        let cpm_j = cat
            .iter()
            .find(|j| j.get("id").and_then(|x| x.as_str()) == Some("minicpm5_15b_tarkh_v2"))
            .unwrap();
        assert_eq!(cpm_j.get("supports_direct_download").and_then(|x| x.as_bool()), Some(true));
        assert!(cpm_j.get("bundle_subdir").and_then(|x| x.as_str()).unwrap_or("").starts_with("MiniCPM5-15B-A2.5B-Tarkh"));
        assert!(cpm_j.get("total_bundle_size_gb").and_then(|x| x.as_f64()).unwrap_or(0.0) >= 4.25);

        // New v2.1 MiniCPM5 S/L & Inkling-2-Mini S/L tiers must be present with companions; legacy v1.3 GGUFs removed
        for new_id in ["minicpm5_15b_tarkh_v2_s", "minicpm5_15b_tarkh_v2_l"] {
            let p = catalog_download_plan(new_id, false).expect("MiniCPM5 v2.1 tier must be downloadable");
            assert!(p.files.iter().any(|f| f.file_name == "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"));
        }
        for new_id in ["inkling_2_mini_tarkh_v2_s", "inkling_2_mini_tarkh_v2_l"] {
            let p = catalog_download_plan(new_id, false).expect("Inkling-2-Mini v2.1 tier must be downloadable");
            assert!(p.files.iter().any(|f| f.file_name == "inkling2-mini-dflash2-tarkh-v2.pack"));
        }
        for legacy_id in ["qwen4_35b_a3b", "minicpm5_15b_a2_5b", "inkling_2_mini"] {
            assert!(catalog_download_plan(legacy_id, false).is_none(), "legacy v1.3 GGUF {} must be removed", legacy_id);
        }
    }

    #[test]
    fn dynamic_signed_catalog_verifies_gates_and_supports_idempotent_bundle_install() {
        let raw_json = fs::read("../catalog/tarkh-catalog-v2.json")
            .expect("catalog/tarkh-catalog-v2.json must exist");
        let sig_hex = fs::read_to_string("../catalog/tarkh-catalog-v2.sig")
            .expect("catalog/tarkh-catalog-v2.sig must exist");

        // 1. Real signed catalog parses cleanly on 2.5.0 with all Tarkh Native models & companions
        let (entries, skipped) = verify_and_parse_dynamic_catalog(
            &raw_json,
            sig_hex.trim(),
            TARKH_CATALOG_PUBKEY_HEX,
            "2.5.0",
        )
        .expect("real signed catalog must verify and parse");
        assert_eq!(skipped, 0);
        assert!(entries.iter().any(|e| e.id == "qwen4_35b_tarkh_v2"));
        assert!(entries.iter().any(|e| e.id == "minicpm_o_5_5_tarkh_v2_m"));
        assert!(entries.iter().any(|e| e.id == "minicpm5_15b_tarkh_v2_s"));
        assert!(entries.iter().any(|e| e.id == "minicpm5_15b_tarkh_v2_l"));
        for e in &entries {
            assert!(is_allowed_catalog_url(&e.download_url));
            for c in &e.companions {
                assert!(is_allowed_catalog_url(&c.url));
            }
        }

        // 2. Older engine version (2.0.0) gates out entries requiring minEngineVersion 2.1.0
        let (gated, skipped_old) = verify_and_parse_dynamic_catalog(
            &raw_json,
            sig_hex.trim(),
            TARKH_CATALOG_PUBKEY_HEX,
            "2.0.0",
        )
        .expect("older engine parse must still verify signature");
        assert!(gated.is_empty());
        assert!(skipped_old > 0);

        // 3. Tampered byte rejected before parsing
        let mut tampered = raw_json.clone();
        tampered[16] ^= 0x01;
        assert!(verify_and_parse_dynamic_catalog(
            &tampered,
            sig_hex.trim(),
            TARKH_CATALOG_PUBKEY_HEX,
            "2.1.2"
        )
        .is_err());

        // 4. Allowlist rejects evil domains, http://, and path traversal
        assert!(!is_allowed_catalog_url("http://huggingface.co/RTorney/a.tarkh"));
        assert!(!is_allowed_catalog_url("https://evil.example/RTorney/a.tarkh"));
        assert!(!is_allowed_catalog_url("https://huggingface.co/RTorney/../evil/a.tarkh"));

        // 5. Strictly idempotent bundle skip: when base model + qwen4_ple.tarkh already exist
        //    (even in sibling root/drafters!), ONLY missing qwen4-35b-dflash2-tarkh-v2.1.pack is queued!
        let tmp = env::temp_dir().join(format!("tarkh_idempotent_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let subdir = tmp.join("Qwen4-35B-A3B-Tarkh-v2");
        fs::create_dir_all(&subdir).unwrap();
        let plan = BundleDownloadPlan {
            catalog_id: "qwen4_35b_tarkh_v2".into(),
            name: "Qwen4-35B-A3B · Tarkh v2.1".into(),
            bundle_subdir: "Qwen4-35B-A3B-Tarkh-v2".into(),
            primary_file_name: "Qwen4-35B-A3B-Tarkh-v2.tarkh".into(),
            files: vec![
                BundleDownloadFile {
                    file_name: "Qwen4-35B-A3B-Tarkh-v2.tarkh".into(),
                    url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh".into(),
                    expected_bytes: 1000,
                    kind: "model".into(),
                },
                BundleDownloadFile {
                    file_name: "qwen4_ple.tarkh".into(),
                    url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh".into(),
                    expected_bytes: 1000,
                    kind: "ple".into(),
                },
                BundleDownloadFile {
                    file_name: "qwen4-35b-dflash2-tarkh-v2.1.pack".into(),
                    url: "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-tarkh-v2.1.pack".into(),
                    expected_bytes: 1000,
                    kind: "drafter".into(),
                },
            ],
            total_expected_bytes: 3000,
        };
        // Write 950-byte base in subdir and 980-byte PLE in root models/ (>= 90% complete!)
        fs::write(subdir.join("Qwen4-35B-A3B-Tarkh-v2.tarkh"), vec![0u8; 950]).unwrap();
        fs::write(tmp.join("qwen4_ple.tarkh"), vec![0u8; 980]).unwrap();

        let missing = filter_missing_bundle_files(&plan, &tmp, &subdir);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].file_name, "qwen4-35b-dflash2-tarkh-v2.1.pack");

        // Once drafter is present in drafters/, 0 files are queued!
        fs::create_dir_all(tmp.join("drafters")).unwrap();
        fs::write(tmp.join("drafters").join("qwen4-35b-dflash2-tarkh-v2.1.pack"), vec![0u8; 990]).unwrap();
        let missing_done = filter_missing_bundle_files(&plan, &tmp, &subdir);
        assert!(missing_done.is_empty());

        // 6. Dynamically injected future model works seamlessly through catalog_download_plan!
        set_dynamic_catalog_override(Some(vec![DynamicCatalogEntry {
            id: "future_moe_40b_v22".into(),
            name: "FutureMoE-40B · Tarkh v2.2".into(),
            file_name: "FutureMoE-40B-Tarkh-v2.tarkh".into(),
            provider: "OpenLab · Tarkh Native".into(),
            params: "40B-A3B MoE".into(),
            quant: "TARKH-VQ · 2.0 bpw".into(),
            size_gb: 9.5,
            min_ram_gb: 12,
            badge: "Future Dynamic Bundle".into(),
            url: "https://huggingface.co/RTorney/FutureMoE-40B-Tarkh-v2".into(),
            download_url: "https://huggingface.co/RTorney/FutureMoE-40B-Tarkh-v2/resolve/main/FutureMoE-40B-Tarkh-v2.tarkh".into(),
            bundle_subdir: "FutureMoE-40B-Tarkh-v2".into(),
            drafter_kind: "DFLASH-2".into(),
            has_vision: false,
            is_unpruned: true,
            tarkh_native: true,
            match_tokens: vec!["futuremoe".into()],
            companions: vec![DynamicCatalogCompanion {
                file_name: "futuremoe-40b-dflash2-tarkh-v2.pack".into(),
                url: "https://huggingface.co/RTorney/FutureMoE-40B-Tarkh-v2/resolve/main/futuremoe-40b-dflash2-tarkh-v2.pack".into(),
                size_gb: 0.15,
                kind: "drafter".into(),
                label: "DFLASH-2 Drafter".into(),
                optional: false,
            }],
        }]));
        let fplan = catalog_download_plan("future_moe_40b_v22", false)
            .expect("dynamic future bundle must resolve via catalog_download_plan");
        assert_eq!(fplan.files.len(), 2);
        assert!(is_validated_catalog_download_url(&fplan.files[1].url));
        set_dynamic_catalog_override(None);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dspark_dspk_and_prexon_v9_classification_and_priority() {
        // 1. .dspk and dspark (.pack/.gguf/.bin) classify strictly as DrafterDspark (never DrafterEagle3)
        for name in [
            "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            "minicpm5-15b-dspark-tarkh-q4-d2t12k.dspk",
            "minicpm5-15b-dspark-q4.pack",
            "minicpm5-15b-dspark-q4.gguf",
            "minicpm5-15b-dspark.bin",
        ] {
            let role = classify_filename(name);
            assert_eq!(role, Some(FileRole::DrafterDspark), "expected DrafterDspark for {}", name);
            assert_eq!(role.unwrap().as_str(), "drafter_dspark");
            assert_eq!(role.unwrap().cli_flag(), Some("--dspark"));
            assert_eq!(drafter_flag_for_path(name), "--dspark");
        }
        assert_eq!(classify_filename("minicpm5-15b-eagle3-tarkh-v2.pack"), Some(FileRole::DrafterEagle3));
        assert_eq!(
            classify_tarkh_tier("gguf", "MiniCPM5-DSpark-Custom.gguf", "MiniCPM5-DSpark-Custom.gguf", "", false),
            "tarkh_sauce"
        );

        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = env::temp_dir().join(format!("tarkh_v24_drafter_prio_{}", ts));
        let cpm_dir = root.join("MiniCPM5-15B-A2.5B-Tarkh-v2");
        let q4_dir = root.join("Qwen4-35B-A3B-Tarkh-v2");
        fs::create_dir_all(&cpm_dir).unwrap();
        fs::create_dir_all(&q4_dir).unwrap();

        // 2. MiniCPM5 .tarkh: DSpark-Q4 (.dspk hot16k > d2t12k > other) beats EAGLE-3 and DFLASH-2
        let cpm_model = cpm_dir.join("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh");
        fs::write(&cpm_model, b"TARKH001").unwrap();
        fs::write(cpm_dir.join("minicpm5-15b-eagle3-tarkh-v2.pack"), b"E3").unwrap();
        fs::write(cpm_dir.join("minicpm5-15b-dflash2-tarkh-v2.pack"), b"DF2").unwrap();
        fs::write(cpm_dir.join("minicpm5-15b-dspark-legacy.gguf"), b"DSG").unwrap();

        let sel_gguf = detect_companions_for_model(&cpm_model);
        let (f0, p0) = sel_gguf.drafter.expect("DSpark .gguf must beat EAGLE-3 on MiniCPM5");
        assert_eq!(f0, "--dspark");
        assert!(p0.ends_with("minicpm5-15b-dspark-legacy.gguf"));

        fs::write(cpm_dir.join("minicpm5-15b-dspark-tarkh-q4-base.dspk"), b"DS0").unwrap();
        let (f1, p1) = detect_companions_for_model(&cpm_model).drafter.unwrap();
        assert_eq!(f1, "--dspark");
        assert!(p1.ends_with("minicpm5-15b-dspark-tarkh-q4-base.dspk"));

        fs::write(cpm_dir.join("minicpm5-15b-dspark-tarkh-q4-d2t12k.dspk"), b"DS1").unwrap();
        let (f2, p2) = detect_companions_for_model(&cpm_model).drafter.unwrap();
        assert_eq!(f2, "--dspark");
        assert!(p2.ends_with("minicpm5-15b-dspark-tarkh-q4-d2t12k.dspk"));

        fs::write(cpm_dir.join("minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"), b"DS2").unwrap();
        let (f3, p3) = detect_companions_for_model(&cpm_model).drafter.unwrap();
        assert_eq!(f3, "--dspark");
        assert!(p3.ends_with("minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"));

        // Verify local bundle scan exposes DSpark-Q4 badge & drafter_kind
        let (_dirs, bundles) = scan_local_bundles(root.to_str().unwrap(), &root, "");
        let cpm_bundle = bundles
            .iter()
            .find(|b| b.primary_path.ends_with("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh"))
            .expect("MiniCPM5 bundle should be scanned");
        assert_eq!(cpm_bundle.drafter_kind, Some("DSpark-Q4"));
        assert_eq!(cpm_bundle.drafter_flag, Some("--dspark"));
        assert!(cpm_bundle.badges.iter().any(|b| b == "DSpark-Q4"));

        // 3. Qwen4 .tarkh: prexon-v9 / tarkh-sel / v2.6 beats v2.5 > v2.1 > v2
        let q4_model = q4_dir.join("Qwen4-35B-A3B-Tarkh-v2.tarkh");
        fs::write(&q4_model, b"TARKH001").unwrap();
        fs::write(q4_dir.join("qwen4-35b-dflash2-tarkh-v2.1.pack"), b"V21").unwrap();
        fs::write(q4_dir.join("qwen4-35b-dflash2-tarkh-v2.5.pack"), b"V25").unwrap();
        let (qf1, qp1) = detect_companions_for_model(&q4_model).drafter.unwrap();
        assert_eq!(qf1, "--dflash2");
        assert!(qp1.ends_with("qwen4-35b-dflash2-tarkh-v2.5.pack"));

        fs::write(q4_dir.join("qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack"), b"V9").unwrap();
        let (qf2, qp2) = detect_companions_for_model(&q4_model).drafter.unwrap();
        assert_eq!(qf2, "--dflash2");
        assert!(
            qp2.ends_with("qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack"),
            "Qwen4 must prefer prexon-v9-tarkh-sel-q4.pack over v2.5.pack, got {:?}",
            qp2
        );

        // 4. MiniCPM-o 5.5 .tarkh: Official DSpark-Q4-hot24k.dspk > DFLASH-2 & Pad32 Vision > Q8_0
        let o55_dir = root.join("MiniCPM-o-5_5-Tarkh-Mobile-v2");
        fs::create_dir_all(&o55_dir).unwrap();
        let o55_model = o55_dir.join("MiniCPM-o-5_5-Tarkh-v2-XS.tarkh");
        fs::write(&o55_model, b"TARKH001").unwrap();
        fs::write(o55_dir.join("minicpm-o-5_5-dflash2-tarkh-v2.pack"), b"DF2").unwrap();
        fs::write(o55_dir.join("mmproj-MiniCPM-o-5_5-vision-Q8_0.gguf"), b"MM0").unwrap();

        let o55_init = detect_companions_for_model(&o55_model);
        assert_eq!(o55_init.drafter.as_ref().map(|(f, _)| *f), Some("--dflash2"));
        assert!(o55_init.mmproj.as_ref().unwrap().ends_with("mmproj-MiniCPM-o-5_5-vision-Q8_0.gguf"));

        fs::write(o55_dir.join("MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk"), b"DSPK0001").unwrap();
        fs::write(o55_dir.join("MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf"), b"MM1").unwrap();
        let o55_opt = detect_companions_for_model(&o55_model);
        let (of, op) = o55_opt.drafter.expect("MiniCPM-o 5.5 must auto-pick DSpark .dspk");
        assert_eq!(of, "--dspark");
        assert!(op.ends_with("MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk"));
        assert!(
            o55_opt.mmproj.as_ref().unwrap().ends_with("MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf"),
            "MiniCPM-o 5.5 must prefer Pad32 Vision over legacy Q8_0"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
