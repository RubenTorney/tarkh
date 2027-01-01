//! Per-model local benchmark receipts, raw log persistence, and OS folder helpers.
//! Pure Rust stdlib (zero external crates).

use crate::json::{self, Json};
use crate::models;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq)]
pub struct ModelBenchmarkRecord {
    pub model_basename: String,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
    pub peak_temp_c: Option<f64>,
    pub spec_mode: String,
    pub spec_mean_len: Option<f64>,
    pub threads: u32,
    pub device: String,
    pub measured_at_utc: String,
    pub log_file: String,
}

impl ModelBenchmarkRecord {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("model_basename", Json::Str(self.model_basename.clone())),
            ("decode_tps", Json::Num(round2(self.decode_tps))),
            ("prefill_tps", Json::Num(round2(self.prefill_tps))),
            ("ttft_ms", Json::Num(round1(self.ttft_ms))),
            (
                "peak_temp_c",
                self.peak_temp_c
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| Json::Num(round1(v)))
                    .unwrap_or(Json::Null),
            ),
            ("spec_mode", Json::Str(self.spec_mode.clone())),
            (
                "spec_mean_len",
                self.spec_mean_len
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| Json::Num(round2(v)))
                    .unwrap_or(Json::Null),
            ),
            ("threads", Json::Num(self.threads as f64)),
            ("device", Json::Str(self.device.clone())),
            ("measured_at_utc", Json::Str(self.measured_at_utc.clone())),
            ("log_file", Json::Str(self.log_file.clone())),
        ])
    }

    pub fn from_json(j: &Json) -> Option<Self> {
        let model_basename = j.get("model_basename")?.as_str()?.trim().to_string();
        if model_basename.is_empty() {
            return None;
        }
        let decode_tps = j.get("decode_tps")?.as_f64()?;
        if !decode_tps.is_finite() || decode_tps <= 0.0 {
            return None;
        }
        let prefill_tps = j
            .get("prefill_tps")
            .and_then(|x| x.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let ttft_ms = j
            .get("ttft_ms")
            .and_then(|x| x.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let peak_temp_c = j
            .get("peak_temp_c")
            .and_then(|x| x.as_f64())
            .filter(|v| v.is_finite() && *v > 0.0);
        let spec_mode = j
            .get("spec_mode")
            .and_then(|x| x.as_str())
            .unwrap_or("none")
            .trim()
            .to_string();
        let spec_mean_len = j
            .get("spec_mean_len")
            .and_then(|x| x.as_f64())
            .filter(|v| v.is_finite() && *v > 0.0);
        let threads = j
            .get("threads")
            .and_then(|x| x.as_u64())
            .unwrap_or(0)
            .min(256) as u32;
        let device = j
            .get("device")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let measured_at_utc = j
            .get("measured_at_utc")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let log_file = j
            .get("log_file")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        Some(Self {
            model_basename,
            decode_tps,
            prefill_tps,
            ttft_ms,
            peak_temp_c,
            spec_mode,
            spec_mean_len,
            threads,
            device,
            measured_at_utc,
            log_file,
        })
    }
}

fn round1(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10.0).round() / 10.0
    } else {
        0.0
    }
}

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

/// Platform-standard local benchmark logs directory:
/// - Linux:   $XDG_DATA_HOME/tarkh/benchmarks (fallback ~/.local/share/tarkh/benchmarks)
/// - macOS:   ~/Library/Application Support/tarkh/benchmarks
/// - Windows: %LOCALAPPDATA%\tarkh\benchmarks
pub fn benchmarks_dir() -> PathBuf {
    let xdg = env::var("XDG_DATA_HOME").ok();
    let home = env::var("HOME").ok().or_else(|| env::var("USERPROFILE").ok());
    let local_appdata = env::var("LOCALAPPDATA").ok();
    benchmarks_dir_from_env(
        xdg.as_deref(),
        home.as_deref(),
        local_appdata.as_deref(),
        std::env::consts::OS,
    )
}

pub fn benchmarks_dir_from_env(
    xdg_data_home: Option<&str>,
    home: Option<&str>,
    local_appdata: Option<&str>,
    target_os: &str,
) -> PathBuf {
    match target_os {
        "macos" => {
            if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
                return PathBuf::from(h)
                    .join("Library")
                    .join("Application Support")
                    .join("tarkh")
                    .join("benchmarks");
            }
            PathBuf::from(".tarkh").join("benchmarks")
        }
        "windows" => {
            if let Some(la) = local_appdata.map(str::trim).filter(|s| !s.is_empty()) {
                return PathBuf::from(la).join("tarkh").join("benchmarks");
            }
            if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
                return PathBuf::from(h).join(".tarkh").join("benchmarks");
            }
            PathBuf::from(".tarkh").join("benchmarks")
        }
        _ => {
            if let Some(xdg) = xdg_data_home.map(str::trim).filter(|s| !s.is_empty()) {
                return PathBuf::from(xdg).join("tarkh").join("benchmarks");
            }
            if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
                return PathBuf::from(h)
                    .join(".local")
                    .join("share")
                    .join("tarkh")
                    .join("benchmarks");
            }
            PathBuf::from(".tarkh").join("benchmarks")
        }
    }
}

/// Extracts only the final file component of a path (works for both `/` and `\` separators).
pub fn basename_only(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .rsplit(|c| c == '/' || c == '\\')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

/// Converts a model path or filename into a safe single-segment file stem for `.json` / `.log`.
pub fn sanitize_model_stem(model_name_or_path: &str) -> String {
    let base = basename_only(model_name_or_path);
    let low = base.to_ascii_lowercase();
    let stripped = if low.ends_with(".tarkh") && base.len() > 6 {
        &base[..base.len() - 6]
    } else if low.ends_with(".gguf") && base.len() > 5 {
        &base[..base.len() - 5]
    } else {
        base.as_str()
    };

    let mut out = String::with_capacity(stripped.len());
    let mut prev_us = false;
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '.' || ch == '_' {
            if ch == '_' {
                if !prev_us {
                    out.push('_');
                    prev_us = true;
                }
            } else {
                out.push(ch);
                prev_us = false;
            }
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }

    let cleaned = out.trim_matches(|c| c == '.' || c == '_' || c == '-');
    let mut final_stem = cleaned.to_string();
    if final_stem.len() > 120 {
        final_stem.truncate(120);
        final_stem = final_stem
            .trim_end_matches(|c| c == '.' || c == '_' || c == '-')
            .to_string();
    }
    if final_stem.is_empty() {
        "model".to_string()
    } else {
        final_stem
    }
}

/// Pure-Rust UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) from Unix seconds.
pub fn format_utc_iso8601(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let mut year = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, month, day, hour, minute, second
    )
}

pub fn now_utc_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc_iso8601(secs)
}

/// Parses `quanta_core --bench-report` output into a structured `ModelBenchmarkRecord`.
pub fn parse_bench_report_output(
    raw_output: &str,
    fallback_model_basename: &str,
) -> Result<ModelBenchmarkRecord, String> {
    let json_slice = extract_bench_json_block(raw_output)
        .ok_or_else(|| "quanta_core --bench-report output contained no valid JSON report".to_string())?;
    let root = json::parse(json_slice)
        .map_err(|e| format!("failed to parse bench-report JSON: {}", e))?;

    let model_basename = root
        .get("model_basename")
        .and_then(|x| x.as_str())
        .map(basename_only)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| basename_only(fallback_model_basename));
    if model_basename.is_empty() {
        return Err("bench-report JSON missing model_basename".into());
    }

    let perf = root.get("performance");
    let timings = root.get("timings");
    let thermal = root.get("thermal_profile");
    let rt_cfg = root.get("runtime_config");
    let dev_prof = root.get("device_profile");

    let decode_tps = root
        .get("decode_tps")
        .or_else(|| perf.and_then(|p| p.get("decode_tps")))
        .or_else(|| timings.and_then(|t| t.get("decode_tps")))
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "bench-report JSON missing positive decode_tps".to_string())?;

    let prefill_tps = root
        .get("prefill_tps")
        .or_else(|| perf.and_then(|p| p.get("prefill_tps")))
        .or_else(|| timings.and_then(|t| t.get("prefill_tps")))
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);

    let ttft_ms = root
        .get("ttft_ms")
        .or_else(|| perf.and_then(|p| p.get("ttft_ms")))
        .or_else(|| timings.and_then(|t| t.get("ttft_ms")))
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);

    let peak_temp_c = root
        .get("temp_peak_c")
        .or_else(|| thermal.and_then(|t| t.get("temp_peak_c")))
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0);

    let spec_mode = root
        .get("spec_mode")
        .or_else(|| perf.and_then(|p| p.get("spec_mode")))
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("none")
        .to_string();

    let spec_mean_len = root
        .get("spec_mean_len")
        .or_else(|| perf.and_then(|p| p.get("spec_mean_len")))
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0);

    let threads = root
        .get("threads")
        .or_else(|| rt_cfg.and_then(|c| c.get("threads")))
        .and_then(|x| x.as_u64())
        .unwrap_or(0)
        .min(256) as u32;

    let device = root
        .get("device")
        .or_else(|| dev_prof.and_then(|d| d.get("device_model")))
        .or_else(|| root.get("cpu_model"))
        .and_then(|x| x.as_str())
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    Ok(ModelBenchmarkRecord {
        model_basename,
        decode_tps: round2(decode_tps),
        prefill_tps: round2(prefill_tps),
        ttft_ms: round1(ttft_ms),
        peak_temp_c: peak_temp_c.map(round1),
        spec_mode,
        spec_mean_len: spec_mean_len.map(round2),
        threads,
        device,
        measured_at_utc: now_utc_iso8601(),
        log_file: String::new(),
    })
}

fn extract_bench_json_block(raw: &str) -> Option<&str> {
    const START_MARK: &str = "=== TARKH_BENCH_REPORT_V2_JSON ===";
    const END_MARK: &str = "=== END_TARKH_BENCH_REPORT ===";
    if let Some(s_idx) = raw.find(START_MARK) {
        let after = &raw[s_idx + START_MARK.len()..];
        let bounded = match after.find(END_MARK) {
            Some(e_idx) => &after[..e_idx],
            None => after,
        };
        if let (Some(lb), Some(rb)) = (bounded.find('{'), bounded.rfind('}')) {
            if rb > lb {
                return Some(&bounded[lb..=rb]);
            }
        }
    }
    if let (Some(lb), Some(rb)) = (raw.find('{'), raw.rfind('}')) {
        if rb > lb && raw[lb..=rb].contains("\"decode_tps\"") {
            return Some(&raw[lb..=rb]);
        }
    }
    None
}

fn atomic_write_file(target: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("missing parent directory for {}", target.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("failed creating {}: {}", parent.display(), e))?;
    let tmp = models::unique_tmp_path_for(target, "bench_tmp");
    fs::write(&tmp, bytes).map_err(|e| format!("failed writing {}: {}", tmp.display(), e))?;
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed finalizing {}: {}", target.display(), e));
    }
    Ok(())
}

/// Persists both `<stem>.log` (full raw output) and `<stem>.json` (structured receipt).
pub fn save_benchmark_record(
    dir: &Path,
    rec: &mut ModelBenchmarkRecord,
    raw_log: &str,
) -> Result<(PathBuf, PathBuf), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed creating {}: {}", dir.display(), e))?;
    let stem = sanitize_model_stem(&rec.model_basename);
    let log_path = dir.join(format!("{}.log", stem));
    let json_path = dir.join(format!("{}.json", stem));
    rec.log_file = log_path.to_string_lossy().into_owned();
    atomic_write_file(&log_path, raw_log.as_bytes())?;
    let json_bytes = rec.to_json().encode();
    atomic_write_file(&json_path, json_bytes.as_bytes())?;
    Ok((json_path, log_path))
}

/// Loads all persisted `*.json` benchmark receipts from `dir`, keyed by `model_basename`.
pub fn load_all_benchmark_records(dir: &Path) -> BTreeMap<String, ModelBenchmarkRecord> {
    let mut out = BTreeMap::new();
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return out,
    };
    for ent in entries.flatten() {
        let path = ent.path();
        if !path.is_file() {
            continue;
        }
        let is_json = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("json"))
            .unwrap_or(false);
        if !is_json {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(parsed) = json::parse(&raw) {
                if let Some(rec) = ModelBenchmarkRecord::from_json(&parsed) {
                    out.insert(rec.model_basename.clone(), rec);
                }
            }
        }
    }
    out
}

/// Builds short, low-memory CLI args for `quanta_core --bench-report` on a local model file.
pub fn build_short_bench_cli_args(
    model_path: &str,
    eff_threads: u32,
    power_mode: &str,
    kv_k8v4: bool,
    companions: &models::AutoCompanions,
) -> Vec<String> {
    let mut args = vec![
        "--model".to_string(),
        model_path.to_string(),
        "--bench-report".to_string(),
        "--decode".to_string(),
        "32".to_string(),
        "--ctx".to_string(),
        "2048".to_string(),
        "--threads".to_string(),
        eff_threads.max(1).to_string(),
        "--power-mode".to_string(),
        power_mode.to_string(),
    ];
    let model_low = model_path.to_ascii_lowercase();
    let is_tarkh = model_low.ends_with(".tarkh");
    let family = models::detect_family(model_path);
    if kv_k8v4 {
        if is_tarkh && (family == "qwen4" || family == "minicpm-o") {
            args.push("--kv-k4v4".to_string());
        } else if !(is_tarkh && family == "minicpm5") {
            args.push("--kv-k8v4".to_string());
        }
    }
    if is_tarkh && family == "qwen4" {
        args.push("--moe-eq4".to_string());
        if !power_mode.eq_ignore_ascii_case("max") {
            args.push("--k".to_string());
            args.push("6".to_string());
        }
        args.push("--moe-spec-budget".to_string());
        args.push("0".to_string());
    } else if is_tarkh && family == "minicpm-o" {
        if !models::is_minicpm_o_hq_tier(model_path) {
            args.push("--moe-layer-k".to_string());
            args.push("6,6,6".to_string());
        }
        args.push("--moe-spec-budget".to_string());
        args.push("0".to_string());
    }
    if let Some((flag, ref dpath)) = companions.drafter {
        let p_str = dpath.to_string_lossy().into_owned();
        args.push(flag.to_string());
        args.push(p_str.clone());
        let p_low = p_str.to_ascii_lowercase();
        let is_pack_or_dspk = p_low.ends_with(".pack") || p_low.ends_with(".dspk");
        if is_tarkh && family == "minicpm5" && flag == "--dspark" {
            args.push("--dspark-k".into());
            args.push("4".into());
            args.push("--dspark-pmin".into());
            args.push("0.40".into());
        } else if is_tarkh && family == "minicpm-o" && flag == "--dspark" {
            args.push("--dspark-q4".into());
            args.push("--dspark-k".into());
            args.push("3".into());
            args.push("--dspark-pmin".into());
            args.push("0.55".into());
        } else if is_tarkh && is_pack_or_dspk {
            if family == "nanbeige" && flag == "--dflash2" {
                args.push("--draft-tap".into());
                args.push("output".into());
                args.push("--spec-k".into());
                args.push("7".into());
                args.push("--draft-conf".into());
                args.push("0.55".into());
                args.push("--df2-vocab".into());
                args.push("8192".into());
            } else if family == "minicpm5" && flag == "--eagle3" {
                args.push("--spec-tree".into());
                args.push("--tree-max-nodes".into());
                args.push(if cfg!(target_arch = "aarch64") { "4" } else { "5" }.into());
                args.push("--spec-k".into());
                args.push(if cfg!(target_arch = "aarch64") { "3" } else { "4" }.into());
            } else if family == "minicpm5" && flag == "--dflash2" {
                args.push("--spec-k".into());
                args.push("4".into());
                args.push("--draft-conf".into());
                args.push("0.45".into());
                args.push("--df2-vocab".into());
                args.push("12288".into());
            } else if (family == "qwen4" || family == "inkling") && flag == "--dflash2" {
                args.push("--spec-k".into());
                args.push("7".into());
                args.push("--draft-conf".into());
                args.push("0.35".into());
            } else if family == "minicpm-o" && flag == "--dflash2" {
                args.push("--spec-k".into());
                args.push("4".into());
                args.push("--draft-conf".into());
                args.push("0.35".into());
            }
        }
    }
    if let Some(ref pf) = companions.prefetch {
        args.push("--prefetch-pred".to_string());
        args.push(pf.to_string_lossy().into_owned());
    }
    if let Some(ref ple) = companions.ple {
        args.push("--ple-file".to_string());
        args.push(ple.to_string_lossy().into_owned());
    }
    args
}

/// Opens `dir` in the platform file manager (`xdg-open` / `open` / `explorer`).
pub fn open_directory_in_os(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed creating {}: {}", dir.display(), e))?;
    #[cfg(target_os = "macos")]
    let res = Command::new("open")
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    #[cfg(target_os = "windows")]
    let res = Command::new("explorer")
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let res = Command::new("xdg-open")
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();

    res.map(|_| ())
        .map_err(|e| format!("failed to open {}: {}", dir.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmarks_dir_resolves_per_platform() {
        assert_eq!(
            benchmarks_dir_from_env(Some("/tmp/xdg-data"), Some("/home/alice"), None, "linux"),
            PathBuf::from("/tmp/xdg-data/tarkh/benchmarks")
        );
        assert_eq!(
            benchmarks_dir_from_env(None, Some("/home/alice"), None, "linux"),
            PathBuf::from("/home/alice/.local/share/tarkh/benchmarks")
        );
        assert_eq!(
            benchmarks_dir_from_env(None, Some("/Users/alice"), None, "macos"),
            PathBuf::from("/Users/alice/Library/Application Support/tarkh/benchmarks")
        );
        assert_eq!(
            benchmarks_dir_from_env(None, Some("C:\\Users\\alice"), Some("C:\\Users\\alice\\AppData\\Local"), "windows"),
            PathBuf::from("C:\\Users\\alice\\AppData\\Local").join("tarkh").join("benchmarks")
        );
    }

    #[test]
    fn sanitize_model_stem_strips_paths_extensions_and_unsafe_chars() {
        assert_eq!(
            sanitize_model_stem("/home/u/models/Qwen4-35B-A3B-Tarkh-v2.tarkh"),
            "Qwen4-35B-A3B-Tarkh-v2"
        );
        assert_eq!(
            sanitize_model_stem("C:\\models\\MiniCPM5 15B (Q4).GGUF"),
            "MiniCPM5_15B_Q4"
        );
        assert_eq!(sanitize_model_stem("../../etc/passwd"), "passwd");
        assert_eq!(sanitize_model_stem("..."), "model");
    }

    #[test]
    fn utc_iso8601_formats_known_epochs() {
        assert_eq!(format_utc_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_iso8601(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_iso8601(1_735_689_600), "2025-01-01T00:00:00Z");
    }

    #[test]
    fn parse_and_persist_bench_report_roundtrip() {
        let raw_out = r#"
[quanta_core] loaded model
=== TARKH_BENCH_REPORT_V2_JSON ===
{
  "schema_version": "tarkh-bench-report-v2",
  "device": "ThinkPad X1 (AMD Ryzen 7)",
  "model_basename": "Qwen4-35B-A3B-Tarkh-v2.tarkh",
  "threads": 8,
  "prefill_tps": 84.35,
  "decode_tps": 11.42,
  "ttft_ms": 412.6,
  "spec_mode": "DFlash-2",
  "spec_mean_len": 2.34,
  "temp_peak_c": 71.4
}
=== END_TARKH_BENCH_REPORT ===
"#;
        let mut rec = parse_bench_report_output(raw_out, "fallback.tarkh").unwrap();
        assert_eq!(rec.model_basename, "Qwen4-35B-A3B-Tarkh-v2.tarkh");
        assert!((rec.decode_tps - 11.42).abs() < 1e-6);
        assert!((rec.prefill_tps - 84.35).abs() < 1e-6);
        assert!((rec.ttft_ms - 412.6).abs() < 1e-6);
        assert_eq!(rec.peak_temp_c, Some(71.4));
        assert_eq!(rec.spec_mode, "DFlash-2");
        assert_eq!(rec.spec_mean_len, Some(2.34));
        assert_eq!(rec.threads, 8);
        assert_eq!(rec.device, "ThinkPad X1 (AMD Ryzen 7)");

        let tmp_dir = std::env::temp_dir().join(format!(
            "tarkh_bench_test_{}_{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let (json_path, log_path) = save_benchmark_record(&tmp_dir, &mut rec, raw_out).unwrap();
        assert!(json_path.is_file());
        assert!(log_path.is_file());
        assert_eq!(
            json_path.file_name().unwrap().to_string_lossy(),
            "Qwen4-35B-A3B-Tarkh-v2.json"
        );
        assert_eq!(
            log_path.file_name().unwrap().to_string_lossy(),
            "Qwen4-35B-A3B-Tarkh-v2.log"
        );
        assert_eq!(fs::read_to_string(&log_path).unwrap(), raw_out);

        let loaded = load_all_benchmark_records(&tmp_dir);
        let got = loaded.get("Qwen4-35B-A3B-Tarkh-v2.tarkh").unwrap();
        assert_eq!(got.decode_tps, 11.42);
        assert_eq!(got.peak_temp_c, Some(71.4));
        assert_eq!(got.log_file, log_path.to_string_lossy());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn short_bench_cli_args_align_minicpm_o_dspark_and_hq_tiers() {
        let o55_comp = models::AutoCompanions {
            drafter: Some(("--dspark", PathBuf::from("/models/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk"))),
            ..Default::default()
        };
        // Compact v2-S: K4V4 + K=6 renorm + DSpark-Q4 Pareto (k=3, pmin=0.55)
        let s_args = build_short_bench_cli_args(
            "/models/MiniCPM-o-5_5-Tarkh-v2-S.tarkh",
            4,
            "balanced",
            true,
            &o55_comp,
        );
        assert!(s_args.iter().any(|a| a == "--kv-k4v4"));
        assert!(!s_args.iter().any(|a| a == "--kv-k8v4"));
        assert!(s_args.windows(2).any(|w| w == ["--moe-layer-k", "6,6,6"]));
        assert!(s_args.windows(2).any(|w| w == ["--moe-spec-budget", "0"]));
        assert!(s_args.iter().any(|a| a == "--dspark-q4"));
        assert!(s_args.windows(2).any(|w| w == ["--dspark-k", "3"]));
        assert!(s_args.windows(2).any(|w| w == ["--dspark-pmin", "0.55"]));

        // HQ v2-L and v2-XL: full native K=8 (no --moe-layer-k 6,6,6) + DSpark-Q4 Pareto (k=3, pmin=0.55)
        for hq_path in [
            "/models/MiniCPM-o-5_5-Tarkh-v2-L.tarkh",
            "/models/MiniCPM-o-5_5-Tarkh-v2-XL.tarkh",
        ] {
            let hq_args = build_short_bench_cli_args(hq_path, 8, "balanced", true, &o55_comp);
            assert!(
                !hq_args.iter().any(|a| a == "--moe-layer-k"),
                "{hq_path} must preserve native K=8 routing: {:?}",
                hq_args
            );
            assert!(hq_args.iter().any(|a| a == "--dspark-q4"));
            assert!(hq_args.windows(2).any(|w| w == ["--dspark-k", "3"]));
            assert!(hq_args.windows(2).any(|w| w == ["--dspark-pmin", "0.55"]));
        }

        // MiniCPM5 at 2K bench context: keep exact FP16 KV (no --kv-k8v4 / --kv-k4v4) + DSpark (k=4, pmin=0.40)
        let cpm5_comp = models::AutoCompanions {
            drafter: Some(("--dspark", PathBuf::from("/models/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"))),
            ..Default::default()
        };
        let cpm5_args = build_short_bench_cli_args(
            "/models/MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh",
            4,
            "balanced",
            true,
            &cpm5_comp,
        );
        assert!(!cpm5_args.iter().any(|a| a == "--kv-k8v4" || a == "--kv-k4v4"));
        assert!(cpm5_args.windows(2).any(|w| w == ["--dspark-k", "4"]));
        assert!(cpm5_args.windows(2).any(|w| w == ["--dspark-pmin", "0.40"]));
    }
}
