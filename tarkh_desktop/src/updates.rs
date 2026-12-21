//! GitHub Releases in-app update checker for Tarkh Desktop.
//! Pure Rust stdlib (zero external crates), 6-hour in-memory cache, offline-safe.

use crate::json::{self, Json};
use std::cmp::Ordering;
use std::process::Command;
use std::time::{Duration, Instant};

pub const GITHUB_LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/RubenTorney/tarkh/releases/latest";
pub const GITHUB_RELEASES_FALLBACK_URL: &str =
    "https://github.com/RubenTorney/tarkh/releases/latest";
pub const UPDATE_CACHE_TTL: Duration = Duration::from_secs(6 * 3600);
pub const UPDATE_ERROR_CACHE_TTL: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq)]
pub struct UpdateCheckResult {
    pub checked: bool,
    pub offline: bool,
    pub cached: bool,
    pub current_version: String,
    pub latest_version: String,
    pub latest_tag: String,
    pub update_available: bool,
    pub release_title: String,
    pub release_notes: String,
    pub release_url: String,
    pub published_at: String,
    pub update_command: String,
    pub os: String,
    pub error: String,
}

impl UpdateCheckResult {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("ok", Json::Bool(true)),
            ("checked", Json::Bool(self.checked)),
            ("offline", Json::Bool(self.offline)),
            ("cached", Json::Bool(self.cached)),
            ("current_version", Json::Str(self.current_version.clone())),
            ("latest_version", Json::Str(self.latest_version.clone())),
            ("latest_tag", Json::Str(self.latest_tag.clone())),
            ("update_available", Json::Bool(self.update_available)),
            ("release_title", Json::Str(self.release_title.clone())),
            ("release_notes", Json::Str(self.release_notes.clone())),
            ("release_url", Json::Str(self.release_url.clone())),
            ("published_at", Json::Str(self.published_at.clone())),
            ("update_command", Json::Str(self.update_command.clone())),
            ("os", Json::Str(self.os.clone())),
            ("error", Json::Str(self.error.clone())),
        ])
    }
}

/// Strictly sanitizes a GitHub release tag for safe URL & shell command interpolation.
pub fn sanitize_release_tag(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-' || *c == '_')
        .take(48)
        .collect();
    cleaned.trim_matches('.').to_string()
}

/// Compares release semver strings (`v2.3.0`, `2.2.2`, `v2.3.0-rc1`).
/// Stable release beats prerelease with identical `major.minor.patch` (`2.3.0 > 2.3.0-rc1`).
pub fn compare_release_semver(a: &str, b: &str) -> Ordering {
    let parse = |raw: &str| -> ([u64; 3], bool, String) {
        let trimmed = raw
            .trim()
            .trim_start_matches('v')
            .trim_start_matches('V');
        let no_build = trimmed.split('+').next().unwrap_or("");
        let (core, pre) = match no_build.split_once('-') {
            Some((c, p)) => (c, p.trim().to_ascii_lowercase()),
            None => (no_build, String::new()),
        };
        let mut nums = [0u64; 3];
        for (idx, part) in core.split('.').take(3).enumerate() {
            nums[idx] = part.parse::<u64>().unwrap_or(0);
        }
        (nums, !pre.is_empty(), pre)
    };

    let (na, pre_a, pa) = parse(a);
    let (nb, pre_b, pb) = parse(b);
    match na.cmp(&nb) {
        Ordering::Equal => match (pre_a, pre_b) {
            (false, false) => Ordering::Equal,
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (true, true) => pa.cmp(&pb),
        },
        other => other,
    }
}

/// Returns the exact 1-line OS-specific update command for a GitHub release tag.
pub fn update_command_for_os(tag: &str, target_os: &str) -> String {
    let clean_tag = sanitize_release_tag(tag);
    let base = if clean_tag.is_empty() {
        "https://github.com/RubenTorney/tarkh/releases/latest/download".to_string()
    } else {
        format!(
            "https://github.com/RubenTorney/tarkh/releases/download/{}",
            clean_tag
        )
    };
    match target_os {
        "macos" => format!("curl -fsSL {}/install-macos.sh | bash", base),
        "windows" => format!("irm {}/install-windows.ps1 | iex", base),
        _ => format!("curl -fsSL {}/install-linux.sh | bash", base),
    }
}

fn normalize_release_notes(raw: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    for line in raw.replace('\r', "").lines() {
        let trimmed_end = line.trim_end();
        if trimmed_end.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(trimmed_end.to_string());
        }
    }
    while lines.last().map(|s| s.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    let joined = lines.join("\n");
    if joined.chars().count() <= max_chars {
        return joined;
    }
    let mut out: String = joined.chars().take(max_chars.saturating_sub(3)).collect();
    out = out.trim_end().to_string();
    out.push_str("...");
    out
}

/// Parses GitHub `/repos/RubenTorney/tarkh/releases/latest` JSON payload.
pub fn parse_github_release_json(
    raw: &str,
    current_version: &str,
    target_os: &str,
) -> Result<UpdateCheckResult, String> {
    let root = json::parse(raw).map_err(|e| format!("invalid GitHub release JSON: {}", e))?;
    let raw_tag = root
        .get("tag_name")
        .and_then(|x| x.as_str())
        .map(sanitize_release_tag)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "GitHub release JSON missing tag_name".to_string())?;

    let latest_version = raw_tag
        .trim_start_matches('v')
        .trim_start_matches('V')
        .to_string();
    let is_draft = root.get("draft").and_then(|x| x.as_bool()).unwrap_or(false);
    let update_available =
        !is_draft && compare_release_semver(&raw_tag, current_version) == Ordering::Greater;

    let release_title = root
        .get("name")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&raw_tag)
        .to_string();

    let release_url = root
        .get("html_url")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|u| u.starts_with("https://github.com/RubenTorney/tarkh/"))
        .unwrap_or(GITHUB_RELEASES_FALLBACK_URL)
        .to_string();

    let published_at = root
        .get("published_at")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let release_notes = root
        .get("body")
        .and_then(|x| x.as_str())
        .map(|b| normalize_release_notes(b, 1800))
        .unwrap_or_default();

    let update_command = update_command_for_os(&raw_tag, target_os);

    Ok(UpdateCheckResult {
        checked: true,
        offline: false,
        cached: false,
        current_version: current_version.trim().trim_start_matches('v').to_string(),
        latest_version,
        latest_tag: raw_tag,
        update_available,
        release_title,
        release_notes,
        release_url,
        published_at,
        update_command,
        os: target_os.to_string(),
        error: String::new(),
    })
}

pub fn offline_fallback_result(
    current_version: &str,
    target_os: &str,
    err_msg: &str,
) -> UpdateCheckResult {
    let clean_cur = current_version.trim().trim_start_matches('v').to_string();
    let cur_tag = if clean_cur.is_empty() {
        String::new()
    } else {
        format!("v{}", clean_cur)
    };
    UpdateCheckResult {
        checked: false,
        offline: true,
        cached: false,
        current_version: clean_cur.clone(),
        latest_version: clean_cur,
        latest_tag: cur_tag,
        update_available: false,
        release_title: String::new(),
        release_notes: String::new(),
        release_url: GITHUB_RELEASES_FALLBACK_URL.to_string(),
        published_at: String::new(),
        update_command: update_command_for_os("", target_os),
        os: target_os.to_string(),
        error: err_msg.to_string(),
    }
}

/// Fetches latest release JSON over HTTPS using zero-dependency system `curl`
/// (with PowerShell fallback on Windows).
pub fn fetch_github_latest_release_raw(current_version: &str) -> Result<String, String> {
    let ua = format!("tarkh-desktop/{}", current_version.trim());
    let curl_bin = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    let curl_attempt = Command::new(curl_bin)
        .args([
            "-fsSL",
            "--max-time",
            "8",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            &format!("User-Agent: {}", ua),
            GITHUB_LATEST_RELEASE_API,
        ])
        .output();

    match curl_attempt {
        Ok(out) if out.status.success() && !out.stdout.is_empty() => {
            return String::from_utf8(out.stdout)
                .map_err(|_| "GitHub Releases returned non-UTF-8 body".to_string());
        }
        Ok(out) => {
            let stderr_s = String::from_utf8_lossy(&out.stderr).trim().to_string();
            #[cfg(not(target_os = "windows"))]
            {
                return Err(if stderr_s.is_empty() {
                    format!("GitHub Releases check failed ({})", out.status)
                } else {
                    format!("GitHub Releases unavailable: {}", stderr_s)
                });
            }
            #[cfg(target_os = "windows")]
            let _ = stderr_s;
        }
        Err(e) => {
            #[cfg(not(target_os = "windows"))]
            return Err(format!("curl unavailable: {}", e));
            #[cfg(target_os = "windows")]
            let _ = e;
        }
    }

    #[cfg(target_os = "windows")]
    {
        let ps_cmd = format!(
            "(Invoke-WebRequest -UseBasicParsing -TimeoutSec 8 -Headers @{{'Accept'='application/vnd.github+json';'User-Agent'='{}'}} -Uri '{}').Content",
            ua, GITHUB_LATEST_RELEASE_API
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-Command", &ps_cmd])
            .output()
            .map_err(|e| format!("PowerShell update check failed: {}", e))?;
        if out.status.success() && !out.stdout.is_empty() {
            return String::from_utf8(out.stdout)
                .map_err(|_| "GitHub Releases returned non-UTF-8 body".to_string());
        }
        return Err("Could not reach GitHub Releases (offline or rate-limited)".into());
    }
}

#[derive(Default)]
pub struct UpdateCheckCache {
    last_checked: Option<Instant>,
    last_result: Option<UpdateCheckResult>,
}

impl UpdateCheckCache {
    pub fn get_cached(&self, force: bool) -> Option<UpdateCheckResult> {
        if force {
            return None;
        }
        if let (Some(ts), Some(prev)) = (self.last_checked, self.last_result.as_ref()) {
            let ttl = if prev.checked {
                UPDATE_CACHE_TTL
            } else {
                UPDATE_ERROR_CACHE_TTL
            };
            if ts.elapsed() < ttl {
                let mut cached = prev.clone();
                cached.cached = true;
                return Some(cached);
            }
        }
        None
    }

    pub fn store(&mut self, res: UpdateCheckResult) {
        self.last_checked = Some(Instant::now());
        self.last_result = Some(res);
    }

    pub fn check_with_fetcher<F>(
        &mut self,
        current_version: &str,
        target_os: &str,
        force: bool,
        fetcher: F,
    ) -> UpdateCheckResult
    where
        F: FnOnce(&str) -> Result<String, String>,
    {
        if let Some(cached) = self.get_cached(force) {
            return cached;
        }

        let res = match fetcher(current_version) {
            Ok(raw) => match parse_github_release_json(&raw, current_version, target_os) {
                Ok(parsed) => parsed,
                Err(e) => offline_fallback_result(current_version, target_os, &e),
            },
            Err(e) => offline_fallback_result(current_version, target_os, &e),
        };
        self.store(res.clone());
        res
    }

    #[allow(dead_code)]
    pub fn check(&mut self, current_version: &str, force: bool) -> UpdateCheckResult {
        self.check_with_fetcher(
            current_version,
            std::env::consts::OS,
            force,
            fetch_github_latest_release_raw,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_v_prefix_multidigit_and_prerelease() {
        assert_eq!(compare_release_semver("v2.3.0", "2.2.2"), Ordering::Greater);
        assert_eq!(compare_release_semver("v2.2.2", "2.2.2"), Ordering::Equal);
        assert_eq!(compare_release_semver("v2.2.1", "2.2.2"), Ordering::Less);
        assert_eq!(compare_release_semver("v2.10.0", "2.3.9"), Ordering::Greater);
        assert_eq!(compare_release_semver("v2.3.0", "2.3.0-rc1"), Ordering::Greater);
        assert_eq!(compare_release_semver("v2.3.0-rc1", "2.2.2"), Ordering::Greater);
        assert_eq!(compare_release_semver("v2.3.0-rc1", "2.3.0"), Ordering::Less);
    }

    #[test]
    fn os_update_command_generation_and_tag_sanitization() {
        assert_eq!(
            update_command_for_os("v2.3.0", "linux"),
            "curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/install-linux.sh | bash"
        );
        assert_eq!(
            update_command_for_os("v2.3.0", "macos"),
            "curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/install-macos.sh | bash"
        );
        assert_eq!(
            update_command_for_os("v2.3.0", "windows"),
            "irm https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/install-windows.ps1 | iex"
        );
        // Shell metacharacters must be stripped from tag
        let safe = update_command_for_os("v2.3.0; rm -rf /", "linux");
        assert!(!safe.contains(';'));
        assert!(!safe.contains(' ' ) || safe.ends_with("| bash"));
        assert!(safe.contains("/download/v2.3.0rm-rf/install-linux.sh"));
    }

    #[test]
    fn parse_github_release_json_detects_update_and_validates_url() {
        let payload = r###"{
            "tag_name": "v2.3.0",
            "name": "Tarkh v2.3.0: Live Telemetry & Updates",
            "html_url": "https://github.com/RubenTorney/tarkh/releases/tag/v2.3.0",
            "published_at": "2026-12-21T10:00:00Z",
            "draft": false,
            "body": "## Highlights\r\n- Live tok/s console stats\r\n\r\n\r\n- Per-model benchmarks"
        }"###;
        let res = parse_github_release_json(payload, "2.2.2", "linux").unwrap();
        assert!(res.checked);
        assert!(!res.offline);
        assert!(res.update_available);
        assert_eq!(res.latest_tag, "v2.3.0");
        assert_eq!(res.latest_version, "2.3.0");
        assert_eq!(res.release_title, "Tarkh v2.3.0: Live Telemetry & Updates");
        assert_eq!(
            res.release_url,
            "https://github.com/RubenTorney/tarkh/releases/tag/v2.3.0"
        );
        assert!(res.release_notes.contains("Live tok/s console stats"));
        assert!(!res.release_notes.contains('\r'));

        // Same version => update_available = false
        let same = parse_github_release_json(payload, "2.3.0", "linux").unwrap();
        assert!(!same.update_available);

        // Untrusted html_url must fall back to canonical GitHub Releases URL
        let bad_url_payload = r#"{
            "tag_name": "v2.4.0",
            "name": "Spoof",
            "html_url": "https://evil.example.com/phish",
            "body": "notes"
        }"#;
        let safe_res = parse_github_release_json(bad_url_payload, "2.2.2", "macos").unwrap();
        assert_eq!(safe_res.release_url, GITHUB_RELEASES_FALLBACK_URL);
        assert!(safe_res.update_command.contains("install-macos.sh"));
    }

    #[test]
    fn update_cache_reuses_and_force_bypasses_and_handles_offline() {
        let mut cache = UpdateCheckCache::default();
        let mut calls = 0usize;
        let sample = r#"{"tag_name":"v2.3.0","name":"v2.3.0","html_url":"https://github.com/RubenTorney/tarkh/releases/tag/v2.3.0","body":"ok"}"#;

        let r1 = cache.check_with_fetcher("2.2.2", "linux", false, |_| {
            calls += 1;
            Ok(sample.to_string())
        });
        assert_eq!(calls, 1);
        assert!(!r1.cached);
        assert!(r1.update_available);

        let r2 = cache.check_with_fetcher("2.2.2", "linux", false, |_| {
            calls += 1;
            Ok(sample.to_string())
        });
        assert_eq!(calls, 1, "second call within 6h must use cache");
        assert!(r2.cached);

        let r3 = cache.check_with_fetcher("2.2.2", "linux", true, |_| {
            calls += 1;
            Err("offline".into())
        });
        assert_eq!(calls, 2, "force=true must bypass cache");
        assert!(r3.offline);
        assert!(!r3.update_available);
        assert_eq!(r3.error, "offline");
    }
}
