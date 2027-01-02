//! GitHub Releases in-app update checker and offline-first Patch Log for Tarkh Desktop.
//! Pure Rust stdlib (zero external crates), 6-hour in-memory cache, offline-safe.

use crate::benchmarks;
use crate::json::{self, Json};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const GITHUB_LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/RubenTorney/tarkh/releases/latest";
pub const GITHUB_RELEASES_LIST_API: &str =
    "https://api.github.com/repos/RubenTorney/tarkh/releases?per_page=15";
pub const GITHUB_RELEASES_URL_PREFIX: &str =
    "https://github.com/RubenTorney/tarkh/releases/";
pub const GITHUB_RELEASES_FALLBACK_URL: &str =
    "https://github.com/RubenTorney/tarkh/releases/latest";
pub const UPDATE_CACHE_TTL: Duration = Duration::from_secs(6 * 3600);
pub const UPDATE_ERROR_CACHE_TTL: Duration = Duration::from_secs(300);
pub const RELEASE_HISTORY_CACHE_TTL: Duration = Duration::from_secs(6 * 3600);
pub const RELEASE_HISTORY_ERROR_CACHE_TTL: Duration = Duration::from_secs(300);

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

#[derive(Debug, Clone, PartialEq)]
pub struct ReleaseHistoryEntry {
    pub tag: String,
    pub date: String,
    pub title: String,
    pub highlights: Vec<String>,
    pub url: String,
    pub source: String,
}

impl ReleaseHistoryEntry {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("tag", Json::Str(self.tag.clone())),
            ("date", Json::Str(self.date.clone())),
            ("title", Json::Str(self.title.clone())),
            (
                "highlights",
                Json::Arr(self.highlights.iter().cloned().map(Json::Str).collect()),
            ),
            ("url", Json::Str(self.url.clone())),
            ("source", Json::Str(self.source.clone())),
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReleaseHistoryResponse {
    pub current_version: String,
    pub source: String,
    pub checked_at_utc: String,
    pub cached: bool,
    pub offline: bool,
    pub error: String,
    pub releases: Vec<ReleaseHistoryEntry>,
}

impl ReleaseHistoryResponse {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("ok", Json::Bool(true)),
            ("current_version", Json::Str(self.current_version.clone())),
            ("source", Json::Str(self.source.clone())),
            ("checked_at_utc", Json::Str(self.checked_at_utc.clone())),
            ("cached", Json::Bool(self.cached)),
            ("offline", Json::Bool(self.offline)),
            ("error", Json::Str(self.error.clone())),
            (
                "releases",
                Json::Arr(self.releases.iter().map(|r| r.to_json()).collect()),
            ),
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

fn replace_typographic_dashes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\u{2014}' | '\u{2013}' => out.push_str(" - "),
            _ => out.push(ch),
        }
    }
    out
}

fn collapse_inline_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
            }
            prev_ws = true;
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out.trim().to_string()
}

fn strip_html_comments_and_tags(raw: &str) -> String {
    let mut no_comments = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<!--") {
        no_comments.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        if let Some(end) = after.find("-->") {
            rest = &after[end + 3..];
        } else {
            rest = "";
            break;
        }
    }
    no_comments.push_str(rest);

    let mut out = String::with_capacity(no_comments.len());
    let mut in_tag = false;
    for ch in no_comments.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn strip_markdown_images_and_links(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut out = String::with_capacity(raw.len());

    while i < len {
        // Markdown badge: [![alt](img)](link) -> strip completely
        if chars[i] == '['
            && i + 2 < len
            && chars[i + 1] == '!'
            && chars[i + 2] == '['
        {
            if let Some(alt_end) = find_char(&chars, i + 3, ']') {
                if alt_end + 1 < len && chars[alt_end + 1] == '(' {
                    if let Some(img_end) = find_char(&chars, alt_end + 2, ')') {
                        if img_end + 2 < len
                            && chars[img_end + 1] == ']'
                            && chars[img_end + 2] == '('
                        {
                            if let Some(link_end) = find_char(&chars, img_end + 3, ')') {
                                i = link_end + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // Markdown image: ![alt](url) -> strip completely
        if chars[i] == '!' && i + 1 < len && chars[i + 1] == '[' {
            if let Some(alt_end) = find_char(&chars, i + 2, ']') {
                if alt_end + 1 < len && chars[alt_end + 1] == '(' {
                    if let Some(url_end) = find_char(&chars, alt_end + 2, ')') {
                        i = url_end + 1;
                        continue;
                    }
                }
            }
        }

        // Markdown link: [label](url) -> label
        if chars[i] == '[' {
            if let Some(lbl_end) = find_char(&chars, i + 1, ']') {
                if lbl_end + 1 < len && chars[lbl_end + 1] == '(' {
                    if let Some(url_end) = find_char(&chars, lbl_end + 2, ')') {
                        let label: String = chars[i + 1..lbl_end].iter().collect();
                        out.push_str(&label);
                        i = url_end + 1;
                        continue;
                    }
                }
            }
        }

        out.push(chars[i]);
        i += 1;
    }

    out
}

fn find_char(chars: &[char], start: usize, needle: char) -> Option<usize> {
    let mut i = start;
    while i < chars.len() {
        if chars[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn sanitize_markdown_inline(raw: &str) -> String {
    let step1 = strip_html_comments_and_tags(raw);
    let step2 = strip_markdown_images_and_links(&step1);
    let step3 = replace_typographic_dashes(&step2)
        .replace("**", "")
        .replace("__", "")
        .replace("~~", "")
        .replace('`', "");
    collapse_inline_ws(&step3)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    out = out.trim_end().to_string();
    out.push_str("...");
    out
}

fn strip_bullet_prefix(line: &str) -> Option<&str> {
    let t = line.trim_start();
    if let Some(rest) = t.strip_prefix("- ") {
        return Some(rest);
    }
    if let Some(rest) = t.strip_prefix("* ") {
        return Some(rest);
    }
    if let Some(rest) = t.strip_prefix("+ ") {
        return Some(rest);
    }
    if let Some(rest) = t.strip_prefix("\u{2022} ") {
        return Some(rest);
    }
    // Numbered bullet like "1. " or "2) "
    let bytes = t.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() && idx < 3 && bytes[idx].is_ascii_digit() {
        idx += 1;
    }
    if idx > 0 && idx + 1 < bytes.len() && (bytes[idx] == b'.' || bytes[idx] == b')') && bytes[idx + 1] == b' ' {
        return Some(&t[idx + 2..]);
    }
    None
}

fn is_noise_highlight(clean: &str) -> bool {
    if clean.len() < 4 {
        return true;
    }
    let low = clean.to_ascii_lowercase();
    if low.starts_with("http://")
        || low.starts_with("https://")
        || low.starts_with("full changelog")
        || low.starts_with("sha256")
        || low.starts_with("checksum")
    {
        return true;
    }
    let hex_len = clean.chars().filter(|c| c.is_ascii_hexdigit()).count();
    hex_len >= 40 && hex_len * 100 / clean.chars().count().max(1) >= 75
}

fn extract_release_highlights(raw_body: &str, max_items: usize, max_item_chars: usize) -> Vec<String> {
    let cleaned_body = strip_html_comments_and_tags(raw_body).replace('\r', "");
    let mut bullets = Vec::new();
    let mut prose = Vec::new();
    let mut seen = HashSet::new();
    let mut in_code_fence = false;

    for raw_line in cleaned_body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence || trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#')
            || trimmed.starts_with('|')
            || trimmed.starts_with('>')
            || trimmed == "---"
            || trimmed == "***"
            || trimmed == "___"
        {
            continue;
        }

        if let Some(after_bullet) = strip_bullet_prefix(trimmed) {
            let clean = sanitize_markdown_inline(after_bullet);
            if !is_noise_highlight(&clean) {
                let final_item = truncate_chars(&clean, max_item_chars);
                let key = final_item.to_ascii_lowercase();
                if seen.insert(key) {
                    bullets.push(final_item);
                }
            }
        } else if prose.len() < 3 {
            let clean = sanitize_markdown_inline(trimmed);
            if !is_noise_highlight(&clean) {
                let final_item = truncate_chars(&clean, max_item_chars);
                let key = final_item.to_ascii_lowercase();
                if seen.insert(key) {
                    prose.push(final_item);
                }
            }
        }
    }

    if !bullets.is_empty() {
        bullets.truncate(max_items);
        bullets
    } else {
        prose.truncate(max_items.min(3));
        prose
    }
}

fn normalize_release_notes(raw: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    let no_html = strip_html_comments_and_tags(raw);
    for line in no_html.replace('\r', "").lines() {
        let cleaned = replace_typographic_dashes(&strip_markdown_images_and_links(line));
        let trimmed_end = cleaned.trim_end();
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
    truncate_chars(&joined, max_chars)
}

fn sanitize_release_url(raw_url: Option<&str>, tag: &str) -> String {
    if let Some(u) = raw_url.map(str::trim) {
        if u.starts_with(GITHUB_RELEASES_URL_PREFIX) {
            return u.to_string();
        }
    }
    let clean_tag = sanitize_release_tag(tag);
    if clean_tag.is_empty() {
        GITHUB_RELEASES_FALLBACK_URL.to_string()
    } else {
        format!("{}tag/{}", GITHUB_RELEASES_URL_PREFIX, clean_tag)
    }
}

fn normalize_release_date(raw: Option<&str>) -> String {
    let s = raw.map(str::trim).unwrap_or("");
    if s.len() >= 10 {
        let prefix = &s[..10];
        let b = prefix.as_bytes();
        if b[0..4].iter().all(|c| c.is_ascii_digit())
            && b[4] == b'-'
            && b[5..7].iter().all(|c| c.is_ascii_digit())
            && b[7] == b'-'
            && b[8..10].iter().all(|c| c.is_ascii_digit())
        {
            return prefix.to_string();
        }
    }
    String::new()
}

fn canonical_tag_key(tag: &str) -> String {
    sanitize_release_tag(tag)
        .trim_start_matches('v')
        .trim_start_matches('V')
        .to_ascii_lowercase()
}

fn bundled_entry(
    tag: &str,
    date: &str,
    title: &str,
    highlights: &[&str],
) -> ReleaseHistoryEntry {
    ReleaseHistoryEntry {
        tag: tag.to_string(),
        date: date.to_string(),
        title: title.to_string(),
        highlights: highlights.iter().map(|s| (*s).to_string()).collect(),
        url: format!("{}tag/{}", GITHUB_RELEASES_URL_PREFIX, tag),
        source: "bundled".to_string(),
    }
}

/// Complete offline-first bundled release history (`v2.5.5` down to `v1.0.0`).
pub fn bundled_release_history() -> Vec<ReleaseHistoryEntry> {
    vec![
        bundled_entry(
            "v2.5.5",
            "2027-01-02",
            "Manual Download Source Selector (Auto / Hugging Face / hf-mirror / ModelScope) (#76)",
            &[
                "Manual Download Source Selector (Issue #76): choose Auto, Hugging Face, hf-mirror, or ModelScope directly in Settings, Model Library, Onboarding, or download retry sheets across all 16 languages.",
                "Native Android Mirror Resolver & Failover: routes model weights, dynamic catalog sync, Whisper/Sherpa STT, Supertonic TTS, and Vision/Voice assets through the chosen source with ordered fallback, resumable HTTP Range downloads, and strict SHA-256 verification.",
                "Regression Protection: 13 Flutter widget/unit tests and 16 Android Kotlin tests covering source persistence, URL rewriting, mirror failover, and RTL UI layout.",
            ],
        ),
        bundled_entry(
            "v2.5.4",
            "2027-01-02",
            "Android Microphone Permission Collision Fix & SpeechRecognizer Error 9 Fallback (#73)",
            &[
                "Android Activity Request-Code Registry (Issue #73): resolves a collision where VOICE_PERM_REQUEST and BT_PERM_REQUEST both used request code 5202 in MainActivity, fixing silent mic permission callbacks on Xiaomi HyperOS and Android 16 devices.",
                "SpeechRecognizer Error 9 Automatic Fallback: distinguishes denied RECORD_AUDIO, OEM AppOps restrictions (OPSTR_RECORD_AUDIO), and OEM speech-service rejection (Error 9) with automatic cascade across on-device, system-default, and explicit voice-recognition services.",
                "1-Tap Settings Recovery & Anti-Regression Guards: adds direct Settings recovery in voice permission toasts, a 15-second stale-pending guard, 50 Kotlin JUnit tests, and a static CI scan preventing future request-code collisions.",
            ],
        ),
        bundled_entry(
            "v2.5.3",
            "2027-01-02",
            "Universal Multi-SoC Auto-Adaptation, ARM Mali & Exynos Vulkan Prefill Unlock & Hard Thinking Budget",
            &[
                "Universal ARM64 CPU Microarchitecture Classifier (All-Big-Core & Big.LITTLE): parses /proc/cpuinfo CPU part IDs across quanta_core and Android EngineProcess to unlock all 8 Big cores on MediaTek Dimensity 8400/9300/9400, Snapdragon 8 Elite (2+6), and Snapdragon 8s Gen 4 with adaptive 7T prefill/ViT and 6T decode threading.",
                "ARM Mali, Immortalis & Samsung Exynos Xclipse Hybrid Vulkan Prefill Unlock: fixes offset-128 weight encoding in the mobile UMA canary and non-saturating DP4A probing, adds explicit compute-to-host barriers for Mali sliced L2, and runs a live Plain8 + TVQ2-DP4A 0-ULP canary before enabling vendor-balanced Hybrid Vulkan Prefill.",
                "OEM-Aware RAM & QuantaExpertPool Auto-Tuning + 8K BinKV-Q4: adapts lmkd headroom across Xiaomi HyperOS/MIUI, OPPO ColorOS/OnePlus, Samsung One UI, and AOSP so 9 GiB models on 12 GB phones cleanly activate QuantaExpertPool at 15K context without UFS mmap thrashing.",
                "Hard Thinking Budget & Laptop PL2 Polish (#65, #71): adds hard thinking_budget forcing a clean </think> transition, raises Intel/AMD laptop Max-mode ceiling to 96 C without false thread shedding during 15s PL2 turbo spikes, protects live multimodal KV from system-only /v1/kv/prewarm, and adds distinct [tarkh-minicpmo5] / [minicpmo5-vision] log tags.",
            ],
        ),
        bundled_entry(
            "v2.5.2",
            "2027-01-01",
            "Android Live Screen Share, Screen-to-Web Search, Calibrated Barge-In, Native Windows quanta_core & Issue #65 Fixes",
            &[
                "Android Live Screen Share & Floating Overlay: share your Android screen live into voice conversations with a compact draggable subtitle pill, 1-tap return to Tarkh, automatic screen-change ViT pre-encoding, HD OCR escalation, and 100% KV/ViT cache preservation across Voice <-> Screen Share toggles.",
                "Voice Screen-to-Web Search & Live Clickable Sources: ask Tarkh to search the web about anything on your screen or camera with KV-prefix-preserving visual query extraction and live clickable source pills in Voice, Video, and the floating overlay.",
                "Self-Calibrating Loudspeaker Barge-In & Issue #65 Fixes: live speaker-to-mic barge-in calibration, 0-ULP DeltaNet rollback on photo prewarm cancel (no more cache=0 wipes), in-place Continue after <think> truncation with reasoning_content, and Repeat/Presence penalty controls with automatic Qwen4 anti-loop defaults.",
                "Native Windows x86_64 quanta_core Engine: added zero-dependency Win32 compatibility layer (win_compat.hpp), native Windows C++20 build & unit tests in CI, and automatic quanta_core-windows-x86_64.exe discovery in Tarkh Desktop.",
            ],
        ),
        bundled_entry(
            "v2.5.1",
            "2027-01-01",
            "MiniCPM-o 5.5 HQ v2-L & v2-XL, Android SIGSEGV (139) Fixes & Steady Multi-Thread Stability",
            &[
                "Fixed Android SIGSEGV (139) on MiniCPM-o 5.5 and Qwen4-35B (Issues #65, #66): added full K4V4 key serialization/deserialization and kKvFlagK4V4 header validation in direct-RAM .kvcache save and cold restore (0-ULP verified).",
                "Fixed Android SIGSEGV (139) on long-context MiniCPM5-15B and dynamic thread transitions (Issue #67): replaced split ThreadPool generation atomics with a single 64-bit atomic job descriptor, reset core_ctl windows on burst start to prevent false 5->3 thread drops, and re-pinned thread 0 to the prime core.",
                "Strict GPU Limit = 0% Bypass & Crash Diagnostics (Issue #66): QUANTA_GPU_CAP_PCT=0 / TARKH_NO_VK=1 now skips Vulkan completely on all 4 engines, runtime crash dialogs inspect post-startup logs only, and an async-signal-safe [tarkh-crash] handler prints fault addresses and PCs.",
                "MiniCPM-o 5.5 HQ v2-L (13.93 GiB, 80.17% Tier-2, p=0.74 vs Q8_0) & v2-XL (22.66 GiB, 97.87% Top-1, 100% Vision OCR): added to the signed catalog across Mobile and Desktop, preserving full K=8 routing on HQ tiers plus DSpark Pareto k=3 / pmin=0.55 defaults across CLI and --bench-report.",
            ],
        ),
        bundled_entry(
            "v2.5.0",
            "2026-12-29",
            "Abliterated Flagship Models, Live .steer Toggle & MiniCPM5 Exact FP16 KV Fix",
            &[
                "Abliterated (Uncensored) Flagship Catalog & Live TSTEER01 Toggle: adds dedicated Abliterated variants and reversible lightweight .steer sidecars (81-163 KiB, OFF by default) for Qwen4-35B-A3B, MiniCPM5-15B-A2.5B, and Inkling-2-Mini with instant zero-reload switching.",
                "Always-Visible Steer Control & Library Abliterated Filter: surfaces a quick Steer control in Chat and a dedicated Abliterated filter chip in the Model Library with automatic anti-double-steering protection on baked models.",
                "MiniCPM5 Exact FP16 / MFlashKV-Q8 Fix (Android, Desktop, TarkhOS): disables 4-bit K (--kv-k4v4) on MiniCPM5-15B (NKV=2, no QK-Norm), eliminating multilingual drift and repetition loops while keeping full FP16 KV speed through 16K and MFlashKV-Q8 at 32K+.",
                "ARM64 Build & UI Polish: removes -ffast-math from ARM64 Linux builds to protect Raspberry Pi 5 speculative verification and fixes Light-theme contrast in the Bluetooth pairing sheet.",
            ],
        ),
        bundled_entry(
            "v2.4.3",
            "2026-12-27",
            "K4V4 + Adaptive BinKV-Q4, RAM-Aware MFlashKV v3.2, Beginner Onboarding & Google Play Ready",
            &[
                "Zero-opt-in native K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic: cuts KV RAM by -28.1% to -28.3% (50.6 MiB on Qwen4-35B, 71.8 MiB on MiniCPM5-15B) with 3/3 exact needle recall and 100% SHA-256 bit-exact outputs across Galaxy S24 Ultra and Raspberry Pi 5.",
                "RAM-aware zero-write SSD hot-pool auto-sizing: stays lean (~60-112 MiB) on 6-12 GB phones and 8 GB SBCs while automatically scaling lazy anonymous RAM pools up to 512 MiB on 16 GB Pi 5 / Macs (>64K Qwen4 and >32K MiniCPM5 with 0 bytes written to SSD) and 1024 MiB on 24+ GB desktops (>128K zero-write).",
                "ARM64 4D-VQ and full AVX2 vectorized kernels plus PowerGovernor Mode 8: 0-ULP ARM64 4D-VQ, Stock Pi 5 auto-cooling, and automatic TarkhOS v0.2 tarkhos-thermd coordination.",
                "Beginner onboarding, 16-language Help/FAQ and UI fixes: 3-card Welcome Guide + searchable ? Help & FAQ across 16 locales on Mobile and Desktop, fixed Markdown ordered lists (1, 2, 3, 4), strict LTR code blocks in Arabic RTL chats, plus Google Play 16 KiB ELF alignment and play flavor.",
            ],
        ),
        bundled_entry(
            "v2.4.2",
            "2026-12-26",
            "MiniCPM5 FP16+BinKV Fix, OpenAI Stop Sequences & Universal Prefill Cancel",
            &[
                "MiniCPM5-15B FP16 KV + BinKV long-context fix (PR #51): removes a duplicate finalize_attn_head_gate() call in the FP16 GQA-4 BinKV path that corrupted prompts past 544 tokens on 16+ GB Linux, Raspberry Pi 5, macOS, and Desktop defaults (verified exact needle recall through 9.7K + 227x Turn-2 KV hit and new Gate 11 unit test).",
                "Full OpenAI stop sequence support (PR #51): adds stream-safe StopSequenceMatcher (string or array of up to 16 stops, 0-byte holdback for 1-byte stops, UTF-8 boundary-safe holdback for multi-byte stops, clean EOF flush, exact finish_reason='stop') across /v1/chat/completions (SSE + non-stream) and /completion.",
                "Layer-level prefill cancel on Qwen4 and Inkling-2 plus explicit --kv-sparse-k 0 respect (PR #51): ports layer-boundary TCP FIN abort with clean DeltaNet / ShortConv-SWA state reset (Qwen4 recovery 12.79s -> 0.90-1.44s on Pi 5, Inkling-2 2.36s) and ensures explicit --kv-sparse-k 0 is no longer overridden by auto-BinKV at >=16K.",
            ],
        ),
        bundled_entry(
            "v2.4.1",
            "2026-12-24",
            "Lossless T>0 SpecInfer-Tree, Android Core-Ctl & Auto-Thread Boost, DSH 20K Cancel/KV & In-App Logs",
            &[
                "Lossless T>0 SpecInfer-Tree, 11x NEON sampler, ADPF 1 ms & Android core_ctl/yield fix (PR #47, thanks @dpthinker-ai): +25.7% Qwen4 T=0.6 decode on Galaxy S24 Ultra (19.15 -> 24.07 tok/s, +9.8 pts acceptance) and +22.8% mean_len on SM8750.",
                "Android Auto(0) decode threads and opt-in Vulkan GPU Decode (--vk-decode) Expert Mode switch (PR #46, thanks @dpthinker-ai).",
                "Long-context DSH / pi-ai fixes & Android Engine Logs (PR #48, thanks @hiandy168): layer-level MiniCPM5 prefill cancel (56x faster recovery on S24 Ultra, 6.7x-10x on Pi 5), <=100 ms queued TCP FIN retry eviction, persistent MiniCPM5 system+tools & partial-abort .kvcache, sink-preserving 16+1,024 DSpark KV ring (5.1 MiB fixed, 3.0x faster draft, +25.8% to +46.8% long-context decode), and Settings -> Engine Logs with 1-click Copy.",
            ],
        ),
        bundled_entry(
            "v2.4.0",
            "2026-12-23",
            "Tarkh-Spec v4 Drafters, OpenAI SSE Tool Streaming, PC/Pi LAN Gateway & Fast Cool Eco",
            &[
                "Tarkh-Spec v4 engine & new drafters: Qwen4-35B Prexon v9 + TarkhSel (+6.6% S24 Ultra, 15.6-15.9 tok/s / +17.3% Pi 5), MiniCPM5-15B DSpark-Q4 Hot-16K (262 MiB, 41.2 tok/s S24 Ultra, 22.5 tok/s Pi 5 + SpecGuard), MoE-CaDDTree, SMMLA cost model, SAM (B<=24), and Inkling-2 (+16.1% Pi 5 math speedup).",
                "Strict DSH / pi-ai OpenAI SSE & live tool_calls streaming plus PC and Raspberry Pi Wi-Fi/LAN gateway (--lan, Bearer token auth, #36, PR #40).",
                "Fast Cool Eco mode (4T A720 on mobile) and community polish: --bench-report preload wait, Inkling-2 <|im_end|> CLI stop-token, 1,000-line Desktop log ring, and dynamic bug report title (#14, #41, PR #44).",
            ],
        ),
        bundled_entry(
            "v2.3.0",
            "2026-12-21",
            "Optional Wi-Fi/LAN API, In-App Update Checker, Patch Log & Desktop Telemetry",
            &[
                "Optional Wi-Fi/LAN OpenAI API on mobile with Bearer auth and strict localhost-by-default isolation (#36, #37).",
                "Mobile and Desktop in-app GitHub Releases update checker with 1-click install commands (#38).",
                "Offline-first in-app Patch Log with live GitHub release history refresh.",
                "Live console tok/s telemetry via quanta_core --log-progress plus Desktop auto-bench and per-model avg tok/s badges (#14, #38).",
            ],
        ),
        bundled_entry(
            "v2.2.2",
            "2026-12-18",
            "VPN Fake-IP & TUN Proxy Download Fix (#32)",
            &[
                "Fixed model downloads hanging or failing behind VPN Fake-IP and TUN proxy interfaces (#32).",
                "Improved HTTP range resume and DNS fallback stability for large .tarkh bundles.",
            ],
        ),
        bundled_entry(
            "v2.2.1",
            "2026-12-17",
            "MiniCPM5 3.75x Boost, Document Studio, In-App Browser & Laptop Thermal Guard",
            &[
                "3.75x MiniCPM5-15B-A2.5B speedup with lossless speculative decoding.",
                "Added Desktop Document Studio (.docx, .xlsx, .pptx, .md, .csv) and built-in Web Reader.",
                "Added automatic laptop thermal guard and adaptive CPU pacing.",
            ],
        ),
        bundled_entry(
            "v2.2.0",
            "2026-12-16",
            "Tarkh-Spec v3.2 Lossless Engine, MFlashKV-Edge v3 & DFlash-2 v2.5",
            &[
                "Tarkh-Spec v3.2 lossless speculative verification engine with adaptive draft depth.",
                "MFlashKV-Edge v3 quantized KV cache and DFlash-2 v2.5 drafter support.",
                "Improved sustained decode speed on Android flagships and Raspberry Pi 5.",
            ],
        ),
        bundled_entry(
            "v2.1.4",
            "2026-12-15",
            "Lossless Pi 5 SDOT Boost, Stable S24 Ultra Live Speed & Dedicated API Hub",
            &[
                "Lossless ARM64 SDOT kernel optimizations boosting Raspberry Pi 5 decode throughput.",
                "Steady-state thermal tuning for Galaxy S24 Ultra live sessions.",
                "Dedicated API Hub panel for OpenCode, VS Code, Claude Code, and Cline.",
            ],
        ),
        bundled_entry(
            "v2.1.3",
            "2026-12-14",
            "20x Faster Pi Agent, Zero-Copy QR Pairing & Hardware Doctor",
            &[
                "20x faster Raspberry Pi agent startup and workspace command execution.",
                "Zero-copy QR and 1-Tap USB-C pairing with per-session token security.",
                "Built-in Hardware Doctor diagnostics and privacy-safe benchmark reporting.",
            ],
        ),
        bundled_entry(
            "v2.1.2",
            "2026-12-14",
            "Signed Dynamic Catalog & Turnkey Bundles",
            &[
                "Ed25519-signed dynamic model catalog with automatic offline fallback.",
                "Turnkey .tarkh bundles auto-pairing base weights, drafters, and vision projectors.",
            ],
        ),
        bundled_entry(
            "v2.1.1",
            "2026-12-14",
            "Qwen4-35B v2.1 Gallery Bundles & Android Diagnostics",
            &[
                "Added Qwen4-35B-A3B v2.1 gallery bundles with streamlined installation.",
                "Expanded Android memory, thermal, and ADB tunnel diagnostics.",
            ],
        ),
        bundled_entry(
            "v2.1.0",
            "2026-12-14",
            "2x Mobile Multi-Context Speedup & Direct iOS/macOS/Pi 5 Releases",
            &[
                "Up to 2x faster mobile multi-context inference across 0.5K to 128K prompts.",
                "Published direct prebuilt release artifacts for iOS, macOS, Linux, Windows, and Raspberry Pi 5.",
            ],
        ),
        bundled_entry(
            "v2.0.1",
            "2026-12-13",
            "Laptop & No-dGPU Patch (Auto SMT Dedup, x86 Thermals & 1-Click Auto-Tune)",
            &[
                "Automatic SMT physical-core deduplication for x86 laptops without discrete GPUs.",
                "Real-time x86 CPU thermal monitoring and 1-Click Auto-Tune calibration.",
            ],
        ),
        bundled_entry(
            "v2.0.0",
            "2026-12-13",
            "Native .tarkh Format, 256K MFlashKV-Edge v2 & Tarkh Desktop",
            &[
                "Introduced the native .tarkh quantized MoE container format with zero-copy mmap loading.",
                "256K-capable MFlashKV-Edge v2 KV cache compression and persistent .kvcache reuse.",
                "First stable Tarkh Desktop workspace with integrated editor, chat, and OpenAI gateway.",
            ],
        ),
        bundled_entry(
            "v1.3.1",
            "2026-12-10",
            "16 Languages & 19.68 MB Compact APK",
            &[
                "Full 16-language localization across mobile and desktop workspaces.",
                "Trimmed Android release APK down to 19.68 MB.",
            ],
        ),
        bundled_entry(
            "v1.3.0",
            "2026-12-09",
            "Raspberry Pi 5 v6.3, USB-C Web Gallery, Rust Desktop & Qwen4 Vision",
            &[
                "Raspberry Pi 5 v6.3 native support and zero-dependency Rust Desktop workspace.",
                "USB-C Web Gallery model manager and Qwen4 Vision multimodal image support.",
            ],
        ),
        bundled_entry(
            "v1.2.0",
            "2026-12-07",
            "3 Native Mobile Engines, RAM Priority Mode & Swiss-Monochrome UI",
            &[
                "Unified 3 native mobile MoE engines with RAM Priority Mode for low-memory stability.",
                "Introduced the clean Swiss-Monochrome light and dark design language.",
            ],
        ),
        bundled_entry(
            "v1.1.0",
            "2026-12-06",
            "Wave 9 Qwen4-35B-A3B Mobile Engine",
            &[
                "Wave 9 Qwen4-35B-A3B mobile runtime with faster sparse expert scheduling.",
                "Improved mobile streaming latency and memory headroom.",
            ],
        ),
        bundled_entry(
            "v1.0.0",
            "2026-12-01",
            "On-Device Mobile AI & USB-C Compute Engine",
            &[
                "Initial release of Tarkh on-device mobile LLM inference by Ruben Torney.",
                "Local USB-C compute bridge turning smartphones into private OpenAI-compatible AI engines.",
            ],
        ),
    ]
}

pub fn offline_release_history_response(
    current_version: &str,
    err_msg: &str,
) -> ReleaseHistoryResponse {
    ReleaseHistoryResponse {
        current_version: current_version.trim().trim_start_matches('v').to_string(),
        source: "bundled".to_string(),
        checked_at_utc: benchmarks::now_utc_iso8601(),
        cached: false,
        offline: true,
        error: err_msg.to_string(),
        releases: bundled_release_history(),
    }
}

/// Parses GitHub `/repos/RubenTorney/tarkh/releases?per_page=15` JSON array payload.
pub fn parse_github_releases_json(raw: &str) -> Result<Vec<ReleaseHistoryEntry>, String> {
    let root = json::parse(raw).map_err(|e| format!("invalid GitHub releases JSON: {}", e))?;
    let Json::Arr(items) = root else {
        return Err("GitHub releases JSON root is not an array".to_string());
    };

    let mut parsed = Vec::new();
    for item in items {
        let is_draft = item.get("draft").and_then(|x| x.as_bool()).unwrap_or(false);
        if is_draft {
            continue;
        }
        let Some(tag) = item
            .get("tag_name")
            .and_then(|x| x.as_str())
            .map(sanitize_release_tag)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let raw_title = item
            .get("name")
            .and_then(|x| x.as_str())
            .map(sanitize_markdown_inline)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| tag.clone());
        let title = truncate_chars(&raw_title, 140);

        let date = normalize_release_date(
            item.get("published_at")
                .and_then(|x| x.as_str())
                .or_else(|| item.get("created_at").and_then(|x| x.as_str())),
        );

        let url = sanitize_release_url(item.get("html_url").and_then(|x| x.as_str()), &tag);

        let mut highlights = item
            .get("body")
            .and_then(|x| x.as_str())
            .map(|b| extract_release_highlights(b, 5, 180))
            .unwrap_or_default();
        if highlights.is_empty() {
            highlights.push(format!("Release {} published on GitHub.", tag));
        }

        parsed.push(ReleaseHistoryEntry {
            tag,
            date,
            title,
            highlights,
            url,
            source: "github".to_string(),
        });
    }

    Ok(parsed)
}

/// Merges live GitHub releases onto the bundled offline history without duplicating bundled tags,
/// sorting descending by release semver so newer releases (`v2.3.1+`) always appear first.
pub fn merge_release_history(
    live: Vec<ReleaseHistoryEntry>,
    bundled: Vec<ReleaseHistoryEntry>,
) -> Vec<ReleaseHistoryEntry> {
    let mut seen = HashSet::new();
    let mut merged = Vec::with_capacity(bundled.len() + live.len());

    for entry in bundled {
        let key = canonical_tag_key(&entry.tag);
        if !key.is_empty() && seen.insert(key) {
            merged.push(entry);
        }
    }

    for entry in live {
        let key = canonical_tag_key(&entry.tag);
        if !key.is_empty() && seen.insert(key) {
            merged.push(entry);
        }
    }

    merged.sort_by(|a, b| {
        compare_release_semver(&b.tag, &a.tag).then_with(|| b.date.cmp(&a.date))
    });
    merged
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
        .map(sanitize_markdown_inline)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| raw_tag.clone());

    let release_url = root
        .get("html_url")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|u| u.starts_with(GITHUB_RELEASES_URL_PREFIX))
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

fn fetch_github_api_raw(url: &str, current_version: &str) -> Result<String, String> {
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
            url,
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
            ua, url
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

/// Fetches latest release JSON over HTTPS using zero-dependency system `curl`
/// (with PowerShell fallback on Windows).
pub fn fetch_github_latest_release_raw(current_version: &str) -> Result<String, String> {
    fetch_github_api_raw(GITHUB_LATEST_RELEASE_API, current_version)
}

/// Fetches recent releases list JSON array over HTTPS using zero-dependency system `curl`
/// (with PowerShell fallback on Windows).
pub fn fetch_github_releases_raw(current_version: &str) -> Result<String, String> {
    fetch_github_api_raw(GITHUB_RELEASES_LIST_API, current_version)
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

#[derive(Default)]
pub struct ReleaseHistoryCache {
    last_checked: Option<Instant>,
    last_result: Option<ReleaseHistoryResponse>,
}

impl ReleaseHistoryCache {
    pub fn get_cached(&self, force: bool) -> Option<ReleaseHistoryResponse> {
        if force {
            return None;
        }
        if let (Some(ts), Some(prev)) = (self.last_checked, self.last_result.as_ref()) {
            let ttl = if !prev.offline {
                RELEASE_HISTORY_CACHE_TTL
            } else {
                RELEASE_HISTORY_ERROR_CACHE_TTL
            };
            if ts.elapsed() < ttl {
                let mut cached = prev.clone();
                cached.cached = true;
                return Some(cached);
            }
        }
        None
    }

    pub fn store(&mut self, res: ReleaseHistoryResponse) {
        self.last_checked = Some(Instant::now());
        self.last_result = Some(res);
    }
}

/// Fetches offline-first + live-refreshing release history without holding the cache mutex
/// during the network request.
pub fn fetch_release_history_lock_free<F>(
    cache: &Mutex<ReleaseHistoryCache>,
    current_version: &str,
    force_refresh: bool,
    fetcher: F,
) -> ReleaseHistoryResponse
where
    F: FnOnce(&str) -> Result<String, String>,
{
    if let Some(hit) = cache
        .lock()
        .ok()
        .and_then(|guard| guard.get_cached(force_refresh))
    {
        return hit;
    }

    let clean_cur = current_version.trim().trim_start_matches('v').to_string();
    let resp = match fetcher(current_version) {
        Ok(raw) => match parse_github_releases_json(&raw) {
            Ok(live_entries) => ReleaseHistoryResponse {
                current_version: clean_cur,
                source: "github".to_string(),
                checked_at_utc: benchmarks::now_utc_iso8601(),
                cached: false,
                offline: false,
                error: String::new(),
                releases: merge_release_history(live_entries, bundled_release_history()),
            },
            Err(e) => offline_release_history_response(current_version, &e),
        },
        Err(e) => offline_release_history_response(current_version, &e),
    };

    if let Ok(mut guard) = cache.lock() {
        guard.store(resp.clone());
    }
    resp
}

pub fn fetch_release_history_cached(
    cache: &Mutex<ReleaseHistoryCache>,
    current_version: &str,
    force_refresh: bool,
) -> ReleaseHistoryResponse {
    fetch_release_history_lock_free(
        cache,
        current_version,
        force_refresh,
        fetch_github_releases_raw,
    )
}

#[allow(dead_code)]
pub fn fetch_release_history(
    current_version: &str,
    force_refresh: bool,
) -> ReleaseHistoryResponse {
    static GLOBAL_HISTORY_CACHE: OnceLock<Mutex<ReleaseHistoryCache>> = OnceLock::new();
    let cache = GLOBAL_HISTORY_CACHE.get_or_init(|| Mutex::new(ReleaseHistoryCache::default()));
    fetch_release_history_cached(cache, current_version, force_refresh)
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
        assert!(!safe.contains(' ') || safe.ends_with("| bash"));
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

    #[test]
    fn bundled_release_history_completeness_order_urls_and_zero_em_dash() {
        let history = bundled_release_history();
        assert_eq!(history.len(), 26, "expected exactly 26 bundled releases");
        assert_eq!(history.first().unwrap().tag, "v2.5.5");
        assert_eq!(history.first().unwrap().date, "2027-01-02");
        assert_eq!(history.last().unwrap().tag, "v1.0.0");

        let expected_tags = [
            "v2.5.5", "v2.5.4", "v2.5.3", "v2.5.2", "v2.5.1", "v2.5.0", "v2.4.3", "v2.4.2", "v2.4.1", "v2.4.0", "v2.3.0", "v2.2.2", "v2.2.1", "v2.2.0", "v2.1.4", "v2.1.3", "v2.1.2",
            "v2.1.1", "v2.1.0", "v2.0.1", "v2.0.0", "v1.3.1", "v1.3.0", "v1.2.0", "v1.1.0",
            "v1.0.0",
        ];
        let actual_tags: Vec<&str> = history.iter().map(|e| e.tag.as_str()).collect();
        assert_eq!(actual_tags, expected_tags);

        for pair in history.windows(2) {
            assert_eq!(
                compare_release_semver(&pair[0].tag, &pair[1].tag),
                Ordering::Greater,
                "releases must be strictly descending: {} vs {}",
                pair[0].tag,
                pair[1].tag
            );
        }

        for entry in &history {
            assert_eq!(entry.source, "bundled");
            assert_eq!(entry.date.len(), 10);
            assert!(!entry.title.is_empty());
            assert!(!entry.highlights.is_empty());
            assert!(entry.url.starts_with(GITHUB_RELEASES_URL_PREFIX));
            assert!(!entry.tag.contains('\u{2014}'));
            assert!(!entry.title.contains('\u{2014}'));
            assert!(!entry.url.contains('\u{2014}'));
            for h in &entry.highlights {
                assert!(!h.is_empty());
                assert!(!h.contains('\u{2014}'), "em-dash found in highlight: {}", h);
            }
        }
    }

    #[test]
    fn parse_and_merge_github_releases_prepends_newer_sanitizes_and_validates_urls() {
        let em = "\u{2014}";
        let raw = format!(
            r###"[
                {{
                    "tag_name": "v2.7.0-draft",
                    "name": "Hidden Draft",
                    "draft": true,
                    "published_at": "2027-01-10T00:00:00Z",
                    "html_url": "https://github.com/RubenTorney/tarkh/releases/tag/v2.7.0-draft",
                    "body": "- Should not appear"
                }},
                {{
                    "tag_name": "v2.6.0",
                    "name": "<b>Tarkh v2.6.0</b> {em} Faster MoE Prefill",
                    "draft": false,
                    "published_at": "2027-01-05T12:34:56Z",
                    "html_url": "https://evil.example.com/spoof",
                    "body": "<!-- hidden -->\n[![badge](https://img.shields.io/test.svg)](https://example.com)\n![banner](https://example.com/a.png)\n## Highlights\n- **2x prefill** {em} zero regression ([details](https://github.com/RubenTorney/tarkh))\n- Added <span class=\"x\">auto-cache</span> warming\n```bash\necho ignore code fence\n```\n- Full Changelog: https://github.com/RubenTorney/tarkh/compare/v2.4.3...v2.6.0"
                }},
                {{
                    "tag_name": "v2.4.0",
                    "name": "Duplicate of bundled",
                    "draft": false,
                    "published_at": "2026-12-23T10:00:00Z",
                    "html_url": "https://github.com/RubenTorney/tarkh/releases/tag/v2.4.0",
                    "body": "- Duplicate note"
                }}
            ]"###,
            em = em
        );

        let live = parse_github_releases_json(&raw).unwrap();
        assert_eq!(live.len(), 2, "draft must be excluded");
        assert_eq!(live[0].tag, "v2.6.0");
        assert_eq!(live[0].date, "2027-01-05");
        assert_eq!(live[0].source, "github");
        assert_eq!(
            live[0].url,
            "https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0",
            "spoofed URL must fall back to canonical release tag URL"
        );
        assert!(!live[0].title.contains('<'));
        assert!(!live[0].title.contains('\u{2014}'));
        assert!(live[0].title.contains("Tarkh v2.6.0 - Faster MoE Prefill"));
        assert_eq!(live[0].highlights.len(), 2);
        assert!(live[0].highlights[0].contains("2x prefill - zero regression (details)"));
        assert!(!live[0].highlights[0].contains('\u{2014}'));
        assert!(!live[0].highlights[0].contains("!["));
        assert!(!live[0].highlights[1].contains('<'));
        assert!(live[0].highlights[1].contains("Added auto-cache warming"));

        let merged = merge_release_history(live, bundled_release_history());
        assert_eq!(merged.len(), 27, "v2.6.0 prepended onto 26 bundled releases");
        assert_eq!(merged[0].tag, "v2.6.0");
        assert_eq!(merged[0].source, "github");
        assert_eq!(merged[1].tag, "v2.5.5");
        assert_eq!(merged[1].source, "bundled");
        assert_eq!(merged.last().unwrap().tag, "v1.0.0");
    }

    #[test]
    fn release_history_cache_lock_free_reuse_force_and_offline_fallback() {
        let cache = Mutex::new(ReleaseHistoryCache::default());
        let mut calls = 0usize;
        let sample = r#"[{"tag_name":"v2.6.0","name":"Tarkh v2.6.0","draft":false,"published_at":"2027-01-05T00:00:00Z","html_url":"https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0","body":"- Live note"}]"#;

        let r1 = fetch_release_history_lock_free(&cache, "2.5.5", false, |_| {
            // Mutex MUST NOT be held during HTTP fetch!
            assert!(
                cache.try_lock().is_ok(),
                "release_history_cache lock must be released during HTTP fetch"
            );
            calls += 1;
            Ok(sample.to_string())
        });
        assert_eq!(calls, 1);
        assert_eq!(r1.source, "github");
        assert!(!r1.cached);
        assert!(!r1.offline);
        assert_eq!(r1.releases.len(), 27);
        assert_eq!(r1.releases[0].tag, "v2.6.0");
        assert!(!r1.checked_at_utc.is_empty());

        let r2 = fetch_release_history_lock_free(&cache, "2.5.5", false, |_| {
            calls += 1;
            Ok(sample.to_string())
        });
        assert_eq!(calls, 1, "second call within 6h must reuse cache");
        assert!(r2.cached);
        assert_eq!(r2.releases.len(), 27);

        let r3 = fetch_release_history_lock_free(&cache, "2.5.5", true, |_| {
            calls += 1;
            Err("network unreachable".to_string())
        });
        assert_eq!(calls, 2, "force=true must bypass cache");
        assert_eq!(r3.source, "bundled");
        assert!(r3.offline);
        assert_eq!(r3.error, "network unreachable");
        assert_eq!(r3.releases.len(), 26, "offline fallback must return all 26 bundled releases");
        assert_eq!(r3.releases[0].tag, "v2.5.5");
    }
}
