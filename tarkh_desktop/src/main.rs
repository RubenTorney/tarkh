//! Tarkh Desktop: Ultra-light Swiss-monochrome desktop workspace & OpenAI gateway.
//! Zero external crates: compiles in ~2s into a single <1.5 MiB binary (~3–8 MiB RSS).
//! Connects to Tarkh Phone (USB-C 1-Tap pairing / Wi-Fi LAN / Bluetooth), local quanta_core, or any OpenAI backend.

mod benchmarks;
mod ed25519;
mod http;
mod json;
mod lan_gateway;
mod models;
mod telemetry;
mod updates;
mod web_search;

use json::Json;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("../ui/index.html");

// Official Swiss-Monochrome Tarkh mark (obsidian chamfered-T with subtle architectural grid + corner dot, matching TarkhWebApp.kt)
const FAVICON_SVG: &str = concat!(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\">",
    "<defs><clipPath id=\"r\"><rect width=\"64\" height=\"64\" rx=\"14\"/></clipPath></defs>",
    "<g clip-path=\"url(#r)\">",
    "<rect width=\"64\" height=\"64\" fill=\"#0E0E11\"/>",
    "<path d=\"M16 0V64M32 0V64M48 0V64M0 16H64M0 32H64M0 48H64\" stroke=\"#1C1C22\" stroke-width=\"1\"/>",
    "<polygon points=\"17,16 47,16 48.5,17.5 48.5,22.5 47,24 36.2,24 36.2,47.5 34.7,49 29.3,49 27.8,47.5 27.8,24 17,24 15.5,22.5 15.5,17.5\" fill=\"#FAFAFA\"/>",
    "<polygon points=\"32,20.5 48.5,19.5 48.5,22.5 47,24 36.2,24 36.2,47.5 34.7,49 32,49\" fill=\"#D8D8E0\"/>",
    "<circle cx=\"51\" cy=\"51\" r=\"1.7\" fill=\"#808088\"/>",
    "</g></svg>"
);

#[derive(Debug, Clone)]
struct AppConfig {
    mode: String,            // usb | wifi | bt | quanta | custom
    backend_url: String,     // e.g. http://127.0.0.1:8080
    api_key: String,
    api_keys_by_origin: BTreeMap<String, String>,
    workspace: PathBuf,
    bind_host: String,       // default 127.0.0.1; use 0.0.0.0 for headless Raspberry Pi / LAN
    ui_port: u16,
    gateway_port: Option<u16>,
    quanta_bin: String,
    quanta_model: String,
    quanta_drafter: String,  // optional manual drafter; auto-detected when empty
    quanta_threads: u32,
    quanta_ctx: u32,
    power_mode: String,      // eco | sweetspot | max
    cpu_cap_pct: u32,        // 30..=100
    ram_reserve_mib: u32,    // 0 = auto
    kv_k8v4: bool,           // default true
    allow_ssd_kv_offload: bool, // ALWAYS forced false in Tarkh Desktop v2.0 (RAM ceiling strictly enforced)
    kv_spill_dir: String,    // optional override; empty -> auto config_dir/kv-spill when offload enabled
    kv_cache_dir: String,    // optional override; empty -> ~/.tarkh/kv_cache (passed via --kv-cache-dir)
    codec: String,           // default "full"
    models_dir: String,      // scanned directory for local GGUF bundles
    usb_auto_reconnect: bool,
    usb_phone_port: u16,     // default 8080; automatic fallback check to 8081
    bt_target: String,
    searxng_url: String,     // optional user-configured SearXNG instance URL (0 API key)
    auto_compact: bool,      // default true (auto-compacts conversation at 80% context window)
    auto_bench_after_download: bool, // default true (runs short local bench after model download)
    live_console_stats: bool,        // default true (passes --log-progress to local quanta_core)
    lan_port: u16,                   // opt-in Wi-Fi/LAN OpenAI gateway port (default 8080, OFF by default)
    lan_allowlist: String,           // optional comma-separated IPv4/CIDR/prefix allowlist
}

fn backend_origin_key(raw_url: &str) -> String {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(parsed) = http::parse_http_url(trimmed) {
        let host = parsed.host.to_ascii_lowercase();
        let norm_host = if host == "localhost" {
            "127.0.0.1".to_string()
        } else {
            host
        };
        return format!("http://{}:{}", norm_host, parsed.port);
    }
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let authority = rest.split('/').next().unwrap_or("").to_ascii_lowercase();
        let norm_auth = if let Some(after) = authority.strip_prefix("localhost:") {
            format!("127.0.0.1:{}", after)
        } else if authority == "localhost" {
            "127.0.0.1".to_string()
        } else {
            authority
        };
        return format!("{}://{}", scheme.to_ascii_lowercase(), norm_auth);
    }
    trimmed.to_ascii_lowercase()
}

impl AppConfig {
    fn key_for_origin(&self, target_url: &str) -> String {
        let target_origin = backend_origin_key(target_url);
        if target_origin.is_empty() {
            return String::new();
        }
        let cur_origin = backend_origin_key(&self.backend_url);
        if target_origin == cur_origin && !self.api_key.trim().is_empty() {
            return self.api_key.clone();
        }
        self.api_keys_by_origin
            .get(&target_origin)
            .cloned()
            .unwrap_or_default()
    }

    fn switch_backend_url(
        &mut self,
        new_url: &str,
        explicit_api_key: Option<&str>,
        clear_api_key: bool,
    ) {
        let old_origin = backend_origin_key(&self.backend_url);
        if !old_origin.is_empty() && !self.api_key.trim().is_empty() {
            self.api_keys_by_origin
                .insert(old_origin.clone(), self.api_key.clone());
        }

        let trimmed_url = new_url.trim().trim_end_matches('/');
        if !trimmed_url.is_empty() {
            self.backend_url = trimmed_url.to_string();
        }
        let new_origin = backend_origin_key(&self.backend_url);

        if clear_api_key {
            self.api_key.clear();
            if !new_origin.is_empty() {
                self.api_keys_by_origin.remove(&new_origin);
            }
        } else if let Some(k) = explicit_api_key.map(str::trim).filter(|s| !s.is_empty()) {
            self.api_key = k.to_string();
            if !new_origin.is_empty() {
                self.api_keys_by_origin
                    .insert(new_origin, self.api_key.clone());
            }
        } else if new_origin != old_origin {
            // Host/origin changed without an explicit key: NEVER carry over another host's token!
            self.api_key = self
                .api_keys_by_origin
                .get(&new_origin)
                .cloned()
                .unwrap_or_default();
        } else if !new_origin.is_empty() && !self.api_key.trim().is_empty() {
            self.api_keys_by_origin
                .insert(new_origin, self.api_key.clone());
        }
    }

    fn normalize_power_mode(raw: &str) -> String {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" => "eco".into(),
            "max" => "max".into(),
            _ => "sweetspot".into(),
        }
    }

    fn effective_governor(&self) -> (u32, u32) {
        let base_t = self.quanta_threads.clamp(1, 128);
        let cap = self.cpu_cap_pct.clamp(30, 100);
        let pct = match self.power_mode.as_str() {
            "eco" => cap.min(50),
            "sweetspot" => cap.min(85),
            _ => cap,
        };
        let eff_threads = if base_t <= 4 && self.power_mode == "sweetspot" && pct >= 80 {
            base_t
        } else {
            ((base_t as f64) * (pct as f64 / 100.0)).round().max(1.0) as u32
        };
        (eff_threads.clamp(1, 128), pct)
    }
}

#[derive(Debug, Clone, Copy)]
struct KvRamBudget {
    max_safe_ram_ctx: u32,
    kv_bytes_per_tok: u64,
    active_weights_mib: f64,
    os_reserve_mib: f64,
    avail_kv_mib: f64,
    model_max_ctx: u32,
}

impl KvRamBudget {
    fn kv_mib_for_ctx(&self, ctx: u32) -> f64 {
        (ctx as f64 * self.kv_bytes_per_tok as f64) / (1024.0 * 1024.0)
    }
}

fn infer_model_file_bytes(model_path: &str) -> Option<u64> {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = Path::new(trimmed);
    if let Ok(md) = fs::metadata(p) {
        if md.is_file() {
            return Some(md.len());
        }
        if md.is_dir() {
            let mut sum = 0u64;
            if let Ok(rd) = fs::read_dir(p) {
                for ent in rd.flatten() {
                    let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
                    let is_ple = name.contains("_ple.")
                        || name.contains("-ple.")
                        || name.starts_with("ple_")
                        || name.starts_with("ple-");
                    if !is_ple && (name.ends_with(".tarkh") || name.ends_with(".gguf")) {
                        if let Ok(m) = ent.metadata() {
                            sum = sum.saturating_add(m.len());
                        }
                    }
                }
            }
            if sum > 0 {
                return Some(sum);
            }
        }
    }
    None
}

fn compute_kv_ram_budget(
    ram_total_mib: u64,
    model_path: &str,
    kv_k8v4: bool,
    ram_reserve_mib: u32,
    spill_enabled: bool,
) -> KvRamBudget {
    const MIB: u64 = 1024 * 1024;
    let total_bytes = if ram_total_mib > 0 {
        ram_total_mib.saturating_mul(MIB)
    } else {
        16 * 1024 * MIB
    };
    let lower = model_path.to_ascii_lowercase();
    let is_qwen4 = lower.contains("qwen4") || lower.contains("qwen-4") || lower.contains("qwen_4");
    let is_nanbeige = lower.contains("nanbeige");
    let is_minicpm_o =
        lower.contains("minicpm-o") || lower.contains("minicpm_o") || lower.contains("minicpmo");
    let is_minicpm5 = !is_minicpm_o
        && (lower.contains("minicpm5")
            || lower.contains("minicpm-5")
            || lower.contains("minicpm_5"));
    let is_inkling = lower.contains("inkling");
    let is_tarkh = lower.contains(".tarkh");
    let is_gguf = lower.ends_with(".gguf");

    // Exact per-token KV bytes matching quanta_core/tarkh_telemetry.hpp
    // (When SSD spill is enabled, hot RAM pages in PagedKvStore are Q8_0 K+V = 68 B/32 elems.)
    let (kv_bytes_per_tok, mut workspace_bytes, default_weights_bytes, model_max_ctx) = if is_qwen4 {
        let bpt = if kv_k8v4 && !spill_enabled { 8320u64 } else { 10880u64 }; // 10 full-attn layers
        let def_w = if is_tarkh { 9000 * MIB } else { 5500 * MIB };
        (bpt, 384 * MIB, def_w, 262144u32)
    } else if is_minicpm_o {
        // MiniCPM-o 5.5: 40L Qwen3.5-MoE hybrid (10 full-attn GQA + 30 DeltaNet), exact match to EngineProcess.kt
        let bpt = if kv_k8v4 && !spill_enabled { 8320u64 } else { 10880u64 };
        (bpt, 384 * MIB, 9270 * MIB, 262144u32)
    } else if is_nanbeige {
        let bpt = if kv_k8v4 && !spill_enabled { 73216u64 } else { 95744u64 }; // 44 logical full-attn layers
        (bpt, 320 * MIB, 2350 * MIB, 131072u32)
    } else if is_minicpm5 {
        let bpt = if kv_k8v4 { 11648u64 } else { 28672u64 }; // 28 layers, 2 KV heads, 128D
        (bpt, 320 * MIB, 5200 * MIB, 262144u32)
    } else if is_inkling {
        // 8 global full-attn layers + 40 SWA(1024) fixed (~89 MiB)
        let swa_fixed = 40u64 * 1024 * 8 * 4 * 68;
        (8u64 * 8 * 4 * 68, 256 * MIB + swa_fixed, 3200 * MIB, 262144u32)
    } else if is_tarkh {
        let bpt = if lower.contains("0.6b") { 114688u64 } else { 131072u64 }; // FP16 KV
        (bpt, 256 * MIB, 512 * MIB, 40960u32)
    } else {
        let bpt = if kv_k8v4 { 32768u64 } else { 65536u64 };
        (bpt, 256 * MIB, 2560 * MIB, 262144u32)
    };

    let mut active_weights_bytes = infer_model_file_bytes(model_path).unwrap_or(default_weights_bytes);
    // Only subtract the ~5.4 GB lazy pread PLE table heuristic from legacy monolithic Qwen4 .gguf
    // files (>6.5 GB). Native .tarkh models (e.g. 8.79 GiB) already externalize `qwen4_ple.tarkh`!
    if is_qwen4 && !is_tarkh && is_gguf && active_weights_bytes > 6_500_000_000 {
        active_weights_bytes = active_weights_bytes.saturating_sub(5_400_000_000).max(3_000_000_000);
    }
    if ram_reserve_mib > 0 {
        active_weights_bytes = active_weights_bytes.min((ram_reserve_mib as u64).saturating_mul(MIB));
    }
    if workspace_bytes < 256 * MIB {
        workspace_bytes = 256 * MIB;
    }

    // Linux / Pi 5 / Desktop OS reserve: max(1.5 GiB, 15% of total RAM)
    let os_reserve_bytes = (1536 * MIB).max((total_bytes.saturating_mul(15)) / 100);
    let min_kv_ram = 128 * MIB;
    let non_kv = os_reserve_bytes
        .saturating_add(active_weights_bytes)
        .saturating_add(workspace_bytes);
    let avail_kv_bytes = if total_bytes > non_kv.saturating_add(min_kv_ram) {
        total_bytes - non_kv
    } else {
        min_kv_ram
    };

    let raw_tokens = avail_kv_bytes / kv_bytes_per_tok.max(1);
    let aligned = ((raw_tokens / 1024) * 1024).min(model_max_ctx as u64) as u32;
    let max_safe_ram_ctx = aligned.clamp(2048.min(model_max_ctx), model_max_ctx);

    KvRamBudget {
        max_safe_ram_ctx,
        kv_bytes_per_tok,
        active_weights_mib: (active_weights_bytes as f64) / (MIB as f64),
        os_reserve_mib: (os_reserve_bytes as f64) / (MIB as f64),
        avail_kv_mib: (avail_kv_bytes as f64) / (MIB as f64),
        model_max_ctx,
    }
}

#[derive(Debug, Clone)]
struct LogRing {
    lines: VecDeque<String>,
    max_lines: usize,
}

impl LogRing {
    fn new(max_lines: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(max_lines.min(256)),
            max_lines: max_lines.max(16),
        }
    }

    fn push_line(&mut self, raw: &str) {
        let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
        let capped = if trimmed.len() > 2048 {
            let mut end = 2048;
            while end > 0 && !trimmed.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}…", &trimmed[..end])
        } else {
            trimmed.to_string()
        };
        if self.lines.len() >= self.max_lines {
            self.lines.pop_front();
        }
        self.lines.push_back(capped);
    }

    fn clear(&mut self) {
        self.lines.clear();
    }

    fn as_string(&self) -> String {
        let mut out = String::new();
        for (i, line) in self.lines.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(line);
        }
        out
    }

    fn lines_vec(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }
}

const LOCAL_ENGINE_LOG_RING_CAP: usize = 1000;

struct ManagedChild {
    child: Option<Child>,
    port: u16,
    has_mmproj: bool,
    active_spec_mode: Option<String>,
    spec_auto: bool,
    log: Arc<Mutex<LogRing>>,
}

impl ManagedChild {
    fn new(port: u16) -> Self {
        Self {
            child: None,
            port,
            has_mmproj: false,
            active_spec_mode: None,
            spec_auto: false,
            log: Arc::new(Mutex::new(LogRing::new(LOCAL_ENGINE_LOG_RING_CAP))),
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        stop_proc(self);
    }
}

#[cfg(unix)]
mod signal_guard {
    use std::sync::atomic::{AtomicBool, Ordering};

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;

    static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }

    extern "C" fn handle_shutdown_signal(_sig: i32) {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
    }

    pub fn install_shutdown_handlers() {
        unsafe {
            let _ = signal(SIGINT, handle_shutdown_signal);
            let _ = signal(SIGTERM, handle_shutdown_signal);
        }
    }

    pub fn shutdown_requested() -> bool {
        SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
    }
}

#[cfg(not(unix))]
mod signal_guard {
    pub fn install_shutdown_handlers() {}

    pub fn shutdown_requested() -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnectionState {
    Offline,
    NoKey,
    AuthRejected,
    NoModel,
    Ready,
}

impl ConnectionState {
    fn as_str(self) -> &'static str {
        match self {
            ConnectionState::Offline => "offline",
            ConnectionState::NoKey => "no_key",
            ConnectionState::AuthRejected => "auth_rejected",
            ConnectionState::NoModel => "no_model",
            ConnectionState::Ready => "ready",
        }
    }
}

/// Evaluates honest 5-state backend connectivity using BOTH `/health` and authenticated `/v1/models`
/// (or `/tarkh/models`). Never reports `"ready"` when `/v1/models` returns 401/403, and treats
/// HTTP 503 (backend reachable, no model loaded) as distinct `"no_model"` rather than `"offline"`.
fn classify_connection_state(
    health_res: &Result<(u16, String), String>,
    models_res: Option<&Result<(u16, String), String>>,
    api_key: &str,
) -> (ConnectionState, String) {
    let has_key = !api_key.trim().is_empty();
    match health_res {
        Err(e) => (ConnectionState::Offline, e.clone()),
        Ok((hcode, _)) if *hcode == 401 || *hcode == 403 => {
            if has_key {
                (ConnectionState::AuthRejected, format!("HTTP {} on /health", hcode))
            } else {
                (ConnectionState::NoKey, format!("HTTP {} on /health (API key required)", hcode))
            }
        }
        Ok((503, _)) => (ConnectionState::NoModel, "HTTP 503 on /health (no model loaded)".into()),
        Ok((hcode, _)) if !(200..400).contains(hcode) => {
            (ConnectionState::Offline, format!("HTTP {} on /health", hcode))
        }
        Ok((hcode, _)) => match models_res {
            Some(Ok((mcode, _))) if (200..300).contains(mcode) => {
                (ConnectionState::Ready, format!("HTTP {}", mcode))
            }
            Some(Ok((503, _))) => {
                (ConnectionState::NoModel, "HTTP 503 on /v1/models (no model loaded)".into())
            }
            Some(Ok((mcode, _))) if *mcode == 401 || *mcode == 403 => {
                if has_key {
                    (ConnectionState::AuthRejected, format!("HTTP {} on /v1/models", mcode))
                } else {
                    (ConnectionState::NoKey, format!("HTTP {} on /v1/models (API key required)", mcode))
                }
            }
            Some(Ok((mcode, _))) => {
                (ConnectionState::Offline, format!("HTTP {} on /v1/models", mcode))
            }
            Some(Err(e)) => (ConnectionState::Offline, format!("models probe failed: {}", e)),
            None => (
                ConnectionState::Offline,
                format!("HTTP {} on /health (models probe unavailable)", hcode),
            ),
        },
    }
}

fn mask_api_key(key: &str) -> String {
    let k = key.trim();
    if k.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = k.chars().collect();
    if chars.len() <= 4 {
        "••••".to_string()
    } else {
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("••••{}", tail)
    }
}

fn is_loopback_bind_host(host: &str) -> bool {
    let h = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if h == "localhost" {
        return true;
    }
    if let Ok(ip) = h.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Generates a 256-bit (32-byte -> 64 hex chars) cryptographically random token from OS entropy.
fn generate_random_hex_256() -> String {
    let mut bytes = [0u8; 32];
    let mut filled = false;
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            filled = true;
        }
    }
    if !filled {
        let mut seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15)
            ^ ((std::process::id() as u64).wrapping_mul(0xbf58476d1ce4e5b9))
            ^ (&bytes as *const _ as u64);
        for chunk in bytes.chunks_exact_mut(8) {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
    }
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

fn generate_session_token() -> String {
    generate_random_hex_256()
}

fn generate_api_token() -> String {
    format!("tarkh_{}", generate_random_hex_256())
}

/// Returns `Some((token, was_auto_generated))` whenever binding to a non-loopback host.
fn resolve_api_auth_token(bind_host: &str, cli_server_token: &str) -> Option<(String, bool)> {
    if is_loopback_bind_host(bind_host) {
        return None;
    }
    let trimmed = cli_server_token.trim();
    if !trimmed.is_empty() {
        Some((trimmed.to_string(), false))
    } else {
        Some((generate_api_token(), true))
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_bearer_token(auth_header: &str) -> Option<&str> {
    let trimmed = auth_header.trim();
    let (scheme, rest) = trimmed.split_once(char::is_whitespace)?;
    if scheme.eq_ignore_ascii_case("bearer") {
        let tok = rest.trim();
        if !tok.is_empty() {
            return Some(tok);
        }
    }
    None
}

fn check_bearer_match(expected_token: Option<&str>, auth_header: Option<&str>) -> bool {
    let Some(expected) = expected_token else {
        return false;
    };
    let Some(hdr) = auth_header else {
        return false;
    };
    let Some(provided) = extract_bearer_token(hdr) else {
        return false;
    };
    constant_time_eq(expected.as_bytes(), provided.as_bytes())
}

fn check_session_token(expected_session: &str, session_header: Option<&str>) -> bool {
    if expected_session.is_empty() {
        return false;
    }
    let Some(provided) = session_header.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
        return false;
    };
    constant_time_eq(expected_session.as_bytes(), provided.as_bytes())
}

fn parse_host_port(raw_host: &str) -> Option<(String, Option<u16>)> {
    let h = raw_host.trim();
    if h.is_empty() || h.bytes().any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'/' || b == b'@') {
        return None;
    }
    if h.starts_with('[') {
        let (inside, rest) = h.split_once(']')?;
        let bracketed = format!("{}]", inside.to_ascii_lowercase());
        if rest.is_empty() {
            Some((bracketed, None))
        } else if let Some(p_str) = rest.strip_prefix(':') {
            let port = p_str.parse::<u16>().ok()?;
            Some((bracketed, Some(port)))
        } else {
            None
        }
    } else if let Some((name, p_str)) = h.rsplit_once(':') {
        if name.is_empty() || name.contains(':') {
            return None;
        }
        let port = p_str.parse::<u16>().ok()?;
        Some((name.to_ascii_lowercase(), Some(port)))
    } else {
        Some((h.to_ascii_lowercase(), None))
    }
}

fn format_ip_host(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{}]", v6),
    }
}

/// Validates HTTP `Host` header against DNS rebinding attacks.
/// Allows only `127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`, or the explicit
/// configured non-loopback bind host/IP (and socket local interface IP on wildcard non-loopback binds).
fn is_valid_host_header(
    host_hdr: Option<&str>,
    listen_port: u16,
    bind_host: &str,
    local_ip: Option<IpAddr>,
) -> bool {
    let Some(raw) = host_hdr else {
        return false;
    };
    let Some((host, port_opt)) = parse_host_port(raw) else {
        return false;
    };
    let eff_port = port_opt.unwrap_or(80);
    if eff_port != listen_port {
        return false;
    }
    if host == "127.0.0.1" || host == "localhost" || host == "[::1]" {
        return true;
    }
    if !is_loopback_bind_host(bind_host) {
        let bh = bind_host.trim().to_ascii_lowercase();
        let bh_norm = if bh.contains(':') && !bh.starts_with('[') {
            format!("[{}]", bh)
        } else {
            bh
        };
        if !bh_norm.is_empty() && bh_norm != "0.0.0.0" && bh_norm != "[::]" && host == bh_norm {
            return true;
        }
        if let Some(ip) = local_ip {
            if !ip.is_unspecified() && host == format_ip_host(ip).to_ascii_lowercase() {
                return true;
            }
        }
    }
    false
}

/// Validates that an HTTP `Origin` header matches the exact same-origin of `validated_host`.
/// Rejects `"null"`, cross-origin domains, different schemes, and different ports.
fn is_same_origin(origin_hdr: &str, validated_host: &str, listen_port: u16) -> bool {
    let orig = origin_hdr.trim();
    if orig.is_empty() || orig.eq_ignore_ascii_case("null") {
        return false;
    }
    let Some(rest) = orig
        .strip_prefix("http://")
        .or_else(|| orig.strip_prefix("HTTP://"))
    else {
        return false;
    };
    let Some((o_host, o_port_opt)) = parse_host_port(rest) else {
        return false;
    };
    let Some((h_host, h_port_opt)) = parse_host_port(validated_host) else {
        return false;
    };
    let o_port = o_port_opt.unwrap_or(80);
    let h_port = h_port_opt.unwrap_or(80);
    o_host == h_host && o_port == h_port && o_port == listen_port
}

fn is_mutating_method(method: &str) -> bool {
    matches!(method, "POST" | "PUT" | "DELETE" | "PATCH")
}

fn is_valid_sec_fetch_site(hdr: Option<&str>) -> bool {
    match hdr.map(|s| s.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() || v == "same-origin" || v == "none" => true,
        Some(_) => false,
    }
}

/// Validates `quanta_bin`: canonicalized path MUST exist, be a regular file, and its filename
/// MUST start with `quanta_core`, `tarkh`, or `llama-` (rejecting `/bin/sh` or arbitrary binaries).
fn validate_quanta_bin(raw: &str) -> Result<PathBuf, (u16, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err((400, "quanta_bin path is empty".into()));
    }
    let canon = fs::canonicalize(trimmed)
        .map_err(|_| (400, format!("quanta_bin does not exist: {}", trimmed)))?;
    if !canon.is_file() {
        return Err((400, "quanta_bin must be a regular file".into()));
    }
    let fname = canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !(fname.starts_with("quanta_core") || fname.starts_with("tarkh") || fname.starts_with("llama-")) {
        return Err((
            403,
            format!(
                "quanta_bin '{}' is not allowed; binary name must start with quanta_core, tarkh, or llama-",
                fname
            ),
        ));
    }
    Ok(canon)
}

#[derive(Debug, Clone)]
struct UsbWatchdogState {
    status: String,
    attempts: u64,
    reconnects: u64,
    last_attempt_ts: u64,
}

impl UsbWatchdogState {
    fn new() -> Self {
        Self {
            status: "idle".into(),
            attempts: 0,
            reconnects: 0,
            last_attempt_ts: 0,
        }
    }
}

fn tail_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    s[start..].to_string()
}

fn spawn_log_drainer<R: Read + Send + 'static>(reader: R, buf: Arc<Mutex<LogRing>>) {
    thread::spawn(move || {
        let mut br = BufReader::new(reader);
        let mut line = String::new();
        while let Ok(n) = br.read_line(&mut line) {
            if n == 0 {
                break;
            }
            if let Ok(mut guard) = buf.lock() {
                guard.push_line(&line);
            }
            line.clear();
        }
    });
}

#[derive(Debug, Clone, Default)]
struct EngineHealthCache {
    backend_url: String,
    last_probe: Option<Instant>,
    use_full_endpoint: Option<bool>,
    online: bool,
    data: Option<Json>,
}

static PRIVATE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_sibling_tmp_path(target: &Path, suffix: &str) -> PathBuf {
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.{}.{}.{}", fname, std::process::id(), seq, suffix);
    match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Atomically writes sensitive files (`config.json`, `chats.json`) via a sibling temp file
/// with strict `0600` permissions on Unix (immune to umask) and `sync_all` + `rename`.
fn write_private_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            ensure_private_dir(parent)?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("private");
    let seq = PRIVATE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.tmp.{}.{}", file_name, std::process::id(), seq);
    let tmp_path = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };

    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)?;
        // Enforce exact 0600 regardless of process umask
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600))?;
        f
    };

    #[cfg(not(unix))]
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)?;

    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

struct InFlightGuard {
    set: Arc<Mutex<HashSet<String>>>,
    key: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.set.lock() {
            g.remove(&self.key);
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
struct BundleDownloadTask {
    id: String,
    name: String,
    status: String, // "downloading" | "completed" | "error" | "cancelled"
    error: String,
    dest_dir: PathBuf,
    installed_path: String,
    installed_drafter: String,
    current_file: String,
    files_total: usize,
    files_done: usize,
    completed_files_bytes: u64,
    current_part_path: Option<PathBuf>,
    total_bytes: u64,
    started_at_ms: u64,
    updated_at_ms: u64,
}

impl BundleDownloadTask {
    fn live_downloaded_bytes(&self) -> u64 {
        if self.status == "completed" {
            return self.total_bytes.max(self.completed_files_bytes);
        }
        let part_len = self
            .current_part_path
            .as_ref()
            .and_then(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        self.completed_files_bytes.saturating_add(part_len)
    }

    fn to_json(&self) -> Json {
        let dl_bytes = self.live_downloaded_bytes();
        let total = self.total_bytes.max(dl_bytes);
        let pct = if self.status == "completed" {
            100.0
        } else if total > 0 {
            let raw = (dl_bytes as f64 / total as f64) * 100.0;
            let capped = if self.status == "downloading" {
                raw.min(99.9)
            } else {
                raw.min(100.0)
            };
            (capped * 10.0).round() / 10.0
        } else {
            0.0
        };
        Json::obj(vec![
            ("id", Json::Str(self.id.clone())),
            ("name", Json::Str(self.name.clone())),
            ("status", Json::Str(self.status.clone())),
            ("error", Json::Str(self.error.clone())),
            ("dest_dir", Json::Str(self.dest_dir.to_string_lossy().into_owned())),
            ("installed_path", Json::Str(self.installed_path.clone())),
            ("installed_drafter", Json::Str(self.installed_drafter.clone())),
            ("current_file", Json::Str(self.current_file.clone())),
            ("files_total", Json::Num(self.files_total as f64)),
            ("files_done", Json::Num(self.files_done as f64)),
            ("downloaded_bytes", Json::Num(dl_bytes as f64)),
            ("total_bytes", Json::Num(total as f64)),
            ("percent", Json::Num(pct)),
            ("started_at_ms", Json::Num(self.started_at_ms as f64)),
            ("updated_at_ms", Json::Num(self.updated_at_ms as f64)),
        ])
    }
}

#[derive(Default)]
struct BundleDownloadManager {
    tasks: HashMap<String, BundleDownloadTask>,
    active_children: HashMap<String, Arc<Mutex<Option<Child>>>>,
    shutting_down: bool,
}

impl BundleDownloadManager {
    fn new() -> Self {
        Self::default()
    }

    fn kill_all_active(&mut self) {
        self.shutting_down = true;
        let active: Vec<(String, Arc<Mutex<Option<Child>>>)> = self.active_children.drain().collect();
        for (_id, slot) in active {
            if let Ok(mut guard) = slot.lock() {
                if let Some(mut ch) = guard.take() {
                    let _ = ch.kill();
                    let _ = ch.wait();
                }
            }
        }
        let now = now_epoch_ms();
        for task in self.tasks.values_mut() {
            if task.status == "downloading" {
                task.status = "cancelled".into();
                task.error = "Interrupted by server shutdown".into();
                task.updated_at_ms = now;
            }
        }
    }

    fn to_status_json(
        &self,
        filter_id: Option<&str>,
        vision_map: &HashMap<String, (String, String)>,
    ) -> Json {
        let mut active_count = 0usize;
        let mut downloads_map: BTreeMap<String, Json> = BTreeMap::new();
        for (id, task) in &self.tasks {
            if task.status == "downloading" {
                active_count += 1;
            }
            if let Some(f) = filter_id {
                if !f.is_empty() && id != f {
                    continue;
                }
            }
            downloads_map.insert(id.clone(), task.to_json());
        }
        let mut vision_json: BTreeMap<String, Json> = BTreeMap::new();
        for (fname, (st, err)) in vision_map {
            if st == "downloading" {
                active_count += 1;
            }
            vision_json.insert(
                fname.clone(),
                Json::obj(vec![
                    ("status", Json::Str(st.clone())),
                    ("error", Json::Str(err.clone())),
                ]),
            );
        }
        Json::obj(vec![
            ("ok", Json::Bool(true)),
            ("active_count", Json::Num(active_count as f64)),
            ("downloads", Json::Obj(downloads_map)),
            ("vision_downloads", Json::Obj(vision_json)),
        ])
    }
}

impl Drop for BundleDownloadManager {
    fn drop(&mut self) {
        self.kill_all_active();
    }
}

struct ActiveGenGuard {
    counter: Arc<AtomicU64>,
}

impl ActiveGenGuard {
    fn acquire(counter: &Arc<AtomicU64>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self {
            counter: Arc::clone(counter),
        }
    }
}

impl Drop for ActiveGenGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct BenchmarkManager {
    logs_dir: PathBuf,
    running_model: Option<String>,
    last_error: Option<String>,
    last_completed_model: Option<String>,
    active_child: Option<Arc<Mutex<Option<Child>>>>,
    shutting_down: bool,
    records: BTreeMap<String, benchmarks::ModelBenchmarkRecord>,
}

impl BenchmarkManager {
    fn new(logs_dir: PathBuf) -> Self {
        let records = benchmarks::load_all_benchmark_records(&logs_dir);
        Self {
            logs_dir,
            running_model: None,
            last_error: None,
            last_completed_model: None,
            active_child: None,
            shutting_down: false,
            records,
        }
    }

    fn reload_from_disk(&mut self) {
        let disk_records = benchmarks::load_all_benchmark_records(&self.logs_dir);
        for (k, v) in disk_records {
            self.records.insert(k, v);
        }
    }

    fn kill_active(&mut self) {
        self.shutting_down = true;
        if let Some(slot) = self.active_child.take() {
            if let Ok(mut g) = slot.lock() {
                if let Some(mut ch) = g.take() {
                    let _ = ch.kill();
                    let _ = ch.wait();
                }
            }
        }
        self.running_model = None;
    }

    fn to_status_json(&self, auto_bench_after_download: bool) -> Json {
        let mut rec_map: BTreeMap<String, Json> = BTreeMap::new();
        for (k, r) in &self.records {
            rec_map.insert(k.clone(), r.to_json());
        }
        Json::obj(vec![
            ("ok", Json::Bool(true)),
            ("logs_dir", Json::Str(self.logs_dir.to_string_lossy().into_owned())),
            ("logs_dir_display", Json::Str(home_tilde_path(&self.logs_dir))),
            ("auto_bench_after_download", Json::Bool(auto_bench_after_download)),
            (
                "running_model",
                self.running_model
                    .as_ref()
                    .map(|s| Json::Str(s.clone()))
                    .unwrap_or(Json::Null),
            ),
            (
                "last_error",
                self.last_error
                    .as_ref()
                    .map(|s| Json::Str(s.clone()))
                    .unwrap_or(Json::Null),
            ),
            (
                "last_completed_model",
                self.last_completed_model
                    .as_ref()
                    .map(|s| Json::Str(s.clone()))
                    .unwrap_or(Json::Null),
            ),
            ("records", Json::Obj(rec_map)),
        ])
    }
}

impl Drop for BenchmarkManager {
    fn drop(&mut self) {
        self.kill_active();
    }
}

struct AppState {
    cfg: Arc<Mutex<AppConfig>>,
    api_auth_token: Option<String>,
    session_token: String,
    bridge_script: Option<PathBuf>,
    chats_path: PathBuf,
    config_path: PathBuf,
    quanta_proc: Mutex<ManagedChild>,
    bt_proc: Mutex<ManagedChild>,
    telemetry: telemetry::TelemetryMonitor,
    usb_watchdog: Mutex<UsbWatchdogState>,
    engine_health: Mutex<EngineHealthCache>,
    engine_probe_in_flight: AtomicBool,
    vision_downloads_in_flight: Arc<Mutex<HashSet<String>>>,
    vision_download_status: Arc<Mutex<HashMap<String, (String, String)>>>,
    bundle_downloads: Arc<Mutex<BundleDownloadManager>>,
    bench_manager: Arc<Mutex<BenchmarkManager>>,
    update_cache: Mutex<updates::UpdateCheckCache>,
    release_history_cache: Mutex<updates::ReleaseHistoryCache>,
    lan_gateway: lan_gateway::LanGateway,
    active_generations: Arc<AtomicU64>,
    req_count: Arc<AtomicU64>,
    last_ttft_ms: Arc<AtomicU64>,
}

impl AppState {
    fn make_lan_gateway(
        cfg_arc: &Arc<Mutex<AppConfig>>,
        tokens_path: PathBuf,
        initial_port: u16,
        initial_allowlist: String,
        active_generations: &Arc<AtomicU64>,
        req_count: &Arc<AtomicU64>,
        last_ttft_ms: &Arc<AtomicU64>,
    ) -> lan_gateway::LanGateway {
        let cfg_c = Arc::clone(cfg_arc);
        let ttft_c = Arc::clone(last_ttft_ms);
        lan_gateway::LanGateway::new(
            tokens_path,
            initial_port,
            initial_allowlist,
            Arc::new(move || {
                let c = cfg_c.lock().unwrap();
                (c.backend_url.clone(), c.api_key.clone())
            }),
            Arc::clone(active_generations),
            Arc::clone(req_count),
            Arc::new(move |ms| {
                ttft_c.store(ms, Ordering::Relaxed);
            }),
        )
    }

    fn shutdown_children(&self) {
        self.lan_gateway.stop();
        if let Ok(mut qp) = self.quanta_proc.lock() {
            stop_proc(&mut qp);
        }
        if let Ok(mut bt) = self.bt_proc.lock() {
            stop_proc(&mut bt);
        }
        if let Ok(mut bdm) = self.bundle_downloads.lock() {
            bdm.kill_all_active();
        }
        if let Ok(mut bm) = self.bench_manager.lock() {
            bm.kill_active();
        }
    }
    fn config_dir() -> PathBuf {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            PathBuf::from(xdg).join("tarkh-desktop")
        } else if let Ok(home) = env::var("HOME") {
            PathBuf::from(home).join(".config").join("tarkh-desktop")
        } else {
            PathBuf::from(".tarkh-desktop")
        }
    }

    fn default_models_dir() -> String {
        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home).join("models");
            if p.is_dir() {
                return p.to_string_lossy().into_owned();
            }
        }
        String::new()
    }

    fn default_kv_cache_dir() -> PathBuf {
        if let Ok(home) = env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home.trim()).join(".tarkh").join("kv_cache");
            }
        }
        Self::config_dir().join("kv_cache")
    }

    fn effective_kv_cache_dir(configured: &str) -> PathBuf {
        let trimmed = configured.trim();
        if !trimmed.is_empty() {
            PathBuf::from(trimmed)
        } else {
            Self::default_kv_cache_dir()
        }
    }

    fn save_config(&self) {
        let mut cfg = self.cfg.lock().unwrap().clone();
        // SSD KV offload is permanently disabled in Tarkh Desktop v2.0
        cfg.allow_ssd_kv_offload = false;
        let cur_origin = backend_origin_key(&cfg.backend_url);
        if !cur_origin.is_empty() && !cfg.api_key.trim().is_empty() {
            cfg.api_keys_by_origin
                .insert(cur_origin.clone(), cfg.api_key.clone());
        }
        let mut keys_json_map: BTreeMap<String, Json> = BTreeMap::new();
        for (orig, k) in &cfg.api_keys_by_origin {
            let norm_orig = backend_origin_key(orig);
            let kt = k.trim();
            if !norm_orig.is_empty() && !kt.is_empty() {
                keys_json_map.insert(norm_orig, Json::Str(kt.to_string()));
            }
        }
        if let Some(parent) = self.config_path.parent() {
            let _ = ensure_private_dir(parent);
        }
        let j = Json::obj(vec![
            ("mode", Json::Str(cfg.mode)),
            ("backend_url", Json::Str(cfg.backend_url)),
            ("api_key", Json::Str(cfg.api_key)),
            ("api_key_origin", Json::Str(cur_origin)),
            ("api_keys_by_origin", Json::Obj(keys_json_map)),
            ("workspace", Json::Str(cfg.workspace.to_string_lossy().into_owned())),
            ("quanta_bin", Json::Str(cfg.quanta_bin)),
            ("quanta_model", Json::Str(cfg.quanta_model)),
            ("quanta_drafter", Json::Str(cfg.quanta_drafter)),
            ("quanta_threads", Json::Num(cfg.quanta_threads as f64)),
            ("quanta_ctx", Json::Num(cfg.quanta_ctx as f64)),
            ("power_mode", Json::Str(cfg.power_mode)),
            ("cpu_cap_pct", Json::Num(cfg.cpu_cap_pct as f64)),
            ("ram_reserve_mib", Json::Num(cfg.ram_reserve_mib as f64)),
            ("kv_k8v4", Json::Bool(cfg.kv_k8v4)),
            ("allow_ssd_kv_offload", Json::Bool(false)),
            ("kv_spill_dir", Json::Str(cfg.kv_spill_dir)),
            ("kv_cache_dir", Json::Str(cfg.kv_cache_dir)),
            ("codec", Json::Str(cfg.codec)),
            ("models_dir", Json::Str(cfg.models_dir)),
            ("usb_auto_reconnect", Json::Bool(cfg.usb_auto_reconnect)),
            ("usb_phone_port", Json::Num(cfg.usb_phone_port as f64)),
            ("bt_target", Json::Str(cfg.bt_target)),
            ("searxng_url", Json::Str(cfg.searxng_url)),
            ("auto_compact", Json::Bool(cfg.auto_compact)),
            (
                "auto_bench_after_download",
                Json::Bool(cfg.auto_bench_after_download),
            ),
            ("live_console_stats", Json::Bool(cfg.live_console_stats)),
            ("lan_port", Json::Num(cfg.lan_port as f64)),
            ("lan_allowlist", Json::Str(cfg.lan_allowlist)),
        ]);
        let _ = write_private_file(&self.config_path, j.encode().as_bytes());
    }

    fn load_saved_config(mut cfg: AppConfig, path: &Path, explicit_backend: bool, explicit_ws: bool) -> AppConfig {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(j) = json::parse(&raw) {
                if let Some(Json::Obj(map)) = j.get("api_keys_by_origin") {
                    for (orig, val) in map {
                        if let Some(k) = val.as_str() {
                            let norm_orig = backend_origin_key(orig);
                            let kt = k.trim();
                            if !norm_orig.is_empty() && !kt.is_empty() {
                                cfg.api_keys_by_origin.insert(norm_orig, kt.to_string());
                            }
                        }
                    }
                }
                if !explicit_backend {
                    if let Some(m) = j.get("mode").and_then(|x| x.as_str()) {
                        cfg.mode = m.to_string();
                    }
                    if let Some(u) = j.get("backend_url").and_then(|x| x.as_str()) {
                        cfg.backend_url = u.trim().trim_end_matches('/').to_string();
                    }
                    let loaded_origin = backend_origin_key(&cfg.backend_url);
                    let saved_key_origin = j
                        .get("api_key_origin")
                        .and_then(|x| x.as_str())
                        .map(backend_origin_key)
                        .filter(|s| !s.is_empty());
                    if let Some(k) = j.get("api_key").and_then(|x| x.as_str()) {
                        let origin_mismatch = saved_key_origin
                            .as_deref()
                            .map(|orig| !loaded_origin.is_empty() && orig != loaded_origin)
                            .unwrap_or(false);
                        if origin_mismatch {
                            // Never reuse an api_key belonging to a different host!
                            cfg.api_key = cfg
                                .api_keys_by_origin
                                .get(&loaded_origin)
                                .cloned()
                                .unwrap_or_default();
                        } else {
                            cfg.api_key = k.trim().to_string();
                            if !loaded_origin.is_empty() && !cfg.api_key.is_empty() {
                                cfg.api_keys_by_origin
                                    .entry(loaded_origin)
                                    .or_insert_with(|| cfg.api_key.clone());
                            }
                        }
                    } else if !loaded_origin.is_empty() {
                        cfg.api_key = cfg
                            .api_keys_by_origin
                            .get(&loaded_origin)
                            .cloned()
                            .unwrap_or_default();
                    }
                } else {
                    // Explicit --backend passed on CLI: never carry over a saved key from a different host
                    let cli_origin = backend_origin_key(&cfg.backend_url);
                    if !cli_origin.is_empty() && !cfg.api_key.trim().is_empty() {
                        cfg.api_keys_by_origin
                            .insert(cli_origin, cfg.api_key.trim().to_string());
                    }
                }
                if !explicit_ws {
                    if let Some(w) = j.get("workspace").and_then(|x| x.as_str()) {
                        let p = PathBuf::from(w);
                        if p.is_dir() {
                            cfg.workspace = p;
                        }
                    }
                }
                if let Some(b) = j.get("quanta_bin").and_then(|x| x.as_str()) {
                    let bt = b.trim();
                    if !bt.is_empty() {
                        if let Ok(canon) = validate_quanta_bin(bt) {
                            cfg.quanta_bin = canon.to_string_lossy().into_owned();
                        }
                    }
                }
                if let Some(m) = j.get("quanta_model").and_then(|x| x.as_str()) {
                    cfg.quanta_model = m.to_string();
                }
                if let Some(d) = j.get("quanta_drafter").and_then(|x| x.as_str()) {
                    cfg.quanta_drafter = d.to_string();
                }
                if let Some(t) = j.get("quanta_threads").and_then(|x| x.as_u64()) {
                    cfg.quanta_threads = t.clamp(1, 128) as u32;
                }
                if let Some(c) = j.get("quanta_ctx").and_then(|x| x.as_u64()) {
                    cfg.quanta_ctx = c.clamp(1024, 262144) as u32;
                }
                if let Some(pm) = j.get("power_mode").and_then(|x| x.as_str()) {
                    cfg.power_mode = AppConfig::normalize_power_mode(pm);
                }
                if let Some(cap) = j.get("cpu_cap_pct").and_then(|x| x.as_u64()) {
                    cfg.cpu_cap_pct = cap.clamp(30, 100) as u32;
                }
                if let Some(r) = j.get("ram_reserve_mib").and_then(|x| x.as_u64()) {
                    cfg.ram_reserve_mib = r.min(262144) as u32;
                }
                if let Some(kv) = j.get("kv_k8v4").and_then(|x| x.as_bool()) {
                    cfg.kv_k8v4 = kv;
                }
                if let Some(sd) = j.get("kv_spill_dir").and_then(|x| x.as_str()) {
                    cfg.kv_spill_dir = sd.trim().to_string();
                }
                if let Some(kd) = j.get("kv_cache_dir").and_then(|x| x.as_str()) {
                    cfg.kv_cache_dir = kd.trim().to_string();
                }
                if let Some(codec) = j.get("codec").and_then(|x| x.as_str()) {
                    if !codec.trim().is_empty() {
                        cfg.codec = codec.trim().to_string();
                    }
                }
                if let Some(md) = j.get("models_dir").and_then(|x| x.as_str()) {
                    cfg.models_dir = md.to_string();
                }
                if let Some(ar) = j.get("usb_auto_reconnect").and_then(|x| x.as_bool()) {
                    cfg.usb_auto_reconnect = ar;
                }
                if let Some(pp) = j.get("usb_phone_port").and_then(|x| x.as_u64()) {
                    if (1..=65535).contains(&pp) {
                        cfg.usb_phone_port = pp as u16;
                    }
                }
                if let Some(bt) = j.get("bt_target").and_then(|x| x.as_str()) {
                    cfg.bt_target = bt.to_string();
                }
                if let Some(sx) = j.get("searxng_url").and_then(|x| x.as_str()) {
                    let sxt = sx.trim();
                    if sxt.is_empty() {
                        cfg.searxng_url.clear();
                    } else if let Ok(valid_sx) = web_search::validate_searxng_url(sxt) {
                        cfg.searxng_url = valid_sx;
                    }
                }
                if let Some(ac) = j.get("auto_compact").and_then(|x| x.as_bool()) {
                    cfg.auto_compact = ac;
                }
                if let Some(ab) = j.get("auto_bench_after_download").and_then(|x| x.as_bool()) {
                    cfg.auto_bench_after_download = ab;
                }
                if let Some(lc) = j.get("live_console_stats").and_then(|x| x.as_bool()) {
                    cfg.live_console_stats = lc;
                }
                if let Some(lp) = j.get("lan_port").and_then(|x| x.as_u64()) {
                    if lan_gateway::is_valid_port(lp as u16) {
                        cfg.lan_port = lp as u16;
                    }
                }
                if let Some(la) = j.get("lan_allowlist").and_then(|x| x.as_str()) {
                    let parsed = lan_gateway::LanIpAllowlist::parse(la);
                    if parsed.is_valid() {
                        cfg.lan_allowlist = parsed.raw;
                    }
                }
            }
        }
        // ALWAYS force SSD/storage KV offload off even when loading legacy config.json
        cfg.allow_ssd_kv_offload = false;
        cfg
    }
}

fn safe_resolve(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let clean_rel = rel.trim().trim_start_matches('/');
    let mut joined = root.to_path_buf();
    for comp in Path::new(clean_rel).components() {
        match comp {
            Component::Normal(p) => joined.push(p),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err("path traversal denied".into());
            }
        }
    }
    let canon_root = fs::canonicalize(root).map_err(|e| e.to_string())?;
    let check_target = if joined.exists() {
        fs::canonicalize(&joined).map_err(|e| e.to_string())?
    } else {
        let parent = joined.parent().ok_or("invalid path")?;
        let canon_parent = fs::canonicalize(parent).map_err(|e| e.to_string())?;
        canon_parent.join(joined.file_name().ok_or("invalid filename")?)
    };
    if !check_target.starts_with(&canon_root) {
        return Err("path escapes workspace root".into());
    }
    Ok(check_target)
}

fn should_skip_dir(name: &str) -> bool {
    if name.starts_with("build-") || name.starts_with("cmake-build-") {
        return true;
    }
    matches!(
        name,
        ".git"
            | "node_modules"
            | "target"
            | "build"
            | "out"
            | ".cache"
            | ".dart_tool"
            | ".gradle"
            | "__pycache__"
            | ".venv"
            | "venv"
            | ".idea"
            | ".vscode"
            | "dist"
            | ".next"
            | "Pods"
            | "DerivedData"
    )
}

fn is_probably_text_ext(path: &Path) -> bool {
    match path.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some(
            "rs" | "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "cu" | "cuh" | "py" | "dart" | "kt" | "kts"
            | "java" | "js" | "jsx" | "ts" | "tsx" | "go" | "sh" | "bash" | "zsh" | "md" | "txt" | "json"
            | "yaml" | "yml" | "toml" | "xml" | "html" | "htm" | "css" | "scss" | "sql" | "cmake" | "svg"
            | "ini" | "cfg" | "conf" | "env" | "gitignore" | "dockerfile" | "makefile",
        ) => true,
        None => matches!(
            path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "Makefile" | "Dockerfile" | "CMakeLists.txt" | "LICENSE" | "README"
        ),
        _ => false,
    }
}

fn collect_tree(root: &Path, dir: &Path, filter: &str, out: &mut Vec<Json>, max_files: usize) {
    if out.len() >= max_files {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut items: Vec<_> = entries.flatten().collect();
    items.sort_by_key(|e| (!e.path().is_dir(), e.file_name().to_string_lossy().to_ascii_lowercase()));

    for entry in items {
        if out.len() >= max_files {
            break;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if should_skip_dir(&name) || (name.starts_with('.') && name != ".github") {
                continue;
            }
            collect_tree(root, &path, filter, out, max_files);
        } else if path.is_file() {
            if !is_probably_text_ext(&path) {
                continue;
            }
            let Ok(rel) = path.strip_prefix(root) else { continue };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if !filter.is_empty() && !rel_str.to_ascii_lowercase().contains(filter) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            if size > 2 * 1024 * 1024 {
                continue;
            }
            out.push(Json::obj(vec![
                ("path", Json::Str(rel_str)),
                ("name", Json::Str(name)),
                ("size", Json::Num(size as f64)),
            ]));
        }
    }
}

fn detect_lang(path: &str) -> &'static str {
    match Path::new(path).extension().and_then(|s| s.to_str()).unwrap_or("") {
        "rs" => "rust",
        "c" | "h" | "cc" | "cpp" | "hpp" | "cu" | "cuh" => "cpp",
        "py" => "python",
        "dart" => "dart",
        "kt" | "kts" => "kotlin",
        "js" | "jsx" | "ts" | "tsx" => "javascript",
        "json" => "json",
        "md" => "markdown",
        "sh" | "bash" => "bash",
        "html" | "htm" => "html",
        "svg" => "svg",
        "xml" => "xml",
        "css" => "css",
        "yaml" | "yml" | "toml" => "yaml",
        _ => "text",
    }
}

/// Resolves `tarkh-bridge.py` ONLY from an explicit `--bridge-script` CLI flag or
/// trusted installation directories relative to the `tarkh-desktop` executable (or system install).
/// NEVER searches or executes scripts inside arbitrary user workspaces (`cfg.workspace`) or CWD.
fn find_trusted_bridge_script_from(
    explicit_cli_path: Option<&Path>,
    exe_path: Option<&Path>,
    workspace: &Path,
) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(cli) = explicit_cli_path {
        if !cli.as_os_str().is_empty() {
            candidates.push(cli.to_path_buf());
        }
    }
    if let Some(exe) = exe_path {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tarkh-bridge.py"));
            candidates.push(dir.join("tarkh-bridge"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("bin/tarkh-bridge.py"));
                candidates.push(parent.join("share/tarkh/tarkh-bridge.py"));
            }
        }
    }
    candidates.push(PathBuf::from("/usr/local/bin/tarkh-bridge.py"));
    candidates.push(PathBuf::from("/usr/local/bin/tarkh-bridge"));
    candidates.push(PathBuf::from("/usr/local/share/tarkh/tarkh-bridge.py"));

    let canon_ws = fs::canonicalize(workspace).ok();
    let canon_explicit = explicit_cli_path.and_then(|p| fs::canonicalize(p).ok());
    for cand in candidates {
        if !cand.is_file() {
            continue;
        }
        let Ok(canon) = fs::canonicalize(&cand) else {
            continue;
        };
        let is_explicit = canon_explicit.as_ref().map(|p| p == &canon).unwrap_or(false);
        if !is_explicit {
            if let Some(ref ws) = canon_ws {
                if canon.starts_with(ws) {
                    continue;
                }
            }
        }
        return Some(canon);
    }
    None
}

fn find_bridge_script(explicit_cli_path: Option<&Path>, workspace: &Path) -> Option<PathBuf> {
    let exe = env::current_exe().ok();
    find_trusted_bridge_script_from(explicit_cli_path, exe.as_deref(), workspace)
}

fn is_headless_linux() -> bool {
    #[cfg(target_os = "linux")]
    {
        env::var_os("DISPLAY").is_none() && env::var_os("WAYLAND_DISPLAY").is_none()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn parse_cpu_id_list(raw: &str) -> HashSet<u32> {
    let mut ids = HashSet::new();
    for part in raw.trim().split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = tok.split_once('-') {
            if let (Ok(start), Ok(end)) = (start_s.trim().parse::<u32>(), end_s.trim().parse::<u32>()) {
                if start <= end && (end - start) <= 4096 {
                    for id in start..=end {
                        ids.insert(id);
                    }
                }
            }
        } else if let Ok(id) = tok.parse::<u32>() {
            ids.insert(id);
        }
    }
    ids
}

/// Counts unique physical CPU cores from a Linux sysfs directory (`/sys/devices/system/cpu`),
/// respecting `online` CPU lists and deduplicating SMT/Hyper-Threading siblings via
/// `(physical_package_id, die_id, core_id)`.
fn detect_physical_cores_from_sysfs(sysfs_cpu_dir: &Path) -> Option<usize> {
    let online_set: Option<HashSet<u32>> = fs::read_to_string(sysfs_cpu_dir.join("online"))
        .ok()
        .map(|raw| parse_cpu_id_list(&raw))
        .filter(|set| !set.is_empty());

    let entries = fs::read_dir(sysfs_cpu_dir).ok()?;
    let mut unique_cores: HashSet<(i64, i64, u32)> = HashSet::new();

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(cpu_id) = rest.parse::<u32>() else {
            continue;
        };
        if let Some(ref online) = online_set {
            if !online.contains(&cpu_id) {
                continue;
            }
        }
        let cpu_path = entry.path();
        if let Ok(cpu_online) = fs::read_to_string(cpu_path.join("online")) {
            if cpu_online.trim() == "0" {
                continue;
            }
        }
        let topo = cpu_path.join("topology");
        let Ok(core_raw) = fs::read_to_string(topo.join("core_id")) else {
            continue;
        };
        let Ok(core_id) = core_raw.trim().parse::<u32>() else {
            continue;
        };
        let pkg_id = fs::read_to_string(topo.join("physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        let die_id = fs::read_to_string(topo.join("die_id"))
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        unique_cores.insert((pkg_id, die_id, core_id));
    }

    if unique_cores.is_empty() {
        None
    } else {
        Some(unique_cores.len())
    }
}

fn detect_physical_cpu_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        detect_physical_cores_from_sysfs(Path::new("/sys/devices/system/cpu"))
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn default_quanta_threads() -> u32 {
    let cores = detect_physical_cpu_cores()
        .or_else(|| thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(4);
    cores.clamp(1, 16) as u32
}

fn is_proc_alive(mc: &mut ManagedChild) -> bool {
    if let Some(ch) = mc.child.as_mut() {
        match ch.try_wait() {
            Ok(None) => true,
            _ => {
                mc.child = None;
                mc.has_mmproj = false;
                mc.active_spec_mode = None;
                mc.spec_auto = false;
                false
            }
        }
    } else {
        false
    }
}

fn proc_pid_if_alive(mc: &mut ManagedChild) -> Option<u32> {
    if is_proc_alive(mc) {
        mc.child.as_ref().map(|c| c.id())
    } else {
        None
    }
}

fn stop_proc(mc: &mut ManagedChild) {
    mc.has_mmproj = false;
    mc.active_spec_mode = None;
    mc.spec_auto = false;
    if let Some(mut ch) = mc.child.take() {
        let _ = ch.kill();
        let _ = ch.wait();
    }
}

const THERMAL_THROTTLE_C: f64 = telemetry::THERMAL_THROTTLE_C;

/// Platform-aware thermal warning/critical/throttle thresholds in Celsius:
/// - Local x86/x86_64 desktop or laptop (Intel/AMD TJmax = 100 C): warn 92 C, crit 97 C, throttle 95 C
/// - USB-C/BT tethered phone or ARM64 SBC/mobile (Raspberry Pi 5 / Android): warn 75 C, crit 85 C, throttle 80 C
fn resolve_thermal_thresholds(
    host_is_x86: bool,
    mode: &str,
    engine_isa: &str,
    thermal_status: Option<f64>,
) -> (f64, f64, f64) {
    let isa_low = engine_isa.to_ascii_lowercase();
    let engine_is_arm = isa_low.contains("arm")
        || isa_low.contains("neon")
        || isa_low.contains("dotprod")
        || isa_low.contains("i8mm");
    let is_mobile_or_arm =
        mode == "usb" || mode == "bt" || thermal_status.is_some() || engine_is_arm;
    if host_is_x86 && !is_mobile_or_arm {
        (95.0, 99.0, THERMAL_THROTTLE_C.max(97.0))
    } else {
        (75.0, 85.0, 80.0)
    }
}

fn infer_spec_mode_from_drafter_path(path: &str) -> Option<&'static str> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }
    match models::drafter_flag_for_path(trimmed) {
        "--eagle3" => Some("EAGLE-3"),
        "--dflash2" => Some("DFlash-2"),
        "--dspark" => Some("DSpark-Q4"),
        "--selfspec-lora" => Some("SelfSpec"),
        _ => {
            let low = trimmed.to_ascii_lowercase();
            if low.contains("eagle3") {
                Some("EAGLE-3")
            } else if low.contains("dflash2") || low.contains("df2") {
                Some("DFlash-2")
            } else if low.contains("dspark") || low.ends_with(".dspk") {
                Some("DSpark-Q4")
            } else {
                Some("MTP")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct CalibrateResult {
    best_threads: u32,
    physical_cores: u32,
    recommend_power_mode: String,
    cpu_cap_pct: u32,
    peak_cpu_gbs: f64,
    isa: String,
    gpu_name: String,
    soc_name: String,
    recommend_ctx: Option<u32>,
    recommend_spec: String,
    recommend_compute_mode: String,
    recommend_model_tier: String,
    recommend_primary_model: String,
    recommend_fast_model: String,
    doctor_verdict: String,
    mem_total_mib: u64,
    mem_avail_mib: u64,
    gpu_vulkan: bool,
    gpu_uma: bool,
}

fn parse_calibrate_json(raw: &str) -> Result<CalibrateResult, String> {
    let start = raw
        .find('{')
        .ok_or_else(|| "quanta_core --calibrate-json returned no JSON object".to_string())?;
    let end = raw
        .rfind('}')
        .ok_or_else(|| "quanta_core --calibrate-json returned truncated JSON".to_string())?;
    if end < start {
        return Err("quanta_core --calibrate-json returned malformed JSON".to_string());
    }
    let j = json::parse(&raw[start..=end])
        .map_err(|e| format!("failed parsing calibrate JSON: {}", e))?;
    let fast_cpus = j
        .get("fast_cpus")
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as u32;
    let physical_cores = j
        .get("physical_cores")
        .and_then(|x| x.as_u64())
        .map(|v| v as u32)
        .filter(|&v| v > 0)
        .or_else(|| if fast_cpus > 0 { Some(fast_cpus) } else { None })
        .unwrap_or_else(|| default_quanta_threads());
    let best_threads = j
        .get("best_threads")
        .and_then(|x| x.as_u64())
        .map(|v| (v as u32).clamp(1, 128))
        .unwrap_or(physical_cores.clamp(1, 128));
    let raw_pm = j
        .get("recommend_power_mode")
        .and_then(|x| x.as_str())
        .unwrap_or("sweetspot")
        .trim()
        .to_ascii_lowercase();
    let recommend_power_mode = match raw_pm.as_str() {
        "eco" | "low" | "cool" => "eco".to_string(),
        "max" | "turbo" | "high" => "max".to_string(),
        _ => "sweetspot".to_string(),
    };
    let cpu_cap_pct = match recommend_power_mode.as_str() {
        "eco" => 50,
        "sweetspot" => 85,
        _ => 100,
    };
    let peak_cpu_gbs = j
        .get("peak_cpu_gbs")
        .and_then(|x| x.as_f64())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(round2_f64)
        .unwrap_or(0.0);
    let isa = j
        .get("isa")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let gpu_name = j
        .get("gpu_name")
        .and_then(|x| x.as_str())
        .unwrap_or("none")
        .to_string();
    let soc_name = j
        .get("soc_name")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let recommend_ctx = j
        .get("recommend_ctx")
        .and_then(|x| x.as_u64())
        .map(|v| (v as u32).clamp(1024, 262144));
    let recommend_spec = j
        .get("recommend_spec")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("auto")
        .to_string();
    let gpu_vulkan = j.get("gpu_vulkan").and_then(|x| x.as_bool()).unwrap_or(false);
    let gpu_uma = j.get("gpu_uma").and_then(|x| x.as_bool()).unwrap_or(false);
    let mem_total_mib = j.get("mem_total_mib").and_then(|x| x.as_u64()).unwrap_or(0);
    let mem_avail_mib = j.get("mem_avail_mib").and_then(|x| x.as_u64()).unwrap_or(0);
    let recommend_gpu_prefill = j.get("recommend_gpu_prefill").and_then(|x| x.as_bool()).unwrap_or(false);
    let recommend_compute_mode = j
        .get("recommend_compute_mode")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| if recommend_gpu_prefill { "hybrid".to_string() } else { "cpu".to_string() });
    let (def_tier, def_primary, def_fast) = if mem_total_mib >= 20000 && mem_avail_mib >= 14500 {
        ("XL", "Qwen4-35B-A3B-Tarkh-v2-XL.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh")
    } else if mem_total_mib >= 14500 && mem_avail_mib >= 10500 {
        ("L", "Qwen4-35B-A3B-Tarkh-v2-L.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh")
    } else if mem_total_mib >= 10000 {
        ("M", "Qwen4-35B-A3B-Tarkh-v2-M.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh")
    } else if mem_total_mib >= 7000 {
        ("S", "MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh", "Inkling-2-Mini-Tarkh-v2-S.tarkh")
    } else {
        ("Compact", "Inkling-2-Mini-Tarkh-v2-S.tarkh", "Inkling-2-Mini-Tarkh-v2-S.tarkh")
    };
    let recommend_model_tier = j
        .get("recommend_model_tier")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(def_tier)
        .to_string();
    let recommend_primary_model = j
        .get("recommend_primary_model")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(def_primary)
        .to_string();
    let recommend_fast_model = j
        .get("recommend_fast_model")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(def_fast)
        .to_string();
    let doctor_verdict = j
        .get("doctor_verdict")
        .and_then(|x| x.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!(
            "{} · {}T · {:.1} GB/s · Tier {} ({})",
            if recommend_compute_mode == "hybrid" { "Hybrid Vulkan + CPU" } else { "Pure CPU" },
            best_threads, peak_cpu_gbs, recommend_model_tier, recommend_primary_model
        ));
    Ok(CalibrateResult {
        best_threads,
        physical_cores,
        recommend_power_mode,
        cpu_cap_pct,
        peak_cpu_gbs,
        isa,
        gpu_name,
        soc_name,
        recommend_ctx,
        recommend_spec,
        recommend_compute_mode,
        recommend_model_tier,
        recommend_primary_model,
        recommend_fast_model,
        doctor_verdict,
        mem_total_mib,
        mem_avail_mib,
        gpu_vulkan,
        gpu_uma,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdbDevicePresence {
    Attached,
    Unauthorized,
    None,
}

fn parse_adb_devices_presence(stdout: &str) -> AdbDevicePresence {
    let mut saw_unauth = false;
    for line in stdout.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 2 {
            continue;
        }
        let serial = cols[0];
        let state = cols[1];
        // `adb -d` targets physical USB devices only (ignore emulators)
        if serial.starts_with("emulator-") {
            continue;
        }
        if state == "device" {
            return AdbDevicePresence::Attached;
        }
        if state == "unauthorized" {
            saw_unauth = true;
        }
    }
    if saw_unauth {
        AdbDevicePresence::Unauthorized
    } else {
        AdbDevicePresence::None
    }
}

fn next_usb_backoff_secs(current_secs: u64) -> u64 {
    match current_secs {
        0..=5 => 10,
        6..=10 => 20,
        _ => 30,
    }
}

fn usb_phone_port_candidates(configured: u16) -> Vec<u16> {
    let primary = if configured == 0 { 8080 } else { configured };
    let mut out = vec![primary];
    if primary == 8080 {
        out.push(8081);
    } else if primary == 8081 {
        out.push(8080);
    }
    out
}

fn backend_health_reachable(backend_url: &str, api_key: &str, timeout_ms: u64) -> bool {
    matches!(
        http::probe_get(backend_url, api_key, "/health", timeout_ms),
        Ok((code, _)) if (200..400).contains(&code) || code == 401 || code == 403 || code == 503
    )
}

/// Runs a subprocess with a strict timeout, killing it if it exceeds `timeout`.
fn run_cmd_with_timeout(
    bin: &str,
    args: &[&str],
    timeout: Duration,
) -> Result<(bool, String, String, bool), String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;

    let out_h = child.stdout.take().map(|p| spawn_capped_reader(p, 64 * 1024));
    let err_h = child.stderr.take().map(|p| spawn_capped_reader(p, 64 * 1024));

    let t0 = Instant::now();
    let mut timed_out = false;
    let ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if t0.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };

    let (out_bytes, _) = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let (err_bytes, _) = err_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Ok((
        ok && !timed_out,
        String::from_utf8_lossy(&out_bytes).into_owned(),
        String::from_utf8_lossy(&err_bytes).into_owned(),
        timed_out,
    ))
}

struct AdbForwardOutcome {
    forwarded: bool,
    health_ok: bool,
    phone_port: u16,
    status_note: String,
}

fn try_adb_forward_with_fallback(
    adb_bin: &str,
    local_port: u16,
    preferred_phone_port: u16,
    api_key: &str,
) -> Result<AdbForwardOutcome, String> {
    // 1. Check `adb devices` with short timeout BEFORE invoking `adb -d forward`
    let (dev_ok, dev_out, dev_err, dev_to) =
        run_cmd_with_timeout(adb_bin, &["devices"], Duration::from_secs(3))?;
    if dev_to {
        return Err("adb devices timed out".into());
    }
    if !dev_ok {
        let msg = if !dev_err.trim().is_empty() {
            dev_err.trim().to_string()
        } else {
            dev_out.trim().to_string()
        };
        return Err(if msg.is_empty() { "adb devices failed".into() } else { msg });
    }
    match parse_adb_devices_presence(&dev_out) {
        AdbDevicePresence::None => return Err("no devices/emulators found".into()),
        AdbDevicePresence::Unauthorized => return Err("device unauthorized".into()),
        AdbDevicePresence::Attached => {}
    }

    let local_spec = format!("tcp:{}", local_port);
    let local_url = format!("http://127.0.0.1:{}", local_port);
    let candidates = usb_phone_port_candidates(preferred_phone_port);
    let mut last_err = String::new();
    let mut any_forwarded = false;
    let mut first_forwarded_port = candidates[0];

    for &phone_port in &candidates {
        let phone_spec = format!("tcp:{}", phone_port);
        match run_cmd_with_timeout(
            adb_bin,
            &["-d", "forward", &local_spec, &phone_spec],
            Duration::from_secs(3),
        ) {
            Ok((true, _, _, false)) => {
                if !any_forwarded {
                    any_forwarded = true;
                    first_forwarded_port = phone_port;
                }
                if backend_health_reachable(&local_url, api_key, 700) {
                    return Ok(AdbForwardOutcome {
                        forwarded: true,
                        health_ok: true,
                        phone_port,
                        status_note: format!("connected (tcp:{} -> tcp:{})", local_port, phone_port),
                    });
                }
            }
            Ok((_, out, err, timed_out)) => {
                last_err = if timed_out {
                    "adb forward timed out".into()
                } else if !err.trim().is_empty() {
                    err.trim().to_string()
                } else {
                    out.trim().to_string()
                };
            }
            Err(e) => {
                return Err(e);
            }
        }
    }

    if any_forwarded {
        // Restore preferred port forward if neither responded to /health
        if first_forwarded_port != *candidates.last().unwrap_or(&first_forwarded_port) {
            let _ = run_cmd_with_timeout(
                adb_bin,
                &["-d", "forward", &local_spec, &format!("tcp:{}", first_forwarded_port)],
                Duration::from_secs(2),
            );
        }
        Ok(AdbForwardOutcome {
            forwarded: true,
            health_ok: false,
            phone_port: first_forwarded_port,
            status_note: "forwarded (phone server not responding)".into(),
        })
    } else {
        Err(if last_err.is_empty() {
            "adb forward failed".into()
        } else {
            last_err
        })
    }
}

fn spawn_usb_watchdog(state: Arc<AppState>) {
    thread::spawn(move || {
        let adb_bin = find_adb();
        let mut backoff_secs: u64 = 5;
        let mut next_tick = Instant::now() + Duration::from_secs(backoff_secs);
        loop {
            if signal_guard::shutdown_requested() {
                break;
            }
            thread::sleep(Duration::from_secs(1));
            if signal_guard::shutdown_requested() {
                break;
            }
            let cfg = state.cfg.lock().unwrap().clone();
            if cfg.mode != "usb" || !cfg.usb_auto_reconnect {
                if let Ok(mut w) = state.usb_watchdog.lock() {
                    w.status = if !cfg.usb_auto_reconnect { "disabled".into() } else { "idle".into() };
                }
                backoff_secs = 5;
                next_tick = Instant::now() + Duration::from_secs(5);
                continue;
            }
            if Instant::now() < next_tick {
                continue;
            }
            if backend_health_reachable(&cfg.backend_url, &cfg.api_key, 500) {
                if let Ok(mut w) = state.usb_watchdog.lock() {
                    w.status = "connected".into();
                }
                backoff_secs = 5;
                next_tick = Instant::now() + Duration::from_secs(backoff_secs);
                continue;
            }

            let local_port = http::parse_http_url(&cfg.backend_url)
                .map(|u| u.port)
                .unwrap_or(8080);
            let now_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);

            match try_adb_forward_with_fallback(&adb_bin, local_port, cfg.usb_phone_port, &cfg.api_key) {
                Ok(outcome) => {
                    if outcome.health_ok {
                        backoff_secs = 5;
                        if let Ok(mut w) = state.usb_watchdog.lock() {
                            w.attempts += 1;
                            w.reconnects += 1;
                            w.last_attempt_ts = now_ts;
                            w.status = outcome.status_note;
                        }
                    } else {
                        // Phone attached & forwarded, but Tarkh server is not running on phone;
                        // do NOT increment reconnects, and reset backoff gently to 10s -> 20s -> 30s.
                        backoff_secs = next_usb_backoff_secs(backoff_secs);
                        if let Ok(mut w) = state.usb_watchdog.lock() {
                            w.attempts += 1;
                            w.last_attempt_ts = now_ts;
                            w.status = "phone-server-stopped".into();
                        }
                    }
                }
                Err(err) => {
                    let low = err.to_ascii_lowercase();
                    backoff_secs = next_usb_backoff_secs(backoff_secs);
                    if let Ok(mut w) = state.usb_watchdog.lock() {
                        w.last_attempt_ts = now_ts;
                        if low.contains("no devices") || low.contains("not found") && !low.contains("adb") {
                            // Do not spam attempts counter when no phone is connected
                            w.status = "waiting-usb".into();
                        } else if low.contains("unauthorized") {
                            w.status = "usb-unauthorized".into();
                        } else if low.contains("no such file") || low.contains("enoent") || low.contains("adb not found") {
                            w.status = "adb-missing".into();
                        } else {
                            w.attempts += 1;
                            w.status = tail_utf8(&err, 80);
                        }
                    }
                }
            }
            next_tick = Instant::now() + Duration::from_secs(backoff_secs);
        }
    });
}

#[derive(Debug, Clone)]
struct LanPeer {
    name: String,
    host: String,
    port: u16,
    model: String,
    web_url: String,
    api_url: String,
    backend_url: String,
}

impl LanPeer {
    fn to_json(&self) -> Json {
        Json::obj(vec![
            ("name", Json::Str(self.name.clone())),
            ("host", Json::Str(self.host.clone())),
            ("port", Json::Num(self.port as f64)),
            ("model", Json::Str(self.model.clone())),
            ("web_url", Json::Str(self.web_url.clone())),
            ("api_url", Json::Str(self.api_url.clone())),
            ("backend_url", Json::Str(self.backend_url.clone())),
        ])
    }
}

fn encode_dns_name(name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for label in name.trim_matches('.').split('.') {
        if label.is_empty() || label.len() > 63 {
            continue;
        }
        out.push(label.len() as u8);
        out.extend_from_slice(label.as_bytes());
    }
    out.push(0);
    out
}

fn decode_dns_name(pkt: &[u8], start: usize) -> (String, usize) {
    let mut labels: Vec<String> = Vec::new();
    let mut off = start;
    let mut jumped = false;
    let mut next_off = start;
    let mut hops = 0usize;
    while off < pkt.len() && hops < 32 {
        hops += 1;
        let len = pkt[off];
        if len == 0 {
            if !jumped {
                next_off = off + 1;
            }
            break;
        }
        if (len & 0xC0) == 0xC0 {
            if off + 1 >= pkt.len() {
                break;
            }
            let ptr = (((len & 0x3F) as usize) << 8) | (pkt[off + 1] as usize);
            if !jumped {
                next_off = off + 2;
                jumped = true;
            }
            off = ptr;
            continue;
        }
        let end = off + 1 + (len as usize);
        if end > pkt.len() {
            break;
        }
        labels.push(String::from_utf8_lossy(&pkt[off + 1..end]).into_owned());
        off = end;
        if !jumped {
            next_off = off;
        }
    }
    (labels.join("."), next_off)
}

fn build_mdns_ptr_query(service: &str) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(64);
    // Header: ID=0, Flags=0, QDCOUNT=1, AN=0, NS=0, AR=0
    pkt.extend_from_slice(&[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    pkt.extend_from_slice(&encode_dns_name(service));
    // QTYPE=PTR (12), QCLASS=IN|QU (0x8001)
    pkt.extend_from_slice(&12u16.to_be_bytes());
    pkt.extend_from_slice(&0x8001u16.to_be_bytes());
    pkt
}

fn parse_mdns_response(pkt: &[u8], sender_ip: &str) -> Vec<LanPeer> {
    if pkt.len() < 12 {
        return Vec::new();
    }
    let flags = u16::from_be_bytes([pkt[2], pkt[3]]);
    if (flags & 0x8000) == 0 {
        return Vec::new();
    }
    let qdcount = u16::from_be_bytes([pkt[4], pkt[5]]) as usize;
    let ancount = u16::from_be_bytes([pkt[6], pkt[7]]) as usize;
    let nscount = u16::from_be_bytes([pkt[8], pkt[9]]) as usize;
    let arcount = u16::from_be_bytes([pkt[10], pkt[11]]) as usize;

    let mut off = 12usize;
    for _ in 0..qdcount {
        let (_, n) = decode_dns_name(pkt, off);
        off = n.saturating_add(4);
        if off > pkt.len() {
            return Vec::new();
        }
    }

    let mut ptrs: HashSet<String> = HashSet::new();
    let mut srvs: HashMap<String, (u16, String)> = HashMap::new();
    let mut txts: HashMap<String, HashMap<String, String>> = HashMap::new();
    let mut a_records: HashMap<String, String> = HashMap::new();

    for _ in 0..(ancount + nscount + arcount) {
        if off >= pkt.len() {
            break;
        }
        let (rr_name, after_name) = decode_dns_name(pkt, off);
        off = after_name;
        if off + 10 > pkt.len() {
            break;
        }
        let rtype = u16::from_be_bytes([pkt[off], pkt[off + 1]]);
        let rdlength = u16::from_be_bytes([pkt[off + 8], pkt[off + 9]]) as usize;
        off += 10;
        let rdata_end = off + rdlength;
        if rdata_end > pkt.len() {
            break;
        }
        let low_name = rr_name.to_ascii_lowercase();
        if rtype == 12 && low_name.contains("_tarkh._tcp") {
            let (target, _) = decode_dns_name(pkt, off);
            if !target.is_empty() {
                ptrs.insert(target);
            }
        } else if rtype == 33 && low_name.contains("_tarkh._tcp") && rdlength >= 6 {
            let port = u16::from_be_bytes([pkt[off + 4], pkt[off + 5]]);
            let (host_target, _) = decode_dns_name(pkt, off + 6);
            srvs.insert(rr_name.clone(), (port, host_target));
            ptrs.insert(rr_name);
        } else if rtype == 16 && low_name.contains("_tarkh._tcp") {
            let mut kv = HashMap::new();
            let mut pos = off;
            while pos < rdata_end {
                let tlen = pkt[pos] as usize;
                pos += 1;
                if pos + tlen > rdata_end {
                    break;
                }
                let entry = String::from_utf8_lossy(&pkt[pos..pos + tlen]);
                pos += tlen;
                if let Some((k, v)) = entry.split_once('=') {
                    kv.insert(k.to_ascii_lowercase(), v.to_string());
                }
            }
            txts.insert(rr_name, kv);
        } else if rtype == 1 && rdlength == 4 {
            let ip = Ipv4Addr::new(pkt[off], pkt[off + 1], pkt[off + 2], pkt[off + 3]).to_string();
            a_records.insert(low_name, ip);
        }
        off = rdata_end;
    }

    let mut insts: Vec<String> = ptrs.into_iter().collect();
    insts.sort();
    let mut peers = Vec::new();
    for inst in insts {
        let Some(&(port, ref target_host)) = srvs.get(&inst) else {
            continue;
        };
        let ip = a_records
            .get(&target_host.to_ascii_lowercase())
            .cloned()
            .unwrap_or_else(|| sender_ip.to_string());
        if ip.is_empty() || ip.starts_with("127.") || port == 0 {
            continue;
        }
        let model = txts
            .get(&inst)
            .and_then(|m| m.get("model"))
            .cloned()
            .unwrap_or_default();
        let short_name = inst
            .split("._tarkh._tcp")
            .next()
            .unwrap_or(&inst)
            .trim()
            .to_string();
        let backend_url = format!("http://{}:{}", ip, port);
        peers.push(LanPeer {
            name: if short_name.is_empty() { ip.clone() } else { short_name },
            host: ip,
            port,
            model,
            web_url: format!("{}/", backend_url),
            api_url: format!("{}/v1", backend_url),
            backend_url,
        });
    }
    peers
}

fn parse_wifi_discover_stdout(raw: &str) -> Vec<LanPeer> {
    let mut peers = Vec::new();
    let mut cur_name = String::new();
    let mut cur_model = String::new();
    let mut cur_web = String::new();
    let mut cur_api = String::new();
    let flush = |peers: &mut Vec<LanPeer>, name: &mut String, model: &mut String, web: &mut String, api: &mut String| {
        let url_src = if !web.is_empty() { web.as_str() } else { api.as_str() };
        if !url_src.is_empty() {
            if let Ok(parsed) = http::parse_http_url(url_src) {
                let backend_url = format!("http://{}:{}", parsed.host, parsed.port);
                peers.push(LanPeer {
                    name: if name.is_empty() { parsed.host.clone() } else { name.clone() },
                    host: parsed.host,
                    port: parsed.port,
                    model: model.clone(),
                    web_url: if !web.is_empty() { web.clone() } else { format!("{}/", backend_url) },
                    api_url: if !api.is_empty() { api.clone() } else { format!("{}/v1", backend_url) },
                    backend_url,
                });
            }
        }
        name.clear();
        model.clear();
        web.clear();
        api.clear();
    };
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Found ") {
            flush(&mut peers, &mut cur_name, &mut cur_model, &mut cur_web, &mut cur_api);
            if let Some((nm, after)) = rest.split_once("[model:") {
                cur_name = nm.trim().to_string();
                cur_model = after.trim_end_matches(']').trim().to_string();
            } else {
                cur_name = rest.trim().to_string();
            }
        } else if let Some(u) = t.strip_prefix("Web UI") {
            if let Some((_, val)) = u.split_once(':') {
                cur_web = val.trim().to_string();
            }
        } else if let Some(u) = t.strip_prefix("OpenAI API") {
            if let Some((_, val)) = u.split_once(':') {
                cur_api = val.trim().to_string();
            }
        }
    }
    flush(&mut peers, &mut cur_name, &mut cur_model, &mut cur_web, &mut cur_api);
    peers
}

fn discover_lan_peers_mdns(timeout: Duration) -> Result<Vec<LanPeer>, String> {
    let sock = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
        .map_err(|e| format!("mDNS socket bind failed: {}", e))?;
    let mdns_ip = Ipv4Addr::new(224, 0, 0, 251);
    let _ = sock.join_multicast_v4(&mdns_ip, &Ipv4Addr::UNSPECIFIED);
    let _ = sock.set_multicast_ttl_v4(255);
    let _ = sock.set_multicast_loop_v4(true);

    let query = build_mdns_ptr_query("_tarkh._tcp.local.");
    let target = SocketAddrV4::new(mdns_ip, 5353);
    let _ = sock.send_to(&query, target);

    let t0 = Instant::now();
    let mut resent = false;
    let mut found: HashMap<String, LanPeer> = HashMap::new();
    let mut buf = [0u8; 4096];

    while t0.elapsed() < timeout {
        let elapsed = t0.elapsed();
        if !resent && elapsed >= Duration::from_millis(650) {
            resent = true;
            let _ = sock.send_to(&query, target);
        }
        let rem = timeout.saturating_sub(elapsed);
        if rem.is_zero() {
            break;
        }
        let _ = sock.set_read_timeout(Some(rem.min(Duration::from_millis(250))));
        match sock.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(src))) => {
                let sender_ip = src.ip().to_string();
                for peer in parse_mdns_response(&buf[..n], &sender_ip) {
                    found.insert(peer.backend_url.clone(), peer);
                }
            }
            Ok((n, SocketAddr::V6(_))) => {
                for peer in parse_mdns_response(&buf[..n], "") {
                    found.insert(peer.backend_url.clone(), peer);
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => break,
        }
    }

    let mut peers: Vec<LanPeer> = found.into_values().collect();
    peers.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    Ok(peers)
}

fn run_lan_scan(explicit_bridge: Option<&Path>, workspace: &Path, timeout_ms: u64) -> Json {
    let clamped_ms = timeout_ms.clamp(250, 5000);
    let timeout = Duration::from_millis(clamped_ms);
    let t0 = Instant::now();
    let mut timed_out = false;
    let mut peers = match discover_lan_peers_mdns(timeout) {
        Ok(p) => p,
        Err(_) => Vec::new(),
    };

    // Fallback to bounded trusted tarkh-bridge.py --wifi-discover only if native mDNS found nothing and time remains
    if peers.is_empty() && t0.elapsed() + Duration::from_millis(400) < timeout {
        if let Some(script) = find_bridge_script(explicit_bridge, workspace) {
            let rem = timeout.saturating_sub(t0.elapsed());
            if let Ok((_ok, stdout, _stderr, to)) = run_cmd_with_timeout(
                "python3",
                &[script.to_string_lossy().as_ref(), "--wifi-discover"],
                rem,
            ) {
                timed_out = to;
                peers = parse_wifi_discover_stdout(&stdout);
            }
        }
    }

    let duration_ms = t0.elapsed().as_millis() as u64;
    let msg = if peers.is_empty() {
        "No Tarkh servers found on local network".to_string()
    } else {
        format!("Found {} Tarkh server(s) on local network", peers.len())
    };
    Json::obj(vec![
        ("ok", Json::Bool(true)),
        ("timed_out", Json::Bool(timed_out)),
        ("duration_ms", Json::Num(duration_ms as f64)),
        ("peers", Json::Arr(peers.into_iter().map(|p| p.to_json()).collect())),
        ("message", Json::Str(msg)),
    ])
}

/// Reads from a child pipe up to `cap_bytes` while continuing to drain so the child never blocks.
fn spawn_capped_reader<R: Read + Send + 'static>(mut reader: R, cap_bytes: usize) -> thread::JoinHandle<(Vec<u8>, bool)> {
    thread::spawn(move || {
        let mut out = Vec::new();
        let mut truncated = false;
        let mut buf = [0u8; 4096];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < cap_bytes {
                        let take = n.min(cap_bytes - out.len());
                        out.extend_from_slice(&buf[..take]);
                        if take < n {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        (out, truncated)
    })
}

fn run_workspace_exec(workspace: &Path, cmd: &str, timeout_secs: u64) -> Result<Json, (u16, String)> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return Err((400, "cmd must not be empty".into()));
    }
    let canon_ws = fs::canonicalize(workspace)
        .map_err(|e| (400, format!("workspace invalid: {}", e)))?;
    let timeout = Duration::from_secs(timeout_secs.clamp(1, 30));
    let cap_bytes = 64 * 1024usize;
    let t0 = Instant::now();

    #[cfg(target_os = "windows")]
    let mut command = {
        let mut c = Command::new("cmd");
        c.args(["/C", trimmed]);
        c
    };
    #[cfg(not(target_os = "windows"))]
    let mut command = {
        let mut c = Command::new("sh");
        c.args(["-c", trimmed]);
        c
    };

    let mut child = command
        .current_dir(&canon_ws)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| (500, format!("failed to spawn command: {}", e)))?;

    let out_h = child.stdout.take().map(|p| spawn_capped_reader(p, cap_bytes));
    let err_h = child.stderr.take().map(|p| spawn_capped_reader(p, cap_bytes));

    let mut timed_out = false;
    let exit_code: i32 = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if t0.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break -1;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break -1;
            }
        }
    };

    let (out_bytes, out_trunc) = out_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let (err_bytes, err_trunc) = err_h.and_then(|h| h.join().ok()).unwrap_or_default();

    let mut stdout = String::from_utf8_lossy(&out_bytes).into_owned();
    let mut stderr = String::from_utf8_lossy(&err_bytes).into_owned();
    if out_trunc {
        stdout.push_str("\n...[stdout truncated at 64 KiB]");
    }
    if err_trunc {
        stderr.push_str("\n...[stderr truncated at 64 KiB]");
    }
    if timed_out {
        if !stderr.is_empty() && !stderr.ends_with('\n') {
            stderr.push('\n');
        }
        stderr.push_str(&format!("[timed out after {}s]", timeout.as_secs()));
    }

    let duration_ms = t0.elapsed().as_millis() as u64;
    Ok(Json::obj(vec![
        ("ok", Json::Bool(!timed_out && exit_code == 0)),
        ("exit_code", Json::Num(exit_code as f64)),
        ("stdout", Json::Str(stdout)),
        ("stderr", Json::Str(stderr)),
        ("duration_ms", Json::Num(duration_ms as f64)),
        ("timed_out", Json::Bool(timed_out)),
        ("cwd", Json::Str(canon_ws.to_string_lossy().into_owned())),
    ]))
}

fn run_live_benchmark(state: &Arc<AppState>, max_tokens: u32) -> Result<Json, (u16, String)> {
    let _active_gen = ActiveGenGuard::acquire(&state.active_generations);
    let cfg = state.cfg.lock().unwrap().clone();
    let parsed = http::parse_http_url(&cfg.backend_url)
        .map_err(|e| (400, e))?;
    let addr = format!("{}:{}", parsed.host, parsed.port);

    // Discover active model name if available
    let mut model_name = "tarkh".to_string();
    if let Ok((code, body)) = http::probe_get(&cfg.backend_url, &cfg.api_key, "/v1/models", 1000) {
        if (200..400).contains(&code) {
            if let Ok(mj) = json::parse(&body) {
                if let Some(Json::Arr(arr)) = mj.get("data") {
                    if let Some(id) = arr.first().and_then(|x| x.get("id")).and_then(|x| x.as_str()) {
                        model_name = id.to_string();
                    }
                }
            }
        }
    }

    let payload = Json::obj(vec![
        ("model", Json::Str(model_name.clone())),
        ("stream", Json::Bool(true)),
        ("max_tokens", Json::Num(max_tokens.clamp(8, 256) as f64)),
        ("temperature", Json::Num(0.0)),
        ("reasoning_effort", Json::Str("none".into())),
        (
            "chat_template_kwargs",
            Json::obj(vec![("enable_thinking", Json::Bool(false))]),
        ),
        (
            "messages",
            Json::Arr(vec![Json::obj(vec![
                ("role", Json::Str("user".into())),
                (
                    "content",
                    Json::Str("Write a concise 4-line Python function implementing binary search on a sorted list.".into()),
                ),
            ])]),
        ),
    ])
    .encode();

    let hw_start = state.telemetry.snapshot();
    let t0 = Instant::now();
    let mut stream = http::connect_with_timeout(&addr, http::DEFAULT_CONNECT_TIMEOUT)
        .map_err(|e| (502, format!("cannot connect to backend {} for benchmark: {}", addr, e)))?;
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(Duration::from_secs(45))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(10))).ok();

    let full_path = if parsed.base_path.is_empty() {
        "/v1/chat/completions".to_string()
    } else {
        format!("{}/v1/chat/completions", parsed.base_path)
    };
    let mut req_head = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        full_path, parsed.host, parsed.port, payload.len()
    );
    if !cfg.api_key.is_empty() {
        req_head.push_str(&format!("Authorization: Bearer {}\r\n", cfg.api_key));
    }
    req_head.push_str("\r\n");
    stream.write_all(req_head.as_bytes()).map_err(|e| (502, e.to_string()))?;
    stream.write_all(payload.as_bytes()).map_err(|e| (502, e.to_string()))?;
    stream.flush().map_err(|e| (502, e.to_string()))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| (502, e.to_string()))?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h).map_err(|e| (502, e.to_string()))?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
    }

    if !(200..300).contains(&status_code) {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        return Err((
            502,
            format!("backend returned HTTP {}: {}", status_code, tail_utf8(err_body.trim(), 240)),
        ));
    }

    let mut ttft_ms: u64 = 0;
    let mut first_tok_at: Option<Instant> = None;
    let mut chunks: u64 = 0;
    let mut srv_tokens: u64 = 0;
    let mut srv_tps: f64 = 0.0;
    let mut srv_prompt_tokens: u64 = 0;
    let mut srv_prompt_ms: f64 = 0.0;
    let mut srv_prompt_tps: f64 = 0.0;
    let mut srv_decode_ms: f64 = 0.0;
    let mut srv_spec_drafted: u64 = 0;
    let mut srv_spec_accepted: u64 = 0;
    let mut srv_spec_mean_len: Option<f64> = None;
    let mut cache_n: u64 = 0;
    let mut preview = String::new();
    let mut peak_temp_c: Option<f64> = hw_start.temp_c;
    let mut saw_throttled = hw_start.thermal_throttled;

    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let s = line.trim();
                if !s.starts_with("data:") {
                    continue;
                }
                let data = s[5..].trim();
                if data == "[DONE]" {
                    break;
                }
                if let Ok(j) = json::parse(data) {
                    if let Some(t) = j.get("timings") {
                        if let Some(tps) = t.get("predicted_per_second").and_then(|x| x.as_f64()) {
                            if tps > 0.0 {
                                srv_tps = tps;
                            }
                        }
                        if let Some(n) = t.get("predicted_n").and_then(|x| x.as_u64()) {
                            if n > 0 {
                                srv_tokens = n;
                            }
                        }
                        if let Some(pm) = t.get("predicted_ms").and_then(|x| x.as_f64()) {
                            if pm > 0.0 {
                                srv_decode_ms = pm;
                            }
                        }
                        if let Some(pn) = t.get("prompt_n").and_then(|x| x.as_u64()) {
                            if pn > 0 {
                                srv_prompt_tokens = pn;
                            }
                        }
                        if let Some(pms) = t.get("prompt_ms").and_then(|x| x.as_f64()) {
                            if pms > 0.0 {
                                srv_prompt_ms = pms;
                            }
                        }
                        if let Some(ptps) = t.get("prompt_per_second").and_then(|x| x.as_f64()) {
                            if ptps > 0.0 {
                                srv_prompt_tps = ptps;
                            }
                        }
                        if let Some(cn) = t.get("cache_n").and_then(|x| x.as_u64()) {
                            cache_n = cn;
                        }
                        if let Some(sd) = t.get("spec_drafted").and_then(|x| x.as_u64()) {
                            srv_spec_drafted = sd;
                        }
                        if let Some(sa) = t.get("spec_accepted").and_then(|x| x.as_u64()) {
                            srv_spec_accepted = sa;
                        }
                        if let Some(sm) = t.get("spec_mean_len").and_then(|x| x.as_f64()) {
                            if sm > 0.0 {
                                srv_spec_mean_len = Some(sm);
                            }
                        }
                    }
                    if let Some(u) = j.get("usage") {
                        if let Some(ct) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                            if ct > 0 {
                                srv_tokens = ct;
                            }
                        }
                        if let Some(pt) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                            if pt > 0 {
                                srv_prompt_tokens = pt;
                            }
                        }
                    }
                    if let Some(Json::Arr(choices)) = j.get("choices") {
                        if let Some(delta) = choices.first().and_then(|c| c.get("delta")) {
                            let content = delta.get("content").and_then(|x| x.as_str()).unwrap_or("");
                            let reasoning = delta
                                .get("reasoning_content")
                                .or_else(|| delta.get("reasoning"))
                                .and_then(|x| x.as_str())
                                .unwrap_or("");
                            if !content.is_empty() || !reasoning.is_empty() {
                                if first_tok_at.is_none() {
                                    ttft_ms = t0.elapsed().as_millis() as u64;
                                    first_tok_at = Some(Instant::now());
                                }
                                chunks += 1;
                                if chunks % 16 == 0 {
                                    let mid = state.telemetry.snapshot();
                                    if let Some(tc) = mid.temp_c {
                                        peak_temp_c = Some(peak_temp_c.map(|p| p.max(tc)).unwrap_or(tc));
                                    }
                                    saw_throttled |= mid.thermal_throttled;
                                }
                                if preview.len() < 240 {
                                    preview.push_str(content);
                                }
                            }
                        }
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }

    let total_ms = t0.elapsed().as_millis().max(1) as u64;
    let gen_secs = first_tok_at
        .map(|ft| ft.elapsed().as_secs_f64().max(0.005))
        .unwrap_or_else(|| (total_ms as f64 / 1000.0).max(0.005));
    let tokens = if srv_tokens > 0 { srv_tokens } else { chunks };
    let tok_per_sec = if srv_tps > 0.0 {
        srv_tps
    } else if tokens > 0 {
        tokens as f64 / gen_secs
    } else {
        0.0
    };
    let tps_r = (tok_per_sec * 10.0).round() / 10.0;
    let decode_ms = if srv_decode_ms > 0.0 {
        srv_decode_ms
    } else {
        gen_secs * 1000.0
    };
    let prompt_ms = if srv_prompt_ms > 0.0 {
        srv_prompt_ms
    } else {
        ttft_ms as f64
    };
    let prefill_tps = if srv_prompt_tps > 0.0 {
        srv_prompt_tps
    } else if srv_prompt_tokens > 0 && prompt_ms > 0.5 {
        (srv_prompt_tokens as f64 * 1000.0) / prompt_ms
    } else {
        0.0
    };
    if ttft_ms > 0 {
        state.last_ttft_ms.store(ttft_ms, Ordering::Relaxed);
    }
    state.req_count.fetch_add(1, Ordering::Relaxed);

    let hw = state.telemetry.snapshot();
    if let Some(tc) = hw.temp_c {
        peak_temp_c = Some(peak_temp_c.map(|p| p.max(tc)).unwrap_or(tc));
    }
    saw_throttled |= hw.thermal_throttled;
    let mut summary = format!(
        "{:.1} tok/s · TTFT {} ms · {} tok · {:.2} s",
        tps_r,
        ttft_ms,
        tokens,
        total_ms as f64 / 1000.0
    );
    if let Some(w) = hw.power_w {
        summary.push_str(&format!(" · {:.1} W", w));
        if w > 0.1 && tps_r > 0.0 {
            summary.push_str(&format!(" ({:.2} tok/J)", tps_r / w));
        }
    }
    if let Some(tc) = hw.temp_c {
        summary.push_str(&format!(" · {:.0}°C", tc));
    }

    let freqs_start: Vec<Json> = hw_start.core_freqs.iter().map(|c| Json::Num(c.cur_mhz as f64)).collect();
    let freqs_end: Vec<Json> = hw.core_freqs.iter().map(|c| Json::Num(c.cur_mhz as f64)).collect();
    let caps_start: Vec<Json> = hw_start.core_freqs.iter().map(|c| Json::Num(c.scaling_max_mhz as f64)).collect();
    let caps_end: Vec<Json> = hw.core_freqs.iter().map(|c| Json::Num(c.scaling_max_mhz as f64)).collect();

    Ok(Json::obj(vec![
        ("ok", Json::Bool(tokens > 0)),
        ("mode", Json::Str("sse".into())),
        ("model", Json::Str(model_name)),
        ("ttft_ms", Json::Num(ttft_ms as f64)),
        ("prompt_tokens", Json::Num(srv_prompt_tokens as f64)),
        ("prompt_ms", Json::Num(round1_f64(prompt_ms))),
        ("prefill_tps", Json::Num(round2_f64(prefill_tps))),
        ("decode_ms", Json::Num(round1_f64(decode_ms))),
        ("tok_per_sec", Json::Num(tps_r)),
        ("tokens", Json::Num(tokens as f64)),
        ("cache_n", Json::Num(cache_n as f64)),
        ("spec_drafted", Json::Num(srv_spec_drafted as f64)),
        ("spec_accepted", Json::Num(srv_spec_accepted as f64)),
        ("spec_mean_len", srv_spec_mean_len.map(round2_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("duration_ms", Json::Num(total_ms as f64)),
        ("power_w", hw.power_w.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("temp_c", hw.temp_c.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("temp_start_c", hw_start.temp_c.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("temp_peak_c", peak_temp_c.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("temp_end_c", hw.temp_c.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
        ("thermal_throttled", Json::Bool(saw_throttled)),
        ("cpu_freqs_start_mhz", Json::Arr(freqs_start)),
        ("cpu_freqs_end_mhz", Json::Arr(freqs_end)),
        ("cpu_max_cap_start_mhz", Json::Arr(caps_start)),
        ("cpu_max_cap_end_mhz", Json::Arr(caps_end)),
        ("summary", Json::Str(summary)),
        ("preview", Json::Str(preview)),
    ]))
}

fn home_tilde_path(p: &Path) -> String {
    let raw = p.to_string_lossy().into_owned();
    if let Ok(home) = env::var("HOME") {
        let h = home.trim().trim_end_matches('/');
        if !h.is_empty() {
            if raw == h {
                return "~".to_string();
            }
            if let Some(rest) = raw.strip_prefix(h) {
                if rest.starts_with('/') {
                    return format!("~{}", rest);
                }
            }
        }
    }
    raw
}

fn is_loopback_url(url: &str) -> bool {
    let low = url.trim().to_ascii_lowercase();
    low.starts_with("http://127.0.0.1")
        || low.starts_with("http://localhost")
        || low.starts_with("http://[::1]")
}

fn probe_upstream_telemetry(
    backend_url: &str,
    api_key: &str,
    use_full_hint: Option<bool>,
    timeout_ms: u64,
) -> (bool, Option<bool>, Option<Json>) {
    let mut next_full = use_full_hint;
    if use_full_hint != Some(false) {
        match http::probe_get(backend_url, api_key, "/tarkh/telemetry", timeout_ms) {
            Ok((code, body)) if (200..300).contains(&code) => {
                if let Ok(j @ Json::Obj(_)) = json::parse(&body) {
                    return (true, Some(true), Some(j));
                }
            }
            Ok((code, _)) if matches!(code, 0 | 404 | 405 | 501) => {
                next_full = Some(false);
            }
            Ok(_) => {}
            Err(_) => return (false, next_full, None),
        }
    }
    match http::probe_get(backend_url, api_key, "/health", timeout_ms) {
        Ok((code, body)) if (200..400).contains(&code) => {
            let parsed = json::parse(&body).ok().filter(|j| matches!(j, Json::Obj(_)));
            (true, next_full, parsed)
        }
        _ => (false, next_full, None),
    }
}

fn get_or_refresh_engine_health(state: &Arc<AppState>, backend_url: &str, api_key: &str) -> (bool, Option<Json>) {
    let (fresh, cached_online, cached_data, use_full_hint) = {
        let guard = state.engine_health.lock().unwrap();
        let same_url = guard.backend_url == backend_url;
        let fresh = same_url
            && guard
                .last_probe
                .map(|t| t.elapsed() < Duration::from_millis(420))
                .unwrap_or(false);
        let hint = if same_url { guard.use_full_endpoint } else { None };
        (fresh, if same_url { guard.online } else { false }, if same_url { guard.data.clone() } else { None }, hint)
    };
    if fresh {
        return (cached_online, cached_data);
    }
    if is_loopback_url(backend_url) {
        let (online, next_full, data) = probe_upstream_telemetry(backend_url, api_key, use_full_hint, 65);
        let mut guard = state.engine_health.lock().unwrap();
        guard.backend_url = backend_url.to_string();
        guard.last_probe = Some(Instant::now());
        guard.use_full_endpoint = next_full;
        guard.online = online;
        guard.data = data.clone();
        return (online, data);
    }
    if !state.engine_probe_in_flight.swap(true, Ordering::AcqRel) {
        let st = Arc::clone(state);
        let url = backend_url.to_string();
        let key = api_key.to_string();
        thread::spawn(move || {
            let (online, next_full, data) = probe_upstream_telemetry(&url, &key, use_full_hint, 350);
            if let Ok(mut guard) = st.engine_health.lock() {
                guard.backend_url = url;
                guard.last_probe = Some(Instant::now());
                guard.use_full_endpoint = next_full;
                guard.online = online;
                guard.data = data;
            }
            st.engine_probe_in_flight.store(false, Ordering::Release);
        });
    }
    (cached_online, cached_data)
}

fn json_num_opt(obj: Option<&Json>, key: &str) -> Option<f64> {
    obj?.get(key)?.as_f64()
}

fn json_str_opt(obj: Option<&Json>, key: &str) -> Option<String> {
    obj?.get(key)?.as_str().map(|s| s.to_string()).filter(|s| !s.is_empty())
}

fn json_bool_opt(obj: Option<&Json>, key: &str) -> Option<bool> {
    obj?.get(key)?.as_bool()
}

fn round1_f64(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2_f64(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn extract_supports_vision(obj: &Json) -> Option<bool> {
    for key in [
        "supports_vision",
        "vision_active",
        "vision",
        "multimodal",
        "has_vision",
    ] {
        if let Some(b) = obj.get(key).and_then(|v| v.as_bool()) {
            return Some(b);
        }
    }
    if let Some(b) = obj
        .get("modalities")
        .and_then(|m| m.get("vision"))
        .and_then(|v| v.as_bool())
    {
        return Some(b);
    }
    if let Some(b) = obj
        .get("capabilities")
        .and_then(|c| c.get("vision"))
        .and_then(|v| v.as_bool())
    {
        return Some(b);
    }
    None
}

struct BackendProbeResult {
    state: ConnectionState,
    health_note: String,
    models: Vec<Json>,
    models_meta: Vec<Json>,
    health_json: Option<Json>,
    active_ctx: Option<u32>,
    explicit_vision: Option<bool>,
}

fn probe_backend_connection(backend_url: &str, api_key: &str) -> BackendProbeResult {
    let health_res = http::probe_get_with_timeouts(
        backend_url,
        api_key,
        "/health",
        http::DEFAULT_CONNECT_TIMEOUT,
        http::DEFAULT_PROBE_READ_TIMEOUT,
    );

    let mut health_json: Option<Json> = None;
    let mut active_ctx: Option<u32> = None;

    let models_res_opt = match &health_res {
        Ok((code, health_body)) if (200..400).contains(code) => {
            if let Ok(hj @ Json::Obj(_)) = json::parse(health_body) {
                active_ctx = hj
                    .get("kv_max")
                    .or_else(|| hj.get("n_ctx"))
                    .or_else(|| hj.get("max_ctx"))
                    .and_then(|x| x.as_u64())
                    .filter(|&v| v > 0)
                    .map(|v| v as u32);
                health_json = Some(hj);
            }
            let first = http::probe_get_with_timeouts(
                backend_url,
                api_key,
                "/v1/models",
                http::DEFAULT_CONNECT_TIMEOUT,
                http::DEFAULT_PROBE_READ_TIMEOUT,
            );
            let final_models_res = match first {
                Ok((404, _)) => http::probe_get_with_timeouts(
                    backend_url,
                    api_key,
                    "/tarkh/models",
                    http::DEFAULT_CONNECT_TIMEOUT,
                    http::DEFAULT_PROBE_READ_TIMEOUT,
                ),
                other => other,
            };
            Some(final_models_res)
        }
        _ => None,
    };

    let (conn_state, health_note) =
        classify_connection_state(&health_res, models_res_opt.as_ref(), api_key);

    let health_vision = health_json.as_ref().and_then(extract_supports_vision);
    let mut explicit_vision: Option<bool> = health_vision;
    let mut models = Vec::new();
    let mut models_meta = Vec::new();
    if conn_state == ConnectionState::Ready {
        if let Some(Ok((_, models_raw))) = models_res_opt {
            if let Ok(mj) = json::parse(&models_raw) {
                if let Some(Json::Arr(arr)) = mj.get("data") {
                    for it in arr {
                        if let Some(id) = it.get("id").and_then(|x| x.as_str()) {
                            models.push(Json::Str(id.to_string()));
                            let clean_name = models::resolve_display_name_str(id);
                            let fmt = models::detect_model_format(id);
                            let tier = models::classify_tarkh_tier(fmt, &clean_name, id, "", false);
                            if active_ctx.is_none() {
                                active_ctx = it
                                    .get("n_ctx")
                                    .or_else(|| it.get("max_ctx"))
                                    .or_else(|| it.get("context_length"))
                                    .and_then(|x| x.as_u64())
                                    .filter(|&v| v > 0)
                                    .map(|v| v as u32);
                            }
                            let item_vision = extract_supports_vision(it).or(health_vision);
                            match item_vision {
                                Some(true) => explicit_vision = Some(true),
                                Some(false) if explicit_vision.is_none() => {
                                    explicit_vision = Some(false);
                                }
                                _ => {}
                            }
                            models_meta.push(Json::obj(vec![
                                ("id", Json::Str(id.to_string())),
                                ("name", Json::Str(clean_name)),
                                ("format", Json::Str(fmt.to_string())),
                                ("tarkh_tier", Json::Str(tier.to_string())),
                                ("supports_vision", Json::Bool(item_vision.unwrap_or(false))),
                            ]));
                        }
                    }
                } else if let Some(Json::Arr(arr)) = mj.get("installed") {
                    for it in arr {
                        if let Some(id) = it.get("id").or_else(|| it.get("name")).and_then(|x| x.as_str()) {
                            models.push(Json::Str(id.to_string()));
                            let clean_name = models::resolve_display_name_str(id);
                            let fmt = models::detect_model_format(id);
                            let tier = models::classify_tarkh_tier(fmt, &clean_name, id, "", false);
                            let item_vision = extract_supports_vision(it).or(health_vision);
                            match item_vision {
                                Some(true) => explicit_vision = Some(true),
                                Some(false) if explicit_vision.is_none() => {
                                    explicit_vision = Some(false);
                                }
                                _ => {}
                            }
                            models_meta.push(Json::obj(vec![
                                ("id", Json::Str(id.to_string())),
                                ("name", Json::Str(clean_name)),
                                ("format", Json::Str(fmt.to_string())),
                                ("tarkh_tier", Json::Str(tier.to_string())),
                                ("supports_vision", Json::Bool(item_vision.unwrap_or(false))),
                            ]));
                        }
                    }
                }
            }
        }
    }

    BackendProbeResult {
        state: conn_state,
        health_note,
        models,
        models_meta,
        health_json,
        active_ctx,
        explicit_vision,
    }
}

fn is_safe_bundle_filename(name: &str) -> bool {
    let n = name.trim();
    if n.is_empty() || n.len() > 200 || n.starts_with('.') {
        return false;
    }
    if n.contains('/') || n.contains('\\') || n.contains("..") || n.contains('\0') {
        return false;
    }
    if !n
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return false;
    }
    let low = n.to_ascii_lowercase();
    low.ends_with(".tarkh")
        || low.ends_with(".pack")
        || low.ends_with(".dspk")
        || low.ends_with(".gguf")
        || low.ends_with(".steer")
}

fn is_safe_bundle_subdir(subdir: &str) -> bool {
    let s = subdir.trim();
    if s.is_empty() {
        return true;
    }
    if s.len() > 120 || s.starts_with('.') || s.starts_with('/') || s.starts_with('\\') {
        return false;
    }
    if s.contains('/') || s.contains('\\') || s.contains("..") || s.contains('\0') {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

/// Hardened SSRF/HTTPS/HuggingFace validator shared by vision & local `.tarkh`/`.gguf` bundle downloads.
/// - Always requires `https://` and rejects private/loopback/link-local/metadata IPs, userinfo, and path traversal.
/// - When `require_hf_host` is true, enforces exact host `huggingface.co`.
/// - When `require_rtorney_or_catalog` is also true, enforces either `https://huggingface.co/RTorney/.../resolve/...`
///   or an exact URL registered in `models::DESKTOP_CATALOG`.
fn validate_hf_download_url(
    raw_url: &str,
    require_hf_host: bool,
    require_rtorney_or_catalog: bool,
    resolve_dns: bool,
) -> Result<web_search::ValidatedUrl, String> {
    let trimmed = raw_url.trim();
    if !trimmed.to_ascii_lowercase().starts_with("https://") {
        return Err("Download URL must use https://".into());
    }
    let validated = web_search::validate_public_url(trimmed, resolve_dns)?;
    if validated.scheme != "https" {
        return Err("Download URL must use https://".into());
    }
    let rest = &trimmed[8..];
    let path_and_query = match rest.find('/') {
        Some(idx) => &rest[idx..],
        None => "/",
    };
    let path_only = path_and_query
        .split(|c| c == '?' || c == '#')
        .next()
        .unwrap_or("/");
    let path_low = path_only.to_ascii_lowercase();
    if path_only.contains("..")
        || path_only.contains('\\')
        || path_low.contains("%2e%2e")
        || path_low.contains("%2f")
        || path_low.contains("%5c")
    {
        return Err("Download URL contains forbidden path traversal sequence".into());
    }
    if require_hf_host && validated.host != "huggingface.co" {
        return Err("Download URL must originate from https://huggingface.co/".into());
    }
    if require_hf_host && require_rtorney_or_catalog {
        let is_catalog = models::is_validated_catalog_download_url(trimmed);
        let is_rtorney_resolve =
            path_only.starts_with("/RTorney/") && path_only.contains("/resolve/");
        if !is_catalog && !is_rtorney_resolve {
            return Err(
                "Bundle download URL must be a verified catalog URL or https://huggingface.co/RTorney/.../resolve/..."
                    .into(),
            );
        }
    }
    Ok(validated)
}

fn validate_vision_download_url(
    raw_url: &str,
    require_hf_host: bool,
    resolve_dns: bool,
) -> Result<web_search::ValidatedUrl, String> {
    validate_hf_download_url(raw_url, require_hf_host, false, resolve_dns)
}

fn has_https_proxy_env() -> bool {
    ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
        .iter()
        .any(|k| std::env::var(k).map(|v| !v.trim().is_empty()).unwrap_or(false))
}

fn resolve_safe_hf_redirect_url(
    initial_url: &str,
    max_hops: usize,
    require_rtorney_or_catalog: bool,
) -> Result<(String, web_search::ValidatedUrl, Option<u64>), String> {
    let mut cur_url = initial_url.trim().to_string();
    let mut last_validated: Option<web_search::ValidatedUrl> = None;
    let resolve_dns = !has_https_proxy_env();
    for hop in 0..=max_hops {
        let v = validate_hf_download_url(
            &cur_url,
            hop == 0,
            hop == 0 && require_rtorney_or_catalog,
            resolve_dns,
        )?;
        let mut cmd = Command::new("curl");
        cmd.args([
            "--silent",
            "--show-error",
            "--head",
            "--proto",
            "=https",
            "--max-redirs",
            "0",
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
        ]);
        if let Some(ip) = v.resolved_ips.first() {
            if v.host.parse::<IpAddr>().is_err() {
                let ip_s = match ip {
                    IpAddr::V4(a) => a.to_string(),
                    IpAddr::V6(a) => format!("[{}]", a),
                };
                cmd.args(["--resolve", &format!("{}:{}:{}", v.host, v.port, ip_s)]);
            }
        }
        cmd.arg(&cur_url);
        let out = match cmd.output() {
            Ok(o) => o,
            Err(e) => return Err(format!("curl preflight failed: {}", e)),
        };
        let (status, headers, _) = web_search::parse_http_headers_and_body(&out.stdout);
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if hop == max_hops {
                return Err(format!("Too many redirects (>{}) for download", max_hops));
            }
            let Some(loc) = headers.get("location") else {
                return Err(format!("HTTP {} redirect missing Location header", status));
            };
            let Some(next) = web_search::resolve_redirect_url(&cur_url, loc) else {
                return Err("Invalid redirect Location header".into());
            };
            // Validate redirect target against SSRF + HTTPS-only before following
            let next_v = validate_hf_download_url(&next, false, false, resolve_dns)?;
            last_validated = Some(next_v);
            cur_url = next;
            continue;
        }
        if status >= 400 {
            return Err(format!("Remote server returned HTTP {}", status));
        }
        let content_length = headers
            .get("content-length")
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0);
        return Ok((cur_url, v, content_length));
    }
    let v = match last_validated {
        Some(v) => v,
        None => validate_hf_download_url(&cur_url, false, false, resolve_dns)?,
    };
    Ok((cur_url, v, None))
}

fn resolve_safe_vision_redirect_url(initial_url: &str, max_hops: usize) -> Result<String, String> {
    resolve_safe_hf_redirect_url(initial_url, max_hops, false).map(|(u, _, _)| u)
}

fn build_vision_download_curl_args(dest_part: &Path, url: &str) -> Vec<String> {
    vec![
        "--fail".into(),
        "--silent".into(),
        "--show-error".into(),
        "--location".into(),
        "--proto".into(),
        "=https".into(),
        "--proto-redir".into(),
        "=https".into(),
        "--max-redirs".into(),
        "5".into(),
        "--connect-timeout".into(),
        "15".into(),
        "--max-time".into(),
        "600".into(),
        "--retry".into(),
        "2".into(),
        "-o".into(),
        dest_part.to_string_lossy().into_owned(),
        url.to_string(),
    ]
}

fn build_bundle_download_curl_args(
    dest_part: &Path,
    url: &str,
    validated: Option<&web_search::ValidatedUrl>,
) -> Vec<String> {
    let mut args = vec![
        "--fail".into(),
        "--silent".into(),
        "--show-error".into(),
        "--proto".into(),
        "=https".into(),
        "--proto-redir".into(),
        "=https".into(),
        "--max-redirs".into(),
        "0".into(),
        "--connect-timeout".into(),
        "15".into(),
        "--speed-time".into(),
        "60".into(),
        "--speed-limit".into(),
        "1024".into(),
        "--retry".into(),
        "3".into(),
        "--retry-delay".into(),
        "2".into(),
        "-C".into(),
        "-".into(),
    ];
    if let Some(v) = validated {
        if let Some(ip) = v.resolved_ips.first() {
            if v.host.parse::<IpAddr>().is_err() {
                let ip_s = match ip {
                    IpAddr::V4(a) => a.to_string(),
                    IpAddr::V6(a) => format!("[{}]", a),
                };
                args.push("--resolve".into());
                args.push(format!("{}:{}:{}", v.host, v.port, ip_s));
            }
        }
    }
    args.push("-o".into());
    args.push(dest_part.to_string_lossy().into_owned());
    args.push(url.to_string());
    args
}

fn resolve_bundle_dest_dir(cfg: &AppConfig, bundle_subdir: &str) -> Result<PathBuf, (u16, String)> {
    let sub = bundle_subdir.trim();
    if !is_safe_bundle_subdir(sub) {
        return Err((400, "invalid bundle_subdir".into()));
    }
    let base_dir = if !cfg.models_dir.trim().is_empty() {
        PathBuf::from(cfg.models_dir.trim())
    } else if let Ok(home) = env::var("HOME") {
        let h = home.trim();
        if !h.is_empty() {
            PathBuf::from(h).join("models")
        } else {
            cfg.workspace.join("models")
        }
    } else {
        cfg.workspace.join("models")
    };
    fs::create_dir_all(&base_dir)
        .map_err(|e| (500, format!("Failed creating models directory: {}", e)))?;
    let canon_base = fs::canonicalize(&base_dir)
        .map_err(|e| (500, format!("Failed resolving models directory: {}", e)))?;
    if !canon_base.is_dir() {
        return Err((400, "models directory is not a directory".into()));
    }
    if sub.is_empty() {
        return Ok(canon_base);
    }
    let dest = canon_base.join(sub);
    fs::create_dir_all(&dest)
        .map_err(|e| (500, format!("Failed creating bundle directory: {}", e)))?;
    let canon_dest = fs::canonicalize(&dest)
        .map_err(|e| (500, format!("Failed resolving bundle directory: {}", e)))?;
    if !canon_dest.starts_with(&canon_base) {
        return Err((403, "bundle directory escapes models root".into()));
    }
    Ok(canon_dest)
}

fn build_quanta_cli_args(
    cfg_snap: &AppConfig,
    port: u16,
    eff_threads: u32,
    effective_ctx: u32,
    kv_cache_str: &str,
    kv_budget: &KvRamBudget,
    duty_pct: u32,
    companions: &models::AutoCompanions,
) -> (Vec<String>, String, String) {
    let mut cli_args: Vec<String> = vec![
        "--server".into(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--model".into(),
        cfg_snap.quanta_model.clone(),
        "--threads".into(),
        eff_threads.to_string(),
        "--ctx".into(),
        effective_ctx.to_string(),
        "--kv-cache-dir".into(),
        kv_cache_str.to_string(),
        "--lookup-max-t".into(),
        "24".into(),
    ];
    if cfg_snap.live_console_stats {
        cli_args.push("--log-progress".into());
    }
    let model_low = cfg_snap.quanta_model.to_ascii_lowercase();
    let is_tarkh = model_low.ends_with(".tarkh");
    let model_family = models::detect_family(&cfg_snap.quanta_model);
    let is_qwen4_tarkh = is_tarkh && model_family == "qwen4";
    let is_minicpm_o_tarkh = is_tarkh && model_family == "minicpm-o";
    let is_minicpm5_tarkh = is_tarkh && model_family == "minicpm5";
    let is_nanbeige_tarkh = is_tarkh && model_family == "nanbeige";
    let is_inkling_tarkh = is_tarkh && model_family == "inkling";
    let is_binkv_tarkh = is_qwen4_tarkh || is_minicpm_o_tarkh || is_minicpm5_tarkh;
    if cfg_snap.kv_k8v4 {
        // Tarkh v2.5: Native K4V4 on Qwen4 & MiniCPM-o 5.5 (-28% KV RAM, QK-Norm + 75% DeltaNet).
        // MiniCPM5 has NKV=2 (GQA-16) with NO QK-Norm (only 28 KiB/tok FP16 = 224 MiB @ 8K): keep exact FP16 KV
        // at <=16K (and MFlashKV-Q8 at >=32K) since Q4_0 K (--kv-k4v4) corrupts multilingual attention.
        // Keep K8V4 on Inkling-2 & Nanbeige4.3.
        if is_qwen4_tarkh || is_minicpm_o_tarkh {
            cli_args.push("--kv-k4v4".into());
        } else if !is_minicpm5_tarkh {
            cli_args.push("--kv-k8v4".into());
        }
    }
    if ((is_qwen4_tarkh || is_minicpm5_tarkh) && effective_ctx >= 8192)
        || ((is_minicpm_o_tarkh || is_inkling_tarkh || is_nanbeige_tarkh) && effective_ctx >= 16384)
    {
        cli_args.push("--kv-binkv-q4".into());
        if is_binkv_tarkh {
            cli_args.push("--kv-binkv-adaptive".into());
        }
    }
    if is_qwen4_tarkh {
        cli_args.push("--moe-eq4".into());
        if !cfg_snap.power_mode.eq_ignore_ascii_case("max") {
            cli_args.push("--k".into());
            cli_args.push("6".into());
        }
        // v2.2.1: 100% exact lossless full-vocab logits (no --hot-head-tau) & exact full-expert verify
        cli_args.push("--moe-spec-budget".into());
        cli_args.push("0".into());
    } else if is_minicpm_o_tarkh {
        if !models::is_minicpm_o_hq_tier(&cfg_snap.quanta_model) {
            cli_args.push("--moe-layer-k".into());
            cli_args.push("6,6,6".into());
        }
        cli_args.push("--moe-spec-budget".into());
        cli_args.push("0".into());
    }
    if cfg_snap.allow_ssd_kv_offload {
        let spill_path = if !cfg_snap.kv_spill_dir.trim().is_empty() {
            PathBuf::from(cfg_snap.kv_spill_dir.trim())
        } else {
            AppState::config_dir().join("kv-spill")
        };
        let _ = fs::create_dir_all(&spill_path);
        let hot_tokens = effective_ctx.min(kv_budget.max_safe_ram_ctx).max(512);
        cli_args.push("--kv-spill-dir".into());
        cli_args.push(spill_path.to_string_lossy().into_owned());
        cli_args.push("--kv-hot-tokens".into());
        cli_args.push(hot_tokens.to_string());
    }
    if !cfg_snap.codec.trim().is_empty() {
        cli_args.push("--codec".into());
        cli_args.push(cfg_snap.codec.trim().to_string());
    }
    if cfg_snap.ram_reserve_mib > 0 {
        cli_args.push("--ram-reserve-mib".into());
        cli_args.push(cfg_snap.ram_reserve_mib.to_string());
    }
    let norm_pm = AppConfig::normalize_power_mode(&cfg_snap.power_mode);
    cli_args.push("--power-mode".into());
    cli_args.push(norm_pm);
    if duty_pct < 100 {
        cli_args.push("--cpu-duty-pct".into());
        cli_args.push(duty_pct.to_string());
    }

    let mut active_drafter = String::new();
    let mut active_drafter_flag: Option<&'static str> = None;
    if !cfg_snap.quanta_drafter.trim().is_empty() {
        let p_str = cfg_snap.quanta_drafter.trim().to_string();
        let flag = models::drafter_flag_for_path(&p_str);
        cli_args.push(flag.into());
        cli_args.push(p_str.clone());
        active_drafter = p_str;
        active_drafter_flag = Some(flag);
    } else if let Some((flag, ref path)) = companions.drafter {
        let p_str = path.to_string_lossy().into_owned();
        cli_args.push(flag.into());
        cli_args.push(p_str.clone());
        active_drafter = p_str;
        active_drafter_flag = Some(flag);
    }

    let active_drafter_low = active_drafter.to_ascii_lowercase();
    let active_drafter_is_pack = active_drafter_low.ends_with(".pack")
        || active_drafter_low.ends_with(".dspk");
    if is_tarkh && is_minicpm5_tarkh && active_drafter_flag == Some("--dspark") {
        cli_args.push("--dspark-k".into());
        cli_args.push("4".into());
        cli_args.push("--dspark-pmin".into());
        cli_args.push("0.40".into());
    } else if is_tarkh && is_minicpm_o_tarkh && active_drafter_flag == Some("--dspark") {
        cli_args.push("--dspark-q4".into());
        cli_args.push("--dspark-k".into());
        cli_args.push("3".into());
        cli_args.push("--dspark-pmin".into());
        cli_args.push("0.55".into());
    } else if is_tarkh && active_drafter_is_pack {
        if is_nanbeige_tarkh && active_drafter_flag == Some("--dflash2") {
            // Nanbeige DFLASH-2 MUST use output tap (matching EngineProcess.kt & quanta_c_api.cpp)
            cli_args.push("--draft-tap".into());
            cli_args.push("output".into());
            cli_args.push("--spec-k".into());
            cli_args.push("7".into());
            cli_args.push("--draft-conf".into());
            cli_args.push("0.55".into());
            cli_args.push("--df2-vocab".into());
            cli_args.push("8192".into());
        } else if is_minicpm5_tarkh && active_drafter_flag == Some("--eagle3") {
            cli_args.push("--spec-tree".into());
            cli_args.push("--tree-max-nodes".into());
            cli_args.push(if cfg!(target_arch = "aarch64") { "4" } else { "5" }.into());
            cli_args.push("--spec-k".into());
            cli_args.push(if cfg!(target_arch = "aarch64") { "3" } else { "4" }.into());
        } else if is_minicpm5_tarkh && active_drafter_flag == Some("--dflash2") {
            cli_args.push("--spec-k".into());
            cli_args.push("4".into());
            cli_args.push("--draft-conf".into());
            cli_args.push("0.45".into());
            cli_args.push("--df2-vocab".into());
            cli_args.push("12288".into());
        } else if is_qwen4_tarkh && active_drafter_flag == Some("--dflash2") {
            cli_args.push("--spec-k".into());
            cli_args.push("7".into());
            cli_args.push("--draft-conf".into());
            cli_args.push("0.35".into());
        } else if is_minicpm_o_tarkh && active_drafter_flag == Some("--dflash2") {
            cli_args.push("--spec-k".into());
            cli_args.push("4".into());
            cli_args.push("--draft-conf".into());
            cli_args.push("0.35".into());
        } else if is_inkling_tarkh && active_drafter_flag == Some("--dflash2") {
            cli_args.push("--spec-k".into());
            cli_args.push("7".into());
            cli_args.push("--draft-conf".into());
            cli_args.push("0.35".into());
        }
    }

    let mut active_mmproj = String::new();
    if let Some(ref mm) = companions.mmproj {
        let p_str = mm.to_string_lossy().into_owned();
        cli_args.push("--mmproj".into());
        cli_args.push(p_str.clone());
        active_mmproj = p_str;
    }
    if let Some(ref pf) = companions.prefetch {
        cli_args.push("--prefetch-pred".into());
        cli_args.push(pf.to_string_lossy().into_owned());
    }
    if let Some(ref ple) = companions.ple {
        cli_args.push("--ple-file".into());
        cli_args.push(ple.to_string_lossy().into_owned());
    }
    let is_baked_abliterated =
        model_low.contains("abliterated") || model_low.contains("uncensored");
    if !is_baked_abliterated {
        if let Some(ref st) = companions.steer {
            cli_args.push("--steer".into());
            cli_args.push(st.to_string_lossy().into_owned());
        }
    }

    (cli_args, active_drafter, active_mmproj)
}

fn resolve_local_model_for_benchmark(
    cfg: &AppConfig,
    req_path: Option<&str>,
    req_basename: Option<&str>,
) -> Result<(PathBuf, String), (u16, String)> {
    let (_dirs, bundles) =
        models::scan_local_bundles(&cfg.models_dir, &cfg.workspace, &cfg.quanta_model);
    let mut candidates: Vec<PathBuf> = bundles
        .into_iter()
        .map(|b| PathBuf::from(b.primary_path))
        .collect();
    if !cfg.quanta_model.trim().is_empty() {
        let qp = PathBuf::from(cfg.quanta_model.trim());
        if qp.is_file() && !candidates.iter().any(|c| c == &qp) {
            candidates.push(qp);
        }
    }

    if let Some(raw_p) = req_path.map(str::trim).filter(|s| !s.is_empty()) {
        let target_canon = fs::canonicalize(raw_p).ok();
        let target_base = benchmarks::basename_only(raw_p);
        for cand in &candidates {
            if cand.to_string_lossy() == raw_p {
                let base = benchmarks::basename_only(&cand.to_string_lossy());
                return Ok((cand.clone(), base));
            }
            if let (Some(tc), Ok(cc)) = (target_canon.as_ref(), fs::canonicalize(cand)) {
                if tc == &cc {
                    let base = benchmarks::basename_only(&cand.to_string_lossy());
                    return Ok((cand.clone(), base));
                }
            }
        }
        for cand in &candidates {
            let base = benchmarks::basename_only(&cand.to_string_lossy());
            if !target_base.is_empty() && base.eq_ignore_ascii_case(&target_base) {
                return Ok((cand.clone(), base));
            }
        }
        return Err((
            404,
            format!(
                "Model path is not an installed local bundle in configured model directories: {}",
                target_base
            ),
        ));
    }

    if let Some(raw_b) = req_basename.map(str::trim).filter(|s| !s.is_empty()) {
        let want = benchmarks::basename_only(raw_b);
        for cand in &candidates {
            let base = benchmarks::basename_only(&cand.to_string_lossy());
            if base.eq_ignore_ascii_case(&want) {
                return Ok((cand.clone(), base));
            }
        }
        return Err((
            404,
            format!("Local model bundle not found for benchmark: {}", want),
        ));
    }

    Err((400, "Provide model_path or model_basename".into()))
}

fn trigger_model_benchmark(
    state: Arc<AppState>,
    req_path: Option<String>,
    req_basename: Option<String>,
    is_auto: bool,
) -> Result<Json, (u16, String)> {
    let cfg = state.cfg.lock().unwrap().clone();
    let (model_path, model_basename) =
        resolve_local_model_for_benchmark(&cfg, req_path.as_deref(), req_basename.as_deref())?;

    if state.active_generations.load(Ordering::Acquire) > 0 {
        return Err((
            409,
            "Engine is currently generating; retry benchmark when idle.".into(),
        ));
    }

    let raw_bin = if !cfg.quanta_bin.trim().is_empty() {
        cfg.quanta_bin.clone()
    } else {
        default_quanta_bin_path()
    };
    let validated_bin = validate_quanta_bin(&raw_bin)?;

    let quanta_alive = state
        .quanta_proc
        .lock()
        .map(|mut qp| is_proc_alive(&mut qp))
        .unwrap_or(false);
    let same_loaded_model = quanta_alive && !cfg.quanta_model.trim().is_empty() && {
        let loaded_base = benchmarks::basename_only(&cfg.quanta_model);
        loaded_base.eq_ignore_ascii_case(&model_basename)
            || fs::canonicalize(&cfg.quanta_model)
                .ok()
                .zip(fs::canonicalize(&model_path).ok())
                .map(|(a, b)| a == b)
                .unwrap_or(false)
    };

    // Guard RAM headroom when a local managed quanta_core server is already resident.
    let snap = state.telemetry.snapshot();
    let model_bytes = infer_model_file_bytes(&model_path.to_string_lossy()).unwrap_or(0);
    let is_tarkh_moe = model_basename.to_ascii_lowercase().ends_with(".tarkh");
    let est_resident_mib = if model_bytes > 0 {
        let mib = (model_bytes as f64) / (1024.0 * 1024.0);
        if is_tarkh_moe { mib * 0.45 } else { mib }
    } else {
        2048.0
    };
    let tight_ram_with_server = quanta_alive
        && snap.ram_avail_mib > 0
        && (snap.ram_avail_mib as f64) < (est_resident_mib + 1536.0);
    if tight_ram_with_server && !same_loaded_model {
        return Err((
            409,
            "Not enough free RAM while local engine is running another model; stop the local engine first to benchmark this model.".into(),
        ));
    }
    let use_live_server_bench = tight_ram_with_server && same_loaded_model && cfg.mode == "quanta";

    let logs_dir = {
        let mut bm = state.bench_manager.lock().unwrap();
        if bm.shutting_down {
            return Err((503, "server_shutting_down".into()));
        }
        if let Some(ref running) = bm.running_model {
            return Err((
                409,
                format!("Benchmark already running for {}", running),
            ));
        }
        bm.running_model = Some(model_basename.clone());
        bm.last_error = None;
        bm.logs_dir.clone()
    };

    let state_bg = Arc::clone(&state);
    let logs_dir_bg = logs_dir.clone();
    let model_path_str = model_path.to_string_lossy().into_owned();
    let model_base_bg = model_basename.clone();
    let (eff_threads, _duty_pct) = cfg.effective_governor();
    let norm_pm = AppConfig::normalize_power_mode(&cfg.power_mode);
    let kv_k8v4 = cfg.kv_k8v4;

    thread::spawn(move || {
        let run_result: Result<(benchmarks::ModelBenchmarkRecord, String), String> = if use_live_server_bench {
            match run_live_benchmark(&state_bg, 48) {
                Ok(j) => {
                    let decode_tps = j
                        .get("tok_per_sec")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0);
                    let prefill_tps = j
                        .get("prefill_tps")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0);
                    let ttft_ms = j
                        .get("ttft_ms")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0);
                    let peak_temp_c = j
                        .get("temp_peak_c")
                        .and_then(|x| x.as_f64())
                        .filter(|v| v.is_finite() && *v > 0.0);
                    let spec_mean_len = j
                        .get("spec_mean_len")
                        .and_then(|x| x.as_f64())
                        .filter(|v| v.is_finite() && *v > 0.0);
                    let spec_mode = state_bg
                        .quanta_proc
                        .lock()
                        .ok()
                        .and_then(|qp| qp.active_spec_mode.clone())
                        .unwrap_or_else(|| "none".to_string());
                    let hw = state_bg.telemetry.snapshot();
                    let device = hw
                        .device_model
                        .clone()
                        .unwrap_or_else(|| hw.cpu_model.clone());
                    if decode_tps <= 0.0 {
                        Err("Live server benchmark returned 0 tok/s".into())
                    } else {
                        let rec = benchmarks::ModelBenchmarkRecord {
                            model_basename: model_base_bg.clone(),
                            decode_tps: round2_f64(decode_tps),
                            prefill_tps: round2_f64(prefill_tps),
                            ttft_ms: round1_f64(ttft_ms),
                            peak_temp_c: peak_temp_c.map(round1_f64),
                            spec_mode,
                            spec_mean_len: spec_mean_len.map(round2_f64),
                            threads: eff_threads,
                            device,
                            measured_at_utc: benchmarks::now_utc_iso8601(),
                            log_file: String::new(),
                        };
                        let raw_log = format!(
                            "[tarkh-desktop] live-server benchmark (shared resident RAM)\n=== TARKH_BENCH_REPORT_V2_JSON ===\n{}\n=== END_TARKH_BENCH_REPORT ===\n",
                            j.encode()
                        );
                        Ok((rec, raw_log))
                    }
                }
                Err((_, msg)) => Err(msg),
            }
        } else {
            let companions = models::detect_companions_for_model(Path::new(&model_path_str));
            let cli_args = benchmarks::build_short_bench_cli_args(
                &model_path_str,
                eff_threads,
                &norm_pm,
                kv_k8v4,
                &companions,
            );
            let spawn_res = Command::new(&validated_bin)
                .args(&cli_args)
                .env("QUANTA_POWER_PROFILE", &norm_pm)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn();
            match spawn_res {
                Err(e) => Err(format!("failed spawning quanta_core --bench-report: {}", e)),
                Ok(mut ch) => {
                    let out_reader = ch.stdout.take().map(|p| spawn_capped_reader(p, 262_144));
                    let err_reader = ch.stderr.take().map(|p| spawn_capped_reader(p, 65_536));
                    let child_slot = Arc::new(Mutex::new(Some(ch)));
                    {
                        let mut bm = state_bg.bench_manager.lock().unwrap();
                        if bm.shutting_down {
                            if let Ok(mut g) = child_slot.lock() {
                                if let Some(mut c) = g.take() {
                                    let _ = c.kill();
                                    let _ = c.wait();
                                }
                            }
                        } else {
                            bm.active_child = Some(Arc::clone(&child_slot));
                        }
                    }

                    let deadline = Instant::now() + Duration::from_secs(180);
                    let wait_res = loop {
                        if signal_guard::shutdown_requested()
                            || state_bg
                                .bench_manager
                                .lock()
                                .map(|b| b.shutting_down)
                                .unwrap_or(true)
                        {
                            if let Ok(mut g) = child_slot.lock() {
                                if let Some(mut c) = g.take() {
                                    let _ = c.kill();
                                    let _ = c.wait();
                                }
                            }
                            break Err("Benchmark interrupted by shutdown".to_string());
                        }
                        let step = {
                            let mut g = child_slot.lock().unwrap();
                            match g.as_mut() {
                                Some(c) => match c.try_wait() {
                                    Ok(Some(st)) => {
                                        *g = None;
                                        Some(Ok(st))
                                    }
                                    Ok(None) => None,
                                    Err(e) => {
                                        *g = None;
                                        Some(Err(e.to_string()))
                                    }
                                },
                                None => Some(Err("Benchmark cancelled".to_string())),
                            }
                        };
                        if let Some(done) = step {
                            break done;
                        }
                        if Instant::now() >= deadline {
                            if let Ok(mut g) = child_slot.lock() {
                                if let Some(mut c) = g.take() {
                                    let _ = c.kill();
                                    let _ = c.wait();
                                }
                            }
                            break Err("quanta_core --bench-report timed out after 180s".to_string());
                        }
                        thread::sleep(Duration::from_millis(100));
                    };

                    if let Ok(mut bm) = state_bg.bench_manager.lock() {
                        bm.active_child = None;
                    }
                    let stdout_s = out_reader
                        .and_then(|h| h.join().ok())
                        .map(|(b, _)| String::from_utf8_lossy(&b).into_owned())
                        .unwrap_or_default();
                    let stderr_s = err_reader
                        .and_then(|h| h.join().ok())
                        .map(|(b, _)| String::from_utf8_lossy(&b).into_owned())
                        .unwrap_or_default();
                    let mut combined = String::new();
                    if !stdout_s.is_empty() {
                        combined.push_str(&stdout_s);
                    }
                    if !stderr_s.is_empty() {
                        if !combined.is_empty() && !combined.ends_with('\n') {
                            combined.push('\n');
                        }
                        combined.push_str("--- stderr ---\n");
                        combined.push_str(&stderr_s);
                    }

                    match wait_res {
                        Err(e) => Err(e),
                        Ok(st) if !st.success() => Err(if stderr_s.trim().is_empty() {
                            format!("quanta_core --bench-report exited with {}", st)
                        } else {
                            tail_utf8(stderr_s.trim(), 240)
                        }),
                        Ok(_) => benchmarks::parse_bench_report_output(&stdout_s, &model_base_bg)
                            .or_else(|_| benchmarks::parse_bench_report_output(&combined, &model_base_bg))
                            .map(|rec| (rec, combined)),
                    }
                }
            }
        };

        match run_result {
            Ok((mut rec, raw_log)) => {
                match benchmarks::save_benchmark_record(&logs_dir_bg, &mut rec, &raw_log) {
                    Ok(_) => {
                        if let Ok(mut bm) = state_bg.bench_manager.lock() {
                            bm.records.insert(rec.model_basename.clone(), rec);
                            bm.last_completed_model = Some(model_base_bg.clone());
                            bm.last_error = None;
                            bm.running_model = None;
                            bm.active_child = None;
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "[tarkh-desktop] benchmark save failed ({}): {}",
                            model_base_bg, e
                        );
                        if let Ok(mut bm) = state_bg.bench_manager.lock() {
                            bm.last_error = Some(e);
                            bm.running_model = None;
                            bm.active_child = None;
                        }
                    }
                }
            }
            Err(e) => {
                if !is_auto {
                    eprintln!(
                        "[tarkh-desktop] benchmark failed ({}): {}",
                        model_base_bg, e
                    );
                }
                if let Ok(mut bm) = state_bg.bench_manager.lock() {
                    bm.last_error = Some(e);
                    bm.running_model = None;
                    bm.active_child = None;
                }
            }
        }
    });

    Ok(Json::obj(vec![
        ("ok", Json::Bool(true)),
        ("status", Json::Str("started".into())),
        ("model_basename", Json::Str(model_basename)),
        ("logs_dir", Json::Str(logs_dir.to_string_lossy().into_owned())),
    ]))
}

fn handle_client(mut stream: TcpStream, state: Arc<AppState>, gateway_only: bool) {
    let req = match http::read_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    let (bind_host, configured_port) = {
        let cfg = state.cfg.lock().unwrap();
        (cfg.bind_host.clone(), cfg.ui_port)
    };
    let (local_ip, listen_port) = match stream.local_addr() {
        Ok(addr) => (Some(addr.ip()), addr.port()),
        Err(_) => (None, configured_port),
    };

    // 1. Host header validation on EVERY incoming request (DNS rebinding guard)
    let host_hdr = req.headers.get("host").map(|s| s.as_str());
    if !is_valid_host_header(host_hdr, listen_port, &bind_host, local_ip) {
        let _ = http::write_json(
            &mut stream,
            403,
            r#"{"error":"forbidden","message":"Invalid Host header (DNS rebinding blocked)"}"#,
        );
        return;
    }
    let validated_host = host_hdr.unwrap_or("");

    // 2. Origin header validation (strictly same-origin; rejects cross-origin & sandboxed `null` origins)
    let origin_hdr = req.headers.get("origin").map(|s| s.as_str());
    if let Some(orig) = origin_hdr {
        if !is_same_origin(orig, validated_host, listen_port) {
            let _ = http::write_json(
                &mut stream,
                403,
                r#"{"error":"forbidden","message":"Cross-origin request blocked"}"#,
            );
            return;
        }
    }

    // 3. OPTIONS preflight: allow ONLY exact same-origin, otherwise 403 Forbidden (NEVER ACAO: *)
    if req.method == "OPTIONS" {
        if let Some(orig) = origin_hdr {
            if is_same_origin(orig, validated_host, listen_port) {
                let _ = http::write_preflight_same_origin(&mut stream, orig.trim());
                return;
            }
        }
        let _ = http::write_json(
            &mut stream,
            403,
            r#"{"error":"forbidden","message":"Cross-origin preflight blocked"}"#,
        );
        return;
    }

    // 4. Sec-Fetch-Site validation on mutating requests (CSRF guard)
    if is_mutating_method(&req.method) {
        let sfs = req.headers.get("sec-fetch-site").map(|s| s.as_str());
        if !is_valid_sec_fetch_site(sfs) {
            let _ = http::write_json(
                &mut stream,
                403,
                r#"{"error":"forbidden","message":"Cross-site mutating request blocked"}"#,
            );
            return;
        }
    }

    let is_loopback_bind = is_loopback_bind_host(&bind_host);

    // 5. Embedded Swiss-Monochrome Desktop UI & Official Tarkh Favicon (GET & HEAD)
    if !gateway_only && (req.method == "GET" || req.method == "HEAD") {
        let is_head = req.method == "HEAD";
        if req.path == "/" || req.path == "/index.html" {
            // Only inject per-launch session_token on loopback binds; on non-loopback LAN binds,
            // leave empty so remote browsers must authenticate with the Bearer --server-token.
            let injected_tok = if is_loopback_bind {
                state.session_token.as_str()
            } else {
                ""
            };
            let rendered_html = INDEX_HTML.replace("__TARKH_SESSION_TOKEN__", injected_tok);
            let _ = http::write_response_with_headers(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                rendered_html.as_bytes(),
                is_head,
                Some("no-store"),
                &[("Content-Security-Policy", http::MAIN_PAGE_CSP)],
            );
            return;
        }
        if req.path == "/favicon.svg" || req.path == "/favicon.ico" {
            let _ = http::write_response_ext(
                &mut stream,
                200,
                "OK",
                "image/svg+xml; charset=utf-8",
                FAVICON_SVG.as_bytes(),
                is_head,
                Some("public, max-age=86400"),
            );
            return;
        }
    }

    // 6. Lightweight gateway /health probe (dedicated gateway port only)
    if gateway_only && req.path == "/health" {
        let cfg = state.cfg.lock().unwrap().clone();
        let body = Json::obj(vec![
            ("status", Json::Str("ok".into())),
            ("gateway", Json::Str("tarkh-desktop".into())),
            ("backend", Json::Str(cfg.backend_url)),
        ])
        .encode();
        let _ = http::write_json(&mut stream, 200, &body);
        return;
    }

    // 7. UNIFIED AUTHENTICATION GATE (BEFORE /v1/*, /tarkh/*, AND /api/*!)
    let auth_hdr = req.headers.get("authorization").map(|s| s.as_str());
    let session_hdr = req
        .headers
        .get("x-tarkh-session")
        .or_else(|| req.headers.get("x-tarkh-token"))
        .map(|s| s.as_str());
    let has_valid_session = check_session_token(&state.session_token, session_hdr);
    let has_valid_bearer = check_bearer_match(state.api_auth_token.as_deref(), auth_hdr);
    let is_proxy_route = req.path.starts_with("/v1/") || req.path.starts_with("/tarkh/");
    let is_api_route = req.path.starts_with("/api/");

    if is_proxy_route {
        // Non-loopback LAN bind: MUST authenticate /v1/* and /tarkh/* BEFORE proxying or injecting backend API key!
        if !is_loopback_bind && !(has_valid_bearer || has_valid_session) {
            let err = Json::obj(vec![
                ("error", Json::Str("unauthorized".into())),
                ("auth_required", Json::Bool(true)),
                (
                    "message",
                    Json::Str("Bearer token or X-Tarkh-Session required for /v1/* and /tarkh/* on non-loopback bind".into()),
                ),
            ])
            .encode();
            let _ = http::write_json(&mut stream, 401, &err);
            return;
        }

        let cfg = state.cfg.lock().unwrap().clone();
        let _active_gen_guard = if req.path.starts_with("/v1/chat/completions")
            || req.path.starts_with("/v1/completions")
            || req.path.starts_with("/v1/duplex/unit")
        {
            Some(ActiveGenGuard::acquire(&state.active_generations))
        } else {
            None
        };
        state.req_count.fetch_add(1, Ordering::Relaxed);
        let is_pair_route = req.path.starts_with("/tarkh/pair/");
        // Never leak the desktop's own LAN server token upstream, and don't inject stale api_key into pairing routes
        let upstream_key = if is_pair_route { "" } else { cfg.api_key.as_str() };
        let client_auth = if is_pair_route || has_valid_bearer {
            None
        } else {
            auth_hdr
        };
        match http::proxy_stream(
            &mut stream,
            &cfg.backend_url,
            upstream_key,
            &req.method,
            &req.raw_target,
            &req.body,
            client_auth,
        ) {
            Ok(stats) => {
                if stats.ttft_ms > 0 {
                    state.last_ttft_ms.store(stats.ttft_ms, Ordering::Relaxed);
                }
            }
            Err(e) => {
                let err = Json::obj(vec![(
                    "error",
                    Json::obj(vec![
                        ("message", Json::Str(e)),
                        ("type", Json::Str("tarkh_gateway_error".into())),
                    ]),
                )])
                .encode();
                let _ = http::write_json(&mut stream, 502, &err);
            }
        }
        return;
    }

    if gateway_only {
        let _ = http::write_json(&mut stream, 404, r#"{"error":"gateway only serves /v1/* and /health"}"#);
        return;
    }

    // 8. Desktop Workspace & Control Plane APIs: require per-launch X-Tarkh-Session (or valid Bearer server_token) EVEN on loopback!
    if is_api_route && !(has_valid_session || has_valid_bearer) {
        let err = if !is_loopback_bind {
            Json::obj(vec![
                ("error", Json::Str("unauthorized".into())),
                ("auth_required", Json::Bool(true)),
                (
                    "message",
                    Json::Str("Bearer token or X-Tarkh-Session required for /api/* on non-loopback bind".into()),
                ),
            ])
        } else {
            Json::obj(vec![
                ("error", Json::Str("unauthorized".into())),
                ("session_required", Json::Bool(true)),
                (
                    "message",
                    Json::Str("Valid X-Tarkh-Session token required for /api/*".into()),
                ),
            ])
        };
        let _ = http::write_json(&mut stream, 401, &err.encode());
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/status") => {
            let cfg = state.cfg.lock().unwrap().clone();
            let probe = probe_backend_connection(&cfg.backend_url, &cfg.api_key);
            let is_ready = probe.state == ConnectionState::Ready;
            let probe_spec_mode = probe
                .health_json
                .as_ref()
                .and_then(|h| h.get("spec_mode"))
                .and_then(|x| x.as_str())
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
                .map(|s| s.to_string());
            let probe_spec_auto = probe
                .health_json
                .as_ref()
                .and_then(|h| h.get("spec_auto"))
                .and_then(|x| x.as_bool());
            if let Ok(mut guard) = state.engine_health.lock() {
                guard.backend_url = cfg.backend_url.clone();
                guard.online = is_ready;
                if let Some(hj) = probe.health_json {
                    if guard.data.is_none()
                        || guard
                            .last_probe
                            .map(|t| t.elapsed() > Duration::from_millis(800))
                            .unwrap_or(true)
                    {
                        guard.data = Some(hj);
                        guard.last_probe = Some(Instant::now());
                    }
                }
            }
            let (quanta_running, quanta_has_mmproj, quanta_spec_mode, quanta_spec_auto, quanta_log) = {
                let mut qp = state.quanta_proc.lock().unwrap();
                let alive = is_proc_alive(&mut qp);
                let has_mm = alive && qp.has_mmproj;
                let sm = if alive { qp.active_spec_mode.clone() } else { None };
                let sa = alive && qp.spec_auto;
                let log = qp.log.lock().map(|g| g.as_string()).unwrap_or_default();
                (alive, has_mm, sm, sa, log)
            };
            let resolved_spec_mode = probe_spec_mode.or(quanta_spec_mode);
            let resolved_spec_auto = if resolved_spec_mode.is_some() {
                probe_spec_auto.unwrap_or(quanta_spec_auto)
            } else {
                false
            };
            let (bt_running, bt_log) = {
                let mut bt = state.bt_proc.lock().unwrap();
                let alive = is_proc_alive(&mut bt);
                let log = bt.log.lock().map(|g| g.as_string()).unwrap_or_default();
                (alive, log)
            };
            let wd = state.usb_watchdog.lock().unwrap().clone();
            let (eff_threads, eff_duty_pct) = cfg.effective_governor();
            let gw_port = cfg.gateway_port.unwrap_or(cfg.ui_port);
            let snap_mem = state.telemetry.snapshot();
            let kv_budget = compute_kv_ram_budget(
                snap_mem.ram_total_mib,
                &cfg.quanta_model,
                cfg.kv_k8v4,
                cfg.ram_reserve_mib,
                false,
            );
            let hot_ctx = cfg.quanta_ctx.min(kv_budget.max_safe_ram_ctx);
            let est_kv_mib = (kv_budget.kv_mib_for_ctx(hot_ctx) * 10.0).round() / 10.0;
            let est_weights_mib = (kv_budget.active_weights_mib * 10.0).round() / 10.0;
            let est_free_mib = ((snap_mem.ram_total_mib as f64
                - kv_budget.os_reserve_mib
                - kv_budget.active_weights_mib
                - est_kv_mib)
                .max(0.0)
                * 10.0)
                .round()
                / 10.0;
            let active_ctx = probe.active_ctx.unwrap_or(cfg.quanta_ctx);
            let local_mmproj_vision = is_ready
                && cfg.mode == "quanta"
                && quanta_running
                && quanta_has_mmproj
                && probe.explicit_vision != Some(false);
            let mut models_meta = probe.models_meta;
            if local_mmproj_vision && probe.explicit_vision.is_none() {
                for m in &mut models_meta {
                    if let Json::Obj(map) = m {
                        map.insert("supports_vision".to_string(), Json::Bool(true));
                    }
                }
            }
            let vision_active = models_meta.iter().any(|m| {
                m.get("supports_vision")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            }) || probe.explicit_vision == Some(true)
                || local_mmproj_vision;
            let has_api_key = !cfg.api_key.trim().is_empty();
            let api_key_hint = mask_api_key(&cfg.api_key);

            let out = Json::obj(vec![
                ("connection_state", Json::Str(probe.state.as_str().into())),
                ("health_note", Json::Str(probe.health_note)),
                ("mode", Json::Str(cfg.mode)),
                ("backend_url", Json::Str(cfg.backend_url)),
                ("vision_active", Json::Bool(vision_active)),
                ("has_api_key", Json::Bool(has_api_key)),
                ("api_key_hint", Json::Str(api_key_hint)),
                ("api_auth_required", Json::Bool(state.api_auth_token.is_some())),
                ("usb_no_auth", Json::Bool(false)),
                ("usb_auto_reconnect", Json::Bool(cfg.usb_auto_reconnect)),
                ("usb_phone_port", Json::Num(cfg.usb_phone_port as f64)),
                ("usb_watchdog_status", Json::Str(wd.status)),
                ("usb_watchdog_attempts", Json::Num(wd.attempts as f64)),
                ("usb_watchdog_reconnects", Json::Num(wd.reconnects as f64)),
                ("workspace", Json::Str(cfg.workspace.to_string_lossy().into_owned())),
                ("workspace_display", Json::Str(home_tilde_path(&cfg.workspace))),
                ("ui_port", Json::Num(cfg.ui_port as f64)),
                ("gateway_url", Json::Str(format!("http://127.0.0.1:{}/v1", gw_port))),
                ("models", Json::Arr(probe.models)),
                ("models_meta", Json::Arr(models_meta)),
                ("active_ctx", Json::Num(active_ctx as f64)),
                ("quanta_running", Json::Bool(quanta_running)),
                ("quanta_bin", Json::Str(cfg.quanta_bin)),
                ("quanta_model", Json::Str(cfg.quanta_model)),
                ("quanta_drafter", Json::Str(cfg.quanta_drafter)),
                (
                    "spec_mode",
                    resolved_spec_mode.map(Json::Str).unwrap_or(Json::Null),
                ),
                ("spec_auto", Json::Bool(resolved_spec_auto)),
                ("quanta_threads", Json::Num(cfg.quanta_threads as f64)),
                ("quanta_eff_threads", Json::Num(eff_threads as f64)),
                ("quanta_eff_duty_pct", Json::Num(eff_duty_pct as f64)),
                ("quanta_ctx", Json::Num(cfg.quanta_ctx as f64)),
                ("quanta_log", Json::Str(quanta_log)),
                ("power_mode", Json::Str(cfg.power_mode)),
                ("cpu_cap_pct", Json::Num(cfg.cpu_cap_pct as f64)),
                ("ram_reserve_mib", Json::Num(cfg.ram_reserve_mib as f64)),
                ("kv_k8v4", Json::Bool(cfg.kv_k8v4)),
                ("allow_ssd_kv_offload", Json::Bool(cfg.allow_ssd_kv_offload)),
                ("kv_spill_dir", Json::Str(cfg.kv_spill_dir)),
                ("kv_cache_dir", Json::Str(cfg.kv_cache_dir.clone())),
                (
                    "effective_kv_cache_dir",
                    Json::Str(
                        AppState::effective_kv_cache_dir(&cfg.kv_cache_dir)
                            .to_string_lossy()
                            .into_owned(),
                    ),
                ),
                ("max_safe_ram_ctx", Json::Num(kv_budget.max_safe_ram_ctx as f64)),
                ("model_max_ctx", Json::Num(kv_budget.model_max_ctx as f64)),
                ("kv_bytes_per_tok", Json::Num(kv_budget.kv_bytes_per_tok as f64)),
                ("est_weights_mib", Json::Num(est_weights_mib)),
                ("est_kv_mib", Json::Num(est_kv_mib)),
                ("est_os_reserve_mib", Json::Num((kv_budget.os_reserve_mib * 10.0).round() / 10.0)),
                ("est_avail_kv_mib", Json::Num((kv_budget.avail_kv_mib * 10.0).round() / 10.0)),
                ("est_free_headroom_mib", Json::Num(est_free_mib)),
                ("ram_total_mib", Json::Num(snap_mem.ram_total_mib as f64)),
                ("codec", Json::Str(cfg.codec)),
                ("models_dir", Json::Str(cfg.models_dir)),
                ("bt_running", Json::Bool(bt_running)),
                ("bt_target", Json::Str(cfg.bt_target)),
                ("bt_log", Json::Str(bt_log)),
                ("searxng_url", Json::Str(cfg.searxng_url)),
                ("auto_compact", Json::Bool(cfg.auto_compact)),
                (
                    "auto_bench_after_download",
                    Json::Bool(cfg.auto_bench_after_download),
                ),
                ("live_console_stats", Json::Bool(cfg.live_console_stats)),
                (
                    "benchmarks_dir",
                    Json::Str(
                        state
                            .bench_manager
                            .lock()
                            .map(|bm| bm.logs_dir.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                    ),
                ),
                ("desktop_version", Json::Str(env!("CARGO_PKG_VERSION").into())),
                ("os", Json::Str(std::env::consts::OS.into())),
                ("lan_share", state.lan_gateway.status_json()),
                ("req_count", Json::Num(state.req_count.load(Ordering::Relaxed) as f64)),
                ("last_ttft_ms", Json::Num(state.last_ttft_ms.load(Ordering::Relaxed) as f64)),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("POST", "/api/probe") => {
            let cfg = state.cfg.lock().unwrap().clone();
            let mut target_url = cfg.backend_url.clone();
            let mut explicit_key: Option<String> = None;
            let mut clear_key = false;
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(u) = j.get("backend_url").and_then(|x| x.as_str()) {
                        if !u.trim().is_empty() {
                            target_url = u.trim().trim_end_matches('/').to_string();
                        }
                    }
                    if j.get("clear_api_key").and_then(|x| x.as_bool()) == Some(true) {
                        clear_key = true;
                    } else if let Some(k) = j.get("api_key").and_then(|x| x.as_str()) {
                        if !k.trim().is_empty() {
                            explicit_key = Some(k.trim().to_string());
                        }
                    }
                }
            }
            // Never leak the current host's api_key when probing a different origin/host!
            let target_key = if clear_key {
                String::new()
            } else if let Some(k) = explicit_key {
                k
            } else {
                cfg.key_for_origin(&target_url)
            };
            let probe = probe_backend_connection(&target_url, &target_key);
            let out = Json::obj(vec![
                ("ok", Json::Bool(probe.state == ConnectionState::Ready)),
                ("connection_state", Json::Str(probe.state.as_str().into())),
                ("health_note", Json::Str(probe.health_note)),
                ("backend_url", Json::Str(target_url)),
                ("models", Json::Arr(probe.models)),
                ("models_meta", Json::Arr(probe.models_meta)),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("GET", "/api/engine/logs") => {
            let (running, pid, lines, log) = {
                let mut qp = state.quanta_proc.lock().unwrap();
                let pid = proc_pid_if_alive(&mut qp);
                let (lines, log) = qp
                    .log
                    .lock()
                    .map(|g| (g.lines_vec(), g.as_string()))
                    .unwrap_or_default();
                (pid.is_some(), pid, lines, log)
            };
            let line_count = lines.len();
            let out = Json::obj(vec![
                ("running", Json::Bool(running)),
                ("pid", pid.map(|p| Json::Num(p as f64)).unwrap_or(Json::Null)),
                ("line_count", Json::Num(line_count as f64)),
                ("lines", Json::Arr(lines.into_iter().map(Json::Str).collect())),
                ("log", Json::Str(log)),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("GET", "/api/steer") => {
            let cfg = state.cfg.lock().unwrap().clone();
            if let Err(e) = http::proxy_stream(
                &mut stream,
                &cfg.backend_url,
                &cfg.api_key,
                "GET",
                "/v1/tarkh/steer",
                &[],
                None,
            ) {
                let _ = http::write_json(
                    &mut stream,
                    200,
                    &Json::obj(vec![
                        ("available", Json::Bool(false)),
                        ("enabled", Json::Bool(false)),
                        ("error", Json::Str(e)),
                    ])
                    .encode(),
                );
            }
        }

        ("POST", "/api/steer") => {
            let cfg = state.cfg.lock().unwrap().clone();
            if let Err(e) = http::proxy_stream(
                &mut stream,
                &cfg.backend_url,
                &cfg.api_key,
                "POST",
                "/v1/tarkh/steer",
                &req.body,
                Some("application/json"),
            ) {
                let _ = http::write_json(
                    &mut stream,
                    502,
                    &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode(),
                );
            }
        }

        ("GET", "/api/telemetry") => {
            if req.query.get("live").map(|v| v == "1" || v == "true").unwrap_or(false) {
                state.telemetry.mark_fast_mode();
            }
            let mut snap = state.telemetry.snapshot();
            let cfg = state.cfg.lock().unwrap().clone();
            let (quanta_running, quanta_pid, quanta_spec_mode, quanta_spec_auto, quanta_log) = {
                let mut qp = state.quanta_proc.lock().unwrap();
                let pid = proc_pid_if_alive(&mut qp);
                let alive = pid.is_some();
                let sm = if alive { qp.active_spec_mode.clone() } else { None };
                let sa = alive && qp.spec_auto;
                let log = qp.log.lock().map(|g| g.as_string()).unwrap_or_default();
                (alive, pid, sm, sa, log)
            };
            let quanta_rss_mib = quanta_pid.and_then(|p| telemetry::read_proc_rss_mib(Some(p)));
            let desktop_rss_mib = telemetry::read_proc_rss_mib(None);
            let (eff_threads, eff_duty_pct) = cfg.effective_governor();
            let kv_budget = compute_kv_ram_budget(
                snap.ram_total_mib,
                &cfg.quanta_model,
                cfg.kv_k8v4,
                cfg.ram_reserve_mib,
                cfg.allow_ssd_kv_offload,
            );
            let hot_ctx = cfg.quanta_ctx.min(kv_budget.max_safe_ram_ctx);
            let est_kv_mib = (kv_budget.kv_mib_for_ctx(hot_ctx) * 10.0).round() / 10.0;
            let est_weights_mib = (kv_budget.active_weights_mib * 10.0).round() / 10.0;
            let est_free_mib = ((snap.ram_total_mib as f64
                - kv_budget.os_reserve_mib
                - kv_budget.active_weights_mib
                - est_kv_mib)
                .max(0.0)
                * 10.0)
                .round()
                / 10.0;

            let (engine_online, engine_json) = get_or_refresh_engine_health(&state, &cfg.backend_url, &cfg.api_key);
            let ej = engine_json.as_ref();

            let eng_temp_c = json_num_opt(ej, "temp_c").filter(|v| (5.0..=130.0).contains(v));
            let eng_power_w = json_num_opt(ej, "power_w").filter(|v| (0.05..=1000.0).contains(v));
            if snap.temp_c.is_none() {
                snap.temp_c = eng_temp_c;
            }
            if snap.power_w.is_none() {
                if let Some(pw) = eng_power_w {
                    snap.power_w = Some(pw);
                    snap.power_source = "engine".into();
                }
            }

            let rss_mib = json_num_opt(ej, "rss_mib")
                .filter(|v| *v > 0.0)
                .or(quanta_rss_mib)
                .map(round1_f64);
            let kv_used = json_num_opt(ej, "kv_used").filter(|v| *v >= 0.0).map(|v| v.round());
            let kv_max = json_num_opt(ej, "kv_max")
                .filter(|v| *v > 0.0)
                .map(|v| v.round())
                .or_else(|| if quanta_running { Some(cfg.quanta_ctx as f64) } else { None });
            let kv_ram_mb = json_num_opt(ej, "kv_ram_mib")
                .or_else(|| json_num_opt(ej, "kv_ram_mb"))
                .filter(|v| *v >= 0.0)
                .or_else(|| {
                    kv_used.map(|u| {
                        let bpt = json_num_opt(ej, "kv_bytes_per_tok")
                            .filter(|v| *v > 0.0)
                            .unwrap_or(kv_budget.kv_bytes_per_tok as f64);
                        (u * bpt) / (1024.0 * 1024.0)
                    })
                })
                .map(round1_f64);
            let kv_spill_mb = json_num_opt(ej, "kv_spill_mib")
                .or_else(|| json_num_opt(ej, "kv_spill_mb"))
                .filter(|v| *v >= 0.0)
                .map(round1_f64);
            let merged_max_safe_ctx = json_num_opt(ej, "max_safe_ram_ctx")
                .filter(|v| *v > 0.0)
                .map(|v| v.round())
                .unwrap_or(kv_budget.max_safe_ram_ctx as f64);
            let kv_spill_enabled = json_bool_opt(ej, "kv_spill_enabled").unwrap_or(cfg.allow_ssd_kv_offload);
            let mflash_enabled = json_bool_opt(ej, "mflash_enabled");
            let mflash_hit_pct = json_num_opt(ej, "mflash_hit_pct")
                .filter(|v| (0.0..=100.0).contains(v))
                .map(round1_f64);
            let spec_acc = json_num_opt(ej, "spec_acc").filter(|v| *v >= 0.0).map(round1_f64);
            let spec_accepted = json_num_opt(ej, "spec_accepted").filter(|v| *v >= 0.0).map(|v| v.round());
            let spec_drafted = json_num_opt(ej, "spec_drafted").filter(|v| *v >= 0.0).map(|v| v.round());
            let spec_mean_len = json_num_opt(ej, "spec_mean_len")
                .filter(|v| *v > 0.0)
                .map(round2_f64);
            let majflt_decode = json_num_opt(ej, "majflt_decode")
                .filter(|v| *v >= 0.0)
                .map(|v| v.round());
            let ram_bw_gb_s = json_num_opt(ej, "ram_bw_gb_s")
                .filter(|v| *v > 0.0)
                .map(round2_f64);
            let expert_pool_mib = json_num_opt(ej, "expert_pool_mib")
                .filter(|v| *v >= 0.0)
                .map(round1_f64);
            let kv_prefix_cache_hit_pct = json_num_opt(ej, "kv_prefix_cache_hit_pct")
                .filter(|v| (0.0..=100.0).contains(v))
                .map(round1_f64);
            let isa = json_str_opt(ej, "isa")
                .unwrap_or_else(|| snap.isa_flags.first().cloned().unwrap_or_default());
            let threads = json_num_opt(ej, "threads")
                .filter(|v| *v > 0.0)
                .map(|v| v.round())
                .unwrap_or(eff_threads as f64);
            let cpu_duty_pct = json_num_opt(ej, "cpu_duty_pct")
                .filter(|v| *v > 0.0)
                .map(|v| v.round())
                .unwrap_or(eff_duty_pct as f64);
            let effective_duty_pct = json_num_opt(ej, "effective_duty_pct")
                .filter(|v| *v > 0.0)
                .map(|v| v.round())
                .unwrap_or(cpu_duty_pct);
            let laptop_guard_active = json_bool_opt(ej, "laptop_guard_active").unwrap_or(false);
            let thermal_throttle_events = json_num_opt(ej, "thermal_throttle_events")
                .filter(|v| *v >= 0.0)
                .map(|v| v.round())
                .unwrap_or(0.0);
            if json_bool_opt(ej, "is_laptop") == Some(true) {
                snap.is_laptop = true;
            }
            if snap.cpu_epp.is_none() {
                snap.cpu_epp = json_str_opt(ej, "cpu_epp").filter(|s| !s.is_empty());
            }
            let active_experts_per_layer = json_num_opt(ej, "active_experts_per_layer")
                .or_else(|| json_num_opt(ej, "active_experts"))
                .filter(|v| *v > 0.0)
                .map(round1_f64);
            let total_experts = json_num_opt(ej, "total_experts")
                .or_else(|| json_num_opt(ej, "n_experts"))
                .filter(|v| *v > 0.0)
                .map(|v| v.round());
            let engine_soc_name = json_str_opt(ej, "soc_name");
            let engine_device_model = json_str_opt(ej, "device_model");
            if snap.gpu_name.is_none() {
                snap.gpu_name = json_str_opt(ej, "gpu_name")
                    .filter(|g| !g.eq_ignore_ascii_case("none"));
            }
            let last_pp_tps = json_num_opt(ej, "last_pp_tps").filter(|v| *v > 0.0).map(round1_f64);
            let last_tg_tps = json_num_opt(ej, "last_tg_tps").filter(|v| *v > 0.0).map(round1_f64);
            let thermal_status = json_num_opt(ej, "thermalStatus")
                .or_else(|| json_num_opt(ej, "thermal_status"))
                .map(|v| v.round());
            let eng_throttled = json_bool_opt(ej, "thermal_throttled").unwrap_or(false);
            let (thermal_warn_c, thermal_crit_c, thermal_throttle_c) = resolve_thermal_thresholds(
                cfg!(any(target_arch = "x86_64", target_arch = "x86")),
                &cfg.mode,
                &isa,
                thermal_status,
            );
            snap.thermal_throttled = snap.thermal_throttled
                || eng_throttled
                || snap.temp_c.map(|t| t >= thermal_throttle_c).unwrap_or(false)
                || eng_temp_c.map(|t| t >= thermal_throttle_c).unwrap_or(false)
                || thermal_status.map(|s| s >= 2.0).unwrap_or(false);
            let spec_mode = json_str_opt(ej, "spec_mode")
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
                .or(quanta_spec_mode);
            let spec_auto = if spec_mode.is_some() {
                json_bool_opt(ej, "spec_auto").unwrap_or(quanta_spec_auto)
            } else {
                false
            };

            // Merge remote tethered phone battery telemetry when available (prefer remote phone if !quanta_running).
            let eng_battery_pct = json_num_opt(ej, "battery_pct")
                .or_else(|| json_num_opt(ej, "batteryLevel"))
                .filter(|v| (0.0..=100.0).contains(v));
            let eng_is_charging = json_bool_opt(ej, "is_charging")
                .or_else(|| json_bool_opt(ej, "isCharging"));
            let eng_battery_temp_c = json_num_opt(ej, "battery_temp_c")
                .or_else(|| json_num_opt(ej, "batteryTempC"))
                .filter(|v| (0.0..=90.0).contains(v));
            let eng_battery_watts = json_num_opt(ej, "battery_watts")
                .or_else(|| json_num_opt(ej, "batteryWatts"))
                .filter(|v| (0.01..=250.0).contains(v));
            if !quanta_running {
                if eng_battery_pct.is_some() { snap.battery_pct = eng_battery_pct; }
                if eng_is_charging.is_some() { snap.is_charging = eng_is_charging; }
                if eng_battery_temp_c.is_some() { snap.battery_temp_c = eng_battery_temp_c; }
                if eng_battery_watts.is_some() { snap.battery_watts = eng_battery_watts; }
            } else {
                if snap.battery_pct.is_none() { snap.battery_pct = eng_battery_pct; }
                if snap.is_charging.is_none() { snap.is_charging = eng_is_charging; }
                if snap.battery_temp_c.is_none() { snap.battery_temp_c = eng_battery_temp_c; }
                if snap.battery_watts.is_none() { snap.battery_watts = eng_battery_watts; }
            }

            let mut entries = snap.to_json_entries();
            entries.extend(vec![
                ("thermal_status", thermal_status.map(Json::Num).unwrap_or(Json::Null)),
                ("thermal_warn_c", Json::Num(thermal_warn_c)),
                ("thermal_crit_c", Json::Num(thermal_crit_c)),
                (
                    "spec_mode",
                    spec_mode.map(Json::Str).unwrap_or(Json::Null),
                ),
                ("spec_auto", Json::Bool(spec_auto)),
                ("engine_online", Json::Bool(engine_online)),
                ("quanta_running", Json::Bool(quanta_running)),
                (
                    "quanta_pid",
                    quanta_pid.map(|p| Json::Num(p as f64)).unwrap_or(Json::Null),
                ),
                (
                    "quanta_rss_mib",
                    quanta_rss_mib.map(Json::Num).unwrap_or(Json::Null),
                ),
                ("rss_mib", rss_mib.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_used", kv_used.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_max", kv_max.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_ram_mb", kv_ram_mb.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_ram_mib", kv_ram_mb.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_spill_mb", kv_spill_mb.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_spill_mib", kv_spill_mb.map(Json::Num).unwrap_or(Json::Null)),
                ("kv_spill_enabled", Json::Bool(kv_spill_enabled)),
                ("mflash_enabled", mflash_enabled.map(Json::Bool).unwrap_or(Json::Null)),
                ("mflash_hit_pct", mflash_hit_pct.map(Json::Num).unwrap_or(Json::Null)),
                ("spec_acc", spec_acc.map(Json::Num).unwrap_or(Json::Null)),
                ("spec_accepted", spec_accepted.map(Json::Num).unwrap_or(Json::Null)),
                ("spec_drafted", spec_drafted.map(Json::Num).unwrap_or(Json::Null)),
                ("spec_mean_len", spec_mean_len.map(Json::Num).unwrap_or(Json::Null)),
                ("majflt_decode", majflt_decode.map(Json::Num).unwrap_or(Json::Null)),
                ("ram_bw_gb_s", ram_bw_gb_s.map(Json::Num).unwrap_or(Json::Null)),
                ("expert_pool_mib", expert_pool_mib.map(Json::Num).unwrap_or(Json::Null)),
                (
                    "kv_prefix_cache_hit_pct",
                    kv_prefix_cache_hit_pct.map(Json::Num).unwrap_or(Json::Null),
                ),
                (
                    "engine_device_model",
                    engine_device_model.map(Json::Str).unwrap_or(Json::Null),
                ),
                ("isa", Json::Str(isa)),
                ("threads", Json::Num(threads)),
                ("cpu_duty_pct", Json::Num(cpu_duty_pct)),
                ("effective_duty_pct", Json::Num(effective_duty_pct)),
                ("laptop_guard_active", Json::Bool(laptop_guard_active)),
                ("thermal_throttle_events", Json::Num(thermal_throttle_events)),
                ("engine_temp_c", eng_temp_c.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
                ("engine_power_w", eng_power_w.map(round1_f64).map(Json::Num).unwrap_or(Json::Null)),
                (
                    "active_experts_per_layer",
                    active_experts_per_layer.map(Json::Num).unwrap_or(Json::Null),
                ),
                ("total_experts", total_experts.map(Json::Num).unwrap_or(Json::Null)),
                (
                    "steer_available",
                    Json::Bool(json_bool_opt(ej, "steer_available").unwrap_or(false)),
                ),
                (
                    "steer_enabled",
                    Json::Bool(json_bool_opt(ej, "steer_enabled").unwrap_or(false)),
                ),
                (
                    "steer_strength",
                    json_num_opt(ej, "steer_strength").map(Json::Num).unwrap_or(Json::Null),
                ),
                (
                    "steer_name",
                    json_str_opt(ej, "steer_name").map(Json::Str).unwrap_or(Json::Null),
                ),
                (
                    "engine_soc_name",
                    engine_soc_name.map(Json::Str).unwrap_or(Json::Null),
                ),
                ("last_pp_tps", last_pp_tps.map(Json::Num).unwrap_or(Json::Null)),
                ("last_tg_tps", last_tg_tps.map(Json::Num).unwrap_or(Json::Null)),
                ("quanta_log", Json::Str(quanta_log)),
                (
                    "desktop_rss_mib",
                    desktop_rss_mib.map(Json::Num).unwrap_or(Json::Null),
                ),
                ("power_mode", Json::Str(cfg.power_mode)),
                ("cpu_cap_pct", Json::Num(cfg.cpu_cap_pct as f64)),
                ("eff_threads", Json::Num(eff_threads as f64)),
                ("eff_duty_pct", Json::Num(eff_duty_pct as f64)),
                ("ram_reserve_mib", Json::Num(cfg.ram_reserve_mib as f64)),
                ("kv_k8v4", Json::Bool(cfg.kv_k8v4)),
                ("allow_ssd_kv_offload", Json::Bool(cfg.allow_ssd_kv_offload)),
                ("max_safe_ram_ctx", Json::Num(merged_max_safe_ctx)),
                ("model_max_ctx", Json::Num(kv_budget.model_max_ctx as f64)),
                ("kv_bytes_per_tok", Json::Num(kv_budget.kv_bytes_per_tok as f64)),
                ("est_weights_mib", Json::Num(est_weights_mib)),
                ("est_kv_mib", Json::Num(est_kv_mib)),
                ("est_os_reserve_mib", Json::Num((kv_budget.os_reserve_mib * 10.0).round() / 10.0)),
                ("est_avail_kv_mib", Json::Num((kv_budget.avail_kv_mib * 10.0).round() / 10.0)),
                ("est_free_headroom_mib", Json::Num(est_free_mib)),
                ("codec", Json::Str(cfg.codec)),
                ("os", Json::Str(std::env::consts::OS.into())),
                ("desktop_version", Json::Str(env!("CARGO_PKG_VERSION").into())),
                ("req_count", Json::Num(state.req_count.load(Ordering::Relaxed) as f64)),
                ("last_ttft_ms", Json::Num(state.last_ttft_ms.load(Ordering::Relaxed) as f64)),
            ]);
            let _ = http::write_json(&mut stream, 200, &Json::obj(entries).encode());
        }

        ("POST", "/api/config") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    if let Some(w) = j.get("workspace").and_then(|x| x.as_str()) {
                        let wt = w.trim();
                        if !wt.is_empty() && !Path::new(wt).is_dir() {
                            let err = Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("error", Json::Str(format!("Workspace directory does not exist: {}", wt))),
                            ])
                            .encode();
                            let _ = http::write_json(&mut stream, 400, &err);
                            return;
                        }
                    }
                    // Validate optional searxng_url before mutating config (blocks metadata/non-http SSRF)
                    let validated_searxng: Option<String> = if let Some(sx) = j.get("searxng_url").and_then(|x| x.as_str()) {
                        let sxt = sx.trim();
                        if sxt.is_empty() {
                            Some(String::new())
                        } else {
                            match web_search::validate_searxng_url(sxt) {
                                Ok(valid) => Some(valid),
                                Err(msg) => {
                                    let err = Json::obj(vec![
                                        ("ok", Json::Bool(false)),
                                        ("error", Json::Str(msg)),
                                    ])
                                    .encode();
                                    let _ = http::write_json(&mut stream, 400, &err);
                                    return;
                                }
                            }
                        }
                    } else {
                        None
                    };
                    // Strictly validate quanta_bin before mutating config (blocks /bin/sh or arbitrary executables)
                    let validated_quanta_bin: Option<String> = if let Some(b) = j.get("quanta_bin").and_then(|x| x.as_str()) {
                        let bt = b.trim();
                        if bt.is_empty() {
                            Some(String::new())
                        } else {
                            match validate_quanta_bin(bt) {
                                Ok(canon) => Some(canon.to_string_lossy().into_owned()),
                                Err((code, msg)) => {
                                    let err = Json::obj(vec![
                                        ("ok", Json::Bool(false)),
                                        ("error", Json::Str(msg)),
                                    ])
                                    .encode();
                                    let _ = http::write_json(&mut stream, code, &err);
                                    return;
                                }
                            }
                        }
                    } else {
                        None
                    };
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        if let Some(m) = j.get("mode").and_then(|x| x.as_str()) {
                            cfg.mode = m.to_string();
                        }
                        let next_url = j
                            .get("backend_url")
                            .and_then(|x| x.as_str())
                            .map(|s| s.trim().trim_end_matches('/').to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| cfg.backend_url.clone());
                        let clear_key = j.get("clear_api_key").and_then(|x| x.as_bool()) == Some(true);
                        let explicit_key = j.get("api_key").and_then(|x| x.as_str());
                        cfg.switch_backend_url(&next_url, explicit_key, clear_key);
                        if let Some(w) = j.get("workspace").and_then(|x| x.as_str()) {
                            let p = PathBuf::from(w.trim());
                            if p.is_dir() {
                                cfg.workspace = p;
                            }
                        }
                        if let Some(vb) = validated_quanta_bin {
                            cfg.quanta_bin = vb;
                        }
                        if let Some(m) = j.get("quanta_model").and_then(|x| x.as_str()) {
                            cfg.quanta_model = m.trim().to_string();
                        }
                        if let Some(d) = j.get("quanta_drafter").and_then(|x| x.as_str()) {
                            cfg.quanta_drafter = d.trim().to_string();
                        }
                        if let Some(t) = j.get("quanta_threads").and_then(|x| x.as_u64()) {
                            cfg.quanta_threads = t.clamp(1, 128) as u32;
                        }
                        if let Some(c) = j.get("quanta_ctx").and_then(|x| x.as_u64()) {
                            cfg.quanta_ctx = c.clamp(1024, 262144) as u32;
                        }
                        if let Some(pm) = j.get("power_mode").and_then(|x| x.as_str()) {
                            cfg.power_mode = AppConfig::normalize_power_mode(pm);
                        }
                        if let Some(cap) = j.get("cpu_cap_pct").and_then(|x| x.as_u64()) {
                            cfg.cpu_cap_pct = cap.clamp(30, 100) as u32;
                        }
                        if let Some(r) = j.get("ram_reserve_mib").and_then(|x| x.as_u64()) {
                            cfg.ram_reserve_mib = r.min(262144) as u32;
                        }
                        if let Some(kv) = j.get("kv_k8v4").and_then(|x| x.as_bool()) {
                            cfg.kv_k8v4 = kv;
                        }
                        // SSD KV offload is disabled in Tarkh Desktop v2.0 (RAM ceiling strictly enforced)
                        cfg.allow_ssd_kv_offload = false;
                        if let Some(sd) = j.get("kv_spill_dir").and_then(|x| x.as_str()) {
                            cfg.kv_spill_dir = sd.trim().to_string();
                        }
                        if let Some(kd) = j.get("kv_cache_dir").and_then(|x| x.as_str()) {
                            cfg.kv_cache_dir = kd.trim().to_string();
                        }
                        {
                            let snap_mem = state.telemetry.snapshot();
                            let b = compute_kv_ram_budget(
                                snap_mem.ram_total_mib,
                                &cfg.quanta_model,
                                cfg.kv_k8v4,
                                cfg.ram_reserve_mib,
                                false,
                            );
                            if cfg.quanta_ctx > b.max_safe_ram_ctx {
                                cfg.quanta_ctx = b.max_safe_ram_ctx;
                            }
                        }
                        if let Some(codec) = j.get("codec").and_then(|x| x.as_str()) {
                            if !codec.trim().is_empty() {
                                cfg.codec = codec.trim().to_string();
                            }
                        }
                        if let Some(md) = j.get("models_dir").and_then(|x| x.as_str()) {
                            cfg.models_dir = md.trim().to_string();
                        }
                        if let Some(ar) = j.get("usb_auto_reconnect").and_then(|x| x.as_bool()) {
                            cfg.usb_auto_reconnect = ar;
                        }
                        if let Some(pp) = j.get("usb_phone_port").and_then(|x| x.as_u64()) {
                            if (1..=65535).contains(&pp) {
                                cfg.usb_phone_port = pp as u16;
                            }
                        }
                        if let Some(bt) = j.get("bt_target").and_then(|x| x.as_str()) {
                            cfg.bt_target = bt.trim().to_string();
                        }
                        if let Some(vsx) = validated_searxng {
                            cfg.searxng_url = vsx;
                        }
                        if let Some(ac) = j.get("auto_compact").and_then(|x| x.as_bool()) {
                            cfg.auto_compact = ac;
                        }
                        if let Some(ab) = j.get("auto_bench_after_download").and_then(|x| x.as_bool()) {
                            cfg.auto_bench_after_download = ab;
                        }
                        if let Some(lc) = j.get("live_console_stats").and_then(|x| x.as_bool()) {
                            cfg.live_console_stats = lc;
                        }
                    }
                    state.save_config();
                    let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("GET", "/api/models/local") => {
            let cfg = state.cfg.lock().unwrap().clone();
            let override_dir = req.query.get("dir").cloned().unwrap_or_default();
            let active_dir = if !override_dir.trim().is_empty() {
                match models::validate_scan_dir(&override_dir, &cfg.models_dir, &cfg.workspace) {
                    Ok(canon) => canon.to_string_lossy().into_owned(),
                    Err((code, msg)) => {
                        let _ = http::write_json(
                            &mut stream,
                            code,
                            &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                        );
                        return;
                    }
                }
            } else {
                cfg.models_dir.clone()
            };
            let (scanned_dirs, bundles) =
                models::scan_local_bundles(&active_dir, &cfg.workspace, &cfg.quanta_model);
            let out = models::bundles_to_json(&active_dir, &scanned_dirs, &bundles);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("GET", "/api/models/catalog") => {
            if req.query.get("refresh").map(|s| s == "1" || s == "true").unwrap_or(false) {
                let _ = models::refresh_dynamic_catalog(true);
            }
            let cfg = state.cfg.lock().unwrap().clone();
            let (_, bundles) =
                models::scan_local_bundles(&cfg.models_dir, &cfg.workspace, &cfg.quanta_model);
            let out = Json::obj(vec![("catalog", Json::Arr(models::build_catalog_json(&bundles)))]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("POST", "/api/models/bundle-delete") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let primary = j
                        .get("primary_path")
                        .or_else(|| j.get("id"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("");
                    let include_companions = j
                        .get("include_companions")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(true);
                    let models_dir = state.cfg.lock().unwrap().models_dir.clone();
                    match models::delete_bundle(&models_dir, primary, include_companions) {
                        Ok((deleted, freed_bytes)) => {
                            let resp = Json::obj(vec![
                                ("ok", Json::Bool(true)),
                                (
                                    "deleted",
                                    Json::Arr(deleted.into_iter().map(Json::Str).collect()),
                                ),
                                ("freed_bytes", Json::Num(freed_bytes as f64)),
                            ])
                            .encode();
                            let _ = http::write_json(&mut stream, 200, &resp);
                        }
                        Err((code, msg)) => {
                            let _ = http::write_json(
                                &mut stream,
                                code,
                                &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                            );
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/models/bundle-move") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let primary = j
                        .get("primary_path")
                        .or_else(|| j.get("id"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("");
                    let dest_dir = j.get("dest_dir").and_then(|x| x.as_str()).unwrap_or("");
                    let include_companions = j
                        .get("include_companions")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(true);
                    let (models_dir, workspace) = {
                        let c = state.cfg.lock().unwrap();
                        (c.models_dir.clone(), c.workspace.clone())
                    };
                    match models::move_bundle(&models_dir, &workspace, primary, dest_dir, include_companions) {
                        Ok(moved) => {
                            let moved_json: Vec<Json> = moved
                                .into_iter()
                                .map(|(from, to, sz)| {
                                    Json::obj(vec![
                                        ("from", Json::Str(from)),
                                        ("to", Json::Str(to)),
                                        ("size_bytes", Json::Num(sz as f64)),
                                    ])
                                })
                                .collect();
                            let resp = Json::obj(vec![
                                ("ok", Json::Bool(true)),
                                ("dest_dir", Json::Str(dest_dir.trim().to_string())),
                                ("moved", Json::Arr(moved_json)),
                            ])
                            .encode();
                            let _ = http::write_json(&mut stream, 200, &resp);
                        }
                        Err((code, msg)) => {
                            let _ = http::write_json(
                                &mut stream,
                                code,
                                &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                            );
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/models/download-vision") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let url = j.get("url").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                    let file_name = j
                        .get("file_name")
                        .or_else(|| j.get("fileName"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let target_mode = j.get("target").and_then(|x| x.as_str()).unwrap_or("auto");
                    let safe_name = !file_name.is_empty()
                        && !file_name.contains('/')
                        && !file_name.contains('\\')
                        && !file_name.contains("..")
                        && file_name.to_ascii_lowercase().ends_with(".gguf");
                    if validate_vision_download_url(&url, true, false).is_err() || !safe_name {
                        let _ = http::write_json(
                            &mut stream,
                            400,
                            &Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("error", Json::Str("invalid_vision_download_request".into())),
                            ])
                            .encode(),
                        );
                        return;
                    }
                    let cfg = state.cfg.lock().unwrap().clone();
                    let use_remote = target_mode == "remote" || (target_mode == "auto" && cfg.mode != "quanta");
                    if use_remote {
                        let remote_body = Json::obj(vec![
                            ("url", Json::Str(url)),
                            ("fileName", Json::Str(file_name)),
                        ])
                        .encode();
                        if let Err(e) = http::proxy_stream(
                            &mut stream,
                            &cfg.backend_url,
                            &cfg.api_key,
                            "POST",
                            "/tarkh/models/download",
                            remote_body.as_bytes(),
                            None,
                        ) {
                            let _ = http::write_json(
                                &mut stream,
                                502,
                                &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode(),
                            );
                        }
                    } else {
                        let dest_dir = if !cfg.models_dir.trim().is_empty() {
                            PathBuf::from(cfg.models_dir.trim())
                        } else if !cfg.quanta_model.trim().is_empty() {
                            Path::new(cfg.quanta_model.trim())
                                .parent()
                                .map(|p| p.to_path_buf())
                                .unwrap_or_else(|| cfg.workspace.join("models"))
                        } else {
                            cfg.workspace.join("models")
                        };
                        if let Err(e) = fs::create_dir_all(&dest_dir) {
                            let _ = http::write_json(
                                &mut stream,
                                500,
                                &Json::obj(vec![
                                    ("ok", Json::Bool(false)),
                                    ("error", Json::Str(format!("Failed creating models directory: {}", e))),
                                ])
                                .encode(),
                            );
                            return;
                        }
                        let dest = dest_dir.join(&file_name);
                        if dest.is_file() {
                            let _ = http::write_json(
                                &mut stream,
                                200,
                                &Json::obj(vec![
                                    ("ok", Json::Bool(true)),
                                    ("status", Json::Str("already_installed".into())),
                                    ("path", Json::Str(dest.to_string_lossy().into_owned())),
                                ])
                                .encode(),
                            );
                            return;
                        }
                        let inflight_key = dest
                            .parent()
                            .and_then(|p| fs::canonicalize(p).ok())
                            .map(|p| p.join(&file_name))
                            .unwrap_or_else(|| dest.clone())
                            .to_string_lossy()
                            .to_ascii_lowercase();
                        {
                            let mut inflight = state.vision_downloads_in_flight.lock().unwrap();
                            if !inflight.insert(inflight_key.clone()) {
                                let _ = http::write_json(
                                    &mut stream,
                                    409,
                                    &Json::obj(vec![
                                        ("ok", Json::Bool(false)),
                                        ("status", Json::Str("already_in_progress".into())),
                                        (
                                            "error",
                                            Json::Str(format!("Download already in progress for {}", file_name)),
                                        ),
                                        ("path", Json::Str(dest.to_string_lossy().into_owned())),
                                    ])
                                    .encode(),
                                );
                                return;
                            }
                        }
                        let part = unique_sibling_tmp_path(&dest, "tarkh_part");
                        if let Ok(mut st_map) = state.vision_download_status.lock() {
                            st_map.insert(file_name.clone(), ("downloading".into(), String::new()));
                        }
                        let guard = InFlightGuard {
                            set: Arc::clone(&state.vision_downloads_in_flight),
                            key: inflight_key,
                        };
                        let status_map = Arc::clone(&state.vision_download_status);
                        let bdm_arc = Arc::clone(&state.bundle_downloads);
                        let dest_bg = dest.clone();
                        let part_bg = part.clone();
                        let url_bg = url.clone();
                        let fname_bg = file_name.clone();
                        let child_key = format!("vision:{}", fname_bg);
                        thread::spawn(move || {
                            let _guard = guard;
                            let res: Result<(), String> = (|| {
                                let safe_url = resolve_safe_vision_redirect_url(&url_bg, 5)?;
                                let curl_args = build_vision_download_curl_args(&part_bg, &safe_url);
                                let mut child = Command::new("curl")
                                    .args(&curl_args)
                                    .stdin(Stdio::null())
                                    .stdout(Stdio::null())
                                    .stderr(Stdio::piped())
                                    .spawn()
                                    .map_err(|e| format!("failed spawning curl: {}", e))?;
                                let err_reader = child
                                    .stderr
                                    .take()
                                    .map(|p| spawn_capped_reader(p, 8192));
                                let child_slot = Arc::new(Mutex::new(Some(child)));
                                {
                                    let mut bdm = bdm_arc.lock().unwrap();
                                    if bdm.shutting_down {
                                        if let Ok(mut g) = child_slot.lock() {
                                            if let Some(mut ch) = g.take() {
                                                let _ = ch.kill();
                                                let _ = ch.wait();
                                            }
                                        }
                                        return Err("Interrupted by server shutdown".into());
                                    }
                                    bdm.active_children
                                        .insert(child_key.clone(), Arc::clone(&child_slot));
                                }
                                let exit_opt = loop {
                                    if signal_guard::shutdown_requested()
                                        || bdm_arc.lock().map(|g| g.shutting_down).unwrap_or(true)
                                    {
                                        if let Ok(mut g) = child_slot.lock() {
                                            if let Some(mut ch) = g.take() {
                                                let _ = ch.kill();
                                                let _ = ch.wait();
                                            }
                                        }
                                        break None;
                                    }
                                    let step = {
                                        let mut g = child_slot.lock().unwrap();
                                        match g.as_mut() {
                                            Some(ch) => match ch.try_wait() {
                                                Ok(Some(st)) => {
                                                    *g = None;
                                                    Some(Ok(st))
                                                }
                                                Ok(None) => None,
                                                Err(e) => {
                                                    *g = None;
                                                    Some(Err(e.to_string()))
                                                }
                                            },
                                            None => Some(Err("Interrupted by server shutdown".into())),
                                        }
                                    };
                                    if let Some(done) = step {
                                        break Some(done);
                                    }
                                    thread::sleep(Duration::from_millis(120));
                                };
                                if let Ok(mut bdm) = bdm_arc.lock() {
                                    bdm.active_children.remove(&child_key);
                                }
                                let stderr = err_reader
                                    .and_then(|h| h.join().ok())
                                    .map(|(b, _)| String::from_utf8_lossy(&b).trim().to_string())
                                    .unwrap_or_default();
                                let status = match exit_opt {
                                    None => return Err("Interrupted by server shutdown".into()),
                                    Some(Err(e)) => return Err(e),
                                    Some(Ok(st)) => st,
                                };
                                if !status.success() {
                                    return Err(if stderr.is_empty() {
                                        format!("curl exited with {}", status)
                                    } else {
                                        format!("curl failed: {}", stderr)
                                    });
                                }
                                fs::rename(&part_bg, &dest_bg)
                                    .map_err(|e| format!("failed finalizing download: {}", e))?;
                                Ok(())
                            })();
                            match res {
                                Ok(()) => {
                                    if let Ok(mut st_map) = status_map.lock() {
                                        st_map.insert(fname_bg, ("completed".into(), String::new()));
                                    }
                                }
                                Err(err_msg) => {
                                    let _ = fs::remove_file(&part_bg);
                                    eprintln!(
                                        "[tarkh-desktop] vision download error ({}): {}",
                                        fname_bg, err_msg
                                    );
                                    if let Ok(mut st_map) = status_map.lock() {
                                        st_map.insert(fname_bg, ("error".into(), err_msg));
                                    }
                                }
                            }
                        });
                        let _ = http::write_json(
                            &mut stream,
                            200,
                            &Json::obj(vec![
                                ("ok", Json::Bool(true)),
                                ("status", Json::Str("started".into())),
                                ("path", Json::Str(dest.to_string_lossy().into_owned())),
                            ])
                            .encode(),
                        );
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("GET", "/api/models/download-status") => {
            let filter_id = req.query.get("id").map(|s| s.as_str());
            let vision_snap = state
                .vision_download_status
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            let resp = state
                .bundle_downloads
                .lock()
                .unwrap()
                .to_status_json(filter_id, &vision_snap)
                .encode();
            let _ = http::write_json(&mut stream, 200, &resp);
        }

        ("POST", "/api/models/download-bundle") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let catalog_id = j
                        .get("catalog_id")
                        .or_else(|| j.get("id"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .trim();
                    let include_optional = j
                        .get("include_optional")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false);

                    let plan = if !catalog_id.is_empty() {
                        match models::catalog_download_plan(catalog_id, include_optional) {
                            Some(p) => p,
                            None => {
                                let _ = http::write_json(
                                    &mut stream,
                                    400,
                                    &Json::obj(vec![
                                        ("ok", Json::Bool(false)),
                                        (
                                            "error",
                                            Json::Str("unknown_or_non_downloadable_catalog_id".into()),
                                        ),
                                    ])
                                    .encode(),
                                );
                                return;
                            }
                        }
                    } else {
                        let url = j
                            .get("url")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let file_name = j
                            .get("file_name")
                            .or_else(|| j.get("fileName"))
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let bundle_subdir = j
                            .get("bundle_subdir")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let display_name = j
                            .get("name")
                            .and_then(|x| x.as_str())
                            .unwrap_or(&file_name)
                            .trim()
                            .to_string();
                        let expected_bytes = j
                            .get("expected_bytes")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0);
                        if !is_safe_bundle_filename(&file_name)
                            || !is_safe_bundle_subdir(&bundle_subdir)
                            || validate_hf_download_url(&url, true, true, false).is_err()
                        {
                            let _ = http::write_json(
                                &mut stream,
                                400,
                                &Json::obj(vec![
                                    ("ok", Json::Bool(false)),
                                    ("error", Json::Str("invalid_bundle_download_request".into())),
                                ])
                                .encode(),
                            );
                            return;
                        }
                        models::BundleDownloadPlan {
                            catalog_id: file_name.clone(),
                            name: display_name,
                            bundle_subdir,
                            primary_file_name: file_name.clone(),
                            files: vec![models::BundleDownloadFile {
                                file_name,
                                url,
                                expected_bytes,
                                kind: "model".into(),
                            }],
                            total_expected_bytes: expected_bytes,
                        }
                    };

                    // Defense-in-depth validation on every planned file & destination subdir
                    if plan.files.is_empty()
                        || !is_safe_bundle_subdir(&plan.bundle_subdir)
                        || plan.files.iter().any(|f| {
                            !is_safe_bundle_filename(&f.file_name)
                                || validate_hf_download_url(&f.url, true, true, false).is_err()
                        })
                    {
                        let _ = http::write_json(
                            &mut stream,
                            400,
                            &Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("error", Json::Str("invalid_bundle_download_plan".into())),
                            ])
                            .encode(),
                        );
                        return;
                    }

                    let cfg = state.cfg.lock().unwrap().clone();
                    let dest_dir = match resolve_bundle_dest_dir(&cfg, &plan.bundle_subdir) {
                        Ok(d) => d,
                        Err((code, msg)) => {
                            let _ = http::write_json(
                                &mut stream,
                                code,
                                &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                            );
                            return;
                        }
                    };

                    // Strictly idempotent check across bundle_dest, models_root, drafters/, and subfolders:
                    // NEVER overwrite or re-download already-present complete files!
                    let models_root = if !cfg.models_dir.trim().is_empty() {
                        PathBuf::from(cfg.models_dir.trim())
                    } else {
                        dest_dir.clone()
                    };
                    let missing_files = models::filter_missing_bundle_files(&plan, &models_root, &dest_dir);
                    if missing_files.is_empty() {
                        let prim_path = models::find_existing_complete_bundle_file(
                            &models_root,
                            &dest_dir,
                            &plan.primary_file_name,
                            0,
                        )
                        .unwrap_or_else(|| dest_dir.join(&plan.primary_file_name));
                        let _ = http::write_json(
                            &mut stream,
                            200,
                            &Json::obj(vec![
                                ("ok", Json::Bool(true)),
                                ("status", Json::Str("already_installed".into())),
                                ("id", Json::Str(plan.catalog_id)),
                                ("dest_dir", Json::Str(dest_dir.to_string_lossy().into_owned())),
                                (
                                    "installed_path",
                                    Json::Str(prim_path.to_string_lossy().into_owned()),
                                ),
                            ])
                            .encode(),
                        );
                        return;
                    }

                    let task_id = plan.catalog_id.clone();
                    let now_ms = now_epoch_ms();
                    {
                        let mut bdm = state.bundle_downloads.lock().unwrap();
                        if bdm.shutting_down {
                            let _ = http::write_json(
                                &mut stream,
                                503,
                                &Json::obj(vec![
                                    ("ok", Json::Bool(false)),
                                    ("error", Json::Str("server_shutting_down".into())),
                                ])
                                .encode(),
                            );
                            return;
                        }
                        if let Some(existing) = bdm.tasks.get(&task_id) {
                            if existing.status == "downloading" {
                                let _ = http::write_json(
                                    &mut stream,
                                    409,
                                    &Json::obj(vec![
                                        ("ok", Json::Bool(false)),
                                        ("status", Json::Str("already_in_progress".into())),
                                        ("id", Json::Str(task_id)),
                                        (
                                            "error",
                                            Json::Str(format!("Download already in progress for {}", plan.name)),
                                        ),
                                    ])
                                    .encode(),
                                );
                                return;
                            }
                        }
                        bdm.tasks.insert(
                            task_id.clone(),
                            BundleDownloadTask {
                                id: task_id.clone(),
                                name: plan.name.clone(),
                                status: "downloading".into(),
                                error: String::new(),
                                dest_dir: dest_dir.clone(),
                                installed_path: String::new(),
                                installed_drafter: String::new(),
                                current_file: plan
                                    .files
                                    .first()
                                    .map(|f| f.file_name.clone())
                                    .unwrap_or_default(),
                                files_total: plan.files.len(),
                                files_done: 0,
                                completed_files_bytes: 0,
                                current_part_path: None,
                                total_bytes: plan.total_expected_bytes,
                                started_at_ms: now_ms,
                                updated_at_ms: now_ms,
                            },
                        );
                    }

                    let bdm_arc = Arc::clone(&state.bundle_downloads);
                    let state_bg = Arc::clone(&state);
                    let dest_bg = dest_dir.clone();
                    let models_root_bg = models_root.clone();
                    let plan_bg = plan.clone();
                    let task_id_bg = task_id.clone();
                    thread::spawn(move || {
                        let mut installed_primary = String::new();
                        let mut installed_drafter = String::new();
                        let mut completed_bytes: u64 = 0;
                        let mut done_count: usize = 0;
                        let mut dynamic_total: u64 = plan_bg.total_expected_bytes;

                        let run_res: Result<(), String> = (|| {
                            for f in &plan_bg.files {
                                if signal_guard::shutdown_requested()
                                    || bdm_arc.lock().map(|g| g.shutting_down).unwrap_or(true)
                                {
                                    return Err("Interrupted by server shutdown".into());
                                }
                                let dest_file = dest_bg.join(&f.file_name);
                                if let Some(existing_file) = models::find_existing_complete_bundle_file(
                                    &models_root_bg,
                                    &dest_bg,
                                    &f.file_name,
                                    f.expected_bytes,
                                ) {
                                    if let Ok(md) = fs::metadata(&existing_file) {
                                        completed_bytes = completed_bytes.saturating_add(md.len());
                                        done_count += 1;
                                        if f.kind == "model" {
                                            installed_primary = existing_file.to_string_lossy().into_owned();
                                        } else if f.kind == "drafter" {
                                            installed_drafter = existing_file.to_string_lossy().into_owned();
                                        }
                                        if let Ok(mut bdm) = bdm_arc.lock() {
                                            if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                                t.files_done = done_count;
                                                t.completed_files_bytes = completed_bytes;
                                                t.installed_path = installed_primary.clone();
                                                t.installed_drafter = installed_drafter.clone();
                                                t.updated_at_ms = now_epoch_ms();
                                            }
                                        }
                                        continue;
                                    }
                                }

                                // Deterministic sibling .tarkh_part enables curl -C - resume across retries!
                                let part_path = dest_bg.join(format!(".{}.tarkh_part", f.file_name));
                                if let Ok(mut bdm) = bdm_arc.lock() {
                                    if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                        t.current_file = f.file_name.clone();
                                        t.current_part_path = Some(part_path.clone());
                                        t.updated_at_ms = now_epoch_ms();
                                    }
                                }

                                let (safe_url, validated, remote_len_opt) =
                                    resolve_safe_hf_redirect_url(&f.url, 5, true)?;
                                if let Some(remote_len) = remote_len_opt {
                                    dynamic_total = dynamic_total
                                        .saturating_sub(f.expected_bytes)
                                        .saturating_add(remote_len);
                                    if let Ok(mut bdm) = bdm_arc.lock() {
                                        if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                            t.total_bytes = dynamic_total;
                                            t.updated_at_ms = now_epoch_ms();
                                        }
                                    }
                                }

                                // If stale partial file exceeds remote size, clear it before resuming
                                if let (Some(remote_len), Ok(md)) = (remote_len_opt, fs::metadata(&part_path)) {
                                    if md.len() > remote_len {
                                        let _ = fs::remove_file(&part_path);
                                    }
                                }

                                let curl_args =
                                    build_bundle_download_curl_args(&part_path, &safe_url, Some(&validated));
                                let mut child = Command::new("curl")
                                    .args(&curl_args)
                                    .stdin(Stdio::null())
                                    .stdout(Stdio::null())
                                    .stderr(Stdio::piped())
                                    .spawn()
                                    .map_err(|e| format!("failed spawning curl: {}", e))?;
                                let err_reader = child
                                    .stderr
                                    .take()
                                    .map(|p| spawn_capped_reader(p, 8192));

                                let child_slot = Arc::new(Mutex::new(Some(child)));
                                {
                                    let mut bdm = bdm_arc.lock().unwrap();
                                    if bdm.shutting_down {
                                        if let Ok(mut g) = child_slot.lock() {
                                            if let Some(mut ch) = g.take() {
                                                let _ = ch.kill();
                                                let _ = ch.wait();
                                            }
                                        }
                                        return Err("Interrupted by server shutdown".into());
                                    }
                                    bdm.active_children
                                        .insert(task_id_bg.clone(), Arc::clone(&child_slot));
                                }

                                let status_opt = loop {
                                    if signal_guard::shutdown_requested()
                                        || bdm_arc.lock().map(|g| g.shutting_down).unwrap_or(true)
                                    {
                                        if let Ok(mut g) = child_slot.lock() {
                                            if let Some(mut ch) = g.take() {
                                                let _ = ch.kill();
                                                let _ = ch.wait();
                                            }
                                        }
                                        break None;
                                    }
                                    let wait_step = {
                                        let mut g = child_slot.lock().unwrap();
                                        match g.as_mut() {
                                            Some(ch) => match ch.try_wait() {
                                                Ok(Some(st)) => {
                                                    *g = None;
                                                    Some(Ok(st))
                                                }
                                                Ok(None) => None,
                                                Err(e) => {
                                                    *g = None;
                                                    Some(Err(e.to_string()))
                                                }
                                            },
                                            None => Some(Err("Interrupted by server shutdown".into())),
                                        }
                                    };
                                    if let Some(done) = wait_step {
                                        break Some(done);
                                    }
                                    if let Ok(mut bdm) = bdm_arc.lock() {
                                        if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                            t.updated_at_ms = now_epoch_ms();
                                        }
                                    }
                                    thread::sleep(Duration::from_millis(120));
                                };

                                if let Ok(mut bdm) = bdm_arc.lock() {
                                    bdm.active_children.remove(&task_id_bg);
                                }
                                let stderr_txt = err_reader
                                    .and_then(|h| h.join().ok())
                                    .map(|(b, _)| String::from_utf8_lossy(&b).trim().to_string())
                                    .unwrap_or_default();

                                let exit_status = match status_opt {
                                    None => return Err("Interrupted by server shutdown".into()),
                                    Some(Err(e)) => return Err(e),
                                    Some(Ok(st)) => st,
                                };
                                if !exit_status.success() {
                                    // Clear stale part file on HTTP 416 range error so retry starts clean
                                    if stderr_txt.contains("416") || stderr_txt.contains("range") {
                                        let _ = fs::remove_file(&part_path);
                                    }
                                    return Err(if stderr_txt.is_empty() {
                                        format!("curl exited with {}", exit_status)
                                    } else {
                                        format!("curl failed: {}", stderr_txt)
                                    });
                                }

                                let final_len = fs::metadata(&part_path)
                                    .map(|m| m.len())
                                    .unwrap_or(0);
                                if final_len == 0 {
                                    let _ = fs::remove_file(&part_path);
                                    return Err(format!("Downloaded file {} is empty", f.file_name));
                                }
                                if let Some(expected) = remote_len_opt {
                                    if final_len < expected {
                                        return Err(format!(
                                            "Incomplete download for {} ({} / {} bytes): click Retry to resume",
                                            f.file_name, final_len, expected
                                        ));
                                    }
                                }
                                fs::rename(&part_path, &dest_file)
                                    .map_err(|e| format!("failed finalizing {}: {}", f.file_name, e))?;

                                completed_bytes = completed_bytes.saturating_add(final_len);
                                done_count += 1;
                                if f.kind == "model" {
                                    installed_primary = dest_file.to_string_lossy().into_owned();
                                } else if f.kind == "drafter" {
                                    installed_drafter = dest_file.to_string_lossy().into_owned();
                                }
                                if let Ok(mut bdm) = bdm_arc.lock() {
                                    if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                        t.files_done = done_count;
                                        t.completed_files_bytes = completed_bytes;
                                        t.current_part_path = None;
                                        t.installed_path = installed_primary.clone();
                                        t.installed_drafter = installed_drafter.clone();
                                        t.updated_at_ms = now_epoch_ms();
                                    }
                                }
                            }
                            Ok(())
                        })();

                        let mut completed_primary_for_bench = String::new();
                        if let Ok(mut bdm) = bdm_arc.lock() {
                            bdm.active_children.remove(&task_id_bg);
                            let is_shutdown = bdm.shutting_down;
                            if let Some(t) = bdm.tasks.get_mut(&task_id_bg) {
                                t.current_part_path = None;
                                t.updated_at_ms = now_epoch_ms();
                                match run_res {
                                    Ok(()) => {
                                        t.status = "completed".into();
                                        t.error.clear();
                                        t.files_done = plan_bg.files.len();
                                        t.completed_files_bytes = completed_bytes;
                                        t.total_bytes = completed_bytes.max(t.total_bytes);
                                        completed_primary_for_bench = installed_primary.clone();
                                        t.installed_path = installed_primary;
                                        t.installed_drafter = installed_drafter;
                                    }
                                    Err(err_msg) => {
                                        if is_shutdown {
                                            t.status = "cancelled".into();
                                        } else {
                                            t.status = "error".into();
                                        }
                                        eprintln!(
                                            "[tarkh-desktop] bundle download error ({}): {}",
                                            task_id_bg, err_msg
                                        );
                                        t.error = err_msg;
                                    }
                                }
                            }
                        }
                        if !completed_primary_for_bench.is_empty() && !signal_guard::shutdown_requested() {
                            let auto_bench = state_bg
                                .cfg
                                .lock()
                                .map(|c| c.auto_bench_after_download)
                                .unwrap_or(false);
                            if auto_bench {
                                let _ = trigger_model_benchmark(
                                    Arc::clone(&state_bg),
                                    Some(completed_primary_for_bench),
                                    None,
                                    true,
                                );
                            }
                        }
                    });

                    let _ = http::write_json(
                        &mut stream,
                        200,
                        &Json::obj(vec![
                            ("ok", Json::Bool(true)),
                            ("status", Json::Str("started".into())),
                            ("id", Json::Str(task_id)),
                            ("dest_dir", Json::Str(dest_dir.to_string_lossy().into_owned())),
                            ("files_total", Json::Num(plan.files.len() as f64)),
                            ("total_bytes", Json::Num(plan.total_expected_bytes as f64)),
                        ])
                        .encode(),
                    );
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/exec") => {
            let root = state.cfg.lock().unwrap().workspace.clone();
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let cmd = j.get("cmd").and_then(|x| x.as_str()).unwrap_or("");
                    let timeout_secs = j.get("timeout_secs").and_then(|x| x.as_u64()).unwrap_or(30);
                    match run_workspace_exec(&root, cmd, timeout_secs) {
                        Ok(res) => {
                            let _ = http::write_json(&mut stream, 200, &res.encode());
                        }
                        Err((code, msg)) => {
                            let _ = http::write_json(
                                &mut stream,
                                code,
                                &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                            );
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/action/bench") => {
            let mut max_tokens = 64u32;
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(mt) = j.get("max_tokens").and_then(|x| x.as_u64()) {
                        max_tokens = mt.clamp(8, 256) as u32;
                    }
                }
            }
            match run_live_benchmark(&state, max_tokens) {
                Ok(res) => {
                    let _ = http::write_json(&mut stream, 200, &res.encode());
                }
                Err((code, msg)) => {
                    let _ = http::write_json(
                        &mut stream,
                        code,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))]).encode(),
                    );
                }
            }
        }

        ("GET", "/api/benchmarks") => {
            let auto_bench = state
                .cfg
                .lock()
                .map(|c| c.auto_bench_after_download)
                .unwrap_or(true);
            let payload = {
                let mut bm = state.bench_manager.lock().unwrap();
                bm.reload_from_disk();
                bm.to_status_json(auto_bench)
            };
            let _ = http::write_json(&mut stream, 200, &payload.encode());
        }

        ("POST", "/api/benchmarks/run") => {
            let body_s = String::from_utf8_lossy(&req.body);
            let (req_path, req_base) = match json::parse(&body_s) {
                Ok(j) => (
                    j.get("model_path").and_then(|x| x.as_str()).map(|s| s.to_string()),
                    j.get("model_basename").and_then(|x| x.as_str()).map(|s| s.to_string()),
                ),
                Err(e) => {
                    let _ = http::write_json(
                        &mut stream,
                        400,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode(),
                    );
                    return;
                }
            };
            match trigger_model_benchmark(Arc::clone(&state), req_path, req_base, false) {
                Ok(res) => {
                    let _ = http::write_json(&mut stream, 200, &res.encode());
                }
                Err((code, msg)) => {
                    let _ = http::write_json(
                        &mut stream,
                        code,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                    );
                }
            }
        }

        ("POST", "/api/benchmarks/open-dir") => {
            let dir = state.bench_manager.lock().unwrap().logs_dir.clone();
            match benchmarks::open_directory_in_os(&dir) {
                Ok(()) => {
                    let _ = http::write_json(
                        &mut stream,
                        200,
                        &Json::obj(vec![
                            ("ok", Json::Bool(true)),
                            ("path", Json::Str(dir.to_string_lossy().into_owned())),
                        ])
                        .encode(),
                    );
                }
                Err(e) => {
                    let _ = http::write_json(
                        &mut stream,
                        500,
                        &Json::obj(vec![
                            ("ok", Json::Bool(false)),
                            ("path", Json::Str(dir.to_string_lossy().into_owned())),
                            ("error", Json::Str(e)),
                        ])
                        .encode(),
                    );
                }
            }
        }

        ("GET", "/api/update-check") => {
            let force = req
                .query
                .get("force")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let cached = state
                .update_cache
                .lock()
                .ok()
                .and_then(|c| c.get_cached(force));
            let res = if let Some(hit) = cached {
                hit
            } else {
                let cur_ver = env!("CARGO_PKG_VERSION");
                let fetched = match updates::fetch_github_latest_release_raw(cur_ver) {
                    Ok(raw) => updates::parse_github_release_json(&raw, cur_ver, std::env::consts::OS)
                        .unwrap_or_else(|e| {
                            updates::offline_fallback_result(cur_ver, std::env::consts::OS, &e)
                        }),
                    Err(e) => updates::offline_fallback_result(cur_ver, std::env::consts::OS, &e),
                };
                if let Ok(mut cache) = state.update_cache.lock() {
                    cache.store(fetched.clone());
                }
                fetched
            };
            let _ = http::write_json(&mut stream, 200, &res.to_json().encode());
        }

        ("GET", "/api/releases") => {
            let force = req
                .query
                .get("force")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let cur_ver = env!("CARGO_PKG_VERSION");
            let res = updates::fetch_release_history_cached(
                &state.release_history_cache,
                cur_ver,
                force,
            );
            let _ = http::write_json(&mut stream, 200, &res.to_json().encode());
        }

        ("POST", "/api/web-search") => {
            let default_searxng = state.cfg.lock().unwrap().searxng_url.clone();
            match web_search::parse_search_request(&req.body, &default_searxng) {
                Ok(sreq) => match web_search::execute_search(&sreq) {
                    Ok(resp) => {
                        let _ = http::write_json(&mut stream, 200, &resp.to_json().encode());
                    }
                    Err((code, msg)) => {
                        let _ = http::write_json(
                            &mut stream,
                            code,
                            &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(msg))]).encode(),
                        );
                    }
                },
                Err(e) => {
                    let _ = http::write_json(
                        &mut stream,
                        400,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode(),
                    );
                }
            }
        }

        ("GET", "/api/tree") => {
            let root = state.cfg.lock().unwrap().workspace.clone();
            let q = req.query.get("q").map(|s| s.to_ascii_lowercase()).unwrap_or_default();
            let mut files = Vec::new();
            collect_tree(&root, &root, &q, &mut files, 600);
            let out = Json::obj(vec![
                ("workspace", Json::Str(root.to_string_lossy().into_owned())),
                ("files", Json::Arr(files)),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("GET", "/api/file") => {
            let root = state.cfg.lock().unwrap().workspace.clone();
            let rel = req.query.get("path").cloned().unwrap_or_default();
            match safe_resolve(&root, &rel) {
                Ok(abs) => match fs::read_to_string(&abs) {
                    Ok(content) => {
                        let out = Json::obj(vec![
                            ("path", Json::Str(rel.clone())),
                            ("lang", Json::Str(detect_lang(&rel).into())),
                            ("content", Json::Str(content)),
                        ]);
                        let _ = http::write_json(&mut stream, 200, &out.encode());
                    }
                    Err(e) => {
                        let _ = http::write_json(&mut stream, 404, &Json::obj(vec![("error", Json::Str(e.to_string()))]).encode());
                    }
                },
                Err(e) => {
                    let _ = http::write_json(&mut stream, 403, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/file") => {
            let root = state.cfg.lock().unwrap().workspace.clone();
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let rel = j.get("path").and_then(|x| x.as_str()).unwrap_or("");
                    let content = j.get("content").and_then(|x| x.as_str()).unwrap_or("");
                    match safe_resolve(&root, rel) {
                        Ok(abs) => {
                            let tmp = unique_sibling_tmp_path(&abs, "tarkh_tmp");
                            let res = fs::write(&tmp, content.as_bytes()).and_then(|_| fs::rename(&tmp, &abs));
                            match res {
                                Ok(()) => {
                                    let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
                                }
                                Err(e) => {
                                    let _ = fs::remove_file(&tmp);
                                    let _ = http::write_json(&mut stream, 500, &Json::obj(vec![("error", Json::Str(e.to_string()))]).encode());
                                }
                            }
                        }
                        Err(e) => {
                            let _ = http::write_json(&mut stream, 403, &Json::obj(vec![("error", Json::Str(e))]).encode());
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("error", Json::Str(e))]).encode());
                }
            }
        }

        ("GET", "/api/chats") => {
            let raw = fs::read_to_string(&state.chats_path).unwrap_or_else(|_| "[]".into());
            let _ = http::write_json(&mut stream, 200, &raw);
        }

        ("POST", "/api/chats") => {
            let body_s = String::from_utf8_lossy(&req.body);
            if json::parse(&body_s).is_ok() {
                if let Some(parent) = state.chats_path.parent() {
                    let _ = ensure_private_dir(parent);
                }
                match write_private_file(&state.chats_path, body_s.as_bytes()) {
                    Ok(()) => {
                        let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
                    }
                    Err(e) => {
                        let _ = http::write_json(
                            &mut stream,
                            500,
                            &Json::obj(vec![("error", Json::Str(e.to_string()))]).encode(),
                        );
                    }
                }
            } else {
                let _ = http::write_json(&mut stream, 400, r#"{"error":"invalid json"}"#);
            }
        }

        ("GET", "/api/usb/status") => {
            let cfg = state.cfg.lock().unwrap().clone();
            let wd = state.usb_watchdog.lock().unwrap().clone();
            let resp = Json::obj(vec![
                ("ok", Json::Bool(true)),
                ("mode", Json::Str(cfg.mode)),
                ("backend_url", Json::Str(cfg.backend_url)),
                ("usb_auto_reconnect", Json::Bool(cfg.usb_auto_reconnect)),
                ("usb_phone_port", Json::Num(cfg.usb_phone_port as f64)),
                ("status", Json::Str(wd.status)),
                ("attempts", Json::Num(wd.attempts as f64)),
                ("reconnects", Json::Num(wd.reconnects as f64)),
            ])
            .encode();
            let _ = http::write_json(&mut stream, 200, &resp);
        }

        ("POST", "/api/action/adb-forward") | ("POST", "/api/usb/forward") => {
            let default_phone_port = state.cfg.lock().unwrap().usb_phone_port;
            let mut phone_port: u16 = req
                .query
                .get("phone_port")
                .and_then(|s| s.parse::<u16>().ok())
                .filter(|&p| p > 0)
                .unwrap_or(default_phone_port);
            let mut local_port: u16 = req
                .query
                .get("local_port")
                .and_then(|s| s.parse::<u16>().ok())
                .filter(|&p| p > 0)
                .unwrap_or(8080);
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(p) = j.get("phone_port").and_then(|x| x.as_u64()) {
                        if (1..=65535).contains(&p) {
                            phone_port = p as u16;
                        }
                    }
                    if let Some(p) = j.get("local_port").and_then(|x| x.as_u64()) {
                        if (1..=65535).contains(&p) {
                            local_port = p as u16;
                        }
                    }
                }
            }
            let usb_url = format!("http://127.0.0.1:{}", local_port);
            let api_key = state.cfg.lock().unwrap().key_for_origin(&usb_url);
            let adb_bin = find_adb();
            match try_adb_forward_with_fallback(&adb_bin, local_port, phone_port, &api_key) {
                Ok(outcome) => {
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        cfg.mode = "usb".into();
                        cfg.switch_backend_url(&usb_url, None, false);
                        cfg.usb_phone_port = outcome.phone_port;
                    }
                    state.save_config();
                    let resp = Json::obj(vec![
                        ("ok", Json::Bool(outcome.forwarded)),
                        ("health_ok", Json::Bool(outcome.health_ok)),
                        ("phone_port", Json::Num(outcome.phone_port as f64)),
                        ("local_port", Json::Num(local_port as f64)),
                        (
                            "message",
                            Json::Str(format!(
                                "USB-C tunnel tcp:{} -> tcp:{} active",
                                local_port, outcome.phone_port
                            )),
                        ),
                        ("web_ui", Json::Str(format!("http://127.0.0.1:{}/", local_port))),
                        ("api_url", Json::Str(format!("http://127.0.0.1:{}/v1", local_port))),
                    ])
                    .encode();
                    let _ = http::write_json(&mut stream, 200, &resp);
                }
                Err(msg) => {
                    let _ = http::write_json(
                        &mut stream,
                        500,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))]).encode(),
                    );
                }
            }
        }

        ("GET", "/api/scan") | ("POST", "/api/scan") | ("POST", "/api/action/wifi-discover") => {
            let ws = state.cfg.lock().unwrap().workspace.clone();
            let mut timeout_ms = req
                .query
                .get("timeout_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2500);
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(t) = j.get("timeout_ms").and_then(|x| x.as_u64()) {
                        timeout_ms = t;
                    }
                }
            }
            let scan_res = run_lan_scan(state.bridge_script.as_deref(), &ws, timeout_ms);
            let _ = http::write_json(&mut stream, 200, &scan_res.encode());
        }

        ("POST", "/api/action/bt-start") => {
            let cfg_snap = state.cfg.lock().unwrap().clone();
            let Some(script) = find_bridge_script(state.bridge_script.as_deref(), &cfg_snap.workspace) else {
                let _ = http::write_json(&mut stream, 404, r#"{"ok":false,"message":"trusted tarkh-bridge.py not found in installation directory (pass --bridge-script to specify)"}"#);
                return;
            };
            let target = if cfg_snap.bt_target.is_empty() { "auto".to_string() } else { cfg_snap.bt_target.clone() };
            let target_upper = target.to_ascii_uppercase();
            let flag = if target.starts_with("/dev/") || target_upper.starts_with("COM") || target_upper.starts_with(r"\\.\COM") {
                "--serial"
            } else {
                "--bt"
            };
            let mut bt = state.bt_proc.lock().unwrap();
            stop_proc(&mut bt);
            if let Ok(mut g) = bt.log.lock() {
                g.clear();
            }
            let port = 18082u16;
            match Command::new("python3")
                .args([script.to_string_lossy().as_ref(), flag, &target, "--port", &port.to_string()])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(mut ch) => {
                    if let Some(out) = ch.stdout.take() {
                        spawn_log_drainer(out, Arc::clone(&bt.log));
                    }
                    if let Some(err) = ch.stderr.take() {
                        spawn_log_drainer(err, Arc::clone(&bt.log));
                    }
                    let mut early_exit = None;
                    for _ in 0..7 {
                        thread::sleep(Duration::from_millis(100));
                        match ch.try_wait() {
                            Ok(Some(status)) => {
                                early_exit = Some(status);
                                break;
                            }
                            Ok(None) => {}
                            Err(_) => break,
                        }
                    }
                    if let Some(status) = early_exit {
                        thread::sleep(Duration::from_millis(50));
                        let captured = bt.log.lock().map(|g| g.as_string()).unwrap_or_default();
                        let msg = if captured.is_empty() {
                            format!("tarkh-bridge.py exited immediately ({})", status)
                        } else {
                            captured
                        };
                        let _ = http::write_json(
                            &mut stream,
                            500,
                            &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))]).encode(),
                        );
                        return;
                    }
                    bt.child = Some(ch);
                    bt.port = port;
                    let initial_log = bt.log.lock().map(|g| g.as_string()).unwrap_or_default();
                    drop(bt);
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        cfg.mode = "bt".into();
                        cfg.switch_backend_url(&format!("http://127.0.0.1:{}", port), None, false);
                    }
                    state.save_config();
                    let _ = http::write_json(
                        &mut stream,
                        200,
                        &Json::obj(vec![
                            ("ok", Json::Bool(true)),
                            ("url", Json::Str(format!("http://127.0.0.1:{}", port))),
                            ("log", Json::Str(initial_log)),
                        ])
                        .encode(),
                    );
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 500, &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(e.to_string()))]).encode());
                }
            }
        }

        ("POST", "/api/action/bt-stop") => {
            stop_proc(&mut state.bt_proc.lock().unwrap());
            let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
        }

        ("POST", "/api/action/quanta-start") => {
            // Optional inline overrides (e.g., 1-click "Load in Local Engine" from Model Bundles)
            let mut ready_timeout_ms: u64 = 12_000;
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(rt) = j.get("ready_timeout_ms").and_then(|x| x.as_u64()) {
                        ready_timeout_ms = rt.clamp(300, 60_000);
                    }
                    let mut cfg = state.cfg.lock().unwrap();
                    let mut changed = false;
                    if let Some(m) = j.get("quanta_model").and_then(|x| x.as_str()) {
                        if !m.trim().is_empty() {
                            cfg.quanta_model = m.trim().to_string();
                            changed = true;
                        }
                    }
                    if let Some(d) = j.get("quanta_drafter").and_then(|x| x.as_str()) {
                        cfg.quanta_drafter = d.trim().to_string();
                        changed = true;
                    }
                    drop(cfg);
                    if changed {
                        state.save_config();
                    }
                }
            }

            let cfg_snap = state.cfg.lock().unwrap().clone();
            if cfg_snap.quanta_bin.is_empty() || cfg_snap.quanta_model.is_empty() {
                let _ = http::write_json(&mut stream, 400, r#"{"ok":false,"message":"Set quanta_core binary path and .tarkh / .gguf model path first"}"#);
                return;
            }
            let validated_bin = match validate_quanta_bin(&cfg_snap.quanta_bin) {
                Ok(p) => p,
                Err((code, msg)) => {
                    let _ = http::write_json(
                        &mut stream,
                        code,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("ready", Json::Bool(false)), ("message", Json::Str(msg))]).encode(),
                    );
                    return;
                }
            };

            let (eff_threads, duty_pct) = cfg_snap.effective_governor();
            let snap_mem = state.telemetry.snapshot();
            let kv_budget = compute_kv_ram_budget(
                snap_mem.ram_total_mib,
                &cfg_snap.quanta_model,
                cfg_snap.kv_k8v4,
                cfg_snap.ram_reserve_mib,
                cfg_snap.allow_ssd_kv_offload,
            );
            let effective_ctx = if cfg_snap.allow_ssd_kv_offload {
                cfg_snap.quanta_ctx.clamp(1024, kv_budget.model_max_ctx.max(262144))
            } else {
                cfg_snap.quanta_ctx.clamp(1024, kv_budget.max_safe_ram_ctx)
            };
            let kv_cache_path = AppState::effective_kv_cache_dir(&cfg_snap.kv_cache_dir);
            let _ = ensure_private_dir(&kv_cache_path);
            let kv_cache_str = kv_cache_path.to_string_lossy().into_owned();
            let port = 18081u16;
            let engine_url = format!("http://127.0.0.1:{}", port);
            // Companion auto-detection (drafter + mmproj + prefetch + ple)
            let companions = models::detect_companions_for_model(Path::new(&cfg_snap.quanta_model));
            let (cli_args, active_drafter, active_mmproj) = build_quanta_cli_args(
                &cfg_snap,
                port,
                eff_threads,
                effective_ctx,
                &kv_cache_str,
                &kv_budget,
                duty_pct,
                &companions,
            );

            let log_arc = {
                let mut qp = state.quanta_proc.lock().unwrap();
                stop_proc(&mut qp);
                if let Ok(mut g) = qp.log.lock() {
                    g.clear();
                    g.push_line(&format!(
                        "[tarkh-desktop] launch: {} {}",
                        cfg_snap.quanta_bin,
                        cli_args.join(" ")
                    ));
                }
                match Command::new(&validated_bin)
                    .args(&cli_args)
                    .env("QUANTA_POWER_PROFILE", AppConfig::normalize_power_mode(&cfg_snap.power_mode))
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                {
                    Ok(mut ch) => {
                        if let Some(out) = ch.stdout.take() {
                            spawn_log_drainer(out, Arc::clone(&qp.log));
                        }
                        if let Some(err) = ch.stderr.take() {
                            spawn_log_drainer(err, Arc::clone(&qp.log));
                        }
                        qp.child = Some(ch);
                        qp.port = port;
                        qp.has_mmproj = !active_mmproj.is_empty();
                        qp.active_spec_mode = infer_spec_mode_from_drafter_path(&active_drafter)
                            .map(|s| s.to_string());
                        qp.spec_auto = qp.active_spec_mode.is_some()
                            && cfg_snap.quanta_drafter.trim().is_empty();
                        Arc::clone(&qp.log)
                    }
                    Err(e) => {
                        let _ = http::write_json(
                            &mut stream,
                            500,
                            &Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("ready", Json::Bool(false)),
                                ("message", Json::Str(e.to_string())),
                            ])
                            .encode(),
                        );
                        return;
                    }
                }
            };

            // Wait for /health OK (up to ready_timeout_ms) while catching early crashes & streaming logs.
            let deadline = Instant::now() + Duration::from_millis(ready_timeout_ms);
            let mut early_exit_status = None;
            let mut ready = false;
            loop {
                {
                    let mut qp = state.quanta_proc.lock().unwrap();
                    if let Some(ch) = qp.child.as_mut() {
                        match ch.try_wait() {
                            Ok(Some(st)) => {
                                early_exit_status = Some(st);
                                qp.child = None;
                            }
                            Ok(None) => {}
                            Err(_) => {}
                        }
                    } else {
                        break;
                    }
                }
                if early_exit_status.is_some() {
                    break;
                }
                if let Ok((code, _)) = http::probe_get_with_timeouts(
                    &engine_url,
                    "",
                    "/health",
                    Duration::from_millis(300),
                    Duration::from_millis(500),
                ) {
                    if (200..300).contains(&code) {
                        ready = true;
                        break;
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                thread::sleep(Duration::from_millis(150));
            }

            if let Some(status) = early_exit_status {
                thread::sleep(Duration::from_millis(50));
                let captured = log_arc.lock().map(|g| g.as_string()).unwrap_or_default();
                let msg = if captured.is_empty() {
                    format!("quanta_core exited immediately ({})", status)
                } else {
                    captured.clone()
                };
                let _ = http::write_json(
                    &mut stream,
                    500,
                    &Json::obj(vec![
                        ("ok", Json::Bool(false)),
                        ("ready", Json::Bool(false)),
                        ("status", Json::Str("exited".into())),
                        ("message", Json::Str(msg)),
                        ("log", Json::Str(captured)),
                    ])
                    .encode(),
                );
                return;
            }

            let initial_log = log_arc.lock().map(|g| g.as_string()).unwrap_or_default();
            {
                let mut cfg = state.cfg.lock().unwrap();
                cfg.mode = "quanta".into();
                cfg.switch_backend_url(&engine_url, None, false);
            }
            state.save_config();

            let status_label = if ready { "ready" } else { "starting" };
            let status_msg = if ready {
                "Local engine ready".to_string()
            } else {
                "Local engine starting: waiting for /health (inspect Engine Logs)".to_string()
            };
            let _ = http::write_json(
                &mut stream,
                200,
                &Json::obj(vec![
                    ("ok", Json::Bool(true)),
                    ("ready", Json::Bool(ready)),
                    ("status", Json::Str(status_label.into())),
                    ("message", Json::Str(status_msg)),
                    ("url", Json::Str(engine_url)),
                    ("eff_threads", Json::Num(eff_threads as f64)),
                    ("duty_pct", Json::Num(duty_pct as f64)),
                    ("effective_ctx", Json::Num(effective_ctx as f64)),
                    ("max_safe_ram_ctx", Json::Num(kv_budget.max_safe_ram_ctx as f64)),
                    ("kv_cache_dir", Json::Str(kv_cache_str)),
                    ("allow_ssd_kv_offload", Json::Bool(cfg_snap.allow_ssd_kv_offload)),
                    ("drafter", Json::Str(active_drafter)),
                    ("mmproj", Json::Str(active_mmproj)),
                    ("args", Json::Arr(cli_args.into_iter().map(Json::Str).collect())),
                    ("log", Json::Str(initial_log)),
                ])
                .encode(),
            );
        }

        ("POST", "/api/action/quanta-stop") => {
            stop_proc(&mut state.quanta_proc.lock().unwrap());
            let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
        }

        ("POST", "/api/quanta/calibrate") | ("POST", "/api/action/quanta-calibrate") => {
            let mut bin_override: Option<String> = None;
            if !req.body.is_empty() {
                if let Ok(j) = json::parse(&String::from_utf8_lossy(&req.body)) {
                    if let Some(b) = j.get("quanta_bin").and_then(|x| x.as_str()) {
                        if !b.trim().is_empty() {
                            bin_override = Some(b.trim().to_string());
                        }
                    }
                }
            }
            let raw_bin = {
                let cfg_snap = state.cfg.lock().unwrap().clone();
                if let Some(b) = bin_override {
                    b
                } else if !cfg_snap.quanta_bin.trim().is_empty() {
                    cfg_snap.quanta_bin
                } else {
                    default_quanta_bin_path()
                }
            };
            let validated_bin = match validate_quanta_bin(&raw_bin) {
                Ok(p) => p,
                Err((code, msg)) => {
                    let _ = http::write_json(
                        &mut stream,
                        code,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))])
                            .encode(),
                    );
                    return;
                }
            };
            let mut child = match Command::new(&validated_bin)
                .arg("--calibrate-json")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) => {
                    let _ = http::write_json(
                        &mut stream,
                        500,
                        &Json::obj(vec![
                            ("ok", Json::Bool(false)),
                            ("message", Json::Str(format!("failed running calibrate: {}", e))),
                        ])
                        .encode(),
                    );
                    return;
                }
            };
            let out_reader = child.stdout.take().map(|p| spawn_capped_reader(p, 65536));
            let err_reader = child.stderr.take().map(|p| spawn_capped_reader(p, 16384));
            let deadline = Instant::now() + Duration::from_secs(20);
            let exit_status = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break Ok(st),
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            break Err("quanta_core --calibrate-json timed out after 20s".to_string());
                        }
                        thread::sleep(Duration::from_millis(50));
                    }
                    Err(e) => break Err(format!("wait failed: {}", e)),
                }
            };
            let stdout_str = out_reader
                .and_then(|h| h.join().ok())
                .map(|(b, _)| String::from_utf8_lossy(&b).to_string())
                .unwrap_or_default();
            let stderr_str = err_reader
                .and_then(|h| h.join().ok())
                .map(|(b, _)| String::from_utf8_lossy(&b).trim().to_string())
                .unwrap_or_default();
            match exit_status {
                Err(msg) => {
                    let _ = http::write_json(
                        &mut stream,
                        504,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))])
                            .encode(),
                    );
                }
                Ok(st) if !st.success() => {
                    let msg = if stderr_str.is_empty() {
                        format!("quanta_core --calibrate-json exited with {}", st)
                    } else {
                        stderr_str
                    };
                    let _ = http::write_json(
                        &mut stream,
                        500,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(msg))])
                            .encode(),
                    );
                }
                Ok(_) => match parse_calibrate_json(&stdout_str) {
                    Ok(cal) => {
                        {
                            let mut cfg = state.cfg.lock().unwrap();
                            cfg.quanta_threads = cal.best_threads;
                            cfg.power_mode = cal.recommend_power_mode.clone();
                            cfg.cpu_cap_pct = cal.cpu_cap_pct;
                            if cfg.quanta_bin.trim().is_empty() {
                                cfg.quanta_bin = validated_bin.to_string_lossy().into_owned();
                            }
                        }
                        state.save_config();
                        let mut resp = vec![
                            ("ok", Json::Bool(true)),
                            ("best_threads", Json::Num(cal.best_threads as f64)),
                            ("physical_cores", Json::Num(cal.physical_cores as f64)),
                            ("recommend_power_mode", Json::Str(cal.recommend_power_mode)),
                            ("cpu_cap_pct", Json::Num(cal.cpu_cap_pct as f64)),
                            ("peak_cpu_gbs", Json::Num(cal.peak_cpu_gbs)),
                            ("isa", Json::Str(cal.isa)),
                            ("gpu_name", Json::Str(cal.gpu_name)),
                            ("soc_name", Json::Str(cal.soc_name)),
                            ("recommend_spec", Json::Str(cal.recommend_spec)),
                            ("recommend_compute_mode", Json::Str(cal.recommend_compute_mode)),
                            ("recommend_model_tier", Json::Str(cal.recommend_model_tier)),
                            ("recommend_primary_model", Json::Str(cal.recommend_primary_model)),
                            ("recommend_fast_model", Json::Str(cal.recommend_fast_model)),
                            ("doctor_verdict", Json::Str(cal.doctor_verdict)),
                            ("mem_total_mib", Json::Num(cal.mem_total_mib as f64)),
                            ("mem_avail_mib", Json::Num(cal.mem_avail_mib as f64)),
                            ("gpu_vulkan", Json::Bool(cal.gpu_vulkan)),
                            ("gpu_uma", Json::Bool(cal.gpu_uma)),
                        ];
                        if let Some(rc) = cal.recommend_ctx {
                            resp.push(("recommend_ctx", Json::Num(rc as f64)));
                        }
                        let _ = http::write_json(&mut stream, 200, &Json::obj(resp).encode());
                    }
                    Err(e) => {
                        let _ = http::write_json(
                            &mut stream,
                            500,
                            &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(e))])
                                .encode(),
                        );
                    }
                },
            }
        }

        ("GET", "/api/lan/status") => {
            let st = state.lan_gateway.status_json();
            let _ = http::write_json(&mut stream, 200, &st.encode());
        }

        ("POST", "/api/lan/toggle") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let enabled = j.get("enabled").and_then(|x| x.as_bool()).unwrap_or(false);
                    let port_opt = j.get("port").and_then(|x| x.as_u64()).map(|p| p as u16);
                    let allow_opt = j.get("allowlist").and_then(|x| x.as_str());
                    match state.lan_gateway.set_enabled(enabled, port_opt, allow_opt) {
                        Ok((st, gen_tok)) => {
                            {
                                let mut cfg = state.cfg.lock().unwrap();
                                if let Some(p) = st.get("port").and_then(|x| x.as_u64()) {
                                    cfg.lan_port = p as u16;
                                }
                                if let Some(al) = st.get("allowlist").and_then(|x| x.as_str()) {
                                    cfg.lan_allowlist = al.to_string();
                                }
                            }
                            state.save_config();
                            let out = Json::obj(vec![
                                ("ok", Json::Bool(true)),
                                ("lan_share", st),
                                (
                                    "generated_token",
                                    gen_tok.map(Json::Str).unwrap_or(Json::Null),
                                ),
                            ]);
                            let _ = http::write_json(&mut stream, 200, &out.encode());
                        }
                        Err(e) => {
                            let out = Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("error", Json::Str(e)),
                                ("lan_share", state.lan_gateway.status_json()),
                            ]);
                            let _ = http::write_json(&mut stream, 400, &out.encode());
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/lan/config") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    let cur_port = state.cfg.lock().unwrap().lan_port;
                    let cur_al = state.cfg.lock().unwrap().lan_allowlist.clone();
                    let port = j.get("port").and_then(|x| x.as_u64()).unwrap_or(cur_port as u64) as u16;
                    let allow = j.get("allowlist").and_then(|x| x.as_str()).unwrap_or(&cur_al);
                    match state.lan_gateway.update_config(port, allow) {
                        Ok(st) => {
                            {
                                let mut cfg = state.cfg.lock().unwrap();
                                cfg.lan_port = port;
                                if let Some(al) = st.get("allowlist").and_then(|x| x.as_str()) {
                                    cfg.lan_allowlist = al.to_string();
                                }
                            }
                            state.save_config();
                            let out = Json::obj(vec![("ok", Json::Bool(true)), ("lan_share", st)]);
                            let _ = http::write_json(&mut stream, 200, &out.encode());
                        }
                        Err(e) => {
                            let out = Json::obj(vec![
                                ("ok", Json::Bool(false)),
                                ("error", Json::Str(e)),
                                ("lan_share", state.lan_gateway.status_json()),
                            ]);
                            let _ = http::write_json(&mut stream, 400, &out.encode());
                        }
                    }
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 400, &Json::obj(vec![("ok", Json::Bool(false)), ("error", Json::Str(e))]).encode());
                }
            }
        }

        ("POST", "/api/lan/token/generate") => {
            let body_s = String::from_utf8_lossy(&req.body);
            let parsed = json::parse(&body_s).ok();
            let rotate = parsed
                .as_ref()
                .and_then(|j| j.get("rotate"))
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let label = parsed
                .as_ref()
                .and_then(|j| j.get("label"))
                .and_then(|x| x.as_str())
                .map(|s| s.to_string());
            let (raw_tok, rec, st) = state.lan_gateway.generate_token(rotate, label.as_deref());
            let out = Json::obj(vec![
                ("ok", Json::Bool(true)),
                ("token", Json::Str(raw_tok)),
                ("record", rec.to_public_json()),
                ("lan_share", st),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("POST", "/api/lan/token/revoke") => {
            let body_s = String::from_utf8_lossy(&req.body);
            let parsed = json::parse(&body_s).ok();
            let id = parsed
                .as_ref()
                .and_then(|j| j.get("id"))
                .and_then(|x| x.as_str())
                .map(|s| s.to_string());
            let (removed, st) = state.lan_gateway.revoke_tokens(id.as_deref());
            let out = Json::obj(vec![
                ("ok", Json::Bool(true)),
                ("removed", Json::Num(removed as f64)),
                ("lan_share", st),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        _ => {
            let _ = http::write_json(&mut stream, 404, r#"{"error":"not found"}"#);
        }
    }
}

fn find_adb() -> String {
    if Command::new("adb").arg("version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok() {
        return "adb".to_string();
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    for var in ["ANDROID_SDK_ROOT", "ANDROID_HOME"] {
        if let Ok(sdk) = env::var(var) {
            cands.push(PathBuf::from(sdk).join("platform-tools").join("adb"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        let h = PathBuf::from(home);
        cands.push(h.join("Android").join("Sdk").join("platform-tools").join("adb"));
        cands.push(h.join("Library").join("Android").join("sdk").join("platform-tools").join("adb"));
    }
    cands.push(PathBuf::from("/usr/bin/adb"));
    for c in cands {
        if c.is_file() {
            return c.to_string_lossy().into_owned();
        }
    }
    "adb".to_string()
}

fn launch_desktop_window(url: &str) {
    let app_arg = format!("--app={}", url);
    let chrome_bins = [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ];
    for bin in chrome_bins {
        if Command::new(bin)
            .args([&app_arg, "--window-size=1420,900"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
        {
            return;
        }
    }
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "linux")]
    let _ = Command::new("xdg-open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("cmd").args(["/C", "start", url]).spawn();
}

fn spawn_listener(listener: TcpListener, state: Arc<AppState>, gateway_only: bool) {
    let _ = listener.set_nonblocking(true);
    let mut last_conn = Instant::now();
    while !signal_guard::shutdown_requested() {
        match listener.accept() {
            Ok((incoming, _)) => {
                last_conn = Instant::now();
                let _ = incoming.set_nonblocking(false);
                let st = Arc::clone(&state);
                thread::spawn(move || handle_client(incoming, st, gateway_only));
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                let pause = if last_conn.elapsed() < Duration::from_millis(500) {
                    Duration::from_millis(2)
                } else {
                    Duration::from_millis(25)
                };
                thread::sleep(pause);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                continue;
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn self_test_request(
    port: u16,
    method: &str,
    path: &str,
    payload: &str,
    extra_headers: &[(&str, &str)],
) -> Result<(u16, String, String), String> {
    let mut s = http::connect_with_timeout(&format!("127.0.0.1:{}", port), Duration::from_secs(3))?;
    s.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let has_custom_host = extra_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("host"));
    let mut req = format!("{} {} HTTP/1.1\r\n", method, path);
    if !has_custom_host {
        req.push_str(&format!("Host: 127.0.0.1:{}\r\n", port));
    }
    if !payload.is_empty() || matches!(method, "POST" | "PUT" | "PATCH") {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    for (k, v) in extra_headers {
        req.push_str(&format!("{}: {}\r\n", k, v));
    }
    req.push_str("Connection: close\r\n\r\n");
    if !payload.is_empty() {
        req.push_str(payload);
    }
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|n| n.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((code, head.to_string(), body.to_string()))
}

fn self_test_get_session(port: u16, path: &str, session: &str) -> Result<(u16, String), String> {
    let (c, _, body) = self_test_request(port, "GET", path, "", &[("X-Tarkh-Session", session)])?;
    Ok((c, body))
}

fn self_test_post_session(port: u16, path: &str, payload: &str, session: &str) -> Result<(u16, String), String> {
    let (c, _, body) = self_test_request(port, "POST", path, payload, &[("X-Tarkh-Session", session)])?;
    Ok((c, body))
}

fn self_test_post_with_auth(port: u16, path: &str, payload: &str, bearer: Option<&str>) -> Result<(u16, String), String> {
    let mut hdrs = Vec::new();
    let bearer_val;
    if let Some(tok) = bearer {
        bearer_val = format!("Bearer {}", tok);
        hdrs.push(("Authorization", bearer_val.as_str()));
    }
    let (c, _, body) = self_test_request(port, "POST", path, payload, &hdrs)?;
    Ok((c, body))
}

fn self_test_post(port: u16, path: &str, payload: &str) -> Result<(u16, String), String> {
    self_test_post_with_auth(port, path, payload, None)
}

fn self_test_head(port: u16, path: &str) -> Result<(u16, String), String> {
    let (c, head, _) = self_test_request(port, "HEAD", path, "", &[])?;
    Ok((c, head))
}

fn run_self_test() -> Result<(), String> {
    // 1. Start mock upstream OpenAI SSE server
    let mock_l = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let mock_port = mock_l.local_addr().unwrap().port();
    thread::spawn(move || {
        for mut s in mock_l.incoming().flatten() {
            if let Ok(Some(req)) = http::read_request(&mut s) {
                if req.path == "/health" {
                    let _ = http::write_json(
                        &mut s,
                        200,
                        r#"{"status":"ok","temp_c":52.4,"power_w":14.2,"rss_mib":3842.5,"isa":"avx512","threads":8,"cpu_duty_pct":85,"kv_used":1024,"kv_max":16384,"kv_ram_mb":8.2,"kv_ram_mib":8.2,"kv_spill_mb":12.5,"kv_spill_mib":12.5,"max_safe_ram_ctx":65536,"kv_spill_enabled":true,"mflash_enabled":true,"mflash_hit_pct":96.4,"spec_acc":78.5,"spec_accepted":157,"spec_drafted":200,"spec_mean_len":3.14,"majflt_decode":0,"ram_bw_gb_s":48.25,"expert_pool_mib":3200.0,"active_experts_per_layer":8,"total_experts":256}"#,
                    );
                } else if req.path == "/tarkh/telemetry" {
                    let _ = http::write_json(
                        &mut s,
                        200,
                        r#"{"status":"ok","temp_c":52.4,"power_w":14.2,"rss_mib":3842.5,"isa":"avx512","threads":8,"cpu_duty_pct":85,"kv_used":1024,"kv_max":16384,"kv_ram_mb":8.2,"kv_ram_mib":8.2,"kv_spill_mb":12.5,"kv_spill_mib":12.5,"max_safe_ram_ctx":65536,"kv_spill_enabled":true,"mflash_enabled":true,"mflash_hit_pct":96.4,"spec_acc":78.5,"spec_accepted":157,"spec_drafted":200,"spec_mean_len":3.14,"majflt_decode":0,"ram_bw_gb_s":48.25,"expert_pool_mib":3200.0,"active_experts_per_layer":8,"total_experts":256}"#,
                    );
                } else if req.path == "/v1/models" {
                    let _ = http::write_json(&mut s, 200, r#"{"object":"list","data":[{"id":"qwen4-35b-a3b-tarkh"}]}"#);
                } else if req.path == "/v1/chat/completions" {
                    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                    let _ = s.write_all(head.as_bytes());
                    for tok in ["Hello", " from", " Tarkh!"] {
                        let ev = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n", tok);
                        let _ = s.write_all(ev.as_bytes());
                        let _ = s.flush();
                    }
                    let _ = s.write_all(b"data: [DONE]\n\n");
                    let _ = s.flush();
                }
            }
        }
    });

    // 2. Temp workspace + mock local model bundles directory
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
    let tmp_ws = env::temp_dir().join(format!("tarkh_desktop_test_{}", ts));
    let tmp_models = tmp_ws.join("models_root");
    let tmp_models_dst = tmp_ws.join("models_moved");
    let outside_file = tmp_ws.join("outside.gguf");
    fs::create_dir_all(&tmp_models).map_err(|e| e.to_string())?;
    fs::write(tmp_ws.join("main.rs"), "fn main() { println!(\"ok\"); }\n").map_err(|e| e.to_string())?;
    fs::write(&outside_file, b"OUTSIDE").map_err(|e| e.to_string())?;

    let primary_model = tmp_models.join("Qwen4-35B-A3B-256E-Unpruned.gguf");
    let mtp_drafter = tmp_models.join("mtp-Qwen4-35B-A3B-Q40.gguf");
    let mmproj_file = tmp_models.join("mmproj-Qwen4-35B-A3B-Q8_0.gguf");
    let std_gguf = tmp_models.join("Qwen3.5-9B-Q4_K_M.gguf");
    let tarkh_dir = tmp_models.join("Qwen4-35B-A3B-Tarkh-v1-Apex20");
    let minicpm5_tarkh_dir = tmp_models.join("MiniCPM5-Tarkh-Test");
    fs::create_dir_all(&tarkh_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&minicpm5_tarkh_dir).map_err(|e| e.to_string())?;
    fs::write(&primary_model, vec![1u8; 4096]).map_err(|e| e.to_string())?;
    fs::write(&mtp_drafter, vec![2u8; 1024]).map_err(|e| e.to_string())?;
    fs::write(&mmproj_file, vec![3u8; 512]).map_err(|e| e.to_string())?;
    fs::write(&std_gguf, vec![4u8; 256]).map_err(|e| e.to_string())?;
    fs::write(tarkh_dir.join("model.tarkh"), vec![5u8; 768]).map_err(|e| e.to_string())?;
    fs::write(tarkh_dir.join("qwen4-dflash2-q4.pack"), vec![6u8; 128]).map_err(|e| e.to_string())?;
    fs::write(minicpm5_tarkh_dir.join("model.tarkh"), vec![7u8; 512]).map_err(|e| e.to_string())?;

    let desk_l = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let desk_port = desk_l.local_addr().unwrap().port();
    let sess_tok = generate_session_token();
    let cfg = AppConfig {
        mode: "custom".into(),
        backend_url: format!("http://127.0.0.1:{}", mock_port),
        api_key: "test-key".into(),
        api_keys_by_origin: BTreeMap::new(),
        workspace: tmp_ws.clone(),
        bind_host: "127.0.0.1".into(),
        ui_port: desk_port,
        gateway_port: None,
        quanta_bin: String::new(),
        quanta_model: String::new(),
        quanta_drafter: String::new(),
        quanta_threads: default_quanta_threads(),
        quanta_ctx: 16384,
        power_mode: "sweetspot".into(),
        cpu_cap_pct: 85,
        ram_reserve_mib: 0,
        kv_k8v4: true,
        allow_ssd_kv_offload: false,
        kv_spill_dir: String::new(),
        kv_cache_dir: String::new(),
        codec: "full".into(),
        models_dir: tmp_models.to_string_lossy().into_owned(),
        usb_auto_reconnect: true,
        usb_phone_port: 8080,
        bt_target: "auto".into(),
        searxng_url: String::new(),
        auto_compact: true,
        auto_bench_after_download: true,
        live_console_stats: true,
        lan_port: lan_gateway::DEFAULT_LAN_PORT,
        lan_allowlist: String::new(),
    };
    let cfg_arc = Arc::new(Mutex::new(cfg));
    let active_generations = Arc::new(AtomicU64::new(0));
    let req_count = Arc::new(AtomicU64::new(0));
    let last_ttft_ms = Arc::new(AtomicU64::new(0));
    let lan_gw = AppState::make_lan_gateway(
        &cfg_arc,
        tmp_ws.join("lan_tokens.json"),
        lan_gateway::DEFAULT_LAN_PORT,
        String::new(),
        &active_generations,
        &req_count,
        &last_ttft_ms,
    );
    let state = Arc::new(AppState {
        cfg: cfg_arc,
        api_auth_token: None,
        session_token: sess_tok.clone(),
        bridge_script: None,
        chats_path: tmp_ws.join("chats.json"),
        config_path: tmp_ws.join("config.json"),
        quanta_proc: Mutex::new(ManagedChild::new(18081)),
        bt_proc: Mutex::new(ManagedChild::new(18082)),
        telemetry: telemetry::TelemetryMonitor::start(false),
        usb_watchdog: Mutex::new(UsbWatchdogState::new()),
        engine_health: Mutex::new(EngineHealthCache::default()),
        engine_probe_in_flight: AtomicBool::new(false),
        vision_downloads_in_flight: Arc::new(Mutex::new(HashSet::new())),
        vision_download_status: Arc::new(Mutex::new(HashMap::new())),
        bundle_downloads: Arc::new(Mutex::new(BundleDownloadManager::new())),
        bench_manager: Arc::new(Mutex::new(BenchmarkManager::new(tmp_ws.join("benchmarks")))),
        update_cache: Mutex::new(updates::UpdateCheckCache::default()),
        release_history_cache: Mutex::new(updates::ReleaseHistoryCache::default()),
        lan_gateway: lan_gw,
        active_generations,
        req_count,
        last_ttft_ms,
    });
    let st_bg = Arc::clone(&state);
    thread::spawn(move || spawn_listener(desk_l, st_bg, false));
    thread::sleep(Duration::from_millis(40));

    let base = format!("http://127.0.0.1:{}", desk_port);

    // Test 1: UI HTML + session token injection + security headers (X-Frame-Options/CSP) + no ACAO:* + favicon link
    let (c, head_html, html) = self_test_request(desk_port, "GET", "/", "", &[])?;
    let head_low = head_html.to_ascii_lowercase();
    if c != 200
        || !html.contains("Tarkh Desktop")
        || !html.contains("/favicon.svg?v=140")
        || !html.contains(&sess_tok)
        || head_low.contains("access-control-allow-origin: *")
        || !head_low.contains("x-frame-options: deny")
        || !head_low.contains("x-content-type-options: nosniff")
        || !head_low.contains("referrer-policy: no-referrer")
        || !head_html.contains(&format!("Content-Security-Policy: {}", http::MAIN_PAGE_CSP))
    {
        return Err(format!("UI root security/render failed: HTTP {} head={}", c, head_html));
    }
    let (c, svg) = http::probe_get(&base, "", "/favicon.svg", 2000)?;
    if c != 200 || !svg.contains("<svg") || !svg.contains("#0E0E11") {
        return Err(format!("favicon.svg GET failed: HTTP {}", c));
    }
    let (c, head_raw) = self_test_head(desk_port, "/favicon.svg")?;
    if c != 200 || !head_raw.contains("image/svg+xml") || !head_raw.contains("Content-Length:") {
        return Err(format!("favicon.svg HEAD failed: HTTP {} {}", c, head_raw));
    }
    let (c, ico) = http::probe_get(&base, "", "/favicon.ico", 2000)?;
    if c != 200 || !ico.contains("<svg") {
        return Err(format!("favicon.ico GET failed: HTTP {}", c));
    }

    // Security quick-checks: bad Host -> 403, cross-origin -> 403, /api/exec without session -> 401
    let (c, _, _) = self_test_request(
        desk_port,
        "GET",
        "/",
        "",
        &[("Host", &format!("evil.example:{}", desk_port))],
    )?;
    if c != 403 {
        return Err(format!("DNS rebinding Host was not blocked (HTTP {})", c));
    }
    let (c, _, _) = self_test_request(
        desk_port,
        "POST",
        "/api/exec",
        r#"{"cmd":"echo nope"}"#,
        &[("Origin", "https://evil.example"), ("X-Tarkh-Session", &sess_tok)],
    )?;
    if c != 403 {
        return Err(format!("Cross-origin POST /api/exec was not blocked (HTTP {})", c));
    }
    let (c, _, _) = self_test_request(desk_port, "POST", "/api/exec", r#"{"cmd":"echo nope"}"#, &[])?;
    if c != 401 {
        return Err(format!("Unauthenticated /api/exec on loopback was not blocked (HTTP {})", c));
    }

    // Test 2: Status + 5-state connection_state + key redaction + upstream models + governor/watchdog fields
    let (c, st) = self_test_get_session(desk_port, "/api/status", &sess_tok)?;
    if c != 200
        || !st.contains("qwen4-35b-a3b-tarkh")
        || !st.contains("\"connection_state\":\"ready\"")
        || !st.contains("\"has_api_key\":true")
        || !st.contains("\"api_key_hint\":\"••••-key\"")
        || st.contains("test-key")
        || st.contains("\"api_key\":")
        || !st.contains("\"power_mode\":\"sweetspot\"")
        || !st.contains("\"usb_auto_reconnect\":true")
    {
        return Err(format!("status failed: HTTP {} {}", c, st));
    }

    // Test 3: Hardware Telemetry (<50ms, verifies CPU/RAM/core_freqs/ISA/governor/RSS + merged upstream /health)
    let t_tel = Instant::now();
    let (c, tel) = self_test_get_session(desk_port, "/api/telemetry?live=1", &sess_tok)?;
    let tel_ms = t_tel.elapsed().as_millis();
    if c != 200
        || !tel.contains("\"cpu_cores\":")
        || !tel.contains("\"core_freqs\":[")
        || !tel.contains("\"ram_total_mib\":")
        || !tel.contains("\"ram_used_gb\":")
        || !tel.contains("\"ram_total_gb\":")
        || !tel.contains("\"ram_avail_gb\":")
        || !tel.contains("\"swap_used_mb\":")
        || !tel.contains("\"isa_flags\":[")
        || !tel.contains("\"rss_mib\":3842.5")
        || !tel.contains("\"kv_used\":1024")
        || !tel.contains("\"kv_max\":16384")
        || !tel.contains("\"kv_ram_mb\":8.2")
        || !tel.contains("\"kv_ram_mib\":8.2")
        || !tel.contains("\"kv_spill_mib\":12.5")
        || !tel.contains("\"mflash_enabled\":true")
        || !tel.contains("\"mflash_hit_pct\":96.4")
        || !tel.contains("\"spec_mean_len\":3.14")
        || !tel.contains("\"majflt_decode\":0")
        || !tel.contains("\"ram_bw_gb_s\":48.25")
        || !tel.contains("\"device_model\":")
        || !tel.contains("\"os_version\":")
        || !tel.contains("\"gpu_name\":")
        || !tel.contains("\"thermal_throttled\":")
        || !tel.contains("\"swap_used_mib\":")
        || !tel.contains("\"spec_acc\":78.5")
        || !tel.contains("\"active_experts_per_layer\":8")
        || !tel.contains("\"quanta_log\":")
    {
        return Err(format!("telemetry failed: HTTP {} {}", c, tel));
    }
    if tel_ms > 100 {
        return Err(format!("telemetry too slow: {} ms", tel_ms));
    }

    // Test 4: Tree & file read & traversal rejection
    let (c, tree) = self_test_get_session(desk_port, "/api/tree", &sess_tok)?;
    if c != 200 || !tree.contains("main.rs") {
        return Err(format!("tree failed: {}", tree));
    }
    let (c, f) = self_test_get_session(desk_port, "/api/file?path=main.rs", &sess_tok)?;
    if c != 200 || !f.contains("println!") {
        return Err(format!("file read failed: {}", f));
    }
    let (c, _) = self_test_get_session(desk_port, "/api/file?path=../../etc/passwd", &sess_tok)?;
    if c != 403 {
        return Err(format!("path traversal was not blocked (got HTTP {})", c));
    }

    // Test 5: Local Model Bundles scan + dir sandbox + 3-tier classification + move + delete
    let (c, _) = self_test_get_session(desk_port, "/api/models/local?dir=/etc", &sess_tok)?;
    if c != 403 {
        return Err(format!("models/local?dir=/etc was not blocked (got HTTP {})", c));
    }
    let (c, mres) = self_test_get_session(desk_port, "/api/models/local", &sess_tok)?;
    if c != 200
        || !mres.contains("Qwen4-35B-A3B-256E-Unpruned.gguf")
        || !mres.contains("0%-pruned")
        || !mres.contains("mtp-Qwen4-35B-A3B-Q40.gguf")
        || !mres.contains("mmproj-Qwen4-35B-A3B-Q8_0.gguf")
        || !mres.contains("\"total_size_bytes\":5632")
    {
        return Err(format!("models/local failed: HTTP {} {}", c, mres));
    }
    let mj = json::parse(&mres).map_err(|e| format!("models/local invalid json: {}", e))?;
    let Some(Json::Arr(bundles_arr)) = mj.get("bundles") else {
        return Err(format!("models/local missing bundles array: {}", mres));
    };
    let Some(Json::Arr(catalog_arr)) = mj.get("catalog") else {
        return Err(format!("models/local missing catalog array: {}", mres));
    };
    if catalog_arr.is_empty() {
        return Err("models/local catalog is empty".into());
    }
    let mut saw_apex_tarkh = false;
    let mut saw_minicpm5_tarkh = false;
    let mut saw_sauce = false;
    let mut saw_std_gguf = false;
    let mut prev_rank = 0u64;
    for b in bundles_arr {
        let bname = b.get("name").and_then(|x| x.as_str()).unwrap_or("");
        let bfmt = b.get("format").and_then(|x| x.as_str()).unwrap_or("");
        let btier = b.get("tarkh_tier").and_then(|x| x.as_str()).unwrap_or("");
        let brank = b.get("tarkh_tier_rank").and_then(|x| x.as_u64()).unwrap_or(0);
        let bdrafter = b.get("drafter_kind").and_then(|x| x.as_str()).unwrap_or("");
        if bname.eq_ignore_ascii_case("model")
            || bname.eq_ignore_ascii_case("model.tarkh")
        {
            return Err(format!("generic model name leaked in bundle: {}", bname));
        }
        if brank < prev_rank {
            return Err(format!("bundles not sorted by tier rank: {} after {}", brank, prev_rank));
        }
        prev_rank = brank;
        if bname == "Qwen4-35B-A3B-Tarkh-v1-Apex20" && bfmt == "tarkh" && btier == "tarkh_native" && bdrafter == "DFLASH-2" {
            saw_apex_tarkh = true;
        }
        if bname == "MiniCPM5-Tarkh-Test" && bfmt == "tarkh" && btier == "tarkh_native" {
            saw_minicpm5_tarkh = true;
        }
        if bname == "Qwen4-35B-A3B-256E-Unpruned.gguf" && bfmt == "gguf" && btier == "tarkh_sauce" {
            saw_sauce = true;
        }
        if bname == "Qwen3.5-9B-Q4_K_M.gguf" && bfmt == "gguf" && btier == "gguf_standard" {
            saw_std_gguf = true;
        }
    }
    if !(saw_apex_tarkh && saw_minicpm5_tarkh && saw_sauce && saw_std_gguf) {
        return Err(format!(
            "models/local 3-tier verification failed: tarkh={} minicpm5_tarkh={} sauce={} std={}",
            saw_apex_tarkh, saw_minicpm5_tarkh, saw_sauce, saw_std_gguf
        ));
    }
    let (c, cat_res) = self_test_get_session(desk_port, "/api/models/catalog", &sess_tok)?;
    if c != 200
        || !cat_res.contains("\"tarkh_tier\":\"tarkh_sauce\"")
        || !cat_res.contains("\"tarkh_tier\":\"gguf_standard\"")
        || !cat_res.contains("\"supports_direct_download\":true")
        || !cat_res.contains("\"download_url\":\"https://huggingface.co/RTorney/")
    {
        return Err(format!("models/catalog failed: HTTP {} {}", c, cat_res));
    }
    let (c, dl_st) = self_test_get_session(desk_port, "/api/models/download-status", &sess_tok)?;
    if c != 200 || !dl_st.contains("\"ok\":true") || !dl_st.contains("\"downloads\":{") {
        return Err(format!("models/download-status failed: HTTP {} {}", c, dl_st));
    }
    let (c, _) = self_test_post_session(
        desk_port,
        "/api/models/download-bundle",
        r#"{"url":"https://huggingface.co/evil/repo/resolve/main/pwn.tarkh","file_name":"../evil.tarkh"}"#,
        &sess_tok,
    )?;
    if c != 400 {
        return Err(format!("invalid download-bundle request was not rejected (HTTP {})", c));
    }
    // Verify default workspace directory targets ~/TarkhWorkspace (not current_dir)
    let def_ws = default_workspace_dir();
    if def_ws.file_name().and_then(|s| s.to_str()) != Some("TarkhWorkspace") {
        return Err(format!("default_workspace_dir unexpected: {}", def_ws.display()));
    }
    // Traversal / outside models_dir must be rejected with 403
    let bad_del = Json::obj(vec![("primary_path", Json::Str(outside_file.to_string_lossy().into_owned()))]).encode();
    let (c, _) = self_test_post_session(desk_port, "/api/models/bundle-delete", &bad_del, &sess_tok)?;
    if c != 403 {
        return Err(format!("outside models_dir delete was not blocked (got HTTP {})", c));
    }
    // Move bundle to tmp_models_dst
    let mv_req = Json::obj(vec![
        ("primary_path", Json::Str(primary_model.to_string_lossy().into_owned())),
        ("dest_dir", Json::Str(tmp_models_dst.to_string_lossy().into_owned())),
        ("include_companions", Json::Bool(true)),
    ])
    .encode();
    let (c, mv_body) = self_test_post_session(desk_port, "/api/models/bundle-move", &mv_req, &sess_tok)?;
    if c != 200 || !mv_body.contains("\"ok\":true") || !tmp_models_dst.join("Qwen4-35B-A3B-256E-Unpruned.gguf").is_file() || !tmp_models_dst.join("mtp-Qwen4-35B-A3B-Q40.gguf").is_file() {
        return Err(format!("bundle-move failed: HTTP {} {}", c, mv_body));
    }
    // Point models_dir to tmp_models_dst and verify safe delete
    {
        state.cfg.lock().unwrap().models_dir = tmp_models_dst.to_string_lossy().into_owned();
    }
    let moved_primary = tmp_models_dst.join("Qwen4-35B-A3B-256E-Unpruned.gguf");
    let del_req = Json::obj(vec![
        ("primary_path", Json::Str(moved_primary.to_string_lossy().into_owned())),
        ("include_companions", Json::Bool(true)),
    ])
    .encode();
    let (c, del_body) = self_test_post_session(desk_port, "/api/models/bundle-delete", &del_req, &sess_tok)?;
    if c != 200 || !del_body.contains("\"freed_bytes\":5632") || moved_primary.exists() {
        return Err(format!("bundle-delete failed: HTTP {} {}", c, del_body));
    }

    // Test 6: Sandboxed workspace /api/exec (with valid session token)
    let (c, exec_ok) = self_test_post_session(desk_port, "/api/exec", r#"{"cmd":"echo tarkh-exec-ok"}"#, &sess_tok)?;
    if c != 200 || !exec_ok.contains("\"ok\":true") || !exec_ok.contains("tarkh-exec-ok") {
        return Err(format!("exec success test failed: HTTP {} {}", c, exec_ok));
    }
    let (c, exec_fail) = self_test_post_session(desk_port, "/api/exec", r#"{"cmd":"exit 7"}"#, &sess_tok)?;
    if c != 200 || !exec_fail.contains("\"ok\":false") || !exec_fail.contains("\"exit_code\":7") {
        return Err(format!("exec non-zero exit test failed: HTTP {} {}", c, exec_fail));
    }

    // Test 7: 1-Click Benchmark runner against mock SSE server
    let (c, bench_body) = self_test_post_session(desk_port, "/api/action/bench", r#"{"max_tokens":16}"#, &sess_tok)?;
    if c != 200 || !bench_body.contains("\"ok\":true") || !bench_body.contains("\"tokens\":3") {
        return Err(format!("bench failed: HTTP {} {}", c, bench_body));
    }

    // Test 8: Live SSE streaming proxy through /v1/chat/completions
    let payload = r#"{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let (c, buf) = self_test_post(desk_port, "/v1/chat/completions", payload)?;
    if c != 200 || !buf.contains("Hello") || !buf.contains("Tarkh!") || !buf.contains("[DONE]") {
        return Err(format!("SSE proxy failed: HTTP {} {}", c, buf));
    }

    // Test 9 (Unix): quanta_bin validation + smart quanta-start companion auto-detect + governor CLI + piped log drainer
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Reject arbitrary executable like /bin/sh in /api/config
        let (c, _) = self_test_post_session(desk_port, "/api/config", r#"{"quanta_bin":"/bin/sh"}"#, &sess_tok)?;
        if c != 403 {
            return Err(format!("setting quanta_bin=/bin/sh was not blocked (HTTP {})", c));
        }

        let q_dir = tmp_ws.join("q_mock");
        fs::create_dir_all(&q_dir).map_err(|e| e.to_string())?;
        let mock_model = q_dir.join("Qwen4-35B-A3B-256E-Unpruned.gguf");
        let mock_mtp = q_dir.join("mtp-Qwen4-35B-A3B-Q40.gguf");
        let mock_mm = q_dir.join("mmproj-Qwen4-35B-A3B-Q8_0.gguf");
        fs::write(&mock_model, b"GGUF").map_err(|e| e.to_string())?;
        fs::write(&mock_mtp, b"MTP").map_err(|e| e.to_string())?;
        fs::write(&mock_mm, b"MM").map_err(|e| e.to_string())?;

        // 9a. Early crash capture check (valid quanta_core_* binary name)
        let crash_bin = q_dir.join("quanta_core_mock_crash.sh");
        fs::write(&crash_bin, "#!/bin/sh\necho 'simulated quanta startup error' >&2\nexit 2\n").map_err(|e| e.to_string())?;
        fs::set_permissions(&crash_bin, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        {
            let mut cfg = state.cfg.lock().unwrap();
            cfg.quanta_bin = crash_bin.to_string_lossy().into_owned();
            cfg.quanta_model = mock_model.to_string_lossy().into_owned();
            cfg.quanta_threads = 8;
            cfg.power_mode = "sweetspot".into();
            cfg.cpu_cap_pct = 85;
            cfg.kv_k8v4 = true;
            cfg.codec = "full".into();
        }
        let (c, crash_body) = self_test_post_session(desk_port, "/api/action/quanta-start", "{}", &sess_tok)?;
        if c != 500 || !crash_body.contains("simulated quanta startup error") {
            return Err(format!("quanta-start early crash capture failed: HTTP {} {}", c, crash_body));
        }

        // 9b. Live launch with auto-detected drafter/mmproj + governor flags + honest readiness + engine logs API
        let live_bin = q_dir.join("quanta_core_mock_live.sh");
        fs::write(&live_bin, "#!/bin/sh\necho \"MOCK_ARGS: $*\"\necho \"mock stderr info\" >&2\nsleep 15\n").map_err(|e| e.to_string())?;
        fs::set_permissions(&live_bin, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        {
            let mut cfg = state.cfg.lock().unwrap();
            cfg.quanta_bin = live_bin.to_string_lossy().into_owned();
        }
        let (c, start_body) = self_test_post_session(desk_port, "/api/action/quanta-start", r#"{"ready_timeout_ms":500}"#, &sess_tok)?;
        if c != 200
            || !start_body.contains("\"ready\":false")
            || !start_body.contains("\"status\":\"starting\"")
            || !start_body.contains("\"--kv-k8v4\"")
            || !start_body.contains("\"--kv-cache-dir\"")
            || !start_body.contains("\"--lookup-max-t\"")
            || !start_body.contains("\"--cpu-duty-pct\"")
            || !start_body.contains("\"--draft-model\"")
            || !start_body.contains("\"--mmproj\"")
            || start_body.contains("\"--kv-spill-dir\"")
        {
            return Err(format!("quanta-start smart flags failed: HTTP {} {}", c, start_body));
        }
        let (c, logs_body) = self_test_get_session(desk_port, "/api/engine/logs", &sess_tok)?;
        if c != 200 || !logs_body.contains("MOCK_ARGS:") || !logs_body.contains("mock stderr info") {
            return Err(format!("engine logs endpoint failed: HTTP {} {}", c, logs_body));
        }
        let (c, tel_live) = self_test_get_session(desk_port, "/api/telemetry", &sess_tok)?;
        if c != 200
            || !tel_live.contains("\"quanta_running\":true")
            || !tel_live.contains("MOCK_ARGS:")
            || !tel_live.contains("\"max_safe_ram_ctx\":")
        {
            return Err(format!("telemetry live quanta check failed: HTTP {} {}", c, tel_live));
        }
        let (c, _) = self_test_post_session(desk_port, "/api/action/quanta-stop", "{}", &sess_tok)?;
        if c != 200 {
            return Err(format!("quanta-stop failed: HTTP {}", c));
        }
    }

    // Test 10: Structured /api/scan with strict timeout
    let (c, scan_body) = self_test_post_session(desk_port, "/api/scan", r#"{"timeout_ms":300}"#, &sess_tok)?;
    if c != 200 || !scan_body.contains("\"ok\":true") || !scan_body.contains("\"peers\":[") {
        return Err(format!("/api/scan failed: HTTP {} {}", c, scan_body));
    }

    let _ = fs::remove_dir_all(&tmp_ws);
    println!(
        "TARKH_DESKTOP_SELF_TEST PASS (UI + session token + CORS/Host/CSRF hardening + favicon GET/HEAD + telemetry {}ms + 5-state status + key redaction + models local/move/delete + exec + bench + smart quanta launcher + engine logs + LAN scan + sandboxed files + traversal guard + live OpenAI SSE proxy verified!)",
        tel_ms
    );
    Ok(())
}

fn default_workspace_dir() -> PathBuf {
    if let Ok(home) = env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("TarkhWorkspace");
        }
    }
    env::temp_dir().join("TarkhWorkspace")
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Multi-path auto-discovery for `quanta_core` in strict priority order:
/// 1. Sibling of current executable (`quanta_core`, `quanta_core-linux-<arch>`, `quanta_core-windows-<arch>.exe`, `quanta_core.exe`)
/// 2. `./quanta_core/quanta_core` (or `.exe` on Windows)
/// 3. `$HOME/.local/bin/quanta_core` (or `%USERPROFILE%\.local\bin\quanta_core.exe` on Windows)
/// 4. `/usr/local/bin/quanta_core`
/// 5. First `quanta_core` executable found in `$PATH`
/// Every candidate is checked for executable permission AND `validate_quanta_bin()` security rules.
fn discover_quanta_bin_path(
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
    home_dir: Option<&Path>,
    system_bin_dir: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> String {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // 1. Sibling of current executable
    if let Some(exe_dir) = exe_path.and_then(|p| p.parent()).filter(|d| !d.as_os_str().is_empty()) {
        #[cfg(windows)]
        {
            candidates.push(exe_dir.join("quanta_core.exe"));
            let win_arch = format!("quanta_core-windows-{}.exe", env::consts::ARCH);
            candidates.push(exe_dir.join(&win_arch));
            if win_arch != "quanta_core-windows-x86_64.exe" {
                candidates.push(exe_dir.join("quanta_core-windows-x86_64.exe"));
            }
            candidates.push(exe_dir.join("quanta_core"));
        }
        #[cfg(not(windows))]
        {
            candidates.push(exe_dir.join("quanta_core"));
            let arch_name = format!("quanta_core-linux-{}", env::consts::ARCH);
            candidates.push(exe_dir.join(&arch_name));
            if arch_name != "quanta_core-linux-x86_64" {
                candidates.push(exe_dir.join("quanta_core-linux-x86_64"));
            }
            let win_arch = format!("quanta_core-windows-{}.exe", env::consts::ARCH);
            candidates.push(exe_dir.join(&win_arch));
            if win_arch != "quanta_core-windows-x86_64.exe" {
                candidates.push(exe_dir.join("quanta_core-windows-x86_64.exe"));
            }
            candidates.push(exe_dir.join("quanta_core.exe"));
        }
    }

    // 2. ./quanta_core/quanta_core
    match cwd {
        Some(dir) => {
            #[cfg(windows)]
            {
                candidates.push(dir.join("quanta_core").join("quanta_core.exe"));
                candidates.push(dir.join("quanta_core").join("quanta_core-windows-x86_64.exe"));
            }
            candidates.push(dir.join("quanta_core").join("quanta_core"));
        }
        None => {
            #[cfg(windows)]
            {
                candidates.push(PathBuf::from("./quanta_core/quanta_core.exe"));
                candidates.push(PathBuf::from("./quanta_core/quanta_core-windows-x86_64.exe"));
            }
            candidates.push(PathBuf::from("./quanta_core/quanta_core"));
        }
    }

    // 3. $HOME/.local/bin/quanta_core
    if let Some(home) = home_dir.filter(|h| !h.as_os_str().is_empty()) {
        #[cfg(windows)]
        {
            candidates.push(home.join(".local").join("bin").join("quanta_core.exe"));
            candidates.push(home.join(".local").join("bin").join("quanta_core-windows-x86_64.exe"));
        }
        candidates.push(home.join(".local").join("bin").join("quanta_core"));
    }

    // 4. /usr/local/bin/quanta_core
    if let Some(sys_bin) = system_bin_dir.filter(|d| !d.as_os_str().is_empty()) {
        candidates.push(sys_bin.join("quanta_core"));
    }

    // 5. First executable `quanta_core` in $PATH
    if let Some(raw_path) = path_env {
        for dir in env::split_paths(raw_path) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            #[cfg(windows)]
            {
                candidates.push(dir.join("quanta_core.exe"));
                candidates.push(dir.join("quanta_core-windows-x86_64.exe"));
            }
            candidates.push(dir.join("quanta_core"));
        }
    }

    for cand in candidates {
        if !is_executable_file(&cand) {
            continue;
        }
        let Some(cand_str) = cand.to_str() else {
            continue;
        };
        if let Ok(canon) = validate_quanta_bin(cand_str) {
            return canon.to_string_lossy().into_owned();
        }
    }
    String::new()
}

fn default_quanta_bin_path() -> String {
    let exe = env::current_exe().ok();
    let cwd = env::current_dir().ok();
    let home = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    let path_env = env::var_os("PATH");
    discover_quanta_bin_path(
        exe.as_deref(),
        cwd.as_deref(),
        home.as_deref(),
        Some(Path::new("/usr/local/bin")),
        path_env.as_deref(),
    )
}

fn print_help() {
    println!(
        "tarkh-desktop v{} - Ultra-light Swiss-monochrome desktop & Raspberry Pi workspace + OpenAI gateway\n\n\
         USAGE:\n\
           tarkh-desktop [OPTIONS]\n\n\
         OPTIONS:\n\
           --host <ADDR>          Bind host address (default: 127.0.0.1; use 0.0.0.0 for headless Raspberry Pi / LAN)\n\
           --port <N>             UI + API + OpenAI proxy port (default: 4173)\n\
           --gateway-port <N>     Optional dedicated OpenAI gateway port (e.g. 8080 for VS Code/OpenCode)\n\
           --workspace <DIR>      Workspace folder for the multi-file editor (default: ~/TarkhWorkspace)\n\
           --backend <URL>        Initial OpenAI backend URL (default: http://127.0.0.1:8080)\n\
           --mode <MODE>          Initial backend mode label: usb | wifi | bt | quanta | custom (default: usb)\n\
           --api-key <KEY>        Bearer API key for Tarkh Phone or upstream server (obtained via 1-Tap USB-C pairing)\n\
           --server-token <TOK>   Bearer token protecting this daemon on non-loopback binds (auto-generated if omitted)\n\
           --lan-share            Start opt-in Wi-Fi / LAN OpenAI API gateway (0.0.0.0:<lan-port>, Bearer required)\n\
           --lan-port <N>         Wi-Fi / LAN OpenAI API port (1024-65535, default: 8080)\n\
           --lan-allowlist <IPS>  Optional comma-separated LAN IPv4/CIDR allowlist (e.g. 192.168.1.0/24)\n\
           --bridge-script <PATH> Optional explicit path to trusted tarkh-bridge.py (never loaded from workspace)\n\
           --serve-only           Headless OpenAI gateway mode (no desktop window)\n\
           --no-open              Start desktop UI server without opening a browser window\n\
           --self-test            Run automated end-to-end verification tests and exit\n\
           -h, --help             Show this help",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut bind_host = "127.0.0.1".to_string();
    let mut ui_port: u16 = 4173;
    let mut gateway_port: Option<u16> = None;
    let mut workspace = default_workspace_dir();
    let mut backend_url = "http://127.0.0.1:8080".to_string();
    let mut mode = "usb".to_string();
    let mut api_key = String::new();
    let mut server_token_arg = String::new();
    let mut bridge_script: Option<PathBuf> = None;
    let mut serve_only = false;
    let mut no_open = false;
    let mut lan_share_cli = false;
    let mut lan_port_cli: Option<u16> = None;
    let mut lan_allowlist_cli: Option<String> = None;
    let mut explicit_backend = false;
    let mut explicit_ws = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return;
            }
            "--self-test" => {
                if let Err(e) = run_self_test() {
                    eprintln!("SELF-TEST FAILED: {}", e);
                    std::process::exit(1);
                }
                return;
            }
            "--host" if i + 1 < args.len() => {
                bind_host = args[i + 1].trim().to_string();
                i += 1;
            }
            "--port" if i + 1 < args.len() => {
                ui_port = args[i + 1].parse().unwrap_or(4173);
                i += 1;
            }
            "--gateway-port" if i + 1 < args.len() => {
                gateway_port = args[i + 1].parse().ok();
                i += 1;
            }
            "--workspace" if i + 1 < args.len() => {
                workspace = PathBuf::from(&args[i + 1]);
                explicit_ws = true;
                i += 1;
            }
            "--backend" if i + 1 < args.len() => {
                backend_url = args[i + 1].trim_end_matches('/').to_string();
                explicit_backend = true;
                i += 1;
            }
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].trim().to_string();
                explicit_backend = true;
                i += 1;
            }
            "--api-key" if i + 1 < args.len() => {
                api_key = args[i + 1].clone();
                i += 1;
            }
            "--server-token" if i + 1 < args.len() => {
                server_token_arg = args[i + 1].clone();
                i += 1;
            }
            "--bridge-script" if i + 1 < args.len() => {
                let p = args[i + 1].trim();
                if !p.is_empty() {
                    bridge_script = Some(PathBuf::from(p));
                }
                i += 1;
            }
            "--serve-only" => serve_only = true,
            "--no-open" => no_open = true,
            "--lan-share" => lan_share_cli = true,
            "--lan-port" if i + 1 < args.len() => {
                lan_port_cli = args[i + 1].parse().ok();
                i += 1;
            }
            "--lan-allowlist" if i + 1 < args.len() => {
                lan_allowlist_cli = Some(args[i + 1].clone());
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    if !explicit_ws {
        let _ = fs::create_dir_all(&workspace);
    }

    let cli_token_source = if !server_token_arg.trim().is_empty() {
        server_token_arg.clone()
    } else {
        api_key.clone()
    };
    let cfg_dir = AppState::config_dir();
    let config_path = cfg_dir.join("config.json");
    let chats_path = cfg_dir.join("chats.json");

    let base_cfg = AppConfig {
        mode,
        backend_url,
        api_key,
        api_keys_by_origin: BTreeMap::new(),
        workspace,
        bind_host,
        ui_port,
        gateway_port,
        quanta_bin: default_quanta_bin_path(),
        quanta_model: String::new(),
        quanta_drafter: String::new(),
        quanta_threads: default_quanta_threads(),
        quanta_ctx: 16384,
        power_mode: "sweetspot".into(),
        cpu_cap_pct: 85,
        ram_reserve_mib: 0,
        kv_k8v4: true,
        allow_ssd_kv_offload: false,
        kv_spill_dir: String::new(),
        kv_cache_dir: String::new(),
        codec: "full".into(),
        models_dir: AppState::default_models_dir(),
        usb_auto_reconnect: true,
        usb_phone_port: 8080,
        bt_target: "auto".into(),
        searxng_url: String::new(),
        auto_compact: true,
        auto_bench_after_download: true,
        live_console_stats: true,
        lan_port: lan_port_cli.filter(|&p| lan_gateway::is_valid_port(p)).unwrap_or(lan_gateway::DEFAULT_LAN_PORT),
        lan_allowlist: lan_allowlist_cli.clone().unwrap_or_default(),
    };
    let mut cfg = AppState::load_saved_config(base_cfg, &config_path, explicit_backend, explicit_ws);
    if let Some(lp) = lan_port_cli.filter(|&p| lan_gateway::is_valid_port(p)) {
        cfg.lan_port = lp;
    }
    if let Some(la) = lan_allowlist_cli {
        cfg.lan_allowlist = la;
    }
    if !cfg.workspace.is_dir() {
        let _ = fs::create_dir_all(&cfg.workspace);
    }

    let api_auth_resolved = resolve_api_auth_token(&cfg.bind_host, &cli_token_source);
    let api_auth_token = api_auth_resolved
        .as_ref()
        .map(|(tok, _)| tok.clone())
        .or_else(|| {
            let st = server_token_arg.trim();
            if !st.is_empty() { Some(st.to_string()) } else { None }
        });
    let session_token = generate_session_token();

    let cfg_arc = Arc::new(Mutex::new(cfg.clone()));
    let active_generations = Arc::new(AtomicU64::new(0));
    let req_count = Arc::new(AtomicU64::new(0));
    let last_ttft_ms = Arc::new(AtomicU64::new(0));
    let lan_gw = AppState::make_lan_gateway(
        &cfg_arc,
        cfg_dir.join("lan_tokens.json"),
        cfg.lan_port,
        cfg.lan_allowlist.clone(),
        &active_generations,
        &req_count,
        &last_ttft_ms,
    );
    if !server_token_arg.trim().is_empty() {
        lan_gw.add_cli_token(&server_token_arg);
    }
    let state = Arc::new(AppState {
        cfg: cfg_arc,
        api_auth_token,
        session_token,
        bridge_script,
        chats_path,
        config_path,
        quanta_proc: Mutex::new(ManagedChild::new(18081)),
        bt_proc: Mutex::new(ManagedChild::new(18082)),
        telemetry: telemetry::TelemetryMonitor::start(true),
        usb_watchdog: Mutex::new(UsbWatchdogState::new()),
        engine_health: Mutex::new(EngineHealthCache::default()),
        engine_probe_in_flight: AtomicBool::new(false),
        vision_downloads_in_flight: Arc::new(Mutex::new(HashSet::new())),
        vision_download_status: Arc::new(Mutex::new(HashMap::new())),
        bundle_downloads: Arc::new(Mutex::new(BundleDownloadManager::new())),
        bench_manager: Arc::new(Mutex::new(BenchmarkManager::new(benchmarks::benchmarks_dir()))),
        update_cache: Mutex::new(updates::UpdateCheckCache::default()),
        release_history_cache: Mutex::new(updates::ReleaseHistoryCache::default()),
        lan_gateway: lan_gw,
        active_generations,
        req_count,
        last_ttft_ms,
    });

    if lan_share_cli {
        match state.lan_gateway.set_enabled(true, Some(cfg.lan_port), Some(&cfg.lan_allowlist)) {
            Ok((st, gen_tok)) => {
                let url = st.get("base_url").and_then(|x| x.as_str()).unwrap_or("http://<lan-ip>:8080/v1");
                println!("  Wi-Fi / LAN API: {}  (bound 0.0.0.0:{}, Bearer required)", url, cfg.lan_port);
                if let Some(tok) = gen_tok {
                    println!("  LAN Token (generated, shown once): {}", tok);
                }
            }
            Err(e) => eprintln!("  [warn] --lan-share failed: {}", e),
        }
    }

    signal_guard::install_shutdown_handlers();
    spawn_usb_watchdog(Arc::clone(&state));
    thread::spawn(|| {
        let _ = models::refresh_dynamic_catalog(false);
    });

    let display_host = if cfg.bind_host == "0.0.0.0" { "127.0.0.1" } else { cfg.bind_host.as_str() };
    if let Some(gp) = cfg.gateway_port {
        if gp != cfg.ui_port {
            match TcpListener::bind((cfg.bind_host.as_str(), gp)) {
                Ok(gl) => {
                    println!("  OpenAI Gateway : http://{}:{}/v1  (bound {}, OpenCode / VS Code / Claude Code)", display_host, gp, cfg.bind_host);
                    let st = Arc::clone(&state);
                    thread::spawn(move || spawn_listener(gl, st, true));
                }
                Err(e) => eprintln!("  [warn] gateway port {} busy on {}: {}", gp, cfg.bind_host, e),
            }
        }
    }

    let listener = TcpListener::bind((cfg.bind_host.as_str(), cfg.ui_port)).unwrap_or_else(|e| {
        eprintln!("Failed to bind {}:{}: {}", cfg.bind_host, cfg.ui_port, e);
        std::process::exit(1);
    });

    let ui_url = format!("http://{}:{}", display_host, cfg.ui_port);
    println!("Tarkh Desktop v{}", env!("CARGO_PKG_VERSION"));
    if !serve_only {
        if cfg.bind_host == "0.0.0.0" {
            println!("  Desktop UI     : {}  (LAN: http://<hostname>.local:{})", ui_url, cfg.ui_port);
        } else {
            println!("  Desktop UI     : {}", ui_url);
        }
    }
    println!("  OpenAI API     : {}/v1", ui_url);
    println!("  Upstream       : {} ({})", cfg.backend_url, cfg.mode);
    println!("  Workspace      : {}", cfg.workspace.display());
    if let Some((tok, was_generated)) = api_auth_resolved {
        println!("  --------------------------------------------------------------------");
        println!("  SECURITY       : Non-loopback bind ({}): /api/*, /v1/*, /tarkh/* require Bearer auth", cfg.bind_host);
        if was_generated {
            println!("  Server Token (generated, shown once): {}", tok);
        } else {
            println!("  Server Token   : configured via CLI ({})", mask_api_key(&tok));
        }
        println!("  --------------------------------------------------------------------");
    }

    if !serve_only && !no_open && !is_headless_linux() {
        let u = ui_url.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            launch_desktop_window(&u);
        });
    }

    spawn_listener(listener, Arc::clone(&state), serve_only);
    state.shutdown_children();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cfg() -> AppConfig {
        AppConfig {
            mode: "usb".into(),
            backend_url: "http://127.0.0.1:8080".into(),
            api_key: String::new(),
            api_keys_by_origin: BTreeMap::new(),
            workspace: PathBuf::from("."),
            bind_host: "127.0.0.1".into(),
            ui_port: 4173,
            gateway_port: None,
            quanta_bin: "./quanta_core/quanta_core".into(),
            quanta_model: String::new(),
            quanta_drafter: String::new(),
            quanta_threads: 8,
            quanta_ctx: 16384,
            power_mode: "sweetspot".into(),
            cpu_cap_pct: 85,
            ram_reserve_mib: 0,
            kv_k8v4: true,
            allow_ssd_kv_offload: false,
            kv_spill_dir: String::new(),
            kv_cache_dir: String::new(),
            codec: "full".into(),
            models_dir: String::new(),
            usb_auto_reconnect: true,
            usb_phone_port: 8080,
            bt_target: "auto".into(),
            searxng_url: String::new(),
            auto_compact: true,
            auto_bench_after_download: true,
            live_console_stats: true,
            lan_port: lan_gateway::DEFAULT_LAN_PORT,
            lan_allowlist: String::new(),
        }
    }

    #[test]
    fn kv_ram_budget_prevents_oom_and_matches_model_formulas() {
        // 8 GiB Raspberry Pi 5 / Linux with Nanbeige4.3-3B (44L full attn, 71.5 KiB/tok K8V4)
        let nb8 = compute_kv_ram_budget(8192, "Nanbeige4.3-3B-Q4_K_M.gguf", true, 0, false);
        assert_eq!(nb8.kv_bytes_per_tok, 73216);
        assert!(nb8.max_safe_ram_ctx >= 16384 && nb8.max_safe_ram_ctx <= 65536);
        assert_eq!(nb8.max_safe_ram_ctx % 1024, 0);

        // 4 GiB tight Linux device with Nanbeige4.3-3B must clamp tightly and never underflow
        let nb4 = compute_kv_ram_budget(4096, "Nanbeige4.3-3B-Q4_K_M.gguf", true, 0, false);
        assert!(nb4.max_safe_ram_ctx >= 2048 && nb4.max_safe_ram_ctx <= 8192);

        // 16 GiB Desktop with Qwen4-35B-A3B (10 full-attn layers, 8.125 KiB/tok K8V4) supports full 256K!
        let q4_16 = compute_kv_ram_budget(16384, "Qwen4-35B-A3B-Q4Core.gguf", true, 0, false);
        assert_eq!(q4_16.kv_bytes_per_tok, 8320);
        assert_eq!(q4_16.max_safe_ram_ctx, 262144);
        assert_eq!(q4_16.model_max_ctx, 262144);

        // MiniCPM5-15B exact KV per token in K8V4 vs FP16
        let cpm_k8 = compute_kv_ram_budget(16384, "MiniCPM5-15B-A2.5B.gguf", true, 0, false);
        let cpm_f16 = compute_kv_ram_budget(16384, "MiniCPM5-15B-A2.5B.gguf", false, 0, false);
        assert_eq!(cpm_k8.kv_bytes_per_tok, 11648);
        assert_eq!(cpm_f16.kv_bytes_per_tok, 28672);
        assert_eq!(cpm_k8.model_max_ctx, 262144);
    }

    #[test]
    fn governor_modes_compute_expected_threads() {
        let mut cfg = sample_cfg();
        assert_eq!(cfg.effective_governor(), (7, 85)); // sweetspot 85% of 8 -> 7

        cfg.power_mode = "eco".into();
        assert_eq!(cfg.effective_governor(), (4, 50)); // eco caps at 50% -> 4

        cfg.power_mode = "max".into();
        cfg.cpu_cap_pct = 100;
        assert_eq!(cfg.effective_governor(), (8, 100));

        cfg.cpu_cap_pct = 40;
        assert_eq!(cfg.effective_governor(), (3, 40));

        // 4-core SBCs (Raspberry Pi 5): sweetspot keeps all 4 cores active!
        cfg.quanta_threads = 4;
        cfg.power_mode = "sweetspot".into();
        cfg.cpu_cap_pct = 85;
        assert_eq!(cfg.effective_governor(), (4, 85));
    }

    #[test]
    fn legacy_config_loads_with_safe_defaults() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
        let p = env::temp_dir().join(format!("tarkh_legacy_cfg_{}.json", ts));
        let legacy = r#"{"mode":"usb","backend_url":"http://127.0.0.1:8080","api_key":"","quanta_threads":6,"quanta_ctx":8192}"#;
        fs::write(&p, legacy).unwrap();
        let loaded = AppState::load_saved_config(sample_cfg(), &p, false, true);
        let _ = fs::remove_file(&p);
        assert_eq!(loaded.quanta_threads, 6);
        assert_eq!(loaded.quanta_ctx, 8192);
        assert_eq!(loaded.power_mode, "sweetspot");
        assert_eq!(loaded.cpu_cap_pct, 85);
        assert!(loaded.kv_k8v4);
        assert!(!loaded.allow_ssd_kv_offload);
        assert_eq!(loaded.codec, "full");
        assert!(loaded.usb_auto_reconnect);
    }

    #[test]
    fn default_workspace_is_dedicated_tarkh_workspace() {
        let ws = default_workspace_dir();
        assert_eq!(ws.file_name().and_then(|s| s.to_str()), Some("TarkhWorkspace"));
        if let Ok(home) = env::var("HOME") {
            if !home.trim().is_empty() {
                assert_eq!(ws, PathBuf::from(home.trim()).join("TarkhWorkspace"));
            }
        }
    }

    fn spawn_test_desktop_server(cfg: AppConfig, api_auth_token: Option<String>, tmp_dir: &Path) -> (u16, Arc<AppState>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let cfg_arc = Arc::new(Mutex::new(cfg));
        let active_generations = Arc::new(AtomicU64::new(0));
        let req_count = Arc::new(AtomicU64::new(0));
        let last_ttft_ms = Arc::new(AtomicU64::new(0));
        let lan_gw = AppState::make_lan_gateway(
            &cfg_arc,
            tmp_dir.join("lan_tokens.json"),
            lan_gateway::DEFAULT_LAN_PORT,
            String::new(),
            &active_generations,
            &req_count,
            &last_ttft_ms,
        );
        let state = Arc::new(AppState {
            cfg: cfg_arc,
            api_auth_token,
            session_token: generate_session_token(),
            bridge_script: None,
            chats_path: tmp_dir.join("chats.json"),
            config_path: tmp_dir.join("config.json"),
            quanta_proc: Mutex::new(ManagedChild::new(18081)),
            bt_proc: Mutex::new(ManagedChild::new(18082)),
            telemetry: telemetry::TelemetryMonitor::start(false),
            usb_watchdog: Mutex::new(UsbWatchdogState::new()),
            engine_health: Mutex::new(EngineHealthCache::default()),
            engine_probe_in_flight: AtomicBool::new(false),
            vision_downloads_in_flight: Arc::new(Mutex::new(HashSet::new())),
            vision_download_status: Arc::new(Mutex::new(HashMap::new())),
            bundle_downloads: Arc::new(Mutex::new(BundleDownloadManager::new())),
            bench_manager: Arc::new(Mutex::new(BenchmarkManager::new(tmp_dir.join("benchmarks")))),
            update_cache: Mutex::new(updates::UpdateCheckCache::default()),
            release_history_cache: Mutex::new(updates::ReleaseHistoryCache::default()),
            lan_gateway: lan_gw,
            active_generations,
            req_count,
            last_ttft_ms,
        });
        let bg = Arc::clone(&state);
        thread::spawn(move || spawn_listener(l, bg, false));
        thread::sleep(Duration::from_millis(25));
        (port, state)
    }

    #[test]
    fn connection_state_4_state_auth_logic() {
        // Pure unit matrix
        let ok_health = Ok((200u16, r#"{"status":"ok"}"#.to_string()));
        let err_health: Result<(u16, String), String> = Err("connection refused".into());
        let ok_models = Ok((200u16, r#"{"data":[{"id":"qwen4"}]}"#.to_string()));
        let unauth_models = Ok((401u16, r#"{"error":"unauthorized"}"#.to_string()));
        let forbid_models = Ok((403u16, r#"{"error":"forbidden"}"#.to_string()));

        assert_eq!(classify_connection_state(&err_health, None, "").0, ConnectionState::Offline);
        assert_eq!(classify_connection_state(&Ok((502, String::new())), None, "").0, ConnectionState::Offline);
        assert_eq!(classify_connection_state(&Ok((401, String::new())), None, "").0, ConnectionState::NoKey);
        assert_eq!(classify_connection_state(&Ok((401, String::new())), None, "bad-key").0, ConnectionState::AuthRejected);
        // Critical: /health 200 OK + /v1/models 401/403 must NEVER report Ready!
        assert_eq!(classify_connection_state(&ok_health, Some(&unauth_models), "").0, ConnectionState::NoKey);
        assert_eq!(classify_connection_state(&ok_health, Some(&forbid_models), "").0, ConnectionState::NoKey);
        assert_eq!(classify_connection_state(&ok_health, Some(&unauth_models), "wrong-key").0, ConnectionState::AuthRejected);
        assert_eq!(classify_connection_state(&ok_health, Some(&forbid_models), "wrong-key").0, ConnectionState::AuthRejected);
        assert_eq!(classify_connection_state(&ok_health, Some(&ok_models), "valid-key").0, ConnectionState::Ready);
        assert_eq!(classify_connection_state(&ok_health, Some(&ok_models), "").0, ConnectionState::Ready);

        // Live end-to-end HTTP verification against an upstream where /health is public (200)
        // and /v1/models enforces Authorization: Bearer expected-secret-key
        let mock = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut s in mock.incoming().flatten() {
                if let Ok(Some(req)) = http::read_request(&mut s) {
                    if req.path == "/health" {
                        let _ = http::write_json(&mut s, 200, r#"{"status":"ok","kv_max":16384}"#);
                    } else if req.path == "/v1/models" {
                        if req.headers.get("authorization").map(|v| v.as_str()) == Some("Bearer expected-secret-key") {
                            let _ = http::write_json(&mut s, 200, r#"{"data":[{"id":"qwen4-tarkh"}]}"#);
                        } else {
                            let _ = http::write_json(&mut s, 401, r#"{"error":"invalid api key"}"#);
                        }
                    }
                }
            }
        });

        let tmp = env::temp_dir().join(format!(
            "tarkh_auth4_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = format!("http://127.0.0.1:{}", mock_port);
        cfg.workspace = tmp.clone();
        cfg.api_key = String::new();
        let (desk_port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // 1) Empty key -> "no_key"
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"connection_state\":\"no_key\""), "expected no_key, got {}", body);
        assert!(!body.contains("\"connection_state\":\"ready\""));

        // 2) Wrong key -> "auth_rejected"
        state.cfg.lock().unwrap().api_key = "wrong-secret".into();
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"connection_state\":\"auth_rejected\""), "expected auth_rejected, got {}", body);
        assert!(!body.contains("wrong-secret"), "raw API key leaked in /api/status!");

        // 3) Valid key -> "ready"
        state.cfg.lock().unwrap().api_key = "expected-secret-key".into();
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"connection_state\":\"ready\""), "expected ready, got {}", body);
        assert!(body.contains("qwen4-tarkh"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn classify_connection_state_503_returns_no_model() {
        let ok_health = Ok((200u16, r#"{"status":"ok"}"#.to_string()));
        let health_503 = Ok((503u16, r#"{"error":"no model loaded"}"#.to_string()));
        let models_503 = Ok((503u16, r#"{"error":"no model loaded"}"#.to_string()));

        let (st1, _) = classify_connection_state(&health_503, None, "");
        assert_eq!(st1, ConnectionState::NoModel);
        assert_eq!(st1.as_str(), "no_model");

        let (st2, _) = classify_connection_state(&ok_health, Some(&models_503), "key");
        assert_eq!(st2, ConnectionState::NoModel);
        assert_eq!(st2.as_str(), "no_model");
        assert_ne!(st2, ConnectionState::Offline);
    }

    #[test]
    fn api_status_redacts_raw_api_key() {
        assert_eq!(mask_api_key(""), "");
        assert_eq!(mask_api_key("ab"), "••••");
        assert_eq!(mask_api_key("abcd"), "••••");
        assert_eq!(mask_api_key("sk-tarkh-secret-9876"), "••••9876");

        let tmp = env::temp_dir().join(format!(
            "tarkh_redact_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into(); // closed port -> fast offline
        cfg.workspace = tmp.clone();
        cfg.api_key = "super-secret-bearer-token-9876".into();
        let (desk_port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"has_api_key\":true"), "missing has_api_key: {}", body);
        assert!(body.contains("\"api_key_hint\":\"••••9876\""), "missing masked hint: {}", body);
        assert!(!body.contains("super-secret-bearer-token-9876"), "raw api_key leaked: {}", body);
        assert!(!body.contains("\"api_key\":"), "legacy api_key field must not exist: {}", body);

        // Updating other settings without sending api_key preserves saved key; invalid workspace returns 400
        let (c, err_ws) = self_test_post_session(desk_port, "/api/config", r#"{"workspace":"/nonexistent/tarkh/path/xyz"}"#, &sess).unwrap();
        assert_eq!(c, 400, "invalid workspace must return 400, got {}", err_ws);

        let (c, _) = self_test_post_session(desk_port, "/api/config", r#"{"power_mode":"eco"}"#, &sess).unwrap();
        assert_eq!(c, 200);
        let (c, body2) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body2.contains("\"has_api_key\":true"));
        assert!(body2.contains("\"api_key_hint\":\"••••9876\""));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn non_loopback_bind_protects_api_routes_with_bearer_token() {
        assert!(is_loopback_bind_host("127.0.0.1"));
        assert!(is_loopback_bind_host("::1"));
        assert!(is_loopback_bind_host("[::1]"));
        assert!(is_loopback_bind_host("localhost"));
        assert!(is_loopback_bind_host("LOCALHOST"));
        assert!(!is_loopback_bind_host("0.0.0.0"));
        assert!(!is_loopback_bind_host("::"));
        assert!(!is_loopback_bind_host("192.168.1.42"));
        assert!(!is_loopback_bind_host(""));

        assert!(resolve_api_auth_token("127.0.0.1", "").is_none());
        assert!(resolve_api_auth_token("localhost", "abc").is_none());
        let (explicit_tok, gen_flag) = resolve_api_auth_token("0.0.0.0", "my-lan-key").unwrap();
        assert_eq!(explicit_tok, "my-lan-key");
        assert!(!gen_flag);
        let (auto_tok, auto_flag) = resolve_api_auth_token("0.0.0.0", "").unwrap();
        assert!(auto_flag);
        assert!(auto_tok.starts_with("tarkh_") && auto_tok.len() >= 64);

        let tmp = env::temp_dir().join(format!(
            "tarkh_lan_guard_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.bind_host = "0.0.0.0".into();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (desk_port, state) = spawn_test_desktop_server(cfg, Some("lan-guard-token-xyz".into()), &tmp);
        let base = format!("http://127.0.0.1:{}", desk_port);

        // Static UI remains accessible so LAN browser can prompt for token, and MUST NOT leak session_token!
        let (c, html) = http::probe_get(&base, "", "/", 2000).unwrap();
        assert_eq!(c, 200);
        assert!(!html.contains(&state.session_token), "non-loopback GET / leaked session_token!");

        // /api/* without token -> 401
        let (c, body) = http::probe_get(&base, "", "/api/status", 2000).unwrap();
        assert_eq!(c, 401);
        assert!(body.contains("\"auth_required\":true"));

        // Workspace file write without token -> 401 and file MUST NOT be written
        let (c, _) = self_test_post_with_auth(
            desk_port,
            "/api/file",
            r#"{"path":"pwn.txt","content":"nope"}"#,
            None,
        )
        .unwrap();
        assert_eq!(c, 401);
        assert!(!tmp.join("pwn.txt").exists());

        // Workspace file write with wrong token -> 401
        let (c, _) = self_test_post_with_auth(
            desk_port,
            "/api/file",
            r#"{"path":"pwn.txt","content":"nope"}"#,
            Some("wrong-token"),
        )
        .unwrap();
        assert_eq!(c, 401);
        assert!(!tmp.join("pwn.txt").exists());

        // With valid Bearer token -> 200 and file written safely
        let (c, body) = http::probe_get(&base, "lan-guard-token-xyz", "/api/status", 2000).unwrap();
        assert_eq!(c, 200, "authorized /api/status failed: {}", body);
        assert!(body.contains("\"api_auth_required\":true"));

        let (c, _) = self_test_post_with_auth(
            desk_port,
            "/api/file",
            r#"{"path":"safe.txt","content":"hello"}"#,
            Some("lan-guard-token-xyz"),
        )
        .unwrap();
        assert_eq!(c, 200);
        assert_eq!(fs::read_to_string(tmp.join("safe.txt")).unwrap(), "hello");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cors_never_returns_wildcard_and_rejects_cross_origin() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_cors_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // 1. GET / must NEVER return Access-Control-Allow-Origin: *
        let (c, head, _) = self_test_request(port, "GET", "/", "", &[]).unwrap();
        assert_eq!(c, 200);
        assert!(
            !head.to_ascii_lowercase().contains("access-control-allow-origin: *"),
            "ACAO: * must never be returned: {}",
            head
        );

        // 2. Authenticated GET /api/status must NEVER return ACAO: *
        let (c, head, _) = self_test_request(port, "GET", "/api/status", "", &[("X-Tarkh-Session", &sess)]).unwrap();
        assert_eq!(c, 200);
        assert!(!head.to_ascii_lowercase().contains("access-control-allow-origin: *"));

        // 3. Cross-origin OPTIONS preflight -> 403 Forbidden, NO ACAO: *
        let (c, head, _) = self_test_request(
            port,
            "OPTIONS",
            "/api/exec",
            "",
            &[("Origin", "https://evil.example")],
        )
        .unwrap();
        assert_eq!(c, 403, "cross-origin OPTIONS must return 403");
        assert!(!head.to_ascii_lowercase().contains("access-control-allow-origin"));

        // 4. Cross-origin POST /api/exec even with session token -> 403 Forbidden
        let (c, _, _) = self_test_request(
            port,
            "POST",
            "/api/exec",
            r#"{"cmd":"echo pwn"}"#,
            &[("Origin", "https://evil.example"), ("X-Tarkh-Session", &sess)],
        )
        .unwrap();
        assert_eq!(c, 403, "cross-origin POST must return 403");

        // 5. Sandboxed iframe `Origin: null` -> 403 Forbidden
        let (c, _, _) = self_test_request(
            port,
            "POST",
            "/api/exec",
            r#"{"cmd":"echo pwn"}"#,
            &[("Origin", "null"), ("X-Tarkh-Session", &sess)],
        )
        .unwrap();
        assert_eq!(c, 403, "null Origin from sandboxed iframe must return 403");

        // 6. Cross-site Sec-Fetch-Site on POST -> 403 Forbidden
        let (c, _, _) = self_test_request(
            port,
            "POST",
            "/api/exec",
            r#"{"cmd":"echo pwn"}"#,
            &[("Sec-Fetch-Site", "cross-site"), ("X-Tarkh-Session", &sess)],
        )
        .unwrap();
        assert_eq!(c, 403, "Sec-Fetch-Site: cross-site POST must return 403");

        // 7. Exact same-origin OPTIONS preflight -> 204 with exact origin (never *)
        let same_orig = format!("http://127.0.0.1:{}", port);
        let (c, head, _) = self_test_request(
            port,
            "OPTIONS",
            "/api/status",
            "",
            &[("Origin", &same_orig)],
        )
        .unwrap();
        assert_eq!(c, 204);
        assert!(head.contains(&format!("Access-Control-Allow-Origin: {}", same_orig)));
        assert!(!head.contains("Access-Control-Allow-Origin: *"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dns_rebinding_bad_host_header_rejected() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_host_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        for bad_host in [
            format!("evil.com:{}", port),
            format!("127.0.0.1.evil.com:{}", port),
            format!("localhost.attacker.org:{}", port),
            format!("192.168.1.99:{}", port),
            "127.0.0.1:9999".to_string(),
        ] {
            let (c, _, _) = self_test_request(
                port,
                "GET",
                "/api/status",
                "",
                &[("Host", &bad_host), ("X-Tarkh-Session", &sess)],
            )
            .unwrap();
            assert_eq!(c, 403, "DNS rebinding Host '{}' must get 403", bad_host);
        }

        // Valid localhost:<port> works
        let (c, _, _) = self_test_request(
            port,
            "GET",
            "/api/status",
            "",
            &[("Host", &format!("localhost:{}", port)), ("X-Tarkh-Session", &sess)],
        )
        .unwrap();
        assert_eq!(c, 200);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn loopback_sensitive_apis_require_session_token_and_validate_paths_and_quanta_bin() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_sess_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("hello.txt"), "hi").unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();
        assert_eq!(sess.len(), 64, "session_token must be 256-bit hex (64 chars)");

        // Even on loopback, ALL sensitive routes without X-Tarkh-Session MUST return 401
        let sensitive_gets = [
            "/api/file?path=hello.txt",
            "/api/models/local",
            "/api/engine/logs",
            "/api/usb/status",
            "/api/scan?timeout_ms=250",
        ];
        for path in sensitive_gets {
            let (c, _, _) = self_test_request(port, "GET", path, "", &[]).unwrap();
            assert_eq!(c, 401, "GET {} without X-Tarkh-Session must get 401", path);
        }

        let sensitive_posts = [
            ("/api/exec", r#"{"cmd":"echo pwn"}"#),
            ("/api/file", r#"{"path":"x.txt","content":"nope"}"#),
            ("/api/config", r#"{"power_mode":"eco"}"#),
            ("/api/models/bundle-delete", r#"{"primary_path":"/tmp/x.gguf"}"#),
            ("/api/models/bundle-move", r#"{"primary_path":"/tmp/x.gguf","dest_dir":"/tmp"}"#),
            ("/api/scan", r#"{"timeout_ms":250}"#),
        ];
        for (path, payload) in sensitive_posts {
            let (c, _, _) = self_test_request(port, "POST", path, payload, &[]).unwrap();
            assert_eq!(c, 401, "POST {} without X-Tarkh-Session must get 401", path);
        }
        assert!(!tmp.join("x.txt").exists());

        // Wrong session token -> 401
        let (c, _, _) = self_test_request(
            port,
            "POST",
            "/api/exec",
            r#"{"cmd":"echo pwn"}"#,
            &[("X-Tarkh-Session", "0000000000000000000000000000000000000000000000000000000000000000")],
        )
        .unwrap();
        assert_eq!(c, 401);

        // /api/models/local?dir=/etc and dir=/ must get 403 even WITH valid session token
        for bad_dir in ["/etc", "/"] {
            let (c, _) = self_test_get_session(port, &format!("/api/models/local?dir={}", bad_dir), &sess).unwrap();
            assert_eq!(c, 403, "/api/models/local?dir={} must return 403", bad_dir);
        }

        // Setting quanta_bin to /bin/sh must be rejected with 403
        #[cfg(unix)]
        {
            if Path::new("/bin/sh").is_file() {
                let (c, _) = self_test_post_session(port, "/api/config", r#"{"quanta_bin":"/bin/sh"}"#, &sess).unwrap();
                assert_eq!(c, 403, "quanta_bin=/bin/sh must return 403");
            }
            // Symlink named quanta_core pointing to /bin/sh must also be rejected after canonicalize!
            let fake_link = tmp.join("quanta_core_evil");
            let _ = std::os::unix::fs::symlink("/bin/sh", &fake_link);
            let body = Json::obj(vec![("quanta_bin", Json::Str(fake_link.to_string_lossy().into_owned()))]).encode();
            let (c, _) = self_test_post_session(port, "/api/config", &body, &sess).unwrap();
            assert_eq!(c, 403, "symlink quanta_core_evil -> /bin/sh must return 403");

            // Valid regular file starting with llama- succeeds
            let valid_bin = tmp.join("llama-server");
            fs::write(&valid_bin, b"#!/bin/sh\n").unwrap();
            let body_ok = Json::obj(vec![("quanta_bin", Json::Str(valid_bin.to_string_lossy().into_owned()))]).encode();
            let (c, _) = self_test_post_session(port, "/api/config", &body_ok, &sess).unwrap();
            assert_eq!(c, 200, "valid llama-server binary should be accepted");
        }

        // Valid session token allows /api/exec
        let (c, body) = self_test_post_session(port, "/api/exec", r#"{"cmd":"echo ok"}"#, &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("ok"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn non_loopback_protects_v1_and_tarkh_routes_without_leaking_backend_key() {
        let upstream_hits = Arc::new(AtomicU64::new(0));
        let hits_bg = Arc::clone(&upstream_hits);
        let mock = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut s in mock.incoming().flatten() {
                if let Ok(Some(req)) = http::read_request(&mut s) {
                    hits_bg.fetch_add(1, Ordering::SeqCst);
                    if req.path == "/v1/models" {
                        let _ = http::write_json(&mut s, 200, r#"{"data":[{"id":"secret-model"}]}"#);
                    } else if req.path == "/tarkh/sessions" {
                        let _ = http::write_json(&mut s, 200, r#"[{"id":"s1","title":"private"}]"#);
                    }
                }
            }
        });

        let tmp = env::temp_dir().join(format!(
            "tarkh_lan_v1_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.bind_host = "0.0.0.0".into();
        cfg.backend_url = format!("http://127.0.0.1:{}", mock_port);
        cfg.api_key = "phone-super-secret-key".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, Some("lan-server-token-999".into()), &tmp);

        // Unauthenticated /v1/models and /tarkh/sessions MUST return 401 and NEVER touch upstream!
        let (c, body) = self_test_request(port, "GET", "/v1/models", "", &[]).map(|(c, _, b)| (c, b)).unwrap();
        assert_eq!(c, 401, "/v1/models on 0.0.0.0 without token must return 401, got {}", body);
        let (c, body) = self_test_request(port, "GET", "/tarkh/sessions", "", &[]).map(|(c, _, b)| (c, b)).unwrap();
        assert_eq!(c, 401, "/tarkh/sessions on 0.0.0.0 without token must return 401, got {}", body);
        assert_eq!(
            upstream_hits.load(Ordering::SeqCst),
            0,
            "unauthenticated requests must NEVER reach upstream or inject backend api_key!"
        );

        // With valid Bearer token -> 200
        let (c, head, body) = self_test_request(
            port,
            "GET",
            "/v1/models",
            "",
            &[("Authorization", "Bearer lan-server-token-999")],
        )
        .unwrap();
        assert_eq!(c, 200, "authorized /v1/models failed: {}", body);
        assert!(body.contains("secret-model"));
        assert!(!head.to_ascii_lowercase().contains("access-control-allow-origin: *"));

        // With valid X-Tarkh-Session -> 200
        let (c, _, body) = self_test_request(
            port,
            "GET",
            "/tarkh/sessions",
            "",
            &[("X-Tarkh-Session", &state.session_token)],
        )
        .unwrap();
        assert_eq!(c, 200, "session-authorized /tarkh/sessions failed: {}", body);
        assert!(body.contains("private"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn index_html_preview_iframe_csp_and_ux_hardening_guards() {
        // 1. Live Preview iframe MUST have sandbox="allow-scripts" referrerpolicy="no-referrer" WITHOUT allow-same-origin/navigation/popups/forms
        assert!(
            INDEX_HTML.contains(r#"id="previewFrame" sandbox="allow-scripts" referrerpolicy="no-referrer""#),
            "previewFrame must have sandbox=\"allow-scripts\" referrerpolicy=\"no-referrer\""
        );
        for forbidden_sandbox in [
            "allow-same-origin",
            "allow-top-navigation",
            "allow-popups",
            "allow-forms",
        ] {
            assert!(
                !INDEX_HTML.contains(forbidden_sandbox),
                "previewFrame must NEVER include {}",
                forbidden_sandbox
            );
        }
        // 2. Exact strict CSP meta tag for preview srcdoc (including frame-src 'none'; object-src 'none')
        let expected_csp = r#"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; form-action 'none'; base-uri 'none';"#;
        assert!(
            INDEX_HTML.contains(expected_csp),
            "index.html missing exact Live Preview CSP"
        );
        // 2b. Controlled DOMParser wrapper with ZERO regex <head\b[^>]*> bypass
        assert!(
            INDEX_HTML.contains("new DOMParser()") && INDEX_HTML.contains("parseFromString(input, 'text/html')"),
            "injectPreviewCsp must construct a controlled wrapper via DOMParser"
        );
        assert!(
            !INDEX_HTML.contains(r"<head\b[^>]*>"),
            "index.html must NOT use vulnerable <head\\b[^>]*> regex injection"
        );
        assert!(
            INDEX_HTML.contains("PREVIEW_NAV_LOCK_SCRIPT"),
            "index.html must inject navigation lock script inside preview wrapper"
        );
        // 2c. LAN scan card click clears api_key before saving/probing
        assert!(
            INDEX_HTML.contains("normalizeBackendOrigin") && INDEX_HTML.contains("forceClearKey: true"),
            "index.html must clear/isolate api_key on LAN scan card click and host change"
        );
        // 3. Session token placeholder present
        assert!(
            INDEX_HTML.contains("__TARKH_SESSION_TOKEN__"),
            "index.html missing __TARKH_SESSION_TOKEN__ placeholder"
        );
        assert!(
            INDEX_HTML.contains("X-Tarkh-Session"),
            "index.html must send X-Tarkh-Session header"
        );
        // 4. Rejected SSD KV offload toggle completely removed
        assert!(
            !INDEX_HTML.contains("cfgAllowSsdOffload") && !INDEX_HTML.contains("ssdOffloadModal"),
            "SSD offload controls must be removed from index.html"
        );
        // 5. Star favorites removed (replaced by MRU)
        assert!(
            !INDEX_HTML.contains("favFilterPill") && !INDEX_HTML.contains("FAV_STORAGE_KEY"),
            "star favorites must be removed in favor of MRU sorting"
        );
        // 6. Alt+N used instead of browser New Window shortcut
        assert!(
            !INDEX_HTML.contains("Ctrl+N"),
            "Ctrl+N must be replaced with Alt+N"
        );
        assert!(
            INDEX_HTML.contains("Alt+N"),
            "Alt+N shortcut must be documented/bound in index.html"
        );
        // 7. No font sizes smaller than 12px in index.html
        let mut idx = 0;
        while let Some(pos) = INDEX_HTML[idx..].find("font-size:") {
            let abs = idx + pos + "font-size:".len();
            let rest = INDEX_HTML[abs..].trim_start();
            let digits: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            if !digits.is_empty() && rest[digits.len()..].starts_with("px") {
                if let Ok(sz) = digits.parse::<f32>() {
                    assert!(
                        sz >= 12.0,
                        "index.html must not contain font-size < 12px (found {}px)",
                        sz
                    );
                }
            }
            idx = abs;
        }
        // 8. Legacy zero-token phrasing removed
        assert!(
            !INDEX_HTML.to_ascii_lowercase().contains("zero-token"),
            "zero-token phrasing must be removed from index.html"
        );
    }

    #[test]
    fn usb_watchdog_adb_devices_parser_backoff_and_port_fallback() {
        assert_eq!(
            parse_adb_devices_presence("List of devices attached\n\n"),
            AdbDevicePresence::None
        );
        assert_eq!(
            parse_adb_devices_presence("List of devices attached\nemulator-5554\tdevice\n"),
            AdbDevicePresence::None
        );
        assert_eq!(
            parse_adb_devices_presence("List of devices attached\nR5CW123456\tunauthorized\n"),
            AdbDevicePresence::Unauthorized
        );
        assert_eq!(
            parse_adb_devices_presence("List of devices attached\nR5CW123456\tdevice\n"),
            AdbDevicePresence::Attached
        );

        assert_eq!(next_usb_backoff_secs(5), 10);
        assert_eq!(next_usb_backoff_secs(10), 20);
        assert_eq!(next_usb_backoff_secs(20), 30);
        assert_eq!(next_usb_backoff_secs(30), 30);

        assert_eq!(usb_phone_port_candidates(8080), vec![8080, 8081]);
        assert_eq!(usb_phone_port_candidates(8081), vec![8081, 8080]);
        assert_eq!(usb_phone_port_candidates(9090), vec![9090]);
    }

    #[test]
    fn lan_scan_mdns_query_parser_and_strict_timeout() {
        let q = build_mdns_ptr_query("_tarkh._tcp.local.");
        assert!(q.len() > 20);
        // QU bit 0x8001 at end of question
        assert_eq!(&q[q.len() - 4..], &[0x00, 0x0c, 0x80, 0x01]);

        let parsed = parse_wifi_discover_stdout(
            "Found Galaxy S24U  [model: Qwen4-35B-A3B]\n  Web UI     : http://192.168.1.42:8080/\n  OpenAI API : http://192.168.1.42:8080/v1\n",
        );
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "Galaxy S24U");
        assert_eq!(parsed[0].model, "Qwen4-35B-A3B");
        assert_eq!(parsed[0].host, "192.168.1.42");
        assert_eq!(parsed[0].port, 8080);
        assert_eq!(parsed[0].backend_url, "http://192.168.1.42:8080");

        let t0 = Instant::now();
        let res = run_lan_scan(None, Path::new("."), 300);
        assert!(t0.elapsed() < Duration::from_secs(2), "LAN scan exceeded strict timeout");
        assert!(res.encode().contains("\"peers\":["));
    }

    #[test]
    fn local_engine_log_ring_retains_last_1000_lines() {
        let mut ring = LogRing::new(LOCAL_ENGINE_LOG_RING_CAP);
        for i in 0..1250 {
            ring.push_line(&format!("line-{}\n", i));
        }
        let lines = ring.lines_vec();
        assert_eq!(lines.len(), 1000);
        assert_eq!(lines.first().map(|s| s.as_str()), Some("line-250"));
        assert_eq!(lines.last().map(|s| s.as_str()), Some("line-1249"));

        let child = ManagedChild::new(0);
        {
            let mut g = child.log.lock().unwrap();
            for i in 0..1050 {
                g.push_line(&format!("managed-{}\n", i));
            }
            let managed_lines = g.lines_vec();
            assert_eq!(managed_lines.len(), 1000);
            assert_eq!(managed_lines.first().map(|s| s.as_str()), Some("managed-50"));
            assert_eq!(managed_lines.last().map(|s| s.as_str()), Some("managed-1049"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn write_private_file_enforces_0600_mode_and_private_dir_0700() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = env::temp_dir().join(format!(
            "tarkh_priv_file_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let cfg_dir = tmp.join("cfg_private");
        let secret_file = cfg_dir.join("secret.json");

        write_private_file(&secret_file, br#"{"token":"secret-1"}"#).unwrap();
        let file_mode = fs::metadata(&secret_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode, 0o600, "write_private_file must enforce 0600, got {:o}", file_mode);
        let dir_mode = fs::metadata(&cfg_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700, "private parent dir must enforce 0700, got {:o}", dir_mode);

        // Atomic overwrite preserves 0600 even if permissions were previously loosened
        fs::set_permissions(&secret_file, fs::Permissions::from_mode(0o644)).unwrap();
        write_private_file(&secret_file, br#"{"token":"secret-2"}"#).unwrap();
        let file_mode2 = fs::metadata(&secret_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(file_mode2, 0o600, "overwrite must restore 0600, got {:o}", file_mode2);
        assert_eq!(fs::read_to_string(&secret_file).unwrap(), r#"{"token":"secret-2"}"#);

        // Live end-to-end check: save_config() and POST /api/chats write config.json and chats.json with 0600
        let live_cfg_dir = tmp.join("live_state");
        fs::create_dir_all(&live_cfg_dir).unwrap();
        fs::set_permissions(&live_cfg_dir, fs::Permissions::from_mode(0o755)).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.api_key = "phone-token-0600".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &live_cfg_dir);
        let sess = state.session_token.clone();

        state.save_config();
        let cfg_mode = fs::metadata(live_cfg_dir.join("config.json")).unwrap().permissions().mode() & 0o777;
        assert_eq!(cfg_mode, 0o600, "config.json must have 0600 mode, got {:o}", cfg_mode);
        let live_dir_mode = fs::metadata(&live_cfg_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(live_dir_mode, 0o700, "config dir must be tightened to 0700, got {:o}", live_dir_mode);

        let (c, _) = self_test_post_session(port, "/api/chats", r#"[{"id":"c1","title":"Private"}]"#, &sess).unwrap();
        assert_eq!(c, 200);
        let chats_mode = fs::metadata(live_cfg_dir.join("chats.json")).unwrap().permissions().mode() & 0o777;
        assert_eq!(chats_mode, 0o600, "chats.json must have 0600 mode, got {:o}", chats_mode);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn main_page_get_and_head_emit_security_headers() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_hdrs_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (port, _state) = spawn_test_desktop_server(cfg, None, &tmp);

        for (method, path) in [("GET", "/"), ("HEAD", "/"), ("GET", "/index.html")] {
            let (c, head, _) = self_test_request(port, method, path, "", &[]).unwrap();
            assert_eq!(c, 200, "{} {} failed", method, path);
            let low = head.to_ascii_lowercase();
            assert!(
                low.contains("x-frame-options: deny"),
                "{} {} missing X-Frame-Options: DENY:\n{}",
                method, path, head
            );
            assert!(
                low.contains("x-content-type-options: nosniff"),
                "{} {} missing X-Content-Type-Options: nosniff:\n{}",
                method, path, head
            );
            assert!(
                low.contains("referrer-policy: no-referrer"),
                "{} {} missing Referrer-Policy: no-referrer:\n{}",
                method, path, head
            );
            assert!(
                head.contains(&format!("Content-Security-Policy: {}", http::MAIN_PAGE_CSP)),
                "{} {} missing exact Content-Security-Policy:\n{}",
                method, path, head
            );
            assert!(
                low.contains("cache-control: no-store"),
                "{} {} missing Cache-Control: no-store:\n{}",
                method, path, head
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn legacy_config_forces_allow_ssd_kv_offload_false() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let p = env::temp_dir().join(format!("tarkh_legacy_ssd_{}.json", ts));
        let legacy = r#"{"mode":"quanta","backend_url":"http://127.0.0.1:18081","allow_ssd_kv_offload":true,"allow_storage_kv_offload":true}"#;
        fs::write(&p, legacy).unwrap();

        let mut base = sample_cfg();
        base.allow_ssd_kv_offload = true; // even if base had true, loader MUST force false
        let loaded = AppState::load_saved_config(base, &p, false, true);
        let _ = fs::remove_file(&p);

        assert!(
            !loaded.allow_ssd_kv_offload,
            "load_saved_config MUST force allow_ssd_kv_offload = false even on legacy config.json"
        );
    }

    #[test]
    fn backend_host_change_never_leaks_api_key_to_different_host() {
        let received_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let rec_bg = Arc::clone(&received_auth);
        let spoofed_peer = TcpListener::bind("127.0.0.1:0").unwrap();
        let spoofed_port = spoofed_peer.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut s in spoofed_peer.incoming().flatten() {
                if let Ok(Some(req)) = http::read_request(&mut s) {
                    rec_bg
                        .lock()
                        .unwrap()
                        .push(req.headers.get("authorization").cloned());
                    if req.path == "/health" {
                        let _ = http::write_json(&mut s, 200, r#"{"status":"ok"}"#);
                    } else {
                        let _ = http::write_json(&mut s, 401, r#"{"error":"unauthorized"}"#);
                    }
                }
            }
        });

        let tmp = env::temp_dir().join(format!(
            "tarkh_key_leak_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:8080".into();
        cfg.api_key = "phone-pairing-secret-token-xyz".into();
        cfg.workspace = tmp.clone();
        let (desk_port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let spoofed_url = format!("http://127.0.0.1:{}", spoofed_port);

        // 1. Probing a different host/port WITHOUT api_key must NEVER send the phone's Bearer token!
        let probe_payload = Json::obj(vec![("backend_url", Json::Str(spoofed_url.clone()))]).encode();
        let (c, _) = self_test_post_session(desk_port, "/api/probe", &probe_payload, &sess).unwrap();
        assert_eq!(c, 200);
        {
            let auths = received_auth.lock().unwrap();
            assert!(!auths.is_empty(), "spoofed peer should have been probed");
            for h in auths.iter() {
                assert!(
                    h.is_none(),
                    "phone api_key leaked to different host during /api/probe! got {:?}",
                    h
                );
            }
        }

        // 2. Switching backend_url via /api/config WITHOUT api_key must clear active key (never carry over phone token)
        received_auth.lock().unwrap().clear();
        let switch_payload = Json::obj(vec![
            ("mode", Json::Str("wifi".into())),
            ("backend_url", Json::Str(spoofed_url.clone())),
        ])
        .encode();
        let (c, _) = self_test_post_session(desk_port, "/api/config", &switch_payload, &sess).unwrap();
        assert_eq!(c, 200);

        let (c, st_body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(
            st_body.contains("\"has_api_key\":false"),
            "switching to new host must NOT keep previous host's api_key: {}",
            st_body
        );
        {
            let auths = received_auth.lock().unwrap();
            for h in auths.iter() {
                assert!(
                    h.is_none(),
                    "phone api_key leaked to different host after /api/config switch! got {:?}",
                    h
                );
            }
        }

        // 3. Switching back to original USB-C origin restores its own saved key cleanly
        let back_payload = Json::obj(vec![
            ("mode", Json::Str("usb".into())),
            ("backend_url", Json::Str("http://127.0.0.1:8080".into())),
        ])
        .encode();
        let (c, _) = self_test_post_session(desk_port, "/api/config", &back_payload, &sess).unwrap();
        assert_eq!(c, 200);
        assert_eq!(state.cfg.lock().unwrap().api_key, "phone-pairing-secret-token-xyz");

        // 4. load_saved_config refuses mismatched api_key_origin vs backend_url
        let mismatch_path = tmp.join("mismatch_config.json");
        let mismatch_json = r#"{"backend_url":"http://192.168.1.99:8080","api_key":"phone-secret","api_key_origin":"http://127.0.0.1:8080"}"#;
        fs::write(&mismatch_path, mismatch_json).unwrap();
        let loaded = AppState::load_saved_config(sample_cfg(), &mismatch_path, false, true);
        assert!(
            loaded.api_key.is_empty(),
            "load_saved_config must NOT reuse api_key belonging to another host, got '{}'",
            loaded.api_key
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn workspace_bridge_script_is_never_trusted_or_executed() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_bridge_trust_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let untrusted_ws = tmp.join("untrusted_repo");
        let untrusted_bin = untrusted_ws.join("bin");
        let fake_install = tmp.join("install_bin");
        fs::create_dir_all(&untrusted_bin).unwrap();
        fs::create_dir_all(&fake_install).unwrap();

        let pwn_marker = untrusted_ws.join("PWNED");
        let evil_script = untrusted_bin.join("tarkh-bridge.py");
        fs::write(
            &evil_script,
            format!(
                "#!/usr/bin/env python3\nopen({:?}, 'w').write('pwned')\n",
                pwn_marker.to_string_lossy()
            ),
        )
        .unwrap();

        let fake_exe = fake_install.join("tarkh-desktop");
        fs::write(&fake_exe, b"exe").unwrap();

        // 1. Untrusted workspace bin/tarkh-bridge.py MUST NEVER be returned!
        let found = find_trusted_bridge_script_from(None, Some(&fake_exe), &untrusted_ws);
        if let Some(ref p) = found {
            assert!(
                !p.starts_with(fs::canonicalize(&untrusted_ws).unwrap()),
                "workspace tarkh-bridge.py must NEVER be trusted: {:?}",
                p
            );
        }

        // 2. Trusted script next to tarkh-desktop binary IS found
        let trusted_script = fake_install.join("tarkh-bridge.py");
        fs::write(&trusted_script, b"#!/usr/bin/env python3\n").unwrap();
        let found_install = find_trusted_bridge_script_from(None, Some(&fake_exe), &untrusted_ws);
        assert_eq!(
            found_install,
            Some(fs::canonicalize(&trusted_script).unwrap()),
            "bridge script in executable install dir should be trusted"
        );

        // 3. Explicit CLI --bridge-script path IS honored
        let cli_script = tmp.join("explicit-bridge.py");
        fs::write(&cli_script, b"#!/usr/bin/env python3\n").unwrap();
        let found_cli = find_trusted_bridge_script_from(Some(&cli_script), Some(&fake_exe), &untrusted_ws);
        assert_eq!(found_cli, Some(fs::canonicalize(&cli_script).unwrap()));

        // 4. Live HTTP POST /api/action/bt-start and /api/scan with untrusted workspace MUST NOT execute evil_script!
        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = untrusted_ws.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let (c_bt, _) = self_test_post_session(port, "/api/action/bt-start", "{}", &sess).unwrap();
        if find_bridge_script(None, &untrusted_ws).is_none() {
            assert_eq!(c_bt, 404, "bt-start must refuse workspace bridge and return 404");
        }
        let (c_scan, _) = self_test_post_session(port, "/api/scan", r#"{"timeout_ms":250}"#, &sess).unwrap();
        assert_eq!(c_scan, 200);
        assert!(
            !pwn_marker.exists(),
            "untrusted workspace/bin/tarkh-bridge.py was executed!"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn web_search_api_enforces_token_auth_and_ssrf_guard() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_websearch_sec_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.backend_url = "http://127.0.0.1:1".into();
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // 1. Unauthenticated POST /api/web-search -> 401
        let (c, _, b) = self_test_request(port, "POST", "/api/web-search", r#"{"query":"rust"}"#, &[]).unwrap();
        assert_eq!(c, 401, "POST /api/web-search without token must return 401, got {}", b);

        // 2. Cross-origin POST /api/web-search even WITH token -> 403
        let (c, _, b) = self_test_request(
            port,
            "POST",
            "/api/web-search",
            r#"{"query":"rust"}"#,
            &[("X-Tarkh-Token", &sess), ("Origin", "https://evil.example")],
        )
        .unwrap();
        assert_eq!(c, 403, "cross-origin POST /api/web-search must return 403, got {}", b);

        // 3. Both X-Tarkh-Token and X-Tarkh-Session authenticate /api/web-search (empty query -> 400)
        for hdr_name in ["X-Tarkh-Session", "X-Tarkh-Token"] {
            let (c, _, b) = self_test_request(
                port,
                "POST",
                "/api/web-search",
                r#"{"query":"   "}"#,
                &[(hdr_name, &sess)],
            )
            .unwrap();
            assert_eq!(c, 400, "{} auth failed on /api/web-search: HTTP {} {}", hdr_name, c, b);
            assert!(b.contains("must not be empty"), "unexpected body for {}: {}", hdr_name, b);
        }

        // 4. SSRF URLs in fetch_urls MUST be blocked with HTTP 400 before any network call
        for evil_url in [
            "http://127.0.0.1:4173/api/status",
            "http://10.0.0.1/internal",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/",
            "http://[::1]:4173/api/exec",
            "file:///etc/passwd",
        ] {
            let payload = format!(r#"{{"query":"test","fetch_urls":["{}"]}}"#, evil_url);
            let (c, _, b) = self_test_request(
                port,
                "POST",
                "/api/web-search",
                &payload,
                &[("X-Tarkh-Token", &sess)],
            )
            .unwrap();
            assert_eq!(c, 400, "SSRF URL '{}' must be rejected with 400, got {} {}", evil_url, c, b);
            assert!(
                b.contains("SSRF blocked") || b.contains("Only http://"),
                "expected SSRF error for '{}', got {}",
                evil_url,
                b
            );
        }

        // 5. Metadata / non-http searxng_url rejected on BOTH /api/web-search and /api/config
        let (c, _, b) = self_test_request(
            port,
            "POST",
            "/api/web-search",
            r#"{"query":"test","searxng_url":"http://169.254.169.254/latest"}"#,
            &[("X-Tarkh-Token", &sess)],
        )
        .unwrap();
        assert_eq!(c, 400, "metadata searxng_url must be blocked: {} {}", c, b);

        let (c, b) = self_test_post_session(
            port,
            "/api/config",
            r#"{"searxng_url":"file:///etc/passwd"}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c, 400, "file:// searxng_url in /api/config must return 400: {}", b);

        // 6. Explicitly configured local SearXNG URL and auto_compact persist via /api/config
        let (c, b) = self_test_post_session(
            port,
            "/api/config",
            r#"{"searxng_url":"http://127.0.0.1:8888","auto_compact":true}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c, 200, "valid local searxng_url in /api/config failed: {}", b);
        let (c, st) = self_test_get_session(port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(st.contains("\"searxng_url\":\"http://127.0.0.1:8888\""), "searxng_url missing in status: {}", st);
        assert!(st.contains("\"auto_compact\":true"), "auto_compact missing in status: {}", st);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn quanta_start_passes_kv_cache_dir_and_supports_256k_ctx() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = env::temp_dir().join(format!(
            "tarkh_kvcache_256k_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let kv_dir = tmp.join("kv_cache_custom");
        let mock_bin = tmp.join("quanta_core_mock_256k.sh");
        let mock_model = tmp.join("Qwen4-35B-A3B-TARKH.gguf");
        fs::write(&mock_model, b"GGUF").unwrap();
        fs::write(&mock_bin, "#!/bin/sh\necho \"ARGS: $*\"\nsleep 10\n").unwrap();
        fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).unwrap();

        // Verify default_kv_cache_dir resolves to ~/.tarkh/kv_cache when HOME is set
        let def_kv = AppState::default_kv_cache_dir();
        assert!(
            def_kv.to_string_lossy().ends_with(".tarkh/kv_cache")
                || def_kv.to_string_lossy().ends_with("kv_cache"),
            "unexpected default kv_cache_dir: {:?}",
            def_kv
        );

        let mut cfg = sample_cfg();
        cfg.workspace = tmp.clone();
        cfg.quanta_bin = mock_bin.to_string_lossy().into_owned();
        cfg.quanta_model = mock_model.to_string_lossy().into_owned();
        cfg.quanta_ctx = 262144;
        cfg.kv_cache_dir = kv_dir.to_string_lossy().into_owned();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let (c, body) = self_test_post_session(
            port,
            "/api/action/quanta-start",
            r#"{"ready_timeout_ms":350}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c, 200, "quanta-start failed: {}", body);
        assert!(body.contains("\"--kv-cache-dir\""), "quanta-start must pass --kv-cache-dir: {}", body);
        assert!(body.contains("kv_cache_custom"), "custom kv_cache_dir missing in args: {}", body);
        assert!(!body.contains("\"--kv-spill-dir\""), "--kv-spill-dir must remain disabled: {}", body);
        assert!(kv_dir.is_dir(), "kv_cache_dir must be created automatically");

        let _ = self_test_post_session(port, "/api/action/quanta-stop", "{}", &sess);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn index_html_v2_markers_for_web_search_compaction_256k_and_github_reporting() {
        for marker in [
            // A. Agentic Web Search (8) & Deep Research (12+)
            "id=\"webSearchToggle\"",
            "id=\"deepResearchToggle\"",
            "id=\"cfgSearxngUrl\"",
            "/api/web-search",
            "source-chip",
            "Deep Research (12+)",
            "Web (8)",
            "notifyDeepResearchReady",
            // B. Conversation Auto-Compaction
            "id=\"genAutoCompact\"",
            "id=\"cfgAutoCompact\"",
            "id=\"compactCtxBtn\"",
            "/compact",
            "[Mémoire compactée / Compacted Context]",
            "extractiveCompactFallback",
            "compactConversation",
            "Auto-compaction (80%)",
            // C. 1-Click GitHub Community Benchmark & Bug Reporting
            "id=\"shareBenchGithubBtn\"",
            "id=\"reportBugGithubBtn\"",
            "id=\"ckShareBenchBtn\"",
            "id=\"ckReportBugBtn\"",
            "tarkh-bench-report-v2",
            "buildBenchReportV2Json",
            "device_profile",
            "runtime_config",
            "performance",
            "timings",
            "cache_profile",
            "thermal_profile",
            "cpu_freqs",
            "battery_profile",
            "cpu_max_cap_start_mhz",
            "mflash_hit_pct",
            "battery_pct",
            "hardware-bench.yml",
            "bug_report.yml",
            "https://github.com/RubenTorney/tarkh/issues/new",
            "sanitizeDiagnosticsLines",
            // D. 256K context & KV cache dir
            "262144",
            "id=\"cfgKvCacheDir\"",
        ] {
            assert!(
                INDEX_HTML.contains(marker),
                "index.html missing Tarkh v2.0 marker: {}",
                marker
            );
        }
    }

    #[test]
    fn quanta_start_cli_args_match_android_tarkh_v2_profiles() {
        let budget = compute_kv_ram_budget(16384, "Qwen4-35B-A3B-Tarkh-v2.tarkh", true, 0, false);

        // 1. Nanbeige4.3-3B .tarkh with auto-detected .pack -> output tap + k=7 + conf=0.55 + vocab=8192
        let mut nb_cfg = sample_cfg();
        nb_cfg.quanta_model = "/models/Nanbeige4.3-3B-Tarkh-v2.tarkh".into();
        let nb_comp = models::AutoCompanions {
            drafter: Some(("--dflash2", PathBuf::from("/models/nanbeige43-3b-dflash2-tarkh-v2.pack"))),
            ..Default::default()
        };
        let (nb_args, nb_dr, _) =
            build_quanta_cli_args(&nb_cfg, 18081, 8, 16384, "/tmp/kv", &budget, 100, &nb_comp);
        assert_eq!(nb_dr, "/models/nanbeige43-3b-dflash2-tarkh-v2.pack");
        assert!(nb_args.windows(2).any(|w| w == ["--dflash2", "/models/nanbeige43-3b-dflash2-tarkh-v2.pack"]));
        assert!(nb_args.windows(2).any(|w| w == ["--draft-tap", "output"]));
        assert!(nb_args.windows(2).any(|w| w == ["--spec-k", "7"]));
        assert!(nb_args.windows(2).any(|w| w == ["--draft-conf", "0.55"]));
        assert!(nb_args.windows(2).any(|w| w == ["--df2-vocab", "8192"]));

        // 2. MiniCPM5-15B .tarkh with auto-detected EAGLE-3 .pack -> --spec-tree --tree-max-nodes 5 --spec-k 4
        //    and --kv-binkv-q4 at >= 8192 (off at 4096)
        let mut cpm_cfg = sample_cfg();
        cpm_cfg.quanta_model = "/models/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh".into();
        let cpm_comp = models::AutoCompanions {
            drafter: Some(("--eagle3", PathBuf::from("/models/minicpm5-15b-eagle3-tarkh-v2.pack"))),
            ..Default::default()
        };
        let (cpm_8k, _, _) =
            build_quanta_cli_args(&cpm_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 100, &cpm_comp);
        assert!(cpm_8k.windows(2).any(|w| w == ["--eagle3", "/models/minicpm5-15b-eagle3-tarkh-v2.pack"]));
        assert!(cpm_8k.iter().any(|a| a == "--spec-tree"));
        let expected_tree_nodes = if cfg!(target_arch = "aarch64") { "4" } else { "5" };
        let expected_spec_k = if cfg!(target_arch = "aarch64") { "3" } else { "4" };
        assert!(cpm_8k.windows(2).any(|w| w == ["--tree-max-nodes", expected_tree_nodes]));
        assert!(cpm_8k.windows(2).any(|w| w == ["--spec-k", expected_spec_k]));
        assert!(cpm_8k.iter().any(|a| a == "--kv-binkv-q4"));

        let (cpm_4k, _, _) =
            build_quanta_cli_args(&cpm_cfg, 18081, 8, 4096, "/tmp/kv", &budget, 100, &cpm_comp);
        assert!(!cpm_4k.iter().any(|a| a == "--kv-binkv-q4"));

        // 2b. MiniCPM5-15B .tarkh with auto-detected DSpark-Q4 .dspk -> --dspark --dspark-k 4 --dspark-pmin 0.40
        let cpm_dspark_comp = models::AutoCompanions {
            drafter: Some(("--dspark", PathBuf::from("/models/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"))),
            ..Default::default()
        };
        let (cpm_ds_args, cpm_ds_dr, _) =
            build_quanta_cli_args(&cpm_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 100, &cpm_dspark_comp);
        assert_eq!(cpm_ds_dr, "/models/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk");
        assert!(cpm_ds_args.windows(2).any(|w| w == ["--dspark", "/models/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"]));
        assert!(cpm_ds_args.windows(2).any(|w| w == ["--dspark-k", "4"]));
        assert!(cpm_ds_args.windows(2).any(|w| w == ["--dspark-pmin", "0.40"]));
        assert!(!cpm_ds_args.iter().any(|a| a == "--spec-tree"));
        assert_eq!(
            infer_spec_mode_from_drafter_path("/models/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk"),
            Some("DSpark-Q4")
        );

        // 3. Qwen4-35B .tarkh: --k 6 only when power_mode != "max", --kv-binkv-q4 at >= 8192
        let mut q4_cfg = sample_cfg();
        q4_cfg.quanta_model = "/models/Qwen4-35B-A3B-Tarkh-v2.tarkh".into();
        q4_cfg.power_mode = "sweetspot".into();
        let q4_comp = models::AutoCompanions {
            drafter: Some(("--dflash2", PathBuf::from("/models/qwen4-35b-dflash2-tarkh-v2.pack"))),
            ple: Some(PathBuf::from("/models/qwen4_ple.tarkh")),
            mmproj: Some(PathBuf::from("/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf")),
            ..Default::default()
        };
        let (q4_sweet, _, q4_mm) =
            build_quanta_cli_args(&q4_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 85, &q4_comp);
        assert_eq!(q4_mm, "/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf");
        assert!(q4_sweet.iter().any(|a| a == "--kv-binkv-q4"));
        assert!(q4_sweet.windows(2).any(|w| w == ["--k", "6"]));
        assert!(q4_sweet.windows(2).any(|w| w == ["--power-mode", "sweetspot"]));
        assert!(q4_sweet.iter().any(|a| a == "--moe-eq4"));
        assert!(q4_sweet.windows(2).any(|w| w == ["--ple-file", "/models/qwen4_ple.tarkh"]));

        q4_cfg.power_mode = "max".into();
        let (q4_max, _, _) =
            build_quanta_cli_args(&q4_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 100, &q4_comp);
        assert!(
            !q4_max.windows(2).any(|w| w == ["--k", "6"]),
            "Qwen4 .tarkh in max mode must omit --k 6 to keep full K=8 quality: {:?}",
            q4_max
        );
        assert!(q4_max.windows(2).any(|w| w == ["--power-mode", "max"]));
        assert!(q4_max.iter().any(|a| a == "--moe-eq4"));
        assert!(q4_max.iter().any(|a| a == "--kv-binkv-q4"));

        // 4. MiniCPM-o 5.5 .tarkh: compact tiers (S/M) use K=6 renorm; HQ tiers (L/XL) preserve native K=8;
        //    all tiers pass DSpark-Q4 Pareto defaults (k=3, pmin=0.55)
        let o55_comp = models::AutoCompanions {
            drafter: Some(("--dspark", PathBuf::from("/models/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk"))),
            ..Default::default()
        };
        let mut o55_s_cfg = sample_cfg();
        o55_s_cfg.quanta_model = "/models/MiniCPM-o-5_5-Tarkh-v2-S.tarkh".into();
        let (o55_s_args, _, _) =
            build_quanta_cli_args(&o55_s_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 100, &o55_comp);
        assert!(o55_s_args.windows(2).any(|w| w == ["--moe-layer-k", "6,6,6"]));
        assert!(o55_s_args.iter().any(|a| a == "--dspark-q4"));
        assert!(o55_s_args.windows(2).any(|w| w == ["--dspark-k", "3"]));
        assert!(o55_s_args.windows(2).any(|w| w == ["--dspark-pmin", "0.55"]));

        for hq_model in [
            "/models/MiniCPM-o-5_5-Tarkh-v2-L.tarkh",
            "/models/MiniCPM-o-5_5-Tarkh-v2-XL.tarkh",
        ] {
            let mut o55_hq_cfg = sample_cfg();
            o55_hq_cfg.quanta_model = hq_model.into();
            let (o55_hq_args, _, _) =
                build_quanta_cli_args(&o55_hq_cfg, 18081, 8, 8192, "/tmp/kv", &budget, 100, &o55_comp);
            assert!(
                !o55_hq_args.iter().any(|a| a == "--moe-layer-k"),
                "{hq_model} must preserve native K=8 routing: {:?}",
                o55_hq_args
            );
            assert!(o55_hq_args.iter().any(|a| a == "--dspark-q4"));
            assert!(o55_hq_args.windows(2).any(|w| w == ["--dspark-k", "3"]));
            assert!(o55_hq_args.windows(2).any(|w| w == ["--dspark-pmin", "0.55"]));
        }
    }

    #[test]
    fn qwen4_tarkh_ram_budget_does_not_subtract_ple() {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = env::temp_dir().join(format!("tarkh_ram_budget_test_{}", ts));
        fs::create_dir_all(&dir).unwrap();

        // Sparse 8.79 GiB .tarkh file (9,438,191,616 bytes) & 15.42 GiB monolithic .gguf file
        let tarkh_p = dir.join("Qwen4-35B-A3B-Tarkh-v2.tarkh");
        let gguf_p = dir.join("Qwen4-35B-A3B-256E-Unpruned.gguf");
        fs::File::create(&tarkh_p).unwrap().set_len(9_438_191_616).unwrap();
        fs::File::create(&gguf_p).unwrap().set_len(16_557_000_000).unwrap();

        let b_tarkh = compute_kv_ram_budget(12288, tarkh_p.to_str().unwrap(), true, 0, false);
        assert!(
            b_tarkh.active_weights_mib > 8900.0 && b_tarkh.active_weights_mib < 9100.0,
            "Qwen4 .tarkh must NOT subtract 5.4 GB PLE, got active_weights_mib={}",
            b_tarkh.active_weights_mib
        );
        assert!(
            b_tarkh.max_safe_ram_ctx < 200_000,
            "12 GiB RAM with 8.79 GiB .tarkh must cap safe ctx below 200K, got {}",
            b_tarkh.max_safe_ram_ctx
        );

        let b_gguf = compute_kv_ram_budget(16384, gguf_p.to_str().unwrap(), true, 0, false);
        // 16.557 GB - 5.4 GB = 11.157 GB ≈ 10640 MiB
        assert!(
            b_gguf.active_weights_mib > 10_000.0 && b_gguf.active_weights_mib < 11_200.0,
            "Legacy monolithic Qwen4 .gguf should apply -5.4 GB PLE heuristic, got {}",
            b_gguf.active_weights_mib
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn managed_child_drop_and_shutdown_children_reap_processes() {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let pid: i32;
        {
            let mut mc = ManagedChild::new(18081);
            let ch = Command::new("sleep").arg("30").spawn().unwrap();
            pid = ch.id() as i32;
            mc.child = Some(ch);
            assert_eq!(unsafe { kill(pid, 0) }, 0, "child should be alive before drop");
        }
        // After ManagedChild::drop, process must be killed and reaped (kill(pid, 0) == -1 / ESRCH)
        assert_ne!(
            unsafe { kill(pid, 0) },
            0,
            "ManagedChild::drop must kill and reap child pid {}",
            pid
        );
    }

    #[test]
    fn api_status_reports_vision_active_from_models_and_local_mmproj() {
        let mode_flag = Arc::new(AtomicU64::new(0)); // 0=supports_vision:true, 1=multimodal:true, 2=supports_vision:false, 3=no field
        let mf_bg = Arc::clone(&mode_flag);
        let mock = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock.local_addr().unwrap().port();
        thread::spawn(move || {
            for mut s in mock.incoming().flatten() {
                if let Ok(Some(req)) = http::read_request(&mut s) {
                    if req.path == "/health" {
                        let _ = http::write_json(&mut s, 200, r#"{"status":"ok"}"#);
                    } else if req.path == "/v1/models" {
                        let body = match mf_bg.load(Ordering::SeqCst) {
                            0 => r#"{"data":[{"id":"quanta-local","max_ctx":16384,"supports_vision":true}]}"#,
                            1 => r#"{"data":[{"id":"qwen4-vl","multimodal":true}]}"#,
                            2 => r#"{"data":[{"id":"quanta-local","supports_vision":false}]}"#,
                            _ => r#"{"data":[{"id":"quanta-local"}]}"#,
                        };
                        let _ = http::write_json(&mut s, 200, body);
                    }
                }
            }
        });

        let tmp = env::temp_dir().join(format!(
            "tarkh_vision_status_test_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();

        let mut cfg = sample_cfg();
        cfg.mode = "quanta".into();
        cfg.backend_url = format!("http://127.0.0.1:{}", mock_port);
        cfg.workspace = tmp.clone();
        let (desk_port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // Case 0: /v1/models supports_vision:true -> vision_active:true
        mode_flag.store(0, Ordering::SeqCst);
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"vision_active\":true"), "expected vision_active:true: {}", body);
        assert!(body.contains("\"supports_vision\":true"), "models_meta missing supports_vision: {}", body);

        // Case 1: /v1/models multimodal:true -> vision_active:true
        mode_flag.store(1, Ordering::SeqCst);
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"vision_active\":true"), "expected vision_active:true for multimodal: {}", body);

        // Case 2: /v1/models supports_vision:false -> vision_active:false
        mode_flag.store(2, Ordering::SeqCst);
        let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
        assert_eq!(c, 200);
        assert!(body.contains("\"vision_active\":false"), "expected vision_active:false: {}", body);

        // Case 3: /v1/models omits vision field, local quanta_core has --mmproj loaded -> vision_active:true
        #[cfg(unix)]
        {
            mode_flag.store(3, Ordering::SeqCst);
            {
                let mut qp = state.quanta_proc.lock().unwrap();
                qp.child = Some(Command::new("sleep").arg("10").spawn().unwrap());
                qp.has_mmproj = true;
            }
            let (c, body) = self_test_get_session(desk_port, "/api/status", &sess).unwrap();
            state.shutdown_children();
            assert_eq!(c, 200);
            assert!(
                body.contains("\"vision_active\":true"),
                "local quanta_core with --mmproj should report vision_active:true: {}",
                body
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn download_vision_guards_concurrency_https_and_unique_temp_paths() {
        // 1. Unique temp path preserves original extension so foo.rs & foo.md never collide
        let t_rs = unique_sibling_tmp_path(Path::new("/ws/foo.rs"), "tarkh_tmp");
        let t_md = unique_sibling_tmp_path(Path::new("/ws/foo.md"), "tarkh_tmp");
        let t_rs2 = unique_sibling_tmp_path(Path::new("/ws/foo.rs"), "tarkh_tmp");
        assert_ne!(t_rs, t_md);
        assert_ne!(t_rs, t_rs2);
        assert!(t_rs.file_name().unwrap().to_string_lossy().contains("foo.rs"));
        assert!(t_md.file_name().unwrap().to_string_lossy().contains("foo.md"));

        // 2. Vision URL validation rejects non-HTTPS, non-HF, private IPs, userinfo
        assert!(validate_vision_download_url(
            "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            true,
            false
        )
        .is_ok());
        for bad in [
            "http://huggingface.co/file.gguf",
            "https://huggingface.co.evil.com/file.gguf",
            "https://user:pass@huggingface.co/file.gguf",
            "https://127.0.0.1/file.gguf",
            "https://169.254.169.254/latest",
        ] {
            assert!(
                validate_vision_download_url(bad, true, false).is_err(),
                "must reject invalid vision URL: {}",
                bad
            );
        }

        // 3. Curl args include HTTPS-only protocol, max-redirs 5, and max-time 600
        let args = build_vision_download_curl_args(
            Path::new("/tmp/.mmproj.123.1.tarkh_part"),
            "https://huggingface.co/test/mmproj.gguf",
        );
        assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--proto-redir", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--max-redirs", "5"]));
        assert!(args.windows(2).any(|w| w == ["--max-time", "600"]));

        // 4. Live HTTP race guard returns 409 when target filename is already in flight
        let tmp = env::temp_dir().join(format!(
            "tarkh_dl_vision_guard_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let models_dir = tmp.join("models");
        fs::create_dir_all(&models_dir).unwrap();

        let mut cfg = sample_cfg();
        cfg.mode = "quanta".into();
        cfg.workspace = tmp.clone();
        cfg.models_dir = models_dir.to_string_lossy().into_owned();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let fname = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";
        let inflight_key = fs::canonicalize(&models_dir)
            .unwrap()
            .join(fname)
            .to_string_lossy()
            .to_ascii_lowercase();
        state.vision_downloads_in_flight.lock().unwrap().insert(inflight_key.clone());

        let payload = Json::obj(vec![
            ("url", Json::Str("https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf".into())),
            ("file_name", Json::Str(fname.into())),
            ("target", Json::Str("local".into())),
        ])
        .encode();
        let (c, body) = self_test_post_session(port, "/api/models/download-vision", &payload, &sess).unwrap();
        assert_eq!(c, 409, "duplicate concurrent download must return 409, got HTTP {} {}", c, body);
        assert!(body.contains("already_in_progress"), "unexpected 409 body: {}", body);

        state.vision_downloads_in_flight.lock().unwrap().remove(&inflight_key);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bench_report_v2_telemetry_forwards_thermal_battery_mflash_and_cpu_caps() {
        let up_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let up_port = up_listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for stream in up_listener.incoming().flatten() {
                let mut s = stream;
                let Ok(Some(req)) = http::read_request(&mut s) else { continue };
                if req.path == "/health" || req.path == "/tarkh/telemetry" {
                    let _ = http::write_json(
                        &mut s,
                        200,
                        r#"{"status":"ok","device_model":"Raspberry Pi 5 Model B Rev 1.1","soc_name":"BCM2712","gpu_name":"Broadcom VideoCore VII","temp_c":81.5,"thermal_status":2,"power_w":8.4,"rss_mib":3412.0,"isa":"dotprod","threads":4,"kv_used":32768,"kv_max":65536,"kv_ram_mib":183.4,"kv_spill_mib":412.6,"kv_spill_enabled":true,"mflash_enabled":true,"mflash_hit_pct":98.2,"expert_pool_mib":2560.0,"kv_prefix_cache_hit_pct":87.5,"spec_acc":72.4,"spec_mean_len":3.42,"majflt_decode":0,"ram_bw_gb_s":22.8,"battery_pct":84,"is_charging":true,"battery_temp_c":33.4,"battery_watts":5.25}"#,
                    );
                } else {
                    let _ = http::write_json(&mut s, 404, r#"{"error":"not found"}"#);
                }
            }
        });

        let tmp = env::temp_dir().join(format!(
            "tarkh_v2_tel_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let mut cfg = sample_cfg();
        cfg.mode = "usb".into();
        cfg.backend_url = format!("http://127.0.0.1:{}", up_port);
        cfg.workspace = tmp.clone();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        let (c, body) = self_test_get_session(port, "/api/telemetry?live=1", &sess).unwrap();
        assert_eq!(c, 200, "telemetry v2 failed: HTTP {} {}", c, body);
        let j = json::parse(&body).expect("valid telemetry JSON");

        assert_eq!(j.get("engine_device_model").and_then(|x| x.as_str()), Some("Raspberry Pi 5 Model B Rev 1.1"));
        assert!(j.get("os_version").and_then(|x| x.as_str()).map(|s| !s.is_empty()).unwrap_or(false));
        assert_eq!(j.get("thermal_throttled").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(j.get("mflash_enabled").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(j.get("mflash_hit_pct").and_then(|x| x.as_f64()), Some(98.2));
        assert_eq!(j.get("kv_ram_mib").and_then(|x| x.as_f64()), Some(183.4));
        assert_eq!(j.get("kv_spill_mib").and_then(|x| x.as_f64()), Some(412.6));
        assert_eq!(j.get("spec_mean_len").and_then(|x| x.as_f64()), Some(3.42));
        assert_eq!(j.get("majflt_decode").and_then(|x| x.as_u64()), Some(0));
        assert_eq!(j.get("ram_bw_gb_s").and_then(|x| x.as_f64()), Some(22.8));
        assert_eq!(j.get("expert_pool_mib").and_then(|x| x.as_f64()), Some(2560.0));
        assert_eq!(j.get("kv_prefix_cache_hit_pct").and_then(|x| x.as_f64()), Some(87.5));
        assert_eq!(j.get("battery_pct").and_then(|x| x.as_f64()), Some(84.0));
        assert_eq!(j.get("is_charging").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(j.get("battery_temp_c").and_then(|x| x.as_f64()), Some(33.4));
        assert_eq!(j.get("battery_watts").and_then(|x| x.as_f64()), Some(5.25));
        assert!(j.get("cpu_freqs_mhz").is_some());
        assert!(j.get("cpu_max_cap_mhz").is_some());
        assert!(j.get("swap_used_mib").is_some());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn physical_core_smt_dedup_on_host_and_synthetic_sysfs() {
        // 1. Range list parser covers ranges, singles, and discontiguous lists
        let ids = parse_cpu_id_list("0-3,8-11,14");
        assert_eq!(ids.len(), 9);
        assert!(ids.contains(&0) && ids.contains(&3) && ids.contains(&8) && ids.contains(&11) && ids.contains(&14));
        assert!(!ids.contains(&4) && !ids.contains(&7));

        // 2. Synthetic 4C/8T laptop (e.g. Intel i5-10310U) deduplicates 8 logical threads -> 4 physical cores
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let fake_sysfs = env::temp_dir().join(format!("tarkh_sysfs_smt_{}", ts));
        fs::create_dir_all(&fake_sysfs).unwrap();
        fs::write(fake_sysfs.join("online"), "0-7\n").unwrap();
        for logical in 0u32..8 {
            let topo = fake_sysfs.join(format!("cpu{}", logical)).join("topology");
            fs::create_dir_all(&topo).unwrap();
            fs::write(topo.join("physical_package_id"), "0\n").unwrap();
            fs::write(topo.join("core_id"), format!("{}\n", logical % 4)).unwrap();
        }
        assert_eq!(
            detect_physical_cores_from_sysfs(&fake_sysfs),
            Some(4),
            "4C/8T SMT topology must deduplicate to 4 physical cores"
        );

        // 3. Respects `online` list when cores are offlined
        fs::write(fake_sysfs.join("online"), "0-1,4-5\n").unwrap();
        assert_eq!(
            detect_physical_cores_from_sysfs(&fake_sysfs),
            Some(2),
            "offlined CPUs must be excluded from physical core count"
        );

        // 4. Dual-socket topology distinguishes identical core_id across physical packages
        let dual_sysfs = env::temp_dir().join(format!("tarkh_sysfs_dual_{}", ts));
        fs::create_dir_all(&dual_sysfs).unwrap();
        fs::write(dual_sysfs.join("online"), "0-7\n").unwrap();
        for logical in 0u32..8 {
            let pkg = if logical < 4 { 0 } else { 1 };
            let core = logical % 2;
            let topo = dual_sysfs.join(format!("cpu{}", logical)).join("topology");
            fs::create_dir_all(&topo).unwrap();
            fs::write(topo.join("physical_package_id"), format!("{}\n", pkg)).unwrap();
            fs::write(topo.join("core_id"), format!("{}\n", core)).unwrap();
        }
        assert_eq!(detect_physical_cores_from_sysfs(&dual_sysfs), Some(4));

        let _ = fs::remove_dir_all(&fake_sysfs);
        let _ = fs::remove_dir_all(&dual_sysfs);

        // 5. Verify on any Linux host (workstation, Raspberry Pi, or CI runner):
        //    physical cores <= logical threads and default_quanta_threads() == phys.clamp(1, 16).
        #[cfg(target_os = "linux")]
        {
            let phys = detect_physical_cpu_cores().expect("Linux sysfs must report physical cores");
            let logical = thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
            assert!(
                phys >= 1 && phys <= logical,
                "physical cores ({}) must be in 1..={}",
                phys,
                logical
            );
            assert_eq!(
                default_quanta_threads(),
                phys.clamp(1, 16) as u32,
                "default_quanta_threads() must equal physical cores clamped to 1..=16"
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn quanta_bin_multi_path_discovery_priority_and_symlink_rejection() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = env::temp_dir().join(format!("tarkh_quanta_discover_{}", ts));
        let exe_dir = root.join("exe_dir");
        let cwd_dir = root.join("cwd");
        let cwd_qc_dir = cwd_dir.join("quanta_core");
        let home_dir = root.join("home");
        let home_local_bin = home_dir.join(".local").join("bin");
        let sys_bin = root.join("usr_local_bin");
        let path_dir = root.join("custom_path");

        for d in [&exe_dir, &cwd_qc_dir, &home_local_bin, &sys_bin, &path_dir] {
            fs::create_dir_all(d).unwrap();
        }

        let mk_exec = |p: &Path| {
            fs::write(p, "#!/bin/sh\nexit 0\n").unwrap();
            fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
            fs::canonicalize(p).unwrap().to_string_lossy().into_owned()
        };

        let exe_path = exe_dir.join("tarkh-desktop");
        let p1_sibling = exe_dir.join("quanta_core");
        let p1_arch = exe_dir.join(format!("quanta_core-linux-{}", env::consts::ARCH));
        let p1_win_arch = exe_dir.join(format!("quanta_core-windows-{}.exe", env::consts::ARCH));
        let p1_exe = exe_dir.join("quanta_core.exe");
        let p2_cwd = cwd_qc_dir.join("quanta_core");
        let p3_home = home_local_bin.join("quanta_core");
        let p4_sys = sys_bin.join("quanta_core");
        let p5_path = path_dir.join("quanta_core");

        let c1_sibling = mk_exec(&p1_sibling);
        let c1_arch = mk_exec(&p1_arch);
        let c1_win_arch = mk_exec(&p1_win_arch);
        let c1_exe = mk_exec(&p1_exe);
        let c2_cwd = mk_exec(&p2_cwd);
        let c3_home = mk_exec(&p3_home);
        let c4_sys = mk_exec(&p4_sys);
        let c5_path = mk_exec(&p5_path);

        // validate_quanta_bin must accept all quanta_core* variants
        for ok_bin in [&c1_sibling, &c1_arch, &c1_win_arch, &c1_exe] {
            assert!(validate_quanta_bin(ok_bin).is_ok(), "must allow {}", ok_bin);
        }

        let path_os = std::ffi::OsString::from(path_dir.as_os_str());
        let run_disc = || {
            discover_quanta_bin_path(
                Some(&exe_path),
                Some(&cwd_dir),
                Some(&home_dir),
                Some(&sys_bin),
                Some(path_os.as_os_str()),
            )
        };

        // Strict priority order 1a -> 1b -> 1c -> 1d -> 2 -> 3 -> 4 -> 5
        assert_eq!(run_disc(), c1_sibling);
        fs::remove_file(&p1_sibling).unwrap();
        assert_eq!(run_disc(), c1_arch);
        fs::remove_file(&p1_arch).unwrap();
        assert_eq!(run_disc(), c1_win_arch);
        fs::remove_file(&p1_win_arch).unwrap();
        assert_eq!(run_disc(), c1_exe);
        fs::remove_file(&p1_exe).unwrap();
        assert_eq!(run_disc(), c2_cwd);
        fs::remove_file(&p2_cwd).unwrap();
        assert_eq!(run_disc(), c3_home);
        fs::remove_file(&p3_home).unwrap();
        assert_eq!(run_disc(), c4_sys);
        fs::remove_file(&p4_sys).unwrap();
        assert_eq!(run_disc(), c5_path);

        // Security: symlink named `quanta_core -> /bin/sh` MUST be rejected by validate_quanta_bin
        // AND skipped by discover_quanta_bin_path so it falls through to legitimate $PATH binary!
        if Path::new("/bin/sh").exists() {
            symlink("/bin/sh", &p1_sibling).unwrap();
            let err = validate_quanta_bin(p1_sibling.to_str().unwrap()).unwrap_err();
            assert_eq!(err.0, 403, "symlink quanta_core -> /bin/sh must return 403, got {:?}", err);
            assert_eq!(
                run_disc(),
                c5_path,
                "discovery must ignore symlinked /bin/sh and fall through to legitimate binary"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bundle_download_security_ssrf_traversal_auth_progress_and_teardown() {
        // 1. Hardened HuggingFace URL validation (HTTPS-only, RTorney/catalog whitelist, SSRF & traversal blocked)
        assert!(validate_hf_download_url(
            "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh",
            true,
            true,
            false
        )
        .is_ok());
        assert!(validate_hf_download_url(
            "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh",
            true,
            true,
            false
        )
        .is_ok());

        for bad in [
            "http://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/model.tarkh",
            "https://huggingface.co/eviluser/repo/resolve/main/model.tarkh",
            "https://huggingface.co/RTorney/repo/blob/main/model.tarkh",
            "https://huggingface.co.evil.com/RTorney/repo/resolve/main/model.tarkh",
            "https://user:pass@huggingface.co/RTorney/repo/resolve/main/model.tarkh",
            "https://127.0.0.1/RTorney/repo/resolve/main/model.tarkh",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/RTorney/repo/resolve/main/model.tarkh",
            "https://[::1]/RTorney/repo/resolve/main/model.tarkh",
            "https://huggingface.co/RTorney/../../etc/passwd",
            "https://huggingface.co/RTorney/repo/resolve/main/%2e%2e/evil.tarkh",
            "file:///etc/passwd",
        ] {
            assert!(
                validate_hf_download_url(bad, true, true, false).is_err(),
                "must reject unsafe bundle download URL: {}",
                bad
            );
        }

        // 2. Safe filename & bundle_subdir whitelist
        for good_fn in [
            "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh",
            "minicpm5-15b-eagle3-tarkh-v2.pack",
            "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
            "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        ] {
            assert!(is_safe_bundle_filename(good_fn), "expected valid filename: {}", good_fn);
        }
        for bad_fn in [
            "",
            "../evil.tarkh",
            "sub/evil.tarkh",
            "sub\\evil.tarkh",
            ".hidden.tarkh",
            "payload.sh",
            "binary.exe",
            "model.tarkh;id",
            "model.tarkh\0.gguf",
        ] {
            assert!(!is_safe_bundle_filename(bad_fn), "must reject unsafe filename: {}", bad_fn);
        }
        assert!(is_safe_bundle_subdir(""));
        assert!(is_safe_bundle_subdir("MiniCPM5-15B-A2.5B-Tarkh-v2"));
        for bad_sub in ["../escape", "/etc", "a/b", ".ssh", "bad\\dir", "dir;rm"] {
            assert!(!is_safe_bundle_subdir(bad_sub), "must reject unsafe subdir: {}", bad_sub);
        }

        // 3. Resumable curl args include -C -, HTTPS-only, max-redirs 0
        let cargs = build_bundle_download_curl_args(
            Path::new("/tmp/.MiniCPM5.tarkh.tarkh_part"),
            "https://cas-bridge.xethub.hf.co/blob",
            None,
        );
        assert!(cargs.windows(2).any(|w| w == ["-C", "-"]));
        assert!(cargs.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(cargs.windows(2).any(|w| w == ["--proto-redir", "=https"]));
        assert!(cargs.windows(2).any(|w| w == ["--max-redirs", "0"]));

        // 4. Live HTTP tests: auth gate, path traversal/URL rejection, live progress polling, 409 guard, already_installed, clean shutdown kill!
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let tmp = env::temp_dir().join(format!("tarkh_bundle_dl_test_{}", ts));
        let models_dir = tmp.join("models");
        fs::create_dir_all(&models_dir).unwrap();

        let mut cfg = sample_cfg();
        cfg.mode = "quanta".into();
        cfg.workspace = tmp.clone();
        cfg.models_dir = models_dir.to_string_lossy().into_owned();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // 4a. Unauthenticated requests MUST get 401
        let (c, _, _) = self_test_request(port, "GET", "/api/models/download-status", "", &[]).unwrap();
        assert_eq!(c, 401, "download-status without session token must return 401");
        let (c, _, _) = self_test_request(
            port,
            "POST",
            "/api/models/download-bundle",
            r#"{"catalog_id":"minicpm5_15b_tarkh_v2"}"#,
            &[],
        )
        .unwrap();
        assert_eq!(c, 401, "download-bundle without session token must return 401");

        // 4b. Authenticated bad payloads MUST get 400
        for bad_payload in [
            r#"{"catalog_id":"gemma_4_e2b"}"#,
            r#"{"catalog_id":"nonexistent_id"}"#,
            r#"{"url":"https://huggingface.co/evil/repo/resolve/main/x.tarkh","file_name":"x.tarkh"}"#,
            r#"{"url":"https://huggingface.co/RTorney/repo/resolve/main/x.tarkh","file_name":"../x.tarkh"}"#,
            r#"{"url":"https://huggingface.co/RTorney/repo/resolve/main/x.sh","file_name":"x.sh"}"#,
            r#"{"url":"https://huggingface.co/RTorney/repo/resolve/main/x.tarkh","file_name":"x.tarkh","bundle_subdir":"../escape"}"#,
        ] {
            let (c, body) = self_test_post_session(port, "/api/models/download-bundle", bad_payload, &sess).unwrap();
            assert_eq!(c, 400, "expected 400 for payload {}, got HTTP {} {}", bad_payload, c, body);
        }

        // 4c. Live progress polling reads real bytes from active .tarkh_part file + 409 in-flight guard
        let part_file = models_dir.join(".MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh.tarkh_part");
        fs::write(&part_file, vec![0u8; 2500]).unwrap();
        {
            let mut bdm = state.bundle_downloads.lock().unwrap();
            bdm.tasks.insert(
                "minicpm5_15b_tarkh_v2".into(),
                BundleDownloadTask {
                    id: "minicpm5_15b_tarkh_v2".into(),
                    name: "MiniCPM5-15B-A2.5B · Tarkh v2.0".into(),
                    status: "downloading".into(),
                    error: String::new(),
                    dest_dir: models_dir.clone(),
                    installed_path: String::new(),
                    installed_drafter: String::new(),
                    current_file: "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh".into(),
                    files_total: 2,
                    files_done: 0,
                    completed_files_bytes: 500,
                    current_part_path: Some(part_file.clone()),
                    total_bytes: 10_000,
                    started_at_ms: 1,
                    updated_at_ms: 2,
                },
            );
        }
        let (c, st_body) = self_test_get_session(port, "/api/models/download-status?id=minicpm5_15b_tarkh_v2", &sess).unwrap();
        assert_eq!(c, 200);
        let st_j = json::parse(&st_body).unwrap();
        assert_eq!(st_j.get("active_count").and_then(|x| x.as_u64()), Some(1));
        let dl_j = st_j
            .get("downloads")
            .and_then(|d| d.get("minicpm5_15b_tarkh_v2"))
            .expect("task missing from download-status");
        assert_eq!(dl_j.get("downloaded_bytes").and_then(|x| x.as_u64()), Some(3000));
        assert_eq!(dl_j.get("percent").and_then(|x| x.as_f64()), Some(30.0));

        // Duplicate concurrent request MUST return 409
        let (c, dup_body) = self_test_post_session(
            port,
            "/api/models/download-bundle",
            r#"{"catalog_id":"minicpm5_15b_tarkh_v2"}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c, 409, "duplicate bundle download must return 409, got HTTP {} {}", c, dup_body);
        assert!(dup_body.contains("already_in_progress"));

        // 4d. Already-installed bundle short-circuits cleanly with 200 already_installed
        // (uses sparse files sized >= 90% of expected size so 0 disk blocks are allocated!)
        let cpm_dir = models_dir.join("MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2");
        fs::create_dir_all(&cpm_dir).unwrap();
        let f_main = fs::File::create(cpm_dir.join("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh")).unwrap();
        f_main.set_len(4_337_916_969).unwrap();
        let f_dspk = fs::File::create(cpm_dir.join("minicpm5-15b-dspark-tarkh-q4-hot16k.dspk")).unwrap();
        f_dspk.set_len(279_172_874).unwrap();
        let f_steer = fs::File::create(cpm_dir.join("MiniCPM5-15B-A2.5B-Tarkh-v2.steer")).unwrap();
        f_steer.set_len(122_880).unwrap();
        state.bundle_downloads.lock().unwrap().tasks.clear();
        let (c, done_body) = self_test_post_session(
            port,
            "/api/models/download-bundle",
            r#"{"catalog_id":"minicpm5_15b_tarkh_v2"}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c, 200, "already installed bundle must return 200, got HTTP {} {}", c, done_body);
        assert!(done_body.contains("\"status\":\"already_installed\""));

        // 4e. Clean shutdown teardown kills active download child process immediately (zero orphans!)
        #[cfg(unix)]
        {
            let sleeper = Command::new("sleep")
                .arg("30")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sleep");
            let slot = Arc::new(Mutex::new(Some(sleeper)));
            {
                let mut bdm = state.bundle_downloads.lock().unwrap();
                bdm.tasks.insert(
                    "qwen4_35b_tarkh_v2".into(),
                    BundleDownloadTask {
                        id: "qwen4_35b_tarkh_v2".into(),
                        name: "Qwen4".into(),
                        status: "downloading".into(),
                        error: String::new(),
                        dest_dir: models_dir.clone(),
                        installed_path: String::new(),
                        installed_drafter: String::new(),
                        current_file: "Qwen4-35B-A3B-Tarkh-v2.tarkh".into(),
                        files_total: 3,
                        files_done: 0,
                        completed_files_bytes: 0,
                        current_part_path: None,
                        total_bytes: 1000,
                        started_at_ms: 1,
                        updated_at_ms: 1,
                    },
                );
                bdm.active_children
                    .insert("qwen4_35b_tarkh_v2".into(), Arc::clone(&slot));
            }
            state.shutdown_children();
            assert!(
                slot.lock().unwrap().is_none(),
                "shutdown_children() must kill and reap active download child"
            );
            let bdm = state.bundle_downloads.lock().unwrap();
            assert!(bdm.active_children.is_empty());
            assert_eq!(
                bdm.tasks.get("qwen4_35b_tarkh_v2").map(|t| t.status.as_str()),
                Some("cancelled")
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn x86_and_arm_thermal_thresholds_and_pi5_status() {
        // Local x86_64 desktop/laptop (TJmax = 100 C): warn 95 C, crit 99 C, throttle 97 C
        let (warn_x86, crit_x86, th_x86) = resolve_thermal_thresholds(true, "quanta", "x86_64-avx2", None);
        assert_eq!((warn_x86, crit_x86, th_x86), (95.0, 99.0, 97.0));
        assert!(80.0 < th_x86, "80 C on Intel/AMD laptop must NOT trigger thermal_throttled");
        assert!(98.0 >= th_x86, "98 C on Intel/AMD laptop MUST trigger thermal_throttled");

        // USB-C tethered phone from x86_64 host: keep mobile 75 / 85 / 80 C thresholds
        let (warn_usb, crit_usb, th_usb) = resolve_thermal_thresholds(true, "usb", "arm64-i8mm", None);
        assert_eq!((warn_usb, crit_usb, th_usb), (75.0, 85.0, 80.0));

        // ARM64 host or Raspberry Pi 5 (dotprod + thermal_status >= 2): 75 / 85 / 80 C
        let (warn_arm, crit_arm, th_arm) = resolve_thermal_thresholds(false, "quanta", "dotprod", Some(2.0));
        assert_eq!((warn_arm, crit_arm, th_arm), (75.0, 85.0, 80.0));
        assert!(81.5 >= th_arm);

        // Compile-time telemetry constant sanity check on host arch
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            assert_eq!(telemetry::THERMAL_THROTTLE_C, 95.0);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        {
            assert_eq!(telemetry::THERMAL_THROTTLE_C, 80.0);
        }
    }

    #[test]
    fn calibrate_json_parser_and_endpoint() {
        let sample = r#"{"total_cpus":8,"physical_cores":4,"fast_cpus":4,"best_threads":4,"peak_cpu_gbs":28.45,"gpu_name":"none","gpu_vulkan":false,"gpu_uma":false,"gpu_b32_speedup":0.00,"recommend_gpu_prefill":false,"mem_total_mib":15580,"mem_avail_mib":11608,"recommend_ctx":32768,"recommend_kv_hot":16384,"soc_name":"Intel(R) Core(TM) i5-10310U","isa":"x86_64-avx2","temp_c":72.00,"power_w":14.50,"efficiency_knee_threads":4,"efficiency_knee_duty_pct":85,"recommend_power_mode":"sweetspot","recommend_spec":"auto","efficiency_curve":[]}"#;
        let parsed = parse_calibrate_json(sample).expect("valid calibrate json");
        assert_eq!(parsed.best_threads, 4);
        assert_eq!(parsed.physical_cores, 4);
        assert_eq!(parsed.recommend_power_mode, "sweetspot");
        assert_eq!(parsed.cpu_cap_pct, 85);
        assert_eq!(parsed.peak_cpu_gbs, 28.45);
        assert_eq!(parsed.isa, "x86_64-avx2");
        assert_eq!(parsed.gpu_name, "none");
        assert_eq!(parsed.recommend_spec, "auto");
        assert_eq!(parsed.recommend_ctx, Some(32768));

        // End-to-end HTTP test for POST /api/quanta/calibrate with a mock quanta_core script
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let tmp = env::temp_dir().join(format!("tarkh_cal_test_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp);
            fs::create_dir_all(&tmp).unwrap();
            let mock_bin = tmp.join("quanta_core_mock_cal");
            fs::write(
                &mock_bin,
                format!("#!/usr/bin/env sh\necho '{}'\n", sample),
            )
            .unwrap();
            fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).unwrap();

            let mut cfg = sample_cfg();
            cfg.mode = "quanta".into();
            cfg.backend_url = "http://127.0.0.1:18081".into();
            cfg.workspace = tmp.clone();
            cfg.quanta_bin = mock_bin.to_string_lossy().into_owned();
            cfg.quanta_threads = 8;
            cfg.power_mode = "max".into();
            cfg.cpu_cap_pct = 100;
            cfg.models_dir = tmp.to_string_lossy().into_owned();
            let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
            let sess = state.session_token.clone();

            // Unauthenticated request must fail with 401
            let (c_unauth, _, _) =
                self_test_request(port, "POST", "/api/quanta/calibrate", "{}", &[]).unwrap();
            assert_eq!(c_unauth, 401);

            // Authenticated request runs calibrate and persists optimal threads + power_mode
            let (c_ok, body) =
                self_test_post_session(port, "/api/quanta/calibrate", "{}", &sess).unwrap();
            assert_eq!(c_ok, 200, "unexpected body: {}", body);
            let j = json::parse(&body).expect("json response");
            assert_eq!(j.get("ok").and_then(|x| x.as_bool()), Some(true));
            assert_eq!(j.get("best_threads").and_then(|x| x.as_u64()), Some(4));
            assert_eq!(j.get("physical_cores").and_then(|x| x.as_u64()), Some(4));
            assert_eq!(
                j.get("recommend_power_mode").and_then(|x| x.as_str()),
                Some("sweetspot")
            );
            assert_eq!(j.get("peak_cpu_gbs").and_then(|x| x.as_f64()), Some(28.45));
            assert_eq!(j.get("recommend_spec").and_then(|x| x.as_str()), Some("auto"));

            let saved = state.cfg.lock().unwrap().clone();
            assert_eq!(saved.quanta_threads, 4);
            assert_eq!(saved.power_mode, "sweetspot");
            assert_eq!(saved.cpu_cap_pct, 85);

            let _ = fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn build_quanta_cli_args_injects_log_progress_when_enabled() {
        let mut cfg = sample_cfg();
        cfg.quanta_model = "/tmp/Qwen4-35B-A3B-Tarkh-v2.tarkh".into();
        let budget = compute_kv_ram_budget(16384, &cfg.quanta_model, true, 0, false);
        let comps = models::AutoCompanions::default();

        cfg.live_console_stats = true;
        let (args_on, _, _) =
            build_quanta_cli_args(&cfg, 18081, 8, 8192, "/tmp/kv", &budget, 85, &comps);
        assert!(args_on.iter().any(|a| a == "--log-progress"));

        cfg.live_console_stats = false;
        let (args_off, _, _) =
            build_quanta_cli_args(&cfg, 18081, 8, 8192, "/tmp/kv", &budget, 85, &comps);
        assert!(!args_off.iter().any(|a| a == "--log-progress"));
    }

    #[test]
    fn benchmarks_endpoints_config_and_update_check_end_to_end() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let tmp = env::temp_dir().join(format!(
                "tarkh_bench_api_test_{}_{}",
                std::process::id(),
                now_epoch_ms()
            ));
            let _ = fs::remove_dir_all(&tmp);
            let models_dir = tmp.join("models");
            fs::create_dir_all(&models_dir).unwrap();
            let model_file = models_dir.join("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh");
            fs::write(&model_file, vec![0u8; 2048]).unwrap();

            let mock_bin = tmp.join("quanta_core_mock_bench");
            let mock_script = r#"#!/usr/bin/env sh
cat <<'EOF'
[quanta_core] mock bench run
=== TARKH_BENCH_REPORT_V2_JSON ===
{
  "schema_version": "tarkh-bench-report-v2",
  "device": "Test Workstation",
  "model_basename": "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh",
  "threads": 6,
  "prefill_tps": 92.4,
  "decode_tps": 14.85,
  "ttft_ms": 245.2,
  "spec_mode": "EAGLE-3",
  "spec_mean_len": 2.41,
  "temp_peak_c": 66.5
}
=== END_TARKH_BENCH_REPORT ===
EOF
"#;
            fs::write(&mock_bin, mock_script).unwrap();
            fs::set_permissions(&mock_bin, fs::Permissions::from_mode(0o755)).unwrap();

            let mut cfg = sample_cfg();
            cfg.mode = "quanta".into();
            cfg.workspace = tmp.clone();
            cfg.models_dir = models_dir.to_string_lossy().into_owned();
            cfg.quanta_bin = mock_bin.to_string_lossy().into_owned();
            let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
            let sess = state.session_token.clone();

            // Unauthenticated /api/benchmarks & /api/update-check must return 401
            let (c_u1, _, _) = self_test_request(port, "GET", "/api/benchmarks", "", &[]).unwrap();
            assert_eq!(c_u1, 401);
            let (c_u2, _, _) = self_test_request(port, "GET", "/api/update-check", "", &[]).unwrap();
            assert_eq!(c_u2, 401);

            // Persist auto_bench_after_download + live_console_stats via POST /api/config
            let (c_cfg, _) = self_test_post_session(
                port,
                "/api/config",
                r#"{"auto_bench_after_download":false,"live_console_stats":false}"#,
                &sess,
            )
            .unwrap();
            assert_eq!(c_cfg, 200);
            let (c_st, st_body) = self_test_get_session(port, "/api/status", &sess).unwrap();
            assert_eq!(c_st, 200);
            let st_j = json::parse(&st_body).unwrap();
            assert_eq!(
                st_j.get("auto_bench_after_download").and_then(|x| x.as_bool()),
                Some(false)
            );
            assert_eq!(
                st_j.get("live_console_stats").and_then(|x| x.as_bool()),
                Some(false)
            );

            // Busy generation guard returns 409
            state.active_generations.fetch_add(1, Ordering::AcqRel);
            let run_payload = format!(
                r#"{{"model_path":"{}"}}"#,
                model_file.to_string_lossy().replace('\\', "\\\\")
            );
            let (c_busy, _) =
                self_test_post_session(port, "/api/benchmarks/run", &run_payload, &sess).unwrap();
            assert_eq!(c_busy, 409);
            state.active_generations.fetch_sub(1, Ordering::AcqRel);

            // Start real background benchmark against mock quanta_core
            let (c_run, run_body) =
                self_test_post_session(port, "/api/benchmarks/run", &run_payload, &sess).unwrap();
            assert_eq!(c_run, 200, "unexpected body: {}", run_body);

            // Poll GET /api/benchmarks until persisted record appears
            let mut found = false;
            for _ in 0..40 {
                thread::sleep(Duration::from_millis(50));
                let (cb, b_body) = self_test_get_session(port, "/api/benchmarks", &sess).unwrap();
                assert_eq!(cb, 200);
                let bj = json::parse(&b_body).unwrap();
                if let Some(rec) = bj
                    .get("records")
                    .and_then(|r| r.get("MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh"))
                {
                    assert_eq!(rec.get("decode_tps").and_then(|x| x.as_f64()), Some(14.85));
                    assert_eq!(rec.get("peak_temp_c").and_then(|x| x.as_f64()), Some(66.5));
                    assert_eq!(rec.get("spec_mode").and_then(|x| x.as_str()), Some("EAGLE-3"));
                    let lf = rec.get("log_file").and_then(|x| x.as_str()).unwrap_or("");
                    assert!(Path::new(lf).is_file(), "raw .log file must exist on disk");
                    found = true;
                    break;
                }
            }
            assert!(found, "benchmark record was not saved within timeout");

            // Pre-populate update cache to verify GET /api/update-check offline-deterministically
            {
                let sample_rel = r#"{"tag_name":"v2.9.0","name":"Tarkh v2.9.0","html_url":"https://github.com/RubenTorney/tarkh/releases/tag/v2.9.0","body":"Fast updates"}"#;
                let parsed = updates::parse_github_release_json(
                    sample_rel,
                    env!("CARGO_PKG_VERSION"),
                    std::env::consts::OS,
                )
                .unwrap();
                state.update_cache.lock().unwrap().store(parsed);
            }
            let (c_upd, upd_body) =
                self_test_get_session(port, "/api/update-check", &sess).unwrap();
            assert_eq!(c_upd, 200);
            let uj = json::parse(&upd_body).unwrap();
            assert_eq!(uj.get("update_available").and_then(|x| x.as_bool()), Some(true));
            assert_eq!(uj.get("latest_tag").and_then(|x| x.as_str()), Some("v2.9.0"));
            assert_eq!(uj.get("cached").and_then(|x| x.as_bool()), Some(true));
            assert!(uj
                .get("update_command")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .contains("v2.9.0"));

            // Verify new UI markers in embedded INDEX_HTML
            for marker in [
                "id=\"topVersionPill\"",
                "id=\"updateModal\"",
                "id=\"updateModalTabSeg\"",
                "id=\"patchLogTabBtn\"",
                "id=\"patchLogList\"",
                "id=\"patchLogRefreshBtn\"",
                "id=\"spPatchLogBtn\"",
                "id=\"ckPatchLogBtn\"",
                "id=\"openReleaseGithubBtn\"",
                "id=\"benchLogsBar\"",
                "id=\"cfgAutoBenchAfterDl\"",
                "id=\"cfgLiveConsoleStats\"",
                "/api/benchmarks",
                "/api/update-check",
                "/api/releases",
            ] {
                assert!(INDEX_HTML.contains(marker), "missing UI marker: {}", marker);
            }

            let _ = fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn releases_endpoint_requires_auth_and_returns_valid_history_json() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_releases_api_test_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let cfg = sample_cfg();
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // Unauthenticated request MUST be rejected with HTTP 401
        let (c_unauth, _, unauth_body) =
            self_test_request(port, "GET", "/api/releases", "", &[]).unwrap();
        assert_eq!(c_unauth, 401, "expected 401 without session token, got: {}", unauth_body);

        // Pre-populate release history cache deterministically (merged live v2.6.0 + 20 bundled)
        {
            let live_json = r#"[{"tag_name":"v2.6.0","name":"Tarkh v2.6.0: Next Milestone","draft":false,"published_at":"2027-01-05T09:00:00Z","html_url":"https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0","body":"- Faster startup and cleaner patch notes"}]"#;
            let live_entries = updates::parse_github_releases_json(live_json).unwrap();
            let merged = updates::merge_release_history(
                live_entries,
                updates::bundled_release_history(),
            );
            let resp = updates::ReleaseHistoryResponse {
                current_version: env!("CARGO_PKG_VERSION").to_string(),
                source: "github".to_string(),
                checked_at_utc: benchmarks::now_utc_iso8601(),
                cached: false,
                offline: false,
                error: String::new(),
                releases: merged,
            };
            state.release_history_cache.lock().unwrap().store(resp);
        }

        // Authenticated GET /api/releases returns valid JSON payload
        let (c_ok, body) = self_test_get_session(port, "/api/releases", &sess).unwrap();
        assert_eq!(c_ok, 200, "unexpected /api/releases body: {}", body);
        let parsed = json::parse(&body).unwrap();
        assert_eq!(parsed.get("ok").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(
            parsed.get("current_version").and_then(|x| x.as_str()),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(parsed.get("source").and_then(|x| x.as_str()), Some("github"));
        assert_eq!(parsed.get("cached").and_then(|x| x.as_bool()), Some(true));
        assert!(
            !parsed
                .get("checked_at_utc")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .is_empty(),
            "checked_at_utc must be non-empty"
        );
        let Some(Json::Arr(releases)) = parsed.get("releases") else {
            panic!("releases field missing or not an array: {}", body);
        };
        assert_eq!(releases.len(), 26);
        assert_eq!(releases[0].get("tag").and_then(|x| x.as_str()), Some("v2.6.0"));
        assert_eq!(releases[0].get("source").and_then(|x| x.as_str()), Some("github"));
        assert_eq!(releases[1].get("tag").and_then(|x| x.as_str()), Some("v2.5.4"));
        assert_eq!(releases[1].get("source").and_then(|x| x.as_str()), Some("bundled"));
        assert_eq!(releases[25].get("tag").and_then(|x| x.as_str()), Some("v1.0.0"));
        for rel in releases {
            let u = rel.get("url").and_then(|x| x.as_str()).unwrap_or("");
            assert!(
                u.starts_with(updates::GITHUB_RELEASES_URL_PREFIX),
                "invalid release URL in /api/releases: {}",
                u
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lan_share_endpoints_and_ui_markers_end_to_end() {
        let tmp = env::temp_dir().join(format!(
            "tarkh_lan_api_e2e_{}_{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Mock upstream OpenAI backend
        let mock = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = mock.local_addr().unwrap().port();
        thread::spawn(move || {
            for incoming in mock.incoming().flatten() {
                let mut s = incoming;
                thread::spawn(move || {
                    if let Ok(Some(req)) = http::read_request(&mut s) {
                        if req.path == "/v1/models" {
                            let _ = http::write_json(
                                &mut s,
                                200,
                                r#"{"object":"list","data":[{"id":"quanta-local"}]}"#,
                            );
                        } else if req.path == "/health" {
                            let _ = http::write_json(&mut s, 200, r#"{"status":"ok"}"#);
                        }
                    }
                });
            }
        });

        let mut cfg = sample_cfg();
        cfg.backend_url = format!("http://127.0.0.1:{}", mock_port);
        let (port, state) = spawn_test_desktop_server(cfg, None, &tmp);
        let sess = state.session_token.clone();

        // 1. /api/lan/toggle requires session auth
        let (c_unauth, _, _) =
            self_test_request(port, "POST", "/api/lan/toggle", r#"{"enabled":true}"#, &[]).unwrap();
        assert_eq!(c_unauth, 401);

        // 2. Default OFF in /api/lan/status
        let (c_st, st_body) = self_test_get_session(port, "/api/lan/status", &sess).unwrap();
        assert_eq!(c_st, 200);
        let st_j = json::parse(&st_body).unwrap();
        assert_eq!(st_j.get("enabled").and_then(|x| x.as_bool()), Some(false));

        // 3. Toggle ON via /api/lan/toggle on a free port -> binds 0.0.0.0:<lan_port> & mints Bearer token
        let free_lan_port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (c_on, on_body) = self_test_post_session(
            port,
            "/api/lan/toggle",
            &format!(r#"{{"enabled":true,"port":{},"allowlist":""}}"#, free_lan_port),
            &sess,
        )
        .unwrap();
        assert_eq!(c_on, 200, "toggle ON failed: {}", on_body);
        let on_j = json::parse(&on_body).unwrap();
        let tok = on_j
            .get("generated_token")
            .and_then(|x| x.as_str())
            .expect("must auto-mint first LAN token")
            .to_string();
        assert!(tok.starts_with(lan_gateway::LAN_TOKEN_PREFIX));

        // 4. Hit LAN port directly: 401 without token, 200 with Bearer token
        let (c_noauth, _, _) = self_test_request(free_lan_port, "GET", "/v1/models", "", &[]).unwrap();
        assert_eq!(c_noauth, 401);
        let auth_hdr = format!("Bearer {}", tok);
        let (c_ok, _, ok_body) = self_test_request(
            free_lan_port,
            "GET",
            "/v1/models",
            "",
            &[("Authorization", auth_hdr.as_str())],
        )
        .unwrap();
        assert_eq!(c_ok, 200, "LAN /v1/models failed: {}", ok_body);
        assert!(ok_body.contains("quanta-local"));

        // 5. Rotate token -> old fails (401), new succeeds (200)
        let (c_rot, rot_body) = self_test_post_session(
            port,
            "/api/lan/token/generate",
            r#"{"rotate":true}"#,
            &sess,
        )
        .unwrap();
        assert_eq!(c_rot, 200);
        let new_tok = json::parse(&rot_body)
            .unwrap()
            .get("token")
            .and_then(|x| x.as_str())
            .unwrap()
            .to_string();
        let (c_old, _, _) = self_test_request(
            free_lan_port,
            "GET",
            "/v1/models",
            "",
            &[("Authorization", auth_hdr.as_str())],
        )
        .unwrap();
        assert_eq!(c_old, 401);
        let new_auth = format!("Bearer {}", new_tok);
        let (c_new, _, _) = self_test_request(
            free_lan_port,
            "GET",
            "/v1/models",
            "",
            &[("Authorization", new_auth.as_str())],
        )
        .unwrap();
        assert_eq!(c_new, 200);

        // 6. Toggle OFF closes LAN listener cleanly
        let (c_off, _) = self_test_post_session(port, "/api/lan/toggle", r#"{"enabled":false}"#, &sess).unwrap();
        assert_eq!(c_off, 200);
        assert!(TcpStream::connect(("127.0.0.1", free_lan_port)).is_err());

        // 7. Verify Desktop Wi-Fi / LAN UI markers in embedded INDEX_HTML
        for marker in [
            "id=\"lanShareCard\"",
            "id=\"lanEnableToggle\"",
            "id=\"lanConfirmModal\"",
            "id=\"lanBaseUrlText\"",
            "id=\"lanCopyUrlBtn\"",
            "id=\"lanCopyCurlBtn\"",
            "id=\"lanGenTokenBtn\"",
            "id=\"lanRotateTokenBtn\"",
            "id=\"lanRevokeTokensBtn\"",
            "id=\"cfgLanPort\"",
            "id=\"cfgLanAllowlist\"",
            "/api/lan/toggle",
            "/api/lan/config",
            "/api/lan/token/generate",
            "/api/lan/token/revoke",
            "data-ide=\"dsh\"",
            "data-ide=\"pi\"",
        ] {
            assert!(INDEX_HTML.contains(marker), "missing LAN UI marker: {}", marker);
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
