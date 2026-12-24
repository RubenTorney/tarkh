//! Opt-in Wi-Fi / LAN OpenAI API Gateway for Tarkh Desktop (PC & Raspberry Pi).
//!
//! Mirror of Android's `LanAccessPolicy.kt` + `RemoteBridge.kt` security model:
//! - Strictly OFF by default (`127.0.0.1` loopback only) until explicitly enabled.
//! - Dedicated `0.0.0.0:<port>` OpenAI API listener (`/v1/*`, `/health`, `/tarkh/models`, `/props`)
//!   that NEVER exposes desktop workspace/file/shell `/api/*` routes or `/tarkh/pair/*`.
//! - Mandatory revocable `Authorization: Bearer <token>` stored as SHA-256 hashes only (`0600`).
//! - Optional IPv4 / CIDR / wildcard prefix allowlist (`403 access_denied` on mismatch).
//! - Instant upstream abort (`SO_LINGER(1, 0)` RST on Unix) when a LAN client disconnects
//!   prematurely so `quanta_core` frees its inference lock immediately instead of piling up retries.

use crate::http;
use crate::json::{self, Json};
use std::fs;
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_LAN_PORT: u16 = 8080;
pub const MIN_LAN_PORT: u16 = 1024;
pub const MAX_LAN_PORT: u16 = 65535;
pub const LAN_TOKEN_PREFIX: &str = "tkp-";

pub fn is_valid_port(port: u16) -> bool {
    (MIN_LAN_PORT..=MAX_LAN_PORT).contains(&port)
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external crates).
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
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

/// Unwraps IPv4-mapped IPv6 (`::ffff:192.168.1.42`) into plain `Ipv4Addr`.
pub fn extract_ipv4(ip: IpAddr) -> Option<Ipv4Addr> {
    match ip {
        IpAddr::V4(v4) => Some(v4),
        IpAddr::V6(v6) => v6.to_ipv4_mapped(),
    }
}

pub fn format_ip(ip: IpAddr) -> String {
    match extract_ipv4(ip) {
        Some(v4) => v4.to_string(),
        None => ip.to_string(),
    }
}

fn parse_strict_ipv4(s: &str) -> Option<u32> {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut acc = 0u32;
    for p in parts {
        if p.is_empty() || p.len() > 3 || (p.len() > 1 && p.starts_with('0')) {
            return None;
        }
        if !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let octet: u32 = p.parse().ok()?;
        if octet > 255 {
            return None;
        }
        acc = (acc << 8) | octet;
    }
    Some(acc)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowRule {
    Exact(u32),
    Cidr { network: u32, mask: u32 },
    Prefix(String),
}

impl AllowRule {
    fn matches_ipv4(&self, ip_u32: u32, ip_str: &str) -> bool {
        match self {
            AllowRule::Exact(v) => ip_u32 == *v,
            AllowRule::Cidr { network, mask } => (ip_u32 & *mask) == *network,
            AllowRule::Prefix(p) => ip_str.starts_with(p.as_str()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LanIpAllowlist {
    pub raw: String,
    pub rules: Vec<AllowRule>,
    pub invalid_entries: Vec<String>,
}

impl LanIpAllowlist {
    pub fn parse(raw: &str) -> Self {
        let mut rules = Vec::new();
        let mut invalid_entries = Vec::new();
        for tok in raw.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
            let entry = tok.trim();
            if entry.is_empty() {
                continue;
            }
            if let Some((ip_part, bits_part)) = entry.split_once('/') {
                if let (Some(ip_u32), Ok(bits)) = (parse_strict_ipv4(ip_part), bits_part.parse::<u32>()) {
                    if bits <= 32 {
                        let mask = if bits == 0 { 0u32 } else { (!0u32) << (32 - bits) };
                        rules.push(AllowRule::Cidr {
                            network: ip_u32 & mask,
                            mask,
                        });
                        continue;
                    }
                }
                invalid_entries.push(entry.to_string());
                continue;
            }
            if entry.ends_with(".*") || entry.ends_with('.') {
                let prefix_body = entry.trim_end_matches('*').trim_end_matches('.');
                let segs: Vec<&str> = prefix_body.split('.').collect();
                let valid = !segs.is_empty()
                    && segs.len() <= 3
                    && segs.iter().all(|p| {
                        !p.is_empty()
                            && p.len() <= 3
                            && !(p.len() > 1 && p.starts_with('0'))
                            && p.bytes().all(|b| b.is_ascii_digit())
                            && p.parse::<u32>().map(|v| v <= 255).unwrap_or(false)
                    });
                if valid {
                    rules.push(AllowRule::Prefix(format!("{}.", prefix_body)));
                } else {
                    invalid_entries.push(entry.to_string());
                }
                continue;
            }
            if let Some(ip_u32) = parse_strict_ipv4(entry) {
                rules.push(AllowRule::Exact(ip_u32));
            } else {
                invalid_entries.push(entry.to_string());
            }
        }
        Self {
            raw: raw.trim().to_string(),
            rules,
            invalid_entries,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.invalid_entries.is_empty()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn allows_ip(&self, ip: IpAddr) -> bool {
        if self.rules.is_empty() {
            return true;
        }
        let Some(v4) = extract_ipv4(ip) else {
            return false;
        };
        let ip_u32 = u32::from(v4);
        let ip_str = v4.to_string();
        self.rules.iter().any(|r| r.matches_ipv4(ip_u32, &ip_str))
    }

    #[cfg(test)]
    pub fn allows_ipv4_str(&self, s: &str) -> bool {
        let Ok(v4) = s.parse::<Ipv4Addr>() else {
            return false;
        };
        self.allows_ip(IpAddr::V4(v4))
    }
}

/// Detects the machine's active LAN IPv4 address using an OS routing table UDP lookup (sends zero packets).
pub fn detect_lan_ipv4() -> Option<String> {
    // Connecting a UDP socket does not transmit packets; it asks the OS kernel which local interface routes outbound.
    for probe in ["192.0.2.1:80", "10.255.255.254:80", "1.1.1.1:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            if sock.connect(probe).is_ok() {
                if let Ok(SocketAddr::V4(addr)) = sock.local_addr() {
                    let ip = *addr.ip();
                    if !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local() {
                        return Some(ip.to_string());
                    }
                }
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct LanTokenRecord {
    pub id: String,
    pub label: String,
    pub sha256_hex: String,
    pub hint: String,
    pub created_at_ms: u64,
    pub last_used_at_ms: u64,
}

impl LanTokenRecord {
    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("id", Json::Str(self.id.clone())),
            ("label", Json::Str(self.label.clone())),
            ("sha256_hex", Json::Str(self.sha256_hex.clone())),
            ("hint", Json::Str(self.hint.clone())),
            ("created_at_ms", Json::Num(self.created_at_ms as f64)),
            ("last_used_at_ms", Json::Num(self.last_used_at_ms as f64)),
        ])
    }

    pub fn to_public_json(&self) -> Json {
        Json::obj(vec![
            ("id", Json::Str(self.id.clone())),
            ("label", Json::Str(self.label.clone())),
            ("hint", Json::Str(self.hint.clone())),
            ("created_at_ms", Json::Num(self.created_at_ms as f64)),
            ("last_used_at_ms", Json::Num(self.last_used_at_ms as f64)),
        ])
    }

    fn from_json(v: &Json) -> Option<Self> {
        let id = v.get("id")?.as_str()?.trim().to_string();
        let sha256_hex = v.get("sha256_hex")?.as_str()?.trim().to_ascii_lowercase();
        if id.is_empty() || sha256_hex.len() != 64 {
            return None;
        }
        let label = v
            .get("label")
            .and_then(|x| x.as_str())
            .unwrap_or("Wi-Fi / LAN API")
            .to_string();
        let hint = v
            .get("hint")
            .and_then(|x| x.as_str())
            .unwrap_or("••••")
            .to_string();
        let created_at_ms = v.get("created_at_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        let last_used_at_ms = v.get("last_used_at_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        Some(Self {
            id,
            label,
            sha256_hex,
            hint,
            created_at_ms,
            last_used_at_ms,
        })
    }
}

pub struct LanTokenStore {
    path: PathBuf,
    records: Vec<LanTokenRecord>,
    seq: u64,
}

impl LanTokenStore {
    pub fn load(path: PathBuf) -> Self {
        let mut records = Vec::new();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(j) = json::parse(&raw) {
                if let Some(Json::Arr(arr)) = j.get("tokens") {
                    for item in arr {
                        if let Some(rec) = LanTokenRecord::from_json(item) {
                            records.push(rec);
                        }
                    }
                }
            }
        }
        Self {
            path,
            records,
            seq: 0,
        }
    }

    fn save(&self) {
        if let Some(parent) = self.path.parent() {
            let _ = crate::ensure_private_dir(parent);
        }
        let j = Json::obj(vec![(
            "tokens",
            Json::Arr(self.records.iter().map(|r| r.to_json()).collect()),
        )]);
        let _ = crate::write_private_file(&self.path, j.encode().as_bytes());
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn list_public(&self) -> Vec<Json> {
        self.records.iter().map(|r| r.to_public_json()).collect()
    }

    pub fn generate(&mut self, rotate: bool, label: Option<&str>) -> (String, LanTokenRecord) {
        if rotate {
            self.records.clear();
        }
        self.seq = self.seq.wrapping_add(1);
        let raw_tok = format!("{}{}", LAN_TOKEN_PREFIX, crate::generate_random_hex_256());
        let hash = sha256_hex(raw_tok.as_bytes());
        let tail = if raw_tok.len() >= 6 {
            &raw_tok[raw_tok.len() - 6..]
        } else {
            &raw_tok
        };
        let now = now_unix_ms();
        let rec = LanTokenRecord {
            id: format!("lan_{}_{}", now, self.seq),
            label: label
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Wi-Fi / LAN API")
                .to_string(),
            sha256_hex: hash,
            hint: format!("••••{}", tail),
            created_at_ms: now,
            last_used_at_ms: 0,
        };
        self.records.push(rec.clone());
        self.save();
        (raw_tok, rec)
    }

    pub fn add_explicit_token(&mut self, raw_tok: &str, label: &str) {
        let hash = sha256_hex(raw_tok.trim().as_bytes());
        if self.records.iter().any(|r| constant_time_eq(r.sha256_hex.as_bytes(), hash.as_bytes())) {
            return;
        }
        self.seq = self.seq.wrapping_add(1);
        let tail = if raw_tok.len() >= 6 {
            &raw_tok[raw_tok.len() - 6..]
        } else {
            raw_tok
        };
        self.records.push(LanTokenRecord {
            id: format!("lan_cli_{}", self.seq),
            label: label.to_string(),
            sha256_hex: hash,
            hint: format!("••••{}", tail),
            created_at_ms: now_unix_ms(),
            last_used_at_ms: 0,
        });
        self.save();
    }

    pub fn verify_and_touch(&mut self, raw_tok: &str) -> bool {
        let candidate = sha256_hex(raw_tok.as_bytes());
        let mut matched_idx = None;
        for (i, rec) in self.records.iter().enumerate() {
            if constant_time_eq(rec.sha256_hex.as_bytes(), candidate.as_bytes()) {
                matched_idx = Some(i);
            }
        }
        if let Some(idx) = matched_idx {
            self.records[idx].last_used_at_ms = now_unix_ms();
            true
        } else {
            false
        }
    }

    pub fn revoke(&mut self, id: Option<&str>) -> usize {
        let before = self.records.len();
        if let Some(target) = id.map(str::trim).filter(|s| !s.is_empty()) {
            self.records.retain(|r| r.id != target);
        } else {
            self.records.clear();
        }
        let removed = before.saturating_sub(self.records.len());
        if removed > 0 {
            self.save();
        }
        removed
    }
}

/// Runtime backend target provider passed into the LAN gateway listener.
pub type BackendTargetFn = Arc<dyn Fn() -> (String, String) + Send + Sync>;

pub struct LanGateway {
    state: Arc<Mutex<LanInner>>,
    active_requests: Arc<AtomicU64>,
    total_requests: Arc<AtomicU64>,
    blocked_requests: Arc<AtomicU64>,
    tokens: Arc<Mutex<LanTokenStore>>,
    allowlist: Arc<Mutex<LanIpAllowlist>>,
    target_provider: BackendTargetFn,
    on_ttft_ms: Arc<dyn Fn(u64) + Send + Sync>,
    active_generations: Arc<AtomicU64>,
    req_count: Arc<AtomicU64>,
    lan_ip_override: Option<String>,
    peer_ip_override: Arc<Mutex<Option<IpAddr>>>,
}

struct LanInner {
    enabled: bool,
    port: u16,
    bound_port: u16,
    bind_host: String,
    allowlist_raw: String,
    last_error: Option<String>,
    stop_flag: Option<Arc<AtomicBool>>,
    join_handle: Option<JoinHandle<()>>,
}

struct ActiveCountGuard {
    c: Arc<AtomicU64>,
}
impl ActiveCountGuard {
    fn acquire(c: &Arc<AtomicU64>) -> Self {
        c.fetch_add(1, Ordering::AcqRel);
        Self { c: Arc::clone(c) }
    }
}
impl Drop for ActiveCountGuard {
    fn drop(&mut self) {
        self.c.fetch_sub(1, Ordering::AcqRel);
    }
}

impl LanGateway {
    pub fn new(
        tokens_path: PathBuf,
        initial_port: u16,
        initial_allowlist: String,
        target_provider: BackendTargetFn,
        active_generations: Arc<AtomicU64>,
        req_count: Arc<AtomicU64>,
        on_ttft_ms: Arc<dyn Fn(u64) + Send + Sync>,
    ) -> Self {
        let port = if is_valid_port(initial_port) {
            initial_port
        } else {
            DEFAULT_LAN_PORT
        };
        let parsed_al = LanIpAllowlist::parse(&initial_allowlist);
        let clean_al = if parsed_al.is_valid() {
            parsed_al.raw.clone()
        } else {
            String::new()
        };
        let effective_al = LanIpAllowlist::parse(&clean_al);
        Self {
            state: Arc::new(Mutex::new(LanInner {
                enabled: false,
                port,
                bound_port: 0,
                bind_host: "127.0.0.1".into(),
                allowlist_raw: clean_al,
                last_error: None,
                stop_flag: None,
                join_handle: None,
            })),
            active_requests: Arc::new(AtomicU64::new(0)),
            total_requests: Arc::new(AtomicU64::new(0)),
            blocked_requests: Arc::new(AtomicU64::new(0)),
            tokens: Arc::new(Mutex::new(LanTokenStore::load(tokens_path))),
            allowlist: Arc::new(Mutex::new(effective_al)),
            target_provider,
            on_ttft_ms,
            active_generations,
            req_count,
            lan_ip_override: None,
            peer_ip_override: Arc::new(Mutex::new(None)),
        }
    }

    pub fn add_cli_token(&self, token: &str) {
        if !token.trim().is_empty() {
            if let Ok(mut ts) = self.tokens.lock() {
                ts.add_explicit_token(token.trim(), "CLI Server Token");
            }
        }
    }

    pub fn status_json(&self) -> Json {
        let st = self.state.lock().unwrap();
        let lan_ip = self
            .lan_ip_override
            .clone()
            .or_else(detect_lan_ipv4)
            .unwrap_or_default();
        let active_port = if st.enabled { st.bound_port } else { st.port };
        let base_url = if !lan_ip.is_empty() {
            format!("http://{}:{}/v1", lan_ip, active_port)
        } else {
            format!("http://<lan-ip>:{}/v1", active_port)
        };
        let (tokens_count, tokens_pub) = {
            let ts = self.tokens.lock().unwrap();
            (ts.len(), ts.list_public())
        };
        let mut fields = vec![
            ("enabled", Json::Bool(st.enabled)),
            ("bind_host", Json::Str(st.bind_host.clone())),
            ("port", Json::Num(st.port as f64)),
            ("bound_port", Json::Num(st.bound_port as f64)),
            ("lan_ip", Json::Str(lan_ip)),
            ("base_url", Json::Str(base_url)),
            ("allowlist", Json::Str(st.allowlist_raw.clone())),
            ("tokens_count", Json::Num(tokens_count as f64)),
            ("tokens", Json::Arr(tokens_pub)),
            (
                "active_requests",
                Json::Num(self.active_requests.load(Ordering::Relaxed) as f64),
            ),
            (
                "total_requests",
                Json::Num(self.total_requests.load(Ordering::Relaxed) as f64),
            ),
            (
                "blocked_requests",
                Json::Num(self.blocked_requests.load(Ordering::Relaxed) as f64),
            ),
            (
                "error",
                st.last_error
                    .as_ref()
                    .map(|e| Json::Str(e.clone()))
                    .unwrap_or(Json::Null),
            ),
        ];
        fields.push(("ok", Json::Bool(true)));
        Json::obj(fields)
    }

    fn stop_listener_locked(st: &mut LanInner) {
        if let Some(flag) = st.stop_flag.take() {
            flag.store(true, Ordering::Release);
        }
        if let Some(jh) = st.join_handle.take() {
            let _ = jh.join();
        }
        st.enabled = false;
        st.bound_port = 0;
        st.bind_host = "127.0.0.1".into();
    }

    pub fn stop(&self) {
        if let Ok(mut st) = self.state.lock() {
            Self::stop_listener_locked(&mut st);
        }
    }

    /// Toggles Wi-Fi / LAN OpenAI API sharing ON or OFF at runtime with zero model reload.
    /// Returns `(status_json, optional_newly_minted_token)`.
    pub fn set_enabled(
        &self,
        enabled: bool,
        port_opt: Option<u16>,
        allowlist_opt: Option<&str>,
    ) -> Result<(Json, Option<String>), String> {
        if !enabled {
            {
                let mut st = self.state.lock().unwrap();
                Self::stop_listener_locked(&mut st);
                st.last_error = None;
            }
            return Ok((self.status_json(), None));
        }

        let (target_port, target_allowlist) = {
            let st = self.state.lock().unwrap();
            (
                port_opt.unwrap_or(st.port),
                allowlist_opt
                    .map(|s| s.trim().to_string())
                    .unwrap_or_else(|| st.allowlist_raw.clone()),
            )
        };

        if !is_valid_port(target_port) {
            let msg = format!(
                "Invalid LAN port {}. Choose a port between {} and {}.",
                target_port, MIN_LAN_PORT, MAX_LAN_PORT
            );
            self.state.lock().unwrap().last_error = Some(msg.clone());
            return Err(msg);
        }

        let parsed_al = LanIpAllowlist::parse(&target_allowlist);
        if !parsed_al.is_valid() {
            let msg = format!(
                "Invalid allowlist entry: {}",
                parsed_al.invalid_entries.join(", ")
            );
            self.state.lock().unwrap().last_error = Some(msg.clone());
            return Err(msg);
        }

        {
            let mut st = self.state.lock().unwrap();
            // If already running on the exact same port, update allowlist live without dropping listener!
            if st.enabled && st.bound_port == target_port {
                st.allowlist_raw = parsed_al.raw.clone();
                st.last_error = None;
                *self.allowlist.lock().unwrap() = parsed_al;
                drop(st);
                let mut gen_tok = None;
                {
                    let mut ts = self.tokens.lock().unwrap();
                    if ts.is_empty() {
                        let (raw, _) = ts.generate(false, Some("Wi-Fi / LAN API"));
                        gen_tok = Some(raw);
                    }
                }
                return Ok((self.status_json(), gen_tok));
            }
            Self::stop_listener_locked(&mut st);
        }

        let listener = TcpListener::bind(("0.0.0.0", target_port)).map_err(|e| {
            let msg = format!("Cannot bind 0.0.0.0:{}: {}", target_port, e);
            self.state.lock().unwrap().last_error = Some(msg.clone());
            msg
        })?;
        let actual_port = listener
            .local_addr()
            .map(|a| a.port())
            .unwrap_or(target_port);
        let _ = listener.set_nonblocking(true);

        *self.allowlist.lock().unwrap() = parsed_al.clone();

        let generated_tok = {
            let mut ts = self.tokens.lock().unwrap();
            if ts.is_empty() {
                let (raw, _) = ts.generate(false, Some("Wi-Fi / LAN API"));
                Some(raw)
            } else {
                None
            }
        };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop_flag);
        let tokens_c = Arc::clone(&self.tokens);
        let allow_c = Arc::clone(&self.allowlist);
        let active_c = Arc::clone(&self.active_requests);
        let total_c = Arc::clone(&self.total_requests);
        let blocked_c = Arc::clone(&self.blocked_requests);
        let target_c = Arc::clone(&self.target_provider);
        let ttft_c = Arc::clone(&self.on_ttft_ms);
        let active_gen_c = Arc::clone(&self.active_generations);
        let req_count_c = Arc::clone(&self.req_count);
        let peer_ov_c = Arc::clone(&self.peer_ip_override);

        let jh = thread::spawn(move || {
            let mut last_conn = Instant::now();
            while !stop_c.load(Ordering::Acquire) && !crate::signal_guard::shutdown_requested() {
                match listener.accept() {
                    Ok((incoming, peer_addr)) => {
                        last_conn = Instant::now();
                        let _ = incoming.set_nonblocking(false);
                        let tokens_t = Arc::clone(&tokens_c);
                        let allow_t = Arc::clone(&allow_c);
                        let active_t = Arc::clone(&active_c);
                        let total_t = Arc::clone(&total_c);
                        let blocked_t = Arc::clone(&blocked_c);
                        let target_t = Arc::clone(&target_c);
                        let ttft_t = Arc::clone(&ttft_c);
                        let active_gen_t = Arc::clone(&active_gen_c);
                        let req_count_t = Arc::clone(&req_count_c);
                        let peer_ip = peer_ov_c
                            .lock()
                            .ok()
                            .and_then(|g| *g)
                            .unwrap_or_else(|| peer_addr.ip());
                        thread::spawn(move || {
                            handle_lan_client(
                                incoming,
                                peer_ip,
                                tokens_t,
                                allow_t,
                                active_t,
                                total_t,
                                blocked_t,
                                target_t,
                                active_gen_t,
                                req_count_t,
                                ttft_t,
                            );
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        let pause = if last_conn.elapsed() < Duration::from_millis(400) {
                            Duration::from_millis(2)
                        } else {
                            Duration::from_millis(20)
                        };
                        thread::sleep(pause);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });

        {
            let mut st = self.state.lock().unwrap();
            st.enabled = true;
            st.port = actual_port;
            st.bound_port = actual_port;
            st.bind_host = "0.0.0.0".into();
            st.allowlist_raw = parsed_al.raw;
            st.last_error = None;
            st.stop_flag = Some(stop_flag);
            st.join_handle = Some(jh);
        }
        Ok((self.status_json(), generated_tok))
    }

    pub fn update_config(&self, port: u16, allowlist: &str) -> Result<Json, String> {
        if !is_valid_port(port) {
            let msg = format!(
                "Invalid LAN port {}. Choose a port between {} and {}.",
                port, MIN_LAN_PORT, MAX_LAN_PORT
            );
            self.state.lock().unwrap().last_error = Some(msg.clone());
            return Err(msg);
        }
        let parsed_al = LanIpAllowlist::parse(allowlist);
        if !parsed_al.is_valid() {
            let msg = format!(
                "Invalid allowlist entry: {}",
                parsed_al.invalid_entries.join(", ")
            );
            self.state.lock().unwrap().last_error = Some(msg.clone());
            return Err(msg);
        }
        let was_enabled = self.state.lock().unwrap().enabled;
        if was_enabled {
            let (st, _) = self.set_enabled(true, Some(port), Some(&parsed_al.raw))?;
            Ok(st)
        } else {
            {
                let mut st = self.state.lock().unwrap();
                st.port = port;
                st.allowlist_raw = parsed_al.raw.clone();
                st.last_error = None;
            }
            *self.allowlist.lock().unwrap() = parsed_al;
            Ok(self.status_json())
        }
    }

    pub fn generate_token(&self, rotate: bool, label: Option<&str>) -> (String, LanTokenRecord, Json) {
        let (raw, rec) = {
            let mut ts = self.tokens.lock().unwrap();
            ts.generate(rotate, label)
        };
        (raw, rec, self.status_json())
    }

    pub fn revoke_tokens(&self, id: Option<&str>) -> (usize, Json) {
        let removed = {
            let mut ts = self.tokens.lock().unwrap();
            ts.revoke(id)
        };
        (removed, self.status_json())
    }
}

impl Drop for LanGateway {
    fn drop(&mut self) {
        self.stop();
    }
}

fn is_allowed_lan_path(path: &str) -> bool {
    path == "/health"
        || path == "/props"
        || path == "/v1/models"
        || path.starts_with("/v1/")
        || path == "/tarkh/models"
        || path == "/tarkh/telemetry"
        || path.starts_with("/slots/")
}

#[allow(clippy::too_many_arguments)]
fn handle_lan_client(
    mut stream: TcpStream,
    peer_ip: IpAddr,
    tokens: Arc<Mutex<LanTokenStore>>,
    allowlist: Arc<Mutex<LanIpAllowlist>>,
    active_requests: Arc<AtomicU64>,
    total_requests: Arc<AtomicU64>,
    blocked_requests: Arc<AtomicU64>,
    target_provider: BackendTargetFn,
    active_generations: Arc<AtomicU64>,
    req_count: Arc<AtomicU64>,
    on_ttft_ms: Arc<dyn Fn(u64) + Send + Sync>,
) {
    // 1. Optional IP / CIDR allowlist gate BEFORE reading full body!
    let allowed = allowlist.lock().map(|al| al.allows_ip(peer_ip)).unwrap_or(false);
    if !allowed {
        blocked_requests.fetch_add(1, Ordering::Relaxed);
        let msg = format!(
            "Forbidden. Client IP {} is not in the configured LAN allowlist.",
            format_ip(peer_ip)
        );
        let body = Json::obj(vec![(
            "error",
            Json::obj(vec![
                ("message", Json::Str(msg)),
                ("type", Json::Str("access_denied".into())),
            ]),
        )])
        .encode();
        let _ = http::write_json(&mut stream, 403, &body);
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }

    let req = match http::read_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    // 2. Block loopback-only pairing & desktop control-plane routes over LAN
    if req.path.starts_with("/tarkh/pair") {
        blocked_requests.fetch_add(1, Ordering::Relaxed);
        let body = r#"{"error":{"message":"1-Tap pairing is restricted to loopback (127.0.0.1) only.","type":"loopback_only"}}"#;
        let _ = http::write_json(&mut stream, 403, body);
        return;
    }
    if req.path.starts_with("/api/") {
        blocked_requests.fetch_add(1, Ordering::Relaxed);
        let body = r#"{"error":{"message":"Desktop workspace APIs are restricted to loopback (127.0.0.1) only.","type":"loopback_only"}}"#;
        let _ = http::write_json(&mut stream, 403, body);
        return;
    }

    // 3. Mandatory Bearer token authentication on EVERY LAN request
    let auth_ok = req
        .headers
        .get("authorization")
        .and_then(|h| crate::extract_bearer_token(h))
        .map(|tok| tokens.lock().map(|mut ts| ts.verify_and_touch(tok)).unwrap_or(false))
        .unwrap_or(false);
    if !auth_ok {
        blocked_requests.fetch_add(1, Ordering::Relaxed);
        let body = r#"{"error":{"message":"Unauthorized. Provide a valid Bearer token for Wi-Fi / LAN access.","type":"authentication_error"}}"#;
        let _ = http::write_json(&mut stream, 401, body);
        return;
    }

    if !is_allowed_lan_path(&req.path) {
        let body = r#"{"error":{"message":"LAN gateway only exposes OpenAI API endpoints (/v1/* and /health).","type":"not_found"}}"#;
        let _ = http::write_json(&mut stream, 404, body);
        return;
    }

    // 4. Forward authenticated OpenAI API request upstream (never leak LAN token upstream!)
    total_requests.fetch_add(1, Ordering::Relaxed);
    req_count.fetch_add(1, Ordering::Relaxed);
    let _active_lan = ActiveCountGuard::acquire(&active_requests);
    let _active_gen = if req.path.starts_with("/v1/chat/completions")
        || req.path.starts_with("/v1/completions")
    {
        Some(ActiveCountGuard::acquire(&active_generations))
    } else {
        None
    };

    let (backend_url, backend_key) = target_provider();
    match http::proxy_stream_ext(
        &mut stream,
        &backend_url,
        &backend_key,
        &req.method,
        &req.raw_target,
        &req.body,
        None, // NEVER forward client's LAN Bearer token upstream
        true, // Abort upstream immediately if LAN client disconnects mid-prefill/stream
    ) {
        Ok(stats) => {
            if stats.ttft_ms > 0 {
                on_ttft_ms(stats.ttft_ms);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn pick_free_port() -> u16 {
        // Pick a port outside OS ephemeral ranges (macOS 49152-65535, Linux 32768-60999)
        // so parallel tests and XNU TCP simultaneous-open self-connect never collide.
        static NEXT_PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(24100);
        for _ in 0..4000 {
            let candidate = NEXT_PORT.fetch_add(1, Ordering::Relaxed);
            if candidate < 24000 || candidate > 30000 {
                NEXT_PORT.store(24100, Ordering::Relaxed);
                continue;
            }
            if TcpListener::bind(("0.0.0.0", candidate)).is_ok() {
                return candidate;
            }
        }
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    fn send_raw_http(port: u16, raw: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).ok();
        s.write_all(raw.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn sha256_matches_fips_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn lan_allowlist_validates_ports_cidrs_wildcards_and_ipv6_mapped() {
        assert!(!is_valid_port(0));
        assert!(!is_valid_port(80));
        assert!(!is_valid_port(1023));
        assert!(is_valid_port(1024));
        assert!(is_valid_port(8080));
        assert!(is_valid_port(65535));

        let empty = LanIpAllowlist::parse("");
        assert!(empty.is_valid() && empty.is_empty());
        assert!(empty.allows_ipv4_str("192.168.1.42"));

        let parsed = LanIpAllowlist::parse("192.168.1.42, 192.168.2.0/24; 10.0.* 172.16.5.");
        assert!(parsed.is_valid());
        assert_eq!(parsed.rules.len(), 4);
        assert!(parsed.allows_ipv4_str("192.168.1.42"));
        assert!(!parsed.allows_ipv4_str("192.168.1.43"));
        assert!(parsed.allows_ipv4_str("192.168.2.200"));
        assert!(!parsed.allows_ipv4_str("192.168.3.1"));
        assert!(parsed.allows_ipv4_str("10.0.99.5"));
        assert!(!parsed.allows_ipv4_str("10.1.0.1"));
        assert!(parsed.allows_ipv4_str("172.16.5.9"));
        assert!(!parsed.allows_ipv4_str("172.16.6.9"));

        let mapped: IpAddr = "::ffff:192.168.1.42".parse().unwrap();
        assert_eq!(format_ip(mapped), "192.168.1.42");
        assert!(parsed.allows_ip(mapped));

        let bad = LanIpAllowlist::parse("192.168.1.42, 999.1.1.1, 192.168.1.0/33, 01.2.3.4");
        assert!(!bad.is_valid());
        assert_eq!(bad.invalid_entries, vec!["999.1.1.1", "192.168.1.0/33", "01.2.3.4"]);
    }

    #[test]
    fn desktop_lan_gateway_enforces_default_off_auth_allowlist_chunked_sse_and_disconnect_abort() {
        let upstream_auth = Arc::new(Mutex::new(String::new()));
        let upstream_aborted = Arc::new(AtomicBool::new(false));
        let mock_up = TcpListener::bind("127.0.0.1:0").unwrap();
        let up_port = mock_up.local_addr().unwrap().port();
        let up_stop = Arc::new(AtomicBool::new(false));
        let up_stop_c = Arc::clone(&up_stop);
        let up_auth_c = Arc::clone(&upstream_auth);
        let up_abort_c = Arc::clone(&upstream_aborted);
        mock_up.set_nonblocking(true).ok();

        let mock_handle = thread::spawn(move || {
            while !up_stop_c.load(Ordering::Acquire) {
                match mock_up.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let auth_t = Arc::clone(&up_auth_c);
                        let abort_t = Arc::clone(&up_abort_c);
                        thread::spawn(move || {
                            let req = match http::read_request(&mut s) {
                                Ok(Some(r)) => r,
                                _ => return,
                            };
                            if let Some(a) = req.headers.get("authorization") {
                                *auth_t.lock().unwrap() = a.clone();
                            }
                            if req.path == "/v1/models" {
                                let _ = http::write_json(
                                    &mut s,
                                    200,
                                    r#"{"object":"list","data":[{"id":"quanta-local"}]}"#,
                                );
                            } else if req.path == "/v1/chat/completions" {
                                let body_str = String::from_utf8_lossy(&req.body);
                                if body_str.contains("SLOW_ABORT_TEST") {
                                    // Simulate slow prefill; detect upstream abort via read EOF/RST
                                    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
                                    let mut b = [0u8; 16];
                                    match s.read(&mut b) {
                                        Ok(0) | Err(_) => abort_t.store(true, Ordering::Release),
                                        Ok(_) => {}
                                    }
                                    return;
                                }
                                let sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nConnection: close\r\n\r\n\
                                    data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n\
                                    data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n\
                                    data: [DONE]\n\n";
                                let _ = s.write_all(sse.as_bytes());
                                let _ = s.flush();
                            }
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let tmp_dir = std::env::temp_dir().join(format!("tarkh_lan_gw_test_{}", now_unix_ms()));
        let _ = fs::create_dir_all(&tmp_dir);
        let tokens_path = tmp_dir.join("lan_tokens.json");
        let up_url = format!("http://127.0.0.1:{}", up_port);
        let gw = LanGateway::new(
            tokens_path,
            DEFAULT_LAN_PORT,
            String::new(),
            Arc::new(move || (up_url.clone(), "internal-backend-secret".into())),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)),
            Arc::new(|_| {}),
        );
        *gw.peer_ip_override.lock().unwrap() = Some("192.168.1.42".parse().unwrap());

        // 1. Default OFF
        let init = gw.status_json();
        assert_eq!(init.get("enabled").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(init.get("bind_host").and_then(|x| x.as_str()), Some("127.0.0.1"));

        // 2. Reject invalid port & allowlist
        assert!(gw.set_enabled(true, Some(80), None).is_err());
        assert!(gw.set_enabled(true, Some(pick_free_port()), Some("999.1.1.1")).is_err());

        // 3. Enable on free port -> auto-mints Bearer token
        let lan_port = pick_free_port();
        let (st_on, gen_tok) = gw.set_enabled(true, Some(lan_port), Some("")).unwrap();
        assert_eq!(st_on.get("enabled").and_then(|x| x.as_bool()), Some(true));
        let tok = gen_tok.expect("first LAN token should be minted");
        assert!(tok.starts_with(LAN_TOKEN_PREFIX));

        // 4. No token -> 401; /tarkh/pair/* -> 403 loopback_only; /api/config -> 403 loopback_only
        let r401 = send_raw_http(lan_port, &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\n\r\n", lan_port));
        assert!(r401.starts_with("HTTP/1.1 401"), "got: {}", r401);
        let r_pair = send_raw_http(lan_port, &format!("POST /tarkh/pair/request HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nContent-Length: 2\r\n\r\n{{}}", lan_port));
        assert!(r_pair.starts_with("HTTP/1.1 403") && r_pair.contains("loopback_only"), "got: {}", r_pair);
        let r_api = send_raw_http(lan_port, &format!("GET /api/config HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, tok));
        assert!(r_api.starts_with("HTTP/1.1 403") && r_api.contains("loopback_only"), "got: {}", r_api);

        // 5. Valid Bearer -> 200 /v1/models & translates upstream auth without leaking LAN token
        let r200 = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, tok),
        );
        assert!(r200.starts_with("HTTP/1.1 200") && r200.contains("quanta-local"), "got: {}", r200);
        assert_eq!(upstream_auth.lock().unwrap().as_str(), "Bearer internal-backend-secret");

        // 6. Chunked POST + Expect: 100-continue SSE streaming over LAN
        let body = r#"{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let hex = format!("{:x}", body.len());
        let r_sse = send_raw_http(
            lan_port,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{}\r\n{}\r\n0\r\n\r\n",
                lan_port, tok, hex, body
            ),
        );
        assert!(r_sse.starts_with("HTTP/1.1 200") && r_sse.contains("data: [DONE]"), "got: {}", r_sse);

        // 7. Allowlist enforcement
        gw.update_config(lan_port, "192.168.1.42, 10.0.0.0/24").unwrap();
        *gw.peer_ip_override.lock().unwrap() = Some("192.168.1.99".parse().unwrap());
        let r_denied = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, tok),
        );
        assert!(r_denied.starts_with("HTTP/1.1 403") && r_denied.contains("access_denied"), "got: {}", r_denied);
        *gw.peer_ip_override.lock().unwrap() = Some("10.0.0.77".parse().unwrap());
        let r_cidr = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, tok),
        );
        assert!(r_cidr.starts_with("HTTP/1.1 200"), "got: {}", r_cidr);

        // 8. Premature LAN client disconnect aborts upstream promptly
        let slow_body = r#"{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"SLOW_ABORT_TEST"}]}"#;
        {
            let mut s = TcpStream::connect(("127.0.0.1", lan_port)).unwrap();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                lan_port, tok, slow_body.len(), slow_body
            );
            s.write_all(req.as_bytes()).unwrap();
            s.flush().unwrap();
            thread::sleep(Duration::from_millis(120));
            // Drop socket abruptly
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while !upstream_aborted.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(upstream_aborted.load(Ordering::Acquire), "upstream MUST be aborted promptly when LAN client disconnects");

        // 9. Rotate & revoke tokens
        let (new_tok, _, _) = gw.generate_token(true, Some("Rotated"));
        let r_old = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, tok),
        );
        assert!(r_old.starts_with("HTTP/1.1 401"));
        let r_new = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, new_tok),
        );
        assert!(r_new.starts_with("HTTP/1.1 200"));
        gw.revoke_tokens(None);
        let r_rev = send_raw_http(
            lan_port,
            &format!("GET /v1/models HTTP/1.1\r\nHost: 192.168.1.10:{}\r\nAuthorization: Bearer {}\r\n\r\n", lan_port, new_tok),
        );
        assert!(r_rev.starts_with("HTTP/1.1 401"));

        // 10. Toggle OFF closes listener cleanly
        let (st_off, _) = gw.set_enabled(false, None, None).unwrap();
        assert_eq!(st_off.get("enabled").and_then(|x| x.as_bool()), Some(false));
        assert!(TcpStream::connect(("127.0.0.1", lan_port)).is_err());

        up_stop.store(true, Ordering::Release);
        let _ = mock_handle.join();
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
