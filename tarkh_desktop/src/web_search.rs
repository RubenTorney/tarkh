//! Zero-crate federated Agentic Web Search (8 sources) & Deep Research (12–16 sources)
//! with strict SSRF protection, parallel provider queries, and Readability page extraction.
//!
//! Supported providers (0 API key required):
//! - DuckDuckGo HTML / Lite (up to 10 results)
//! - Optional user-configured SearXNG JSON API
//! - Wikipedia Action/REST API (`<lang>.wikipedia.org/w/api.php`)
//! - Hacker News Algolia API (`hn.algolia.com/api/v1/search`)
//! - arXiv Atom API (`export.arxiv.org/api/query`) & GitHub public search (code/paper/deep queries)

use crate::http;
use crate::json::{self, Json};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_QUICK_LIMIT: usize = 8;
pub const DEFAULT_DEEP_LIMIT: usize = 14;
pub const MAX_SEARCH_LIMIT: usize = 16;
pub const QUICK_EXTRACT_TOP_N: usize = 3;
pub const DEEP_EXTRACT_TOP_N: usize = 5;
pub const MAX_PAGE_EXCERPT_CHARS: usize = 2200;
const CURL_CONNECT_TIMEOUT_SECS: &str = "4";
const CURL_MAX_TIME_SECS: &str = "6";
const HARD_WALL_TIMEOUT: Duration = Duration::from_millis(6800);
const MAX_RESPONSE_BYTES: usize = 512 * 1024;
const USER_AGENT: &str = "TarkhDesktop/2.0 (Local AI Research; +https://github.com/RubenTorney/tarkh)";

#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub query: String,
    pub mode: String, // "quick" | "deep"
    pub limit: usize,
    pub searxng_url: Option<String>,
    pub lang: String,
    pub sub_queries: Vec<String>,
    pub fetch_urls: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchSource {
    pub title: String,
    pub url: String,
    pub domain: String,
    pub provider: String,
    pub snippet: String,
    pub excerpt: String,
    pub fetched: bool,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct SearchResponse {
    pub query: String,
    pub mode: String,
    pub expanded_queries: Vec<String>,
    pub providers_used: Vec<String>,
    pub elapsed_ms: u64,
    pub sources: Vec<SearchSource>,
}

impl SearchResponse {
    pub fn to_json(&self) -> Json {
        let items: Vec<Json> = self
            .sources
            .iter()
            .enumerate()
            .map(|(i, s)| {
                Json::obj(vec![
                    ("idx", Json::Num((i + 1) as f64)),
                    ("title", Json::Str(s.title.clone())),
                    ("url", Json::Str(s.url.clone())),
                    ("domain", Json::Str(s.domain.clone())),
                    ("provider", Json::Str(s.provider.clone())),
                    ("snippet", Json::Str(s.snippet.clone())),
                    ("excerpt", Json::Str(s.excerpt.clone())),
                    ("fetched", Json::Bool(s.fetched)),
                ])
            })
            .collect();
        Json::obj(vec![
            ("ok", Json::Bool(true)),
            ("query", Json::Str(self.query.clone())),
            ("mode", Json::Str(self.mode.clone())),
            (
                "expanded_queries",
                Json::Arr(self.expanded_queries.iter().cloned().map(Json::Str).collect()),
            ),
            (
                "providers_used",
                Json::Arr(self.providers_used.iter().cloned().map(Json::Str).collect()),
            ),
            ("count", Json::Num(self.sources.len() as f64)),
            ("elapsed_ms", Json::Num(self.elapsed_ms as f64)),
            ("sources", Json::Arr(items)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ValidatedUrl {
    #[allow(dead_code)]
    pub url: String,
    #[allow(dead_code)]
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub resolved_ips: Vec<IpAddr>,
}

/// Returns true if an IP address is loopback, private, link-local, CGNAT, multicast,
/// unspecified, documentation, or reserved (blocked by SSRF guard).
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

/// Returns true for standard Fake-IP DNS pools allocated by TUN VPN proxies
/// (Clash / Mihomo / Sing-box / v2ray / Surge / Shadowrocket / OpenClash):
/// - `198.18.0.0/15` (RFC 2544 benchmarking range, non-routable on LANs)
/// - `fc00::/18` (Sing-box / Clash default Fake-IPv6; real RFC 4193 LAN ULAs use `fd00::/8`)
/// - `fdfe:dcba:9876::/48` (Clash / Mihomo default Fake-IPv6 pool)
///
/// Only consulted for resolved DNS addresses of genuine public domain names,
/// never for raw IP literals or local/internal hostnames.
pub fn is_vpn_fake_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            o[0] == 198 && (o[1] & 0xfe) == 18
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                let o = v4.octets();
                return o[0] == 198 && (o[1] & 0xfe) == 18;
            }
            let s = v6.segments();
            // NAT64 64:ff9b::/96 wrapping 198.18.0.0/15
            if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0
            {
                let b0 = (s[6] >> 8) as u8;
                let b1 = (s[6] & 0xff) as u8;
                return b0 == 198 && (b1 & 0xfe) == 18;
            }
            // IPv4-compatible ::198.18.x.x (excluding :: and ::1)
            if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
                let b0 = (s[6] >> 8) as u8;
                let b1 = (s[6] & 0xff) as u8;
                return b0 == 198 && (b1 & 0xfe) == 18;
            }
            // fc00::/18 (Sing-box / Clash Fake-IPv6)
            if s[0] == 0xfc00 && (s[1] & 0xc000) == 0 {
                return true;
            }
            // fdfe:dcba:9876::/48 (Clash / Mihomo default Fake-IPv6)
            if s[0] == 0xfdfe && s[1] == 0xdcba && s[2] == 0x9876 {
                return true;
            }
            false
        }
    }
}

/// Returns true iff an IP returned by DNS for a verified multi-label public domain
/// is permitted (globally routable public IP or TUN VPN Fake-IP pool).
pub fn is_allowed_resolved_domain_ip(ip: IpAddr) -> bool {
    !is_blocked_ip(ip) || is_vpn_fake_ip(ip)
}

fn is_blocked_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    // 0.0.0.0/8 (this network / unspecified)
    if o[0] == 0 {
        return true;
    }
    // 10.0.0.0/8 (RFC1918)
    if o[0] == 10 {
        return true;
    }
    // 100.64.0.0/10 (CGNAT RFC6598)
    if o[0] == 100 && (o[1] & 0xc0) == 64 {
        return true;
    }
    // 127.0.0.0/8 (loopback)
    if o[0] == 127 {
        return true;
    }
    // 169.254.0.0/16 (link-local & cloud metadata 169.254.169.254)
    if o[0] == 169 && o[1] == 254 {
        return true;
    }
    // 172.16.0.0/12 (RFC1918)
    if o[0] == 172 && (o[1] & 0xf0) == 16 {
        return true;
    }
    // 192.0.0.0/24 (IETF protocol assignments) & documentation ranges
    if o[0] == 192 && o[1] == 0 && (o[2] == 0 || o[2] == 2) {
        return true;
    }
    // 192.168.0.0/16 (RFC1918)
    if o[0] == 192 && o[1] == 168 {
        return true;
    }
    // 198.18.0.0/15 (benchmarking) & 198.51.100.0/24 (doc)
    if o[0] == 198 && ((o[1] & 0xfe) == 18 || (o[1] == 51 && o[2] == 100)) {
        return true;
    }
    // 203.0.113.0/24 (doc)
    if o[0] == 203 && o[1] == 0 && o[2] == 113 {
        return true;
    }
    // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved + 255.255.255.255 broadcast
    if o[0] >= 224 {
        return true;
    }
    v4.is_private()
        || v4.is_loopback()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_unspecified()
        || v4.is_multicast()
}

fn is_blocked_ipv6(v6: Ipv6Addr) -> bool {
    if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
        return true;
    }
    // IPv4-mapped ::ffff:a.b.c.d
    if let Some(v4) = v6.to_ipv4_mapped() {
        return is_blocked_ipv4(v4);
    }
    let s = v6.segments();
    // IPv4-compatible ::a.b.c.d
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        let v4 = Ipv4Addr::new(
            (s[6] >> 8) as u8,
            (s[6] & 0xff) as u8,
            (s[7] >> 8) as u8,
            (s[7] & 0xff) as u8,
        );
        return is_blocked_ipv4(v4);
    }
    // Unique local fc00::/7
    if (s[0] & 0xfe00) == 0xfc00 {
        return true;
    }
    // Link-local fe80::/10 & deprecated site-local fec0::/10
    if (s[0] & 0xffc0) == 0xfe80 || (s[0] & 0xffc0) == 0xfec0 {
        return true;
    }
    // Documentation 2001:db8::/32
    if s[0] == 0x2001 && s[1] == 0x0db8 {
        return true;
    }
    // NAT64 well-known prefix 64:ff9b::/96 wrapping IPv4
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        let v4 = Ipv4Addr::new(
            (s[6] >> 8) as u8,
            (s[6] & 0xff) as u8,
            (s[7] >> 8) as u8,
            (s[7] & 0xff) as u8,
        );
        return is_blocked_ipv4(v4);
    }
    false
}

fn is_metadata_or_link_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            o[0] == 0 || (o[0] == 169 && o[1] == 254) || o[0] >= 224
        }
        IpAddr::V6(v6) => {
            if v6.is_unspecified() || v6.is_multicast() {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_metadata_or_link_local_ip(IpAddr::V4(v4));
            }
            let s = v6.segments();
            (s[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Parses an http:// or https:// URL strictly, rejecting control characters, userinfo, and bad ports.
pub fn parse_http_or_https_url(raw: &str) -> Result<(String, String, u16, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 2048 {
        return Err("URL is empty or exceeds 2048 bytes".into());
    }
    if trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err("URL contains invalid whitespace or control characters".into());
    }
    let lower_prefix = trimmed.get(..8).unwrap_or(trimmed).to_ascii_lowercase();
    let (scheme, rest) = if lower_prefix.starts_with("https://") {
        ("https".to_string(), &trimmed[8..])
    } else if lower_prefix.starts_with("http://") {
        ("http".to_string(), &trimmed[7..])
    } else {
        return Err("Only http:// and https:// URLs are allowed".into());
    };

    let (authority, path_q) = match rest.find(|c| c == '/' || c == '?' || c == '#') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err("URL host is empty".into());
    }
    if authority.contains('@') || authority.contains('\\') {
        return Err("URL authority must not contain userinfo or backslashes".into());
    }

    let default_port = if scheme == "https" { 443 } else { 80 };
    let (host, port) = if authority.starts_with('[') {
        let end = authority.find(']').ok_or("Unterminated IPv6 literal")?;
        let inner = &authority[1..end];
        let after = &authority[end + 1..];
        let p = if after.is_empty() {
            default_port
        } else if let Some(ps) = after.strip_prefix(':') {
            let parsed = ps.parse::<u16>().map_err(|_| "Invalid port in URL")?;
            if parsed == 0 {
                return Err("Port 0 is not allowed".into());
            }
            parsed
        } else {
            return Err("Invalid IPv6 host:port syntax".into());
        };
        (inner.to_ascii_lowercase(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        if h.contains(':') {
            return Err("Unbracketed IPv6 literal in URL".into());
        }
        let parsed = ps.parse::<u16>().map_err(|_| "Invalid port in URL")?;
        if parsed == 0 {
            return Err("Port 0 is not allowed".into());
        }
        (h.to_ascii_lowercase(), parsed)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };

    if host.is_empty() || host.starts_with('.') || host.contains("..") {
        return Err("Malformed host in URL".into());
    }

    Ok((scheme, host, port, path_q.to_string()))
}

fn looks_like_obfuscated_ip(host: &str) -> bool {
    let trimmed = host.trim_end_matches('.');
    if trimmed.is_empty() {
        return true;
    }
    // Reject single integer IP (e.g. 2130706433 or 0x7f000001) or shorthand octal/hex dotted forms (0177.0.0.1, 127.1)
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() <= 4
        && parts.iter().all(|p| {
            !p.is_empty()
                && (p.bytes().all(|b| b.is_ascii_digit())
                    || ((p.starts_with("0x") || p.starts_with("0X"))
                        && p.len() > 2
                        && p[2..].bytes().all(|b| b.is_ascii_hexdigit())))
        })
    {
        // Standard 4-part decimal IPv4 without leading zeros is handled by Ipv4Addr::parse;
        // anything else (fewer than 4 parts, hex, or octal leading zero) is obfuscated!
        if parts.len() != 4 {
            return true;
        }
        if parts
            .iter()
            .any(|p| p.starts_with("0x") || p.starts_with("0X") || (p.len() > 1 && p.starts_with('0')))
        {
            return true;
        }
    }
    false
}

/// Validates that a URL points strictly to a public Internet http(s) endpoint.
/// Blocks loopback, RFC1918, link-local/metadata, CGNAT, ULA IPv6, localhost/internal domains,
/// obfuscated numeric IPs, and DNS records resolving to any blocked IP.
pub fn validate_public_url(raw: &str, resolve_dns: bool) -> Result<ValidatedUrl, String> {
    let (scheme, host, port, _path) = parse_http_or_https_url(raw)?;
    let norm = host.trim_end_matches('.');

    if norm == "localhost"
        || norm.ends_with(".localhost")
        || norm.ends_with(".local")
        || norm.ends_with(".internal")
        || norm.ends_with(".localdomain")
        || norm.ends_with(".home.arpa")
        || norm == "metadata"
        || norm == "metadata.google.internal"
        || norm == "instance-data"
    {
        return Err(format!("SSRF blocked: private/local hostname '{}'", host));
    }

    if let Ok(ip) = norm.parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(format!("SSRF blocked: private or loopback IP '{}'", ip));
        }
        return Ok(ValidatedUrl {
            url: raw.trim().to_string(),
            scheme,
            host,
            port,
            resolved_ips: vec![ip],
        });
    }

    if looks_like_obfuscated_ip(norm) {
        return Err(format!("SSRF blocked: obfuscated numeric IP host '{}'", host));
    }

    let mut resolved_ips = Vec::new();
    if resolve_dns {
        let addrs = (norm, port)
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for '{}': {}", norm, e))?;
        for sa in addrs {
            let ip = sa.ip();
            if !is_allowed_resolved_domain_ip(ip) {
                return Err(format!(
                    "SSRF blocked: host '{}' resolved to private/loopback IP {}",
                    norm, ip
                ));
            }
            if !resolved_ips.contains(&ip) {
                resolved_ips.push(ip);
            }
        }
        if resolved_ips.is_empty() {
            return Err(format!("DNS resolution returned no addresses for '{}'", norm));
        }
    }

    Ok(ValidatedUrl {
        url: raw.trim().to_string(),
        scheme,
        host,
        port,
        resolved_ips,
    })
}

/// Validates an explicitly user-configured SearXNG base URL.
/// Loopback and LAN IPs ARE allowed (for self-hosted SearXNG), while non-http(s) schemes
/// and cloud metadata / link-local ranges (169.254.0.0/16, fe80::/10) remain blocked.
pub fn validate_searxng_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let (_scheme, host, _port, _path) = parse_http_or_https_url(trimmed)?;
    let norm = host.trim_end_matches('.');
    if norm == "metadata.google.internal" || norm == "metadata" || norm == "instance-data" {
        return Err(format!("SSRF blocked: metadata host '{}' not allowed for searxng_url", host));
    }
    if let Ok(ip) = norm.parse::<IpAddr>() {
        if is_metadata_or_link_local_ip(ip) {
            return Err(format!(
                "SSRF blocked: link-local/metadata IP '{}' not allowed for searxng_url",
                ip
            ));
        }
    } else if looks_like_obfuscated_ip(norm) {
        return Err(format!("SSRF blocked: obfuscated IP '{}' not allowed for searxng_url", host));
    }
    Ok(trimmed.to_string())
}

pub fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => {
                const HEX: &[u8; 16] = b"0123456789ABCDEF";
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }
    out
}

pub fn sanitize_lang(raw: &str) -> String {
    let base = raw
        .trim()
        .split(|c| c == '-' || c == '_')
        .next()
        .unwrap_or("en")
        .to_ascii_lowercase();
    if base.len() >= 2 && base.len() <= 3 && base.bytes().all(|b| b.is_ascii_lowercase()) {
        base
    } else {
        "en".to_string()
    }
}

pub fn extract_domain(url: &str) -> String {
    if let Ok((_s, host, _p, _path)) = parse_http_or_https_url(url) {
        host.strip_prefix("www.").unwrap_or(&host).to_string()
    } else {
        String::new()
    }
}

pub fn canonicalize_url(url: &str) -> String {
    let trimmed = url.trim();
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let (base, query_opt) = match no_frag.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (no_frag, None),
    };
    let mut norm_base = base.trim_end_matches('/').to_string();
    if let Some((scheme, rest)) = norm_base.split_once("://") {
        if let Some((host, path)) = rest.split_once('/') {
            let h = host.to_ascii_lowercase();
            let h_clean = h.strip_prefix("www.").unwrap_or(&h);
            norm_base = format!("{}://{}/{}", scheme.to_ascii_lowercase(), h_clean, path);
        } else {
            let h = rest.to_ascii_lowercase();
            let h_clean = h.strip_prefix("www.").unwrap_or(&h);
            norm_base = format!("{}://{}", scheme.to_ascii_lowercase(), h_clean);
        }
    }
    if let Some(q) = query_opt {
        let kept: Vec<&str> = q
            .split('&')
            .filter(|kv| {
                let k = kv.split('=').next().unwrap_or("").to_ascii_lowercase();
                !k.is_empty()
                    && !k.starts_with("utm_")
                    && k != "fbclid"
                    && k != "gclid"
                    && k != "ref"
                    && k != "ref_src"
            })
            .collect();
        if !kept.is_empty() {
            norm_base.push('?');
            norm_base.push_str(&kept.join("&"));
        }
    }
    norm_base
}

fn spawn_capped_stdout<R: Read + Send + 'static>(
    mut reader: R,
    cap_bytes: usize,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let rem = cap_bytes.saturating_sub(out.len());
                    if rem > 0 {
                        out.extend_from_slice(&buf[..n.min(rem)]);
                    }
                    if out.len() >= cap_bytes {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        out
    })
}

pub(crate) fn parse_http_headers_and_body(raw: &[u8]) -> (u16, HashMap<String, String>, Vec<u8>) {
    let mut split_idx = None;
    let mut sep_len = 4usize;
    for i in 0..raw.len().saturating_sub(3) {
        if &raw[i..i + 4] == b"\r\n\r\n" {
            split_idx = Some(i);
            sep_len = 4;
            break;
        }
    }
    if split_idx.is_none() {
        for i in 0..raw.len().saturating_sub(1) {
            if &raw[i..i + 2] == b"\n\n" {
                split_idx = Some(i);
                sep_len = 2;
                break;
            }
        }
    }
    let Some(idx) = split_idx else {
        return (200, HashMap::new(), raw.to_vec());
    };
    let head_str = String::from_utf8_lossy(&raw[..idx]);
    let mut status = 0u16;
    let mut headers = HashMap::new();
    for (i, line) in head_str.lines().enumerate() {
        let l = line.trim();
        if i == 0 && l.starts_with("HTTP/") {
            if let Some(code_s) = l.split_whitespace().nth(1) {
                status = code_s.parse::<u16>().unwrap_or(0);
            }
        } else if let Some((k, v)) = l.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let body = raw[idx + sep_len..].to_vec();
    (status, headers, body)
}

pub(crate) fn resolve_redirect_url(base: &str, loc: &str) -> Option<String> {
    let loc_t = loc.trim();
    if loc_t.is_empty() {
        return None;
    }
    let low = loc_t.to_ascii_lowercase();
    if low.starts_with("http://") || low.starts_with("https://") {
        return Some(loc_t.to_string());
    }
    let (scheme, host, port, _path) = parse_http_or_https_url(base).ok()?;
    let host_fmt = if host.contains(':') {
        format!("[{}]", host)
    } else {
        host
    };
    let default_port = if scheme == "https" { 443 } else { 80 };
    let authority = if port == default_port {
        host_fmt
    } else {
        format!("{}:{}", host_fmt, port)
    };
    if let Some(rest) = loc_t.strip_prefix("//") {
        return Some(format!("{}:{}", scheme, format!("//{}", rest)));
    }
    if loc_t.starts_with('/') {
        return Some(format!("{}://{}{}", scheme, authority, loc_t));
    }
    Some(format!("{}://{}/{}", scheme, authority, loc_t))
}

/// Fetches a URL using `curl` with strict 6s timeouts, capped reads, and SSRF validation
/// on both initial URL and every redirect hop (with `--resolve` IP pinning to block DNS rebinding).
fn fetch_url_text(
    initial_url: &str,
    allow_private_first_hop: bool,
    max_bytes: usize,
    accept: &str,
    lang: &str,
) -> Result<String, String> {
    let mut cur_url = initial_url.trim().to_string();
    for hop in 0..=2 {
        let mut resolve_arg: Option<String> = None;
        if hop == 0 && allow_private_first_hop {
            validate_searxng_url(&cur_url)?;
        } else {
            let v = validate_public_url(&cur_url, true)?;
            if let Some(ip) = v.resolved_ips.first() {
                // Pin exact validated IP in curl to eliminate DNS rebinding window.
                let is_literal = v.host.parse::<IpAddr>().is_ok();
                if !is_literal {
                    let ip_s = match ip {
                        IpAddr::V4(a) => a.to_string(),
                        IpAddr::V6(a) => format!("[{}]", a),
                    };
                    resolve_arg = Some(format!("{}:{}:{}", v.host, v.port, ip_s));
                }
            }
        }

        let mut cmd = Command::new("curl");
        cmd.args([
            "--silent",
            "--show-error",
            "--include",
            "--compressed",
            "--connect-timeout",
            CURL_CONNECT_TIMEOUT_SECS,
            "--max-time",
            CURL_MAX_TIME_SECS,
            "--max-redirs",
            "0",
            "--max-filesize",
            "1048576",
            "--proto",
            "=http,https",
            "--user-agent",
            USER_AGENT,
            "-H",
            &format!("Accept: {}", accept),
            "-H",
            &format!("Accept-Language: {},en;q=0.8", lang),
        ]);
        if let Some(ref res) = resolve_arg {
            cmd.args(["--resolve", res]);
        }
        cmd.args(["--", &cur_url]);
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to launch curl: {}", e))?;
        let out_handle = child
            .stdout
            .take()
            .map(|r| spawn_capped_stdout(r, max_bytes.saturating_add(16 * 1024)));

        let start = Instant::now();
        let mut timed_out = false;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if start.elapsed() >= HARD_WALL_TIMEOUT {
                        timed_out = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                Err(_) => break,
            }
        }
        let raw = out_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if timed_out && raw.is_empty() {
            return Err("request timed out (6s)".into());
        }
        if raw.is_empty() {
            return Err("empty HTTP response".into());
        }

        let (status, headers, body) = parse_http_headers_and_body(&raw);
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            if hop < 2 {
                if let Some(loc) = headers.get("location") {
                    if let Some(next) = resolve_redirect_url(&cur_url, loc) {
                        cur_url = next;
                        continue;
                    }
                }
            }
            return Err(format!("HTTP redirect ({}) blocked or exceeded hop limit", status));
        }
        if status >= 400 {
            return Err(format!("HTTP {}", status));
        }
        let body_slice = if body.len() > max_bytes {
            &body[..max_bytes]
        } else {
            &body[..]
        };
        return Ok(String::from_utf8_lossy(body_slice).into_owned());
    }
    Err("too many redirects".into())
}

// ---------------------------------------------------------------------------
// HTML / XML / Entity / Readability Extraction Utilities (pure Rust stdlib)
// ---------------------------------------------------------------------------

pub fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i..].find(';') {
                if semi_rel >= 2 && semi_rel <= 12 {
                    let ent = &s[i + 1..i + semi_rel];
                    let decoded = match ent {
                        "amp" => Some("&".to_string()),
                        "lt" => Some("<".to_string()),
                        "gt" => Some(">".to_string()),
                        "quot" => Some("\"".to_string()),
                        "apos" => Some("'".to_string()),
                        "nbsp" => Some(" ".to_string()),
                        "mdash" => Some("—".to_string()),
                        "ndash" => Some("–".to_string()),
                        "hellip" => Some("…".to_string()),
                        "rsquo" | "lsquo" => Some("'".to_string()),
                        "rdquo" | "ldquo" => Some("\"".to_string()),
                        "middot" => Some("·".to_string()),
                        "copy" => Some("©".to_string()),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16)
                                .ok()
                                .and_then(char::from_u32)
                                .map(|c| c.to_string())
                        }
                        _ if ent.starts_with('#') => ent[1..]
                            .parse::<u32>()
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string()),
                        _ => None,
                    };
                    if let Some(rep) = decoded {
                        out.push_str(&rep);
                        i += semi_rel + 1;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    collapse_ws(&decode_html_entities(&out))
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out.trim().to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut count = 0usize;
    for (idx, _) in s.char_indices() {
        if count == max_chars {
            let trimmed = s[..idx].trim_end();
            return format!("{}…", trimmed);
        }
        count += 1;
    }
    s.to_string()
}

fn strip_tag_blocks(input: &str, tag: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let open_pat = format!("<{}", tag);
    let close_pat = format!("</{}", tag);
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    while pos < input.len() {
        if let Some(rel) = lower[pos..].find(&open_pat) {
            let start = pos + rel;
            let after_idx = start + open_pat.len();
            let boundary_ok = lower
                .as_bytes()
                .get(after_idx)
                .map(|b| matches!(b, b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/'))
                .unwrap_or(false);
            if !boundary_ok {
                out.push_str(&input[pos..after_idx]);
                pos = after_idx;
                continue;
            }
            out.push_str(&input[pos..start]);
            if let Some(close_rel) = lower[after_idx..].find(&close_pat) {
                let close_start = after_idx + close_rel;
                if let Some(gt_rel) = lower[close_start..].find('>') {
                    pos = close_start + gt_rel + 1;
                    out.push(' ');
                    continue;
                }
            }
            // Unclosed tag: drop rest of block safely
            break;
        } else {
            out.push_str(&input[pos..]);
            break;
        }
    }
    out
}

fn strip_html_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut pos = 0usize;
    while pos < input.len() {
        if let Some(rel) = input[pos..].find("<!--") {
            let start = pos + rel;
            out.push_str(&input[pos..start]);
            if let Some(end_rel) = input[start + 4..].find("-->") {
                pos = start + 4 + end_rel + 3;
            } else {
                break;
            }
        } else {
            out.push_str(&input[pos..]);
            break;
        }
    }
    out
}

fn extract_tag_inner(input: &str, tag: &str) -> Option<String> {
    let lower = input.to_ascii_lowercase();
    let open_pat = format!("<{}", tag);
    let close_pat = format!("</{}>", tag);
    let mut scan = 0usize;
    while let Some(rel) = lower[scan..].find(&open_pat) {
        let start = scan + rel;
        let after = start + open_pat.len();
        let ok = lower
            .as_bytes()
            .get(after)
            .map(|b| matches!(b, b'>' | b' ' | b'\t' | b'\n' | b'\r'))
            .unwrap_or(false);
        if !ok {
            scan = after;
            continue;
        }
        let open_end = start + lower[start..].find('>')? + 1;
        let close_pos = open_end + lower[open_end..].find(&close_pat)?;
        return Some(input[open_end..close_pos].to_string());
    }
    None
}

/// Readability-style HTML text extractor: removes scripts, styles, nav, headers, footers,
/// asides, SVG, and comments; prefers `<article>` / `<main>` when present; preserves
/// paragraph breaks and caps output cleanly at `max_chars` (default 2,200 chars).
#[allow(dead_code)]
pub fn extract_readable_text(html: &str, max_chars: usize) -> String {
    extract_readable_text_for_query(html, max_chars, "")
}

pub fn extract_readable_text_for_query(html: &str, max_chars: usize, query: &str) -> String {
    let mut cleaned = strip_html_comments(html);
    for tag in [
        "script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form",
        "template", "iframe",
    ] {
        cleaned = strip_tag_blocks(&cleaned, tag);
    }

    let focused = extract_tag_inner(&cleaned, "article")
        .or_else(|| extract_tag_inner(&cleaned, "main"))
        .unwrap_or_else(|| extract_tag_inner(&cleaned, "body").unwrap_or_else(|| cleaned.clone()));

    let primary = html_fragment_to_paragraphs(&focused);
    let best = if primary.chars().count() >= 240 {
        primary
    } else {
        let fallback = html_fragment_to_paragraphs(&cleaned);
        if fallback.len() > primary.len() {
            fallback
        } else {
            primary
        }
    };
    if best.chars().count() <= max_chars || query.trim().is_empty() {
        return truncate_chars(&best, max_chars);
    }
    select_relevant_excerpts(&best, query, max_chars)
}

fn html_fragment_to_paragraphs(frag: &str) -> String {
    let mut out = String::with_capacity(frag.len().min(65536));
    let bytes = frag.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(gt_rel) = frag[i..].find('>') {
                let tag_raw = &frag[i + 1..i + gt_rel];
                let tag_name = tag_raw
                    .trim_start_matches('/')
                    .split(|c: char| c.is_whitespace() || c == '/')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if matches!(
                    tag_name.as_str(),
                    "p" | "div"
                        | "br"
                        | "li"
                        | "tr"
                        | "h1"
                        | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "blockquote"
                        | "pre"
                        | "section"
                ) {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += gt_rel + 1;
                continue;
            }
        }
        let ch = frag[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    let decoded = decode_html_entities(&out);
    let mut lines: Vec<String> = Vec::new();
    for raw_line in decoded.lines() {
        let line = collapse_ws(raw_line);
        if line.len() >= 2 {
            lines.push(line);
        }
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Provider Parsers (all pure functions — unit tested directly without network)
// ---------------------------------------------------------------------------

fn unwrap_ddg_url(raw_href: &str) -> String {
    let decoded_ent = decode_html_entities(raw_href.trim());
    let normalized = if decoded_ent.starts_with("//") {
        format!("https:{}", decoded_ent)
    } else if decoded_ent.starts_with("/l/?") {
        format!("https://duckduckgo.com{}", decoded_ent)
    } else {
        decoded_ent
    };
    if let Some((_, query)) = normalized.split_once('?') {
        for pair in query.split('&') {
            if let Some((k, v)) = pair.split_once('=') {
                if k == "uddg" {
                    return http::url_decode(v);
                }
            }
        }
    }
    normalized
}

fn extract_attr(tag: &str, attr_name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let needle = format!("{}=", attr_name.to_ascii_lowercase());
    let mut scan = 0usize;
    while let Some(rel) = lower[scan..].find(&needle) {
        let pos = scan + rel;
        let prev_ok = pos == 0
            || lower
                .as_bytes()
                .get(pos - 1)
                .map(|b| b.is_ascii_whitespace())
                .unwrap_or(false);
        if !prev_ok {
            scan = pos + needle.len();
            continue;
        }
        let val_start = pos + needle.len();
        let rest = &tag[val_start..];
        if let Some(after_q) = rest.strip_prefix('"') {
            let end = after_q.find('"')?;
            return Some(after_q[..end].to_string());
        } else if let Some(after_q) = rest.strip_prefix('\'') {
            let end = after_q.find('\'')?;
            return Some(after_q[..end].to_string());
        } else {
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '>')
                .unwrap_or(rest.len());
            return Some(rest[..end].to_string());
        }
    }
    None
}

/// Parses DuckDuckGo HTML (`html.duckduckgo.com/html/`) and Lite (`lite.duckduckgo.com/lite/`) markup.
pub fn parse_ddg_html(html: &str, max_results: usize) -> Vec<SearchSource> {
    let mut titles_and_urls: Vec<(String, String)> = Vec::new();
    let mut snippets: Vec<String> = Vec::new();
    let lower = html.to_ascii_lowercase();

    // 1. Collect <a ... class="...result__a..." ...> or class="...result-link..."
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<a ") {
        let start = pos + rel;
        let Some(gt_rel) = lower[start..].find('>') else {
            break;
        };
        let open_end = start + gt_rel;
        let tag_str = &html[start..=open_end];
        let cls = extract_attr(tag_str, "class")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let is_ddg_link = cls.split_whitespace().any(|c| c == "result__a" || c == "result-link");
        if is_ddg_link {
            if let Some(close_rel) = lower[open_end + 1..].find("</a>") {
                let inner = &html[open_end + 1..open_end + 1 + close_rel];
                if let Some(href) = extract_attr(tag_str, "href") {
                    let url = unwrap_ddg_url(&href);
                    let title = strip_html_tags(inner);
                    if !url.contains("duckduckgo.com/y.js")
                        && !title.is_empty()
                        && validate_public_url(&url, false).is_ok()
                    {
                        titles_and_urls.push((title, url));
                    }
                }
                pos = open_end + 1 + close_rel + 4;
                continue;
            }
        }
        pos = open_end + 1;
    }

    // 2. Collect result__snippet / result-snippet elements
    let mut spos = 0usize;
    while spos < lower.len() {
        let next_a = lower[spos..].find("result__snippet");
        let next_b = lower[spos..].find("result-snippet");
        let next_rel = match (next_a, next_b) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        let hit = spos + next_rel;
        let Some(gt_rel) = lower[hit..].find('>') else {
            break;
        };
        let content_start = hit + gt_rel + 1;
        // Find nearest closing </a>, </td>, </div>, or </span>
        let end_rel = ["</a>", "</td>", "</div>", "</span>"]
            .iter()
            .filter_map(|t| lower[content_start..].find(t))
            .min();
        if let Some(er) = end_rel {
            let snip = strip_html_tags(&html[content_start..content_start + er]);
            snippets.push(snip);
            spos = content_start + er + 4;
        } else {
            spos = content_start;
        }
    }

    let mut out = Vec::new();
    for (idx, (title, url)) in titles_and_urls.into_iter().take(max_results).enumerate() {
        let domain = extract_domain(&url);
        let snippet = snippets.get(idx).cloned().unwrap_or_default();
        out.push(SearchSource {
            title,
            url,
            domain,
            provider: "duckduckgo".into(),
            snippet: truncate_chars(&snippet, 420),
            excerpt: String::new(),
            fetched: false,
            score: 1.0 - (idx as f64 * 0.04),
        });
    }
    out
}

/// Parses SearXNG JSON API response (`/search?q=...&format=json`).
/// Strictly filters out any private/loopback/SSRF result URLs returned by SearXNG.
pub fn parse_searxng_json(raw: &str, max_results: usize) -> Vec<SearchSource> {
    let Ok(j) = json::parse(raw) else {
        return Vec::new();
    };
    let Some(Json::Arr(items)) = j.get("results") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, it) in items.iter().enumerate() {
        if out.len() >= max_results {
            break;
        }
        let url = it.get("url").and_then(|x| x.as_str()).unwrap_or("").trim();
        let title = it.get("title").and_then(|x| x.as_str()).unwrap_or("").trim();
        if url.is_empty() || title.is_empty() || validate_public_url(url, false).is_err() {
            continue;
        }
        let content = it.get("content").and_then(|x| x.as_str()).unwrap_or("");
        let engine = it.get("engine").and_then(|x| x.as_str()).unwrap_or("");
        let provider = if engine.is_empty() {
            "searxng".to_string()
        } else {
            format!("searxng:{}", engine)
        };
        let score = it
            .get("score")
            .and_then(|x| x.as_f64())
            .map(|s| 1.05 + (s.min(5.0) * 0.03))
            .unwrap_or(1.05 - (idx as f64 * 0.04));
        out.push(SearchSource {
            title: strip_html_tags(title),
            url: url.to_string(),
            domain: extract_domain(url),
            provider,
            snippet: truncate_chars(&strip_html_tags(content), 420),
            excerpt: String::new(),
            fetched: false,
            score,
        });
    }
    out
}

/// Parses Wikipedia MediaWiki search API response (`w/api.php?action=query&list=search&format=json`).
pub fn parse_wikipedia_json(raw: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let Ok(j) = json::parse(raw) else {
        return Vec::new();
    };
    let Some(Json::Arr(items)) = j.get("query").and_then(|q| q.get("search")) else {
        return Vec::new();
    };
    let clean_lang = sanitize_lang(lang);
    let mut out = Vec::new();
    for (idx, it) in items.iter().take(max_results).enumerate() {
        let title = it.get("title").and_then(|x| x.as_str()).unwrap_or("").trim();
        if title.is_empty() {
            continue;
        }
        let snippet_raw = it.get("snippet").and_then(|x| x.as_str()).unwrap_or("");
        let slug = url_encode(&title.replace(' ', "_"));
        let url = format!("https://{}.wikipedia.org/wiki/{}", clean_lang, slug);
        out.push(SearchSource {
            title: title.to_string(),
            url,
            domain: format!("{}.wikipedia.org", clean_lang),
            provider: "wikipedia".into(),
            snippet: truncate_chars(&strip_html_tags(snippet_raw), 420),
            excerpt: String::new(),
            fetched: false,
            score: 0.92 - (idx as f64 * 0.05),
        });
    }
    out
}

/// Parses Hacker News Algolia API response (`hn.algolia.com/api/v1/search`).
pub fn parse_hn_algolia_json(raw: &str, max_results: usize) -> Vec<SearchSource> {
    let Ok(j) = json::parse(raw) else {
        return Vec::new();
    };
    let Some(Json::Arr(hits)) = j.get("hits") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, h) in hits.iter().enumerate() {
        if out.len() >= max_results {
            break;
        }
        let title = h.get("title").and_then(|x| x.as_str()).unwrap_or("").trim();
        if title.is_empty() {
            continue;
        }
        let obj_id = h.get("objectID").and_then(|x| x.as_str()).unwrap_or("").trim();
        let raw_url = h.get("url").and_then(|x| x.as_str()).unwrap_or("").trim();
        let url = if !raw_url.is_empty() && validate_public_url(raw_url, false).is_ok() {
            raw_url.to_string()
        } else if !obj_id.is_empty() {
            format!("https://news.ycombinator.com/item?id={}", url_encode(obj_id))
        } else {
            continue;
        };
        let points = h.get("points").and_then(|x| x.as_u64()).unwrap_or(0);
        let comments = h.get("num_comments").and_then(|x| x.as_u64()).unwrap_or(0);
        let story_text = h.get("story_text").and_then(|x| x.as_str()).unwrap_or("");
        let snippet = if !story_text.trim().is_empty() {
            format!(
                "HN ({} pts, {} comments) — {}",
                points,
                comments,
                strip_html_tags(story_text)
            )
        } else {
            format!("Hacker News discussion ({} points, {} comments)", points, comments)
        };
        out.push(SearchSource {
            title: title.to_string(),
            domain: extract_domain(&url),
            url,
            provider: "hackernews".into(),
            snippet: truncate_chars(&snippet, 420),
            excerpt: String::new(),
            fetched: false,
            score: 0.86 - (idx as f64 * 0.04) + ((points.min(500) as f64) / 5000.0),
        });
    }
    out
}

/// Parses arXiv Atom XML feed (`export.arxiv.org/api/query`).
pub fn parse_arxiv_atom_xml(xml: &str, max_results: usize) -> Vec<SearchSource> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while out.len() < max_results {
        let Some(rel_start) = xml[pos..].find("<entry>") else {
            break;
        };
        let start = pos + rel_start + "<entry>".len();
        let Some(rel_end) = xml[start..].find("</entry>") else {
            break;
        };
        let entry = &xml[start..start + rel_end];
        pos = start + rel_end + "</entry>".len();

        let title = extract_tag_inner(entry, "title")
            .map(|s| collapse_ws(&decode_html_entities(&s)))
            .unwrap_or_default();
        let id_url = extract_tag_inner(entry, "id")
            .map(|s| s.trim().replace("http://arxiv.org/", "https://arxiv.org/"))
            .unwrap_or_default();
        let summary = extract_tag_inner(entry, "summary")
            .map(|s| collapse_ws(&decode_html_entities(&s)))
            .unwrap_or_default();
        let published = extract_tag_inner(entry, "published")
            .map(|s| s.trim().chars().take(10).collect::<String>())
            .unwrap_or_default();

        if title.is_empty() || id_url.is_empty() || validate_public_url(&id_url, false).is_err() {
            continue;
        }
        let snippet = if published.is_empty() {
            summary.clone()
        } else {
            format!("[arXiv {}] {}", published, summary)
        };
        let idx = out.len();
        out.push(SearchSource {
            title,
            domain: extract_domain(&id_url),
            url: id_url,
            provider: "arxiv".into(),
            snippet: truncate_chars(&snippet, 420),
            excerpt: truncate_chars(&summary, MAX_PAGE_EXCERPT_CHARS),
            fetched: false,
            score: 0.88 - (idx as f64 * 0.04),
        });
    }
    out
}

/// Parses GitHub public repository search JSON (`api.github.com/search/repositories`).
pub fn parse_github_search_json(raw: &str, max_results: usize) -> Vec<SearchSource> {
    let Ok(j) = json::parse(raw) else {
        return Vec::new();
    };
    let Some(Json::Arr(items)) = j.get("items") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, it) in items.iter().take(max_results).enumerate() {
        let name = it.get("full_name").and_then(|x| x.as_str()).unwrap_or("").trim();
        let url = it.get("html_url").and_then(|x| x.as_str()).unwrap_or("").trim();
        if name.is_empty() || url.is_empty() || validate_public_url(url, false).is_err() {
            continue;
        }
        let desc = it.get("description").and_then(|x| x.as_str()).unwrap_or("").trim();
        let stars = it.get("stargazers_count").and_then(|x| x.as_u64()).unwrap_or(0);
        let lang = it.get("language").and_then(|x| x.as_str()).unwrap_or("");
        let meta = if lang.is_empty() {
            format!("★ {}", stars)
        } else {
            format!("★ {} · {}", stars, lang)
        };
        let snippet = if desc.is_empty() {
            meta
        } else {
            format!("{} — {}", meta, desc)
        };
        out.push(SearchSource {
            title: name.to_string(),
            url: url.to_string(),
            domain: "github.com".into(),
            provider: "github".into(),
            snippet: truncate_chars(&snippet, 420),
            excerpt: String::new(),
            fetched: false,
            score: 0.84 - (idx as f64 * 0.04),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Federated Multi-Provider Execution & Deep Research Orchestration
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Harness V2: Query Cleaning, Topic Gating, Lexical Reranking & Focused Excerpts
// ---------------------------------------------------------------------------

fn fold_accents(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars().flat_map(|c| c.to_lowercase()) {
        match ch {
            'à' | 'á' | 'â' | 'ä' | 'ã' | 'å' => out.push('a'),
            'ç' => out.push('c'),
            'è' | 'é' | 'ê' | 'ë' => out.push('e'),
            'ì' | 'í' | 'î' | 'ï' => out.push('i'),
            'ñ' => out.push('n'),
            'ò' | 'ó' | 'ô' | 'ö' | 'õ' => out.push('o'),
            'ù' | 'ú' | 'û' | 'ü' => out.push('u'),
            'ý' | 'ÿ' => out.push('y'),
            'œ' => out.push_str("oe"),
            'æ' => out.push_str("ae"),
            _ => out.push(ch),
        }
    }
    out
}

fn is_search_stopword(folded: &str) -> bool {
    matches!(
        folded,
        "les" | "des" | "une" | "est" | "sont" | "pour" | "avec" | "dans" | "sur" | "par"
            | "plus" | "moins" | "que" | "qui" | "quoi" | "dont" | "mais" | "donc" | "alors"
            | "aussi" | "comme" | "tout" | "tous" | "toute" | "toutes" | "cette" | "cest"
            | "quel" | "quelle" | "quels" | "quelles" | "comment" | "pourquoi" | "quand"
            | "combien" | "peux" | "peut" | "fais" | "faire" | "donne" | "moi" | "nous"
            | "vous" | "elle" | "elles" | "ils" | "leur" | "leurs" | "notre" | "votre"
            | "son" | "ses" | "aux" | "ete" | "etre" | "avoir" | "entre" | "vers" | "sans"
            | "sous" | "chez" | "the" | "and" | "for" | "with" | "from" | "that" | "this"
            | "those" | "these" | "what" | "which" | "where" | "when" | "why" | "how"
            | "does" | "did" | "are" | "was" | "were" | "been" | "have" | "has" | "had"
            | "can" | "could" | "would" | "should" | "will" | "about" | "into" | "over"
            | "after" | "before" | "between" | "more" | "most" | "some" | "such" | "than"
            | "then" | "there" | "their" | "they" | "them" | "your" | "our" | "its"
            | "give" | "tell" | "show" | "please"
    )
}

pub fn clean_search_query(raw: &str) -> String {
    let mut q = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if q.is_empty() {
        return q;
    }
    const LEAD_PHRASES: &[&str] = &[
        "bonjour ",
        "salut ",
        "hey ",
        "hello ",
        "est-ce que tu peux me dire ",
        "est ce que tu peux me dire ",
        "est-ce que tu peux ",
        "peux-tu me dire ",
        "peux tu me dire ",
        "peux-tu chercher ",
        "peux-tu ",
        "pourrais-tu ",
        "fais une recherche approfondie sur ",
        "fais une recherche web sur ",
        "fais une recherche sur ",
        "fais une deep research sur ",
        "fais-moi une recherche sur ",
        "dis-moi ",
        "donne-moi ",
        "explique-moi ",
        "trouve-moi ",
        "can you tell me ",
        "could you tell me ",
        "please search for ",
        "search for ",
        "do a deep research on ",
        "tell me about ",
        "what do you know about ",
    ];
    for _ in 0..2 {
        let low = q.to_lowercase();
        let mut changed = false;
        for p in LEAD_PHRASES {
            if low.starts_with(p) {
                let byte_cut = q
                    .char_indices()
                    .nth(p.chars().count())
                    .map(|(i, _)| i)
                    .unwrap_or(q.len());
                let rest = q[byte_cut..].trim().to_string();
                if rest.chars().count() >= 4 {
                    q = rest;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for tail in [
        " s'il te plaît",
        " s'il te plait",
        " s'il vous plaît",
        " stp",
        " svp",
        " merci",
        " please",
        " thanks",
    ] {
        let trimmed_base = q
            .trim_end_matches(|c: char| matches!(c, '?' | '!' | '.' | ' ' | ',' | ';'));
        let low = trimmed_base.to_lowercase();
        if low.ends_with(tail) {
            let keep_chars = trimmed_base.chars().count().saturating_sub(tail.chars().count());
            let cand: String = trimmed_base.chars().take(keep_chars).collect();
            let cand_t = cand.trim();
            if cand_t.chars().count() >= 4 {
                q = cand_t.to_string();
            }
        }
    }
    let clean = q.trim_matches(|c: char| matches!(c, '?' | ':' | ';' | ',' | ' '));
    if clean.chars().count() >= 3 {
        clean.to_string()
    } else {
        raw.trim().to_string()
    }
}

fn extract_weighted_terms(query: &str) -> Vec<(String, f64)> {
    let mut map: HashMap<String, f64> = HashMap::new();
    for (idx, raw) in query
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | '+')))
        .filter(|s| !s.is_empty())
        .enumerate()
    {
        let folded = fold_accents(raw)
            .trim_matches(|c: char| matches!(c, '-' | '_' | '.' | '+'))
            .to_string();
        if folded.is_empty() {
            continue;
        }
        let has_digit = folded.chars().any(|c| c.is_ascii_digit());
        let is_acronym = raw.len() >= 2
            && raw.len() <= 6
            && raw.chars().any(|c| c.is_ascii_uppercase())
            && raw == raw.to_uppercase();
        if folded.chars().count() < 3 && !has_digit && !is_acronym {
            continue;
        }
        if is_search_stopword(&folded) {
            continue;
        }
        let first_upper = raw
            .chars()
            .next()
            .map(|c| c.is_uppercase())
            .unwrap_or(false);
        let weight = if has_digit || is_acronym || (idx > 0 && first_upper) || folded.len() >= 8 {
            2.0
        } else {
            1.0
        };
        map.entry(folded)
            .and_modify(|w| {
                if weight > *w {
                    *w = weight;
                }
            })
            .or_insert(weight);
    }
    let mut out: Vec<(String, f64)> = map.into_iter().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn select_relevant_excerpts(text: &str, query: &str, max_chars: usize) -> String {
    let terms = extract_weighted_terms(query);
    if terms.is_empty() {
        return truncate_chars(text, max_chars);
    }
    let paras: Vec<&str> = text
        .split('\n')
        .map(str::trim)
        .filter(|p| {
            if p.chars().count() < 25 {
                return false;
            }
            let low = p.to_lowercase();
            !(low.contains("accept all cookies")
                || low.contains("accepter les cookies")
                || low.contains("cookie policy")
                || low.contains("politique de confidential")
                || low.contains("subscribe to our newsletter")
                || low.contains("all rights reserved"))
        })
        .collect();
    if paras.len() <= 2 {
        return truncate_chars(text, max_chars);
    }
    let mut scored: Vec<(usize, f64, &str)> = paras
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let folded = fold_accents(p);
            let mut s = if idx == 0 { 1.2 } else { 0.0 };
            for (t, w) in &terms {
                if folded.contains(t.as_str()) {
                    s += w * 2.0;
                }
            }
            let len = p.chars().count();
            if (80..=700).contains(&len) {
                s += 0.4;
            }
            (idx, s, *p)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut chosen: Vec<(usize, String)> = Vec::new();
    let mut used = 0usize;
    for (idx, _, p) in scored {
        let p_len = p.chars().count();
        let add = p_len + if chosen.is_empty() { 0 } else { 6 };
        if used + add <= max_chars {
            chosen.push((idx, p.to_string()));
            used += add;
        } else if chosen.is_empty() {
            chosen.push((idx, truncate_chars(p, max_chars)));
            break;
        }
    }
    chosen.sort_by_key(|(idx, _)| *idx);
    let mut out = String::new();
    let mut prev: Option<usize> = None;
    for (idx, p) in chosen {
        if let Some(pidx) = prev {
            if idx == pidx + 1 {
                out.push('\n');
            } else {
                out.push_str("\n[…]\n");
            }
        }
        out.push_str(&p);
        prev = Some(idx);
    }
    out
}

pub fn is_tech_or_research_query(query: &str) -> bool {
    let q = query.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "paper", "arxiv", "benchmark", "algorithm", "quantization", "llm", "transformer",
        "kernel", "simd", "neon", "avx", "vulkan", "cuda", "metal", "rust", "python",
        "typescript", "flutter", "dart", "swift", "c++", "github", "repo", "library",
        "crate", "sdk", "api", "rfc", "cve", "compiler", "neural", "moe", "ai", "gpu", "cpu",
        "attention", "kv cache", "gguf", "speculative", "diffusion", "code", "bug",
        "error", "stack", "docker", "linux", "android", "ios", "xcode", "cocoapods",
        "raspberry", "snapdragon", "arm64", "open source", "startup", "hardware",
    ];
    KEYWORDS.iter().any(|kw| q.contains(kw))
}

pub fn expand_deep_queries_for_lang(query: &str, lang: &str) -> Vec<String> {
    let base = clean_search_query(query);
    if base.is_empty() {
        return Vec::new();
    }
    if is_tech_or_research_query(&base) {
        vec![
            format!("{} architecture benchmark", base),
            format!("{} documentation comparison", base),
        ]
    } else if lang.eq_ignore_ascii_case("fr") {
        vec![
            format!("{} chiffres officiels analyse", base),
            format!("{} actualité explication", base),
        ]
    } else {
        vec![
            format!("{} official facts analysis", base),
            format!("{} latest details overview", base),
        ]
    }
}

#[allow(dead_code)]
pub fn expand_deep_queries(query: &str) -> Vec<String> {
    expand_deep_queries_for_lang(query, "en")
}

fn query_ddg(query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let encoded = url_encode(query);
    let url_html = format!("https://html.duckduckgo.com/html/?q={}", encoded);
    if let Ok(body) = fetch_url_text(&url_html, false, MAX_RESPONSE_BYTES, "text/html", lang) {
        let parsed = parse_ddg_html(&body, max_results);
        if !parsed.is_empty() {
            return parsed;
        }
    }
    let url_lite = format!("https://lite.duckduckgo.com/lite/?q={}", encoded);
    if let Ok(body) = fetch_url_text(&url_lite, false, MAX_RESPONSE_BYTES, "text/html", lang) {
        return parse_ddg_html(&body, max_results);
    }
    Vec::new()
}

fn query_searxng(base_url: &str, query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let url = format!(
        "{}/search?q={}&format=json&language={}",
        base_url.trim_end_matches('/'),
        url_encode(query),
        url_encode(lang)
    );
    match fetch_url_text(&url, true, MAX_RESPONSE_BYTES, "application/json", lang) {
        Ok(body) => parse_searxng_json(&body, max_results),
        Err(_) => Vec::new(),
    }
}

fn query_wikipedia(query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let clean_lang = sanitize_lang(lang);
    let url = format!(
        "https://{}.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&utf8=1&format=json",
        clean_lang,
        url_encode(query),
        max_results
    );
    match fetch_url_text(&url, false, MAX_RESPONSE_BYTES, "application/json", &clean_lang) {
        Ok(body) => parse_wikipedia_json(&body, &clean_lang, max_results),
        Err(_) => Vec::new(),
    }
}

fn query_hn(query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let url = format!(
        "https://hn.algolia.com/api/v1/search?query={}&tags=story&hitsPerPage={}",
        url_encode(query),
        max_results
    );
    match fetch_url_text(&url, false, MAX_RESPONSE_BYTES, "application/json", lang) {
        Ok(body) => parse_hn_algolia_json(&body, max_results),
        Err(_) => Vec::new(),
    }
}

fn query_arxiv(query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let url = format!(
        "https://export.arxiv.org/api/query?search_query=all:{}&start=0&max_results={}",
        url_encode(query),
        max_results
    );
    match fetch_url_text(&url, false, MAX_RESPONSE_BYTES, "application/atom+xml,application/xml", lang) {
        Ok(body) => parse_arxiv_atom_xml(&body, max_results),
        Err(_) => Vec::new(),
    }
}

fn query_github(query: &str, lang: &str, max_results: usize) -> Vec<SearchSource> {
    let url = format!(
        "https://api.github.com/search/repositories?q={}&per_page={}&sort=stars",
        url_encode(query),
        max_results
    );
    match fetch_url_text(&url, false, MAX_RESPONSE_BYTES, "application/vnd.github+json", lang) {
        Ok(body) => parse_github_search_json(&body, max_results),
        Err(_) => Vec::new(),
    }
}

fn run_federated_round(
    query: &str,
    lang: &str,
    searxng: Option<&str>,
    include_tech_providers: bool,
) -> (Vec<SearchSource>, Vec<String>) {
    let mut handles: Vec<(&'static str, thread::JoinHandle<Vec<SearchSource>>)> = Vec::new();

    {
        let q = query.to_string();
        let l = lang.to_string();
        handles.push(("duckduckgo", thread::spawn(move || query_ddg(&q, &l, 10))));
    }
    if let Some(sx) = searxng {
        let sx_s = sx.to_string();
        let q = query.to_string();
        let l = lang.to_string();
        handles.push(("searxng", thread::spawn(move || query_searxng(&sx_s, &q, &l, 8))));
    }
    {
        let q = query.to_string();
        let l = lang.to_string();
        handles.push(("wikipedia", thread::spawn(move || query_wikipedia(&q, &l, 4))));
    }
    if include_tech_providers {
        {
            let q = query.to_string();
            let l = lang.to_string();
            handles.push(("hackernews", thread::spawn(move || query_hn(&q, &l, 5))));
        }
        {
            let q = query.to_string();
            let l = lang.to_string();
            handles.push(("arxiv", thread::spawn(move || query_arxiv(&q, &l, 4))));
        }
        {
            let q = query.to_string();
            let l = lang.to_string();
            handles.push(("github", thread::spawn(move || query_github(&q, &l, 4))));
        }
    }

    let mut all = Vec::new();
    let mut used = Vec::new();
    for (name, h) in handles {
        if let Ok(items) = h.join() {
            if !items.is_empty() {
                used.push(name.to_string());
                all.extend(items);
            }
        }
    }
    (all, used)
}

fn score_source_relevance(src: &SearchSource, terms: &[(String, f64)], clean_q_fold: &str) -> (f64, usize) {
    if terms.is_empty() {
        return (src.score, 0);
    }
    let title_f = fold_accents(&src.title);
    let snip_f = fold_accents(&src.snippet);
    let url_f = fold_accents(&format!("{} {}", src.domain, src.url));
    let mut lex = 0.0f64;
    let mut matched = 0usize;
    let mut tot_w = 0.0f64;
    let mut hit_w = 0.0f64;
    for (t, w) in terms {
        tot_w += *w;
        let in_t = title_f.contains(t.as_str());
        let in_u = url_f.contains(t.as_str());
        let in_s = snip_f.contains(t.as_str());
        if in_t || in_u || in_s {
            matched += 1;
            hit_w += *w;
            if in_t {
                lex += 3.0 * *w;
            }
            if in_u {
                lex += 1.5 * *w;
            }
            if in_s {
                lex += 1.0 * *w;
            }
        }
    }
    if tot_w > 0.0 {
        lex += 4.0 * (hit_w / tot_w);
    }
    if clean_q_fold.len() >= 6 && (title_f.contains(clean_q_fold) || snip_f.contains(clean_q_fold)) {
        lex += 3.5;
    }
    let dom_low = src.domain.to_ascii_lowercase();
    let is_low_sig = matches!(
        dom_low.as_str(),
        "pinterest.com" | "pinterest.fr" | "quora.com" | "fr.quora.com"
            | "facebook.com" | "instagram.com" | "tiktok.com"
    );
    if is_low_sig && !clean_q_fold.contains(dom_low.split('.').next().unwrap_or("")) {
        lex -= 3.0;
    }
    (src.score + lex, matched)
}

fn merge_and_rank_sources(candidates: Vec<SearchSource>, limit: usize, query: &str) -> Vec<SearchSource> {
    let mut by_canon: HashMap<String, SearchSource> = HashMap::new();
    for src in candidates {
        if validate_public_url(&src.url, false).is_err() {
            continue;
        }
        let key = canonicalize_url(&src.url);
        if key.is_empty() {
            continue;
        }
        if let Some(existing) = by_canon.get_mut(&key) {
            // Boost cross-engine corroborated sources
            existing.score += 1.6;
            if existing.snippet.len() < src.snippet.len() {
                existing.snippet = src.snippet;
            }
            if existing.excerpt.is_empty() && !src.excerpt.is_empty() {
                existing.excerpt = src.excerpt;
            }
        } else {
            by_canon.insert(key, src);
        }
    }

    let terms = extract_weighted_terms(query);
    let clean_q_fold = fold_accents(&clean_search_query(query));
    let scored_list: Vec<(SearchSource, usize)> = by_canon
        .into_values()
        .map(|mut s| {
            let (total, matched) = score_source_relevance(&s, &terms, &clean_q_fold);
            s.score = total;
            (s, matched)
        })
        .collect();

    // Hard off-topic filter when we have at least 3 genuinely matching sources.
    let rel_count = scored_list.iter().filter(|(_, m)| *m > 0).count();
    let min_drop = limit.min(3);
    let mut list: Vec<SearchSource> = if !terms.is_empty() && rel_count >= min_drop {
        scored_list
            .into_iter()
            .filter(|(_, m)| *m > 0)
            .map(|(s, _)| s)
            .collect()
    } else {
        scored_list.into_iter().map(|(s, _)| s).collect()
    };

    list.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.url.cmp(&b.url))
    });

    // Ensure domain diversity: avoid returning 8 links from the exact same host unless needed
    let mut selected = Vec::new();
    let mut deferred = Vec::new();
    let mut domain_counts: HashMap<String, usize> = HashMap::new();
    for item in list {
        let cnt = domain_counts.entry(item.domain.clone()).or_insert(0);
        if *cnt < 2 {
            *cnt += 1;
            selected.push(item);
            if selected.len() >= limit {
                break;
            }
        } else {
            deferred.push(item);
        }
    }
    for item in deferred {
        if selected.len() >= limit {
            break;
        }
        selected.push(item);
    }
    selected
}

fn should_skip_page_fetch(url: &str) -> bool {
    let low = url.to_ascii_lowercase();
    low.ends_with(".pdf")
        || low.ends_with(".png")
        || low.ends_with(".jpg")
        || low.ends_with(".jpeg")
        || low.ends_with(".gif")
        || low.ends_with(".zip")
        || low.ends_with(".tar.gz")
        || low.ends_with(".mp4")
        || low.ends_with(".mp3")
}

fn extract_html_title(html: &str) -> Option<String> {
    let inner = extract_tag_inner(html, "title")?;
    let clean = collapse_ws(&decode_html_entities(&strip_html_tags(&inner)));
    if clean.is_empty() {
        None
    } else {
        Some(truncate_chars(&clean, 180))
    }
}

/// Wires explicitly requested public `fetch_urls` into `ranked` and `fetch_targets`
/// (deduplicating against already-ranked search results), then fills remaining slots
/// up to `extract_n` from the top ranked search results.
fn plan_fetch_targets(
    ranked: &mut Vec<SearchSource>,
    explicit_urls: &[String],
    extract_n: usize,
) -> (Vec<(usize, String)>, bool) {
    let mut fetch_targets: Vec<(usize, String)> = Vec::new();
    let mut queued_indices: HashSet<usize> = HashSet::new();
    let mut added_direct = false;

    for raw_u in explicit_urls {
        let canon = canonicalize_url(raw_u);
        let existing_idx = ranked
            .iter()
            .position(|s| !canon.is_empty() && canonicalize_url(&s.url) == canon);
        let idx = if let Some(i) = existing_idx {
            i
        } else {
            let domain = extract_domain(raw_u);
            let fallback_title = if domain.is_empty() {
                raw_u.clone()
            } else {
                domain.clone()
            };
            ranked.push(SearchSource {
                title: fallback_title,
                url: raw_u.clone(),
                domain,
                provider: "direct".into(),
                snippet: String::new(),
                excerpt: String::new(),
                fetched: false,
                score: 100.0,
            });
            added_direct = true;
            ranked.len() - 1
        };
        if queued_indices.insert(idx) && !should_skip_page_fetch(&ranked[idx].url) {
            fetch_targets.push((idx, ranked[idx].url.clone()));
        }
    }

    let mut auto_added = 0usize;
    for (idx, src) in ranked.iter().enumerate() {
        if auto_added >= extract_n {
            break;
        }
        if queued_indices.contains(&idx) {
            continue;
        }
        if src.excerpt.is_empty() && !should_skip_page_fetch(&src.url) {
            queued_indices.insert(idx);
            fetch_targets.push((idx, src.url.clone()));
            auto_added += 1;
        }
    }

    (fetch_targets, added_direct)
}

/// Runs federated Agentic Web Search (`quick`: up to 8 sources, top 3 full page extracts)
/// or Deep Research (`deep`: 2-round query expansion, 12–16 sources, top 5 full page extracts).
pub fn execute_search(req: &SearchRequest) -> Result<SearchResponse, (u16, String)> {
    let t0 = Instant::now();
    let query = req.query.trim();
    if query.len() > 512 {
        return Err((400, "Search query exceeds 512 characters".into()));
    }

    // Validate optional explicit SearXNG URL up front (allowing loopback/LAN, blocking metadata/non-http)
    let validated_searxng = match req.searxng_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw_sx) => Some(validate_searxng_url(raw_sx).map_err(|e| (400u16, e))?),
        None => None,
    };

    // Validate & deduplicate explicit fetch_urls up front against strict public SSRF policy
    let mut explicit_urls: Vec<String> = Vec::new();
    let mut seen_explicit: HashSet<String> = HashSet::new();
    for raw_u in &req.fetch_urls {
        let u = raw_u.trim();
        if !u.is_empty() {
            validate_public_url(u, false).map_err(|e| (400u16, e))?;
            let canon = canonicalize_url(u);
            let key = if canon.is_empty() { u.to_string() } else { canon };
            if seen_explicit.insert(key) && explicit_urls.len() < MAX_SEARCH_LIMIT {
                explicit_urls.push(u.to_string());
            }
        }
    }

    if query.is_empty() && explicit_urls.is_empty() {
        return Err((400, "Search query must not be empty".into()));
    }

    let is_deep = req.mode.eq_ignore_ascii_case("deep");
    let mode_norm = if is_deep { "deep" } else { "quick" }.to_string();
    let default_lim = if is_deep {
        DEFAULT_DEEP_LIMIT
    } else {
        DEFAULT_QUICK_LIMIT
    };
    let limit = if req.limit == 0 {
        default_lim
    } else {
        req.limit.clamp(1, MAX_SEARCH_LIMIT)
    };
    let lang = sanitize_lang(&req.lang);
    let cleaned_query = clean_search_query(query);
    let effective_query = if cleaned_query.is_empty() {
        query.to_string()
    } else {
        cleaned_query
    };

    let mut providers_set: HashSet<String> = HashSet::new();
    let mut expanded_queries = Vec::new();
    let mut ranked: Vec<SearchSource> = if !query.is_empty() {
        // Strict topic gating: never spam non-tech Deep Research with HN/GitHub/arXiv!
        let tech = is_tech_or_research_query(&effective_query);
        let (mut all_candidates, providers_r1) =
            run_federated_round(&effective_query, &lang, validated_searxng.as_deref(), tech);
        for p in providers_r1 {
            providers_set.insert(p);
        }

        // Deep Research Round 2: run 2 language-matched expanded sub-queries in parallel
        if is_deep {
            let sub_qs: Vec<String> = if !req.sub_queries.is_empty() {
                req.sub_queries
                    .iter()
                    .map(|s| clean_search_query(s))
                    .filter(|s| !s.is_empty() && s.len() <= 256)
                    .take(2)
                    .collect()
            } else {
                expand_deep_queries_for_lang(&effective_query, &lang)
            };
            expanded_queries = sub_qs.clone();
            let mut round2_handles = Vec::new();
            for sq in sub_qs {
                let l = lang.clone();
                let sx = validated_searxng.clone();
                let sq_tech = tech || is_tech_or_research_query(&sq);
                round2_handles.push(thread::spawn(move || {
                    run_federated_round(&sq, &l, sx.as_deref(), sq_tech)
                }));
            }
            for h in round2_handles {
                if let Ok((srcs, provs)) = h.join() {
                    for p in provs {
                        providers_set.insert(p);
                    }
                    all_candidates.extend(srcs);
                }
            }
        }

        merge_and_rank_sources(all_candidates, limit, &effective_query)
    } else {
        Vec::new()
    };

    // Parallel query-focused Readability extraction on explicit fetch_urls + top 3 (quick) or top 5 (deep) URLs
    let extract_n = if is_deep {
        DEEP_EXTRACT_TOP_N
    } else {
        QUICK_EXTRACT_TOP_N
    };
    let (fetch_targets, added_direct) =
        plan_fetch_targets(&mut ranked, &explicit_urls, extract_n);
    if added_direct {
        providers_set.insert("direct".into());
    }

    let mut page_handles = Vec::new();
    for (idx, url) in fetch_targets {
        let l = lang.clone();
        let eq = effective_query.clone();
        page_handles.push((
            idx,
            thread::spawn(move || {
                fetch_url_text(
                    &url,
                    false,
                    MAX_RESPONSE_BYTES,
                    "text/html,application/xhtml+xml,text/plain;q=0.8",
                    &l,
                )
                .map(|html| {
                    let title = extract_html_title(&html);
                    let excerpt =
                        extract_readable_text_for_query(&html, MAX_PAGE_EXCERPT_CHARS, &eq);
                    (title, excerpt)
                })
            }),
        ));
    }
    for (idx, h) in page_handles {
        if let Ok(Ok((title_opt, excerpt))) = h.join() {
            if let Some(t) = title_opt {
                if ranked[idx].provider == "direct" || ranked[idx].title.is_empty() {
                    ranked[idx].title = t;
                }
            }
            if !excerpt.is_empty() {
                if ranked[idx].snippet.is_empty() {
                    ranked[idx].snippet = truncate_chars(&excerpt, 240);
                }
                ranked[idx].excerpt = excerpt;
                ranked[idx].fetched = true;
            }
        }
    }

    let mut providers_used: Vec<String> = providers_set.into_iter().collect();
    providers_used.sort();

    Ok(SearchResponse {
        query: query.to_string(),
        mode: mode_norm,
        expanded_queries,
        providers_used,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        sources: ranked,
    })
}

/// Parses JSON request payload for `POST /api/web-search`.
pub fn parse_search_request(body: &[u8], default_searxng: &str) -> Result<SearchRequest, String> {
    let raw = String::from_utf8_lossy(body);
    let j = json::parse(&raw)?;
    let query = j
        .get("query")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let mode = j
        .get("mode")
        .and_then(|x| x.as_str())
        .unwrap_or("quick")
        .trim()
        .to_ascii_lowercase();
    let limit = j
        .get("limit")
        .and_then(|x| x.as_u64())
        .map(|n| n as usize)
        .unwrap_or(0);
    let searxng_url = match j.get("searxng_url").and_then(|x| x.as_str()) {
        Some(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(_) => None,
        None if !default_searxng.trim().is_empty() => Some(default_searxng.trim().to_string()),
        None => None,
    };
    let lang = j
        .get("lang")
        .and_then(|x| x.as_str())
        .map(sanitize_lang)
        .unwrap_or_else(|| "en".to_string());
    let mut sub_queries = Vec::new();
    if let Some(Json::Arr(arr)) = j.get("sub_queries") {
        for it in arr {
            if let Some(s) = it.as_str() {
                if !s.trim().is_empty() {
                    sub_queries.push(s.trim().to_string());
                }
            }
        }
    }
    let mut fetch_urls = Vec::new();
    if let Some(Json::Arr(arr)) = j.get("fetch_urls") {
        for it in arr {
            if let Some(s) = it.as_str() {
                if !s.trim().is_empty() {
                    fetch_urls.push(s.trim().to_string());
                }
            }
        }
    }
    if let Some(single_u) = j.get("url").and_then(|x| x.as_str()) {
        if !single_u.trim().is_empty() {
            fetch_urls.push(single_u.trim().to_string());
        }
    }
    Ok(SearchRequest {
        query,
        mode,
        limit,
        searxng_url,
        lang,
        sub_queries,
        fetch_urls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guard_blocks_private_loopback_metadata_and_obfuscated_urls() {
        let blocked = [
            "http://127.0.0.1/admin",
            "http://127.0.0.2:8080/api/status",
            "http://10.0.0.1/internal",
            "http://10.255.255.254/",
            "http://169.254.169.254/latest/meta-data/",
            "http://172.16.0.1/",
            "http://172.31.255.1/",
            "http://192.168.1.1/router",
            "http://100.64.0.1/cgnat",
            "http://0.0.0.0/",
            "http://[::1]:4173/api/status",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://[fc00::1]/",
            "http://[fe80::1]/",
            "http://localhost:4173/api/exec",
            "http://sub.localhost/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://printer.local/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://127.1/",
            "file:///etc/passwd",
            "gopher://127.0.0.1:6379/_INFO",
            "ftp://example.com/file",
            "javascript:alert(1)",
            "https://user:pass@example.com/",
        ];
        for url in blocked {
            assert!(
                validate_public_url(url, false).is_err(),
                "SSRF guard MUST block '{}'",
                url
            );
        }

        // Public URLs must pass lexical/IP validation
        for ok in [
            "https://en.wikipedia.org/wiki/Rust_(programming_language)",
            "https://github.com/RubenTorney/tarkh",
            "https://1.1.1.1/dns-query",
            "https://[2606:4700:4700::1111]/",
        ] {
            assert!(
                validate_public_url(ok, false).is_ok(),
                "Public URL '{}' should be allowed",
                ok
            );
        }

        // Explicit searxng_url allows loopback/LAN but STILL blocks metadata & non-http(s)
        assert!(validate_searxng_url("http://127.0.0.1:8888").is_ok());
        assert!(validate_searxng_url("http://192.168.1.42:8080/").is_ok());
        assert!(validate_searxng_url("https://search.example.org").is_ok());
        assert!(validate_searxng_url("http://169.254.169.254/latest").is_err());
        assert!(validate_searxng_url("file:///etc/passwd").is_err());
        assert!(validate_searxng_url("http://metadata.google.internal").is_err());
    }

    #[test]
    fn vpn_fake_ip_allowed_for_domain_dns_but_blocked_as_literal() {
        // Raw IP literals in Fake-IP pools MUST remain blocked.
        for raw_lit in [
            "https://198.18.0.1/model.tarkh",
            "https://198.19.255.254/model.tarkh",
            "https://[fc00::1]/model.tarkh",
            "https://[fdfe:dcba:9876::1]/model.tarkh",
        ] {
            assert!(
                validate_public_url(raw_lit, false).is_err(),
                "Literal Fake-IP URL '{}' MUST remain blocked",
                raw_lit
            );
        }

        // Standard Clash / Sing-box / Mihomo Fake-IPs MUST be recognized for domain DNS results.
        for fake in [
            "198.18.0.42",
            "198.19.255.254",
            "fc00::42",
            "fc00:3fff::1",
            "fdfe:dcba:9876::42",
            "::ffff:198.18.0.42",
            "64:ff9b::198.18.0.42",
        ] {
            let ip: IpAddr = fake.parse().unwrap();
            assert!(is_vpn_fake_ip(ip), "Expected Fake-IP match for {}", fake);
            assert!(
                is_allowed_resolved_domain_ip(ip),
                "Expected domain DNS Fake-IP {} to be allowed",
                fake
            );
        }

        // Real private/LAN/loopback/metadata IPs MUST remain rejected.
        for private in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "fe80::1",
            "fc00:4000::1",
            "fd12:3456::1",
        ] {
            let ip: IpAddr = private.parse().unwrap();
            assert!(!is_vpn_fake_ip(ip), "Did not expect Fake-IP match for {}", private);
            assert!(
                !is_allowed_resolved_domain_ip(ip),
                "Expected private/loopback IP {} to stay blocked",
                private
            );
        }
    }

    #[test]
    fn parses_ddg_html_unwraps_uddg_and_filters_ssrf_and_ads() {
        let html = r#"
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgithub.com%2FRubenTorney%2Ftarkh&amp;rut=abc">Tarkh &amp; Mobile LLM</a>
          <a class="result__snippet">Run <b>35B</b> models offline on phones &amp; Raspberry Pi 5.</a>
        </div>
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=http%3A%2F%2F127.0.0.1%3A4173%2Fapi%2Fstatus">Evil SSRF Localhost</a>
          <a class="result__snippet">Should be dropped!</a>
        </div>
        <div class="result">
          <a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=spam">Sponsored Ad</a>
          <a class="result__snippet">Ad snippet</a>
        </div>
        <div class="result">
          <a class="result__a" href="https://arxiv.org/abs/2501.00001">Vector Quantization Paper</a>
          <div class="result__snippet">Sub-4-bit quantization with 0-ULP kernels.</div>
        </div>
        "#;
        let res = parse_ddg_html(html, 10);
        assert_eq!(res.len(), 2, "expected 2 safe DDG results, got {:?}", res);
        assert_eq!(res[0].title, "Tarkh & Mobile LLM");
        assert_eq!(res[0].url, "https://github.com/RubenTorney/tarkh");
        assert_eq!(res[0].domain, "github.com");
        assert!(res[0].snippet.contains("35B"));
        assert_eq!(res[1].url, "https://arxiv.org/abs/2501.00001");
    }

    #[test]
    fn parses_wikipedia_hn_searxng_arxiv_and_github_payloads() {
        let wiki_raw = r#"{"query":{"search":[{"title":"Quantization (signal processing)","snippet":"In <span class=\"searchmatch\">quantization</span>, continuous values map to discrete sets."}]}}"#;
        let wiki = parse_wikipedia_json(wiki_raw, "en", 4);
        assert_eq!(wiki.len(), 1);
        assert_eq!(
            wiki[0].url,
            "https://en.wikipedia.org/wiki/Quantization_%28signal_processing%29"
        );
        assert!(wiki[0].snippet.contains("quantization"));
        assert!(!wiki[0].snippet.contains("<span"));

        let hn_raw = r#"{"hits":[{"title":"Running 35B MoE on Raspberry Pi 5","url":"https://example.org/pi5-moe","objectID":"424242","points":312,"num_comments":89},{"title":"Ask HN: Local LLM","url":null,"objectID":"999001","points":45,"num_comments":12,"story_text":"<p>What works offline?</p>"}]}"#;
        let hn = parse_hn_algolia_json(hn_raw, 5);
        assert_eq!(hn.len(), 2);
        assert_eq!(hn[0].url, "https://example.org/pi5-moe");
        assert!(hn[0].snippet.contains("312"));
        assert_eq!(hn[1].url, "https://news.ycombinator.com/item?id=999001");
        assert!(hn[1].snippet.contains("What works offline?"));

        let sx_raw = r#"{"results":[{"title":"Safe Result","url":"https://docs.rs/std","content":"Rust standard library docs","engine":"brave","score":2.0},{"title":"SSRF Attempt","url":"http://192.168.1.1/admin","content":"blocked","engine":"local"}]}"#;
        let sx = parse_searxng_json(sx_raw, 8);
        assert_eq!(sx.len(), 1);
        assert_eq!(sx[0].url, "https://docs.rs/std");
        assert_eq!(sx[0].provider, "searxng:brave");

        let arxiv_xml = r#"<feed><entry><id>http://arxiv.org/abs/2601.12345v1</id><published>2026-01-15T00:00:00Z</published><title>Fast Mobile MoE Inference</title><summary>We present zero-overhead LUT kernels.</summary></entry></feed>"#;
        let ax = parse_arxiv_atom_xml(arxiv_xml, 4);
        assert_eq!(ax.len(), 1);
        assert_eq!(ax[0].url, "https://arxiv.org/abs/2601.12345v1");
        assert!(ax[0].snippet.contains("2026-01-15"));

        let gh_raw = r#"{"items":[{"full_name":"RubenTorney/tarkh","html_url":"https://github.com/RubenTorney/tarkh","description":"Offline mobile AI engine","stargazers_count":500,"language":"C++"}]}"#;
        let gh = parse_github_search_json(gh_raw, 4);
        assert_eq!(gh.len(), 1);
        assert_eq!(gh[0].title, "RubenTorney/tarkh");
        assert!(gh[0].snippet.contains("★ 500"));
    }

    #[test]
    fn readability_extractor_strips_scripts_styles_nav_and_caps_2200_chars() {
        let long_body = "Tarkh runs quantized MoE models cleanly on consumer devices. ".repeat(60);
        let html = format!(
            r#"<!doctype html><html><head><style>.x{{color:red}}</style><script>alert("xss")</script></head>
            <body><nav>Home | Pricing | Login</nav><header>Site Banner</header>
            <main><article><h1>Tarkh Architecture</h1><p>{}</p></article></main>
            <footer>Copyright footer</footer></body></html>"#,
            long_body
        );
        let txt = extract_readable_text(&html, MAX_PAGE_EXCERPT_CHARS);
        assert!(txt.contains("Tarkh Architecture"));
        assert!(txt.contains("quantized MoE models"));
        assert!(!txt.contains("alert(\"xss\")"));
        assert!(!txt.contains("color:red"));
        assert!(!txt.contains("Pricing | Login"));
        assert!(!txt.contains("Copyright footer"));
        assert!(txt.chars().count() <= MAX_PAGE_EXCERPT_CHARS + 2);
    }

    #[test]
    fn harness_v2_cleans_conversational_queries_and_generates_french_expansions() {
        let cleaned = clean_search_query("Est-ce que tu peux me dire le prix du Samsung S24 Ultra stp ?");
        assert!(!cleaned.to_lowercase().contains("est-ce que"));
        assert!(!cleaned.to_lowercase().contains("stp"));
        assert!(cleaned.contains("Samsung S24 Ultra"));

        let expanded = expand_deep_queries_for_lang("Blanquette de veau traditionnelle", "fr");
        assert!(expanded.len() >= 2);
        assert!(expanded.iter().any(|q| q.contains("analyse")));
    }

    #[test]
    fn harness_v2_ranks_relevant_sources_first_and_filters_offtopic_noise() {
        let noise = SearchSource {
            title: "Random Crypto Promo".into(),
            url: "https://spam.example/promo".into(),
            domain: "spam.example".into(),
            snippet: "Instant rewards and coins.".into(),
            provider: "ddg".into(),
            excerpt: String::new(),
            fetched: false,
            score: 1.0,
        };
        let match1 = SearchSource {
            title: "Blanquette de veau traditionnelle recette".into(),
            url: "https://cuisine.example/blanquette".into(),
            domain: "cuisine.example".into(),
            snippet: "Recette traditionnelle de blanquette de veau mijotée.".into(),
            provider: "ddg".into(),
            excerpt: String::new(),
            fetched: false,
            score: 1.0,
        };
        let match2 = SearchSource {
            title: "Blanquette de veau — Wikipedia".into(),
            url: "https://fr.wikipedia.org/wiki/Blanquette_de_veau".into(),
            domain: "fr.wikipedia.org".into(),
            snippet: "Plat traditionnel français à base de veau et sauce blanche.".into(),
            provider: "wikipedia".into(),
            excerpt: String::new(),
            fetched: false,
            score: 1.0,
        };
        let match3 = SearchSource {
            title: "Conseils cuisson blanquette de veau".into(),
            url: "https://recettes.example/cuisson".into(),
            domain: "recettes.example".into(),
            snippet: "Temps de cuisson et ingrédients pour la blanquette de veau.".into(),
            provider: "bing".into(),
            excerpt: String::new(),
            fetched: false,
            score: 1.0,
        };
        let ranked = merge_and_rank_sources(
            vec![noise, match1, match2, match3],
            8,
            "recette blanquette de veau traditionnelle",
        );
        assert!(ranked.iter().all(|s| s.domain != "spam.example"));
        assert!(ranked[0].title.to_lowercase().contains("blanquette"));
    }

    #[test]
    fn harness_v2_extracts_query_matching_paragraph_and_skips_cookie_banner() {
        let mut html = String::from("<html><body><p>We use cookies and privacy policy. Accept all cookies now.</p>");
        for i in 0..14 {
            html.push_str(&format!(
                "<p>Generic editorial paragraph number {} discussing unrelated archive navigation and layout.</p>",
                i
            ));
        }
        html.push_str("<p>The Snapdragon 8 Gen 3 pairs an Adreno 750 GPU with 76.8 GB/s LPDDR5X memory.</p></body></html>");
        let excerpt = extract_readable_text_for_query(&html, 420, "Snapdragon 8 Gen 3 Adreno 750 LPDDR5X");
        assert!(excerpt.contains("Adreno 750"));
        assert!(excerpt.contains("76.8 GB/s"));
        assert!(!excerpt.to_lowercase().contains("accept all cookies"));
    }

    #[test]
    fn plan_fetch_targets_wires_explicit_fetch_urls_and_deduplicates() {
        let parsed = parse_search_request(
            br#"{"query":"tarkh","fetch_urls":["https://example.org/a","https://example.org/b"],"url":"https://example.org/c"}"#,
            "",
        )
        .unwrap();
        assert_eq!(
            parsed.fetch_urls,
            vec![
                "https://example.org/a".to_string(),
                "https://example.org/b".to_string(),
                "https://example.org/c".to_string(),
            ]
        );

        let mut ranked = vec![
            SearchSource {
                title: "Result 1".into(),
                url: "https://one.example/page".into(),
                domain: "one.example".into(),
                provider: "ddg".into(),
                snippet: "s1".into(),
                excerpt: String::new(),
                fetched: false,
                score: 10.0,
            },
            SearchSource {
                title: "Result 2".into(),
                url: "https://two.example/page".into(),
                domain: "two.example".into(),
                provider: "ddg".into(),
                snippet: "s2".into(),
                excerpt: String::new(),
                fetched: false,
                score: 9.0,
            },
            SearchSource {
                title: "Result 3".into(),
                url: "https://example.org/b".into(),
                domain: "example.org".into(),
                provider: "wikipedia".into(),
                snippet: "existing".into(),
                excerpt: String::new(),
                fetched: false,
                score: 1.0,
            },
        ];

        // Even with extract_n=1, explicit fetch_urls MUST be wired into fetch_targets and deduplicated!
        let explicit = vec![
            "https://example.org/b/".to_string(), // matches ranked[2] after canonicalization
            "https://docs.rs/std/".to_string(),   // new direct source
            "https://example.org/doc.pdf".to_string(), // skipped for HTML fetch
        ];
        let (targets, added_direct) = plan_fetch_targets(&mut ranked, &explicit, 1);
        assert!(added_direct);
        assert_eq!(ranked.len(), 5, "should append 2 missing explicit URLs without duplicating ranked[2]");
        assert_eq!(ranked[3].provider, "direct");
        assert_eq!(ranked[3].url, "https://docs.rs/std/");

        let target_urls: Vec<&str> = targets.iter().map(|(_, u)| u.as_str()).collect();
        assert!(target_urls.contains(&"https://example.org/b"), "existing ranked explicit URL must be queued");
        assert!(target_urls.contains(&"https://docs.rs/std/"), "new explicit URL must be queued");
        assert!(target_urls.contains(&"https://one.example/page"), "top ranked auto result still queued");
        assert!(!target_urls.iter().any(|u| u.ends_with(".pdf")), "binary PDF must not be fetched as HTML");

        assert_eq!(
            extract_html_title("<html><head><title>  Tarkh &amp; Mobile AI  </title></head></html>"),
            Some("Tarkh & Mobile AI".to_string())
        );
    }
}
