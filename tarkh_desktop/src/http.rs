//! Minimal zero-dependency HTTP/1.1 parser, response writer, and streaming SSE reverse proxy.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
fn abort_tcp_rst(stream: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    #[repr(C)]
    struct Linger {
        l_onoff: i32,
        l_linger: i32,
    }
    extern "C" {
        fn setsockopt(
            socket: i32,
            level: i32,
            name: i32,
            value: *const Linger,
            option_len: u32,
        ) -> i32;
    }
    #[cfg(target_os = "macos")]
    const SOL_SOCKET: i32 = 0xffff;
    #[cfg(not(target_os = "macos"))]
    const SOL_SOCKET: i32 = 1;
    #[cfg(target_os = "macos")]
    const SO_LINGER: i32 = 0x0080;
    #[cfg(not(target_os = "macos"))]
    const SO_LINGER: i32 = 13;

    let l = Linger {
        l_onoff: 1,
        l_linger: 0,
    };
    unsafe {
        let _ = setsockopt(
            stream.as_raw_fd(),
            SOL_SOCKET,
            SO_LINGER,
            &l as *const Linger,
            std::mem::size_of::<Linger>() as u32,
        );
    }
    let _ = stream.shutdown(Shutdown::Both);
}

#[cfg(not(unix))]
fn abort_tcp_rst(stream: &TcpStream) {
    let _ = stream.shutdown(Shutdown::Both);
}

pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
pub const DEFAULT_PROBE_READ_TIMEOUT: Duration = Duration::from_secs(8);
pub const DEFAULT_STREAM_READ_TIMEOUT: Duration = Duration::from_secs(600);
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

pub const MAIN_PAGE_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' http://127.0.0.1:* ws://127.0.0.1:*; frame-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'self'; form-action 'self'";

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub raw_target: String,
    pub query: HashMap<String, String>,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

pub fn url_decode(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if b[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn read_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    let n = reader.read_line(&mut first)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = first.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "malformed HTTP request line"));
    }
    let method = parts[0].to_string();
    let raw_target = parts[1].to_string();
    let (path_raw, q_raw) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target.as_str(), None),
    };
    let path = url_decode(path_raw);
    let mut query = HashMap::new();
    if let Some(q) = q_raw {
        for pair in q.split('&') {
            if pair.is_empty() {
                continue;
            }
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(url_decode(k), url_decode(v));
            } else {
                query.insert(url_decode(pair), String::new());
            }
        }
    }

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let r = reader.read_line(&mut line)?;
        if r == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    // Honor HTTP/1.1 Expect: 100-continue before reading request body (curl / OpenAI SDK / Go clients).
    if headers
        .get("expect")
        .map(|v| v.to_ascii_lowercase().contains("100-continue"))
        .unwrap_or(false)
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    const MAX_BODY: usize = 32 * 1024 * 1024;
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            let r = reader.read_line(&mut sz_line)?;
            if r == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated chunked body"));
            }
            let hex_part = sz_line.split(';').next().unwrap_or("").trim();
            let chunk_sz = usize::from_str_radix(hex_part, 16).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid chunked size header")
            })?;
            if chunk_sz == 0 {
                // Consume optional trailing headers until blank line
                loop {
                    let mut tr = String::new();
                    let tr_r = reader.read_line(&mut tr)?;
                    if tr_r == 0 || tr == "\r\n" || tr == "\n" {
                        break;
                    }
                }
                break;
            }
            if body.len().saturating_add(chunk_sz) > MAX_BODY {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "chunked body exceeds 32 MiB limit"));
            }
            let start = body.len();
            body.resize(start + chunk_sz, 0);
            reader.read_exact(&mut body[start..])?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf)?;
        }
    } else {
        let content_len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
            .min(MAX_BODY);
        if content_len > 0 {
            body.resize(content_len, 0);
            reader.read_exact(&mut body)?;
        }
    }

    Ok(Some(HttpRequest { method, path, raw_target, query, headers, body }))
}

pub fn write_response(stream: &mut TcpStream, status: u16, reason: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    write_response_ext(stream, status, reason, content_type, body, false, None)
}

pub fn write_preflight_same_origin(stream: &mut TcpStream, origin: &str) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: {}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-Tarkh-Session, X-Tarkh-Token\r\nAccess-Control-Allow-Methods: GET, POST, PUT, DELETE, HEAD, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        origin
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub fn write_response_ext(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
    cache_control: Option<&str>,
) -> io::Result<()> {
    write_response_with_headers(stream, status, reason, content_type, body, head_only, cache_control, &[])
}

pub fn write_response_with_headers(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
    cache_control: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n",
        status, reason, content_type, body.len()
    );
    if let Some(cc) = cache_control {
        head.push_str(&format!("Cache-Control: {}\r\n", cc));
    }
    for (k, v) in extra_headers {
        head.push_str(&format!("{}: {}\r\n", k, v));
    }
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    if !head_only && !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}

pub fn write_json(stream: &mut TcpStream, status: u16, json: &str) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write_response(stream, status, reason, "application/json; charset=utf-8", json.as_bytes())
}

#[derive(Debug, Clone)]
pub struct ParsedUrl {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

pub fn parse_http_url(raw: &str) -> Result<ParsedUrl, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// local/LAN backends supported directly (got '{}')", raw))?;
    let (hostport, base_path) = match rest.split_once('/') {
        Some((hp, p)) => (hp, format!("/{}", p.trim_matches('/'))),
        None => (rest, String::new()),
    };
    let (host, port) = if hostport.starts_with('[') {
        if let Some((h, after)) = hostport.split_once(']') {
            let bracketed = format!("{}]", h);
            if let Some(p_str) = after.strip_prefix(':') {
                (bracketed, p_str.parse::<u16>().map_err(|_| "invalid port")?)
            } else if after.is_empty() {
                (bracketed, 80)
            } else {
                return Err("invalid IPv6 host:port".into());
            }
        } else {
            return Err("unclosed IPv6 host bracket".into());
        }
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| "invalid port")?),
            None => (hostport.to_string(), 80),
        }
    };
    if host.is_empty() {
        return Err("empty host".into());
    }
    let base_path = base_path.strip_suffix("/v1").unwrap_or(&base_path).to_string();
    Ok(ParsedUrl { host, port, base_path })
}

/// Connects to `addr` (`host:port`) enforcing an explicit `connect_timeout` across resolved
/// socket addresses so a dead LAN IP can never block the UI, status poller, or gateway threads.
pub fn connect_with_timeout(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let budget = timeout.max(Duration::from_millis(10));
    let addrs: Vec<SocketAddr> = addr
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {} ({})", addr, e))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("cannot resolve {}", addr));
    }
    let deadline = Instant::now() + budget;
    let mut last_err: Option<io::Error> = None;
    for sock_addr in addrs {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now).max(Duration::from_millis(1));
        match TcpStream::connect_timeout(&sock_addr, remaining) {
            Ok(stream) => return Ok(stream),
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!(
        "cannot connect to backend {} ({})",
        addr,
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "connection timed out".into())
    ))
}

/// Selects read timeout for proxied upstream requests: generous streaming window for
/// chat/completion/model-load endpoints, crisp 10s bound for quick status/models probes.
pub fn proxy_read_timeout_for_path(path: &str) -> Duration {
    let p = path.split('?').next().unwrap_or(path);
    if p.contains("/chat/completions")
        || p.contains("/completions")
        || p.contains("/responses")
        || p.contains("/models/load")
        || p.contains("/embeddings")
    {
        DEFAULT_STREAM_READ_TIMEOUT
    } else if p == "/health"
        || p == "/props"
        || p == "/v1/models"
        || p == "/tarkh/models"
        || p == "/tarkh/telemetry"
    {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(30)
    }
}

#[allow(dead_code)]
pub struct ProxyStats {
    pub status_code: u16,
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub bytes_streamed: usize,
}

/// Streams an HTTP request directly to `backend_url` + `req_path` and forwards every byte (including SSE chunks)
/// immediately to `client`. Zero buffering on `text/event-stream` responses!
pub fn proxy_stream(
    client: &mut TcpStream,
    backend_url: &str,
    api_key: &str,
    method: &str,
    req_path: &str,
    body: &[u8],
    client_auth: Option<&str>,
) -> Result<ProxyStats, String> {
    proxy_stream_ext(client, backend_url, api_key, method, req_path, body, client_auth, false)
}

#[allow(clippy::too_many_arguments)]
pub fn proxy_stream_ext(
    client: &mut TcpStream,
    backend_url: &str,
    api_key: &str,
    method: &str,
    req_path: &str,
    body: &[u8],
    client_auth: Option<&str>,
    abort_on_client_eof: bool,
) -> Result<ProxyStats, String> {
    let parsed = parse_http_url(backend_url)?;
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let t0 = Instant::now();
    let mut upstream = connect_with_timeout(&addr, DEFAULT_CONNECT_TIMEOUT)?;
    client.set_nodelay(true).ok();
    upstream.set_nodelay(true).ok();
    upstream.set_read_timeout(Some(proxy_read_timeout_for_path(req_path))).ok();
    upstream.set_write_timeout(Some(DEFAULT_WRITE_TIMEOUT)).ok();

    let full_path = if parsed.base_path.is_empty() {
        req_path.to_string()
    } else {
        format!("{}{}", parsed.base_path, req_path)
    };

    let mut req_head = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\nAccept: */*\r\nConnection: close\r\n",
        method, full_path, parsed.host, parsed.port
    );
    if !body.is_empty() {
        req_head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    if !api_key.is_empty() {
        req_head.push_str(&format!("Authorization: Bearer {}\r\n", api_key));
    } else if let Some(auth) = client_auth {
        req_head.push_str(&format!("Authorization: {}\r\n", auth));
    }
    req_head.push_str("\r\n");

    upstream.write_all(req_head.as_bytes()).map_err(|e| e.to_string())?;
    if !body.is_empty() {
        upstream.write_all(body).map_err(|e| e.to_string())?;
    }
    upstream.flush().map_err(|e| e.to_string())?;

    // Optional premature-disconnect watcher (enabled on LAN gateway) so abrupt client aborts
    // (e.g. DSH Go / OpenCode idle-timeout retry) immediately abort upstream with TCP RST.
    let done_flag = Arc::new(AtomicBool::new(false));
    let _watcher = if abort_on_client_eof {
        match (client.try_clone(), upstream.try_clone()) {
            (Ok(mut c_watch), Ok(u_abort)) => {
                let done_c = Arc::clone(&done_flag);
                let _ = c_watch.set_read_timeout(Some(Duration::from_millis(120)));
                Some(thread::spawn(move || {
                    let mut b = [0u8; 64];
                    while !done_c.load(Ordering::Acquire) {
                        match c_watch.read(&mut b) {
                            Ok(0) => {
                                if !done_c.load(Ordering::Acquire) {
                                    abort_tcp_rst(&u_abort);
                                }
                                break;
                            }
                            Ok(_) => continue,
                            Err(ref e)
                                if e.kind() == io::ErrorKind::WouldBlock
                                    || e.kind() == io::ErrorKind::TimedOut
                                    || e.kind() == io::ErrorKind::Interrupted =>
                            {
                                continue;
                            }
                            Err(_) => {
                                if !done_c.load(Ordering::Acquire) {
                                    abort_tcp_rst(&u_abort);
                                }
                                break;
                            }
                        }
                    }
                }))
            }
            _ => None,
        }
    } else {
        None
    };

    let mut up_reader = BufReader::new(upstream);
    let mut status_line = String::new();
    let res = (|| -> Result<ProxyStats, String> {
        up_reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
        if status_line.is_empty() {
            return Err("empty response from upstream backend".into());
        }
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(502);

        let mut resp_headers = Vec::new();
        let mut is_chunked = false;
        let mut is_sse = false;
        let mut content_type = "application/json".to_string();
        loop {
            let mut hline = String::new();
            let r = up_reader.read_line(&mut hline).map_err(|e| e.to_string())?;
            if r == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            let low = hline.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
                is_chunked = true;
                continue;
            }
            if low.starts_with("connection:") || low.starts_with("access-control-") {
                continue;
            }
            if low.starts_with("content-type:") {
                if let Some((_, v)) = hline.split_once(':') {
                    content_type = v.trim().to_string();
                    if content_type.to_ascii_lowercase().contains("text/event-stream") {
                        is_sse = true;
                    }
                }
                continue;
            }
            resp_headers.push(hline);
        }

        let mut out_head = format!(
            "{}Content-Type: {}\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n",
            status_line, content_type
        );
        if is_sse {
            out_head.push_str("Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n");
        }
        if is_chunked {
            out_head.push_str("Transfer-Encoding: chunked\r\n");
        }
        for h in resp_headers {
            out_head.push_str(&h);
        }
        out_head.push_str("\r\n");
        client.write_all(out_head.as_bytes()).map_err(|e| e.to_string())?;
        client.flush().ok();

        let mut ttft_ms = 0u64;
        let mut bytes_streamed = 0usize;
        let mut buf = [0u8; 4096];
        loop {
            match up_reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if ttft_ms == 0 {
                        ttft_ms = t0.elapsed().as_millis() as u64;
                    }
                    bytes_streamed += n;
                    if client.write_all(&buf[..n]).is_err() {
                        break;
                    }
                    if is_sse {
                        let _ = client.flush();
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = client.flush();
        Ok(ProxyStats {
            status_code,
            ttft_ms,
            total_ms: t0.elapsed().as_millis() as u64,
            bytes_streamed,
        })
    })();
    done_flag.store(true, Ordering::Release);
    res
}

/// HTTP GET probe with separate `connect_timeout` and `read_timeout`.
pub fn probe_get_with_timeouts(
    backend_url: &str,
    api_key: &str,
    path: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<(u16, String), String> {
    let parsed = parse_http_url(backend_url)?;
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let c_to = connect_timeout.max(Duration::from_millis(10));
    let r_to = read_timeout.max(Duration::from_millis(10));
    let mut stream = connect_with_timeout(&addr, c_to)?;
    stream.set_read_timeout(Some(r_to)).ok();
    stream.set_write_timeout(Some(c_to.max(Duration::from_secs(2)))).ok();
    let full_path = if parsed.base_path.is_empty() {
        path.to_string()
    } else {
        format!("{}{}", parsed.base_path, path)
    };
    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n",
        full_path, parsed.host, parsed.port
    );
    if !api_key.is_empty() {
        req.push_str(&format!("Authorization: Bearer {}\r\n", api_key));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    let read_res = stream.read_to_end(&mut raw);
    if raw.is_empty() {
        if let Err(e) = read_res {
            return Err(format!("upstream read timeout/error on {} ({})", path, e));
        }
        return Err(format!("empty response from upstream on {}", path));
    }
    let txt = String::from_utf8_lossy(&raw);
    let (head, body) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if code == 0 {
        return Err(format!("invalid HTTP status from upstream on {}", path));
    }
    Ok((code, body.to_string()))
}

/// Quick HTTP GET probe (used for /health, /tarkh/telemetry, and /v1/models checks).
pub fn probe_get(backend_url: &str, api_key: &str, path: &str, timeout_ms: u64) -> Result<(u16, String), String> {
    let timeout = Duration::from_millis(timeout_ms.max(10));
    probe_get_with_timeouts(
        backend_url,
        api_key,
        path,
        timeout.min(DEFAULT_CONNECT_TIMEOUT),
        timeout,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn parse_http_url_handles_ipv4_ipv6_and_base_path() {
        let u1 = parse_http_url("http://127.0.0.1:8080/v1/").unwrap();
        assert_eq!(u1.host, "127.0.0.1");
        assert_eq!(u1.port, 8080);
        assert_eq!(u1.base_path, "");

        let u2 = parse_http_url("http://[::1]:8080").unwrap();
        assert_eq!(u2.host, "[::1]");
        assert_eq!(u2.port, 8080);

        let u3 = parse_http_url("http://[::1]").unwrap();
        assert_eq!(u3.host, "[::1]");
        assert_eq!(u3.port, 80);

        let u4 = parse_http_url("http://192.168.1.50:9000/api/v1").unwrap();
        assert_eq!(u4.host, "192.168.1.50");
        assert_eq!(u4.port, 9000);
        assert_eq!(u4.base_path, "/api");
    }

    #[test]
    fn proxy_read_timeout_separates_streaming_from_probes() {
        assert_eq!(proxy_read_timeout_for_path("/v1/chat/completions"), DEFAULT_STREAM_READ_TIMEOUT);
        assert_eq!(proxy_read_timeout_for_path("/tarkh/models/load"), DEFAULT_STREAM_READ_TIMEOUT);
        assert_eq!(proxy_read_timeout_for_path("/v1/models"), Duration::from_secs(10));
        assert_eq!(proxy_read_timeout_for_path("/health"), Duration::from_secs(10));
    }

    #[test]
    fn connect_timeout_fails_fast_without_blocking() {
        // RFC 5737 TEST-NET-1 (unroutable) or immediately refused; either way must fail fast within budget.
        let t0 = Instant::now();
        let res = connect_with_timeout("192.0.2.1:81", Duration::from_millis(180));
        let elapsed = t0.elapsed();
        assert!(res.is_err(), "expected connection error for dead TEST-NET IP");
        assert!(
            elapsed < Duration::from_millis(900),
            "connect_with_timeout blocked too long: {:?}",
            elapsed
        );
    }

    #[test]
    fn probe_read_timeout_prevents_blocking_on_stalled_upstream() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            if let Ok((_sock, _)) = listener.accept() {
                // Deliberately hold socket open without writing any HTTP response
                thread::sleep(Duration::from_secs(3));
            }
        });

        let url = format!("http://127.0.0.1:{}", port);
        let t0 = Instant::now();
        let res = probe_get_with_timeouts(
            &url,
            "",
            "/health",
            Duration::from_millis(500),
            Duration::from_millis(180),
        );
        let elapsed = t0.elapsed();
        assert!(res.is_err(), "expected read timeout error on stalled upstream, got {:?}", res);
        assert!(
            elapsed < Duration::from_millis(900),
            "probe_get_with_timeouts blocked too long: {:?}",
            elapsed
        );
    }
}
