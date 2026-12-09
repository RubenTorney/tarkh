//! Minimal zero-dependency HTTP/1.1 parser, response writer, and streaming SSE reverse proxy.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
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
    let raw_target = parts[1];
    let (path_raw, q_raw) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target, None),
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

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
        .min(32 * 1024 * 1024);

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, query, headers, body }))
}

pub fn write_response(stream: &mut TcpStream, status: u16, reason: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nConnection: close\r\n\r\n",
        status, reason, content_type, body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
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
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| "invalid port")?),
        None => (hostport.to_string(), 80),
    };
    let base_path = base_path.strip_suffix("/v1").unwrap_or(&base_path).to_string();
    Ok(ParsedUrl { host, port, base_path })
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
    let parsed = parse_http_url(backend_url)?;
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let t0 = Instant::now();
    let mut upstream = TcpStream::connect(&addr)
        .map_err(|e| format!("cannot connect to backend {} ({})", addr, e))?;
    upstream.set_nodelay(true).ok();
    upstream.set_read_timeout(Some(Duration::from_secs(600))).ok();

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

    let mut up_reader = BufReader::new(upstream);
    let mut status_line = String::new();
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
        "{}Content-Type: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nConnection: close\r\n",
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
}

/// Quick HTTP GET probe (used for /health and /v1/models checks).
pub fn probe_get(backend_url: &str, api_key: &str, path: &str, timeout_ms: u64) -> Result<(u16, String), String> {
    let parsed = parse_http_url(backend_url)?;
    let addr = format!("{}:{}", parsed.host, parsed.port);
    let mut stream = TcpStream::connect(&addr).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_millis(timeout_ms))).ok();
    stream.set_write_timeout(Some(Duration::from_millis(timeout_ms))).ok();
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
    let _ = stream.read_to_end(&mut raw);
    let txt = String::from_utf8_lossy(&raw);
    let (head, body) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((code, body.to_string()))
}
