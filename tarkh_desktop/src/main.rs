//! Tarkh Desktop — Ultra-light Swiss-monochrome desktop workspace & OpenAI gateway.
//! Zero external crates: compiles in ~1s into a single <1.5 MiB binary (~6 MiB RSS).
//! Connects to Tarkh Phone (USB-C / Wi-Fi LAN / Bluetooth), local quanta_core, or any OpenAI backend.

mod http;
mod json;

use json::Json;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("../ui/index.html");

#[derive(Debug, Clone)]
struct AppConfig {
    mode: String,        // usb | wifi | bt | quanta | custom
    backend_url: String, // e.g. http://127.0.0.1:8080
    api_key: String,
    workspace: PathBuf,
    bind_host: String,   // default 127.0.0.1; use 0.0.0.0 for headless Raspberry Pi / LAN
    ui_port: u16,
    gateway_port: Option<u16>,
    quanta_bin: String,
    quanta_model: String,
    quanta_threads: u32,
    quanta_ctx: u32,
    bt_target: String,
}

struct ManagedChild {
    child: Option<Child>,
    port: u16,
    log: Arc<Mutex<String>>,
}

impl ManagedChild {
    fn new(port: u16) -> Self {
        Self {
            child: None,
            port,
            log: Arc::new(Mutex::new(String::new())),
        }
    }
}

fn spawn_log_drainer<R: std::io::Read + Send + 'static>(reader: R, buf: Arc<Mutex<String>>) {
    thread::spawn(move || {
        let mut br = BufReader::new(reader);
        let mut line = String::new();
        while let Ok(n) = br.read_line(&mut line) {
            if n == 0 {
                break;
            }
            if let Ok(mut guard) = buf.lock() {
                guard.push_str(&line);
                if guard.len() > 8192 {
                    let mut safe_start = guard.len() - 4096;
                    while safe_start < guard.len() && !guard.is_char_boundary(safe_start) {
                        safe_start += 1;
                    }
                    let trimmed = guard[safe_start..].to_string();
                    *guard = trimmed;
                }
            }
            line.clear();
        }
    });
}

struct AppState {
    cfg: Mutex<AppConfig>,
    chats_path: PathBuf,
    config_path: PathBuf,
    quanta_proc: Mutex<ManagedChild>,
    bt_proc: Mutex<ManagedChild>,
    req_count: AtomicU64,
    last_ttft_ms: AtomicU64,
}

impl AppState {
    fn config_dir() -> PathBuf {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            PathBuf::from(xdg).join("tarkh-desktop")
        } else if let Ok(home) = env::var("HOME") {
            PathBuf::from(home).join(".config").join("tarkh-desktop")
        } else {
            PathBuf::from(".tarkh-desktop")
        }
    }

    fn save_config(&self) {
        let cfg = self.cfg.lock().unwrap().clone();
        let _ = fs::create_dir_all(self.config_path.parent().unwrap_or(Path::new(".")));
        let j = Json::obj(vec![
            ("mode", Json::Str(cfg.mode)),
            ("backend_url", Json::Str(cfg.backend_url)),
            ("api_key", Json::Str(cfg.api_key)),
            ("workspace", Json::Str(cfg.workspace.to_string_lossy().into_owned())),
            ("quanta_bin", Json::Str(cfg.quanta_bin)),
            ("quanta_model", Json::Str(cfg.quanta_model)),
            ("quanta_threads", Json::Num(cfg.quanta_threads as f64)),
            ("quanta_ctx", Json::Num(cfg.quanta_ctx as f64)),
            ("bt_target", Json::Str(cfg.bt_target)),
        ]);
        let _ = fs::write(&self.config_path, j.encode());
    }

    fn load_saved_config(mut cfg: AppConfig, path: &Path, explicit_backend: bool, explicit_ws: bool) -> AppConfig {
        if let Ok(raw) = fs::read_to_string(path) {
            if let Ok(j) = json::parse(&raw) {
                if !explicit_backend {
                    if let Some(m) = j.get("mode").and_then(|x| x.as_str()) {
                        cfg.mode = m.to_string();
                    }
                    if let Some(u) = j.get("backend_url").and_then(|x| x.as_str()) {
                        cfg.backend_url = u.to_string();
                    }
                    if let Some(k) = j.get("api_key").and_then(|x| x.as_str()) {
                        cfg.api_key = k.to_string();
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
                    cfg.quanta_bin = b.to_string();
                }
                if let Some(m) = j.get("quanta_model").and_then(|x| x.as_str()) {
                    cfg.quanta_model = m.to_string();
                }
                if let Some(t) = j.get("quanta_threads").and_then(|x| x.as_u64()) {
                    cfg.quanta_threads = t.clamp(1, 128) as u32;
                }
                if let Some(c) = j.get("quanta_ctx").and_then(|x| x.as_u64()) {
                    cfg.quanta_ctx = c.clamp(1024, 262144) as u32;
                }
                if let Some(bt) = j.get("bt_target").and_then(|x| x.as_str()) {
                    cfg.bt_target = bt.to_string();
                }
            }
        }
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
        "html" | "xml" | "svg" => "html",
        "css" => "css",
        "yaml" | "yml" | "toml" => "yaml",
        _ => "text",
    }
}

fn find_bridge_script(workspace: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_path) = env::var("TARKH_BRIDGE_PATH") {
        let p = PathBuf::from(env_path.trim());
        if !p.as_os_str().is_empty() {
            candidates.push(p);
        }
    }
    candidates.push(workspace.join("bin/tarkh-bridge.py"));
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("bin/tarkh-bridge.py"));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("tarkh-bridge.py"));
            candidates.push(dir.join("tarkh-bridge"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("bin/tarkh-bridge.py"));
                candidates.push(parent.join("share/tarkh/tarkh-bridge.py"));
            }
        }
    }
    if let Ok(home) = env::var("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join(".local/bin/tarkh-bridge.py"));
        candidates.push(h.join(".local/bin/tarkh-bridge"));
    }
    candidates.push(PathBuf::from("/usr/local/bin/tarkh-bridge.py"));
    candidates.push(PathBuf::from("/usr/local/bin/tarkh-bridge"));
    candidates.push(PathBuf::from("/usr/local/share/tarkh/tarkh-bridge.py"));
    candidates.into_iter().find(|p| p.is_file())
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

fn default_quanta_threads() -> u32 {
    thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8) as u32)
        .unwrap_or(4)
}

fn is_proc_alive(mc: &mut ManagedChild) -> bool {
    if let Some(ch) = mc.child.as_mut() {
        match ch.try_wait() {
            Ok(None) => true,
            _ => {
                mc.child = None;
                false
            }
        }
    } else {
        false
    }
}

fn stop_proc(mc: &mut ManagedChild) {
    if let Some(mut ch) = mc.child.take() {
        let _ = ch.kill();
        let _ = ch.wait();
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<AppState>, gateway_only: bool) {
    let req = match http::read_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    if req.method == "OPTIONS" {
        let _ = http::write_response(&mut stream, 200, "OK", "text/plain", b"");
        return;
    }

    // 1. OpenAI-compatible Gateway & Tarkh Control routes (/v1/*, /tarkh/*, /health)
    if req.path.starts_with("/v1/") || req.path.starts_with("/tarkh/") || (gateway_only && req.path == "/health") {
        let cfg = state.cfg.lock().unwrap().clone();
        if req.path == "/health" {
            let body = Json::obj(vec![
                ("status", Json::Str("ok".into())),
                ("gateway", Json::Str("tarkh-desktop".into())),
                ("backend", Json::Str(cfg.backend_url)),
            ])
            .encode();
            let _ = http::write_json(&mut stream, 200, &body);
            return;
        }
        state.req_count.fetch_add(1, Ordering::Relaxed);
        let client_auth = req.headers.get("authorization").map(|s| s.as_str());
        match http::proxy_stream(
            &mut stream,
            &cfg.backend_url,
            &cfg.api_key,
            &req.method,
            &req.path,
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

    // 2. Embedded Swiss-Monochrome Desktop UI
    if (req.method == "GET" || req.method == "HEAD") && (req.path == "/" || req.path == "/index.html") {
        let body = if req.method == "HEAD" { b"".as_slice() } else { INDEX_HTML.as_bytes() };
        let _ = http::write_response(&mut stream, 200, "OK", "text/html; charset=utf-8", body);
        return;
    }

    // 3. Desktop Workspace & Control Plane APIs
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/status") => {
            let cfg = state.cfg.lock().unwrap().clone();
            let (online, models_raw, health_note) = match http::probe_get(&cfg.backend_url, &cfg.api_key, "/health", 800) {
                Ok((code, _)) if (200..400).contains(&code) => {
                    let m = http::probe_get(&cfg.backend_url, &cfg.api_key, "/v1/models", 1200)
                        .ok()
                        .map(|(_, b)| b)
                        .unwrap_or_default();
                    (true, m, format!("HTTP {}", code))
                }
                Ok((code, _)) => (false, String::new(), format!("HTTP {}", code)),
                Err(e) => (false, String::new(), e),
            };
            let mut models = Vec::new();
            if let Ok(mj) = json::parse(&models_raw) {
                if let Some(Json::Arr(arr)) = mj.get("data") {
                    for it in arr {
                        if let Some(id) = it.get("id").and_then(|x| x.as_str()) {
                            models.push(Json::Str(id.to_string()));
                        }
                    }
                }
            }
            let quanta_running = is_proc_alive(&mut state.quanta_proc.lock().unwrap());
            let (bt_running, bt_log) = {
                let mut bt = state.bt_proc.lock().unwrap();
                let alive = is_proc_alive(&mut bt);
                let log = bt.log.lock().map(|g| g.clone()).unwrap_or_default();
                (alive, log)
            };
            let gw_port = cfg.gateway_port.unwrap_or(cfg.ui_port);
            let out = Json::obj(vec![
                ("online", Json::Bool(online)),
                ("health_note", Json::Str(health_note)),
                ("mode", Json::Str(cfg.mode)),
                ("backend_url", Json::Str(cfg.backend_url)),
                ("api_key_set", Json::Bool(!cfg.api_key.is_empty())),
                ("api_key", Json::Str(cfg.api_key)),
                ("workspace", Json::Str(cfg.workspace.to_string_lossy().into_owned())),
                ("ui_port", Json::Num(cfg.ui_port as f64)),
                ("gateway_url", Json::Str(format!("http://127.0.0.1:{}/v1", gw_port))),
                ("models", Json::Arr(models)),
                ("quanta_running", Json::Bool(quanta_running)),
                ("quanta_bin", Json::Str(cfg.quanta_bin)),
                ("quanta_model", Json::Str(cfg.quanta_model)),
                ("quanta_threads", Json::Num(cfg.quanta_threads as f64)),
                ("quanta_ctx", Json::Num(cfg.quanta_ctx as f64)),
                ("bt_running", Json::Bool(bt_running)),
                ("bt_target", Json::Str(cfg.bt_target)),
                ("bt_log", Json::Str(bt_log)),
                ("req_count", Json::Num(state.req_count.load(Ordering::Relaxed) as f64)),
                ("last_ttft_ms", Json::Num(state.last_ttft_ms.load(Ordering::Relaxed) as f64)),
            ]);
            let _ = http::write_json(&mut stream, 200, &out.encode());
        }

        ("POST", "/api/config") => {
            let body_s = String::from_utf8_lossy(&req.body);
            match json::parse(&body_s) {
                Ok(j) => {
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        if let Some(m) = j.get("mode").and_then(|x| x.as_str()) {
                            cfg.mode = m.to_string();
                        }
                        if let Some(u) = j.get("backend_url").and_then(|x| x.as_str()) {
                            cfg.backend_url = u.trim().trim_end_matches('/').to_string();
                        }
                        if let Some(k) = j.get("api_key").and_then(|x| x.as_str()) {
                            cfg.api_key = k.trim().to_string();
                        }
                        if let Some(w) = j.get("workspace").and_then(|x| x.as_str()) {
                            let p = PathBuf::from(w.trim());
                            if p.is_dir() {
                                cfg.workspace = p;
                            }
                        }
                        if let Some(b) = j.get("quanta_bin").and_then(|x| x.as_str()) {
                            cfg.quanta_bin = b.trim().to_string();
                        }
                        if let Some(m) = j.get("quanta_model").and_then(|x| x.as_str()) {
                            cfg.quanta_model = m.trim().to_string();
                        }
                        if let Some(t) = j.get("quanta_threads").and_then(|x| x.as_u64()) {
                            cfg.quanta_threads = t.clamp(1, 128) as u32;
                        }
                        if let Some(c) = j.get("quanta_ctx").and_then(|x| x.as_u64()) {
                            cfg.quanta_ctx = c.clamp(1024, 262144) as u32;
                        }
                        if let Some(bt) = j.get("bt_target").and_then(|x| x.as_str()) {
                            cfg.bt_target = bt.trim().to_string();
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
                            let tmp = abs.with_extension("tarkh_tmp");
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
                let _ = fs::create_dir_all(state.chats_path.parent().unwrap_or(Path::new(".")));
                let _ = fs::write(&state.chats_path, body_s.as_bytes());
                let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
            } else {
                let _ = http::write_json(&mut stream, 400, r#"{"error":"invalid json"}"#);
            }
        }

        ("POST", "/api/action/adb-forward") => {
            let mut phone_port: u16 = req
                .query
                .get("phone_port")
                .and_then(|s| s.parse::<u16>().ok())
                .filter(|&p| p > 0)
                .unwrap_or(8080);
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
            let local_spec = format!("tcp:{}", local_port);
            let phone_spec = format!("tcp:{}", phone_port);
            let adb_bin = find_adb();
            let out = Command::new(&adb_bin)
                .args(["-d", "forward", &local_spec, &phone_spec])
                .output();
            match out {
                Ok(o) if o.status.success() => {
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        cfg.mode = "usb".into();
                        cfg.backend_url = format!("http://127.0.0.1:{}", local_port);
                    }
                    state.save_config();
                    let resp = Json::obj(vec![
                        ("ok", Json::Bool(true)),
                        ("message", Json::Str(format!("adb -d forward {} -> {} active", local_spec, phone_spec))),
                        ("web_ui", Json::Str(format!("http://127.0.0.1:{}/", local_port))),
                        ("api_url", Json::Str(format!("http://127.0.0.1:{}/v1", local_port))),
                    ])
                    .encode();
                    let _ = http::write_json(&mut stream, 200, &resp);
                }
                Ok(o) => {
                    let msg = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    let fallback = if msg.is_empty() {
                        String::from_utf8_lossy(&o.stdout).trim().to_string()
                    } else {
                        msg
                    };
                    let _ = http::write_json(
                        &mut stream,
                        500,
                        &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(fallback))]).encode(),
                    );
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 500, &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(format!("adb not found: {}", e)))]).encode());
                }
            }
        }

        ("POST", "/api/action/wifi-discover") => {
            let ws = state.cfg.lock().unwrap().workspace.clone();
            let Some(script) = find_bridge_script(&ws) else {
                let _ = http::write_json(&mut stream, 404, r#"{"ok":false,"message":"bin/tarkh-bridge.py not found in workspace"}"#);
                return;
            };
            match Command::new("python3").arg(&script).arg("--wifi-discover").output() {
                Ok(o) => {
                    let txt = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                    let _ = http::write_json(&mut stream, 200, &Json::obj(vec![("ok", Json::Bool(o.status.success())), ("output", Json::Str(txt))]).encode());
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 500, &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(e.to_string()))]).encode());
                }
            }
        }

        ("POST", "/api/action/bt-start") => {
            let cfg_snap = state.cfg.lock().unwrap().clone();
            let Some(script) = find_bridge_script(&cfg_snap.workspace) else {
                let _ = http::write_json(&mut stream, 404, r#"{"ok":false,"message":"bin/tarkh-bridge.py not found"}"#);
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
                    // Verify process does not crash immediately on startup (e.g. missing BlueZ/permissions/args).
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
                        let captured = bt.log.lock().map(|g| g.trim().to_string()).unwrap_or_default();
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
                    let initial_log = bt.log.lock().map(|g| g.trim().to_string()).unwrap_or_default();
                    drop(bt);
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        cfg.mode = "bt".into();
                        cfg.backend_url = format!("http://127.0.0.1:{}", port);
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
            let cfg_snap = state.cfg.lock().unwrap().clone();
            if cfg_snap.quanta_bin.is_empty() || cfg_snap.quanta_model.is_empty() {
                let _ = http::write_json(&mut stream, 400, r#"{"ok":false,"message":"Set quanta_core binary path and .gguf model path first"}"#);
                return;
            }
            let mut qp = state.quanta_proc.lock().unwrap();
            stop_proc(&mut qp);
            let port = 18081u16;
            match Command::new(&cfg_snap.quanta_bin)
                .args([
                    "--server",
                    "--host", "127.0.0.1",
                    "--port", &port.to_string(),
                    "--model", &cfg_snap.quanta_model,
                    "--threads", &cfg_snap.quanta_threads.to_string(),
                    "--ctx", &cfg_snap.quanta_ctx.to_string(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(ch) => {
                    qp.child = Some(ch);
                    qp.port = port;
                    drop(qp);
                    {
                        let mut cfg = state.cfg.lock().unwrap();
                        cfg.mode = "quanta".into();
                        cfg.backend_url = format!("http://127.0.0.1:{}", port);
                    }
                    state.save_config();
                    let _ = http::write_json(&mut stream, 200, &Json::obj(vec![("ok", Json::Bool(true)), ("url", Json::Str(format!("http://127.0.0.1:{}", port)))]).encode());
                }
                Err(e) => {
                    let _ = http::write_json(&mut stream, 500, &Json::obj(vec![("ok", Json::Bool(false)), ("message", Json::Str(e.to_string()))]).encode());
                }
            }
        }

        ("POST", "/api/action/quanta-stop") => {
            stop_proc(&mut state.quanta_proc.lock().unwrap());
            let _ = http::write_json(&mut stream, 200, r#"{"ok":true}"#);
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
    for incoming in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(incoming, st, gateway_only));
    }
}

fn run_self_test() -> Result<(), String> {
    // 1. Start mock upstream OpenAI SSE server
    let mock_l = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let mock_port = mock_l.local_addr().unwrap().port();
    thread::spawn(move || {
        for mut s in mock_l.incoming().flatten() {
            if let Ok(Some(req)) = http::read_request(&mut s) {
                if req.path == "/health" {
                    let _ = http::write_json(&mut s, 200, r#"{"status":"ok"}"#);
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

    // 2. Temp workspace
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis();
    let tmp_ws = env::temp_dir().join(format!("tarkh_desktop_test_{}", ts));
    fs::create_dir_all(&tmp_ws).map_err(|e| e.to_string())?;
    fs::write(tmp_ws.join("main.rs"), "fn main() { println!(\"ok\"); }\n").map_err(|e| e.to_string())?;

    let desk_l = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let desk_port = desk_l.local_addr().unwrap().port();
    let cfg = AppConfig {
        mode: "custom".into(),
        backend_url: format!("http://127.0.0.1:{}", mock_port),
        api_key: "test-key".into(),
        workspace: tmp_ws.clone(),
        bind_host: "127.0.0.1".into(),
        ui_port: desk_port,
        gateway_port: None,
        quanta_bin: String::new(),
        quanta_model: String::new(),
        quanta_threads: default_quanta_threads(),
        quanta_ctx: 16384,
        bt_target: "auto".into(),
    };
    let state = Arc::new(AppState {
        cfg: Mutex::new(cfg),
        chats_path: tmp_ws.join("chats.json"),
        config_path: tmp_ws.join("config.json"),
        quanta_proc: Mutex::new(ManagedChild::new(18081)),
        bt_proc: Mutex::new(ManagedChild::new(18082)),
        req_count: AtomicU64::new(0),
        last_ttft_ms: AtomicU64::new(0),
    });
    let st_bg = Arc::clone(&state);
    thread::spawn(move || spawn_listener(desk_l, st_bg, false));
    thread::sleep(Duration::from_millis(40));

    let base = format!("http://127.0.0.1:{}", desk_port);
    // Test UI HTML
    let (c, html) = http::probe_get(&base, "", "/", 2000)?;
    if c != 200 || !html.contains("Tarkh Desktop") {
        return Err(format!("UI root failed: HTTP {}", c));
    }
    // Test status + upstream models discovery
    let (c, st) = http::probe_get(&base, "", "/api/status", 2000)?;
    if c != 200 || !st.contains("qwen4-35b-a3b-tarkh") || !st.contains("\"online\":true") {
        return Err(format!("status failed: HTTP {} {}", c, st));
    }
    // Test tree & file read & traversal rejection
    let (c, tree) = http::probe_get(&base, "", "/api/tree", 2000)?;
    if c != 200 || !tree.contains("main.rs") {
        return Err(format!("tree failed: {}", tree));
    }
    let (c, f) = http::probe_get(&base, "", "/api/file?path=main.rs", 2000)?;
    if c != 200 || !f.contains("println!") {
        return Err(format!("file read failed: {}", f));
    }
    let (c, _) = http::probe_get(&base, "", "/api/file?path=../../etc/passwd", 2000)?;
    if c != 403 {
        return Err(format!("path traversal was not blocked (got HTTP {})", c));
    }
    // Test live SSE streaming proxy through /v1/chat/completions
    let mut s = TcpStream::connect(format!("127.0.0.1:{}", desk_port)).map_err(|e| e.to_string())?;
    let payload = r#"{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        desk_port, payload.len(), payload
    );
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut buf = String::new();
    std::io::Read::read_to_string(&mut s, &mut buf).map_err(|e| e.to_string())?;
    if !buf.contains("Hello") || !buf.contains("Tarkh!") || !buf.contains("[DONE]") {
        return Err(format!("SSE proxy failed: {}", buf));
    }

    let _ = fs::remove_dir_all(&tmp_ws);
    println!("TARKH_DESKTOP_SELF_TEST PASS (UI + status + sandboxed files + traversal guard + live OpenAI SSE proxy verified!)");
    Ok(())
}

fn print_help() {
    println!(
        "tarkh-desktop v{} — Ultra-light Swiss-monochrome desktop & Raspberry Pi workspace + OpenAI gateway\n\n\
         USAGE:\n\
           tarkh-desktop [OPTIONS]\n\n\
         OPTIONS:\n\
           --host <ADDR>        Bind host address (default: 127.0.0.1; use 0.0.0.0 for headless Raspberry Pi / LAN)\n\
           --port <N>           UI + API + OpenAI proxy port (default: 4173)\n\
           --gateway-port <N>   Optional dedicated OpenAI gateway port (e.g. 8080 for VS Code/OpenCode)\n\
           --workspace <DIR>    Workspace folder for the multi-file editor (default: current dir)\n\
           --backend <URL>      Initial OpenAI backend URL (default: http://127.0.0.1:8080)\n\
           --mode <MODE>        Initial backend mode label: usb | wifi | bt | quanta | custom (default: usb)\n\
           --api-key <KEY>      Bearer API key for Tarkh Phone or upstream server\n\
           --serve-only         Headless OpenAI gateway mode (no desktop window)\n\
           --no-open            Start desktop UI server without opening a browser window\n\
           --self-test          Run automated end-to-end verification tests and exit\n\
           -h, --help           Show this help",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut bind_host = "127.0.0.1".to_string();
    let mut ui_port: u16 = 4173;
    let mut gateway_port: Option<u16> = None;
    let mut workspace = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut backend_url = "http://127.0.0.1:8080".to_string();
    let mut mode = "usb".to_string();
    let mut api_key = String::new();
    let mut serve_only = false;
    let mut no_open = false;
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
            "--serve-only" => serve_only = true,
            "--no-open" => no_open = true,
            _ => {}
        }
        i += 1;
    }

    let cfg_dir = AppState::config_dir();
    let config_path = cfg_dir.join("config.json");
    let chats_path = cfg_dir.join("chats.json");

    let base_cfg = AppConfig {
        mode,
        backend_url,
        api_key,
        workspace,
        bind_host,
        ui_port,
        gateway_port,
        quanta_bin: "./quanta_core/quanta_core".into(),
        quanta_model: String::new(),
        quanta_threads: default_quanta_threads(),
        quanta_ctx: 16384,
        bt_target: "auto".into(),
    };
    let cfg = AppState::load_saved_config(base_cfg, &config_path, explicit_backend, explicit_ws);

    let state = Arc::new(AppState {
        cfg: Mutex::new(cfg.clone()),
        chats_path,
        config_path,
        quanta_proc: Mutex::new(ManagedChild::new(18081)),
        bt_proc: Mutex::new(ManagedChild::new(18082)),
        req_count: AtomicU64::new(0),
        last_ttft_ms: AtomicU64::new(0),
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

    if !serve_only && !no_open && !is_headless_linux() {
        let u = ui_url.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            launch_desktop_window(&u);
        });
    }

    spawn_listener(listener, state, serve_only);
}
