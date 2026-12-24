//! Zero-crate Linux/macOS live hardware telemetry & power sampler.
//! Runs a lightweight background sampler (500ms active / 2s idle) so `GET /api/telemetry`
//! always responds in <5ms without blocking on RAPL/PMIC/GPU probes.

use crate::json::Json;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Platform-aware static temperature throttle threshold:
/// Intel/AMD x86 CPUs have TJmax = 100 C (normal load 70-88 C -> throttle at 95 C);
/// ARM64 mobile SoCs and Raspberry Pi 5 throttle at 80 C.
pub const THERMAL_THROTTLE_C: f64 = if cfg!(any(target_arch = "x86_64", target_arch = "x86")) {
    95.0
} else {
    80.0
};

#[derive(Debug, Clone)]
pub struct CoreFreq {
    pub core: u32,
    pub cur_mhz: u32,
    pub max_mhz: u32,
    pub scaling_max_mhz: u32,
    pub pct: f64,
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub cpu_pct: f64,
    pub cpu_cores: u32,
    pub cpu_model: String,
    pub device_model: Option<String>,
    pub os_version: String,
    pub gpu_name: Option<String>,
    pub arch: String,
    pub isa_flags: Vec<String>,
    pub core_freqs: Vec<CoreFreq>,
    pub ram_total_mib: u64,
    pub ram_avail_mib: u64,
    pub ram_used_mib: u64,
    pub swap_total_mib: u64,
    pub swap_used_mib: u64,
    pub zram_used_mib: u64,
    pub zram_active: bool,
    pub temp_c: Option<f64>,
    pub thermal_throttled: bool,
    pub power_w: Option<f64>,
    pub power_source: String,
    pub gpu_power_w: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_util_pct: Option<f64>,
    pub battery_pct: Option<f64>,
    pub is_charging: Option<bool>,
    pub battery_temp_c: Option<f64>,
    pub battery_watts: Option<f64>,
    pub is_laptop: bool,
    pub cpu_epp: Option<String>,
    pub updated_at: Instant,
}

impl TelemetrySnapshot {
    pub fn to_json_entries(&self) -> Vec<(&'static str, Json)> {
        let round1 = |v: f64| (v * 10.0).round() / 10.0;
        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        let core_freqs_json = self
            .core_freqs
            .iter()
            .map(|cf| {
                Json::obj(vec![
                    ("core", Json::Num(cf.core as f64)),
                    ("cur_mhz", Json::Num(cf.cur_mhz as f64)),
                    ("max_mhz", Json::Num(cf.max_mhz as f64)),
                    ("scaling_max_mhz", Json::Num(cf.scaling_max_mhz as f64)),
                    ("pct", Json::Num(round1(cf.pct))),
                ])
            })
            .collect();
        let cpu_freqs_mhz_json: Vec<Json> = self
            .core_freqs
            .iter()
            .map(|cf| Json::Num(cf.cur_mhz as f64))
            .collect();
        let cpu_max_cap_mhz_json: Vec<Json> = self
            .core_freqs
            .iter()
            .map(|cf| Json::Num(cf.scaling_max_mhz as f64))
            .collect();
        vec![
            ("cpu_pct", Json::Num(round1(self.cpu_pct))),
            ("cpu_cores", Json::Num(self.cpu_cores as f64)),
            ("cpu_model", Json::Str(self.cpu_model.clone())),
            (
                "device_model",
                self.device_model.clone().map(Json::Str).unwrap_or(Json::Null),
            ),
            ("os_version", Json::Str(self.os_version.clone())),
            (
                "gpu_name",
                self.gpu_name.clone().map(Json::Str).unwrap_or(Json::Null),
            ),
            ("arch", Json::Str(self.arch.clone())),
            (
                "isa_flags",
                Json::Arr(self.isa_flags.iter().map(|s| Json::Str(s.clone())).collect()),
            ),
            ("core_freqs", Json::Arr(core_freqs_json)),
            ("cpu_freqs_mhz", Json::Arr(cpu_freqs_mhz_json)),
            ("cpu_max_cap_mhz", Json::Arr(cpu_max_cap_mhz_json)),
            ("ram_total_mib", Json::Num(self.ram_total_mib as f64)),
            ("ram_avail_mib", Json::Num(self.ram_avail_mib as f64)),
            ("ram_used_mib", Json::Num(self.ram_used_mib as f64)),
            ("ram_total_gb", Json::Num(round2(self.ram_total_mib as f64 / 1024.0))),
            ("ram_avail_gb", Json::Num(round2(self.ram_avail_mib as f64 / 1024.0))),
            ("ram_used_gb", Json::Num(round2(self.ram_used_mib as f64 / 1024.0))),
            ("swap_total_mib", Json::Num(self.swap_total_mib as f64)),
            ("swap_used_mib", Json::Num(self.swap_used_mib as f64)),
            ("swap_used_mb", Json::Num(self.swap_used_mib as f64)),
            ("zram_used_mib", Json::Num(self.zram_used_mib as f64)),
            ("zram_active", Json::Bool(self.zram_active)),
            (
                "temp_c",
                self.temp_c.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            ("thermal_throttled", Json::Bool(self.thermal_throttled)),
            (
                "power_w",
                self.power_w.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            ("power_source", Json::Str(self.power_source.clone())),
            (
                "gpu_power_w",
                self.gpu_power_w.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            (
                "gpu_temp_c",
                self.gpu_temp_c.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            (
                "gpu_util_pct",
                self.gpu_util_pct.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            (
                "battery_pct",
                self.battery_pct.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            (
                "is_charging",
                self.is_charging.map(Json::Bool).unwrap_or(Json::Null),
            ),
            (
                "battery_temp_c",
                self.battery_temp_c.map(|v| Json::Num(round1(v))).unwrap_or(Json::Null),
            ),
            (
                "battery_watts",
                self.battery_watts.map(|v| Json::Num(round2(v))).unwrap_or(Json::Null),
            ),
            ("is_laptop", Json::Bool(self.is_laptop)),
            (
                "cpu_epp",
                self.cpu_epp.clone().map(Json::Str).unwrap_or(Json::Null),
            ),
            ("sample_age_ms", Json::Num(self.updated_at.elapsed().as_millis() as f64)),
        ]
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub struct TelemetryMonitor {
    snap: Arc<Mutex<TelemetrySnapshot>>,
    fast_until_ms: Arc<AtomicU64>,
}

impl TelemetryMonitor {
    /// Creates the telemetry monitor with an immediate fast synchronous reading (zero subprocesses)
    /// and optionally spawns the adaptive background sampler thread (500ms active / 2s idle).
    pub fn start(spawn_bg: bool) -> Self {
        let (cpu_model, isa_flags) = read_cpu_model_and_isa();
        let device_model = read_device_model();
        let os_version = read_os_version();
        let gpu_name = read_sysfs_gpu_name();
        let cpu_cores = thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        let core_freqs = read_per_core_freqs();
        let mem = read_mem_info();
        let temp_c = read_sysfs_temp_c();
        let batt = read_battery_info();
        let is_laptop = detect_is_laptop();
        let cpu_epp = read_cpu_epp();
        let thermal_throttled = temp_c.map(|t| t >= THERMAL_THROTTLE_C).unwrap_or(false);

        let initial = TelemetrySnapshot {
            cpu_pct: 0.0,
            cpu_cores,
            cpu_model,
            device_model,
            os_version,
            gpu_name,
            arch: std::env::consts::ARCH.to_string(),
            isa_flags,
            core_freqs,
            ram_total_mib: mem.ram_total_mib,
            ram_avail_mib: mem.ram_avail_mib,
            ram_used_mib: mem.ram_used_mib,
            swap_total_mib: mem.swap_total_mib,
            swap_used_mib: mem.swap_used_mib,
            zram_used_mib: mem.zram_used_mib,
            zram_active: mem.zram_active,
            temp_c,
            thermal_throttled,
            power_w: None,
            power_source: String::new(),
            gpu_power_w: None,
            gpu_temp_c: None,
            gpu_util_pct: None,
            battery_pct: batt.battery_pct,
            is_charging: batt.is_charging,
            battery_temp_c: batt.battery_temp_c,
            battery_watts: batt.battery_watts,
            is_laptop,
            cpu_epp,
            updated_at: Instant::now(),
        };

        let snap = Arc::new(Mutex::new(initial));
        let fast_until_ms = Arc::new(AtomicU64::new(0));
        if spawn_bg {
            let bg = Arc::clone(&snap);
            let fast = Arc::clone(&fast_until_ms);
            thread::spawn(move || sampler_loop(bg, fast));
        }
        Self { snap, fast_until_ms }
    }

    /// Signals active Cockpit / streaming telemetry mode so the background sampler refreshes
    /// sysfs/procfs stats at ~500ms cadence for the next 2.5 seconds.
    pub fn mark_fast_mode(&self) {
        self.fast_until_ms
            .store(epoch_ms().saturating_add(2500), Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.snap.lock().unwrap().clone()
    }
}

fn cmd_exists(bin: &str) -> bool {
    Command::new(bin)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
        || Path::new(&format!("/usr/bin/{}", bin)).is_file()
        || Path::new(&format!("/usr/local/bin/{}", bin)).is_file()
}

fn sampler_loop(snap: Arc<Mutex<TelemetrySnapshot>>, fast_until_ms: Arc<AtomicU64>) {
    let has_vcgencmd = Path::new("/usr/bin/vcgencmd").is_file()
        || Path::new("/opt/vc/bin/vcgencmd").is_file()
        || cmd_exists("vcgencmd");
    let has_nvidia_smi = Path::new("/usr/bin/nvidia-smi").is_file()
        || Path::new("/usr/local/bin/nvidia-smi").is_file()
        || cmd_exists("nvidia-smi");
    let rapl_path = find_readable_rapl_path();
    let rapl_max_uj = rapl_path
        .as_ref()
        .and_then(|p| p.parent().map(|d| d.join("max_energy_range_uj")))
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    let mut prev_cpu = read_proc_stat_totals();
    let mut prev_rapl: Option<(u64, Instant)> = rapl_path
        .as_ref()
        .and_then(|p| read_u64_file(p).map(|v| (v, Instant::now())));
    let mut last_slow_probe: Option<Instant> = None;
    let mut cached_gpu: (Option<f64>, Option<f64>, Option<f64>) = (None, None, None);
    let mut cached_gpu_name: Option<String> = snap.lock().ok().and_then(|g| g.gpu_name.clone());
    let mut gpu_name_probed = cached_gpu_name.is_some();
    let mut cached_pmic_w: Option<f64> = None;
    let mut cached_vc_temp: Option<f64> = None;
    let mut cached_vc_throttled: bool = false;
    let mut idle_ticks: u8 = 0;

    // Probe real GPU model name once in background if sysfs did not provide it.
    if !gpu_name_probed {
        if has_nvidia_smi {
            cached_gpu_name = read_nvidia_smi_gpu_name();
        }
        if cached_gpu_name.is_none() {
            cached_gpu_name = read_platform_gpu_name_once();
        }
        gpu_name_probed = true;
    }

    // Short initial delay so first CPU/RAPL delta arrives quickly after launch.
    thread::sleep(Duration::from_millis(350));

    loop {
        let now_ms = epoch_ms();
        let fast_mode = now_ms < fast_until_ms.load(Ordering::Relaxed);
        if !fast_mode && idle_ticks > 0 && idle_ticks < 4 {
            idle_ticks += 1;
            thread::sleep(Duration::from_millis(500));
            continue;
        }
        idle_ticks = 1;

        let run_slow_subprocs = last_slow_probe
            .map(|t| t.elapsed() >= Duration::from_secs(2))
            .unwrap_or(true);

        let cpu_pct = {
            #[cfg(target_os = "linux")]
            {
                let cur = read_proc_stat_totals();
                let pct = match (prev_cpu, cur) {
                    (Some((pt, pi)), Some((ct, ci))) => {
                        let dt = ct.saturating_sub(pt);
                        let di = ci.saturating_sub(pi);
                        if dt > 0 {
                            ((dt.saturating_sub(di)) as f64 * 100.0 / dt as f64).clamp(0.0, 100.0)
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                };
                prev_cpu = cur;
                pct
            }
            #[cfg(target_os = "macos")]
            {
                let _ = &mut prev_cpu;
                read_macos_cpu_pct().unwrap_or(0.0)
            }
            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            {
                let _ = &mut prev_cpu;
                0.0
            }
        };

        let core_freqs = read_per_core_freqs();
        let mem = read_mem_info();
        let batt = read_battery_info();
        let cpu_epp = read_cpu_epp();

        let mut temp_c = read_sysfs_temp_c();
        if has_vcgencmd && run_slow_subprocs {
            if temp_c.is_none() {
                cached_vc_temp = read_vcgencmd_temp_c();
            }
            cached_vc_throttled = read_vcgencmd_throttled();
        }
        if temp_c.is_none() && has_vcgencmd {
            temp_c = cached_vc_temp;
        }

        let mut power_w: Option<f64> = None;
        let mut power_source = String::new();

        // 1. Intel/AMD RAPL energy counter delta
        if let Some(ref rp) = rapl_path {
            if let Some(cur_uj) = read_u64_file(rp) {
                let now = Instant::now();
                if let Some((prev_uj, prev_t)) = prev_rapl {
                    let dt = now.duration_since(prev_t).as_secs_f64();
                    if dt >= 0.15 {
                        let delta_uj = if cur_uj >= prev_uj {
                            cur_uj - prev_uj
                        } else if let Some(max_uj) = rapl_max_uj {
                            max_uj.saturating_sub(prev_uj).saturating_add(cur_uj)
                        } else {
                            0
                        };
                        let watts = (delta_uj as f64) / (dt * 1_000_000.0);
                        if (0.05..=1000.0).contains(&watts) {
                            power_w = Some(watts);
                            power_source = "rapl".into();
                        }
                    }
                }
                prev_rapl = Some((cur_uj, now));
            }
        }

        // 2. Raspberry Pi 5 PMIC ADC rail sum
        if power_w.is_none() && has_vcgencmd {
            if run_slow_subprocs {
                cached_pmic_w = read_pi5_pmic_power_w();
            }
            if let Some(w) = cached_pmic_w {
                power_w = Some(w);
                power_source = "pmic".into();
            }
        }

        // 3. Laptop battery discharge power fallback (Linux sysfs)
        if power_w.is_none() {
            if let Some(w) = batt.battery_watts {
                power_w = Some(w);
                power_source = "battery".into();
            }
        }

        // 4. NVIDIA GPU telemetry (optional, throttled to >=2s so fast 500ms ticks stay <0.2% CPU)
        if has_nvidia_smi && run_slow_subprocs {
            cached_gpu = read_nvidia_smi();
            if !gpu_name_probed || cached_gpu_name.is_none() {
                cached_gpu_name = read_nvidia_smi_gpu_name();
                gpu_name_probed = true;
            }
        }
        if run_slow_subprocs {
            last_slow_probe = Some(Instant::now());
        }
        let (gpu_power_w, gpu_temp_c, gpu_util_pct) = cached_gpu;
        if power_w.is_none() {
            if let Some(gw) = gpu_power_w {
                power_w = Some(gw);
                power_source = "nvidia-smi".into();
            }
        }
        if temp_c.is_none() {
            temp_c = gpu_temp_c;
        }
        let thermal_throttled = cached_vc_throttled
            || temp_c.map(|t| t >= THERMAL_THROTTLE_C).unwrap_or(false);

        if let Ok(mut guard) = snap.lock() {
            guard.cpu_pct = cpu_pct;
            guard.core_freqs = core_freqs;
            guard.gpu_name = cached_gpu_name.clone();
            guard.ram_total_mib = mem.ram_total_mib;
            guard.ram_avail_mib = mem.ram_avail_mib;
            guard.ram_used_mib = mem.ram_used_mib;
            guard.swap_total_mib = mem.swap_total_mib;
            guard.swap_used_mib = mem.swap_used_mib;
            guard.zram_used_mib = mem.zram_used_mib;
            guard.zram_active = mem.zram_active;
            guard.temp_c = temp_c;
            guard.thermal_throttled = thermal_throttled;
            guard.power_w = power_w;
            guard.power_source = power_source;
            guard.gpu_power_w = gpu_power_w;
            guard.gpu_temp_c = gpu_temp_c;
            guard.gpu_util_pct = gpu_util_pct;
            guard.battery_pct = batt.battery_pct;
            guard.is_charging = batt.is_charging;
            guard.battery_temp_c = batt.battery_temp_c;
            guard.battery_watts = batt.battery_watts;
            guard.cpu_epp = cpu_epp;
            guard.updated_at = Instant::now();
        }

        thread::sleep(Duration::from_millis(480));
    }
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

#[allow(dead_code)]
fn read_i64_file(path: &Path) -> Option<i64> {
    fs::read_to_string(path).ok()?.trim().parse::<i64>().ok()
}

/// Reads per-core live CPU frequencies in MHz from Linux sysfs `cpufreq`
/// (with `/proc/cpuinfo` fallback on systems/VMs without cpufreq).
pub fn read_per_core_freqs() -> Vec<CoreFreq> {
    #[cfg(target_os = "linux")]
    {
        let mut out: Vec<CoreFreq> = Vec::new();
        if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
            let mut cpu_dirs: Vec<(u32, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        if let Ok(idx) = rest.parse::<u32>() {
                            cpu_dirs.push((idx, entry.path()));
                        }
                    }
                }
            }
            cpu_dirs.sort_by_key(|(idx, _)| *idx);
            for (core, dir) in cpu_dirs {
                let cpufreq = dir.join("cpufreq");
                let cur_khz = read_u64_file(&cpufreq.join("scaling_cur_freq"))
                    .or_else(|| read_u64_file(&cpufreq.join("cpuinfo_cur_freq")));
                let Some(cur_khz) = cur_khz else { continue };
                let scaling_max_khz = read_u64_file(&cpufreq.join("scaling_max_freq"));
                let max_khz = read_u64_file(&cpufreq.join("cpuinfo_max_freq"))
                    .or(scaling_max_khz)
                    .unwrap_or(cur_khz)
                    .max(cur_khz);
                let cur_mhz = (cur_khz / 1000) as u32;
                let max_mhz = ((max_khz / 1000) as u32).max(cur_mhz.max(1));
                let scaling_max_mhz = scaling_max_khz
                    .map(|k| (k / 1000) as u32)
                    .filter(|m| *m > 0)
                    .unwrap_or(max_mhz);
                let pct = ((cur_mhz as f64 / max_mhz as f64) * 100.0).clamp(0.0, 100.0);
                out.push(CoreFreq {
                    core,
                    cur_mhz,
                    max_mhz,
                    scaling_max_mhz,
                    pct: (pct * 10.0).round() / 10.0,
                });
            }
        }
        if !out.is_empty() {
            return out;
        }
        // Fallback: parse `cpu MHz` lines from /proc/cpuinfo
        if let Ok(raw) = fs::read_to_string("/proc/cpuinfo") {
            let mut mhzs: Vec<u32> = Vec::new();
            for line in raw.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("cpu mhz") {
                        if let Ok(f) = v.trim().parse::<f64>() {
                            if f > 0.0 {
                                mhzs.push(f.round() as u32);
                            }
                        }
                    }
                }
            }
            let max_mhz = mhzs.iter().copied().max().unwrap_or(1000).max(1);
            for (idx, cur_mhz) in mhzs.into_iter().enumerate() {
                let pct = ((cur_mhz as f64 / max_mhz as f64) * 100.0).clamp(0.0, 100.0);
                out.push(CoreFreq {
                    core: idx as u32,
                    cur_mhz,
                    max_mhz,
                    scaling_max_mhz: max_mhz,
                    pct: (pct * 10.0).round() / 10.0,
                });
            }
        }
        out
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

fn read_proc_stat_totals() -> Option<(u64, u64)> {
    let raw = fs::read_to_string("/proc/stat").ok()?;
    let line = raw.lines().next()?;
    if !line.starts_with("cpu ") {
        return None;
    }
    let vals: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|s| s.parse::<u64>().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
    let total: u64 = vals.iter().take(8).sum();
    Some((total, idle))
}

struct MemStats {
    ram_total_mib: u64,
    ram_avail_mib: u64,
    ram_used_mib: u64,
    swap_total_mib: u64,
    swap_used_mib: u64,
    zram_used_mib: u64,
    zram_active: bool,
}

fn read_mem_info() -> MemStats {
    #[cfg(target_os = "linux")]
    {
        let mut mem_total_kb = 0u64;
        let mut mem_avail_kb = 0u64;
        let mut mem_free_kb = 0u64;
        let mut swap_total_kb = 0u64;
        let mut swap_free_kb = 0u64;
        if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
            for line in raw.lines() {
                if let Some((k, rest)) = line.split_once(':') {
                    let val = rest
                        .split_whitespace()
                        .next()
                        .and_then(|n| n.parse::<u64>().ok())
                        .unwrap_or(0);
                    match k {
                        "MemTotal" => mem_total_kb = val,
                        "MemAvailable" => mem_avail_kb = val,
                        "MemFree" => mem_free_kb = val,
                        "SwapTotal" => swap_total_kb = val,
                        "SwapFree" => swap_free_kb = val,
                        _ => {}
                    }
                }
            }
        }
        if mem_avail_kb == 0 {
            mem_avail_kb = mem_free_kb;
        }
        let mut zram_used_kb = 0u64;
        let mut zram_active = false;
        if let Ok(swaps) = fs::read_to_string("/proc/swaps") {
            for line in swaps.lines().skip(1) {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 4 && cols[0].to_ascii_lowercase().contains("zram") {
                    zram_active = true;
                    zram_used_kb += cols[3].parse::<u64>().unwrap_or(0);
                }
            }
        }
        let ram_total_mib = mem_total_kb / 1024;
        let ram_avail_mib = mem_avail_kb / 1024;
        let ram_used_mib = ram_total_mib.saturating_sub(ram_avail_mib);
        let swap_total_mib = swap_total_kb / 1024;
        let swap_used_mib = swap_total_kb.saturating_sub(swap_free_kb) / 1024;
        MemStats {
            ram_total_mib,
            ram_avail_mib,
            ram_used_mib,
            swap_total_mib,
            swap_used_mib,
            zram_used_mib: zram_used_kb / 1024,
            zram_active,
        }
    }
    #[cfg(target_os = "macos")]
    {
        let total_bytes = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .unwrap_or(0);
        let ram_total_mib = total_bytes / (1024 * 1024);
        let mut avail_mib = 0u64;
        if let Ok(o) = Command::new("vm_stat").output() {
            let txt = String::from_utf8_lossy(&o.stdout);
            let mut page_size = 4096u64;
            let mut free_pages = 0u64;
            for line in txt.lines() {
                if line.contains("page size of") {
                    if let Some(n) = line
                        .split("page size of")
                        .nth(1)
                        .and_then(|s| s.split_whitespace().next())
                        .and_then(|n| n.parse::<u64>().ok())
                    {
                        page_size = n;
                    }
                } else if line.starts_with("Pages free:")
                    || line.starts_with("Pages inactive:")
                    || line.starts_with("Pages speculative:")
                {
                    if let Some(n) = line
                        .split(':')
                        .nth(1)
                        .map(|s| s.trim().trim_end_matches('.'))
                        .and_then(|n| n.parse::<u64>().ok())
                    {
                        free_pages += n;
                    }
                }
            }
            avail_mib = (free_pages.saturating_mul(page_size)) / (1024 * 1024);
        }
        let mut swap_total_mib = 0u64;
        let mut swap_used_mib = 0u64;
        if let Ok(o) = Command::new("sysctl").args(["-n", "vm.swapusage"]).output() {
            let txt = String::from_utf8_lossy(&o.stdout);
            let parse_mb = |key: &str| -> u64 {
                txt.split(key)
                    .nth(1)
                    .and_then(|rest| rest.trim().split_whitespace().next())
                    .and_then(|tok| {
                        let t = tok.trim_end_matches('M');
                        t.parse::<f64>().ok().map(|v| v.max(0.0).round() as u64)
                    })
                    .unwrap_or(0)
            };
            swap_total_mib = parse_mb("total =");
            swap_used_mib = parse_mb("used =");
        }
        let ram_used_mib = ram_total_mib.saturating_sub(avail_mib);
        MemStats {
            ram_total_mib,
            ram_avail_mib: avail_mib,
            ram_used_mib,
            swap_total_mib,
            swap_used_mib,
            zram_used_mib: 0,
            zram_active: false,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        MemStats {
            ram_total_mib: 0,
            ram_avail_mib: 0,
            ram_used_mib: 0,
            swap_total_mib: 0,
            swap_used_mib: 0,
            zram_used_mib: 0,
            zram_active: false,
        }
    }
}

fn read_cpu_model_and_isa() -> (String, Vec<String>) {
    let mut model = String::new();
    let mut flags = Vec::new();
    let push_flag = |out: &mut Vec<String>, f: &str| {
        if !out.iter().any(|x| x == f) {
            out.push(f.to_string());
        }
    };

    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/cpuinfo") {
            let mut hw_fallback = String::new();
            for line in raw.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = v.trim();
                    if val.is_empty() {
                        continue;
                    }
                    match key {
                        "model name" | "Model" if model.is_empty() => {
                            model = val.to_string();
                        }
                        "Hardware" | "Processor" if hw_fallback.is_empty() => {
                            hw_fallback = val.to_string();
                        }
                        "flags" | "Features" => {
                            for tok in val.split_whitespace() {
                                match tok.to_ascii_lowercase().as_str() {
                                    "i8mm" => push_flag(&mut flags, "i8mm"),
                                    "asimddp" => push_flag(&mut flags, "asimddp"),
                                    "dotprod" => push_flag(&mut flags, "dotprod"),
                                    "avx2" => push_flag(&mut flags, "avx2"),
                                    "avx512f" | "avx512" => push_flag(&mut flags, "avx512"),
                                    "avx512_vnni" => push_flag(&mut flags, "avx512_vnni"),
                                    "avx_vnni" => push_flag(&mut flags, "avx_vnni"),
                                    "neon" | "asimd" => push_flag(&mut flags, "neon"),
                                    "sve" => push_flag(&mut flags, "sve"),
                                    "sve2" => push_flag(&mut flags, "sve2"),
                                    "fphp" | "asimdhp" | "f16c" => push_flag(&mut flags, "fp16"),
                                    "bf16" | "avx512_bf16" => push_flag(&mut flags, "bf16"),
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if model.is_empty() {
                model = hw_fallback;
            }
        }
        // Raspberry Pi device-tree model is often cleaner when /proc/cpuinfo lacks "model name".
        if model.is_empty() {
            if let Ok(dt) = fs::read_to_string("/proc/device-tree/model") {
                model = dt.trim_matches('\0').trim().to_string();
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(o) = Command::new("sysctl").args(["-n", "machdep.cpu.brand_string"]).output() {
            model = String::from_utf8_lossy(&o.stdout).trim().to_string();
        }
        let check_sysctl_1 = |k: &str| -> bool {
            Command::new("sysctl")
                .args(["-n", k])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "1")
                .unwrap_or(false)
        };
        if check_sysctl_1("hw.optional.neon") || std::env::consts::ARCH == "aarch64" {
            push_flag(&mut flags, "neon");
        }
        if check_sysctl_1("hw.optional.arm.FEAT_DotProd") {
            push_flag(&mut flags, "dotprod");
        }
        if check_sysctl_1("hw.optional.arm.FEAT_I8MM") {
            push_flag(&mut flags, "i8mm");
        }
        if check_sysctl_1("hw.optional.arm.FEAT_FP16") || check_sysctl_1("hw.optional.f16c") {
            push_flag(&mut flags, "fp16");
        }
        if check_sysctl_1("hw.optional.avx2_0") {
            push_flag(&mut flags, "avx2");
        }
        if check_sysctl_1("hw.optional.fma") {
            push_flag(&mut flags, "fma");
        }
        if check_sysctl_1("hw.optional.sse4_2") {
            push_flag(&mut flags, "sse4_2");
        }
        if check_sysctl_1("hw.optional.avx512f") {
            push_flag(&mut flags, "avx512");
        }
        if check_sysctl_1("hw.optional.avx512vnni") {
            push_flag(&mut flags, "avx512_vnni");
        }
    }

    if model.is_empty() {
        model = format!("{} CPU", std::env::consts::ARCH);
    }
    (model, flags)
}

#[cfg(target_os = "macos")]
fn read_macos_cpu_pct() -> Option<f64> {
    let o = Command::new("ps").args(["-A", "-o", "%cpu"]).output().ok()?;
    let txt = String::from_utf8_lossy(&o.stdout);
    let cores = thread::available_parallelism().map(|n| n.get() as f64).unwrap_or(4.0);
    let sum: f64 = txt
        .lines()
        .skip(1)
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .sum();
    Some((sum / cores).clamp(0.0, 100.0))
}

fn read_sysfs_temp_c() -> Option<f64> {
    let mut best: Option<(u8, f64)> = None;
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            let dir = entry.path();
            let Ok(raw_t) = fs::read_to_string(dir.join("temp")) else {
                continue;
            };
            let Ok(milli) = raw_t.trim().parse::<f64>() else {
                continue;
            };
            let c = if milli > 200.0 { milli / 1000.0 } else { milli };
            if !(5.0..=125.0).contains(&c) {
                continue;
            }
            let kind = fs::read_to_string(dir.join("type"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let prio = if kind.contains("x86_pkg")
                || kind.contains("cpu")
                || kind.contains("soc")
                || kind.contains("k10temp")
                || kind.contains("coretemp")
            {
                3
            } else if kind.contains("acpitz") || kind.contains("tctl") || kind.contains("tdie") {
                2
            } else {
                1
            };
            if best.map(|(bp, bv)| prio > bp || (prio == bp && c > bv)).unwrap_or(true) {
                best = Some((prio, c));
            }
        }
    }
    if let Some((_, c)) = best {
        return Some(c);
    }

    // Fallback: /sys/class/hwmon/hwmon*/temp*_input
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let dir = entry.path();
            let hw_name = fs::read_to_string(dir.join("name"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let prio = if hw_name.contains("k10temp")
                || hw_name.contains("coretemp")
                || hw_name.contains("zenpower")
                || hw_name.contains("cpu")
            {
                3
            } else if hw_name.contains("amdgpu") || hw_name.contains("nouveau") {
                2
            } else {
                1
            };
            if let Ok(raw_t) = fs::read_to_string(dir.join("temp1_input")) {
                if let Ok(milli) = raw_t.trim().parse::<f64>() {
                    let c = if milli > 200.0 { milli / 1000.0 } else { milli };
                    if (5.0..=125.0).contains(&c)
                        && best.map(|(bp, bv)| prio > bp || (prio == bp && c > bv)).unwrap_or(true)
                    {
                        best = Some((prio, c));
                    }
                }
            }
        }
    }
    best.map(|(_, c)| c)
}

fn read_vcgencmd_temp_c() -> Option<f64> {
    let o = Command::new("vcgencmd").arg("measure_temp").output().ok()?;
    if !o.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&o.stdout);
    // Format: temp=48.2'C
    let after = s.split('=').nth(1)?;
    let num_str: String = after
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let v = num_str.parse::<f64>().ok()?;
    if (5.0..=125.0).contains(&v) { Some(v) } else { None }
}

fn find_readable_rapl_path() -> Option<PathBuf> {
    let direct = [
        "/sys/class/powercap/intel-rapl:0/energy_uj",
        "/sys/class/powercap/intel-rapl-mmio:0/energy_uj",
    ];
    for p in direct {
        let pb = PathBuf::from(p);
        if read_u64_file(&pb).is_some() {
            return Some(pb);
        }
    }
    if let Ok(entries) = fs::read_dir("/sys/class/powercap") {
        for e in entries.flatten() {
            let dir = e.path();
            let ej = dir.join("energy_uj");
            if read_u64_file(&ej).is_some() {
                let name = fs::read_to_string(dir.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if name.starts_with("package") || name.contains("socket") {
                    return Some(ej);
                }
            }
        }
    }
    None
}

fn read_pi5_pmic_power_w() -> Option<f64> {
    let o = Command::new("vcgencmd").arg("pmic_read_adc").output().ok()?;
    if !o.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&o.stdout);
    let mut amps: HashMap<String, f64> = HashMap::new();
    let mut volts: HashMap<String, f64> = HashMap::new();
    for line in txt.lines() {
        let mut parts = line.split_whitespace();
        let Some(label) = parts.next() else { continue };
        let Some(val_part) = parts.next() else { continue };
        let Some((_, rhs)) = val_part.split_once('=') else { continue };
        let num_str: String = rhs
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
            .collect();
        let Ok(val) = num_str.parse::<f64>() else { continue };
        if let Some(rail) = label.strip_suffix("_A") {
            amps.insert(rail.to_string(), val);
        } else if let Some(rail) = label.strip_suffix("_V") {
            volts.insert(rail.to_string(), val);
        }
    }
    let mut total_w = 0.0f64;
    let mut matched = 0usize;
    for (rail, a) in amps {
        if let Some(v) = volts.get(&rail) {
            let p = a * (*v);
            if p >= 0.0 {
                total_w += p;
                matched += 1;
            }
        }
    }
    if matched > 0 && (0.1..=100.0).contains(&total_w) {
        Some(total_w)
    } else {
        None
    }
}

#[derive(Debug, Default, Clone)]
struct BatteryInfo {
    battery_pct: Option<f64>,
    is_charging: Option<bool>,
    battery_temp_c: Option<f64>,
    battery_watts: Option<f64>,
}

fn is_generic_dmi_placeholder(raw: &str) -> bool {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || s.len() <= 1 {
        return true;
    }
    const GENERIC: &[&str] = &[
        "to be filled",
        "default string",
        "system product name",
        "system manufacturer",
        "system version",
        "base board",
        "not specified",
        "not available",
        "not applicable",
        "unknown",
        "none",
        "n/a",
        "o.e.m.",
        "oem",
        "invalid",
        "chassis",
        "000000",
        "123456",
        "empty",
    ];
    GENERIC.iter().any(|g| s == *g || s.contains(g))
}

/// Strictly anonymous hardware device model (NEVER hostname, serial, or UUID).
pub fn read_device_model() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        // 1. Device-tree model (Raspberry Pi 5, ARM64 SBCs)
        for dt_path in ["/proc/device-tree/model", "/sys/firmware/devicetree/base/model"] {
            if let Ok(raw) = fs::read_to_string(dt_path) {
                let clean = raw.replace('\0', " ").trim().to_string();
                if !clean.is_empty() && !is_generic_dmi_placeholder(&clean) {
                    return Some(clean);
                }
            }
        }
        // 2. DMI sys_vendor + product_name (skip generic placeholders, NEVER hostname!)
        let read_dmi = |name: &str| -> Option<String> {
            let p = Path::new("/sys/class/dmi/id").join(name);
            let raw = fs::read_to_string(p).ok()?;
            let clean = raw.replace('\0', " ").trim().to_string();
            if is_generic_dmi_placeholder(&clean) {
                None
            } else {
                Some(clean)
            }
        };
        let vendor = read_dmi("sys_vendor").or_else(|| read_dmi("board_vendor"));
        let product = read_dmi("product_name").or_else(|| read_dmi("board_name"));
        match (vendor, product) {
            (Some(v), Some(p)) => {
                if p.to_ascii_lowercase().starts_with(&v.to_ascii_lowercase()) {
                    Some(p)
                } else {
                    Some(format!("{} {}", v, p))
                }
            }
            (None, Some(p)) => Some(p),
            _ => None,
        }
    }
    #[cfg(target_os = "macos")]
    {
        let o = Command::new("sysctl").args(["-n", "hw.model"]).output().ok()?;
        if !o.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
    #[cfg(target_os = "windows")]
    {
        let reg_val = |value_name: &str| -> Option<String> {
            let o = Command::new("reg")
                .args([
                    "query",
                    r"HKLM\HARDWARE\DESCRIPTION\System\BIOS",
                    "/v",
                    value_name,
                ])
                .output()
                .ok()?;
            if !o.status.success() {
                return None;
            }
            let txt = String::from_utf8_lossy(&o.stdout);
            for line in txt.lines() {
                if line.contains(value_name) && line.contains("REG_SZ") {
                    if let Some((_, val)) = line.split_once("REG_SZ") {
                        let clean = val.trim().to_string();
                        if !is_generic_dmi_placeholder(&clean) {
                            return Some(clean);
                        }
                    }
                }
            }
            None
        };
        let vendor = reg_val("SystemManufacturer");
        let product = reg_val("SystemProductName");
        match (vendor, product) {
            (Some(v), Some(p)) => {
                if p.to_ascii_lowercase().starts_with(&v.to_ascii_lowercase()) {
                    Some(p)
                } else {
                    Some(format!("{} {}", v, p))
                }
            }
            (None, Some(p)) => Some(p),
            _ => None,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

fn clean_kernel_release(raw: &str) -> String {
    let head = raw.trim().split('-').next().unwrap_or("").trim();
    let mut parts: Vec<&str> = Vec::new();
    for seg in head.split('.') {
        if !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()) {
            parts.push(seg);
            if parts.len() == 2 {
                break;
            }
        } else {
            break;
        }
    }
    parts.join(".")
}

/// Strictly anonymous OS/kernel version string (e.g. `"Linux 6.18 aarch64"`, NEVER hostname/username).
pub fn read_os_version() -> String {
    let arch = std::env::consts::ARCH;
    #[cfg(target_os = "linux")]
    {
        let os_type = fs::read_to_string("/proc/sys/kernel/ostype")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric()))
            .unwrap_or_else(|| "Linux".to_string());
        let rel = fs::read_to_string("/proc/sys/kernel/osrelease")
            .ok()
            .map(|s| clean_kernel_release(&s))
            .unwrap_or_default();
        if rel.is_empty() {
            format!("{} {}", os_type, arch)
        } else {
            format!("{} {} {}", os_type, rel, arch)
        }
    }
    #[cfg(target_os = "macos")]
    {
        let ver = Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| clean_kernel_release(&String::from_utf8_lossy(&o.stdout)))
            .unwrap_or_default();
        if ver.is_empty() {
            format!("macOS {}", arch)
        } else {
            format!("macOS {} {}", ver, arch)
        }
    }
    #[cfg(target_os = "windows")]
    {
        format!("Windows {}", arch)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        format!("{} {}", std::env::consts::OS, arch)
    }
}

fn read_sysfs_gpu_name() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        // 1. NVIDIA kernel driver procfs (zero subprocess; reads ONLY Model line, never UUID)
        if let Ok(entries) = fs::read_dir("/proc/driver/nvidia/gpus") {
            for entry in entries.flatten() {
                let info = entry.path().join("information");
                if let Ok(raw) = fs::read_to_string(info) {
                    for line in raw.lines() {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("model") {
                                let name = v.trim().to_string();
                                if !name.is_empty() {
                                    return Some(name);
                                }
                            }
                        }
                    }
                }
            }
        }
        // 2. Raspberry Pi / ARM SBC VideoCore V3D / Mali device-tree check
        if let Ok(dt) = fs::read_to_string("/proc/device-tree/model") {
            let dt_low = dt.to_ascii_lowercase();
            if dt_low.contains("raspberry pi 5") {
                return Some("Broadcom VideoCore VII (V3D 7.1)".to_string());
            } else if dt_low.contains("raspberry pi 4") {
                return Some("Broadcom VideoCore VI (V3D 4.2)".to_string());
            }
        }
        // 3. DRM sysfs product_name or PCI vendor label
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            let mut fallback_vendor: Option<String> = None;
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let dev = entry.path().join("device");
                if let Ok(pn) = fs::read_to_string(dev.join("product_name")) {
                    let clean = pn.replace('\0', " ").trim().to_string();
                    if !clean.is_empty() && !is_generic_dmi_placeholder(&clean) {
                        return Some(clean);
                    }
                }
                if fallback_vendor.is_none() {
                    if let Ok(v) = fs::read_to_string(dev.join("vendor")) {
                        let v_trim = v.trim().to_ascii_lowercase();
                        fallback_vendor = match v_trim.as_str() {
                            "0x10de" => Some("NVIDIA GPU".to_string()),
                            "0x1002" => Some("AMD Radeon GPU".to_string()),
                            "0x8086" => Some("Intel Graphics".to_string()),
                            _ => None,
                        };
                    }
                }
            }
            if fallback_vendor.is_some() {
                return fallback_vendor;
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn read_nvidia_smi_gpu_name() -> Option<String> {
    let o = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !o.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&o.stdout);
    txt.lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .map(|s| s.to_string())
}

fn read_platform_gpu_name_once() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let o = Command::new("system_profiler")
            .arg("SPDisplaysDataType")
            .output()
            .ok()?;
        if !o.status.success() {
            return None;
        }
        let txt = String::from_utf8_lossy(&o.stdout);
        for line in txt.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("chipset model") {
                    let clean = v.trim().to_string();
                    if !clean.is_empty() {
                        return Some(clean);
                    }
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Parses `vcgencmd get_throttled` output (e.g. `throttled=0x50004`) and returns true when any
/// active throttle bit is set: `0x2` (ARM freq capped), `0x4` (throttled), or `0x8` (soft temp limit).
fn parse_vcgencmd_throttled_mask(output: &str) -> bool {
    let Some((_, rhs)) = output.trim().split_once('=') else {
        return false;
    };
    let hex_str = rhs
        .trim()
        .strip_prefix("0x")
        .or_else(|| rhs.trim().strip_prefix("0X"))
        .unwrap_or(rhs.trim());
    let Ok(mask) = u64::from_str_radix(hex_str, 16) else {
        return false;
    };
    (mask & 0x0e) != 0
}

fn read_vcgencmd_throttled() -> bool {
    let Ok(o) = Command::new("vcgencmd").arg("get_throttled").output() else {
        return false;
    };
    if !o.status.success() {
        return false;
    }
    let s = String::from_utf8_lossy(&o.stdout);
    parse_vcgencmd_throttled_mask(&s)
}

fn normalize_battery_temp_c(raw: f64) -> Option<f64> {
    if !raw.is_finite() || raw <= 0.0 {
        return None;
    }
    let c = if raw > 2000.0 {
        raw / 1000.0
    } else if raw > 150.0 {
        raw / 10.0
    } else {
        raw
    };
    if (0.0..=90.0).contains(&c) {
        Some((c * 10.0).round() / 10.0)
    } else {
        None
    }
}

fn read_battery_info() -> BatteryInfo {
    #[allow(unused_mut)]
    let mut info = BatteryInfo::default();
    #[cfg(target_os = "linux")]
    {
        let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
            return info;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let low = name.to_ascii_lowercase();
            if !(name.starts_with("BAT") || low == "battery") {
                continue;
            }
            let dir = entry.path();
            if info.battery_pct.is_none() {
                if let Some(cap) = read_u64_file(&dir.join("capacity")) {
                    if cap <= 100 {
                        info.battery_pct = Some(cap as f64);
                    }
                }
            }
            if info.is_charging.is_none() {
                if let Ok(st) = fs::read_to_string(dir.join("status")) {
                    match st.trim().to_ascii_lowercase().as_str() {
                        "charging" => info.is_charging = Some(true),
                        "discharging" | "not charging" | "full" => info.is_charging = Some(false),
                        _ => {}
                    }
                }
            }
            if info.battery_temp_c.is_none() {
                if let Some(t_raw) = read_i64_file(&dir.join("temp")) {
                    info.battery_temp_c = normalize_battery_temp_c(t_raw as f64);
                }
            }
            if info.battery_watts.is_none() {
                if let Some(uw) = read_u64_file(&dir.join("power_now")) {
                    let w = uw as f64 / 1_000_000.0;
                    if (0.05..=250.0).contains(&w) {
                        info.battery_watts = Some(w);
                    }
                } else if let (Some(ua), Some(uv)) = (
                    read_i64_file(&dir.join("current_now")).map(|v| v.unsigned_abs()),
                    read_u64_file(&dir.join("voltage_now")),
                ) {
                    let w = (ua as f64 * uv as f64) / 1_000_000_000_000.0;
                    if (0.05..=250.0).contains(&w) {
                        info.battery_watts = Some(w);
                    }
                }
            }
            if info.battery_pct.is_some() {
                break;
            }
        }
    }
    info
}

fn read_nvidia_smi() -> (Option<f64>, Option<f64>, Option<f64>) {
    let Ok(o) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=power.draw,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (None, None, None);
    };
    if !o.status.success() {
        return (None, None, None);
    }
    let txt = String::from_utf8_lossy(&o.stdout);
    let mut sum_w = 0.0f64;
    let mut has_w = false;
    let mut max_t: Option<f64> = None;
    let mut max_u: Option<f64> = None;
    for line in txt.lines() {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if cols.len() >= 3 {
            if let Ok(w) = cols[0].parse::<f64>() {
                if w >= 0.0 {
                    sum_w += w;
                    has_w = true;
                }
            }
            if let Ok(t) = cols[1].parse::<f64>() {
                if (5.0..=125.0).contains(&t) {
                    max_t = Some(max_t.map(|prev| prev.max(t)).unwrap_or(t));
                }
            }
            if let Ok(u) = cols[2].parse::<f64>() {
                if (0.0..=100.0).contains(&u) {
                    max_u = Some(max_u.map(|prev| prev.max(u)).unwrap_or(u));
                }
            }
        }
    }
    (if has_w { Some(sum_w) } else { None }, max_t, max_u)
}

/// Detects whether this host is a laptop / portable machine (zero subprocesses on Linux).
/// Honors `QUANTA_LAPTOP_GUARD=1|0` override for testing and power users.
pub fn detect_is_laptop() -> bool {
    if let Ok(v) = std::env::var("QUANTA_LAPTOP_GUARD") {
        let low = v.trim().to_ascii_lowercase();
        if low == "0" || low == "off" || low == "false" {
            return false;
        }
        if low == "1" || low == "on" || low == "true" {
            return true;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = fs::read_dir("/sys/class/power_supply") {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().starts_with("BAT") {
                    return true;
                }
            }
        }
        if let Ok(raw) = fs::read_to_string("/sys/class/dmi/id/chassis_type") {
            if let Ok(chassis) = raw.trim().parse::<u32>() {
                if matches!(chassis, 8 | 9 | 10 | 11 | 14 | 30 | 31 | 32) {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("sysctl")
            .args(["-n", "hw.model"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .to_ascii_lowercase()
                    .contains("macbook")
            })
            .unwrap_or(false)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        false
    }
}

/// Reads Linux cpufreq Energy Performance Preference (e.g. `performance`, `balance_performance`,
/// `balance_power`, `power`) with zero subprocess overhead.
pub fn read_cpu_epp() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        for p in [
            "/sys/devices/system/cpu/cpufreq/policy0/energy_performance_preference",
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
        ] {
            if let Ok(s) = fs::read_to_string(p) {
                let t = s.trim().to_string();
                if !t.is_empty() {
                    return Some(t);
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Fast instant RSS reading in MiB for either the current process (`None`) or a specific PID (`Some(pid)`).
pub fn read_proc_rss_mib(pid: Option<u32>) -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let path = match pid {
            Some(p) => format!("/proc/{}/status", p),
            None => "/proc/self/status".to_string(),
        };
        let raw = fs::read_to_string(path).ok()?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb = rest.split_whitespace().next()?.parse::<f64>().ok()?;
                return Some(((kb / 1024.0) * 10.0).round() / 10.0);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let target_pid = pid.unwrap_or_else(std::process::id);
        let o = Command::new("ps")
            .args(["-o", "rss=", "-p", &target_pid.to_string()])
            .output()
            .ok()?;
        let kb = String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().ok()?;
        Some(((kb / 1024.0) * 10.0).round() / 10.0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = pid;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_snapshot_encodes_core_freqs_and_gb_ram() {
        let mon = TelemetryMonitor::start(false);
        mon.mark_fast_mode();
        let snap = mon.snapshot();
        let obj = Json::obj(snap.to_json_entries()).encode();
        assert!(obj.contains("\"core_freqs\":["));
        assert!(obj.contains("\"cpu_freqs_mhz\":["));
        assert!(obj.contains("\"cpu_max_cap_mhz\":["));
        assert!(obj.contains("\"ram_used_gb\":"));
        assert!(obj.contains("\"ram_total_gb\":"));
        assert!(obj.contains("\"ram_avail_gb\":"));
        assert!(obj.contains("\"swap_used_mb\":"));
        assert!(obj.contains("\"swap_used_mib\":"));
        assert!(obj.contains("\"device_model\":"));
        assert!(obj.contains("\"os_version\":"));
        assert!(obj.contains("\"gpu_name\":"));
        assert!(obj.contains("\"thermal_throttled\":"));
        assert!(obj.contains("\"battery_pct\":"));
        assert!(obj.contains("\"is_charging\":"));
        assert!(obj.contains("\"battery_temp_c\":"));
        assert!(obj.contains("\"battery_watts\":"));
        assert!(obj.contains("\"is_laptop\":"));
        assert!(obj.contains("\"cpu_epp\":"));
        assert!(!snap.os_version.is_empty());
        #[cfg(target_os = "linux")]
        {
            assert!(!snap.core_freqs.is_empty());
            for cf in &snap.core_freqs {
                assert!(cf.max_mhz >= cf.cur_mhz);
                assert!(cf.scaling_max_mhz > 0);
                assert!((0.0..=100.0).contains(&cf.pct));
            }
            assert!(obj.contains("\"scaling_max_mhz\":"));
        }
    }

    #[test]
    fn telemetry_helpers_parse_vcgencmd_dmi_kernel_and_battery_cleanly() {
        assert!(is_generic_dmi_placeholder("To be filled by O.E.M."));
        assert!(is_generic_dmi_placeholder("System Product Name"));
        assert!(is_generic_dmi_placeholder("Default string"));
        assert!(!is_generic_dmi_placeholder("Raspberry Pi 5 Model B Rev 1.1"));
        assert!(!is_generic_dmi_placeholder("ThinkPad X1 Carbon Gen 11"));

        assert_eq!(clean_kernel_release("6.18.3-rpt-rpi-2712"), "6.18");
        assert_eq!(clean_kernel_release("7.0.0-44-generic\n"), "7.0");
        assert_eq!(clean_kernel_release("15.4"), "15.4");

        // Active bits: 0x2 (arm freq capped), 0x4 (throttled), 0x8 (soft temp limit).
        // Historical bits (0x50000) must NOT trigger active throttling.
        assert!(!parse_vcgencmd_throttled_mask("throttled=0x0"));
        assert!(!parse_vcgencmd_throttled_mask("throttled=0x50000"));
        assert!(parse_vcgencmd_throttled_mask("throttled=0x2"));
        assert!(parse_vcgencmd_throttled_mask("throttled=0x4"));
        assert!(parse_vcgencmd_throttled_mask("throttled=0x8"));
        assert!(parse_vcgencmd_throttled_mask("throttled=0x50004"));

        assert_eq!(normalize_battery_temp_c(312.0), Some(31.2));
        assert_eq!(normalize_battery_temp_c(31200.0), Some(31.2));
        assert_eq!(normalize_battery_temp_c(28.5), Some(28.5));
        assert_eq!(normalize_battery_temp_c(0.0), None);
        assert_eq!(normalize_battery_temp_c(120000.0), None);
    }
}
