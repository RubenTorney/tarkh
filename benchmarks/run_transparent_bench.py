#!/usr/bin/env python3
"""
Tarkh Open & Reproducible Benchmark Protocol (v1.0)
===================================================
Zero-dependency, single-command benchmark harness designed for radical transparency:
  1. Discloses full hardware, OS, kernel, CPU clocks, governor, RAM/swap, temp,
     throttled status, git SHA, binary SHA256, and model/drafter SHA256.
  2. Strictly separates prefill (pp tok/s) from decode (tg tok/s) and NEVER counts
     rejected draft tokens. Reports BOTH Run 1 (cold) and Run 2 (warm).
  3. Explicitly separates Pure Plain B=1 (NO spec, NO suffix lookup), KV precision
     (K8V8 vs K8V4+QSA64), Lossless 0-ULP Speculative (MTP / DFlash2), and optional
     Approximate Turbo modes.
  4. Uses 4 diverse, non-repetitive real-world workloads (128 output tokens each) +
     unique non-repetitive C++20 source-code multi-context prompts (128..8192 tok)
     with an embedded 3-field Needle-in-a-Haystack factual recall gate.
  5. Emits machine-readable JSON + copy-paste Markdown report ready for GitHub
     Issue / PR submission to support continuous engine optimization.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import re
import subprocess
import sys
import time
from pathlib import Path


PROTOCOL_VERSION = "2.0.0"

# ============================================================================
# Suite A: 4 Diverse, Non-Repetitive Workloads (Zero Reward Hacking)
# ============================================================================
WORKLOADS_A = [
    {
        "id": "W1_prose",
        "name": "Hard Technical Prose (p99 Queueing Theory)",
        "lang": "en",
        "latin_ok": True,
        "prompt": (
            "Explain why tail latency at p99 degrades disproportionately when a "
            "distributed storage cluster transitions from 70% to 92% utilization, "
            "and describe two queueing-theory mitigations with concrete trade-offs."
        ),
    },
    {
        "id": "W2_code",
        "name": "Real Systems Code (Python Token Bucket)",
        "lang": "en",
        "latin_ok": True,
        "prompt": (
            "Write a self-contained Python 3 class implementing a thread-safe "
            "token-bucket rate limiter with monotonic clock refill, burst capacity, "
            "non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods."
        ),
    },
    {
        "id": "W3_json",
        "name": "Structured JSON Extraction (Incident Report)",
        "lang": "en",
        "latin_ok": True,
        "prompt": (
            "Extract all metrics from this incident report into a single valid JSON object "
            "with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations "
            "(array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to "
            "842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool "
            "exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled "
            "circuit breaking."
        ),
    },
    {
        "id": "W4_fr",
        "name": "Multilingual Technical Prose (French, --codec full)",
        "lang": "fr",
        "latin_ok": False,
        "prompt": (
            "Explique en francais pourquoi la bande passante memoire limite la vitesse de "
            "decodage d'un modele de langage local sur Raspberry Pi 5, et comment le decodage "
            "speculatif amortit cette limite sans changer les tokens generes."
        ),
    },
]

NEEDLE_CODENAME = "ALPINE-KESTREL-7492"
NEEDLE_RING_BYTES = "4194304"
NEEDLE_PORT = "18443"
NEEDLE_BLOCK = (
    f"\n// TARKH_BENCHMARK_AUDIT_RECORD: "
    f'deployment_codename = "{NEEDLE_CODENAME}", '
    f"max_ring_buffer_bytes = {NEEDLE_RING_BYTES}, "
    f"failover_port = {NEEDLE_PORT}\n"
)
NEEDLE_QUESTION = (
    "\n\nBased strictly on the source code and TARKH_BENCHMARK_AUDIT_RECORD above, "
    "state the exact deployment_codename, max_ring_buffer_bytes, and failover_port, "
    "then summarize in two concise sentences what the surrounding C++ code implements."
)


ADB_BIN = shutil.which("adb") or "/home/ruben/Android/Sdk/platform-tools/adb"
ADB_SERIAL = ""


def sh(cmd, timeout=15):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=timeout)
        return out.strip()
    except Exception:
        return ""


def target_sh(cmd, timeout=20):
    if ADB_SERIAL:
        try:
            p = subprocess.run(
                [ADB_BIN, "-s", ADB_SERIAL, "shell", cmd],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=timeout,
            )
            return p.stdout.strip()
        except Exception:
            return ""
    return sh(cmd, timeout=timeout)


def target_filesize(path):
    if not path:
        return 0
    if ADB_SERIAL:
        out = target_sh(f"stat -c %s {sh_quote(path)} 2>/dev/null || wc -c < {sh_quote(path)} 2>/dev/null")
        try:
            return int(out.strip().split()[0])
        except Exception:
            return 0
    return os.path.getsize(path) if os.path.isfile(path) else 0


def sha256_file(path, skip=False):
    if skip:
        return "skipped"
    if not path:
        return "missing"
    if ADB_SERIAL:
        fast = target_sh(f"sha256sum {sh_quote(path)} 2>/dev/null | awk '{{print $1}}'", timeout=300)
        return fast if len(fast) == 64 else "unavailable"
    if not os.path.isfile(path):
        return "missing"
    # Prefer native sha256sum for multi-GB files
    fast = sh(f"sha256sum {sh_quote(path)} 2>/dev/null | awk '{{print $1}}'", timeout=300)
    if len(fast) == 64:
        return fast
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sh_quote(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def collect_system_telemetry(repo_root):
    if ADB_SERIAL:
        model = target_sh("getprop ro.product.model")
        market = target_sh("getprop ro.product.marketname") or target_sh("getprop ro.product.vendor.marketname")
        soc = target_sh("getprop ro.soc.model") or target_sh("getprop ro.board.platform")
        and_rel = target_sh("getprop ro.build.version.release")
        dev_str = f"{market} ({model}, {soc})" if market else f"{model} ({soc})"
        t_raw = target_sh(
            "for z in /sys/class/thermal/thermal_zone*; do "
            "ty=$(cat $z/type 2>/dev/null); "
            "case \"$ty\" in *cpu*|*soc*|*skin*|*battery*) echo \"$ty=$(cat $z/temp 2>/dev/null)\"; break;; esac; done"
        )
        temp_str = t_raw
        m_t = re.search(r"=(\d+)", t_raw)
        if m_t:
            v = int(m_t.group(1))
            temp_c = v / 1000.0 if v > 1000 else (v / 10.0 if v > 200 else float(v))
            temp_str = f"{temp_c:.1f}'C ({t_raw.split('=')[0]})"
        info = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "protocol_version": PROTOCOL_VERSION,
            "hostname": model or ADB_SERIAL,
            "os": f"Android {and_rel} (adb:{ADB_SERIAL})",
            "uname": target_sh("uname -a"),
            "arch": target_sh("uname -m") or "aarch64",
            "device_model": dev_str,
            "cpu_model": f"{soc} · cores={target_sh('cat /sys/devices/system/cpu/present')} · max_khz={target_sh('cat /sys/devices/system/cpu/cpu7/cpufreq/cpuinfo_max_freq 2>/dev/null')}",
            "governor": target_sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null") or "schedutil",
            "cur_khz": target_sh("cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq 2>/dev/null"),
            "temp": temp_str,
            "throttled": "android-thermal",
            "free_h": target_sh("free -h 2>/dev/null"),
            "mem_avail_mib": 0,
            "mem_total_mib": 0,
            "swap_used_mib": 0,
            "git_commit": sh(f"git -C {sh_quote(repo_root)} rev-parse --short HEAD 2>/dev/null"),
            "compiler": "Android NDK clang++ (armv8.2-a+dotprod+fp16+i8mm)",
        }
        meminfo = target_sh("cat /proc/meminfo 2>/dev/null")
    else:
        info = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "protocol_version": PROTOCOL_VERSION,
            "hostname": platform.node(),
            "os": platform.platform(),
            "uname": sh("uname -a"),
            "arch": platform.machine(),
            "device_model": sh("tr -d '\\0' < /proc/device-tree/model 2>/dev/null") or sh("cat /sys/devices/virtual/dmi/id/product_name 2>/dev/null") or platform.machine(),
            "cpu_model": sh("lscpu 2>/dev/null | grep -E 'Model name|CPU\\(s\\)|MHz' | tr '\\n' '; '"),
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null"),
            "cur_khz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null"),
            "temp": sh("vcgencmd measure_temp 2>/dev/null") or sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null"),
            "throttled": sh("vcgencmd get_throttled 2>/dev/null"),
            "free_h": sh("free -h 2>/dev/null"),
            "mem_avail_mib": 0,
            "mem_total_mib": 0,
            "swap_used_mib": 0,
            "git_commit": sh(f"git -C {sh_quote(repo_root)} rev-parse --short HEAD 2>/dev/null"),
            "compiler": sh("g++ --version 2>/dev/null | head -n 1"),
        }
        meminfo = sh("cat /proc/meminfo 2>/dev/null")
    for k, field in [("MemTotal", "mem_total_mib"), ("MemAvailable", "mem_avail_mib")]:
        m = re.search(rf"^{k}:\s+(\d+)\s+kB", meminfo, re.M)
        if m:
            info[field] = round(int(m.group(1)) / 1024.0, 1)
    mt = re.search(r"^SwapTotal:\s+(\d+)\s+kB", meminfo, re.M)
    mf = re.search(r"^SwapFree:\s+(\d+)\s+kB", meminfo, re.M)
    if mt and mf:
        info["swap_used_mib"] = round((int(mt.group(1)) - int(mf.group(1))) / 1024.0, 1)
    return info


def build_unique_corpus(repo_root):
    """Assemble unique, non-repetitive C++20/Markdown source text from quanta_core/ (supports up to 128K ctx)."""
    qc_dir = repo_root / "quanta_core"
    candidates = [
        qc_dir / "kv_store.hpp",
        qc_dir / "kernels.hpp",
        qc_dir / "qwen4exp.hpp",
        qc_dir / "nanbeige.hpp",
        qc_dir / "minicpm5.hpp",
        qc_dir / "inkling2.hpp",
        qc_dir / "http_server.hpp",
        qc_dir / "main.cpp",
        repo_root / "benchmarks" / "PROTOCOL.md",
    ]
    seen = set()
    ordered = []
    for p in candidates:
        if p.is_file():
            ordered.append(p)
            seen.add(p.resolve())
    if qc_dir.is_dir():
        for p in sorted(qc_dir.glob("*.hpp")) + sorted(qc_dir.glob("*.cpp")):
            if p.is_file() and p.resolve() not in seen:
                ordered.append(p)
                seen.add(p.resolve())
    chunks = []
    for p in ordered:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        chunks.append(f"\n// === FILE: {p.name} ===\n" + txt)
    full = "\n".join(chunks)
    if len(full) < 40000:
        raise RuntimeError(
            f"Unique source corpus too small ({len(full)} chars). Run from inside the tarkh repo root "
            "or pass --corpus-dir pointing to quanta_core/."
        )
    return full


def make_non_repetitive_ctx_prompt(corpus, target_tokens):
    """
    Slice a UNIQUE, non-repetitive segment (~3.25 chars/tok for C++ code) with the
    audit needle embedded at ~40% depth so no speculative drafter can exploit repetition.
    """
    # Reserve ~90 tokens for needle + question + chat template
    body_toks = max(48, target_tokens - 90)
    char_budget = int(body_toks * 3.25)
    body = corpus[:char_budget]
    split = int(len(body) * 0.40)
    # Snap split to nearest newline for clean readability
    nl = body.find("\n", split)
    if nl != -1 and nl < len(body) - 10:
        split = nl
    return (
        "Review the following unique C++20 source excerpt carefully.\n"
        + body[:split]
        + NEEDLE_BLOCK
        + body[split:]
        + NEEDLE_QUESTION
    )


def grade_needle(text):
    hits = {
        "codename": NEEDLE_CODENAME in text,
        "ring_bytes": NEEDLE_RING_BYTES in text,
        "failover_port": NEEDLE_PORT in text,
    }
    return sum(1 for v in hits.values() if v), hits


def parse_quanta_output(stdout_text):
    stdout_text = stdout_text.replace("\r\n", "\n")
    rec = {"loaded_lines": [], "runs": [], "output_text": ""}
    lines = stdout_text.splitlines()
    for l in lines:
        if "loaded " in l and "quanta_core" in l:
            rec["loaded_lines"].append(l.strip())

    # Extract verbatim model output (can span multiple lines until next [arch...] run 1 line)
    m_out = re.search(
        r"\[(?:tarkh-)?(?:qwen4exp|qwen4|nanbeige|minicpm5|inkling2)[^\]]*\] output:\s*(.*?)(?=\n\[(?:tarkh-)?(?:qwen4exp|qwen4|nanbeige|minicpm5|inkling2)[^\]]*\] run 1(?:/\d+)?:)",
        stdout_text,
        re.S,
    )
    if not m_out:
        # Fallback for .tarkh lines where output precedes `[tarkh-*] run 1/2:` after a blank/prompt banner
        m_out = re.search(
            r"(?:^|\n)([^\[\n].*?)(?=\n\[(?:tarkh-)?(?:qwen4exp|qwen4|nanbeige|minicpm5|inkling2)[^\]]*\] run 1(?:/\d+)?:)",
            stdout_text,
            re.S,
        )
    if m_out:
        rec["output_text"] = m_out.group(1).strip()

    for l in lines:
        m = re.search(
            r"\[([^\]]+)\]\s+run (\d+)(?:/\d+)?:\s+pp=([\d.]+)\s+(?:t/s|tok/s)\s+\((\d+)\s+tok(?:,\s*[\d.]+\s*ms)?(?:,\s*majflt=(\d+))?\)\s+\|\s+tg=([\d.]+)\s+(?:t/s|tok/s)\s+\((\d+)\s+tok(?:,\s*[\d.]+\s*ms)?(?:,\s*majflt=(\d+))?\)",
            l,
        )
        if m:
            run = {
                "tag": m.group(1),
                "run_idx": int(m.group(2)),
                "pp_tps": float(m.group(3)),
                "pp_tok": int(m.group(4)),
                "pp_majflt": int(m.group(5) or 0),
                "tg_tps": float(m.group(6)),
                "tg_tok": int(m.group(7)),
                "tg_majflt": int(m.group(8) or 0),
                "raw": l.strip(),
            }
            m_acc = re.search(r"acc=(\d+)/(\d+)\s+\(([\d.]+)%\)", l)
            if m_acc:
                run["spec_accepted"] = int(m_acc.group(1))
                run["spec_drafted"] = int(m_acc.group(2))
                run["spec_acc_pct"] = float(m_acc.group(3))
            m_ml = re.search(r"mean_len=([\d.]+)", l)
            if m_ml:
                run["mean_len"] = float(m_ml.group(1))
            m_prof = re.search(r"attn=([\d.]+)ms\s+moe=([\d.]+)ms", l)
            if m_prof:
                run["attn_ms"] = float(m_prof.group(1))
                run["moe_ms"] = float(m_prof.group(2))
            m_ver = re.search(r"draft=([\d.]+)ms\s+ctx=([\d.]+)ms\s+ver=([\d.]+)ms/rd", l)
            if m_ver:
                run["draft_ms"] = float(m_ver.group(1))
                run["ctx_ms"] = float(m_ver.group(2))
                run["ver_ms"] = float(m_ver.group(3))
            m_lru = re.search(r"lru=([\d.]+)%\s+\([^)]*miss=(\d+)", l)
            if m_lru:
                run["lru_hit_pct"] = float(m_lru.group(1))
                run["lru_miss"] = int(m_lru.group(2))
            rec["runs"].append(run)
    return rec


def run_one(label, cmd, redact_prompt_in_display=False):
    print(f"\n>>> [{label}]", flush=True)
    t0 = time.time()
    exec_cmd = list(cmd)
    if ADB_SERIAL:
        # Push long prompts to /data/local/tmp/tarkh_prompt.txt and use -f so Android ARG_MAX is never hit
        if "-p" in exec_cmd:
            idx = exec_cmd.index("-p")
            if idx + 1 < len(exec_cmd) and (len(exec_cmd[idx + 1]) > 1500 or redact_prompt_in_display):
                tmp_p = "/tmp/tarkh_adb_prompt.txt"
                Path(tmp_p).write_text(exec_cmd[idx + 1], encoding="utf-8")
                subprocess.run([ADB_BIN, "-s", ADB_SERIAL, "push", tmp_p, "/data/local/tmp/tarkh_prompt.txt"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                exec_cmd[idx] = "-f"
                exec_cmd[idx + 1] = "/data/local/tmp/tarkh_prompt.txt"
        remote_str = " ".join(sh_quote(x) for x in exec_cmd)
        p = subprocess.run([ADB_BIN, "-s", ADB_SERIAL, "shell", remote_str],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    else:
        p = subprocess.run(exec_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    wall = round(time.time() - t0, 2)
    parsed = parse_quanta_output(p.stdout)
    disp_cmd = list(cmd)
    if redact_prompt_in_display and "-p" in disp_cmd:
        idx = disp_cmd.index("-p")
        if idx + 1 < len(disp_cmd) and len(disp_cmd[idx + 1]) > 140:
            disp_cmd[idx + 1] = f"<NON_REPETITIVE_CORPUS_PROMPT ({len(disp_cmd[idx + 1])} chars)>"
    cmd_str = " ".join(sh_quote(x) if (" " in str(x) or "\n" in str(x)) else str(x) for x in disp_cmd)
    if ADB_SERIAL:
        cmd_str = f"adb -s {ADB_SERIAL} shell {sh_quote(cmd_str)}"
    res = {
        "label": label,
        "rc": p.returncode,
        "wall_s": wall,
        "cmd_display": cmd_str,
        **parsed,
    }
    for r in parsed["runs"]:
        print("  " + r["raw"], flush=True)
    if p.returncode != 0 or not parsed["runs"]:
        tail = "\n".join(p.stdout.splitlines()[-10:])
        print(f"  [WARN rc={p.returncode}] tail:\n{tail}", flush=True)
        res["error_tail"] = tail
    else:
        preview = parsed["output_text"].replace("\n", " ")[:140]
        print(f"  out: {preview}", flush=True)
    return res


def pick_run(rec, prefer=2):
    runs = rec.get("runs", [])
    if not runs:
        return None
    for r in runs:
        if r["run_idx"] == prefer:
            return r
    return runs[-1]


def fmt_parity(a, b):
    if not a or not b:
        return "n/a"
    n = min(len(a), len(b))
    if n == 0:
        return "0%"
    if a == b:
        return "100% exact"
    same = 0
    for i in range(n):
        if a[i] == b[i]:
            same += 1
        else:
            break
    return f"{100.0 * same / max(len(a), len(b)):.1f}% prefix ({same}/{max(len(a), len(b))} chars)"


def build_markdown(report):
    hw0 = report["hardware_before"]
    hw1 = report["hardware_after"]
    meta = report["meta"]
    lines = []
    lines.append(f"# Tarkh Transparent Benchmark Report — {meta['arch'].upper()} ({hw0['device_model']})")
    lines.append("")
    lines.append(f"> Protocol: `Tarkh Transparent Benchmark Protocol v{PROTOCOL_VERSION}` | Generated: `{hw0['timestamp_utc']}`")
    lines.append("> **Full Disclosure**: Prefill (`pp`) and decode (`tg`) are strictly separated. Rejected draft tokens are never counted. Plain `B=1` (zero speculation, zero suffix lookup), KV cache precision (`K8V8` vs `K8V4+QSA64`), Lossless `0-ULP` Speculative, and optional Approximate Turbo are reported separately.")
    lines.append("")
    lines.append("## 1. Hardware, Binary & Model Provenance")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| **Device** | `{hw0['device_model']}` |")
    lines.append(f"| **OS / Kernel** | `{hw0['uname']}` |")
    lines.append(f"| **CPU / Governor** | `{hw0['cpu_model']}` (`governor={hw0['governor'] or 'n/a'}`) |")
    lines.append(f"| **RAM / Swap (Start -> End)** | `{hw0['mem_total_mib']} MiB` total · `{hw0['mem_avail_mib']} -> {hw1['mem_avail_mib']} MiB` avail · swap used `{hw0['swap_used_mib']} -> {hw1['swap_used_mib']} MiB` |")
    lines.append(f"| **Thermal / Throttle (Start -> End)** | `{hw0['temp'] or 'n/a'} -> {hw1['temp'] or 'n/a'}` · throttled `{hw0['throttled'] or 'n/a'} -> {hw1['throttled'] or 'n/a'}` |")
    lines.append(f"| **Engine Binary** | `quanta_core` (git `{hw0['git_commit'] or 'n/a'}`, sha256 `{meta['binary_sha256'][:16]}`, `{hw0['compiler']}`) |")
    lines.append(f"| **Model GGUF** | `{os.path.basename(meta['model_path'])}` (`{meta['model_gib']:.2f} GiB`, sha256 `{meta['model_sha256'][:16]}`) |")
    if meta.get("drafter_path"):
        lines.append(f"| **Drafter Pack/GGUF** | `{os.path.basename(meta['drafter_path'])}` (`{meta['drafter_mib']:.1f} MiB`, sha256 `{meta['drafter_sha256'][:16]}`) |")
    lines.append(f"| **Sampling / Batch / Repeats** | Greedy `temp=0.0` (deterministic argmax), `batch=1`, fresh process per config, Suite A `n={meta['decode_tokens']}` tok (`repeats={meta['repeats_a']}`), Suite B `n={meta['ctx_decode_tokens']}` tok |")
    lines.append("")

    # Suite A Summary
    lines.append("## 2. Suite A — Diverse Non-Repetitive Workloads (`4` Domains, No Cherry-Picking)")
    lines.append("")
    lines.append("| Mode (Disclosed Precision & Spec) | Workload | `pp` R1 / R2 (t/s) | `tg` R1 Cold / R2 Warm (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` R1 / R2 | Parity vs Plain `B=1` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")

    plain_outputs = {}
    for row in report["suite_a"]:
        if row["mode_id"] == "plain_b1_k8v8":
            plain_outputs[row["workload_id"]] = row["result"].get("output_text", "")

    mode_groups = {}
    for row in report["suite_a"]:
        r1 = pick_run(row["result"], 1)
        r2 = pick_run(row["result"], 2) if len(row["result"].get("runs", [])) >= 2 else None
        if not r1:
            lines.append(f"| `{row['mode_label']}` | {row['workload_id']} | ERROR | ERROR | 0 | - | - | - |")
            continue
        pp_str = f"{r1['pp_tps']:.2f}" + (f" / {r2['pp_tps']:.2f}" if r2 else "")
        tg_str = f"{r1['tg_tps']:.2f}" + (f" / **{r2['tg_tps']:.2f}**" if r2 else "")
        spec_str = f"{r1['spec_acc_pct']:.1f}% / {r1['mean_len']:.2f}" if "spec_acc_pct" in r1 else "none (`B=1`)"
        flt_str = f"{r1['pp_majflt']+r1['tg_majflt']}" + (f" / {r2['pp_majflt']+r2['tg_majflt']}" if r2 else "")
        par = "baseline" if row["mode_id"] == "plain_b1_k8v8" else fmt_parity(
            plain_outputs.get(row["workload_id"], ""), row["result"].get("output_text", "")
        )
        lines.append(
            f"| `{row['mode_label']}` | `{row['workload_id']}` | {pp_str} | {tg_str} | {r1['tg_tok']} | {spec_str} | {flt_str} | {par} |"
        )
        val_tg = (r2 or r1)["tg_tps"]
        val_pp = (r2 or r1)["pp_tps"]
        mode_groups.setdefault(row["mode_label"], []).append((val_pp, val_tg))

    lines.append("")
    lines.append("### Suite A Macro Summary (Mean / Min / Max across all tested workloads)")
    lines.append("")
    lines.append("| Mode | Workloads | Mean `pp` (t/s) | Mean `tg` (t/s) | Min `tg` (t/s) | Max `tg` (t/s) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for mlabel, vals in mode_groups.items():
        pps = [v[0] for v in vals]
        tgs = [v[1] for v in vals]
        lines.append(
            f"| `{mlabel}` | {len(vals)} | {sum(pps)/len(pps):.2f} | **{sum(tgs)/len(tgs):.2f}** | {min(tgs):.2f} | {max(tgs):.2f} |"
        )

    # Suite B Summary
    if report["suite_b"]:
        lines.append("")
        lines.append("## 3. Suite B — Multi-Context Scaling + Needle-in-a-Haystack Coherence Proof (Unique Non-Repetitive C++20 Corpus)")
        lines.append("")
        lines.append("| Mode (KV Precision & Spec) | Target Ctx | Actual `pp` Tok | `pp` (t/s) | `tg` (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` | Needle Recall (`3/3`) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for row in report["suite_b"]:
            r = pick_run(row["result"], 1)
            if not r:
                lines.append(f"| `{row['mode_label']}` | {row['target_ctx']} | - | ERROR | ERROR | 0 | - | - | FAIL |")
                continue
            spec_str = f"{r['spec_acc_pct']:.1f}% / {r['mean_len']:.2f}" if "spec_acc_pct" in r else "none (`B=1`)"
            flt = r["pp_majflt"] + r["tg_majflt"]
            ns = row["needle_score"]
            badge = f"**PASS ({ns}/3)**" if ns == 3 else f"PARTIAL/FAIL ({ns}/3)"
            lines.append(
                f"| `{row['mode_label']}` | `{row['target_ctx']}` | {r['pp_tok']} | {r['pp_tps']:.2f} | **{r['tg_tps']:.2f}** | {r['tg_tok']} | {spec_str} | {flt} | {badge} |"
            )

    lines.append("")
    lines.append("## 4. Verbatim Output Samples (Anti-Lobotomy Proof)")
    lines.append("")
    for row in report["suite_a"][:6]:
        out = row["result"].get("output_text", "").strip()
        if out:
            lines.append(f"**`{row['mode_label']}` on `{row['workload_id']}`:**")
            lines.append("```text")
            lines.append(out[:600])
            lines.append("```")
    if report["suite_b"]:
        # Show deepest context verbatim output
        deepest = report["suite_b"][-1]
        out = deepest["result"].get("output_text", "").strip()
        if out:
            lines.append(f"**Deepest Context `{deepest['mode_label']}` @ `~{deepest['target_ctx']}` tok (Needle `{deepest['needle_score']}/3`):**")
            lines.append("```text")
            lines.append(out[:600])
            lines.append("```")

    lines.append("")
    lines.append("## 5. Exact Copy-Paste Reproduction Commands")
    lines.append("")
    lines.append("```bash")
    seen = set()
    for row in report["suite_a"] + report["suite_b"]:
        key = (row["mode_id"], row.get("workload_id", row.get("target_ctx")))
        if key not in seen and row["result"].get("cmd_display"):
            seen.add(key)
            lines.append(f"# {row['result']['label']}")
            lines.append(row["result"]["cmd_display"])
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Tarkh Open & Reproducible Transparent Benchmark Suite v2.0")
    ap.add_argument("--binary", required=True, help="Path to compiled quanta_core binary")
    ap.add_argument("--arch", required=True, choices=["qwen4", "nanbeige", "minicpm5", "inkling2"], help="Model family")
    ap.add_argument("--model", required=True, help="Path to target .tarkh or .gguf file")
    ap.add_argument("--ple-file", default="", help="Optional Qwen4 external PLE file (qwen4_ple.tarkh)")
    ap.add_argument("--mtp", default="", help="Optional Qwen4 native MTP drafter GGUF")
    ap.add_argument("--dflash2", default="", help="Optional DFlash2 .pack drafter (Qwen4 / Nanbeige / Inkling2)")
    ap.add_argument("--eagle3", default="", help="Optional EAGLE-3 .pack/.bin drafter (Qwen4 / MiniCPM5 / Inkling2)")
    ap.add_argument("--hot-head", default="", help="Optional HotVocabHead shortlist (.pack/.bin)")
    ap.add_argument("--hot-head-tau", type=float, default=0.0, help="Optional HotVocabHead tau threshold (0=exact full vocab)")
    ap.add_argument("--draft-conf", type=float, default=0.55, help="DFlash2 confidence threshold (default 0.55)")
    ap.add_argument("--df2-vocab", type=int, default=8192, help="DFlash2 shortlist vocab size (default 8192)")
    ap.add_argument("--spec-k", type=int, default=7, help="Max speculative draft tokens per round (default 7)")
    ap.add_argument("--spec-tree", action="store_true", help="Enable tree verification (EAGLE-3 MiniCPM5)")
    ap.add_argument("--tree-max-nodes", type=int, default=5, help="Max tree nodes when --spec-tree is set")
    ap.add_argument("--moe-spec-budget", type=int, default=0, help="Optional MoE spec budget (0=EXACT; NEVER set on MiniCPM5)")
    ap.add_argument("--selfspec-lora", default="", help="Optional Inkling-2-Mini 1-pass LoRA self-spec .pack")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (Pi 5 = 4)")
    ap.add_argument("--ram-reserve-mib", type=int, default=7500, help="Qwen4 --ram-reserve-mib (keep below avail RAM for 0 majflt)")
    ap.add_argument("--decode-tokens", type=int, default=128, help="Suite A output tokens per prompt (default 128)")
    ap.add_argument("--ctx-decode-tokens", type=int, default=96, help="Suite B output tokens per context depth (default 96)")
    ap.add_argument("--repeats", type=int, default=2, help="Suite A repeats (default 2 = Cold R1 + Warm R2)")
    ap.add_argument("--contexts", default="128,512,1024,2048,4096,8192", help="Comma-separated Suite B target prompt tokens")
    ap.add_argument("--include-turbo", action="store_true", help="Also run explicitly labeled Approximate Turbo mode (K=6, latin)")
    ap.add_argument("--quick", action="store_true", help="Faster 5-min sanity run (W1+W2 @ 96 tok, ctx 128,512,2048,4096)")
    ap.add_argument("--skip-suite-a", action="store_true", help="Skip Suite A diverse workloads")
    ap.add_argument("--skip-suite-b", action="store_true", help="Skip Suite B multi-context scaling")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip multi-GB SHA256 hashing (faster local dev runs)")
    ap.add_argument("--corpus-dir", default="", help="Repo root containing quanta_core/ for unique non-repetitive Suite B corpus")
    ap.add_argument("--adb-serial", default="", help="Optional Android device serial to run benchmark remotely via adb shell")
    ap.add_argument("--output-dir", default="benchmarks/results", help="Directory for output .json and .md files")
    ap.add_argument("--tag", default="", help="Optional filename suffix tag (e.g. pi5-16gb-qwen4-256e)")
    args = ap.parse_args()

    global ADB_SERIAL
    ADB_SERIAL = args.adb_serial.strip()

    repo_root = Path(args.corpus_dir).resolve() if args.corpus_dir else Path(__file__).resolve().parent.parent
    if args.quick:
        args.decode_tokens = min(args.decode_tokens, 96)
        args.ctx_decode_tokens = min(args.ctx_decode_tokens, 64)
        if args.contexts == "128,512,1024,2048,4096,8192":
            args.contexts = "128,512,2048,4096"

    workloads = WORKLOADS_A[:2] if args.quick else WORKLOADS_A
    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]

    print(f"=== TARKH TRANSPARENT BENCHMARK PROTOCOL v{PROTOCOL_VERSION} ===", flush=True)
    hw_before = collect_system_telemetry(repo_root)
    drafter_path = args.mtp or args.dflash2 or args.eagle3 or args.selfspec_lora
    meta = {
        "arch": args.arch,
        "binary_path": args.binary,
        "binary_sha256": sha256_file(args.binary, skip=args.skip_sha256),
        "model_path": args.model,
        "model_gib": target_filesize(args.model) / (1024.0 ** 3),
        "model_sha256": sha256_file(args.model, skip=args.skip_sha256),
        "drafter_path": drafter_path,
        "drafter_mib": (target_filesize(drafter_path) / (1024.0 ** 2)) if drafter_path else 0.0,
        "drafter_sha256": sha256_file(drafter_path, skip=args.skip_sha256) if drafter_path else "",
        "threads": args.threads,
        "ram_reserve_mib": args.ram_reserve_mib,
        "decode_tokens": args.decode_tokens,
        "ctx_decode_tokens": args.ctx_decode_tokens,
        "repeats_a": args.repeats,
        "contexts": contexts,
    }
    print(f"Device: {hw_before['device_model']} | Avail RAM: {hw_before['mem_avail_mib']} MiB | Temp: {hw_before['temp']}", flush=True)
    print(f"Model:  {os.path.basename(args.model)} ({meta['model_gib']:.2f} GiB, sha256:{meta['model_sha256'][:16]})", flush=True)

    suite_a_results = []
    suite_b_results = []

    is_tarkh = args.model.lower().endswith(".tarkh")

    def base_qwen4(ctx):
        cmd = [args.binary, "--model", args.model, "-t", str(args.threads), "-c", str(ctx)]
        if is_tarkh:
            if args.ple_file:
                cmd += ["--ple-file", args.ple_file]
        else:
            cmd += ["--ram-reserve-mib", str(args.ram_reserve_mib), "--no-tmac"]
        return cmd

    def base_nanbeige(ctx):
        return [
            args.binary, "--model", args.model,
            "-t", str(args.threads), "-c", str(ctx),
        ]

    def hot_head_args():
        if args.hot_head and args.hot_head_tau > 0:
            return ["--hot-head", args.hot_head, "--hot-head-tau", str(args.hot_head_tau)]
        return []

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    slug = args.tag or f"{re.sub(r'[^a-zA-Z0-9_-]+', '-', hw_before['hostname'].lower())}_{args.arch}_{date_tag}"
    json_path = out_dir / f"{slug}.json"
    md_path = out_dir / f"{slug}.md"

    def save_checkpoint():
        hw_now = collect_system_telemetry(repo_root)
        rep = {
            "meta": meta,
            "hardware_before": hw_before,
            "hardware_after": hw_now,
            "suite_a": suite_a_results,
            "suite_b": suite_b_results,
        }
        json_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        md_path.write_text(build_markdown(rep), encoding="utf-8")

    # ------------------------------------------------------------------
    # SUITE A: 4 Diverse Non-Repetitive Workloads
    # ------------------------------------------------------------------
    if not args.skip_suite_a:
        print("\n=== SUITE A: DIVERSE NON-REPETITIVE WORKLOADS ===", flush=True)
        if args.arch == "qwen4":
            modes_a = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)",
                 ["--no-spec", "--lookup-max-t", "0", "--codec", "full", "--hot-head-tau", "0"], False),
                ("plain_b1_k8v4_qsa64", "Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)",
                 ["--no-spec", "--lookup-max-t", "0", "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full", "--hot-head-tau", "0"], False),
            ]
            if args.mtp:
                modes_a.append((
                    "spec_mtp_lossless_k8v4", "Lossless 0-ULP Native MTP (K=8, K8V4 KV, full vocab)",
                    ["--draft-model", args.mtp, "--spec-k", "5", "--lookup-max-t", "0", "--kv-k8v4", "--codec", "full", "--hot-head-tau", "0"], False
                ))
                if args.include_turbo:
                    modes_a.append((
                        "spec_mtp_turbo_k6_approx", "APPROX Turbo MTP (K=6, MTP-K=4, 16K draft, tau=4.5, latin)",
                        ["--draft-model", args.mtp, "--spec-k", "5", "--mtp-k", "4", "--mtp-draft-vocab", "16384",
                         "--hot-head-tau", "4.5", "--moe-layer-k", "6,6,6", "--moe-top-p", "0.90", "--moe-k-min", "6",
                         "--lookup-max-t", "0", "--kv-k8v4", "--codec", "latin"], True
                    ))
            elif args.dflash2:
                df2_extra = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                             "--df2-vocab", str(args.df2_vocab), "--lookup-max-t", "0", "--kv-k8v4", "--codec", "full"] + hot_head_args()
                if args.moe_spec_budget > 0:
                    df2_extra += ["--moe-spec-budget", str(args.moe_spec_budget)]
                modes_a.append((
                    "spec_df2_k8v4",
                    f"Tarkh v2 DFlash2 (K=8, K8V4 KV, conf={args.draft_conf}, bud={args.moe_spec_budget or 'EXACT'})",
                    df2_extra, False
                ))
            for mid, mlabel, extra, latin_only in modes_a:
                for w in workloads:
                    if latin_only and not w["latin_ok"]:
                        continue
                    cmd = base_qwen4(2048) + extra + ["-n", str(args.decode_tokens), "--repeats", str(args.repeats), "-p", w["prompt"]]
                    res = run_one(f"{mid} | {w['id']}", cmd)
                    suite_a_results.append({"mode_id": mid, "mode_label": mlabel, "workload_id": w["id"], "result": res})
                    save_checkpoint()
        elif args.arch == "nanbeige":
            modes_a = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, Dense K8V8 KV, full vocab)",
                 ["--no-spec", "--codec", "full", "--hot-head-tau", "0"], False),
            ]
            if args.dflash2:
                nb_df2 = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                          "--df2-vocab", str(args.df2_vocab), "--kv-k8v4", "--codec", "full"] + hot_head_args()
                if is_tarkh:
                    nb_df2 += ["--draft-tap", "output"]
                modes_a.append((
                    "spec_df2_lossless_k8v4", "Tarkh v2 DFlash2 (K8V4 KV, full vocab)",
                    nb_df2, False
                ))
            for mid, mlabel, extra, _ in modes_a:
                for w in workloads:
                    cmd = base_nanbeige(2048) + extra + ["-n", str(args.decode_tokens), "--repeats", str(args.repeats), "-p", w["prompt"]]
                    res = run_one(f"{mid} | {w['id']}", cmd)
                    suite_a_results.append({"mode_id": mid, "mode_label": mlabel, "workload_id": w["id"], "result": res})
                    save_checkpoint()
        elif args.arch == "minicpm5":
            modes_a = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, Dense K8V8 KV, full vocab)",
                 ["--no-spec", "--codec", "full"], False),
                ("plain_b1_k8v4_qsa64", "Plain B=1 (NO spec, K8V4+MSA2 KV, full vocab)",
                 ["--no-spec", "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full"], False),
            ]
            if args.eagle3:
                e3_extra = ["--eagle3", args.eagle3, "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full"] + hot_head_args()
                if args.spec_tree:
                    e3_extra += ["--spec-tree", "--tree-max-nodes", str(args.tree_max_nodes)]
                modes_a.append((
                    "spec_e3_lossless_k8v4", "Tarkh v2 EAGLE-3 (EXACT 0-drop, K8V4+MSA2 KV, full vocab)",
                    e3_extra, False
                ))
            for mid, mlabel, extra, _ in modes_a:
                for w in workloads:
                    cmd = base_nanbeige(2048) + extra + ["-n", str(args.decode_tokens), "--repeats", str(args.repeats), "-p", w["prompt"]]
                    res = run_one(f"{mid} | {w['id']}", cmd)
                    suite_a_results.append({"mode_id": mid, "mode_label": mlabel, "workload_id": w["id"], "result": res})
                    save_checkpoint()
        else:  # inkling2
            modes_a = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, Q8 KV)",
                 ["--no-spec"], False),
                ("plain_b1_q4kv_quest", "Plain B=1 (NO spec, Q4 Cold KV + Quest-2048)",
                 ["--no-spec", "--kv-cold-q4", "--attn-quest", "2048"], False),
            ]
            if args.dflash2:
                ink_df2 = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                           "--df2-vocab", str(args.df2_vocab)] + hot_head_args()
                if args.moe_spec_budget > 0:
                    ink_df2 += ["--moe-spec-budget", str(args.moe_spec_budget)]
                modes_a.append((
                    "spec_df2_exact_k8", "Tarkh v2 DFlash2 (EXACT K=8 looped, full vocab)",
                    ink_df2, False
                ))
            elif args.selfspec_lora:
                modes_a.append((
                    "spec_selfspec_lossless", "Lossless 0-ULP Self-Speculative LoRA (Q4 Cold KV)",
                    ["--selfspec-lora", args.selfspec_lora, "--kv-cold-q4"], False
                ))
            for mid, mlabel, extra, _ in modes_a:
                for w in workloads:
                    cmd = base_nanbeige(2048) + extra + ["-n", str(args.decode_tokens), "--repeats", str(args.repeats), "-p", w["prompt"]]
                    res = run_one(f"{mid} | {w['id']}", cmd)
                    suite_a_results.append({"mode_id": mid, "mode_label": mlabel, "workload_id": w["id"], "result": res})
                    save_checkpoint()

    # ------------------------------------------------------------------
    # SUITE B: Non-Repetitive Multi-Context Scaling + Needle Recall
    # ------------------------------------------------------------------
    if not args.skip_suite_b:
        print("\n=== SUITE B: NON-REPETITIVE MULTI-CONTEXT SCALING + NEEDLE RECALL ===", flush=True)
        corpus = build_unique_corpus(repo_root)
        if args.arch == "qwen4":
            modes_b = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, K=8, K8V8 KV)",
                 ["--no-spec", "--lookup-max-t", "0", "--codec", "full", "--hot-head-tau", "0"]),
                ("plain_b1_k8v4_qsa64", "Plain B=1 (NO spec, K=8, K8V4+QSA64)",
                 ["--no-spec", "--lookup-max-t", "0", "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full", "--hot-head-tau", "0"]),
            ]
            if args.mtp:
                modes_b.append((
                    "spec_mtp_lossless_k8v4_qsa64", "Lossless 0-ULP MTP (K=8, K8V4+QSA64)",
                    ["--draft-model", args.mtp, "--spec-k", "5", "--lookup-max-t", "0", "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full", "--hot-head-tau", "0"]
                ))
            elif args.dflash2:
                df2_b = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                         "--df2-vocab", str(args.df2_vocab), "--lookup-max-t", "0", "--kv-k8v4", "--codec", "full"] + hot_head_args()
                if args.moe_spec_budget > 0:
                    df2_b += ["--moe-spec-budget", str(args.moe_spec_budget)]
                modes_b.append(("spec_df2_k8v4", f"Tarkh v2 DFlash2 (K=8, K8V4 KV, conf={args.draft_conf})", df2_b))
            for mid, mlabel, extra in modes_b:
                for tc in contexts:
                    ctx_alloc = max(2048, int(tc * 1.4) + 512)
                    prompt = make_non_repetitive_ctx_prompt(corpus, tc)
                    cmd = base_qwen4(ctx_alloc) + extra + ["-n", str(args.ctx_decode_tokens), "--repeats", "1", "-p", prompt]
                    res = run_one(f"{mid} | ctx~{tc}", cmd, redact_prompt_in_display=True)
                    score, hits = grade_needle(res.get("output_text", ""))
                    print(f"  needle recall: {score}/3 {hits}", flush=True)
                    suite_b_results.append({
                        "mode_id": mid, "mode_label": mlabel, "target_ctx": tc,
                        "needle_score": score, "needle_hits": hits, "result": res,
                    })
                    save_checkpoint()
        elif args.arch == "nanbeige":
            modes_b = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, K8V8 KV)",
                 ["--no-spec", "--codec", "full", "--hot-head-tau", "0"]),
            ]
            if args.dflash2:
                nb_b = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                        "--df2-vocab", str(args.df2_vocab), "--kv-k8v4", "--codec", "full"] + hot_head_args()
                if is_tarkh:
                    nb_b += ["--draft-tap", "output"]
                modes_b.append(("spec_df2_lossless_k8v4", "Tarkh v2 DFlash2 (K8V4 KV)", nb_b))
            for mid, mlabel, extra in modes_b:
                for tc in contexts:
                    ctx_alloc = max(2048, int(tc * 1.4) + 512)
                    prompt = make_non_repetitive_ctx_prompt(corpus, tc)
                    cmd = base_nanbeige(ctx_alloc) + extra + ["-n", str(args.ctx_decode_tokens), "--repeats", "1", "-p", prompt]
                    res = run_one(f"{mid} | ctx~{tc}", cmd, redact_prompt_in_display=True)
                    score, hits = grade_needle(res.get("output_text", ""))
                    print(f"  needle recall: {score}/3 {hits}", flush=True)
                    suite_b_results.append({
                        "mode_id": mid, "mode_label": mlabel, "target_ctx": tc,
                        "needle_score": score, "needle_hits": hits, "result": res,
                    })
                    save_checkpoint()
        elif args.arch == "minicpm5":
            modes_b = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, K8V8 KV)", ["--no-spec", "--codec", "full"]),
                ("plain_b1_k8v4_qsa64", "Plain B=1 (NO spec, K8V4+MSA2 KV)", ["--no-spec", "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full"]),
            ]
            if args.eagle3:
                e3_b = ["--eagle3", args.eagle3, "--kv-k8v4", "--kv-sparse-k", "64", "--codec", "full"] + hot_head_args()
                if args.spec_tree:
                    e3_b += ["--spec-tree", "--tree-max-nodes", str(args.tree_max_nodes)]
                modes_b.append(("spec_e3_lossless_k8v4", "Tarkh v2 EAGLE-3 (EXACT 0-drop, K8V4+MSA2)", e3_b))
            for mid, mlabel, extra in modes_b:
                for tc in contexts:
                    ctx_alloc = max(2048, int(tc * 1.4) + 512)
                    prompt = make_non_repetitive_ctx_prompt(corpus, tc)
                    cmd = base_nanbeige(ctx_alloc) + extra + ["-n", str(args.ctx_decode_tokens), "--repeats", "1", "-p", prompt]
                    res = run_one(f"{mid} | ctx~{tc}", cmd, redact_prompt_in_display=True)
                    score, hits = grade_needle(res.get("output_text", ""))
                    print(f"  needle recall: {score}/3 {hits}", flush=True)
                    suite_b_results.append({
                        "mode_id": mid, "mode_label": mlabel, "target_ctx": tc,
                        "needle_score": score, "needle_hits": hits, "result": res,
                    })
                    save_checkpoint()
        else:  # inkling2
            modes_b = [
                ("plain_b1_k8v8", "Plain B=1 (NO spec, Q8 KV)", ["--no-spec"]),
                ("plain_b1_q4kv_quest", "Plain B=1 (NO spec, Q4 Cold KV + Quest-2048)", ["--no-spec", "--kv-cold-q4", "--attn-quest", "2048"]),
            ]
            if args.dflash2:
                ink_b = ["--dflash2", args.dflash2, "--spec-k", str(args.spec_k), "--draft-conf", str(args.draft_conf),
                         "--df2-vocab", str(args.df2_vocab)] + hot_head_args()
                if args.moe_spec_budget > 0:
                    ink_b += ["--moe-spec-budget", str(args.moe_spec_budget)]
                modes_b.append(("spec_df2_exact_k8", "Tarkh v2 DFlash2 (EXACT K=8 looped)", ink_b))
            for mid, mlabel, extra in modes_b:
                for tc in contexts:
                    ctx_alloc = max(2048, int(tc * 1.4) + 512)
                    prompt = make_non_repetitive_ctx_prompt(corpus, tc)
                    cmd = base_nanbeige(ctx_alloc) + extra + ["-n", str(args.ctx_decode_tokens), "--repeats", "1", "-p", prompt]
                    res = run_one(f"{mid} | ctx~{tc}", cmd, redact_prompt_in_display=True)
                    score, hits = grade_needle(res.get("output_text", ""))
                    print(f"  needle recall: {score}/3 {hits}", flush=True)
                    suite_b_results.append({
                        "mode_id": mid, "mode_label": mlabel, "target_ctx": tc,
                        "needle_score": score, "needle_hits": hits, "result": res,
                    })
                    save_checkpoint()

    save_checkpoint()
    print(f"\n=== BENCHMARK COMPLETE ===", flush=True)
    print(f"JSON:     {json_path}", flush=True)
    print(f"Markdown: {md_path}", flush=True)
    print("Submit your hardware report for continuous optimization:", flush=True)
    print("  https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml", flush=True)


if __name__ == "__main__":
    main()
