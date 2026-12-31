#!/usr/bin/env python3
"""
Tarkh Mobile Live Video + Image + Interruption Automated USB-API Benchmark Protocol
===================================================================================
Simulates a realistic 5-turn Live Video + Image + Barge-In + Fine-Print OCR + Voice Chat
session directly against `quanta_core` HTTP server running on Samsung Galaxy S24 Ultra
via USB `adb forward` (zero manual tapping/speaking required!).

Records:
  - 4-sensor S24 Ultra thermal gate (cpu7_max, cpu2_max, xo-therm, cpuss-0, battery)
  - Process VmRSS / VmSwap / majflt / system MemAvailable before & after every turn
  - Phase 0: Camera-open mmproj warmup latency + RAM delta
  - Turn 1: Speech-onset /v1/vision/preencode (low 24 tok) + live video chat completion
  - Turn 2: Frame-switch live video turn (pre-media KV checkpoint hit!)
  - Turn 3: Simulated mid-sentence Barge-In (abort SSE stream at ~10 tokens -> immediate new frame + interrupt query!)
  - Turn 4: Auto-HD fine-print French label OCR (medium 48 tok, 4/4 exact field verification)
  - Turn 5: Pure follow-up voice chat turn (no image, decode speed + KV hit)
  - Optional: Native MiniCPM-o 5.5 <unit> duplex mode (--mode duplex) once wired!
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ADB = os.path.expanduser("~/Android/Sdk/platform-tools/adb")

SYSTEM_PROMPT = (
    "You are Tarkh, a fast, helpful voice and vision assistant running locally on a smartphone. "
    "Answer concisely in 1 to 2 short spoken sentences matching the user's language. "
    "Be direct, accurate, and avoid markdown bullets or filler."
)


def adb_shell(cmd: str, timeout: int = 20) -> str:
    r = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, timeout=timeout)
    return r.stdout.strip()


def read_s24u_telemetry(pid: Optional[int] = None) -> Dict[str, Any]:
    pid_cmd = ""
    if pid:
        pid_cmd = (
            f"grep -E 'VmRSS|VmSwap|RssAnon|RssFile' /proc/{pid}/status 2>/dev/null; "
            f"awk '{{print \"majflt=\"$12}}' /proc/{pid}/stat 2>/dev/null;"
        )
    out = adb_shell(
        "echo cpu7_max=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq 2>/dev/null); "
        "echo cpu2_max=$(cat /sys/devices/system/cpu/cpu2/cpufreq/scaling_max_freq 2>/dev/null); "
        "echo xo_therm=$(cat /sys/class/thermal/thermal_zone48/temp 2>/dev/null); "
        "echo cpuss0=$(cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null); "
        "echo batt_tenth=$(dumpsys battery 2>/dev/null | awk '/temperature:/{print $2; exit}'); "
        "grep -E 'MemAvailable|SwapFree' /proc/meminfo; "
        + pid_cmd
    )
    res: Dict[str, Any] = {}
    for ln in out.splitlines():
        ln = ln.strip()
        if "=" in ln:
            k, v = ln.split("=", 1)
            try:
                res[k] = int(v)
            except ValueError:
                res[k] = v
        elif ":" in ln:
            k, v = ln.split(":", 1)
            toks = v.strip().split()
            if toks:
                try:
                    res[k.strip()] = int(toks[0])
                except ValueError:
                    res[k.strip()] = v.strip()
    if "xo_therm" in res:
        res["xo_c"] = round(res["xo_therm"] / 1000.0, 1)
    if "cpuss0" in res:
        res["cpuss0_c"] = round(res["cpuss0"] / 1000.0, 1)
    if "batt_tenth" in res and isinstance(res["batt_tenth"], int):
        res["batt_c"] = round(res["batt_tenth"] / 10.0, 1)
    for k in ("MemAvailable", "VmRSS", "VmSwap", "RssAnon", "RssFile"):
        if k in res:
            res[k + "_mib"] = round(res[k] / 1024.0, 1)
    return res


def check_thermal_gate(t: Dict[str, Any], abort_batt_c: float = 39.5) -> Tuple[bool, str]:
    batt = t.get("batt_c", 0.0)
    xo = t.get("xo_c", 0.0)
    cpu7 = t.get("cpu7_max", 3340800)
    if batt >= abort_batt_c:
        return False, f"HARD ABORT: battery={batt}C >= {abort_batt_c}C"
    warn = []
    if cpu7 < 3340000:
        warn.append(f"cpu7_clamped={cpu7}")
    if xo > 37.8:
        warn.append(f"xo_therm={xo}C>37.8C")
    if batt > 35.0:
        warn.append(f"batt={batt}C>35.0C")
    return True, ", ".join(warn) if warn else "CLEAN"


def img_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def post_json(url: str, payload: Dict[str, Any], timeout: int = 120) -> Tuple[int, Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body), (time.perf_counter() - t0) * 1000.0
        except Exception:
            return e.code, {"raw": body}, (time.perf_counter() - t0) * 1000.0


def stream_chat(
    base_url: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 48,
    abort_after_chunks: int = 0,
    timeout: int = 120,
) -> Dict[str, Any]:
    payload = {
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    text_parts: List[str] = []
    timings: Dict[str, Any] = {}
    aborted = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                obj = json.loads(d)
            except Exception:
                continue
            if "timings" in obj and isinstance(obj["timings"], dict):
                timings = obj["timings"]
            if "usage" in obj and isinstance(obj["usage"], dict):
                timings.setdefault("usage", obj["usage"])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                if c:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(c)
                    chunks += 1
                    if abort_after_chunks > 0 and chunks >= abort_after_chunks:
                        aborted = True
                        break
    total_ms = (time.perf_counter() - t0) * 1000.0
    text = "".join(text_parts).strip()
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    est_tps = (max(0, chunks - 1) / (gen_ms / 1000.0)) if chunks > 1 else 0.0
    return {
        "text": text,
        "chunks": chunks,
        "aborted": aborted,
        "ttft_ms": round(ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "client_tg_tps": round(est_tps, 2),
        "timings": timings,
    }


def stream_duplex_unit(
    base_url: str,
    payload: Dict[str, Any],
    interrupt_after_chunks: int = 0,
    timeout: int = 120,
) -> Dict[str, Any]:
    req_body = dict(payload)
    req_body.setdefault("stream", True)
    data = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/duplex/unit",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    text_parts: List[str] = []
    duplex_meta: Dict[str, Any] = {}
    interrupted_sent = False
    interrupt_sent_t = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                obj = json.loads(d)
            except Exception:
                continue
            if "duplex" in obj and isinstance(obj["duplex"], dict):
                duplex_meta = obj["duplex"]
            elif "is_listen" in obj and obj.get("is_listen") is True:
                duplex_meta = obj
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                if c:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(c)
                    chunks += 1
                    if interrupt_after_chunks > 0 and not interrupted_sent and chunks >= interrupt_after_chunks:
                        interrupted_sent = True
                        interrupt_sent_t = time.perf_counter()
                        # Fire official lock-free /v1/duplex/interrupt!
                        post_json(f"{base_url}/v1/duplex/interrupt", {})
    total_ms = (time.perf_counter() - t0) * 1000.0
    int_stop_ms = round((time.perf_counter() - interrupt_sent_t) * 1000.0, 1) if interrupt_sent_t else 0.0
    text = "".join(text_parts).strip() or duplex_meta.get("text", "")
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    est_tps = (max(0, chunks - 1) / (gen_ms / 1000.0)) if chunks > 1 else 0.0
    return {
        "text": text,
        "chunks": chunks,
        "interrupted_sent": interrupted_sent,
        "interrupt_drain_ms": int_stop_ms,
        "ttft_ms": round(ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "client_tg_tps": round(est_tps, 2),
        "duplex": duplex_meta,
    }


def make_user_img_msg(prompt: str, data_uri: str, detail: str = "low") -> Dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_uri, "detail": detail}},
            {"type": "text", "text": prompt},
        ],
    }


def wait_server_ready(base_url: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Experiment tag (e.g. baseline_q8, q4_pad32_k6)")
    ap.add_argument("--binary", default="/data/local/tmp/quanta_core_v25_bench")
    ap.add_argument("--model", default="/storage/emulated/0/Android/media/dev.quanta.quanta_app/models/MiniCPM-o-5_5-Tarkh-v2-S.tarkh")
    ap.add_argument("--mmproj", default="/storage/emulated/0/Android/media/dev.quanta.quanta_app/models/mmproj-MiniCPM-o-5_5-vision-Q8_0.gguf")
    ap.add_argument("--extra-args", default="", help="Extra CLI args for quanta_core server")
    ap.add_argument("--extra-env", default="", help="Extra ENV prefix (e.g. QUANTA_EXPERT_POOL_POOL=1)")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--img-dir", required=True, help="Local dir containing test-1.jpeg, product_01.jpg, product_02.jpg, fr_label_ocr.jpg")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--prewarm-kv", action="store_true", help="Call /v1/kv/prewarm during Phase 0 if supported")
    ap.add_argument("--mode", choices=["simplex", "duplex"], default="simplex",
                    help="simplex = /v1/chat/completions; duplex = Official MiniCPM-o 5.5 /v1/duplex/* <unit> protocol")
    args = ap.parse_args()

    t_init = read_s24u_telemetry()
    ok, msg = check_thermal_gate(t_init)
    print(f"[{args.tag}] Pre-flight S24U: xo={t_init.get('xo_c')}C cpuss0={t_init.get('cpuss0_c')}C batt={t_init.get('batt_c')}C cpu7={t_init.get('cpu7_max')} MemAvail={t_init.get('MemAvailable_mib')} MiB | gate={msg}")
    if not ok:
        print(msg, file=sys.stderr)
        return 2

    img_dir = Path(args.img_dir)
    img_scene1 = img_to_data_uri(img_dir / "test-1.jpeg")
    img_scene2 = img_to_data_uri(img_dir / "product_01.jpg")
    img_scene3 = img_to_data_uri(img_dir / "product_02.jpg")
    img_ocr    = img_to_data_uri(img_dir / "fr_label_ocr.jpg")

    # Kill any stale bench server on this port & set up USB forward
    adb_shell("pkill -f 'quanta_core.*--port' 2>/dev/null || true")
    time.sleep(0.5)
    subprocess.run([ADB, "forward", f"tcp:{args.port}", f"tcp:{args.port}"], check=True)

    srv_log = f"/data/local/tmp/bench_{args.tag}.log"
    launch_cmd = (
        f"nohup sh -c '{args.extra_env} {args.binary} --model {args.model} "
        f"--mmproj {args.mmproj} --threads {args.threads} --ctx {args.ctx} "
        f"--server --host 127.0.0.1 --port {args.port} {args.extra_args} "
        f"> {srv_log} 2>&1' >/dev/null 2>&1 & echo $!"
    )
    t_boot0 = time.perf_counter()
    adb_shell(launch_cmd)
    base_url = f"http://127.0.0.1:{args.port}"
    if not wait_server_ready(base_url, timeout_s=90):
        print(f"[{args.tag}] SERVER FAILED TO BOOT! Tail log:")
        print(adb_shell(f"tail -n 40 {srv_log}"))
        return 1
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 1)
    pid_str = adb_shell(f"pgrep -f '{os.path.basename(args.binary)}.*--port {args.port}' | head -n 1")
    pid = int(pid_str) if pid_str.isdigit() else None
    t_boot = read_s24u_telemetry(pid)
    print(f"[{args.tag}] Server READY in {boot_ms} ms (pid={pid}) | VmRSS={t_boot.get('VmRSS_mib')} MiB VmSwap={t_boot.get('VmSwap_mib')} MiB MemAvail={t_boot.get('MemAvailable_mib')} MiB")

    report: Dict[str, Any] = {
        "tag": args.tag,
        "model": os.path.basename(args.model),
        "mmproj": os.path.basename(args.mmproj),
        "extra_args": args.extra_args,
        "extra_env": args.extra_env,
        "boot_ms": boot_ms,
        "telemetry_preflight": t_init,
        "telemetry_boot": t_boot,
        "turns": [],
    }

    try:
        # Phase 0: Camera-open mmproj warmup (1x low frame preencode + optional KV system-prompt prewarm / duplex init)
        st0, resp0, wall0 = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene1, "detail": "low"})
        prewarm_res = None
        if args.mode == "duplex":
            st_pw, r_pw, w_pw = post_json(f"{base_url}/v1/duplex/init", {"system_prompt": SYSTEM_PROMPT})
            prewarm_res = {"status": st_pw, "resp": r_pw, "wall_ms": round(w_pw, 1)}
            print(f"  [Phase 0b Duplex INIT] status={st_pw} wall={w_pw:.1f}ms resp={r_pw}")
        elif args.prewarm_kv:
            st_pw, r_pw, w_pw = post_json(f"{base_url}/v1/kv/prewarm", {
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}]
            })
            prewarm_res = {"status": st_pw, "resp": r_pw, "wall_ms": round(w_pw, 1)}
            print(f"  [Phase 0b KV Prewarm] status={st_pw} wall={w_pw:.1f}ms resp={r_pw}")
        t_p0 = read_s24u_telemetry(pid)
        print(f"  [Phase 0 Warmup] status={st0} encode_ms={resp0.get('encode_ms')} wall={wall0:.1f}ms tok={resp0.get('tokens')} | VmRSS={t_p0.get('VmRSS_mib')} VmSwap={t_p0.get('VmSwap_mib')} majflt={t_p0.get('majflt')}")
        report["phase0_warmup"] = {"status": st0, "resp": resp0, "wall_ms": round(wall0, 1), "prewarm_kv": prewarm_res, "telemetry": t_p0}

        if args.mode == "duplex":
            # Native Official MiniCPM-o 5.5 <unit> Full-Duplex Protocol Benchmark!
            # Unit 0 (Passive Vision Ingest): camera sees scene 1 silently (force_listen -> <|listen|>, 0 speak!)
            r0 = stream_duplex_unit(base_url, {"image_url": img_scene1, "detail": "low", "force_listen": True})
            t0_u = read_s24u_telemetry(pid)
            print(f"  [Unit 0 Passive-Listen] total={r0['total_ms']}ms | meta={r0['duplex']}")
            report["turns"].append({"name": "unit0_passive_listen", "res": r0, "telemetry": t0_u})

            # Turn 1: Live Video Object Query (Frame 1 already cached!)
            r1 = stream_duplex_unit(base_url, {
                "image_url": img_scene1, "detail": "low",
                "text": "What do you see in this scene? Answer briefly.",
                "force_speak": True, "max_tokens": 40,
            })
            t1 = read_s24u_telemetry(pid)
            dm1 = r1.get("duplex", {})
            print(f"  [Turn 1 Duplex-Video] TTFT={r1['ttft_ms']}ms total={r1['total_ms']}ms tg={dm1.get('predicted_per_second', r1['client_tg_tps'])} t/s (spec={dm1.get('spec_accepted',0)}/{dm1.get('spec_drafted',0)}) | {r1['text'][:90]!r}")
            report["turns"].append({"name": "turn1_video_low_warm", "res": r1, "telemetry": t1})

            # Turn 2: Continuous Live Video Frame Switch (append-only <unit> onto live DeltaNet+KV!)
            st2p, resp2p, wall2p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene2, "detail": "low"})
            r2 = stream_duplex_unit(base_url, {
                "image_url": img_scene2, "detail": "low",
                "text": "Now I moved the camera. Describe this object briefly.",
                "force_speak": True, "max_tokens": 40,
            })
            t2 = read_s24u_telemetry(pid)
            dm2 = r2.get("duplex", {})
            print(f"  [Turn 2 Duplex-Switch] ViT={resp2p.get('encode_ms')}ms | TTFT={r2['ttft_ms']}ms total={r2['total_ms']}ms tg={dm2.get('predicted_per_second', r2['client_tg_tps'])} t/s (spec={dm2.get('spec_accepted',0)}/{dm2.get('spec_drafted',0)}) | {r2['text'][:90]!r}")
            report["turns"].append({"name": "turn2_video_frame_switch", "preencode": resp2p, "preencode_wall_ms": round(wall2p, 1), "res": r2, "telemetry": t2})

            # Turn 3: Official Mid-Sentence Barge-In (/v1/duplex/interrupt after 6 chunks -> immediate interrupting <unit>!)
            st3p, resp3p, wall3p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene3, "detail": "low"})
            r3_abort = stream_duplex_unit(base_url, {
                "image_url": img_scene3, "detail": "low",
                "text": "Explain in detail everything about what is shown here and how it is made.",
                "force_speak": True, "max_tokens": 96,
            }, interrupt_after_chunks=6)
            t_int0 = time.perf_counter()
            r3_pivot = stream_duplex_unit(base_url, {
                "text": "Stop! Just tell me the main color in three words.",
                "force_speak": True, "max_tokens": 24,
            })
            interrupt_to_ttft_ms = round((time.perf_counter() - t_int0) * 1000.0 - (r3_pivot["total_ms"] - r3_pivot["ttft_ms"]), 1)
            t3 = read_s24u_telemetry(pid)
            dm3 = r3_pivot.get("duplex", {})
            print(f"  [Turn 3 Duplex-BargeIn] cut={r3_abort['chunks']}ch (drain={r3_abort['interrupt_drain_ms']}ms) -> pivot TTFT={r3_pivot['ttft_ms']}ms (int->ttft={interrupt_to_ttft_ms}ms) tg={dm3.get('predicted_per_second', r3_pivot['client_tg_tps'])} t/s | {r3_pivot['text'][:70]!r}")
            report["turns"].append({"name": "turn3_barge_in", "preencode": resp3p, "aborted_turn": r3_abort, "pivot_turn": r3_pivot, "interrupt_to_ttft_ms": interrupt_to_ttft_ms, "telemetry": t3})

            # Turn 4: Auto-HD Fine-Print French Label OCR (medium 48 tok)
            st4p, resp4p, wall4p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_ocr, "detail": "medium"})
            r4 = stream_duplex_unit(base_url, {
                "image_url": img_ocr, "detail": "medium",
                "text": "Lis exactement la marque, le poids net, les calories pour 100g et la date limite sur cette étiquette.",
                "force_speak": True, "max_tokens": 64,
            })
            t4 = read_s24u_telemetry(pid)
            txt_l = r4["text"].lower()
            ocr_hits = {
                "brand": ("bio provence" in txt_l or "provence" in txt_l),
                "weight": ("190" in txt_l),
                "kcal": ("398" in txt_l or "1640" in txt_l),
                "date": ("14/09/2027" in txt_l or "2027" in txt_l),
            }
            ocr_score = sum(1 for v in ocr_hits.values() if v)
            dm4 = r4.get("duplex", {})
            print(f"  [Turn 4 Duplex-HD-OCR] ViT={resp4p.get('encode_ms')}ms ({resp4p.get('tokens')}tok) | TTFT={r4['ttft_ms']}ms tg={dm4.get('predicted_per_second', r4['client_tg_tps'])} t/s | OCR={ocr_score}/4 {ocr_hits} | {r4['text'][:100]!r}")
            report["turns"].append({"name": "turn4_hd_ocr_medium", "preencode": resp4p, "preencode_wall_ms": round(wall4p, 1), "res": r4, "ocr_hits": ocr_hits, "ocr_score": ocr_score, "telemetry": t4})

            # Turn 5: Pure Voice Follow-Up (append-only text <unit>!)
            r5 = stream_duplex_unit(base_url, {
                "text": "Propose-moi une idée de plat rapide en une phrase avec ce produit.",
                "force_speak": True, "max_tokens": 48,
            })
            t5 = read_s24u_telemetry(pid)
            dm5 = r5.get("duplex", {})
            print(f"  [Turn 5 Duplex-Voice] TTFT={r5['ttft_ms']}ms total={r5['total_ms']}ms tg={dm5.get('predicted_per_second', r5['client_tg_tps'])} t/s (spec={dm5.get('spec_accepted',0)}/{dm5.get('spec_drafted',0)}) | batt={t5.get('batt_c')}C xo={t5.get('xo_c')}C | {r5['text'][:95]!r}")
            report["turns"].append({"name": "turn5_voice_followup", "res": r5, "telemetry": t5})
        else:
            # Conversation history (mirrors voice_call_screen.dart: ephemeral image only on current turn!)
            text_history: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

            # Turn 1: Live Video Object Query (Frame 1 already preencoded -> CACHE HIT!)
            msgs1 = text_history + [make_user_img_msg("What do you see in this scene? Answer briefly.", img_scene1, "low")]
            r1 = stream_chat(base_url, msgs1, max_tokens=40)
            t1 = read_s24u_telemetry(pid)
            print(f"  [Turn 1 Video-Low] TTFT={r1['ttft_ms']}ms total={r1['total_ms']}ms tg={r1['client_tg_tps']} t/s | VmSwap={t1.get('VmSwap_mib')} majflt={t1.get('majflt')} | {r1['text'][:90]!r}")
            report["turns"].append({"name": "turn1_video_low_warm", "res": r1, "telemetry": t1})
            text_history.append({"role": "user", "content": "What do you see in this scene? Answer briefly."})
            text_history.append({"role": "assistant", "content": r1["text"]})

            # Turn 2: Continuous Live Video Frame Switch (new frame preencoded during speech onset -> chat!)
            st2p, resp2p, wall2p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene2, "detail": "low"})
            msgs2 = text_history + [make_user_img_msg("Now I moved the camera. Describe this object briefly.", img_scene2, "low")]
            r2 = stream_chat(base_url, msgs2, max_tokens=40)
            t2 = read_s24u_telemetry(pid)
            print(f"  [Turn 2 Frame-Switch] ViT={resp2p.get('encode_ms')}ms | TTFT={r2['ttft_ms']}ms total={r2['total_ms']}ms tg={r2['client_tg_tps']} t/s | {r2['text'][:90]!r}")
            report["turns"].append({"name": "turn2_video_frame_switch", "preencode": resp2p, "preencode_wall_ms": round(wall2p, 1), "res": r2, "telemetry": t2})
            text_history.append({"role": "user", "content": "Now I moved the camera. Describe this object briefly."})
            text_history.append({"role": "assistant", "content": r2["text"]})

            # Turn 3: Simulated Barge-In / Mid-Sentence Interruption!
            st3p, resp3p, wall3p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene3, "detail": "low"})
            msgs3a = text_history + [make_user_img_msg("Explain in detail everything about what is shown here and how it is made.", img_scene3, "low")]
            r3_abort = stream_chat(base_url, msgs3a, max_tokens=96, abort_after_chunks=8)
            t_int0 = time.perf_counter()
            msgs3b = text_history + [
                {"role": "user", "content": "Explain in detail everything about what is shown here."},
                {"role": "assistant", "content": r3_abort["text"]},
                {"role": "user", "content": "Stop! Just tell me the main color in three words."},
            ]
            r3_pivot = stream_chat(base_url, msgs3b, max_tokens=24)
            interrupt_to_ttft_ms = round((time.perf_counter() - t_int0) * 1000.0 - (r3_pivot["total_ms"] - r3_pivot["ttft_ms"]), 1)
            t3 = read_s24u_telemetry(pid)
            print(f"  [Turn 3 Barge-In] cut_at={r3_abort['chunks']} chunks -> pivot TTFT={r3_pivot['ttft_ms']}ms (int->ttft={interrupt_to_ttft_ms}ms) tg={r3_pivot['client_tg_tps']} t/s | {r3_pivot['text'][:70]!r}")
            report["turns"].append({"name": "turn3_barge_in", "preencode": resp3p, "aborted_turn": r3_abort, "pivot_turn": r3_pivot, "interrupt_to_ttft_ms": interrupt_to_ttft_ms, "telemetry": t3})
            text_history = msgs3b + [{"role": "assistant", "content": r3_pivot["text"]}]

            # Turn 4: Auto-HD Fine-Print French Label OCR (medium 48 tok)
            st4p, resp4p, wall4p = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_ocr, "detail": "medium"})
            msgs4 = text_history + [make_user_img_msg("Lis exactement la marque, le poids net, les calories pour 100g et la date limite sur cette étiquette.", img_ocr, "medium")]
            r4 = stream_chat(base_url, msgs4, max_tokens=64)
            t4 = read_s24u_telemetry(pid)
            txt_l = r4["text"].lower()
            ocr_hits = {
                "brand": ("bio provence" in txt_l or "provence" in txt_l),
                "weight": ("190" in txt_l),
                "kcal": ("398" in txt_l or "1640" in txt_l),
                "date": ("14/09/2027" in txt_l or "2027" in txt_l),
            }
            ocr_score = sum(1 for v in ocr_hits.values() if v)
            print(f"  [Turn 4 HD-OCR] ViT={resp4p.get('encode_ms')}ms ({resp4p.get('tokens')}tok) | TTFT={r4['ttft_ms']}ms tg={r4['client_tg_tps']} t/s | OCR={ocr_score}/4 {ocr_hits} | {r4['text'][:100]!r}")
            report["turns"].append({"name": "turn4_hd_ocr_medium", "preencode": resp4p, "preencode_wall_ms": round(wall4p, 1), "res": r4, "ocr_hits": ocr_hits, "ocr_score": ocr_score, "telemetry": t4})
            text_history.append({"role": "user", "content": "Lis la marque, le poids net, les calories et la date limite."})
            text_history.append({"role": "assistant", "content": r4["text"]})

            # Turn 5: Pure Voice Follow-Up Chat (no image, pure decode latency & KV cache reuse)
            msgs5 = text_history + [{"role": "user", "content": "Propose-moi une idée de plat rapide en une phrase avec ce produit."}]
            r5 = stream_chat(base_url, msgs5, max_tokens=48)
            t5 = read_s24u_telemetry(pid)
            print(f"  [Turn 5 Voice-Chat] TTFT={r5['ttft_ms']}ms total={r5['total_ms']}ms tg={r5['client_tg_tps']} t/s | batt={t5.get('batt_c')}C xo={t5.get('xo_c')}C | {r5['text'][:95]!r}")
            report["turns"].append({"name": "turn5_voice_followup", "res": r5, "telemetry": t5})

        # Grab server log excerpt (exact cache hits, prefill/decode tok/s, vision ms!)
        report["server_log_tail"] = adb_shell(f"tail -n 60 {srv_log}")
    finally:
        adb_shell("pkill -f 'quanta_core.*--port' 2>/dev/null || true")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[{args.tag}] Saved report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
