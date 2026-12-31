#!/usr/bin/env python3
"""
Tarkh Desktop & Raspberry Pi 5 Live Video + Image + Native <unit> Duplex + OCR Benchmark
========================================================================================
Exact host-native mirror of `bench_o55_mobile_live_video.py` for Linux x86_64 Desktop and
Raspberry Pi 5 (ARM64 Cortex-A76), enforcing clean-silicon hygiene (thermal, loadavg,
page-cache warmup, majflt, VmRSS, VmSwap).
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

SYSTEM_PROMPT = (
    "You are Tarkh, a fast, helpful voice and vision assistant running locally. "
    "Answer concisely in 1 to 2 short spoken sentences matching the user's language. "
    "Be direct, accurate, and avoid markdown bullets or filler."
)


def read_host_telemetry(pid: Optional[int] = None) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    try:
        res["load1"] = round(os.getloadavg()[0], 2)
    except Exception:
        pass
    # Raspberry Pi 5 / Linux thermal sensor
    for tz in ("/sys/class/thermal/thermal_zone0/temp", "/sys/class/thermal/thermal_zone1/temp"):
        p = Path(tz)
        if p.exists():
            try:
                v = int(p.read_text().strip())
                res["cpu_c"] = round(v / 1000.0, 1)
                break
            except Exception:
                pass
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith(("MemAvailable:", "SwapFree:", "MemTotal:")):
                k, rest = ln.split(":", 1)
                res[k + "_mib"] = round(int(rest.strip().split()[0]) / 1024.0, 1)
    except Exception:
        pass
    if pid:
        try:
            for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
                if ln.startswith(("VmRSS:", "VmSwap:", "RssAnon:", "RssFile:")):
                    k, rest = ln.split(":", 1)
                    res[k + "_mib"] = round(int(rest.strip().split()[0]) / 1024.0, 1)
            st = Path(f"/proc/{pid}/stat").read_text().split()
            res["majflt"] = int(st[11])
        except Exception:
            pass
    return res


def img_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def post_json(url: str, payload: Dict[str, Any], timeout: int = 180) -> Tuple[int, Dict[str, Any], float]:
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


def stream_chat(base_url: str, messages: List[Dict[str, Any]], max_tokens: int = 48, abort_after_chunks: int = 0) -> Dict[str, Any]:
    payload = {
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    parts: List[str] = []
    timings: Dict[str, Any] = {}
    aborted = False
    with urllib.request.urlopen(req, timeout=180) as resp:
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
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c = (choices[0].get("delta") or {}).get("content") or ""
                if c:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    parts.append(c)
                    chunks += 1
                    if abort_after_chunks > 0 and chunks >= abort_after_chunks:
                        aborted = True
                        break
    total_ms = (time.perf_counter() - t0) * 1000.0
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    est_tps = (max(0, chunks - 1) / (gen_ms / 1000.0)) if chunks > 1 else 0.0
    return {
        "text": "".join(parts).strip(),
        "chunks": chunks,
        "aborted": aborted,
        "ttft_ms": round(ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "client_tg_tps": round(est_tps, 2),
        "timings": timings,
    }


def stream_duplex_unit(base_url: str, payload: Dict[str, Any], interrupt_after_chunks: int = 0) -> Dict[str, Any]:
    req_body = dict(payload)
    req_body.setdefault("stream", True)
    req = urllib.request.Request(
        f"{base_url}/v1/duplex/unit",
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    parts: List[str] = []
    meta: Dict[str, Any] = {}
    int_sent = False
    int_t = None
    with urllib.request.urlopen(req, timeout=180) as resp:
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
            if isinstance(obj.get("duplex"), dict):
                meta = obj["duplex"]
            elif obj.get("is_listen") is True:
                meta = obj
            choices = obj.get("choices") or []
            if choices:
                c = (choices[0].get("delta") or {}).get("content") or ""
                if c:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    parts.append(c)
                    chunks += 1
                    if interrupt_after_chunks > 0 and not int_sent and chunks >= interrupt_after_chunks:
                        int_sent = True
                        int_t = time.perf_counter()
                        post_json(f"{base_url}/v1/duplex/interrupt", {})
    total_ms = (time.perf_counter() - t0) * 1000.0
    drain_ms = round((time.perf_counter() - int_t) * 1000.0, 1) if int_t else 0.0
    gen_ms = max(1.0, total_ms - (ttft_ms or total_ms))
    est_tps = (max(0, chunks - 1) / (gen_ms / 1000.0)) if chunks > 1 else 0.0
    return {
        "text": "".join(parts).strip() or meta.get("text", ""),
        "chunks": chunks,
        "interrupt_drain_ms": drain_ms,
        "ttft_ms": round(ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "client_tg_tps": round(est_tps, 2),
        "duplex": meta,
    }


def make_user_img_msg(prompt: str, data_uri: str, detail: str = "low") -> Dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_uri, "detail": detail}},
            {"type": "text", "text": prompt},
        ],
    }


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: int = 120) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--port", type=int, default=18180)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--prewarm-kv", action="store_true")
    ap.add_argument("--mode", choices=["simplex", "duplex"], default="simplex")
    args = ap.parse_args()

    t_init = read_host_telemetry()
    print(f"[{args.tag}] Pre-flight: cpu={t_init.get('cpu_c')}C load1={t_init.get('load1')} MemAvail={t_init.get('MemAvailable_mib')} MiB")

    img_dir = Path(args.img_dir)
    img_scene1 = img_to_data_uri(img_dir / "test-1.jpeg")
    img_scene2 = img_to_data_uri(img_dir / "product_01.jpg")
    img_scene3 = img_to_data_uri(img_dir / "product_02.jpg")
    img_ocr = img_to_data_uri(img_dir / "fr_label_ocr.jpg")

    cmd = [
        args.binary, "--model", args.model, "--mmproj", args.mmproj,
        "--threads", str(args.threads), "--ctx", str(args.ctx),
        "--server", "--host", "127.0.0.1", "--port", str(args.port),
    ] + (args.extra_args.split() if args.extra_args.strip() else [])

    srv_log = Path(f"/tmp/bench_host_{args.tag}.log")
    t_boot0 = time.perf_counter()
    with srv_log.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            if not wait_ready(base_url, proc, timeout_s=120):
                print(f"[{args.tag}] FAILED TO BOOT:\n" + srv_log.read_text()[-2000:])
                return 1
            boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 1)
            t_boot = read_host_telemetry(proc.pid)
            print(f"[{args.tag}] READY in {boot_ms}ms | VmRSS={t_boot.get('VmRSS_mib')} MiB VmSwap={t_boot.get('VmSwap_mib')} MiB majflt={t_boot.get('majflt')}")

            report: Dict[str, Any] = {
                "tag": args.tag,
                "mode": args.mode,
                "model": os.path.basename(args.model),
                "mmproj": os.path.basename(args.mmproj),
                "threads": args.threads,
                "extra_args": args.extra_args,
                "boot_ms": boot_ms,
                "telemetry_preflight": t_init,
                "telemetry_boot": t_boot,
                "turns": [],
            }

            st0, resp0, wall0 = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene1, "detail": "low"})
            pw_res = None
            if args.mode == "duplex":
                st_pw, r_pw, w_pw = post_json(f"{base_url}/v1/duplex/init", {"system_prompt": SYSTEM_PROMPT})
                pw_res = {"status": st_pw, "resp": r_pw, "wall_ms": round(w_pw, 1)}
                print(f"  [Phase 0b Duplex INIT] wall={w_pw:.1f}ms resp={r_pw}")
            elif args.prewarm_kv:
                st_pw, r_pw, w_pw = post_json(f"{base_url}/v1/kv/prewarm", {"messages": [{"role": "system", "content": SYSTEM_PROMPT}]})
                pw_res = {"status": st_pw, "resp": r_pw, "wall_ms": round(w_pw, 1)}
                print(f"  [Phase 0b KV Prewarm] wall={w_pw:.1f}ms resp={r_pw}")
            print(f"  [Phase 0 ViT Warmup] encode_ms={resp0.get('encode_ms')} wall={wall0:.1f}ms tok={resp0.get('tokens')}")
            report["phase0_warmup"] = {"resp": resp0, "wall_ms": round(wall0, 1), "prewarm": pw_res}

            if args.mode == "duplex":
                r0 = stream_duplex_unit(base_url, {"image_url": img_scene1, "detail": "low", "force_listen": True})
                print(f"  [Unit 0 Passive-Listen] total={r0['total_ms']}ms | meta={r0['duplex']}")
                report["turns"].append({"name": "unit0_passive_listen", "res": r0})

                r1 = stream_duplex_unit(base_url, {"image_url": img_scene1, "detail": "low", "text": "What do you see in this scene? Answer briefly.", "force_speak": True, "max_tokens": 40})
                dm1 = r1.get("duplex", {})
                print(f"  [Turn 1 Duplex-Video] TTFT={r1['ttft_ms']}ms total={r1['total_ms']}ms tg={dm1.get('predicted_per_second', r1['client_tg_tps']):.1f} t/s | {r1['text'][:85]!r}")
                report["turns"].append({"name": "turn1_video_low_warm", "res": r1})

                _, resp2p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene2, "detail": "low"})
                r2 = stream_duplex_unit(base_url, {"image_url": img_scene2, "detail": "low", "text": "Now I moved the camera. Describe this object briefly.", "force_speak": True, "max_tokens": 40})
                dm2 = r2.get("duplex", {})
                print(f"  [Turn 2 Duplex-Switch] ViT={resp2p.get('encode_ms')}ms | TTFT={r2['ttft_ms']}ms total={r2['total_ms']}ms tg={dm2.get('predicted_per_second', r2['client_tg_tps']):.1f} t/s | {r2['text'][:85]!r}")
                report["turns"].append({"name": "turn2_video_frame_switch", "preencode": resp2p, "res": r2})

                _, resp3p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene3, "detail": "low"})
                r3a = stream_duplex_unit(base_url, {"image_url": img_scene3, "detail": "low", "text": "Explain in detail everything about what is shown here and how it is made.", "force_speak": True, "max_tokens": 96}, interrupt_after_chunks=6)
                r3b = stream_duplex_unit(base_url, {"text": "Stop! Just tell me the main color in three words.", "force_speak": True, "max_tokens": 24})
                dm3 = r3b.get("duplex", {})
                print(f"  [Turn 3 Duplex-BargeIn] cut={r3a['chunks']}ch (drain={r3a['interrupt_drain_ms']}ms) -> pivot TTFT={r3b['ttft_ms']}ms tg={dm3.get('predicted_per_second', r3b['client_tg_tps']):.1f} t/s | {r3b['text'][:70]!r}")
                report["turns"].append({"name": "turn3_barge_in", "aborted_turn": r3a, "pivot_turn": r3b})

                _, resp4p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_ocr, "detail": "medium"})
                r4 = stream_duplex_unit(base_url, {"image_url": img_ocr, "detail": "medium", "text": "Lis exactement la marque, le poids net, les calories pour 100g et la date limite sur cette étiquette.", "force_speak": True, "max_tokens": 64})
                txt_l = r4["text"].lower()
                ocr = {"brand": ("bio provence" in txt_l or "provence" in txt_l), "weight": ("190" in txt_l), "kcal": ("398" in txt_l or "1640" in txt_l), "date": ("14/09/2027" in txt_l or "2027" in txt_l)}
                dm4 = r4.get("duplex", {})
                print(f"  [Turn 4 Duplex-HD-OCR] ViT={resp4p.get('encode_ms')}ms | TTFT={r4['ttft_ms']}ms tg={dm4.get('predicted_per_second', r4['client_tg_tps']):.1f} t/s | OCR={sum(ocr.values())}/4 | {r4['text'][:90]!r}")
                report["turns"].append({"name": "turn4_hd_ocr_medium", "preencode": resp4p, "res": r4, "ocr_hits": ocr, "ocr_score": sum(ocr.values())})

                r5 = stream_duplex_unit(base_url, {"text": "Propose-moi une idée de plat rapide en une phrase avec ce produit.", "force_speak": True, "max_tokens": 48})
                dm5 = r5.get("duplex", {})
                t_end = read_host_telemetry(proc.pid)
                print(f"  [Turn 5 Duplex-Voice] TTFT={r5['ttft_ms']}ms total={r5['total_ms']}ms tg={dm5.get('predicted_per_second', r5['client_tg_tps']):.1f} t/s | cpu={t_end.get('cpu_c')}C majflt={t_end.get('majflt')} | {r5['text'][:85]!r}")
                report["turns"].append({"name": "turn5_voice_followup", "res": r5, "telemetry": t_end})
            else:
                hist: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
                r1 = stream_chat(base_url, hist + [make_user_img_msg("What do you see in this scene? Answer briefly.", img_scene1, "low")], 40)
                print(f"  [Turn 1 Video-Low] TTFT={r1['ttft_ms']}ms total={r1['total_ms']}ms tg={r1['client_tg_tps']} t/s | {r1['text'][:85]!r}")
                report["turns"].append({"name": "turn1_video_low_warm", "res": r1})
                hist += [{"role": "user", "content": "What do you see in this scene? Answer briefly."}, {"role": "assistant", "content": r1["text"]}]

                _, resp2p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene2, "detail": "low"})
                r2 = stream_chat(base_url, hist + [make_user_img_msg("Now I moved the camera. Describe this object briefly.", img_scene2, "low")], 40)
                print(f"  [Turn 2 Frame-Switch] ViT={resp2p.get('encode_ms')}ms | TTFT={r2['ttft_ms']}ms total={r2['total_ms']}ms tg={r2['client_tg_tps']} t/s | {r2['text'][:85]!r}")
                report["turns"].append({"name": "turn2_video_frame_switch", "preencode": resp2p, "res": r2})
                hist += [{"role": "user", "content": "Now I moved the camera. Describe this object briefly."}, {"role": "assistant", "content": r2["text"]}]

                _, resp3p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_scene3, "detail": "low"})
                r3a = stream_chat(base_url, hist + [make_user_img_msg("Explain in detail everything about what is shown here and how it is made.", img_scene3, "low")], 96, abort_after_chunks=8)
                hist3b = hist + [{"role": "user", "content": "Explain in detail everything about what is shown here."}, {"role": "assistant", "content": r3a["text"]}, {"role": "user", "content": "Stop! Just tell me the main color in three words."}]
                r3b = stream_chat(base_url, hist3b, 24)
                print(f"  [Turn 3 Barge-In] cut={r3a['chunks']}ch -> pivot TTFT={r3b['ttft_ms']}ms tg={r3b['client_tg_tps']} t/s | {r3b['text'][:70]!r}")
                report["turns"].append({"name": "turn3_barge_in", "aborted_turn": r3a, "pivot_turn": r3b})
                hist = hist3b + [{"role": "assistant", "content": r3b["text"]}]

                _, resp4p, _ = post_json(f"{base_url}/v1/vision/preencode", {"image_url": img_ocr, "detail": "medium"})
                r4 = stream_chat(base_url, hist + [make_user_img_msg("Lis exactement la marque, le poids net, les calories pour 100g et la date limite sur cette étiquette.", img_ocr, "medium")], 64)
                txt_l = r4["text"].lower()
                ocr = {"brand": ("bio provence" in txt_l or "provence" in txt_l), "weight": ("190" in txt_l), "kcal": ("398" in txt_l or "1640" in txt_l), "date": ("14/09/2027" in txt_l or "2027" in txt_l)}
                print(f"  [Turn 4 HD-OCR] ViT={resp4p.get('encode_ms')}ms | TTFT={r4['ttft_ms']}ms tg={r4['client_tg_tps']} t/s | OCR={sum(ocr.values())}/4 | {r4['text'][:90]!r}")
                report["turns"].append({"name": "turn4_hd_ocr_medium", "preencode": resp4p, "res": r4, "ocr_hits": ocr, "ocr_score": sum(ocr.values())})
                hist += [{"role": "user", "content": "Lis la marque, le poids net, les calories et la date limite."}, {"role": "assistant", "content": r4["text"]}]

                r5 = stream_chat(base_url, hist + [{"role": "user", "content": "Propose-moi une idée de plat rapide en une phrase avec ce produit."}], 48)
                t_end = read_host_telemetry(proc.pid)
                print(f"  [Turn 5 Voice-Chat] TTFT={r5['ttft_ms']}ms total={r5['total_ms']}ms tg={r5['client_tg_tps']} t/s | cpu={t_end.get('cpu_c')}C majflt={t_end.get('majflt')} | {r5['text'][:85]!r}")
                report["turns"].append({"name": "turn5_voice_followup", "res": r5, "telemetry": t_end})

            report["server_log_tail"] = "\n".join(srv_log.read_text().splitlines()[-50:])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[{args.tag}] Saved -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
