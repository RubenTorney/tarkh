#!/usr/bin/env python3
"""Live Terminal Showcase for Tarkh Qwen4-35B-A3B running natively on Galaxy S24 Ultra."""
import argparse, json, sys, time, urllib.request

CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18094/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-mobile")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument(
        "--prompt",
        default="Write a clean, idiomatic Python TTL LRU cache using OrderedDict and time.monotonic, with get() and put() methods.",
    )
    ap.add_argument(
        "--system",
        default="You are a concise senior software engineer. Output clean, working code directly.",
    )
    args = ap.parse_args()

    print(f"{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════════╗{RESET}")
    print(f"{BOLD}{CYAN}║  TARKH ARM64 ENGINE · Qwen4-35B-A3B · Samsung Galaxy S24 Ultra 12GB ║{RESET}")
    print(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════════╝{RESET}")
    print(f"{DIM}Endpoint: {args.url} | Model: {args.model}{RESET}")
    print(f"{YELLOW}▶ Prompt:{RESET} {args.prompt}\n")
    sys.stdout.flush()

    payload = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "stream": True,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ],
    }

    t0 = time.time()
    t_first = None
    timings = {}
    n_chunks = 0
    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            ch = obj.get("choices", [{}])[0]
            delta = ch.get("delta", {})
            tok = delta.get("content") or delta.get("reasoning_content") or ""
            if tok:
                if t_first is None:
                    t_first = time.time()
                n_chunks += 1
                sys.stdout.write(tok)
                sys.stdout.flush()

    t1 = time.time()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = max(t1 - (t_first or t0), 1e-6)
    pp_n = timings.get("prompt_n", 0)
    pp_ms = timings.get("prompt_ms", ttft * 1000.0)
    pp_tps = (pp_n / (pp_ms / 1000.0)) if pp_ms > 0 and pp_n > 0 else 0.0
    tg_n = timings.get("predicted_n", n_chunks)
    tg_tps = timings.get("predicted_per_second", tg_n / gen_s)
    sd = timings.get("spec_drafted", 0)
    sa = timings.get("spec_accepted", 0)
    acc_str = f" | MTP acc: {sa}/{sd} ({100.0 * sa / sd:.1f}%)" if sd > 0 else ""

    print(f"\n\n{BOLD}{GREEN}────────────────────────────────────────────────────────────────────────{RESET}")
    print(
        f"{BOLD}{GREEN}⚡ Prefill: {pp_tps:.1f} tok/s ({pp_n} tok, TTFT {ttft:.2f}s) | "
        f"Decode: {tg_tps:.2f} tok/s ({tg_n} tok in {gen_s:.2f}s){acc_str}{RESET}"
    )
    print(f"{BOLD}{GREEN}────────────────────────────────────────────────────────────────────────{RESET}")


if __name__ == "__main__":
    main()
