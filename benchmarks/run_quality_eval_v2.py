#!/usr/bin/env python3
"""
Tarkh v2.0 — Open & Reproducible Quality Benchmark Suite (Unsloth-Style Protocol)
=================================================================================
Evaluates ANY local OpenAI / llama.cpp-compatible server (`quanta_core --serve` OR
`llama-server`) on a frozen, deterministic (`seed=42`) benchmark suite derived directly
from official Hugging Face datasets:

  1. MMLU (5-shot, cais/mmlu, 57 subjects x 20 stratified = 1,140 questions)
  2. ARC-Challenge (0-shot, allenai/ai2_arc, FULL 1,172 test questions, acc_norm)
  3. HellaSwag (0-shot, Rowan/hellaswag, 1,000 val items, acc_norm)
  4. WinoGrande (0-shot, allenai/winogrande winogrande_xl, FULL 1,267 val items)
  5. GSM8K (4-shot CoT, openai/gsm8k main test, 200 items, greedy temp=0.0)
  6. HumanEval (pass@1, openai/openai_humaneval, FULL 164/164, greedy temp=0.0,
     isolated Python unit-test execution)

Usage:
  # Step 1: Build the frozen deterministic benchmark pack once (seed=42)
  python3 benchmarks/run_quality_eval_v2.py build-pack --out tarkh_quality_pack_v2.json

  # Step 2: Evaluate a Tarkh v2.0 server (`quanta_core --model model.tarkh --serve --port 8080`)
  python3 benchmarks/run_quality_eval_v2.py eval \
      --url http://127.0.0.1:8080 --name Qwen4-35B-Tarkh-v2 \
      --pack tarkh_quality_pack_v2.json --tasks gsm8k,humaneval --workers 1 \
      --out results_qwen4_tarkh.json

  # Step 3: Evaluate an Unsloth / community GGUF server (`llama-server -m model.gguf -ngl 99 -np 8 --port 8081`)
  python3 benchmarks/run_quality_eval_v2.py eval \
      --url http://127.0.0.1:8081 --name Qwen4-35B-UD-Q4_K_M \
      --pack tarkh_quality_pack_v2.json --tasks mmlu,arc,hellaswag,winogrande,gsm8k,humaneval --workers 8 \
      --out results_qwen4_q4km.json

Author: Ruben Torney (rubentorney.com)
License: Apache-2.0
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict

SEED = 42

MMLU_SUBCATS = {
    "abstract_algebra": "STEM", "anatomy": "STEM", "astronomy": "STEM",
    "college_biology": "STEM", "college_chemistry": "STEM", "college_computer_science": "STEM",
    "college_mathematics": "STEM", "college_physics": "STEM", "computer_security": "STEM",
    "conceptual_physics": "STEM", "electrical_engineering": "STEM", "elementary_mathematics": "STEM",
    "high_school_biology": "STEM", "high_school_chemistry": "STEM", "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM", "high_school_physics": "STEM", "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    "formal_logic": "Humanities", "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities", "high_school_world_history": "Humanities",
    "international_law": "Humanities", "jurisprudence": "Humanities", "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities", "moral_scenarios": "Humanities", "philosophy": "Humanities",
    "prehistory": "Humanities", "professional_law": "Humanities", "world_religions": "Humanities",
    "econometrics": "Social Sciences", "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences", "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences", "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences", "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences", "security_studies": "Social Sciences",
    "sociology": "Social Sciences", "us_foreign_policy": "Social Sciences",
    "business_ethics": "Other", "clinical_knowledge": "Other", "college_medicine": "Other",
    "global_facts": "Other", "human_aging": "Other", "management": "Other", "marketing": "Other",
    "medical_genetics": "Other", "miscellaneous": "Other", "nutrition": "Other",
    "professional_accounting": "Other", "professional_medicine": "Other", "virology": "Other",
}


def _clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text).replace("  ", " ")
    return text.strip()


def _fmt_mmlu_q(q: str, choices: list[str], ans_idx: int | None = None) -> str:
    letters = ["A", "B", "C", "D"]
    s = q.strip() + "\n"
    for L, c in zip(letters, choices):
        s += f"{L}. {c.strip()}\n"
    s += "Answer:"
    if ans_idx is not None:
        s += f" {letters[ans_idx]}\n\n"
    return s


def cmd_build_pack(out_path: str) -> None:
    from datasets import load_dataset

    print("1/7 Loading WikiText-2 raw test (Salesforce/wikitext)...", flush=True)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wikitext2_exact = "\n".join([x["text"] for x in wt])

    print("2/7 Loading MMLU 5-shot (cais/mmlu, 57 subjects x 20 stratified)...", flush=True)
    mmlu_dev = load_dataset("cais/mmlu", "all", split="dev")
    mmlu_test = load_dataset("cais/mmlu", "all", split="test")
    dev_by_subj, test_by_subj = defaultdict(list), defaultdict(list)
    for row in mmlu_dev:
        dev_by_subj[row["subject"]].append(row)
    for row in mmlu_test:
        test_by_subj[row["subject"]].append(row)

    rng = random.Random(SEED)
    mmlu_items = []
    for subj in sorted(test_by_subj.keys()):
        shots = dev_by_subj[subj][:5]
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        prefix = header + "".join(_fmt_mmlu_q(s["question"], s["choices"], int(s["answer"])) for s in shots)
        rows = list(test_by_subj[subj])
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        for idx in sorted(idxs[:20]):
            r = rows[idx]
            mmlu_items.append({
                "id": f"mmlu_{subj}_{idx}",
                "subject": subj,
                "category": MMLU_SUBCATS.get(subj, "Other"),
                "prompt": prefix + _fmt_mmlu_q(r["question"], r["choices"], None),
                "answer": int(r["answer"]),
            })

    print("3/7 Loading ARC-Challenge FULL test split (allenai/ai2_arc)...", flush=True)
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = [{
        "id": r["id"],
        "prompt": f"Question: {r['question'].strip()}\nAnswer:",
        "choices": [f" {t.strip()}" for t in r["choices"]["text"]],
        "answer": int(r["choices"]["label"].index(r["answerKey"])),
    } for r in arc]

    print("4/7 Loading HellaSwag validation (Rowan/hellaswag, 1,000 items)...", flush=True)
    hs = load_dataset("Rowan/hellaswag", split="validation")
    rng_hs = random.Random(SEED)
    hs_idxs = list(range(len(hs)))
    rng_hs.shuffle(hs_idxs)
    hs_items = []
    for idx in sorted(hs_idxs[:1000]):
        r = hs[idx]
        ctx = _clean_hellaswag(r["ctx_a"] + " " + r["ctx_b"].capitalize())
        hs_items.append({
            "id": f"hellaswag_{idx}",
            "prompt": f"{r['activity_label']}: {ctx}",
            "choices": [" " + _clean_hellaswag(e) for e in r["endings"]],
            "answer": int(r["label"]),
        })

    print("5/7 Loading WinoGrande FULL validation split (allenai/winogrande)...", flush=True)
    wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wg_items = []
    for i, r in enumerate(wg):
        pos = r["sentence"].index("_")
        prefix, suffix = r["sentence"][:pos], r["sentence"][pos + 1:]
        wg_items.append({
            "id": f"winogrande_{i}",
            "context1": prefix + r["option1"],
            "context2": prefix + r["option2"],
            "suffix": suffix,
            "answer": int(r["answer"]) - 1,
        })

    print("6/7 Loading GSM8K main test (openai/gsm8k, 200 items, 4-shot CoT)...", flush=True)
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    shots_str = ""
    for i in range(4):
        q = gsm_train[i]["question"].strip()
        a = re.sub(r"<<.*?>>", "", gsm_train[i]["answer"]).strip()
        shots_str += f"Question: {q}\nAnswer: {a}\n\n"
    rng_gsm = random.Random(SEED)
    gsm_idxs = list(range(len(gsm_test)))
    rng_gsm.shuffle(gsm_idxs)
    gsm_items = []
    for idx in sorted(gsm_idxs[:200]):
        r = gsm_test[idx]
        m = re.search(r"####\s*([-+]?[\d,\.]+)", r["answer"])
        gsm_items.append({
            "id": f"gsm8k_{idx}",
            "prompt": shots_str + f"Question: {r['question'].strip()}\nAnswer:",
            "question": r["question"].strip(),
            "gold": m.group(1).replace(",", "").strip(),
        })

    print("7/7 Loading HumanEval FULL 164/164 (openai/openai_humaneval)...", flush=True)
    he = load_dataset("openai/openai_humaneval", split="test")
    he_items = [{
        "task_id": r["task_id"], "prompt": r["prompt"],
        "test": r["test"], "entry_point": r["entry_point"],
    } for r in he]

    pack = {
        "version": "tarkh-quality-pack-v2.0",
        "seed": SEED,
        "counts": {
            "wikitext2_chars": len(wikitext2_exact),
            "mmlu": len(mmlu_items), "arc_challenge": len(arc_items),
            "hellaswag": len(hs_items), "winogrande": len(wg_items),
            "gsm8k": len(gsm_items), "humaneval": len(he_items),
        },
        "wikitext2_text": wikitext2_exact,
        "mmlu": mmlu_items, "arc_challenge": arc_items,
        "hellaswag": hs_items, "winogrande": wg_items,
        "gsm8k": gsm_items, "humaneval": he_items,
    }
    sha = hashlib.sha256(json.dumps(pack, ensure_ascii=False).encode("utf-8")).hexdigest()
    pack["sha256_content"] = sha
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False)
    print(f"Saved frozen pack -> {out_path} (sha256={sha})", flush=True)


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_server(base_url: str, text: str, add_special: bool = True) -> list[int]:
    return post_json(f"{base_url}/tokenize", {"content": text, "add_special": add_special})["tokens"]


def probe_prompt_logprob_mode(base_url: str) -> str:
    toks = tokenize_server(base_url, "The capital of France is Paris", add_special=True)
    r1 = post_json(f"{base_url}/completion", {
        "prompt": toks, "n_predict": 0, "n_probs": 1, "post_sampling_probs": False, "cache_prompt": True,
    })
    if len(r1.get("completion_probabilities") or []) >= len(toks) - 1:
        return "completion_probs"
    r2 = post_json(f"{base_url}/v1/completions", {
        "prompt": toks, "max_tokens": 0, "echo": True, "logprobs": 1, "temperature": 0.0,
    })
    lp = ((r2.get("choices") or [{}])[0].get("logprobs") or {}).get("token_logprobs") or []
    if len(lp) >= len(toks) - 1:
        return "oai_echo"
    raise RuntimeError("Server does not expose prompt token log-probabilities (use llama-server or GPU evaluator for MC log-likelihood).")


def extract_gsm8k_number(text: str) -> str | None:
    for sep in ("\nQuestion:", "\n\nQuestion:", "Question:"):
        if sep in text:
            text = text.split(sep, 1)[0]
    m = re.search(r"####\s*\$?([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m2 = re.search(r"(?:answer is|equals|=)\s*\$?([-+]?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
    if m2:
        return m2.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def gsm8k_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-5
    except Exception:
        return pred.strip() == gold.strip()


def clean_humaneval_completion(prompt: str, raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    if "```" in text:
        m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
        if m:
            block = m.group(1)
            if re.search(r"^def\s+\w+\s*\(", block, flags=re.MULTILINE):
                return block
            text = block
    kept = []
    for i, line in enumerate(text.splitlines()):
        if i > 0 and line and not line[0].isspace():
            if line.startswith(("def ", "class ", "if __name__", "print(", "assert ", "# Test", "# Example", "```")):
                break
        kept.append(line)
    return prompt + "\n".join(kept) + "\n"


def check_humaneval_one(item: dict, raw: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    full_prog = clean_humaneval_completion(item["prompt"], raw) + "\n" + item["test"] + f"\ncheck({item['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_prog)
        tpath = tf.name
    try:
        r = subprocess.run([sys.executable, "-I", tpath], capture_output=True, text=True, timeout=timeout_s)
        return (True, "ok") if r.returncode == 0 else (False, (r.stderr or r.stdout)[-240:].strip())
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        if os.path.exists(tpath):
            os.unlink(tpath)


def cmd_eval(args) -> None:
    t0 = time.time()
    pack = json.load(open(args.pack, encoding="utf-8"))
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    base_url = args.url.rstrip("/")
    report = {"name": args.name, "pack_sha256": pack["sha256_content"], "tasks": tasks, "results": {}}

    need_ll = any(t in tasks for t in ("mmlu", "arc", "hellaswag", "winogrande"))
    ll_mode = probe_prompt_logprob_mode(base_url) if need_ll else None

    def score_seq(full_toks: list[int], prefix_len: int) -> float:
        if ll_mode == "completion_probs":
            r = post_json(f"{base_url}/completion", {
                "prompt": full_toks, "n_predict": 0, "n_probs": 1, "post_sampling_probs": False, "cache_prompt": True,
            })
            cp = r["completion_probabilities"]
            off = len(full_toks) - len(cp)
            tot = 0.0
            for t in range(prefix_len, len(full_toks)):
                e = cp[t - off]
                lp = e.get("logprob")
                if lp is None and e.get("probs"):
                    lp = e["probs"][0].get("logprob", math.log(max(e["probs"][0].get("prob", 1e-12), 1e-12)))
                tot += float(lp)
            return tot
        r = post_json(f"{base_url}/v1/completions", {
            "prompt": full_toks, "max_tokens": 0, "echo": True, "logprobs": 1, "temperature": 0.0,
        })
        lps = r["choices"][0]["logprobs"]["token_logprobs"]
        off = len(full_toks) - len(lps)
        return float(sum(float(lps[t - off]) for t in range(prefix_len, len(full_toks)) if lps[t - off] is not None))

    if "mmlu" in tasks:
        t1 = time.time()
        letters = [" A", " B", " C", " D"]
        l_toks = [tokenize_server(base_url, "Answer:" + L, add_special=False)[-1] for L in letters]

        def run_mmlu(it):
            p_toks = tokenize_server(base_url, it["prompt"], add_special=True)
            r = post_json(f"{base_url}/completion", {
                "prompt": p_toks, "n_predict": 1, "n_probs": 128,
                "post_sampling_probs": False, "temperature": 0.0, "cache_prompt": False,
            })
            found = {}
            cp = r.get("completion_probabilities") or []
            if cp:
                for e in (cp[-1].get("top_logprobs") or cp[-1].get("probs") or []):
                    if e.get("id") in l_toks:
                        lp = e.get("logprob")
                        found[e["id"]] = float(lp if lp is not None else math.log(max(e.get("prob", 1e-12), 1e-12)))
            scores = [found[tid] for tid in l_toks] if len(found) == 4 else [score_seq(p_toks + [tid], len(p_toks)) for tid in l_toks]
            return int(max(range(4), key=lambda k: scores[k]))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            preds = list(ex.map(run_mmlu, pack["mmlu"]))
        corr = [int(preds[i] == pack["mmlu"][i]["answer"]) for i in range(len(preds))]
        acc = 100.0 * sum(corr) / len(preds)
        se = 100.0 * math.sqrt((acc / 100.0) * (1.0 - acc / 100.0) / len(preds))
        by_cat = defaultdict(list)
        for i, it in enumerate(pack["mmlu"]):
            by_cat[it["category"]].append(corr[i])
        report["results"]["mmlu"] = {
            "n": len(preds), "correct": sum(corr), "acc_pct": round(acc, 2), "se_pct": round(se, 2),
            "categories": {c: round(100.0 * sum(v) / len(v), 2) for c, v in sorted(by_cat.items())},
            "elapsed_s": round(time.time() - t1, 1),
        }
        print(f"[{args.name}] MMLU = {acc:.2f}% ± {se:.2f}%", flush=True)

    for bname, key in (("arc", "arc_challenge"), ("hellaswag", "hellaswag"), ("winogrande", "winogrande")):
        if bname not in tasks:
            continue
        t1 = time.time()
        items = pack[key]

        def run_mc(it):
            raw_s, norm_s = [], []
            if bname == "winogrande":
                for ck in ("context1", "context2"):
                    pt = tokenize_server(base_url, it[ck], add_special=True)
                    ft = tokenize_server(base_url, it[ck] + it["suffix"], add_special=True)
                    if len(ft) <= len(pt):
                        ft = pt + tokenize_server(base_url, it["suffix"], add_special=False)
                    lp = score_seq(ft, len(pt))
                    raw_s.append(lp)
                    norm_s.append(lp / max(len(it["suffix"]), 1))
            else:
                pt = tokenize_server(base_url, it["prompt"], add_special=True)
                for ch in it["choices"]:
                    ft = tokenize_server(base_url, it["prompt"] + ch, add_special=True)
                    if len(ft) <= len(pt):
                        ft = pt + tokenize_server(base_url, ch, add_special=False)
                    lp = score_seq(ft, len(pt))
                    raw_s.append(lp)
                    norm_s.append(lp / max(len(ch.strip()), 1))
            return int(max(range(len(raw_s)), key=lambda k: raw_s[k])), int(max(range(len(norm_s)), key=lambda k: norm_s[k]))

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            pairs = list(ex.map(run_mc, items))
        cr = sum(int(pairs[i][0] == items[i]["answer"]) for i in range(len(items)))
        cn = sum(int(pairs[i][1] == items[i]["answer"]) for i in range(len(items)))
        ar, an = 100.0 * cr / len(items), 100.0 * cn / len(items)
        prim = ar if bname == "winogrande" else an
        se = 100.0 * math.sqrt((prim / 100.0) * (1.0 - prim / 100.0) / len(items))
        report["results"][key] = {
            "n": len(items), "acc_norm_pct": round(an, 2), "acc_raw_pct": round(ar, 2),
            "primary_pct": round(prim, 2), "se_pct": round(se, 2), "elapsed_s": round(time.time() - t1, 1),
        }
        print(f"[{args.name}] {key} = {prim:.2f}% ± {se:.2f}%", flush=True)

    if "gsm8k" in tasks:
        t1 = time.time()
        stops = ["\nQuestion:", "\n\nQuestion:", "Question:", "<|im_end|>", "<|eot_id|>", "</s>"]

        def run_gsm(it):
            r = post_json(f"{base_url}/completion", {
                "prompt": it["prompt"], "n_predict": 320, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "stop": stops, "cache_prompt": True,
            }, timeout=600)
            pred = extract_gsm8k_number(r.get("content", ""))
            return gsm8k_equal(pred, it["gold"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            oks = list(ex.map(run_gsm, pack["gsm8k"]))
        acc = 100.0 * sum(oks) / len(oks)
        se = 100.0 * math.sqrt((acc / 100.0) * (1.0 - acc / 100.0) / len(oks))
        report["results"]["gsm8k"] = {"n": len(oks), "correct": sum(oks), "acc_pct": round(acc, 2), "se_pct": round(se, 2), "elapsed_s": round(time.time() - t1, 1)}
        print(f"[{args.name}] GSM8K = {acc:.2f}% ± {se:.2f}%", flush=True)

    if "humaneval" in tasks:
        t1 = time.time()
        stops = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\nassert ", "<|im_end|>", "<|eot_id|>", "</s>"]

        def run_he(it):
            r = post_json(f"{base_url}/completion", {
                "prompt": it["prompt"], "n_predict": 320, "temperature": 0.0,
                "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "stop": stops, "cache_prompt": False,
            }, timeout=600)
            ok, _ = check_humaneval_one(it, r.get("content", ""))
            return ok

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            oks = list(ex.map(run_he, pack["humaneval"]))
        acc = 100.0 * sum(oks) / len(oks)
        se = 100.0 * math.sqrt((acc / 100.0) * (1.0 - acc / 100.0) / len(oks))
        report["results"]["humaneval"] = {"n": len(oks), "passed": sum(oks), "pass1_pct": round(acc, 2), "se_pct": round(se, 2), "elapsed_s": round(time.time() - t1, 1)}
        print(f"[{args.name}] HumanEval pass@1 = {acc:.2f}% ± {se:.2f}%", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {args.out} ({report['elapsed_s']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Tarkh v2.0 Open & Reproducible Quality Benchmark Suite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build-pack")
    bp.add_argument("--out", default="tarkh_quality_pack_v2.json")
    ev = sub.add_parser("eval")
    ev.add_argument("--url", required=True)
    ev.add_argument("--name", required=True)
    ev.add_argument("--pack", default="tarkh_quality_pack_v2.json")
    ev.add_argument("--out", required=True)
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--tasks", default="mmlu,arc,hellaswag,winogrande,gsm8k,humaneval")
    args = ap.parse_args()
    if args.cmd == "build-pack":
        cmd_build_pack(args.out)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
