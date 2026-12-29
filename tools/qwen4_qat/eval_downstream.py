#!/usr/bin/env python3
"""Concurrent downstream accuracy benchmark (GSM8K + MMLU-STEM) over an OpenAI-compatible endpoint.

Used to certify GameAsset-dev NVFP4-QAT checkpoints head-to-head against public NVFP4 baselines
(RadixArk-NVFP4-Dense8, NVIDIA-NVFP4-Dense8, FastQ-RHT16) under identical greedy decoding.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 180.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_gsm8k(limit: int, cache_dir: Path) -> list[dict[str, str]]:
    cache_path = cache_dir / f"gsm8k_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    items: list[dict[str, str]] = []
    offset = 0
    while len(items) < limit:
        batch = min(100, limit - len(items))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai/gsm8k&config=main&split=test&offset={offset}&length={batch}"
        )
        rows = _http_json(url, timeout=60.0)["rows"]
        if not rows:
            break
        for r in rows:
            row = r["row"]
            ans = row["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"question": row["question"], "answer": ans})
        offset += len(rows)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, indent=2))
    return items


def load_mmlu_stem(limit: int, cache_dir: Path) -> list[dict[str, Any]]:
    cache_path = cache_dir / f"mmlu_stem_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    subjects = [
        "abstract_algebra",
        "college_computer_science",
        "college_physics",
        "college_mathematics",
        "machine_learning",
    ]
    per_subj = max(1, (limit + len(subjects) - 1) // len(subjects))
    items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    for subj in subjects:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=cais/mmlu&config={subj}&split=test&offset=0&length={per_subj}"
        )
        rows = _http_json(url, timeout=60.0)["rows"]
        for r in rows:
            row = r["row"]
            items.append(
                {
                    "subject": subj,
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer": letters[int(row["answer"])],
                }
            )
            if len(items) >= limit:
                break
        if len(items) >= limit:
            break
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, indent=2))
    return items


def extract_gsm8k_number(text: str) -> str:
    # Prefer explicit #### or \boxed{} or "Final Answer:"
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        candidate = m[-1]
    else:
        m2 = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
        candidate = m2[-1] if m2 else text
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", candidate)
    if not nums:
        return ""
    val = nums[-1].replace(",", "")
    if val.endswith(".0") or val.endswith(".00"):
        val = val.split(".")[0]
    return val


def extract_mcq_letter(text: str) -> str:
    for pat in [
        r"(?:Final Answer|Answer|final answer)\s*[:：]?\s*\(?([A-D])\)?\b",
        r"\\boxed\{\(?([A-D])\)?\}",
        r"\*\*([A-D])\*\*",
        r"\b([A-D])\b",
    ]:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1].upper()
    return ""


def query_model(base_url: str, model: str, prompt: str, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    resp = _http_json(f"{base_url.rstrip('/')}/chat/completions", payload=payload, timeout=240.0)
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return content if content else reasoning


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gsm8k", type=int, default=100)
    ap.add_argument("--mmlu", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/qwen4_eval_cache"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    results: dict[str, Any] = {"model": args.model, "benchmarks": {}}

    if args.gsm8k > 0:
        items = load_gsm8k(args.gsm8k, args.cache_dir)
        t0 = time.time()

        def run_gsm(idx_item: tuple[int, dict[str, str]]) -> dict[str, Any]:
            idx, it = idx_item
            prompt = (
                "Solve the following math problem step by step. "
                "End your response with `#### <number>` on the final line.\n\n"
                f"{it['question']}"
            )
            out = query_model(args.base_url, args.model, prompt, args.max_tokens)
            pred = extract_gsm8k_number(out)
            ok = pred == it["answer"]
            return {"idx": idx, "gold": it["answer"], "pred": pred, "correct": ok}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(run_gsm, enumerate(items)))
        correct = sum(1 for r in rows if r["correct"])
        dt = time.time() - t0
        acc = 100.0 * correct / len(rows)
        print(f"GSM8K ({len(rows)}): {correct}/{len(rows)} = {acc:.2f}% ({dt:.1f}s)", flush=True)
        results["benchmarks"]["gsm8k"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(acc, 2),
            "elapsed_s": round(dt, 1),
        }

    if args.mmlu > 0:
        items = load_mmlu_stem(args.mmlu, args.cache_dir)
        t0 = time.time()
        letters = ["A", "B", "C", "D"]

        def run_mmlu(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, it = idx_item
            choices_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(it["choices"]))
            prompt = (
                "Answer the multiple-choice question below. Think concisely, then end your "
                "response with `Final Answer: <letter>` (one of A, B, C, or D).\n\n"
                f"Question: {it['question']}\n\n{choices_str}"
            )
            out = query_model(args.base_url, args.model, prompt, args.max_tokens)
            pred = extract_mcq_letter(out)
            ok = pred == it["answer"]
            return {"idx": idx, "subject": it["subject"], "gold": it["answer"], "pred": pred, "correct": ok}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(run_mmlu, enumerate(items)))
        correct = sum(1 for r in rows if r["correct"])
        dt = time.time() - t0
        acc = 100.0 * correct / len(rows)
        print(f"MMLU-STEM ({len(rows)}): {correct}/{len(rows)} = {acc:.2f}% ({dt:.1f}s)", flush=True)
        results["benchmarks"]["mmlu_stem"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(acc, 2),
            "elapsed_s": round(dt, 1),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print("Saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
