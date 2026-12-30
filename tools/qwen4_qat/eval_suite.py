#!/usr/bin/env python3
"""Statistically powered, apples-to-apples downstream quality evaluation suite for Qwen4-35B-A3B.

Evaluates any OpenAI-compatible endpoint under identical greedy decoding (temperature=0.0, top_p=1.0):
  - MMLU-STEM (N=500): 100 questions x 5 college STEM subjects (also reports exact v1 N=100 subset
    & per-subject breakdown + truncation count)
  - GSM8K (N=250): 250 math test problems (also reports exact v1 N=100 subset)
  - HumanEval (N=164): full official Python coding benchmark with sandboxed unit-test pass@1

Saves full per-item JSON records for paired McNemar significance testing and error analysis.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


MMLU_STEM_SUBJECTS = [
    "abstract_algebra",
    "college_computer_science",
    "college_physics",
    "college_mathematics",
    "machine_learning",
]


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 240.0) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    offset = 0
    while len(rows_out) < limit:
        batch = min(100, limit - len(rows_out))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        rows = _http_json(url, timeout=60.0)["rows"]
        if not rows:
            break
        for r in rows:
            rows_out.append(r["row"])
        offset += len(rows)
    return rows_out


def load_gsm8k(limit: int, cache_dir: Path) -> list[dict[str, str]]:
    cache_path = cache_dir / f"gsm8k_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    rows = _fetch_hf_rows("openai/gsm8k", "main", "test", limit)
    items = [
        {"question": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
        for r in rows
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, indent=2))
    return items


def load_mmlu_stem(limit: int, cache_dir: Path) -> list[dict[str, Any]]:
    cache_path = cache_dir / f"mmlu_stem_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    per_subj = max(1, (limit + len(MMLU_STEM_SUBJECTS) - 1) // len(MMLU_STEM_SUBJECTS))
    items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    for subj in MMLU_STEM_SUBJECTS:
        rows = _fetch_hf_rows("cais/mmlu", subj, "test", per_subj)
        for local_i, row in enumerate(rows):
            items.append(
                {
                    "subject": subj,
                    "subject_idx": local_i,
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


def load_humaneval(limit: int, cache_dir: Path) -> list[dict[str, Any]]:
    cache_path = cache_dir / f"humaneval_test_{limit}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    rows = _fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", limit)
    items = [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        for r in rows
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(items, indent=2))
    return items


def extract_gsm8k_number(text: str) -> str:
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


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    # Prefer fenced ```python ... ``` or ``` ... ``` blocks
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1] if blocks else text
    code = code.strip("\r\n")
    # If the model emitted the full function definition (def entry_point...), run it directly
    # (prepended with any imports from prompt so typing/math imports are guaranteed present).
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        header_lines = []
        for line in prompt.splitlines():
            if line.startswith(("from ", "import ")):
                header_lines.append(line)
        header = "\n".join(header_lines) + "\n\n" if header_lines else ""
        return header + code
    # Otherwise treat as function body completion appended to prompt
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def run_humaneval_test(program: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    full_script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            text=True,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:200] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:200]
    finally:
        tmp_path.unlink(missing_ok=True)


def query_model(base_url: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    resp = _http_json(f"{base_url.rstrip('/')}/chat/completions", payload=payload, timeout=360.0)
    choice = resp["choices"][0]
    msg = choice["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    usage = resp.get("usage") or {}
    return {
        "text": content if content else reasoning,
        "has_content": bool(content),
        "finish_reason": choice.get("finish_reason") or "",
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="", help="Optional display label for this model")
    ap.add_argument("--mmlu", type=int, default=500)
    ap.add_argument("--gsm8k", type=int, default=250)
    ap.add_argument("--humaneval", type=int, default=164)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--mmlu-max-tokens", type=int, default=4096)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=2048)
    ap.add_argument("--humaneval-max-tokens", type=int, default=2048)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/qwen4_eval_suite_cache"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    results: dict[str, Any] = {
        "model": args.model,
        "label": args.label or args.model,
        "benchmarks": {},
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
            r = query_model(args.base_url, args.model, prompt, args.mmlu_max_tokens)
            pred = extract_mcq_letter(r["text"])
            ok = pred == it["answer"]
            return {
                "idx": idx,
                "subject": it["subject"],
                "subject_idx": it.get("subject_idx", idx),
                "gold": it["answer"],
                "pred": pred,
                "correct": ok,
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
                "truncated": r["finish_reason"] == "length",
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(run_mmlu, enumerate(items)))
        dt = time.time() - t0
        correct = sum(1 for r in rows if r["correct"])
        trunc = sum(1 for r in rows if r["truncated"])
        acc = 100.0 * correct / len(rows)

        # Per-subject breakdown + exact v1 100-question subset (first 20 of each of the 5 subjects)
        by_subj: dict[str, dict[str, Any]] = {}
        for subj in MMLU_STEM_SUBJECTS:
            s_rows = [r for r in rows if r["subject"] == subj]
            if s_rows:
                sc = sum(1 for r in s_rows if r["correct"])
                by_subj[subj] = {
                    "n": len(s_rows),
                    "correct": sc,
                    "accuracy_pct": round(100.0 * sc / len(s_rows), 2),
                    "truncated": sum(1 for r in s_rows if r["truncated"]),
                }
        v1_sub = [r for r in rows if int(r["subject_idx"]) < 20]
        v1_acc = round(100.0 * sum(1 for r in v1_sub if r["correct"]) / max(1, len(v1_sub)), 2)

        print(
            f"[MMLU-STEM] {correct}/{len(rows)} = {acc:.2f}% (v1-100={v1_acc:.2f}%, trunc={trunc}, {dt:.1f}s) | "
            + " ".join(f"{k[:4]}={v['accuracy_pct']:.0f}%" for k, v in by_subj.items()),
            flush=True,
        )
        results["benchmarks"]["mmlu_stem"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(acc, 2),
            "v1_100_subset_pct": v1_acc,
            "truncated": trunc,
            "elapsed_s": round(dt, 1),
            "by_subject": by_subj,
            "items": rows,
        }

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
            r = query_model(args.base_url, args.model, prompt, args.gsm8k_max_tokens)
            pred = extract_gsm8k_number(r["text"])
            ok = pred == it["answer"]
            return {
                "idx": idx,
                "gold": it["answer"],
                "pred": pred,
                "correct": ok,
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
                "truncated": r["finish_reason"] == "length",
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(run_gsm, enumerate(items)))
        dt = time.time() - t0
        correct = sum(1 for r in rows if r["correct"])
        trunc = sum(1 for r in rows if r["truncated"])
        acc = 100.0 * correct / len(rows)
        v1_acc = round(100.0 * sum(1 for r in rows[:100] if r["correct"]) / max(1, min(100, len(rows))), 2)
        print(
            f"[GSM8K] {correct}/{len(rows)} = {acc:.2f}% (v1-100={v1_acc:.2f}%, trunc={trunc}, {dt:.1f}s)",
            flush=True,
        )
        results["benchmarks"]["gsm8k"] = {
            "n": len(rows),
            "correct": correct,
            "accuracy_pct": round(acc, 2),
            "v1_100_subset_pct": v1_acc,
            "truncated": trunc,
            "elapsed_s": round(dt, 1),
            "items": rows,
        }

    if args.humaneval > 0:
        items = load_humaneval(args.humaneval, args.cache_dir)
        t0 = time.time()

        def run_he(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, it = idx_item
            prompt = (
                "Complete the following Python function. Return ONLY valid Python code inside a "
                "```python ... ``` code block implementing the function cleanly.\n\n"
                f"```python\n{it['prompt']}```"
            )
            r = query_model(args.base_url, args.model, prompt, args.humaneval_max_tokens)
            prog = extract_python_code(r["text"], it["prompt"], it["entry_point"])
            passed, status = run_humaneval_test(prog, it["test"], it["entry_point"])
            return {
                "idx": idx,
                "task_id": it["task_id"],
                "entry_point": it["entry_point"],
                "passed": passed,
                "status": status,
                "finish_reason": r["finish_reason"],
                "completion_tokens": r["completion_tokens"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            rows = list(ex.map(run_he, enumerate(items)))
        dt = time.time() - t0
        passed = sum(1 for r in rows if r["passed"])
        acc = 100.0 * passed / len(rows)
        print(f"[HumanEval] {passed}/{len(rows)} = {acc:.2f}% pass@1 ({dt:.1f}s)", flush=True)
        results["benchmarks"]["humaneval"] = {
            "n": len(rows),
            "passed": passed,
            "pass_at_1_pct": round(acc, 2),
            "elapsed_s": round(dt, 1),
            "items": rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Saved full suite results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
