"""Build a clean, high-diversity, non-contaminated 6-domain STEM-enriched calibration & QAT corpus
for Qwen4-35B-A3B (scales cleanly from 524K tokens on Spark to 20M+ tokens on B300).

Strictly uses training splits ONLY (zero overlap with MMLU test/val/dev, GSM8K test, HumanEval test,
MATH-500, WikiText-2, PG-19 test, zhwiki-00, or IQS-1) and formats STEM/Math/Code/Chat samples in
Qwen4's exact `<|im_start|>` chat/thinking template so QAT & REAP saliency match live inference!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def _format_mmlu_aux(row: dict) -> str:
    q = str(row.get("question") or "").strip()
    choices = row.get("choices") or []
    ans_idx = row.get("answer")
    if not q or len(choices) != 4 or ans_idx is None:
        return ""
    letters = ["A", "B", "C", "D"]
    c_str = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(4))
    ans_letter = letters[int(ans_idx)]
    ans_text = str(choices[int(ans_idx)])
    return (
        "<|im_start|>user\n"
        "Answer the multiple-choice question below. Think concisely, then end your "
        "response with `Final Answer: <letter>` (one of A, B, C, or D).\n\n"
        f"Question: {q}\n\n{c_str}<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"The correct option is {ans_letter} ({ans_text}).\nFinal Answer: {ans_letter}<|im_end|>"
    )


def _format_sciq(row: dict) -> str:
    q = str(row.get("question") or "").strip()
    sup = str(row.get("support") or "").strip()
    ans = str(row.get("correct_answer") or "").strip()
    d1 = str(row.get("distractor1") or "").strip()
    d2 = str(row.get("distractor2") or "").strip()
    d3 = str(row.get("distractor3") or "").strip()
    if not q or not ans:
        return ""
    # Deterministic choice permutation by question hash
    opts = [ans, d1, d2, d3]
    rot = abs(hash(q)) % 4
    opts = opts[rot:] + opts[:rot]
    ans_idx = opts.index(ans)
    letters = ["A", "B", "C", "D"]
    c_str = "\n".join(f"{letters[i]}. {opts[i]}" for i in range(4))
    think = f"<think>\n{sup}\nTherefore the answer is {letters[ans_idx]}.\n</think>\n" if sup else ""
    return (
        "<|im_start|>user\n"
        "Answer the science multiple-choice question below. Think concisely, then end your "
        "response with `Final Answer: <letter>`.\n\n"
        f"Question: {q}\n\n{c_str}<|im_end|>\n"
        f"<|im_start|>assistant\n{think}Final Answer: {letters[ans_idx]}<|im_end|>"
    )


def _format_chat_pair(user_txt: str, asst_txt: str) -> str:
    return (
        f"<|im_start|>user\n{user_txt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst_txt.strip()}<|im_end|>"
    )


def _stream_texts(dataset_name: str, config: str | None, split: str, field: str | tuple[str, ...],
                  target_chars: int, label: str, skip_rows: int = 0) -> list[str]:
    print(f"[corpus] streaming {label} ({dataset_name} / {config} / {split}) target={target_chars:,} chars...", flush=True)
    texts: list[str] = []
    total = 0
    try:
        ds = load_dataset(dataset_name, config, split=split, streaming=True)
        for i, row in enumerate(ds):
            if i < skip_rows:
                continue
            if field == "mmlu_aux":
                txt = _format_mmlu_aux(row)
            elif field == "sciq":
                txt = _format_sciq(row)
            elif field == "openr1_math":
                prob = str(row.get("problem") or "").strip()
                gens = row.get("generations") or []
                sol = str(gens[0] if isinstance(gens, list) and gens else (row.get("solution") or "")).strip()
                txt = _format_chat_pair(prob, sol) if (prob and sol) else ""
            elif isinstance(field, tuple) and len(field) == 2:
                u = str(row.get(field[0], "") or "").strip()
                a = str(row.get(field[1], "") or "").strip()
                txt = _format_chat_pair(u, a) if (u and a) else ""
            elif isinstance(field, tuple):
                parts = [str(row.get(f, "") or "") for f in field]
                txt = "\n\n".join(p for p in parts if p.strip())
            elif field == "messages":
                msgs = row.get("messages") or row.get("conversations") or []
                parts = []
                for m in msgs:
                    role = m.get("role") or m.get("from") or "user"
                    if role == "human":
                        role = "user"
                    elif role == "gpt":
                        role = "assistant"
                    content = m.get("content") or m.get("value") or ""
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                txt = "\n".join(parts)
            else:
                txt = str(row.get(field, "") or "")
            if len(txt) < 120:
                continue
            texts.append(txt)
            total += len(txt)
            if total >= target_chars:
                break
    except Exception as e:
        print(f"[corpus] WARNING: failed {dataset_name}/{config}/{split}: {e}", flush=True)
    print(f"[corpus] collected {label}: {len(texts)} docs, {total:,} chars", flush=True)
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen/Qwen4-35B-A3B dir")
    ap.add_argument("--out", type=Path, required=True, help="Output .pt path")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--num-seqs", type=int, default=512, help="Total sequences (512*1024=524K; 20480*1024=21M)")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--skip-rows", type=int, default=0, help="Row offset per dataset (for disjoint held-out splits)")
    args = ap.parse_args()

    tok_dir = args.tokenizer / "tokenizer-compat" if (args.tokenizer / "tokenizer-compat" / "tokenizer.json").is_file() else args.tokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    print(f"[corpus] loaded tokenizer from {tok_dir}, vocab_size={tok.vocab_size}", flush=True)

    total_tokens = args.num_seqs * args.seq_len
    # ~3.6 chars/token + generous 1.6x margin so every domain hits exact target sequence count
    total_chars = int(total_tokens * 5.8)

    # 6 balanced, non-contaminated training domains (with dedicated college STEM + CoT math!)
    domain_specs = [
        # 1. College & High-School STEM Science / Engineering / CS (25%)
        ("stem_science", 0.25, [
            ("allenai/sciq", None, "train", "sciq"),
            ("cais/mmlu", "auxiliary_train", "train", "mmlu_aux"),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ]),
        # 2. Math & Long-CoT <think> Reasoning (20%)
        ("math_reasoning", 0.20, [
            ("open-r1/OpenR1-Math-220k", "default", "train", "openr1_math"),
            ("meta-math/MetaMathQA", None, "train", ("query", "response")),
        ]),
        # 3. Code: Python / Algorithms / Systems (20%)
        ("code", 0.20, [
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ("instruction", "output")),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ("instruction", "output")),
            ("bigcode/the-stack-smol", "data/python", "train", "content"),
        ]),
        # 4. General English Educational Prose & Long Reference (15%)
        ("english_prose", 0.15, [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ]),
        # 5. Multi-Turn Instruction, Chat & Tool-Use (10%)
        ("chat_tools", 0.10, [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages"),
            ("NousResearch/Hermes-3-Dataset", None, "train", "messages"),
        ]),
        # 6. Multilingual (Chinese + German) (10%)
        ("multilingual", 0.10, [
            ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", "text"),
            ("HuggingFaceFW/fineweb-2", "deu_Latn", "train", "text"),
            ("wikimedia/wikipedia", "20231101.zh", "train", "text"),
        ]),
    ]

    all_seqs: list[tuple[str, list[int]]] = []
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044

    # Compute exact sequence budget per domain so sum == args.num_seqs
    dom_counts = [max(4, int(round(args.num_seqs * frac))) for _, frac, _ in domain_specs]
    diff = args.num_seqs - sum(dom_counts)
    dom_counts[0] += diff

    for (domain, frac, sources), dom_target_seqs in zip(domain_specs, dom_counts):
        target_c = int(total_chars * frac)
        dom_texts: list[str] = []
        # For stem_science, blend multiple STEM datasets rather than letting the first exhaust the budget
        per_src_cap = int(target_c * 0.55) if domain == "stem_science" else target_c
        for ds_name, cfg, split, field in sources:
            rem = target_c - sum(len(t) for t in dom_texts)
            if rem <= 0:
                break
            ask = min(rem, per_src_cap) if (domain == "stem_science" and ds_name != "HuggingFaceFW/fineweb-edu") else rem
            # Offset fineweb-edu for english_prose vs stem_science so they never share rows
            extra_skip = 5000 if domain == "english_prose" else 0
            got = _stream_texts(
                ds_name, cfg, split, field, ask, f"{domain}:{ds_name}",
                skip_rows=args.skip_rows + extra_skip,
            )
            dom_texts.extend(got)
            if sum(len(t) for t in dom_texts) >= target_c * 0.92:
                break

        buf: list[int] = []
        dom_seqs = 0
        for txt in dom_texts:
            ids = tok.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= args.seq_len and dom_seqs < dom_target_seqs:
                all_seqs.append((domain, buf[: args.seq_len]))
                buf = buf[args.seq_len :]
                dom_seqs += 1
            if dom_seqs >= dom_target_seqs:
                break
        print(f"[corpus] packed domain={domain:15s}: {dom_seqs:5d}/{dom_target_seqs} seqs x {args.seq_len} = {dom_seqs * args.seq_len:,} tokens", flush=True)

    # Deterministic interleave across domains so every mini-batch AND held-out slice is multi-domain balanced!
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(all_seqs), generator=g).tolist()
    all_seqs = [all_seqs[i] for i in perm[: args.num_seqs]]

    input_ids = torch.tensor([s[1] for s in all_seqs], dtype=torch.int32)
    domains = [s[0] for s in all_seqs]
    domain_counts: dict[str, int] = {}
    for d in domains:
        domain_counts[d] = domain_counts.get(d, 0) + 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "input_ids": input_ids,
        "domains": domains,
        "domain_counts": domain_counts,
        "seq_len": args.seq_len,
        "num_seqs": len(all_seqs),
        "eos_token_id": eos_id,
    }, args.out)
    print(f"[corpus] SAVED {args.out}: shape={tuple(input_ids.shape)} ({input_ids.numel():,} tokens) | {domain_counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
