"""Build a clean, high-diversity, non-contaminated 5-domain calibration & QAT corpus for Qwen4-35B-A3B.

Streams small slices from public HuggingFace training datasets (zero overlap with WikiText-2,
PG-19 test, zhwiki-00, IQS-1, GSM8K, MATH-500, HumanEval, or MMLU) and packs into exact
fixed-length token sequences `[N, seq_len]` using Qwen4-35B-A3B's exact tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


def _stream_texts(dataset_name: str, config: str | None, split: str, field: str | tuple[str, ...],
                  target_chars: int, label: str) -> list[str]:
    print(f"[corpus] streaming {label} ({dataset_name} / {config} / {split}) target={target_chars:,} chars...")
    texts: list[str] = []
    total = 0
    try:
        ds = load_dataset(dataset_name, config, split=split, streaming=True)
        for row in ds:
            if isinstance(field, tuple):
                parts = [str(row.get(f, "") or "") for f in field]
                txt = "\n\n".join(p for p in parts if p.strip())
            elif field == "messages":
                msgs = row.get("messages") or row.get("conversations") or []
                parts = []
                for m in msgs:
                    role = m.get("role") or m.get("from") or "user"
                    content = m.get("content") or m.get("value") or ""
                    parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
                txt = "\n".join(parts)
            else:
                txt = str(row.get(field, "") or "")
            if len(txt) < 200:
                continue
            texts.append(txt)
            total += len(txt)
            if total >= target_chars:
                break
    except Exception as e:
        print(f"[corpus] WARNING: failed {dataset_name}: {e}")
    print(f"[corpus] collected {label}: {len(texts)} docs, {total:,} chars")
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to Qwen/Qwen4-35B-A3B dir")
    ap.add_argument("--out", type=Path, required=True, help="Output .pt path")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--num-seqs", type=int, default=512, help="Total sequences (512 * 1024 = 524K tokens)")
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    # Load Qwen4 tokenizer (use tokenizer-compat if standard tokenizer.json is there)
    tok_dir = args.tokenizer / "tokenizer-compat" if (args.tokenizer / "tokenizer-compat" / "tokenizer.json").is_file() else args.tokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    print(f"[corpus] loaded tokenizer from {tok_dir}, vocab_size={tok.vocab_size}")

    total_tokens = args.num_seqs * args.seq_len
    # ~3.6 chars/token + 1.5x margin
    total_chars = int(total_tokens * 5.5)

    # 5 diverse domains (strictly training splits, zero eval overlap!)
    domain_specs = [
        # 1. General English / STEM / Knowledge (25%)
        ("english_edu", int(total_chars * 0.25), [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
            ("roneneldan/TinyStories", None, "train", "text"),
        ]),
        # 2. Code: Python / C++ / Rust / JS (25%)
        ("code", int(total_chars * 0.25), [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ("instruction", "output")),
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ("instruction", "output")),
            ("bigcode/the-stack-smol", "data/python", "train", "content"),
        ]),
        # 3. Math & Chain-of-Thought Reasoning (20%)
        ("math_reasoning", int(total_chars * 0.20), [
            ("meta-math/MetaMathQA", None, "train", ("query", "response")),
            ("open-r1/OpenR1-Math-220k", "default", "train", ("problem", "solution")),
        ]),
        # 4. Instruction, Chat, Tool-Use & JSON (15%)
        ("chat_tools", int(total_chars * 0.15), [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages"),
            ("NousResearch/Hermes-3-Dataset", None, "train", "messages"),
        ]),
        # 5. Multilingual (Chinese + German) (15%)
        ("multilingual", int(total_chars * 0.15), [
            ("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", "text"),
            ("HuggingFaceFW/fineweb-2", "deu_Latn", "train", "text"),
            ("wikimedia/wikipedia", "20231101.zh", "train", "text"),
        ]),
    ]

    all_seqs: list[tuple[str, list[int]]] = []
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044

    for domain, target_c, sources in domain_specs:
        dom_texts: list[str] = []
        for ds_name, cfg, split, field in sources:
            got = _stream_texts(ds_name, cfg, split, field, target_c - sum(len(t) for t in dom_texts), f"{domain}:{ds_name}")
            dom_texts.extend(got)
            if sum(len(t) for t in dom_texts) >= target_c * 0.85:
                break

        # Tokenize and pack into non-overlapping seq_len chunks separated by EOS
        buf: list[int] = []
        dom_target_seqs = max(8, int(round(args.num_seqs * (target_c / total_chars))))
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
        print(f"[corpus] packed domain={domain}: {dom_seqs} seqs x {args.seq_len} = {dom_seqs * args.seq_len:,} tokens")

    # Deterministic interleave across domains so every mini-batch is multi-domain balanced!
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(all_seqs), generator=g).tolist()
    all_seqs = [all_seqs[i] for i in perm[: args.num_seqs]]

    input_ids = torch.tensor([s[1] for s in all_seqs], dtype=torch.int32)
    domains = [s[0] for s in all_seqs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "input_ids": input_ids,
        "domains": domains,
        "seq_len": args.seq_len,
        "num_seqs": len(all_seqs),
        "eos_token_id": eos_id,
    }, args.out)
    print(f"[corpus] SAVED {args.out}: shape={tuple(input_ids.shape)} ({input_ids.numel():,} tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
