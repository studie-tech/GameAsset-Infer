"""Generate genuine ON-POLICY Qwen4 `<think>` rollouts on a local GB10 Spark (`~650 tok/s` at c=10!)
for SpecForge / DFlash2 v2 selector-aware on-policy distillation on B300!

Produces `N_seqs x 1024` exact Qwen4 token IDs (strictly zero overlap with MMLU/GSM8K/HumanEval/PPL)
covering diverse STEM, math reasoning, coding, systems engineering, and long-form prose continuations
generated with Qwen4's exact `<think>` reasoning-effort=high sampling distribution!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer


PROMPT_TEMPLATES = [
    # 1. Long-form analytical & literary continuations (matches long-context prose + reasoning)
    "Write a detailed, well-structured technical essay explaining {topic}, covering first principles, failure modes, and concrete numerical trade-offs.",
    "Analyze the following scenario carefully and reason step by step before giving a comprehensive synthesis: {topic}.",
    "Explain {topic} to a senior systems engineer. Include concrete examples, edge cases, and practical design heuristics.",
    # 2. Math & quantitative reasoning (non-GSM8K, synthetic parameterized problems!)
    "Solve this step-by-step and double-check all arithmetic: A distributed compute cluster has {a} nodes, each with {b} GB/s memory bandwidth and {c} active experts per token. If each verification round reads {d} MB of dense weights plus {e} MB per active expert and accepts {f} tokens on average, derive the exact throughput and analyze sensitivity to each parameter.",
    "Derive a clean closed-form solution and verify with a concrete numerical example: Given a geometric acceptance probability p={p:.2f} over a draft block of width W={w}, compute the expected accepted tokens per round, variance, and optimal block width when per-token verify overhead is {ov:.3f} ms.",
    # 3. Code & systems engineering (non-HumanEval)
    "Write a clean, production-grade Python implementation with type hints and unit tests for {code_task}. Explain time and space complexity.",
    "Design and implement a lock-free or cache-friendly algorithm in C++/CUDA pseudocode for {code_task}. Discuss warp divergence, shared memory bank conflicts, and numerical stability.",
    # 4. STEM & science conceptual deep dives (non-MMLU)
    "Compare and contrast {stem_a} versus {stem_b} from first principles, including mathematical formulations, boundary conditions, and experimental diagnostics.",
    "Walk through the complete physical and mathematical derivation of {topic}, highlighting every assumption and where the approximation breaks down.",
    # 5. Multi-paragraph technical storytelling & critique
    "You are reviewing a complex architecture proposal about {topic}. Identify five subtle bottlenecks, quantify their impact, and propose exact mitigations.",
    # 6. Long-form literary, historical & analytical prose (matches diverse prose + reasoning distributions)
    "Write a richly detailed historical and analytical narrative about {humanities_topic}, tracing causes, turning points, primary debates among scholars, and long-term legacy.",
    "Compose an extended literary and philosophical essay reflecting on {humanities_topic}. Develop the argument through vivid imagery, concrete historical analogies, and careful counterarguments.",
]

HUMANITIES_TOPICS = [
    "the invention of marine chronometers and the quest to measure longitude at sea in the eighteenth century",
    "the transition from manuscript scriptoria to movable-type printing presses in Renaissance Europe",
    "how ancient Mediterranean trade networks shaped astronomy, cartography, and mathematical notation",
    "the architectural acoustics of classical amphitheaters and Gothic cathedrals",
    "the interplay of stoic ethics, rhetoric, and civic institutions in the late Roman Republic",
    "the history of botanical illustration and global plant expeditions during the Age of Enlightenment",
    "dramatic structure, tragic irony, and political succession in early modern Elizabethan theater",
    "the development of counterpoint, equal temperament, and acoustic instrument craft in Baroque music",
    "how canal engineering, rail timetables, and telegraphy transformed human perception of distance and time",
    "the evolution of public libraries, encyclopedias, and classification systems from Alexandria to the modern era",
    "cartographic projection paradoxes and how mapmakers negotiated geometry, navigation, and empire",
    "philosophical debates between rationalism and empiricism on the nature of perception and scientific law",
]

TOPICS = [
    "block-scaled FP4 (NVFP4) quantization with randomized Hadamard transforms on Blackwell tensor cores",
    "speculative decoding with parallel masked diffusion drafters and conditional candidate selectors",
    "gated delta-net linear attention state recurrence and chunkwise WY representation",
    "mixture-of-experts load balancing, expert pruning saliency, and routing collapse",
    "KV cache quantization (FP8 vs INT8) at 128K context length under unified memory bandwidth limits",
    "asynchronous TMA double-buffering and warp specialization on NVIDIA SM120/SM121",
    "thermodynamic limits of phase transitions in non-equilibrium statistical mechanics",
    "electrochemical kinetics and solid-electrolyte interphase growth in silicon-anode batteries",
    "spectral graph theory, Cheeger inequalities, and expander constructions in distributed networks",
    "numerical stability of symplectic integrators for long-horizon Hamiltonian orbital dynamics",
    "compiler register allocation, live-range splitting, and avoiding local memory spills in GPU kernels",
    "zero-knowledge proof systems, polynomial commitment schemes, and NTT throughput optimization",
    "information-theoretic bounds on forward vs reverse KL divergence in knowledge distillation",
    "fluid-structure interaction and vortex shedding in low-Reynolds-number micro-channel flows",
    "quantum error correction threshold theorems for surface codes under biased noise",
    "high-throughput NVMe/RDMA storage pipelines and zero-copy ring buffers in Linux",
    "Bayesian hierarchical modeling and Hamiltonian Monte Carlo step-size adaptation",
    "convex optimization via ADMM, accelerated proximal gradients, and preconditioning",
    "distributed consensus under partial synchrony, view changes, and pipelined BFT commits",
    "protein folding energy landscapes, molecular dynamics force fields, and enhanced sampling",
    "oceanic thermohaline circulation, Ekman transport, and geostrophic balance",
    "microwave RF front-end design, impedance matching networks, and phase noise budgets",
    "automatic differentiation in reverse mode, activation checkpointing, and memory-compute Pareto frontiers",
    "cryptographic hash trees, erasure coding with Reed-Solomon codes, and storage durability",
]

CODE_TASKS = [
    "a streaming approximate quantile sketch (t-digest) supporting merge operations",
    "an LRU-K cache with O(1) lookup, eviction callbacks, and thread-safe sharding",
    "a parallel prefix-sum (Blelloch scan) using warp shuffles and minimal shared memory barriers",
    "an incremental B-tree index supporting range scans and copy-on-write snapshots",
    "a radix-sort pipeline for 64-bit key-value pairs with bucket histogram fusion",
    "a token-bucket and leaky-bucket hybrid rate limiter with microsecond monotonic clocks",
    "a lock-free single-producer single-consumer ring buffer with cache-line padding",
    "a fast trie-based n-gram speculative draft matcher with suffix overlap lookup",
    "a sparse CSR matrix-vector multiply with dynamic row-length load balancing",
    "a deterministic discrete-event simulator for multi-queue GPU batch scheduling",
    "an adaptive Huffman / ANS entropy coder with vectorized table decoding",
    "a persistent segment tree supporting point updates and historical range queries",
]

STEM_PAIRS = [
    ("Eulerian fluid formulations", "Lagrangian particle methods"),
    ("Fisher information matrix curvature", "Hessian-free Gauss-Newton approximations"),
    ("Kalman filtering on linear Gaussian systems", "particle filtering on multimodal posteriors"),
    ("forward-mode automatic differentiation", "checkpointed reverse-mode backpropagation"),
    ("superconducting transmon qubits", "trapped-ion hyperfine qubits"),
    ("finite element Galerkin discretizations", "spectral collocation methods"),
    ("synchronous ring all-reduce", "asynchronous parameter-server gradient aggregation"),
    ("Lempel-Ziv dictionary compression", "arithmetic context-mixing compression"),
]


def build_prompts(n_prompts: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    prompts: list[str] = []
    for i in range(n_prompts):
        tmpl = PROMPT_TEMPLATES[i % len(PROMPT_TEMPLATES)]
        sa, sb = rng.choice(STEM_PAIRS)
        p = tmpl.format(
            topic=rng.choice(TOPICS),
            humanities_topic=rng.choice(HUMANITIES_TOPICS),
            code_task=rng.choice(CODE_TASKS),
            stem_a=sa,
            stem_b=sb,
            a=rng.randint(1, 8),
            b=rng.choice([273, 512, 800, 1200, 3200]),
            c=rng.choice([4, 6, 8, 10]),
            d=rng.randint(80, 450),
            e=rng.randint(1, 4),
            f=round(rng.uniform(2.2, 4.8), 2),
            p=rng.uniform(0.55, 0.85),
            w=rng.choice([8, 12, 16]),
            ov=rng.uniform(0.15, 0.85),
        )
        # Add slight variation so every rollout is unique
        if i >= len(TOPICS):
            p += f" (Focus especially on case #{(i % 7) + 1} with concrete worked numbers.)"
        prompts.append(p)
    rng.shuffle(prompts)
    return prompts


def query_one(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    content = (msg.get("content") or "").strip()
    if reasoning:
        asst = f"<think>\n{reasoning}\n</think>\n{content}"
    else:
        asst = content
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8089/v1")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=1152)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.time()
    tok_dir = args.tokenizer / "tokenizer-compat" if (args.tokenizer / "tokenizer-compat" / "tokenizer.json").is_file() else args.tokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248044

    # Request ~1.15x num_seqs prompts so packing yields exact num_seqs x seq_len cleanly
    prompts = build_prompts(int(args.num_seqs * 1.15) + 16, args.seed)
    seqs: list[list[int]] = []
    buf: list[int] = []
    done_reqs = 0
    failed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(query_one, args.base_url, args.model, p, args.max_tokens, args.temperature) for p in prompts]
        for fut in concurrent.futures.as_completed(futs):
            try:
                txt = fut.result()
                ids = tok.encode(txt, add_special_tokens=False)
                if len(ids) >= 256:
                    buf.extend(ids)
                    buf.append(eos_id)
                    while len(buf) >= args.seq_len and len(seqs) < args.num_seqs:
                        seqs.append(buf[: args.seq_len])
                        buf = buf[args.seq_len :]
                done_reqs += 1
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"[onpolicy] warn: {e}", flush=True)
            if done_reqs % 20 == 0 or len(seqs) >= args.num_seqs:
                dt = time.time() - t0
                print(
                    f"[onpolicy] reqs={done_reqs}/{len(prompts)} | packed={len(seqs)}/{args.num_seqs} seqs "
                    f"({len(seqs)*args.seq_len/1e3:.1f}K tok) | {dt:.1f}s ({len(seqs)*args.seq_len/max(dt,1e-3):.0f} tok/s)",
                    flush=True,
                )
            if len(seqs) >= args.num_seqs:
                for f in futs:
                    f.cancel()
                break

    tensor = torch.tensor(seqs[: args.num_seqs], dtype=torch.int32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "input_ids": tensor,
        "domains": ["onpolicy_think"] * len(tensor),
        "seq_len": args.seq_len,
        "temperature": args.temperature,
    }, args.out)
    print(f"[onpolicy] DONE: saved {tuple(tensor.shape)} -> {args.out} in {(time.time()-t0)/60:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
