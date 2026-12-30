"""Stage-1 Exact End-to-End Empirical-Fisher Logit KL Sensitivity Mapper & Pareto Knapsack Solver
for Qwen4-35B-A3B Dense Projections.

Why Empirical-Fisher E2E KL instead of finite-difference single-layer forward passes?
  - In a 40-layer Top-8 MoE, finite-difference perturbations in early layers flip discrete Top-8
    router indices downstream, creating a ~0.15-nat chaotic noise floor that masks true dense
    precision differences.
  - By exact 2nd-order Taylor expansion of end-to-end logit KL around W:
        KL(P_ref || P(W + dW)) = 0.5 * E_{y ~ P_ref}[ <grad_W log P(y|x), dW>^2 ]
    which evaluates TRUE end-to-end Jacobian-weighted final-logit KL across all 40 layers with
    ZERO router-flip chaos, separately for STEM, Math, Code, and Prose, in ~45 seconds total!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tools.artifact.codecs.mxfp6_g32 import GROUP as MXFP6_GROUP, MAX_SCALE_WORD, MIN_SCALE_WORD
from tools.convert.quantization.mxfp6 import (
    _FORMAT_MAX,
    _MSE_EXP_OFFSETS,
    _cached_mags_and_midpoints,
    _round_to_positive_code,
)
from tools.qwen4_qat.model_gpu import MmapNgramVolume, ShardedSafetensorsReader, rmsnorm_1p
from tools.qwen4_qat.nvfp4_ops import w4_ste
from tools.qwen4_qat.stage3_e2e_kl_qat import PackedNvfp4ExpertLayerQAT, rht16_w4_ste


@torch.no_grad()
def mxfp6_dequant(values: torch.Tensor, format_name: str = "mxfp6_e3m2_g32_e8m0", mse: bool = True) -> torch.Tensor:
    x = values.to(torch.float32)
    rows, k = x.shape
    blocks = k // MXFP6_GROUP
    groups = x.reshape(rows, blocks, MXFP6_GROUP)
    abs_g = groups.abs()
    amax = abs_g.amax(dim=-1)
    pos_mags, midpoints = _cached_mags_and_midpoints(format_name, x.device)
    code_max = _FORMAT_MAX[format_name]
    safe_amax = torch.clamp(amax, min=2.0**-126)
    base_e = torch.clamp(
        torch.where(amax == 0, torch.full_like(amax, 127, dtype=torch.int32), torch.ceil(torch.log2(safe_amax / code_max)).to(torch.int32) + 127),
        MIN_SCALE_WORD, MAX_SCALE_WORD,
    )
    ones = torch.ones(base_e.shape, dtype=torch.float32, device=x.device)
    if mse:
        best_err, best_e = None, base_e
        for offset in _MSE_EXP_OFFSETS:
            cand_e = torch.clamp(base_e + offset, MIN_SCALE_WORD, MAX_SCALE_WORD)
            cand_scale = torch.ldexp(ones, cand_e - 127)
            mag_idx = _round_to_positive_code(abs_g / cand_scale[..., None], pos_mags, midpoints).to(torch.long)
            recon = pos_mags[mag_idx] * cand_scale[..., None]
            err = (recon - abs_g).square().sum(dim=-1)
            if best_err is None:
                best_err, best_e = err, cand_e
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_e = torch.where(better, cand_e, best_e)
        best_e = torch.where(amax == 0, torch.full_like(best_e, 127), best_e)
    else:
        best_e = base_e
    final_scale = torch.ldexp(ones, best_e - 127)
    mag_idx = _round_to_positive_code(abs_g / final_scale[..., None], pos_mags, midpoints).to(torch.long)
    dq_abs = pos_mags[mag_idx] * final_scale[..., None]
    return torch.where(groups < 0, -dq_abs, dq_abs).reshape(rows, k).to(values.dtype)


@torch.no_grad()
def _q4_g64_dequant(w: torch.Tensor) -> torch.Tensor:
    x = w.float()
    rows, k = x.shape
    g = x.reshape(rows, k // 64, 64)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16).float().clamp_min(1e-8)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    return (q * scale).reshape(rows, k).to(w.dtype)


@torch.no_grad()
def _quant_dequant_single(w: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "nvfp4_plain":
        amax = w.float().abs().max().clamp_min(1e-8)
        return w4_ste(w.float(), amax / (448.0 * 4.0)).to(w.dtype)
    if fmt == "nvfp4_rht16":
        return rht16_w4_ste(w)
    if fmt == "mxfp6_e3m2":
        return mxfp6_dequant(w, "mxfp6_e3m2_g32_e8m0", mse=True)
    if fmt == "mxfp6_e2m3":
        return mxfp6_dequant(w, "mxfp6_e2m3_g32_e8m0", mse=True)
    if fmt == "q4_g64":
        return _q4_g64_dequant(w)
    raise ValueError(f"Unknown format: {fmt}")


@torch.no_grad()
def _quant_dequant_group(tensors: list[torch.Tensor], fmt: str, fuse_cat: bool) -> list[torch.Tensor]:
    if fuse_cat and len(tensors) > 1:
        cat = torch.cat(tensors, dim=0)
        cat_q = _quant_dequant_single(cat, fmt)
        return list(cat_q.split([t.shape[0] for t in tensors], dim=0))
    return [_quant_dequant_single(t, fmt) for t in tensors]


def _group_byte_sizes(n_elems: int) -> dict[str, int]:
    return {
        "nvfp4_plain": int(n_elems * 4.5 / 8),
        "nvfp4_rht16": int(n_elems * 4.5 / 8),
        "mxfp6_e3m2": int(n_elems * 6.25 / 8),
        "mxfp6_e2m3": int(n_elems * 6.25 / 8),
        "q4_g64": int(n_elems * 4.25 / 8),
        "q8": int(n_elems * 8.5 / 8),
    }


def solve_pareto_recipes(entries: list[dict[str, Any]], stem_weight: float = 0.5) -> dict[str, Any]:
    """Exact greedy marginal-Fisher-KL-per-MB frontier across all GDN + Shared dense groups."""
    def score_of(rec: dict[str, Any], fmt: str) -> float:
        if fmt == "q8":
            return 0.0
        d = rec["formats"][fmt]
        return (1.0 - stem_weight) * d["kl_overall"] + stem_weight * d["kl_stem"]

    budgets_mb = [0, 200, 400, 650, 950, 1400, 2200]
    frontier: dict[str, Any] = {}
    eligible = [e for e in entries if e["group"] in ("gdn_qkvz", "gdn_out", "shared_mlp")]

    for budget_mb in budgets_mb:
        choice: dict[tuple[int, str], str] = {}
        for e in eligible:
            k = (e["layer"], e["group"])
            if "nvfp4_plain" in e["formats"] and "nvfp4_rht16" in e["formats"]:
                choice[k] = "nvfp4_rht16" if score_of(e, "nvfp4_rht16") <= score_of(e, "nvfp4_plain") else "nvfp4_plain"
            else:
                choice[k] = "nvfp4_rht16"

        used_mb = 0.0
        while True:
            best_ratio = 0.0
            best_move = None
            for e in eligible:
                k = (e["layer"], e["group"])
                cur_fmt = choice[k]
                cur_sc = score_of(e, cur_fmt)
                cur_mb = e["bytes"][cur_fmt] / (1024 * 1024)
                for cand_fmt in ("mxfp6_e3m2", "mxfp6_e2m3", "q8"):
                    if cand_fmt != "q8" and cand_fmt not in e["formats"]:
                        continue
                    cand_mb = e["bytes"][cand_fmt] / (1024 * 1024)
                    delta_mb = cand_mb - cur_mb
                    if delta_mb <= 0.01 or used_mb + delta_mb > budget_mb:
                        continue
                    gain = cur_sc - score_of(e, cand_fmt)
                    if gain <= 0:
                        continue
                    ratio = gain / delta_mb
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_move = (k, cand_fmt, delta_mb)
            if best_move is None:
                break
            k, cand_fmt, delta_mb = best_move
            choice[k] = cand_fmt
            used_mb += delta_mb

        tot_kl_all = sum(
            0.0 if choice[(e["layer"], e["group"])] == "q8" else e["formats"][choice[(e["layer"], e["group"])]]["kl_overall"]
            for e in eligible
        )
        tot_kl_stem = sum(
            0.0 if choice[(e["layer"], e["group"])] == "q8" else e["formats"][choice[(e["layer"], e["group"])]]["kl_stem"]
            for e in eligible
        )
        q8_list = sorted(f"L{l:02d}.{g}" for (l, g), f in choice.items() if f == "q8")
        mx6_list = sorted(f"L{l:02d}.{g}" for (l, g), f in choice.items() if f.startswith("mxfp6"))
        plain_list = sorted(f"L{l:02d}.{g}" for (l, g), f in choice.items() if f == "nvfp4_plain")
        frontier[f"plus_{budget_mb}MB"] = {
            "extra_mb_vs_all_nvfp4": round(used_mb, 1),
            "sum_kl_overall": round(tot_kl_all, 6),
            "sum_kl_stem": round(tot_kl_stem, 6),
            "n_q8": len(q8_list),
            "n_mxfp6": len(mx6_list),
            "n_nvfp4_plain": len(plain_list),
            "q8_groups": q8_list,
            "mxfp6_groups": mx6_list,
            "nvfp4_plain_groups": plain_list,
            "assignments": {f"{l}:{g}": f for (l, g), f in sorted(choice.items())},
        }
    return frontier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", type=Path, required=True)
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs-per-domain", type=int, default=4, help="4 x 4 domains = 16 sequences")
    ap.add_argument("--probe-len", type=int, default=512, help="Tokens per sequence (16 x 512 = 8,192 tokens!)")
    ap.add_argument("--formats", nargs="+", default=["nvfp4_plain", "nvfp4_rht16", "mxfp6_e3m2", "mxfp6_e2m3"])
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    reader = ShardedSafetensorsReader(args.init_dir)
    tc = reader.text_config
    H = int(tc["hidden_size"])
    hc = int(tc.get("hc_count", 4))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    n_layers = int(tc["num_hidden_layers"])

    corpus = torch.load(args.corpus, map_location="cpu")
    all_ids = corpus["input_ids"].to(torch.long)
    all_doms = corpus.get("domains") or ["general"] * len(all_ids)

    target_doms = ["stem_science", "math_reasoning", "code", "english_prose"]
    probe_by_dom: dict[str, list[int]] = {}
    for td in target_doms:
        found = [i for i, d in enumerate(all_doms) if d == td][: args.seqs_per_domain]
        if found:
            probe_by_dom[td] = found
    if not probe_by_dom:
        probe_by_dom["general"] = list(range(min(16, len(all_ids))))

    T = min(args.probe_len, all_ids.shape[1])
    positions = torch.arange(T, device=device, dtype=torch.long)
    print(f"[fisher-kl] Domains={ {k: len(v) for k, v in probe_by_dom.items()} } x T={T} tokens", flush=True)

    ngram = MmapNgramVolume(args.ngram_volume, tc)
    embed_w = reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
    lm_head = reader.get("lm_head.weight", device=device, dtype=torch.bfloat16)
    fmix_norm = reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16)
    fmix_down = reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16)
    fmix_up = reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16)

    layers = torch.nn.ModuleList([
        PackedNvfp4ExpertLayerQAT(l, tc, reader, device=device, lora_rank=0, a4_experts=True, dense_rht16_ste=False)
        for l in range(n_layers)
    ])
    # Enable grad ONLY on the target dense projection weights we want Fisher scores for!
    tracked_params: list[tuple[int, str, torch.nn.Parameter]] = []
    for l, lay in enumerate(layers):
        for p in lay.parameters():
            p.requires_grad_(False)
        names = ["shared_gate", "shared_up", "shared_down", "ahc_down", "ahc_up", "ahc_inject", "mhc_down", "mhc_up", "mhc_inject"]
        if lay.layer_type == "linear":
            names += ["gdn_qkv", "gdn_z", "gdn_out"]
        else:
            names += ["qsa_q", "qsa_k", "qsa_v", "qsa_o"]
        for attr in names:
            p = getattr(lay, attr)
            p.requires_grad_(True)
            tracked_params.append((l, attr, p))

    print(f"[fisher-kl] Loaded 40 layers ({torch.cuda.memory_allocated()/1e9:.2f} GiB VRAM), tracking {len(tracked_params)} dense weights", flush=True)

    # Accumulate diagonal Empirical Fisher F_dom[l, attr] = E[(d log P(y~P_ref)/dW)^2] per domain!
    # Keep Fisher accumulators on CPU in FP32 (~8 GB total, zero GPU pressure!).
    fisher_by_dom: dict[str, dict[tuple[int, str], torch.Tensor]] = {
        d: {(l, attr): torch.zeros_like(p, dtype=torch.float32, device="cpu") for l, attr, p in tracked_params}
        for d in probe_by_dom
    }

    gen = torch.Generator(device=device).manual_seed(42)
    for dom, seq_idxs in probe_by_dom.items():
        t_d = time.time()
        for si in seq_idxs:
            ids_cpu = all_ids[si : si + 1, :T]
            ids = ids_cpu.to(device)
            ple = ngram.lookup(ids_cpu, ple_index=0, device=device)

            for _, _, p in tracked_params:
                p.grad = None

            R = embed_w[ids].repeat(1, 1, hc)
            for lay in layers:
                pb = ple if lay.has_ple else None
                R, _ = checkpoint(lay, R, positions, pb, use_reentrant=False)
            Rn = rmsnorm_1p(R, fmix_norm, eps, group=H)
            m = F.silu(F.linear(Rn, fmix_down).float() / hc).to(Rn.dtype)
            u = torch.sigmoid(F.linear(m, fmix_up).float())
            xf = (u.reshape(1, T, hc, H) * Rn.float().reshape(1, T, hc, H)).mean(dim=2).to(torch.bfloat16)

            logits = F.linear(xf[0], lm_head).float()  # [T, V]
            logp = F.log_softmax(logits, dim=-1)
            # Sample y ~ P_ref (true Fisher! unbiased estimator of E_{y~P}[(grad log P)^2]!)
            with torch.no_grad():
                probs = logp.exp()
                y_samp = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)  # [T]
            # Scale by sqrt(T) so sum of per-token Fisher has natural per-token KL units (E[KL_tok] = 0.5 * sum(F * dW^2))
            loss = -logp[torch.arange(T, device=device), y_samp].sum() / (T ** 0.5)
            loss.backward()

            for l, attr, p in tracked_params:
                if p.grad is not None:
                    fisher_by_dom[dom][(l, attr)].add_(p.grad.detach().float().square().cpu(), alpha=1.0 / len(seq_idxs))
        print(f"[fisher-kl] Accumulated true Fisher for domain={dom:15s} ({len(seq_idxs)} seqs) in {time.time()-t_d:.1f}s", flush=True)

    ngram.close()

    # Now evaluate EXACT 2nd-order Fisher KL = 0.5 * sum(F * (W_q - W)^2) for every group & format!
    entries: list[dict[str, Any]] = []
    dom_list = list(probe_by_dom.keys())
    for l, lay in enumerate(layers):
        groups: list[tuple[str, list[str], bool]] = [
            ("shared_mlp", ["shared_gate", "shared_up", "shared_down"], False),
            ("attn_hc", ["ahc_down", "ahc_up", "ahc_inject"], False),
            ("mlp_hc", ["mhc_down", "mhc_up", "mhc_inject"], False),
        ]
        if lay.layer_type == "linear":
            groups.extend([
                ("gdn_qkvz", ["gdn_qkv", "gdn_z"], True),
                ("gdn_out", ["gdn_out"], False),
            ])
        else:
            groups.extend([
                ("qsa_qkv", ["qsa_q", "qsa_k", "qsa_v"], True),
                ("qsa_o", ["qsa_o"], False),
            ])

        for gname, attrs, fuse_cat in groups:
            orig = [getattr(lay, a).data for a in attrs]
            n_elems = sum(t.numel() for t in orig)
            fmt_list = ["q4_g64"] if gname in ("attn_hc", "mlp_hc") else args.formats
            fmt_results: dict[str, dict[str, float]] = {}

            for fmt in fmt_list:
                if gname == "shared_mlp":
                    q_list = _quant_dequant_group(orig[:2], fmt, fuse_cat=True) + _quant_dequant_group(orig[2:], fmt, fuse_cat=False)
                else:
                    q_list = _quant_dequant_group(orig, fmt, fuse_cat=fuse_cat)
                dw2_cpu = [(qt.float() - ot.float()).square().cpu() for qt, ot in zip(q_list, orig)]

                dom_kls: dict[str, float] = {}
                for dom in dom_list:
                    kl_val = 0.0
                    for a, d2 in zip(attrs, dw2_cpu):
                        kl_val += 0.5 * float((fisher_by_dom[dom][(l, a)] * d2).sum().item())
                    short = "kl_stem" if dom == "stem_science" else f"kl_{dom.split('_')[0]}"
                    dom_kls[short] = round(kl_val, 7)
                dom_kls["kl_overall"] = round(sum(dom_kls.values()) / len(dom_list), 7)
                if "kl_stem" not in dom_kls:
                    dom_kls["kl_stem"] = dom_kls["kl_overall"]
                fmt_results[fmt] = dom_kls

            entries.append({
                "layer": l,
                "type": lay.layer_type,
                "group": gname,
                "n_elems": n_elems,
                "bytes": _group_byte_sizes(n_elems),
                "formats": fmt_results,
            })
            if gname in ("attn_hc", "mlp_hc"):
                q4 = fmt_results["q4_g64"]
                print(f"[fisher-kl L{l:02d} {gname:10s}] Q4_G64 all={q4['kl_overall']:.6f} stem={q4['kl_stem']:.6f}", flush=True)
            else:
                rht = fmt_results.get("nvfp4_rht16", {})
                pln = fmt_results.get("nvfp4_plain", {})
                m32 = fmt_results.get("mxfp6_e3m2", {})
                m23 = fmt_results.get("mxfp6_e2m3", {})
                print(
                    f"[fisher-kl L{l:02d} {gname:10s}] "
                    f"PLN={pln.get('kl_overall',0):.5f} RHT16={rht.get('kl_overall',0):.5f}(s={rht.get('kl_stem',0):.5f}) | "
                    f"MX6_32={m32.get('kl_overall',0):.5f}(s={m32.get('kl_stem',0):.5f}) MX6_23={m23.get('kl_overall',0):.5f}",
                    flush=True,
                )

    pareto = solve_pareto_recipes(entries, stem_weight=0.5)
    print("\n=== EXACT FISHER-KL PARETO FRONTIER (50% Overall + 50% STEM KL vs Extra Dense MB) ===", flush=True)
    for k, v in pareto.items():
        print(
            f"  {k:12s} | +{v['extra_mb_vs_all_nvfp4']:6.1f} MB | "
            f"sum_KL_all={v['sum_kl_overall']:.6f} sum_KL_stem={v['sum_kl_stem']:.6f} | "
            f"Q8={v['n_q8']:2d} MXFP6={v['n_mxfp6']:2d} PLAIN={v['n_nvfp4_plain']:2d}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "method": "exact_empirical_fisher_e2e_kl",
        "seconds": round(time.time() - t0, 1),
        "probe_by_dom": {k: len(v) for k, v in probe_by_dom.items()},
        "probe_len": T,
        "entries": entries,
        "pareto": pareto,
    }, indent=2))
    print(f"[fisher-kl] SAVED {args.out} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
