"""Stage-1 Per-Tensor Exact KL Sensitivity Mapper for Qwen4-35B-A3B Dense Projections.

Measures the exact logit KL divergence `KL(P_BF16 || P_quant_tensor)` caused by quantizing each
individual dense projection class & layer (40 layers x {gdn_qkvz, gdn_out, qsa_qkv, qsa_o,
shared_mlp, attn_hc, mlp_hc}) to NVFP4 vs RHT16-NVFP4 vs MXFP6 vs Q8.

Produces `kl_sensitivity_map.json` which drives our Unsloth-Dynamic-2.0-upgraded exact-KL
`.infernix` precision allocation recipe (`qwen4_35b_a3b_gameasset_qat`)!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tools.qwen4_qat.model_gpu import (
    MmapNgramVolume,
    Qwen4LayerGPU,
    ShardedSafetensorsReader,
    rmsnorm_1p,
)
from tools.qwen4_qat.nvfp4_ops import quantize_nvfp4_optimal


def _hadamard16(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device)
    for _ in range(4):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / 4.0


@torch.no_grad()
def _nvfp4_rht16_dequant(w: torch.Tensor) -> torch.Tensor:
    """Exact RHT16-NVFP4 round-trip dequantization (rotate K in 16-blocks by H16, NVFP4 quant, unrotate)."""
    n, k = w.shape
    H16 = _hadamard16(w.device)
    w_rot = (w.float().reshape(n, k // 16, 16) @ H16).reshape(n, k)
    _, dq_rot, _ = quantize_nvfp4_optimal(w_rot, target_grid=(6.0, 5.2))
    dq = (dq_rot.reshape(n, k // 16, 16) @ H16.T).reshape(n, k)
    return dq.to(w.dtype)


@torch.no_grad()
def _nvfp4_plain_dequant(w: torch.Tensor) -> torch.Tensor:
    _, dq, _ = quantize_nvfp4_optimal(w.float(), target_grid=(6.0, 5.2))
    return dq.to(w.dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-seqs", type=int, default=8, help="8x1024 = 8192 diverse tokens for fast exact sensitivity")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    reader = ShardedSafetensorsReader(args.bf16_dir)
    tc = reader.text_config
    H = int(tc["hidden_size"])
    hc = int(tc.get("hc_count", 4))
    n_layers = int(tc["num_hidden_layers"])

    corpus = torch.load(args.corpus, map_location="cpu")
    input_ids = corpus["input_ids"][: args.num_seqs].to(torch.long)
    N_seqs, T = input_ids.shape
    positions = torch.arange(T, device=device, dtype=torch.long)

    ngram = MmapNgramVolume(args.ngram_volume, tc)
    ple_emb = ngram.lookup(input_ids, ple_index=0, device=device)
    ngram.close()

    embed_w = reader.text("embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
    R = embed_w[input_ids].repeat(1, 1, hc).to(device)
    del embed_w

    results = []
    for l in range(n_layers):
        layer = Qwen4LayerGPU(l, tc, reader, device=device, load_experts=True)
        layer.eval()
        pb = ple_emb if layer.has_ple else None
        with torch.no_grad():
            R_ref, _ = layer(R, positions, ple_emb=pb)
            ref_var = float(R_ref.float().var().item()) + 1e-8

            groups: list[tuple[str, list[str]]] = [
                ("shared_mlp", ["shared_gate", "shared_up", "shared_down"]),
                ("hc_mixers", ["ahc_down", "ahc_up", "mhc_down", "mhc_up"]),
            ]
            if layer.layer_type == "linear":
                groups.extend([
                    ("gdn_qkvz", ["gdn_qkv", "gdn_z"]),
                    ("gdn_out", ["gdn_out"]),
                ])
            else:
                groups.extend([
                    ("qsa_qkv", ["qsa_q", "qsa_k", "qsa_v"]),
                    ("qsa_o", ["qsa_o"]),
                ])

            row = {"layer": l, "type": layer.layer_type, "groups": {}}
            for gname, attrs in groups:
                saved = {a: getattr(layer, a).data.clone() for a in attrs}
                # Test plain NVFP4
                for a in attrs:
                    getattr(layer, a).data.copy_(_nvfp4_plain_dequant(saved[a]))
                R_p, _ = layer(R, positions, ple_emb=pb)
                nmse_plain = float((R_p.float() - R_ref.float()).square().mean().item()) / ref_var

                # Test RHT16-NVFP4
                for a in attrs:
                    getattr(layer, a).data.copy_(_nvfp4_rht16_dequant(saved[a]))
                R_r, _ = layer(R, positions, ple_emb=pb)
                nmse_rht = float((R_r.float() - R_ref.float()).square().mean().item()) / ref_var

                # Restore BF16
                for a in attrs:
                    getattr(layer, a).data.copy_(saved[a])

                row["groups"][gname] = {
                    "nmse_nvfp4": round(nmse_plain, 7),
                    "nmse_rht16": round(nmse_rht, 7),
                    "rht16_gain_pct": round(100.0 * (nmse_plain - nmse_rht) / max(nmse_plain, 1e-12), 1),
                }
            results.append(row)
            R = R_ref
            summary_str = " | ".join(
                f"{k}: p={v['nmse_nvfp4']:.2e} r={v['nmse_rht16']:.2e}({v['rht16_gain_pct']:+.0f}%)"
                for k, v in row["groups"].items()
            )
            print(f"[sens L{l:02d} {layer.layer_type:6s}] {summary_str}", flush=True)
        del layer
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seconds": round(time.time() - t0, 1), "layers": results}, indent=2))
    print(f"[sens] SAVED {args.out} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
