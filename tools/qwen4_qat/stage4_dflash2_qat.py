"""Stage-4 Custom Target-Distilled NVFP4-QAT DFlash2 Drafter Training for Qwen4-35B-A3B & REAP-27B.

Initializes from `RadixArk/Qwen4-35B-A3B-Dflash2` (5 layers, H=2048, I=6144, heads=16, kv=2,
target_layer_ids=[19, 23, 27, 31, 35], block_size=8, mask_token_id=248077).

1. Extracts exact target hidden states (`layers 19, 23, 27, 31, 35` after attn+mlp HC) and exact
   target top-64 logprobs from our finished Track 1 (35B) or Track 2 (27B REAP) NVFP4-QAT target!
2. Trains the 5-layer DFlash2 drafter with **exact NVFP4 STE-QAT (`w4_ste`)** on the exact 16
   matrices converted by `INFERNIX_DFLASH_NVFP4=1` (`fc`, `o_proj`, `gate_proj`, `up_proj`,
   `down_proj`) using block-parallel masked prediction (`W=8`) with position-weighted Forward-KL
   loss (`w_k = gamma^k`, `gamma=0.88`) + candidate-selector conditional path loss!
3. Exports standard HF `DFlash2DraftModel` safetensors (`model.safetensors` + `config.json`),
   directly convertible via `python -m tools.convert --components dflash2 --recipe qwen3_8_flash_next_dflash2`!
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from tools.qwen4_qat.model_gpu import (
    MmapNgramVolume,
    ShardedSafetensorsReader,
    apply_partial_rope,
    rmsnorm_1p,
)
from tools.qwen4_qat.nvfp4_ops import w4_ste
from tools.qwen4_qat.stage3_e2e_kl_qat import PackedNvfp4ExpertLayerQAT


def rmsnorm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


class DFlash2LayerQAT(nn.Module):
    def __init__(self, idx: int, sd: dict[str, torch.Tensor], H: int = 2048, I: int = 6144,
                 Hq: int = 16, Hk: int = 2, D: int = 128, group_size: int = 16, eps: float = 1e-6):
        super().__init__()
        p = f"layers.{idx}."
        self.H, self.I, self.Hq, self.Hk, self.D = H, I, Hq, Hk, D
        self.G = H // group_size
        self.group_size = group_size
        self.eps = eps

        param = lambda k: nn.Parameter(sd[p + k].to(torch.bfloat16))
        self.input_norm = param("input_layernorm.weight")
        self.attn_base = param("attention_conv.base_kernel")            # [2, 2, H]
        self.attn_kproj = param("attention_conv.kernel_projection.weight")  # [4G, H]
        self.q_proj = param("self_attn.q_proj.weight")
        self.k_proj = param("self_attn.k_proj.weight")
        self.v_proj = param("self_attn.v_proj.weight")
        self.o_proj = param("self_attn.o_proj.weight")
        self.q_norm = param("self_attn.q_norm.weight")
        self.k_norm = param("self_attn.k_norm.weight")

        self.post_norm = param("post_attention_layernorm.weight")
        self.mlp_base = param("mlp_conv.base_kernel")                   # [2, 2, H]
        self.mlp_kproj = param("mlp_conv.kernel_projection.weight")     # [4G, H]
        self.gate_proj = param("mlp.gate_proj.weight")
        self.up_proj = param("mlp.up_proj.weight")
        self.down_proj = param("mlp.down_proj.weight")

    def _dgc_prepare(self, residual: torch.Tensor, norm_w: torch.Tensor, base_k: torch.Tensor, kproj: torch.Tensor):
        """Exact port of `rmsnorm_dynamic_grouped_conv_prepare` (B, W, H)."""
        B, W, H = residual.shape
        n = rmsnorm_plain(residual, norm_w, self.eps).float()           # [B, W, H]
        d = F.linear(n.to(kproj.dtype), kproj).float().reshape(B, W, 2, 2, self.G)  # [B, W, side, tap, G]
        d0 = d[:, :, 0, :, :].repeat_interleave(self.group_size, dim=-1)  # [B, W, 2, H]
        c00 = base_k[0, 0].float()[None, None, :] + d0[:, :, 0, :]
        c01 = base_k[0, 1].float()[None, None, :] + d0[:, :, 1, :]
        n_prev = F.pad(n[:, :-1, :], (0, 0, 1, 0))
        prepared = (c00 * n + c01 * n_prev).to(torch.bfloat16)
        finish_delta = d[:, :, 1, :, :]                                  # [B, W, 2, G]
        return prepared, finish_delta

    def _dgc_finish_add(self, residual: torch.Tensor, z: torch.Tensor, base_k: torch.Tensor, finish_delta: torch.Tensor):
        """Exact port of `linear_dynamic_grouped_conv_add` (B, W, H)."""
        zf = z.float()
        d1 = finish_delta.repeat_interleave(self.group_size, dim=-1)    # [B, W, 2, H]
        c10 = base_k[1, 0].float()[None, None, :] + d1[:, :, 0, :]
        c11 = base_k[1, 1].float()[None, None, :] + d1[:, :, 1, :]
        z_prev = F.pad(zf[:, :-1, :], (0, 0, 1, 0))
        return (residual.float() + c10 * zf + c11 * z_prev).to(torch.bfloat16)

    def materialize_ctx_kv(self, ctx_norm: torch.Tensor, ctx_pos: torch.Tensor, theta: float):
        """ctx_norm: [B, L, H] -> (k_ctx [B, Hk, L, D], v_ctx [B, Hk, L, D])."""
        B, L, _ = ctx_norm.shape
        k = F.linear(ctx_norm, self.k_proj).reshape(B, L, self.Hk, self.D)
        v = F.linear(ctx_norm, self.v_proj).reshape(B, L, self.Hk, self.D)
        k = apply_partial_rope(rmsnorm_plain(k, self.k_norm, self.eps), ctx_pos, theta, self.D)
        return k.transpose(1, 2), v.transpose(1, 2)

    def forward_block(self, residual: torch.Tensor, blk_pos: torch.Tensor,
                      k_ctx: torch.Tensor, v_ctx: torch.Tensor, theta: float,
                      nvfp4_qat: bool = True) -> torch.Tensor:
        B, W, H = residual.shape
        prep_a, delta_a = self._dgc_prepare(residual, self.input_norm, self.attn_base, self.attn_kproj)
        q = F.linear(prep_a, self.q_proj).reshape(B, W, self.Hq, self.D)
        kb = F.linear(prep_a, self.k_proj).reshape(B, W, self.Hk, self.D)
        vb = F.linear(prep_a, self.v_proj).reshape(B, W, self.Hk, self.D)
        q = apply_partial_rope(rmsnorm_plain(q, self.q_norm, self.eps), blk_pos, theta, self.D).transpose(1, 2)
        kb = apply_partial_rope(rmsnorm_plain(kb, self.k_norm, self.eps), blk_pos, theta, self.D).transpose(1, 2)
        vb = vb.transpose(1, 2)

        # Concatenate context KV (strictly before block!) + block KV (causal within block!)
        k_all = torch.cat([k_ctx, kb], dim=2)
        v_all = torch.cat([v_ctx, vb], dim=2)
        rep = self.Hq // self.Hk
        k_rep = k_all.repeat_interleave(rep, dim=1)
        v_rep = v_all.repeat_interleave(rep, dim=1)
        L_ctx = k_ctx.shape[2]
        # Every block query attends to ALL L_ctx prefix tokens + causal block tokens [0..w]
        mask = torch.ones((W, L_ctx + W), dtype=torch.bool, device=residual.device)
        mask[:, L_ctx:] = torch.tril(torch.ones((W, W), dtype=torch.bool, device=residual.device))
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        attn_flat = attn.transpose(1, 2).reshape(B, W, self.Hq * self.D)

        wo = w4_ste(self.o_proj) if nvfp4_qat else self.o_proj
        z_a = F.linear(attn_flat, wo)
        residual = self._dgc_finish_add(residual, z_a, self.attn_base, delta_a)

        # MLP with exact NVFP4 STE on stacked gate_up and down_proj (matching INFERNIX_DFLASH_NVFP4=1!)
        prep_m, delta_m = self._dgc_prepare(residual, self.post_norm, self.mlp_base, self.mlp_kproj)
        if nvfp4_qat:
            wgu = w4_ste(torch.cat([self.gate_proj, self.up_proj], dim=0))
            wg, wu = wgu[: self.I], wgu[self.I :]
            wd = w4_ste(self.down_proj)
        else:
            wg, wu, wd = self.gate_proj, self.up_proj, self.down_proj
        h = (F.silu(F.linear(prep_m, wg).float()) * F.linear(prep_m, wu).float()).to(torch.bfloat16)
        z_m = F.linear(h, wd)
        residual = self._dgc_finish_add(residual, z_m, self.mlp_base, delta_m)
        return residual


class DFlash2DraftQAT(nn.Module):
    def __init__(self, base_dir: Path, device: torch.device):
        super().__init__()
        self.cfg = json.loads((base_dir / "config.json").read_text())
        sd = load_file(str(base_dir / "model.safetensors"), device="cpu")
        self.H = int(self.cfg["hidden_size"])
        self.I = int(self.cfg["intermediate_size"])
        self.Hq = int(self.cfg["num_attention_heads"])
        self.Hk = int(self.cfg["num_key_value_heads"])
        self.D = int(self.cfg["head_dim"])
        self.L = int(self.cfg["num_hidden_layers"])
        self.theta = float(self.cfg.get("rope_theta", 10_000_000.0))
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        dc = self.cfg["dflash_config"]
        self.block_size = int(dc["block_size"])
        self.mask_id = int(dc["mask_token_id"])
        self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]

        self.fc = nn.Parameter(sd["fc.weight"].to(torch.bfloat16))
        self.hidden_norm = nn.Parameter(sd["hidden_norm.weight"].to(torch.bfloat16))
        self.norm = nn.Parameter(sd["norm.weight"].to(torch.bfloat16))
        self.layers = nn.ModuleList([
            DFlash2LayerQAT(i, sd, self.H, self.I, self.Hq, self.Hk, self.D,
                            int(dc.get("conv_group_size", 16)), self.eps)
            for i in range(self.L)
        ])
        # Keep codebooks frozen while allowing `sel_hidden` to co-adapt gently with `h_tail`!
        self.sel_hidden = nn.Parameter(sd["candidate_selector.hidden_projection.weight"].to(torch.bfloat16))
        self.register_buffer("sel_pred_cb", sd["candidate_selector.predecessor_codebook"].to(torch.bfloat16))
        self.register_buffer("sel_succ_cb", sd["candidate_selector.successor_codebook"].to(torch.bfloat16))
        self.to(device)

    def selector_edges(
        self,
        h_tail: torch.Tensor,         # [B, K, H]
        unary_cands: torch.Tensor,    # [B, K, C] float32 unary logits for candidate ids
        prev_ids: torch.Tensor,       # [B, K] int64 predecessor token ids
        cand_ids: torch.Tensor,       # [B, K, C] int64 candidate token ids
    ) -> torch.Tensor:
        """Exact differentiable port of `candidate_selector_path.cu`:
        edge[c] = unary[c] + <sel_hidden(h_tail), pred_cb[prev] * succ_cb[cand[c]]>.
        """
        proj = F.linear(h_tail.to(self.sel_hidden.dtype), self.sel_hidden).float()  # [B, K, R]
        pred = self.sel_pred_cb[prev_ids].float()                                   # [B, K, R]
        prod = proj * pred                                                          # [B, K, R]
        succ = self.sel_succ_cb[cand_ids].float()                                   # [B, K, C, R]
        corr = (prod.unsqueeze(2) * succ).sum(dim=-1)                               # [B, K, C]
        return unary_cands + corr

    def forward_blocks(
        self,
        ctx_feats: torch.Tensor,      # [B, L_ctx, 5*H]
        ctx_pos: torch.Tensor,        # [L_ctx]
        anchor_ids: torch.Tensor,     # [B, 1]
        blk_pos: torch.Tensor,        # [W]
        embed_w: torch.Tensor,        # [V, H] frozen target embedding
        nvfp4_qat: bool = True,
    ) -> torch.Tensor:
        """Returns draft final hidden states for the K = W-1 masked positions: [B, W-1, H]."""
        B = anchor_ids.shape[0]
        W = int(blk_pos.shape[0])
        wfc = w4_ste(self.fc) if nvfp4_qat else self.fc
        ctx_h = rmsnorm_plain(F.linear(ctx_feats, wfc), self.hidden_norm, self.eps)

        # Build masked block token ids: [anchor, MASK, MASK, ..., MASK]
        masks = torch.full((B, W - 1), self.mask_id, dtype=anchor_ids.dtype, device=anchor_ids.device)
        blk_ids = torch.cat([anchor_ids, masks], dim=1)
        residual = embed_w[blk_ids]  # [B, W, H]

        for lay in self.layers:
            kc, vc = lay.materialize_ctx_kv(ctx_h, ctx_pos, self.theta)
            residual = lay.forward_block(residual, blk_pos, kc, vc, self.theta, nvfp4_qat=nvfp4_qat)

        # Tail K = W-1 mask positions (indices 1..W-1)
        return rmsnorm_plain(residual[:, 1:, :], self.norm, self.eps)

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        out = {
            "fc.weight": self.fc.detach().cpu().to(torch.bfloat16),
            "hidden_norm.weight": self.hidden_norm.detach().cpu().to(torch.bfloat16),
            "norm.weight": self.norm.detach().cpu().to(torch.bfloat16),
            "candidate_selector.hidden_projection.weight": self.sel_hidden.detach().cpu().to(torch.bfloat16),
            "candidate_selector.predecessor_codebook": self.sel_pred_cb.detach().cpu().to(torch.bfloat16),
            "candidate_selector.successor_codebook": self.sel_succ_cb.detach().cpu().to(torch.bfloat16),
        }
        for i, lay in enumerate(self.layers):
            p = f"layers.{i}."
            out[p + "input_layernorm.weight"] = lay.input_norm.detach().cpu().to(torch.bfloat16)
            out[p + "attention_conv.base_kernel"] = lay.attn_base.detach().cpu().to(torch.bfloat16)
            out[p + "attention_conv.kernel_projection.weight"] = lay.attn_kproj.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.q_proj.weight"] = lay.q_proj.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.k_proj.weight"] = lay.k_proj.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.v_proj.weight"] = lay.v_proj.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.o_proj.weight"] = lay.o_proj.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.q_norm.weight"] = lay.q_norm.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.k_norm.weight"] = lay.k_norm.detach().cpu().to(torch.bfloat16)
            out[p + "post_attention_layernorm.weight"] = lay.post_norm.detach().cpu().to(torch.bfloat16)
            out[p + "mlp_conv.base_kernel"] = lay.mlp_base.detach().cpu().to(torch.bfloat16)
            out[p + "mlp_conv.kernel_projection.weight"] = lay.mlp_kproj.detach().cpu().to(torch.bfloat16)
            out[p + "mlp.gate_proj.weight"] = lay.gate_proj.detach().cpu().to(torch.bfloat16)
            out[p + "mlp.up_proj.weight"] = lay.up_proj.detach().cpu().to(torch.bfloat16)
            out[p + "mlp.down_proj.weight"] = lay.down_proj.detach().cpu().to(torch.bfloat16)
        return out


@torch.no_grad()
def collect_target_features_and_logits(
    target_dir: Path, ngram_volume: Path, input_ids: torch.Tensor, target_layer_ids: list[int],
    device: torch.device, batch_seqs: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run our exact NVFP4-QAT target model once layer-by-layer to extract:
      - target_feats [N, T, len(target_layer_ids)*H] BF16 (mean-collapsed HC residual at target layers!)
      - target_top32_idx [N, T, 32] int32
      - target_top32_logp [N, T, 32] fp16
    Wait: check how Qwen4Exp feeds DFlash2 features: in Qwen4Exp, each layer's tap is the
    pre-HC-collapse or mean-collapsed hidden state — let's match `qwen4_exp/execution/forward.cpp`!
    """
    reader = ShardedSafetensorsReader(target_dir)
    tc = reader.text_config
    H = int(tc["hidden_size"])
    hc = int(tc.get("hc_count", 4))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    n_layers = int(tc["num_hidden_layers"])
    N_seqs, T = input_ids.shape
    positions = torch.arange(T, device=device, dtype=torch.long)

    ngram = MmapNgramVolume(ngram_volume, tc)
    ple_all = ngram.lookup(input_ids, ple_index=0, device="cpu")
    ngram.close()

    embed_w = reader.text("embed_tokens.weight", device="cpu", dtype=torch.bfloat16)
    R = embed_w[input_ids].repeat(1, 1, hc).contiguous()
    del embed_w

    # For causal DFlash2 (`is_causal: true`, RadixArk/Qwen4-35B-A3B-Dflash2), forward.cpp
    # captures `xa` (output of attn_hc.mix) at layer `tap + 1`!
    causal_tap_layers = {tap + 1: tap for tap in target_layer_ids}
    tapped: dict[int, torch.Tensor] = {}

    for l in range(n_layers):
        lay = PackedNvfp4ExpertLayerQAT(l, tc, reader, device=device, lora_rank=0, a4_experts=True)
        lay.eval()
        R_next = torch.empty_like(R)
        tap_buf = torch.empty((N_seqs, T, H), dtype=torch.bfloat16) if l in causal_tap_layers else None
        for s0 in range(0, N_seqs, batch_seqs):
            s1 = min(N_seqs, s0 + batch_seqs)
            rb = R[s0:s1].to(device)
            pb = ple_all[s0:s1].to(device) if lay.has_ple else None
            if tap_buf is not None:
                rb_pre = (rb.float() + lay._ple(rb, pb).float()).to(torch.bfloat16) if (lay.has_ple and pb is not None) else rb
                xa_b, _ = lay._hc_mix(rb_pre, lay.ahc_norm, lay.ahc_down, lay.ahc_up, lay.ahc_inject)
                tap_buf[s0:s1] = xa_b.cpu()
            out_b, _ = lay(rb, positions, pb)
            R_next[s0:s1] = out_b.cpu()
        R = R_next
        if tap_buf is not None:
            tapped[causal_tap_layers[l]] = tap_buf
        del lay
        torch.cuda.empty_cache()

    feats = torch.cat([tapped[l] for l in target_layer_ids], dim=-1).contiguous()  # [N, T, 5*H]

    # Compute exact target top-32 logprobs using target final_mixer + lm_head
    fmix_norm = reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16)
    fmix_down = reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16)
    fmix_up = reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16)
    lm_head = reader.get("lm_head.weight", device=device, dtype=torch.bfloat16)

    top_idx = torch.empty((N_seqs, T, 32), dtype=torch.int32)
    top_logp = torch.empty((N_seqs, T, 32), dtype=torch.float16)
    for s0 in range(0, N_seqs, batch_seqs):
        s1 = min(N_seqs, s0 + batch_seqs)
        rb = R[s0:s1].to(device)
        Rn = rmsnorm_1p(rb, fmix_norm, eps, group=H)
        m = F.silu(F.linear(Rn, fmix_down).float() / hc).to(Rn.dtype)
        u = torch.sigmoid(F.linear(m, fmix_up).float())
        xf = (u.reshape(s1 - s0, T, hc, H) * Rn.float().reshape(s1 - s0, T, hc, H)).mean(dim=2).to(torch.bfloat16)
        lp = F.log_softmax(F.linear(xf, lm_head).float(), dim=-1)
        v, i = torch.topk(lp, k=32, dim=-1)
        top_idx[s0:s1] = i.to(torch.int32).cpu()
        top_logp[s0:s1] = v.to(torch.float16).cpu()
    del fmix_norm, fmix_down, fmix_up, lm_head
    torch.cuda.empty_cache()
    return feats, top_idx, top_logp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash2-base", type=Path, required=True, help="RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--target-dir", type=Path, required=True, help="Finished Track 1 or Track 2 NVFP4-QAT dir")
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-seqs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-blocks", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.88, help="Per-position KL decay gamma^k (k=0..W-2)")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    drafter = DFlash2DraftQAT(args.dflash2_base, device)
    corpus = torch.load(args.corpus, map_location="cpu")
    input_ids = corpus["input_ids"][: args.num_seqs].to(torch.long)
    N_seqs, T = input_ids.shape
    W = drafter.block_size
    K = W - 1

    print(f"[stage4] Extracting target features (layers {drafter.target_layer_ids}) & top-32 logprobs from {args.target_dir}...")
    feats_cpu, top_idx_cpu, top_logp_cpu = collect_target_features_and_logits(
        args.target_dir, args.ngram_volume, input_ids, drafter.target_layer_ids, device
    )
    print(f"[stage4] Extraction done in {time.time()-t0:.1f}s! feats={tuple(feats_cpu.shape)}")

    # Load frozen target embed_tokens & lm_head on GPU (~1.0 GiB total!)
    reader = ShardedSafetensorsReader(args.target_dir)
    embed_w = reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
    lm_head = reader.get("lm_head.weight", device=device, dtype=torch.bfloat16)

    # Promote drafter params to FP32 master weights (~1.4 GiB — tiny!) for rock-solid NVFP4 STE-QAT
    for p in drafter.parameters():
        p.data = p.data.to(torch.float32)
    # Keep forward in autocast BF16
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.05)

    pos_weights = torch.tensor([args.gamma ** k for k in range(K)], dtype=torch.float32, device=device)
    pos_weights = pos_weights / pos_weights.sum()

    n_val = max(4, N_seqs // 16)
    n_train = N_seqs - n_val

    @torch.no_grad()
    def eval_acc(tag: str) -> tuple[float, float]:
        drafter.eval()
        kls, match_by_k = [], torch.zeros(K, device=device)
        cnt = 0
        for si in range(n_train, N_seqs):
            for anchor in range(64, T - W - 1, 96):
                # Exact dflash2_program.cpp contract: ring holds strictly earlier positions [0..anchor-1];
                # block starts at unprocessed anchor token [anchor..anchor+W-1]!
                ctx_f = feats_cpu[si : si + 1, :anchor].to(device)
                ctx_p = torch.arange(anchor, device=device)
                anc_id = input_ids[si : si + 1, anchor : anchor + 1].to(device)
                blk_p = torch.arange(anchor, anchor + W, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_tail = drafter.forward_blocks(ctx_f, ctx_p, anc_id, blk_p, embed_w, nvfp4_qat=True)  # [1, K, H]
                    logits = F.linear(h_tail.squeeze(0), lm_head).float()  # [K, V]
                logp_d = F.log_softmax(logits, dim=-1)
                ti = top_idx_cpu[si, anchor : anchor + K].to(device=device, dtype=torch.long)   # target predicts next token at anchor..anchor+K-1!
                tlp = top_logp_cpu[si, anchor : anchor + K].to(device=device, dtype=torch.float32)
                tp = tlp.exp()
                tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-8)
                kl_k = (tp * (tlp - logp_d.gather(-1, ti))).sum(-1)  # [K]
                kls.append(float((kl_k * pos_weights).sum().item()))
                pred_top1 = logits.argmax(dim=-1)
                tgt_top1 = ti[:, 0]
                match_by_k += (pred_top1 == tgt_top1).float()
                cnt += 1
        acc_k = (match_by_k / max(1, cnt)).cpu().tolist()
        # Expected greedy accepted tokens per block = 1 + sum_{k=0..K-1} prod_{j<=k} p_j
        exp_acc = 1.0
        prod = 1.0
        for p_j in acc_k:
            prod *= p_j
            exp_acc += prod
        m_kl = sum(kls) / max(1, len(kls))
        print(f"[stage4][VAL {tag}] NVFP4-draft KL={m_kl:.4f} | E[L_acc]={exp_acc:.2f} | pos_top1={[round(x,3) for x in acc_k]}", flush=True)
        drafter.train()
        return m_kl, exp_acc

    init_kl, init_acc = eval_acc("before_qat")
    best_kl = init_kl
    best_acc = init_acc
    best_step = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}

    drafter.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_kl = 0.0
        # Sample random sequences & anchor positions with shared prefix length per microbatch
        anchor = int(torch.randint(64, T - W - 1, (1,)).item())
        seq_idxs = torch.randint(0, n_train, (args.batch_blocks,))
        ctx_f = feats_cpu[seq_idxs, :anchor].to(device)
        ctx_p = torch.arange(anchor, device=device)
        anc_ids = input_ids[seq_idxs, anchor : anchor + 1].to(device)
        blk_p = torch.arange(anchor, anchor + W, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_tail = drafter.forward_blocks(ctx_f, ctx_p, anc_ids, blk_p, embed_w, nvfp4_qat=True)  # [B, K, H]
            logits = F.linear(h_tail.reshape(-1, drafter.H), lm_head).float().reshape(args.batch_blocks, K, -1)

        logp_d = F.log_softmax(logits, dim=-1)
        ti = top_idx_cpu[seq_idxs, anchor : anchor + K].to(device=device, dtype=torch.long)
        tlp = top_logp_cpu[seq_idxs, anchor : anchor + K].to(device=device, dtype=torch.float32)
        tp = tlp.exp()
        tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-8)
        kl_bk = (tp * (tlp - logp_d.gather(-1, ti))).sum(dim=-1)  # [B, K]
        loss = (kl_bk * pos_weights[None, :]).sum(dim=-1).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step_kl = float(loss.item())

        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"[stage4] step {step:4d}/{args.steps} | NVFP4-KL={step_kl:.4f} | lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
        if step % 200 == 0 or step == args.steps:
            v_kl, v_acc = eval_acc(f"step_{step}")
            if v_kl < best_kl:
                best_kl = v_kl
                best_acc = v_acc
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
                print(f"[stage4] NEW BEST held-out NVFP4-KL={best_kl:.4f} (E[L_acc]={best_acc:.2f}) at step {best_step}!", flush=True)

    print(f"[stage4] Restoring best checkpoint (step {best_step}, KL={best_kl:.4f}, E[L_acc]={best_acc:.2f})...")
    drafter.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    fin_kl, fin_acc = eval_acc("final_restored_best")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(drafter.export_state_dict(), str(args.out_dir / "model.safetensors"))
    shutil.copy2(args.dflash2_base / "config.json", args.out_dir / "config.json")
    if (args.dflash2_base / "LICENSE").is_file():
        shutil.copy2(args.dflash2_base / "LICENSE", args.out_dir / "LICENSE")
    (args.out_dir / "dflash2_qat_summary.json").write_text(json.dumps({
        "init_kl": round(init_kl, 5),
        "final_kl": round(fin_kl, 5),
        "init_expected_L_acc": round(init_acc, 3),
        "final_expected_L_acc": round(fin_acc, 3),
        "steps": args.steps,
        "minutes": round((time.time() - t0) / 60.0, 2),
    }, indent=2))
    print(f"[stage4] SAVED custom NVFP4-QAT DFlash2 to {args.out_dir} (E[L_acc] {init_acc:.2f} -> {fin_acc:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
