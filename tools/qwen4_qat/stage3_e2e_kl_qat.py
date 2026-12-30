"""Stage-3B End-to-End 40-Layer BF16-Teacher Forward-KL W4A4 QAT (Folded QA-LoRA + Full Dense/Router QAT).

Fits all 40 layers in ~48-52 GiB unified RAM on 1x GB10:
  - Keeps Stage-2/3A NVFP4 routed experts packed in 4-bit (~15.5 GiB for 35B / ~11.6 GiB for 27B REAP).
  - Attaches zero-initialized rank-r (default r=16) residual adapters (B_e @ A_e) to EVERY routed
    expert's gate/up/down matrices AND trains all dense projections (GDN/QSA/HC/shared) + routers
    under exact Blackwell W4A4 STE (`w4_ste` + `a4_ste`)!
  - Trains end-to-end with gradient checkpointing against cached **BF16 Teacher Top-64 Logprobs**
    (`0 GiB` teacher RAM!):
        L = KL(P_BF16^top64 || P_QAT) + alpha_ce * CE + lambda_route * L_routing_locality
  - At completion, FOLDS `W_final = dequant(W_nvfp4_base) + B_e @ A_e` directly back into exact
    ModelOpt NVFP4 (`weight`, `weight_scale`, `weight_scale_2`, `input_scale`) with zero runtime
    adapter overhead!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file

from tools.qwen4_qat.model_gpu import (
    MmapNgramVolume,
    ShardedSafetensorsReader,
    apply_partial_rope,
    chunked_gated_deltanet,
    rmsnorm_1p,
)
from tools.qwen4_qat.nvfp4_ops import (
    a4_ste,
    dequantize_nvfp4,
    quantize_nvfp4_optimal,
    w4_ste,
)


_RHT16_CACHE: dict[torch.device, torch.Tensor] = {}


def _rht16_q(device: torch.device) -> torch.Tensor:
    q = _RHT16_CACHE.get(device)
    if q is None:
        s = torch.tensor(
            [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
            dtype=torch.float32, device=device,
        )
        h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        for _ in range(4):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        q = (s[:, None] * h) * 0.25
        _RHT16_CACHE[device] = q
    return q


def rht16_w4_ste(w: torch.Tensor) -> torch.Tensor:
    """Bit-exact RHT16-NVFP4 STE matching `tools/convert/methods.py` `block_scale_k16_m128x4_rht16_v1`."""
    rows, k = w.shape
    q = _rht16_q(w.device)
    w_rot = (w.to(torch.float32).reshape(rows, k // 16, 16) @ q).reshape(rows, k)
    with torch.no_grad():
        # Match _NVFP4_MSE_DIVISOR_TARGET = 4.0 -> ws2 = amax / (448 * 4)
        amax = w_rot.abs().max().clamp_min(1e-8)
        ws2 = amax / (448.0 * 4.0)
        wq_rot = w4_ste(w_rot, ws2)
        wq = (wq_rot.reshape(rows, k // 16, 16) @ q.T).reshape(rows, k).to(w.dtype)
    return w + (wq - w).detach()


def mxfp6_w6_ste(w: torch.Tensor, format_name: str = "mxfp6_e3m2_g32_e8m0") -> torch.Tensor:
    """Fast, bit-exact analytic OCP MXFP6-E2M3 / E3M2 STE (zero bucketize, pure GPU elementwise!)."""
    with torch.no_grad():
        x = w.to(torch.float32)
        rows, k = x.shape
        groups = x.reshape(rows, k // 32, 32)
        abs_g = groups.abs()
        amax = abs_g.amax(dim=-1, keepdim=True)
        is_e2m3 = "e2m3" in format_name
        code_max = 7.5 if is_e2m3 else 28.0
        # Tightest UE8M0 power-of-two block scale covering group amax
        exp = torch.ceil(torch.log2(amax.clamp_min(2.0**-126) / code_max))
        scale = torch.where(amax == 0, torch.ones_like(exp), torch.exp2(exp.clamp(-126.0, 127.0)))
        v = (abs_g / scale).clamp(max=code_max)
        if is_e2m3:
            # E2M3: subnormal+exp0 [0,2) step 0.125; [2,4) step 0.25; [4,7.5] step 0.5
            step = torch.where(v < 2.0, 0.125, torch.where(v < 4.0, 0.25, 0.5))
        else:
            # E3M2: subnormal+exp0 [0,0.5) step 0.0625; normal [2^e, 2^(e+1)) step 2^(e-2)
            ev = torch.floor(torch.log2(v.clamp_min(0.25))).clamp(-2.0, 4.0)
            step = torch.exp2(ev - 2.0)
        q_abs = (torch.round(v / step) * step).clamp(max=code_max) * scale
        wq = torch.where(groups < 0, -q_abs, q_abs).reshape(rows, k).to(w.dtype)
    return w + (wq - w).detach()


def _apply_dense_fmt_ste(w: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "q8" or not fmt:
        return w
    if fmt == "nvfp4_rht16":
        return rht16_w4_ste(w)
    if fmt == "nvfp4_plain":
        return w4_ste(w)
    if fmt == "mxfp6_e3m2":
        return mxfp6_w6_ste(w, "mxfp6_e3m2_g32_e8m0")
    if fmt == "mxfp6_e2m3":
        return mxfp6_w6_ste(w, "mxfp6_e2m3_g32_e8m0")
    raise ValueError(f"Unknown dense STE format: {fmt}")


# Exact spike-layer sets from tools/convert/official_recipes.py (`qwen4_35b_a3b_gameasset_qat`)
_GAMEASSET_Q8_GDN_OUT = frozenset({0, 17, 18, 21, 22, 25, 26, 29, 33, 36})
_GAMEASSET_Q8_GDN_QKVZ = frozenset({17, 21, 22, 25, 26, 29, 33})
_GAMEASSET_Q8_SHARED = frozenset({0, 14, 39})
_GAMEASSET_PLAIN_GDN_OUT = frozenset({6, 9, 20, 24, 37})


class PackedNvfp4ExpertLayerQAT(nn.Module):
    """Memory-efficient 4-bit-backed Qwen4 layer with trainable dense/router/shared + folded rank-r
    routed expert adapters, executing exact Blackwell W4A4 STE in forward!"""

    def __init__(self, layer_idx: int, tc: dict, reader: ShardedSafetensorsReader,
                 device: torch.device, lora_rank: int = 16, a4_experts: bool = True,
                 dense_rht16_ste: bool = False, dense_ste_map: dict[str, str] | None = None,
                 qsa_ste_fmt: str = "q8"):
        super().__init__()
        self.layer_idx = layer_idx
        self.dense_rht16_ste = dense_rht16_ste
        self.dense_ste_map = dense_ste_map or {}
        self.qsa_ste_fmt = qsa_ste_fmt
        self.c = tc
        self.H = int(tc["hidden_size"])
        self.I = int(tc["moe_intermediate_size"])
        self.hc = int(tc.get("hc_count", 4))
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.E = int(tc["num_experts"])
        self.top_k = int(tc["num_experts_per_tok"])
        self.a4_experts = a4_experts
        self.lora_rank = lora_rank
        self.layer_type = (
            "full" if tc["layer_types"][layer_idx] in ("full_attention", "qwen_sparse_attention") else "linear"
        )
        rope_p = tc["rope_parameters"]
        self.theta = float(rope_p["rope_theta"])
        self.rotary = int(tc["head_dim"] * rope_p["partial_rotary_factor"])
        self.has_ple = (layer_idx + 1) in (tc.get("ple_layer_ids") or [])

        p = f"layers.{layer_idx}."
        p_param = lambda name, req=True, dt=torch.bfloat16: nn.Parameter(
            reader.text(p + name, device=device, dtype=dt), requires_grad=req
        )

        if self.has_ple:
            self.ple_key_proj = p_param("ple.key_proj.weight", req=True)
            self.ple_value_proj = p_param("ple.value_proj.weight", req=True)
            self.ple_norm_key = p_param("ple.norm_key.weight", req=False)
            self.ple_norm_query = p_param("ple.norm_query.weight", req=False)
            self.ple_norm_conv = p_param("ple.norm_conv.weight", req=False)
            self.ple_conv1d = p_param("ple.conv1d.weight", req=False)

        self.ahc_norm = p_param("attn_hyper_connection.hc_norm.weight", req=False)
        self.ahc_down = p_param("attn_hyper_connection.input_mix_weight_down.weight", req=True)
        self.ahc_up = p_param("attn_hyper_connection.input_mix_weight_up.weight", req=True)
        self.ahc_inject = p_param("attn_hyper_connection.block_inject_weight.weight", req=True)

        if self.layer_type == "linear":
            self.gdn_qkv = p_param("linear_attn.in_proj_qkv.weight", req=True)
            self.gdn_z = p_param("linear_attn.in_proj_z.weight", req=True)
            self.gdn_b = p_param("linear_attn.in_proj_b.weight", req=False)
            self.gdn_a = p_param("linear_attn.in_proj_a.weight", req=False)
            self.gdn_conv = p_param("linear_attn.conv1d.weight", req=False)
            self.gdn_A_log = p_param("linear_attn.A_log", req=False, dt=torch.float32)
            self.gdn_dt_bias = p_param("linear_attn.dt_bias", req=False, dt=torch.float32)
            self.gdn_norm = p_param("linear_attn.norm.weight", req=False)
            self.gdn_out = p_param("linear_attn.out_proj.weight", req=True)
        else:
            self.qsa_q = p_param("self_attn.q_proj.weight", req=True)
            self.qsa_k = p_param("self_attn.k_proj.weight", req=True)
            self.qsa_v = p_param("self_attn.v_proj.weight", req=True)
            self.qsa_o = p_param("self_attn.o_proj.weight", req=True)
            self.qsa_q_norm = p_param("self_attn.q_norm.weight", req=False)
            self.qsa_k_norm = p_param("self_attn.k_norm.weight", req=False)
            self.qsa_idx_qk = p_param("self_attn.indexer.index_qk_proj.weight", req=False)
            self.qsa_idx_qn = p_param("self_attn.indexer.q_layernorm.weight", req=False)
            self.qsa_idx_kn = p_param("self_attn.indexer.k_layernorm.weight", req=False)

        self.mhc_norm = p_param("mlp_hyper_connection.hc_norm.weight", req=False)
        self.mhc_down = p_param("mlp_hyper_connection.input_mix_weight_down.weight", req=True)
        self.mhc_up = p_param("mlp_hyper_connection.input_mix_weight_up.weight", req=True)
        self.mhc_inject = p_param("mlp_hyper_connection.block_inject_weight.weight", req=True)

        self.router = p_param("mlp.gate.weight", req=True, dt=torch.float32)
        self.shared_gate_score = p_param("mlp.shared_expert_gate.weight", req=True)
        self.shared_gate = p_param("mlp.shared_expert.gate_proj.weight", req=True)
        self.shared_up = p_param("mlp.shared_expert.up_proj.weight", req=True)
        self.shared_down = p_param("mlp.shared_expert.down_proj.weight", req=True)

        # Load packed 4-bit ModelOpt experts as frozen buffers (~390 MB/layer for 256E, ~290 MB for 192E!)
        ep = f"{reader.prefix}layers.{layer_idx}.mlp.experts."
        g_c, g_s, g_w2, g_in = [], [], [], []
        u_c, u_s, u_w2, u_in = [], [], [], []
        d_c, d_s, d_w2, d_in = [], [], [], []
        for e in range(self.E):
            leaf = f"{ep}{e}."
            for role, lc, ls, lw2, lin in (
                ("gate_proj", g_c, g_s, g_w2, g_in),
                ("up_proj", u_c, u_s, u_w2, u_in),
                ("down_proj", d_c, d_s, d_w2, d_in),
            ):
                lc.append(reader.get(leaf + role + ".weight"))
                ls.append(reader.get(leaf + role + ".weight_scale").view(torch.uint8))
                lw2.append(reader.get(leaf + role + ".weight_scale_2").reshape(()).to(torch.float32))
                lin.append(reader.get(leaf + role + ".input_scale").reshape(()).to(torch.float32))

        self.register_buffer("g_codes", torch.stack(g_c).to(device))
        self.register_buffer("g_scales", torch.stack(g_s).to(device))
        self.register_buffer("g_ws2", torch.stack(g_w2).to(device))
        self.register_buffer("g_inp", torch.stack(g_in).to(device))
        self.register_buffer("u_codes", torch.stack(u_c).to(device))
        self.register_buffer("u_scales", torch.stack(u_s).to(device))
        self.register_buffer("u_ws2", torch.stack(u_w2).to(device))
        self.register_buffer("u_inp", torch.stack(u_in).to(device))
        self.register_buffer("d_codes", torch.stack(d_c).to(device))
        self.register_buffer("d_scales", torch.stack(d_s).to(device))
        self.register_buffer("d_ws2", torch.stack(d_w2).to(device))
        self.register_buffer("d_inp", torch.stack(d_in).to(device))

        # Trainable rank-r residual adapters for EVERY routed expert (folded into NVFP4 at export!)
        if lora_rank > 0:
            r = lora_rank
            scale_init = 1.0 / math.sqrt(self.H)
            self.g_A = nn.Parameter(torch.randn(self.E, r, self.H, device=device, dtype=torch.bfloat16) * scale_init)
            self.g_B = nn.Parameter(torch.zeros(self.E, self.I, r, device=device, dtype=torch.bfloat16))
            self.u_A = nn.Parameter(torch.randn(self.E, r, self.H, device=device, dtype=torch.bfloat16) * scale_init)
            self.u_B = nn.Parameter(torch.zeros(self.E, self.I, r, device=device, dtype=torch.bfloat16))
            self.d_A = nn.Parameter(torch.randn(self.E, r, self.I, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(self.I)))
            self.d_B = nn.Parameter(torch.zeros(self.E, self.H, r, device=device, dtype=torch.bfloat16))
        else:
            self.g_A = self.g_B = self.u_A = self.u_B = self.d_A = self.d_B = None

    def _hc_mix(self, R, nw, dw, uw, iw):
        B, T, _ = R.shape
        Rn = rmsnorm_1p(R, nw, self.eps, group=self.H)
        z = F.linear(Rn, dw)
        m = F.silu(z.float() / self.hc).to(Rn.dtype)
        u = torch.sigmoid(F.linear(m, uw).float())
        x = (u.reshape(B, T, self.hc, self.H) * Rn.float().reshape(B, T, self.hc, self.H)).mean(dim=2)
        inj = 2.0 * torch.sigmoid(F.linear(Rn, iw).float() / self.hc)
        return x.to(torch.bfloat16), inj

    def _inject(self, R, y, inj):
        B, T, _ = R.shape
        out = R.float().reshape(B, T, self.hc, self.H) + y.float().unsqueeze(2) * inj.unsqueeze(-1)
        return out.reshape(B, T, self.hc * self.H).to(torch.bfloat16)

    def _ple(self, R, ple_emb):
        B, T, _ = R.shape
        key = rmsnorm_1p(F.linear(ple_emb, self.ple_key_proj), self.ple_norm_key, self.eps, group=self.H)
        value = F.linear(ple_emb, self.ple_value_proj).float()
        query = rmsnorm_1p(R, self.ple_norm_query, self.eps, group=self.H)
        gate = (key.float().reshape(B, T, self.hc, self.H) * query.float().reshape(B, T, self.hc, self.H)).sum(-1) / math.sqrt(self.H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate).unsqueeze(-1) * value.unsqueeze(2)).reshape(B, T, self.hc * self.H)
        normed = rmsnorm_1p(gated.to(torch.bfloat16), self.ple_norm_conv, self.eps, group=self.H)
        taps = self.ple_conv1d.shape[-1]
        dil = int(self.c.get("ngram_size", 3))
        x_pad = F.pad(normed.float().transpose(1, 2), ((taps - 1) * dil, 0))
        conv = F.conv1d(x_pad, self.ple_conv1d.float(), groups=self.hc * self.H, dilation=dil).transpose(1, 2)
        return (gated + F.silu(conv)).to(torch.bfloat16)

    def _gdn(self, x):
        B, T, _ = x.shape
        nk, dk = int(self.c["linear_num_key_heads"]), int(self.c["linear_key_head_dim"])
        nv, dv = int(self.c["linear_num_value_heads"]), int(self.c["linear_value_head_dim"])
        qkv_w = self.gdn_qkv
        z_w = self.gdn_z
        out_w = self.gdn_out
        if self.dense_ste_map:
            f_qkvz = self.dense_ste_map.get(f"{self.layer_idx}:gdn_qkvz", "q8")
            if f_qkvz != "q8":
                qkvz_q = _apply_dense_fmt_ste(torch.cat([qkv_w, z_w], dim=0), f_qkvz)
                qkv_w, z_w = qkvz_q[: qkv_w.shape[0]], qkvz_q[qkv_w.shape[0] :]
            f_out = self.dense_ste_map.get(f"{self.layer_idx}:gdn_out", "q8")
            if f_out != "q8":
                out_w = _apply_dense_fmt_ste(out_w, f_out)
        elif self.dense_rht16_ste:
            if self.layer_idx not in _GAMEASSET_Q8_GDN_QKVZ:
                # Combined QKVZ parent (matches converter fusion!)
                qkvz_q = rht16_w4_ste(torch.cat([qkv_w, z_w], dim=0))
                qkv_w, z_w = qkvz_q[: qkv_w.shape[0]], qkvz_q[qkv_w.shape[0] :]
            if self.layer_idx not in _GAMEASSET_Q8_GDN_OUT:
                out_w = w4_ste(out_w) if self.layer_idx in _GAMEASSET_PLAIN_GDN_OUT else rht16_w4_ste(out_w)
        qkv = F.linear(x, qkv_w)
        z = F.linear(x, z_w)
        b = F.linear(x, self.gdn_b).float()
        a = F.linear(x, self.gdn_a).float()
        taps = self.gdn_conv.shape[-1]
        mixed = F.silu(F.conv1d(F.pad(qkv.float().transpose(1, 2), (taps - 1, 0)), self.gdn_conv.float(), groups=qkv.shape[-1]).transpose(1, 2))
        q, k, v = mixed.split([nk * dk, nk * dk, nv * dv], dim=-1)
        q = q.reshape(B, T, nk, dk).repeat_interleave(nv // nk, dim=2)
        k = k.reshape(B, T, nk, dk).repeat_interleave(nv // nk, dim=2)
        v = v.reshape(B, T, nv, dv)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        out = chunked_gated_deltanet(q, k, v, -self.gdn_A_log.exp() * F.softplus(a + self.gdn_dt_bias), torch.sigmoid(b), chunk_size=64)
        on = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        gate_fn = torch.sigmoid if (self.c.get("output_gate_type") or self.c["hidden_act"]) == "sigmoid" else F.silu
        on = (self.gdn_norm.float() * on * gate_fn(z.float().reshape(B, T, nv, dv))).reshape(B, T, nv * dv).to(torch.bfloat16)
        return F.linear(on, out_w).to(torch.bfloat16)

    def _qsa(self, x, positions):
        B, T, _ = x.shape
        nh, nkv, d = int(self.c["num_attention_heads"]), int(self.c["num_key_value_heads"]), int(self.c["head_dim"])
        qw, kw, vw, ow = self.qsa_q, self.qsa_k, self.qsa_v, self.qsa_o
        f_qsa = self.dense_ste_map.get(f"{self.layer_idx}:qsa", self.qsa_ste_fmt)
        if f_qsa and f_qsa != "q8":
            qkv_cat = _apply_dense_fmt_ste(torch.cat([qw, kw, vw], dim=0), f_qsa)
            n_q, n_k = qw.shape[0], kw.shape[0]
            qw, kw, vw = qkv_cat[:n_q], qkv_cat[n_q : n_q + n_k], qkv_cat[n_q + n_k :]
            ow = _apply_dense_fmt_ste(ow, f_qsa)
        qg = F.linear(x, qw).reshape(B, T, nh, 2 * d)
        q, gate = qg[..., :d], qg[..., d:].reshape(B, T, nh * d)
        k = F.linear(x, kw).reshape(B, T, nkv, d)
        v = F.linear(x, vw).reshape(B, T, nkv, d)
        q = apply_partial_rope(rmsnorm_1p(q, self.qsa_q_norm, self.eps), positions, self.theta, self.rotary)
        k = apply_partial_rope(rmsnorm_1p(k, self.qsa_k_norm, self.eps), positions, self.theta, self.rotary)
        rep = nh // nkv
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.repeat_interleave(rep, dim=2).transpose(1, 2),
            v.repeat_interleave(rep, dim=2).transpose(1, 2), is_causal=True
        )
        o = (attn_out.transpose(1, 2).reshape(B, T, nh * d).float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        return F.linear(o, ow).to(torch.bfloat16)

    def _moe(self, x):
        B, T, H = x.shape
        xf = x.reshape(B * T, H)
        r_logits = F.linear(xf.float(), self.router.float())
        probs = F.softmax(r_logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1, sorted=True)
        top_w = top_vals / top_vals.sum(dim=-1, keepdim=True)

        # Shared expert (with exact dense STE when --dense-ste-map or --dense-rht16-ste is active!)
        sg_w, su_w, sd_w = self.shared_gate, self.shared_up, self.shared_down
        if self.dense_ste_map:
            f_sh = self.dense_ste_map.get(f"{self.layer_idx}:shared_mlp", "q8")
            if f_sh != "q8":
                sgu_q = _apply_dense_fmt_ste(torch.cat([sg_w, su_w], dim=0), f_sh)
                sg_w, su_w = sgu_q[: sg_w.shape[0]], sgu_q[sg_w.shape[0] :]
                sd_w = _apply_dense_fmt_ste(sd_w, f_sh)
        elif self.dense_rht16_ste and self.layer_idx not in _GAMEASSET_Q8_SHARED:
            sgu_q = rht16_w4_ste(torch.cat([sg_w, su_w], dim=0))
            sg_w, su_w = sgu_q[: sg_w.shape[0]], sgu_q[sg_w.shape[0] :]
            sd_w = rht16_w4_ste(sd_w)
        sg = F.linear(xf, sg_w)
        su = F.linear(xf, su_w)
        sh = (F.silu(sg.float()) * su.float()).to(torch.bfloat16)
        shared_out = F.linear(sh, sd_w).float() * torch.sigmoid(F.linear(xf, self.shared_gate_score).float())

        # Routed experts (dequantized on-the-fly from packed 4-bit + trainable rank-r delta with W4A4 STE!)
        N = B * T
        routed_out = torch.zeros((N, H), dtype=torch.float32, device=x.device)
        flat_e = top_idx.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).repeat_interleave(self.top_k)
        flat_w = top_w.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]
        unique_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)

        # Batched dequant + folded LoRA + Triton-fused W4 STE across ALL E experts in 1 call!
        wg_all = dequantize_nvfp4(self.g_codes, self.g_scales, self.g_ws2, dtype=torch.bfloat16)
        wu_all = dequantize_nvfp4(self.u_codes, self.u_scales, self.u_ws2, dtype=torch.bfloat16)
        wd_all = dequantize_nvfp4(self.d_codes, self.d_scales, self.d_ws2, dtype=torch.bfloat16)
        if self.g_A is not None:
            wg_all = w4_ste(wg_all + torch.bmm(self.g_B, self.g_A), self.g_ws2)
            wu_all = w4_ste(wu_all + torch.bmm(self.u_B, self.u_A), self.u_ws2)
            wd_all = w4_ste(wd_all + torch.bmm(self.d_B, self.d_A), self.d_ws2)
        # Gather & A4-STE ALL routed token activations in 2 fused Triton launches instead of 512!
        x_sorted = xf[sorted_tok]
        if self.a4_experts:
            xg_sorted = a4_ste(x_sorted, self.g_inp[sorted_e])
            xu_sorted = a4_ste(x_sorted, self.u_inp[sorted_e])
        else:
            xg_sorted = xu_sorted = x_sorted

        counts_e = torch.bincount(sorted_e, minlength=self.E)
        max_c = int(counts_e.max().item()) if sorted_e.numel() > 0 else 0
        if 0 < max_c <= 2048:
            # Bit-exact padded batched GEMM (3 cuBLAS bmm calls instead of 768 Python loop dispatches -> ~10x faster on B300!)
            starts = counts_e.cumsum(0) - counts_e
            pos_in_e = torch.arange(sorted_e.numel(), device=x.device) - starts[sorted_e]
            slot = sorted_e * max_c + pos_in_e
            xp_g = torch.zeros((self.E * max_c, H), dtype=xg_sorted.dtype, device=x.device).index_copy(0, slot, xg_sorted).view(self.E, max_c, H)
            xp_u = xp_g if (not self.a4_experts) else torch.zeros((self.E * max_c, H), dtype=xu_sorted.dtype, device=x.device).index_copy(0, slot, xu_sorted).view(self.E, max_c, H)
            g_b = torch.bmm(xp_g, wg_all.transpose(1, 2))
            u_b = torch.bmm(xp_u, wu_all.transpose(1, 2))
            i_dim = g_b.shape[-1]
            h_all = (F.silu(g_b.float()) * u_b.float()).to(torch.bfloat16).reshape(self.E * max_c, i_dim).index_select(0, slot)
            hd_all = a4_ste(h_all, self.d_inp[sorted_e]) if self.a4_experts else h_all
            xp_d = torch.zeros((self.E * max_c, i_dim), dtype=hd_all.dtype, device=x.device).index_copy(0, slot, hd_all).view(self.E, max_c, i_dim)
            y_all = torch.bmm(xp_d, wd_all.transpose(1, 2)).reshape(self.E * max_c, H).index_select(0, slot).float() * sorted_w.unsqueeze(-1)
        else:
            wg_l = wg_all.unbind(0)
            wu_l = wu_all.unbind(0)
            wd_l = wd_all.unbind(0)
            e_list = unique_e.tolist()
            c_list = counts.tolist()
            h_mid_list = []
            offset = 0
            for e, cnt in zip(e_list, c_list):
                xg = xg_sorted[offset : offset + cnt]
                xu = xu_sorted[offset : offset + cnt]
                offset += cnt
                h_mid_list.append((F.silu(F.linear(xg, wg_l[e]).float()) * F.linear(xu, wu_l[e]).float()).to(torch.bfloat16))

            h_all = torch.cat(h_mid_list, dim=0)
            hd_all = a4_ste(h_all, self.d_inp[sorted_e]) if self.a4_experts else h_all

            y_list = []
            offset = 0
            for e, cnt in zip(e_list, c_list):
                hd = hd_all[offset : offset + cnt]
                offset += cnt
                y_list.append(F.linear(hd, wd_l[e]).float())
            y_all = torch.cat(y_list, dim=0) * sorted_w.unsqueeze(-1)
        # Deterministic gather-reduce (avoids CUDA atomicAdd non-determinism in index_add_!)
        y_unsorted = torch.empty_like(y_all)
        y_unsorted[order] = y_all
        routed_out = y_unsorted.reshape(N, self.top_k, H).sum(dim=1)

        # Routing temporal locality auxiliary loss (encourages adjacent tokens to reuse expert sets!)
        probs_bt = probs.reshape(B, T, self.E)
        # Cosine / symmetric JS smoothness between p_t and p_{t-1}
        loc_loss = ((probs_bt[:, 1:] - probs_bt[:, :-1]).square().sum(dim=-1)).mean()
        return (routed_out + shared_out).reshape(B, T, H).to(torch.bfloat16), loc_loss

    def forward(self, R: torch.Tensor, positions: torch.Tensor, ple_emb: torch.Tensor | None = None):
        if self.has_ple and ple_emb is not None:
            R = (R.float() + self._ple(R, ple_emb).float()).to(torch.bfloat16)
        xa, inj_a = self._hc_mix(R, self.ahc_norm, self.ahc_down, self.ahc_up, self.ahc_inject)
        ya = self._gdn(xa) if self.layer_type == "linear" else self._qsa(xa, positions)
        R = self._inject(R, ya, inj_a)
        xm, inj_m = self._hc_mix(R, self.mhc_norm, self.mhc_down, self.mhc_up, self.mhc_inject)
        ym, loc_loss = self._moe(xm)
        R = self._inject(R, ym, inj_m)
        return R, loc_loss

    @torch.no_grad()
    def export_folded_shard(self, prefix: str) -> dict[str, torch.Tensor]:
        """Fold trained rank-r deltas back into exact ModelOpt NVFP4 weights (ZERO runtime overhead!)."""
        p = f"{prefix}layers.{self.layer_idx}."
        out: dict[str, torch.Tensor] = {}
        if self.has_ple:
            out[p + "ple.key_proj.weight"] = self.ple_key_proj.detach().cpu().to(torch.bfloat16)
            out[p + "ple.value_proj.weight"] = self.ple_value_proj.detach().cpu().to(torch.bfloat16)
            out[p + "ple.norm_key.weight"] = self.ple_norm_key.detach().cpu().to(torch.bfloat16)
            out[p + "ple.norm_query.weight"] = self.ple_norm_query.detach().cpu().to(torch.bfloat16)
            out[p + "ple.norm_conv.weight"] = self.ple_norm_conv.detach().cpu().to(torch.bfloat16)
            out[p + "ple.conv1d.weight"] = self.ple_conv1d.detach().cpu().to(torch.bfloat16)

        out[p + "attn_hyper_connection.hc_norm.weight"] = self.ahc_norm.detach().cpu().to(torch.bfloat16)
        out[p + "attn_hyper_connection.input_mix_weight_down.weight"] = self.ahc_down.detach().cpu().to(torch.bfloat16)
        out[p + "attn_hyper_connection.input_mix_weight_up.weight"] = self.ahc_up.detach().cpu().to(torch.bfloat16)
        out[p + "attn_hyper_connection.block_inject_weight.weight"] = self.ahc_inject.detach().cpu().to(torch.bfloat16)

        if self.layer_type == "linear":
            out[p + "linear_attn.in_proj_qkv.weight"] = self.gdn_qkv.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.in_proj_z.weight"] = self.gdn_z.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.in_proj_b.weight"] = self.gdn_b.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.in_proj_a.weight"] = self.gdn_a.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.conv1d.weight"] = self.gdn_conv.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.A_log"] = self.gdn_A_log.detach().cpu().to(torch.float32)
            out[p + "linear_attn.dt_bias"] = self.gdn_dt_bias.detach().cpu().to(torch.float32)
            out[p + "linear_attn.norm.weight"] = self.gdn_norm.detach().cpu().to(torch.bfloat16)
            out[p + "linear_attn.out_proj.weight"] = self.gdn_out.detach().cpu().to(torch.bfloat16)
        else:
            out[p + "self_attn.q_proj.weight"] = self.qsa_q.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.k_proj.weight"] = self.qsa_k.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.v_proj.weight"] = self.qsa_v.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.o_proj.weight"] = self.qsa_o.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.q_norm.weight"] = self.qsa_q_norm.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.k_norm.weight"] = self.qsa_k_norm.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.indexer.index_qk_proj.weight"] = self.qsa_idx_qk.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.indexer.q_layernorm.weight"] = self.qsa_idx_qn.detach().cpu().to(torch.bfloat16)
            out[p + "self_attn.indexer.k_layernorm.weight"] = self.qsa_idx_kn.detach().cpu().to(torch.bfloat16)

        out[p + "mlp_hyper_connection.hc_norm.weight"] = self.mhc_norm.detach().cpu().to(torch.bfloat16)
        out[p + "mlp_hyper_connection.input_mix_weight_down.weight"] = self.mhc_down.detach().cpu().to(torch.bfloat16)
        out[p + "mlp_hyper_connection.input_mix_weight_up.weight"] = self.mhc_up.detach().cpu().to(torch.bfloat16)
        out[p + "mlp_hyper_connection.block_inject_weight.weight"] = self.mhc_inject.detach().cpu().to(torch.bfloat16)

        out[p + "mlp.gate.weight"] = self.router.detach().cpu().to(torch.bfloat16)
        out[p + "mlp.shared_expert_gate.weight"] = self.shared_gate_score.detach().cpu().to(torch.bfloat16)
        out[p + "mlp.shared_expert.gate_proj.weight"] = self.shared_gate.detach().cpu().to(torch.bfloat16)
        out[p + "mlp.shared_expert.up_proj.weight"] = self.shared_up.detach().cpu().to(torch.bfloat16)
        out[p + "mlp.shared_expert.down_proj.weight"] = self.shared_down.detach().cpu().to(torch.bfloat16)

        ep = f"{p}mlp.experts."
        for e in range(self.E):
            for role, codes, scales, ws2, inp, A, B in (
                ("gate_proj", self.g_codes[e], self.g_scales[e], self.g_ws2[e], self.g_inp[e],
                 None if self.g_A is None else self.g_A[e], None if self.g_B is None else self.g_B[e]),
                ("up_proj", self.u_codes[e], self.u_scales[e], self.u_ws2[e], self.u_inp[e],
                 None if self.u_A is None else self.u_A[e], None if self.u_B is None else self.u_B[e]),
                ("down_proj", self.d_codes[e], self.d_scales[e], self.d_ws2[e], self.d_inp[e],
                 None if self.d_A is None else self.d_A[e], None if self.d_B is None else self.d_B[e]),
            ):
                leaf = f"{ep}{e}.{role}."
                if A is not None and B is not None and float(B.abs().max().item()) > 0.0:
                    w_full = dequantize_nvfp4(codes, scales, ws2, dtype=torch.float32) + (B.float() @ A.float())
                    nv, _, _ = quantize_nvfp4_optimal(w_full, target_grid=(6.0, 5.4, 4.8))
                    out[leaf + "weight"] = nv.codes.cpu().contiguous()
                    out[leaf + "weight_scale"] = nv.scales.view(torch.float8_e4m3fn).cpu().contiguous()
                    out[leaf + "weight_scale_2"] = nv.weight_scale_2.reshape(()).cpu().to(torch.float32)
                else:
                    out[leaf + "weight"] = codes.cpu().contiguous()
                    out[leaf + "weight_scale"] = scales.view(torch.float8_e4m3fn).cpu().contiguous()
                    out[leaf + "weight_scale_2"] = ws2.reshape(()).cpu().to(torch.float32)
                out[leaf + "input_scale"] = inp.reshape(()).cpu().to(torch.float32)
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", type=Path, required=True, help="Stage-2/3A ModelOpt NVFP4 dir (updated in-place or copied to --out-dir)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--teacher-cache", type=Path, required=True, help="teacher_top64.pt from Stage 1+2")
    ap.add_argument("--steps", type=int, default=300, help="End-to-end Forward-KL QAT optimizer steps")
    ap.add_argument("--batch-seqs", type=int, default=4, help="Sequences per microbatch (shares 1 expert dequant/bmm across B seqs!)")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--reverse-kl-weight", type=float, default=0.10, help="Fraction of Reverse-KL in skewed KL: (1-w)*FwdKL + w*RevKL (sharpens greedy STEM argmax)")
    ap.add_argument("--route-loc-weight", type=float, default=0.0, help="Gentle routing locality regularization (0.0=pure max quality)")
    ap.add_argument("--no-a4", action="store_true", help="Disable W4A4 activation STE")
    ap.add_argument("--dense-rht16-ste", action="store_true", help="Apply exact RHT16-NVFP4 STE to non-spike dense GDN/shared projections matching qwen4_35b_a3b_gameasset_qat")
    ap.add_argument("--dense-ste-json", type=Path, default=None, help="Optional Stage-1 sensitivity JSON + --dense-ste-tier key for exact mixed RHT16/MXFP6/Q8 STE")
    ap.add_argument("--dense-ste-tier", type=str, default="plus_400MB", help="Pareto tier key inside --dense-ste-json")
    ap.add_argument("--eval-every", type=int, default=25)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    reader = ShardedSafetensorsReader(args.init_dir)
    tc = reader.text_config
    H = int(tc["hidden_size"])
    hc = int(tc.get("hc_count", 4))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    n_layers = int(tc["num_hidden_layers"])

    cache = torch.load(args.teacher_cache, map_location="cpu")
    input_ids = cache["input_ids"].to(torch.long)     # [N, T]
    seq_domains = list(cache.get("domains") or ["general"] * len(input_ids))
    t_idx = cache["top64_idx"]                         # [N, T, K] int32
    t_logp = cache["top64_logp"]                       # [N, T, K] fp16
    N_seqs, T = input_ids.shape
    positions = torch.arange(T, device=device, dtype=torch.long)
    print(f"[stage3b] Loaded teacher cache: {N_seqs} seqs x {T} tok (top-{t_idx.shape[-1]}) | BF16 calib PPL={cache.get('bf16_calib_ppl', 0):.4f} | rev_kl_w={args.reverse_kl_weight}", flush=True)

    dense_ste_map: dict[str, str] | None = None
    if args.dense_ste_json is not None and args.dense_ste_json.is_file():
        sdata = json.loads(args.dense_ste_json.read_text())
        if "pareto" in sdata and args.dense_ste_tier in sdata["pareto"]:
            dense_ste_map = dict(sdata["pareto"][args.dense_ste_tier]["assignments"])
        elif "assignments" in sdata:
            dense_ste_map = dict(sdata["assignments"])
        else:
            dense_ste_map = dict(sdata)
        print(f"[stage3b] Loaded custom dense STE map ({len(dense_ste_map)} entries, tier={args.dense_ste_tier})", flush=True)

    # Pre-lookup PLE embeddings for all teacher sequences once
    ngram = MmapNgramVolume(args.ngram_volume, tc)
    ple_all = ngram.lookup(input_ids, ple_index=0, device="cpu")
    ngram.close()

    # Load full 40-layer packed NVFP4 + QA-LoRA model onto GPU (~22 GiB weights!)
    print(f"[stage3b] Loading 40 packed-NVFP4 layers (E={tc['num_experts']}, rank={args.lora_rank}, a4={not args.no_a4})...")
    embed_w = reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
    lm_head = nn.Parameter(reader.get("lm_head.weight", device=device, dtype=torch.bfloat16), requires_grad=False)
    fmix_norm = nn.Parameter(reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16), requires_grad=False)
    fmix_down = nn.Parameter(reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16), requires_grad=True)
    fmix_up = nn.Parameter(reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16), requires_grad=True)

    layers = nn.ModuleList([
        PackedNvfp4ExpertLayerQAT(l, tc, reader, device=device, lora_rank=args.lora_rank,
                                  a4_experts=(not args.no_a4), dense_rht16_ste=args.dense_rht16_ste,
                                  dense_ste_map=dense_ste_map)
        for l in range(n_layers)
    ])
    alloc_gb = torch.cuda.memory_allocated() / 1e9
    print(f"[stage3b] Model loaded! GPU memory allocated: {alloc_gb:.2f} GiB")

    # Separate parameter groups: LoRA expert deltas, routers, dense trunk
    lora_params, router_params, dense_params = [], [], [fmix_down, fmix_up]
    for lay in layers:
        for name, p in lay.named_parameters():
            if not p.requires_grad:
                continue
            if name in ("g_A", "g_B", "u_A", "u_B", "d_A", "d_B"):
                lora_params.append(p)
            elif name == "router":
                router_params.append(p)
            else:
                dense_params.append(p)

    n_train = sum(p.numel() for p in lora_params + router_params + dense_params)
    print(f"[stage3b] Trainable params: {n_train/1e6:.1f}M (lora={sum(p.numel() for p in lora_params)/1e6:.1f}M, router={sum(p.numel() for p in router_params)/1e6:.1f}M, dense={sum(p.numel() for p in dense_params)/1e6:.1f}M)")

    # Use memory-efficient fused AdamW (only include non-empty param groups so --lora-rank 0 works cleanly!)
    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lr})
    if router_params:
        param_groups.append({"params": router_params, "lr": args.lr * (0.5 if lora_params else 0.5)})
    if dense_params:
        param_groups.append({"params": dense_params, "lr": args.lr * (0.2 if lora_params else 1.0)})
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=True,
    )
    def _lr_lambda(step_idx: int) -> float:
        if args.warmup_steps > 0 and step_idx < args.warmup_steps:
            return max(0.05, float(step_idx + 1) / float(args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Split last min(24, N_seqs // 12) seqs as held-out multi-domain validation for exact Forward-KL tracking!
    n_val = min(24, max(6, N_seqs // 12))
    n_train_seqs = N_seqs - n_val

    def forward_kl_batch(seq_idxs: list[int], need_grad: bool) -> tuple[torch.Tensor, float, float, float]:
        B = len(seq_idxs)
        idx_t = torch.tensor(seq_idxs, dtype=torch.long)
        ids = input_ids[idx_t].to(device)                  # [B, T]
        ple = ple_all[idx_t].to(device)                    # [B, T, H]
        R = embed_w[ids].repeat(1, 1, hc)                  # [B, T, hc*H]
        loc_sum = torch.zeros((), device=device, dtype=torch.float32)

        for l, lay in enumerate(layers):
            pb = ple if lay.has_ple else None
            if need_grad:
                R, loc = checkpoint(lay, R, positions, pb, use_reentrant=False)
            else:
                R, loc = lay(R, positions, pb)
            loc_sum = loc_sum + loc

        # Final HC mix -> per-sequence chunked logits (keeps peak vocab VRAM ~1 GiB even for B=4!)
        Rn = rmsnorm_1p(R, fmix_norm, eps, group=H)
        m = F.silu(F.linear(Rn, fmix_down).float() / hc).to(Rn.dtype)
        u = torch.sigmoid(F.linear(m, fmix_up).float())
        xf = (u.reshape(B, T, hc, H) * Rn.float().reshape(B, T, hc, H)).mean(dim=2).to(torch.bfloat16)

        kl_acc = torch.zeros((), device=device, dtype=torch.float32)
        ce_acc = torch.zeros((), device=device, dtype=torch.float32)
        per_seq_fwd_kl: list[float] = []
        for bi, si in enumerate(seq_idxs):
            ti = t_idx[si].to(device=device, dtype=torch.long)       # [T, K]
            tlp = t_logp[si].to(device=device, dtype=torch.float32)  # [T, K]
            tp = tlp.exp()
            tp_norm = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            logits = F.linear(xf[bi], lm_head).float()               # [T, V]
            logp_s = F.log_softmax(logits, dim=-1)                   # [T, V]
            s_top = logp_s.gather(-1, ti)                            # [T, K]
            fwd_kl = (tp_norm * (tlp - s_top)).sum(dim=-1).mean()
            per_seq_fwd_kl.append(float(fwd_kl.item()))
            if args.reverse_kl_weight > 0.0 and need_grad:
                # Skewed Reverse KL on top-K support: sharpens greedy STEM/math argmax!
                sp = s_top.exp()
                sp_norm = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                rev_kl = (sp_norm * (s_top - tlp)).sum(dim=-1).mean()
                seq_kl = (1.0 - args.reverse_kl_weight) * fwd_kl + args.reverse_kl_weight * rev_kl
            else:
                seq_kl = fwd_kl
            kl_acc = kl_acc + seq_kl / B
            ce_acc = ce_acc + F.nll_loss(logp_s[:-1], ids[bi, 1:]) / B

        loc_mean = loc_sum / n_layers
        loss = kl_acc + args.ce_weight * ce_acc + args.route_loc_weight * loc_mean
        return loss, float(sum(per_seq_fwd_kl) / len(per_seq_fwd_kl)), float(ce_acc.item()), float(loc_mean.item()), per_seq_fwd_kl

    @torch.no_grad()
    def eval_val(tag: str) -> tuple[float, float]:
        val_idxs = list(range(n_train_seqs, N_seqs))
        kls, ces = [], []
        dom_kls: dict[str, list[float]] = {}
        for s0 in range(0, len(val_idxs), args.batch_seqs):
            chunk = val_idxs[s0 : s0 + args.batch_seqs]
            _, kl_v, ce_v, _, per_seq = forward_kl_batch(chunk, need_grad=False)
            kls.append(kl_v * len(chunk))
            ces.append(ce_v * len(chunk))
            for si, kv in zip(chunk, per_seq):
                dom_kls.setdefault(seq_domains[si], []).append(kv)
        m_kl = sum(kls) / len(val_idxs)
        m_ppl = math.exp(sum(ces) / len(val_idxs))
        dom_str = " ".join(f"{d[:4]}={sum(v)/len(v):.4f}" for d, v in sorted(dom_kls.items()))
        print(f"[stage3b][VAL {tag}] held-out Forward-KL = {m_kl:.5f} nats | val PPL = {m_ppl:.4f} | {dom_str}", flush=True)
        return m_kl, m_ppl

    init_kl, init_ppl = eval_val("before_e2e_qat")
    best_val_kl = init_kl
    best_step = 0
    # Snapshot trainable params on CPU (~4 GiB) whenever held-out KL hits a new best!
    all_trainable = lora_params + router_params + dense_params
    best_state_cpu = [p.detach().cpu().clone() for p in all_trainable]

    for step in range(1, args.steps + 1):
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_kl, step_ce, step_loc = 0.0, 0.0, 0.0
        for g in range(args.grad_accum):
            sis = torch.randint(0, n_train_seqs, (args.batch_seqs,)).tolist()
            loss, kl_v, ce_v, loc_v, _ = forward_kl_batch(sis, need_grad=True)
            (loss / args.grad_accum).backward()
            step_kl += kl_v / args.grad_accum
            step_ce += ce_v / args.grad_accum
            step_loc += loc_v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            dt_s = time.time() - t_step
            tok_s = (args.grad_accum * args.batch_seqs * T) / max(dt_s, 1e-6)
            print(
                f"[stage3b] step {step:3d}/{args.steps} | KL={step_kl:.5f} CE={step_ce:.4f} loc={step_loc:.5f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {tok_s:.0f} tok/s ({dt_s:.1f}s/step)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            v_kl, v_ppl = eval_val(f"step_{step}")
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_step = step
                best_state_cpu = [p.detach().cpu().clone() for p in all_trainable]
                print(f"[stage3b] NEW BEST held-out KL = {best_val_kl:.5f} at step {best_step}!", flush=True)

    # Restore strictly best held-out KL checkpoint before folding into NVFP4!
    print(f"[stage3b] Restoring best held-out KL checkpoint (step {best_step}, KL={best_val_kl:.5f})...")
    with torch.no_grad():
        for p, s_cpu in zip(all_trainable, best_state_cpu):
            p.data.copy_(s_cpu.to(device))
    del best_state_cpu
    final_kl, final_ppl = eval_val("final_restored_best")

    # Export folded ModelOpt NVFP4 checkpoint cleanly!
    print(f"[stage3b] Exporting folded ModelOpt NVFP4 checkpoint to {args.out_dir}...")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy metadata & non-layer files from init_dir first
    for p_item in args.init_dir.iterdir():
        dst = args.out_dir / p_item.name
        if p_item.name.startswith("model-layer-") and p_item.name.endswith(".safetensors"):
            continue
        if p_item.is_symlink():
            if not dst.exists():
                dst.symlink_to(p_item.resolve())
        elif p_item.is_dir():
            import shutil
            shutil.copytree(p_item, dst, dirs_exist_ok=True)
        elif p_item.name != "model-nonlayer.safetensors":
            import shutil
            shutil.copy2(p_item, dst)

    # Update final_mixer inside model-nonlayer.safetensors
    from safetensors.torch import load_file
    nonlayer = load_file(str(args.init_dir / "model-nonlayer.safetensors"))
    nonlayer[reader.prefix + "hyper_connection_mixer.input_mix_weight_down.weight"] = fmix_down.detach().cpu().to(torch.bfloat16)
    nonlayer[reader.prefix + "hyper_connection_mixer.input_mix_weight_up.weight"] = fmix_up.detach().cpu().to(torch.bfloat16)
    save_file(nonlayer, str(args.out_dir / "model-nonlayer.safetensors"))

    for l, lay in enumerate(layers):
        shard_name = f"model-layer-{l:02d}.safetensors"
        sd = lay.export_folded_shard(reader.prefix)
        save_file(sd, str(args.out_dir / shard_name))
        if (l + 1) % 10 == 0 or l == n_layers - 1:
            print(f"[stage3b] folded & saved layer {l:02d}/{n_layers-1}", flush=True)

    (args.out_dir / "stage3b_e2e_qat_summary.json").write_text(json.dumps({
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "lora_rank": args.lora_rank,
        "route_loc_weight": args.route_loc_weight,
        "val_kl_before": round(init_kl, 6),
        "val_kl_after": round(final_kl, 6),
        "val_ppl_before": round(init_ppl, 4),
        "val_ppl_after": round(final_ppl, 4),
        "total_minutes": round((time.time() - t0) / 60.0, 2),
    }, indent=2))
    print(f"[stage3b] COMPLETE in {(time.time()-t0)/60:.1f} min! KL {init_kl:.5f} -> {final_kl:.5f}, PPL {init_ppl:.4f} -> {final_ppl:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
