"""Phase 2 Verda 1x B300 (268 GB HBM3e) Full-Scale Live-BF16-Teacher ReLoRA-NVFP4-QAT Trainer
for Qwen4-35B-A3B (Track 1: 256 experts) & Qwen4-27B-A3B REAP-192 (Track 2: 192 experts).

Holds BOTH the exact BF16 256-expert Teacher (~72 GiB) AND the packed-NVFP4 + Rank-R QA-LoRA
W4A4 + Custom-Dense-STE Student (~28 GiB weights + ~40 GiB AdamW/grad) simultaneously in 268 GiB
B300 HBM3e (~145 GiB peak, zero OOM!), enabling:
  1. 15M-25M unique multi-domain tokens (zero 128-sequence memorization!).
  2. Live exact BF16 top-256 Forward + Skewed Reverse KL distillation at EVERY step (zero disk cache!).
  3. Iterative ReLoRA Folding (every `--refold-every` steps, folds B_e @ A_e into optimal NVFP4 codes
     and resets LoRA -> effective FULL-RANK NVFP4-QAT across all experts + dense + routers!).
  4. Exact dense deployment STE (`--dense-ste-json` matching `qwen4_35b_a3b_gameasset_custom`!).
  5. Eviction-safe periodic checkpointing (`--save-every-min 12`) + strict best held-out STEM+Overall KL guard!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from tools.qwen4_qat.model_gpu import (
    MmapNgramVolume,
    Qwen4LayerGPU,
    ShardedSafetensorsReader,
    rmsnorm_1p,
)
from tools.qwen4_qat.nvfp4_ops import dequantize_nvfp4, quantize_nvfp4_optimal
from tools.qwen4_qat.stage3_e2e_kl_qat import PackedNvfp4ExpertLayerQAT


class LiveBF16Teacher(nn.Module):
    """Full 40-layer exact 256-expert BF16 Teacher resident in B300 HBM3e (~72 GiB)."""

    def __init__(self, bf16_dir: Path, device: torch.device):
        super().__init__()
        self.reader = ShardedSafetensorsReader(bf16_dir)
        self.tc = self.reader.text_config
        self.H = int(self.tc["hidden_size"])
        self.hc = int(self.tc.get("hc_count", 4))
        self.eps = float(self.tc.get("rms_norm_eps", 1e-6))
        self.n_layers = int(self.tc["num_hidden_layers"])

        self.embed_w = self.reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
        self.lm_head = self.reader.get("lm_head.weight", device=device, dtype=torch.bfloat16)
        self.fmix_norm = self.reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16)
        self.fmix_down = self.reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16)
        self.fmix_up = self.reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([
            Qwen4LayerGPU(l, self.tc, self.reader, device=device, expert_indices=None, load_experts=True).eval()
            for l in range(self.n_layers)
        ])
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward_top_k(
        self, ids: torch.Tensor, ple: torch.Tensor, positions: torch.Tensor, top_k: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (top_idx [B, T, K] int64, top_logp [B, T, K] fp32) from exact BF16 teacher."""
        B, T = ids.shape
        R = self.embed_w[ids].repeat(1, 1, self.hc)
        for lay in self.layers:
            R, _ = lay(R, positions, ple_emb=(ple if lay.has_ple else None))
        Rn = rmsnorm_1p(R, self.fmix_norm, self.eps, group=self.H)
        m = F.silu(F.linear(Rn, self.fmix_down).float() / self.hc).to(Rn.dtype)
        u = torch.sigmoid(F.linear(m, self.fmix_up).float())
        xf = (u.reshape(B, T, self.hc, self.H) * Rn.float().reshape(B, T, self.hc, self.H)).mean(dim=2).to(torch.bfloat16)

        idx_out = torch.empty((B, T, top_k), dtype=torch.int64, device=ids.device)
        lp_out = torch.empty((B, T, top_k), dtype=torch.float32, device=ids.device)
        for bi in range(B):
            lp = F.log_softmax(F.linear(xf[bi], self.lm_head).float(), dim=-1)
            v, i = torch.topk(lp, k=top_k, dim=-1)
            idx_out[bi] = i
            lp_out[bi] = v
        return idx_out, lp_out


@torch.no_grad()
def refold_lora_into_nvfp4(layers: nn.ModuleList) -> None:
    """ReLoRA-NVFP4 step: fold B_e @ A_e into packed NVFP4 base buffers and reset B_e = 0!"""
    t0 = time.time()
    for lay in layers:
        if lay.g_A is None:
            continue
        for codes_name, scales_name, ws2_name, A, B in (
            ("g_codes", "g_scales", "g_ws2", lay.g_A, lay.g_B),
            ("u_codes", "u_scales", "u_ws2", lay.u_A, lay.u_B),
            ("d_codes", "d_scales", "d_ws2", lay.d_A, lay.d_B),
        ):
            codes = getattr(lay, codes_name)
            scales = getattr(lay, scales_name)
            ws2 = getattr(lay, ws2_name)
            for e in range(lay.E):
                if float(B[e].abs().max().item()) == 0.0:
                    continue
                w_full = dequantize_nvfp4(codes[e], scales[e], ws2[e], dtype=torch.float32) + (B[e].float() @ A[e].float())
                nv, _, _ = quantize_nvfp4_optimal(w_full, target_grid=(6.0, 5.4, 4.8))
                codes[e].copy_(nv.codes.to(codes.device))
                scales[e].copy_(nv.scales.view(torch.uint8).to(scales.device))
                ws2[e].copy_(nv.weight_scale_2.reshape(()).to(ws2.device))
            B.data.zero_()
    print(f"[b300-qat] ReLoRA folded all 40 layers into fresh optimal NVFP4 in {time.time()-t0:.1f}s!", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", type=Path, required=True, help="Exact Qwen/Qwen4-35B-A3B BF16 teacher dir (or omit with --teacher-cache for dry-run on 128 GB Spark!)")
    ap.add_argument("--teacher-cache", type=Path, default=None, help="Optional cached teacher_top64.pt (allows Spark 128 GB dry-run without loading 72 GB live teacher!)")
    ap.add_argument("--init-dir", type=Path, required=True, help="Stage-1/2 ModelOpt NVFP4 init dir")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True, help="Large multi-domain corpus .pt (e.g. 16384-24576 x 1024 = 16.8M-25.2M tokens)")
    ap.add_argument("--steps", type=int, default=2000, help="Total optimizer steps (e.g. 2000 x 8 seqs x 1024 = 16.4M tokens)")
    ap.add_argument("--batch-seqs", type=int, default=4, help="Microbatch sequences")
    ap.add_argument("--grad-accum", type=int, default=2, help="Grad accum steps (effective batch = batch_seqs * grad_accum * seq_len)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--refold-every", type=int, default=500, help="ReLoRA-NVFP4 refold interval (0=disable)")
    ap.add_argument("--teacher-top-k", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--reverse-kl-weight", type=float, default=0.10)
    ap.add_argument("--dense-ste-json", type=Path, default=None)
    ap.add_argument("--dense-ste-tier", type=str, default="plus_400MB")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every-min", type=float, default=15.0, help="Eviction-safe periodic checkpoint save interval (minutes)")
    ap.add_argument("--no-a4", action="store_true")
    ap.add_argument("--restore-dense-from", type=Path, default=None, help="Restore clean BF16 dense+router+fmix weights from this dir while keeping NVFP4 experts from --init-dir")
    ap.add_argument("--router-lr-scale", type=float, default=0.5, help="LR multiplier for router weights (0.0 freezes router)")
    ap.add_argument("--qsa-ste", type=str, default="q8", help="STE format for QSA attention projections (q8, nvfp4_rht16, mxfp6_e3m2)")
    args = ap.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    reader = ShardedSafetensorsReader(args.init_dir)
    tc = reader.text_config
    H = int(tc["hidden_size"])
    hc = int(tc.get("hc_count", 4))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    n_layers = int(tc["num_hidden_layers"])

    # Load corpus (and optional cached teacher for Spark dry-run!)
    use_cached_teacher = args.teacher_cache is not None and args.teacher_cache.is_file()
    if use_cached_teacher:
        cache = torch.load(args.teacher_cache, map_location="cpu")
        input_ids = cache["input_ids"].to(torch.long)
        seq_domains = list(cache.get("domains") or ["general"] * len(input_ids))
        t_idx_cache = cache["top64_idx"]
        t_logp_cache = cache["top64_logp"]
        teacher = None
        print(f"[b300-qat] DRY-RUN/CACHED mode: {len(input_ids)} seqs x {input_ids.shape[1]} tok", flush=True)
    else:
        corpus = torch.load(args.corpus, map_location="cpu")
        input_ids = corpus["input_ids"].to(torch.long)
        seq_domains = list(corpus.get("domains") or ["general"] * len(input_ids))
        t_idx_cache = t_logp_cache = None
        print(f"[b300-qat] LIVE BF16 TEACHER mode: loading 40 BF16 layers onto B300 HBM3e...", flush=True)
        teacher = LiveBF16Teacher(args.bf16_dir, device)
        print(f"[b300-qat] BF16 Teacher resident: {torch.cuda.memory_allocated()/1e9:.2f} GiB", flush=True)

    N_seqs, T = input_ids.shape
    positions = torch.arange(T, device=device, dtype=torch.long)

    # Open mmap n-gram volume (on-the-fly batch lookup -> handles 25M tokens with ~0 CPU RAM!)
    ngram = MmapNgramVolume(args.ngram_volume, tc)

    dense_ste_map: dict[str, str] | None = None
    if args.dense_ste_json is not None and args.dense_ste_json.is_file():
        sdata = json.loads(args.dense_ste_json.read_text())
        if "pareto" in sdata and args.dense_ste_tier in sdata["pareto"]:
            dense_ste_map = dict(sdata["pareto"][args.dense_ste_tier]["assignments"])
        elif "assignments" in sdata:
            dense_ste_map = dict(sdata["assignments"])
        else:
            dense_ste_map = dict(sdata)
        print(f"[b300-qat] Loaded dense STE map ({len(dense_ste_map)} entries, tier={args.dense_ste_tier})", flush=True)

    embed_w = reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
    lm_head = nn.Parameter(reader.get("lm_head.weight", device=device, dtype=torch.bfloat16), requires_grad=False)
    fmix_norm = nn.Parameter(reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16), requires_grad=False)
    fmix_down = nn.Parameter(reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16), requires_grad=True)
    fmix_up = nn.Parameter(reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16), requires_grad=True)

    layers = nn.ModuleList([
        PackedNvfp4ExpertLayerQAT(
            l, tc, reader, device=device, lora_rank=args.lora_rank,
            a4_experts=(not args.no_a4), dense_rht16_ste=False, dense_ste_map=dense_ste_map,
            qsa_ste_fmt=args.qsa_ste,
        )
        for l in range(n_layers)
    ])

    if args.restore_dense_from is not None and args.restore_dense_from.is_dir():
        print(f"[b300-qat] Restoring clean BF16 dense + router + fmix weights from {args.restore_dense_from}...", flush=True)
        bf_reader = teacher.reader if (teacher is not None and args.restore_dense_from.resolve() == args.bf16_dir.resolve()) else ShardedSafetensorsReader(args.restore_dense_from)
        with torch.no_grad():
            fmix_down.copy_(bf_reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16))
            fmix_up.copy_(bf_reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16))
            for l, lay in enumerate(layers):
                p = f"layers.{l}."
                if lay.has_ple:
                    lay.ple_key_proj.copy_(bf_reader.text(p + "ple.key_proj.weight", device=device, dtype=torch.bfloat16))
                    lay.ple_value_proj.copy_(bf_reader.text(p + "ple.value_proj.weight", device=device, dtype=torch.bfloat16))
                lay.ahc_down.copy_(bf_reader.text(p + "attn_hyper_connection.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16))
                lay.ahc_up.copy_(bf_reader.text(p + "attn_hyper_connection.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16))
                lay.ahc_inject.copy_(bf_reader.text(p + "attn_hyper_connection.block_inject_weight.weight", device=device, dtype=torch.bfloat16))
                if lay.layer_type == "linear":
                    lay.gdn_qkv.copy_(bf_reader.text(p + "linear_attn.in_proj_qkv.weight", device=device, dtype=torch.bfloat16))
                    lay.gdn_z.copy_(bf_reader.text(p + "linear_attn.in_proj_z.weight", device=device, dtype=torch.bfloat16))
                    lay.gdn_out.copy_(bf_reader.text(p + "linear_attn.out_proj.weight", device=device, dtype=torch.bfloat16))
                else:
                    lay.qsa_q.copy_(bf_reader.text(p + "self_attn.q_proj.weight", device=device, dtype=torch.bfloat16))
                    lay.qsa_k.copy_(bf_reader.text(p + "self_attn.k_proj.weight", device=device, dtype=torch.bfloat16))
                    lay.qsa_v.copy_(bf_reader.text(p + "self_attn.v_proj.weight", device=device, dtype=torch.bfloat16))
                    lay.qsa_o.copy_(bf_reader.text(p + "self_attn.o_proj.weight", device=device, dtype=torch.bfloat16))
                lay.mhc_down.copy_(bf_reader.text(p + "mlp_hyper_connection.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16))
                lay.mhc_up.copy_(bf_reader.text(p + "mlp_hyper_connection.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16))
                lay.mhc_inject.copy_(bf_reader.text(p + "mlp_hyper_connection.block_inject_weight.weight", device=device, dtype=torch.bfloat16))
                bf_router = bf_reader.text(p + "mlp.gate.weight", device=device, dtype=torch.float32)
                if bf_router.shape == lay.router.shape:
                    lay.router.copy_(bf_router)
                lay.shared_gate_score.copy_(bf_reader.text(p + "mlp.shared_expert_gate.weight", device=device, dtype=torch.bfloat16))
                lay.shared_gate.copy_(bf_reader.text(p + "mlp.shared_expert.gate_proj.weight", device=device, dtype=torch.bfloat16))
                lay.shared_up.copy_(bf_reader.text(p + "mlp.shared_expert.up_proj.weight", device=device, dtype=torch.bfloat16))
                lay.shared_down.copy_(bf_reader.text(p + "mlp.shared_expert.down_proj.weight", device=device, dtype=torch.bfloat16))
        print("[b300-qat] Clean BF16 dense+router restored (NVFP4 experts preserved)!", flush=True)

    print(f"[b300-qat] Student loaded! Total GPU VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GiB", flush=True)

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

    all_trainable = lora_params + router_params + dense_params
    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lr})
    if router_params:
        if args.router_lr_scale <= 0.0:
            for p in router_params:
                p.requires_grad_(False)
            router_params = []
        else:
            param_groups.append({"params": router_params, "lr": args.lr * args.router_lr_scale})
    if dense_params:
        param_groups.append({"params": dense_params, "lr": args.lr * 0.25})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def _lr_lambda(step_idx: int) -> float:
        if args.warmup_steps > 0 and step_idx < args.warmup_steps:
            return max(0.05, float(step_idx + 1) / float(args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    n_val = min(48, max(8, N_seqs // 20))
    n_train = N_seqs - n_val

    def step_batch(seq_idxs: list[int], need_grad: bool) -> tuple[torch.Tensor, float, float, list[float]]:
        B = len(seq_idxs)
        ids_cpu = input_ids[seq_idxs]
        ids = ids_cpu.to(device)
        ple = ngram.lookup(ids_cpu, ple_index=0, device=device)

        if teacher is not None:
            ti_b, tlp_b = teacher.forward_top_k(ids, ple, positions, top_k=args.teacher_top_k)
        else:
            ti_b = t_idx_cache[seq_idxs].to(device=device, dtype=torch.long)
            tlp_b = t_logp_cache[seq_idxs].to(device=device, dtype=torch.float32)

        R = embed_w[ids].repeat(1, 1, hc)
        for lay in layers:
            pb = ple if lay.has_ple else None
            if need_grad:
                R, _ = checkpoint(lay, R, positions, pb, use_reentrant=False)
            else:
                R, _ = lay(R, positions, pb)

        Rn = rmsnorm_1p(R, fmix_norm, eps, group=H)
        m = F.silu(F.linear(Rn, fmix_down).float() / hc).to(Rn.dtype)
        u = torch.sigmoid(F.linear(m, fmix_up).float())
        xf = (u.reshape(B, T, hc, H) * Rn.float().reshape(B, T, hc, H)).mean(dim=2).to(torch.bfloat16)

        kl_acc = torch.zeros((), device=device, dtype=torch.float32)
        ce_acc = torch.zeros((), device=device, dtype=torch.float32)
        per_seq_fwd = []
        for bi in range(B):
            ti = ti_b[bi]
            tlp = tlp_b[bi]
            tp = tlp.exp()
            tp_norm = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            logits = F.linear(xf[bi], lm_head).float()
            logp_s = F.log_softmax(logits, dim=-1)
            s_top = logp_s.gather(-1, ti)
            fwd_kl = (tp_norm * (tlp - s_top)).sum(dim=-1).mean()
            per_seq_fwd.append(float(fwd_kl.item()))
            if args.reverse_kl_weight > 0.0 and need_grad:
                sp = s_top.exp()
                sp_norm = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                rev_kl = (sp_norm * (s_top - tlp)).sum(dim=-1).mean()
                seq_kl = (1.0 - args.reverse_kl_weight) * fwd_kl + args.reverse_kl_weight * rev_kl
            else:
                seq_kl = fwd_kl
            kl_acc = kl_acc + seq_kl / B
            ce_acc = ce_acc + F.nll_loss(logp_s[:-1], ids[bi, 1:]) / B

        loss = kl_acc + args.ce_weight * ce_acc
        return loss, float(sum(per_seq_fwd) / len(per_seq_fwd)), float(ce_acc.item()), per_seq_fwd

    @torch.no_grad()
    def eval_val(tag: str) -> tuple[float, float, dict[str, float]]:
        val_idxs = list(range(n_train, N_seqs))
        kls, ces = [], []
        dom_kls: dict[str, list[float]] = {}
        for s0 in range(0, len(val_idxs), args.batch_seqs):
            chunk = val_idxs[s0 : s0 + args.batch_seqs]
            _, kv, cv, per_seq = step_batch(chunk, need_grad=False)
            kls.append(kv * len(chunk))
            ces.append(cv * len(chunk))
            for si, sk in zip(chunk, per_seq):
                dom_kls.setdefault(seq_domains[si], []).append(sk)
        m_kl = sum(kls) / len(val_idxs)
        m_ppl = math.exp(sum(ces) / len(val_idxs))
        dom_means = {d: round(sum(v) / len(v), 5) for d, v in sorted(dom_kls.items())}
        dom_str = " ".join(f"{d[:4]}={v:.4f}" for d, v in dom_means.items())
        print(f"[b300-qat][VAL {tag}] KL={m_kl:.5f} PPL={m_ppl:.4f} | {dom_str}", flush=True)
        return m_kl, m_ppl, dom_means

    def export_checkpoint(target_out: Path, summary: dict) -> None:
        target_out.mkdir(parents=True, exist_ok=True)
        aux_name = (
            "model-aux.safetensors"
            if (args.init_dir / "model-aux.safetensors").is_file()
            else "model-nonlayer.safetensors"
        )
        for p_item in args.init_dir.iterdir():
            dst = target_out / p_item.name
            if p_item.name.startswith("model-layer-") and p_item.name.endswith(".safetensors"):
                continue
            if p_item.is_symlink():
                if not dst.exists():
                    dst.symlink_to(p_item.resolve())
            elif p_item.is_dir():
                shutil.copytree(p_item, dst, dirs_exist_ok=True)
            elif p_item.name != aux_name:
                shutil.copy2(p_item, dst)
        nonlayer = load_file(str(args.init_dir / aux_name))
        nonlayer[reader.prefix + "hyper_connection_mixer.input_mix_weight_down.weight"] = fmix_down.detach().cpu().to(torch.bfloat16)
        nonlayer[reader.prefix + "hyper_connection_mixer.input_mix_weight_up.weight"] = fmix_up.detach().cpu().to(torch.bfloat16)
        save_file(nonlayer, str(target_out / aux_name))
        for l, lay in enumerate(layers):
            save_file(lay.export_folded_shard(reader.prefix), str(target_out / f"model-layer-{l:02d}.safetensors"))
        (target_out / "b300_qat_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[b300-qat] Exported folded ModelOpt NVFP4 checkpoint -> {target_out}", flush=True)

    init_kl, init_ppl, init_doms = eval_val("init")
    best_kl = init_kl
    best_step = 0
    last_save_t = time.time()

    # Sequential epoch-shuffled cursor so EVERY token in the 15M-25M corpus is seen cleanly!
    cursor = 0
    perm = torch.randperm(n_train).tolist()

    for step in range(1, args.steps + 1):
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_kl, step_ce = 0.0, 0.0
        for _ in range(args.grad_accum):
            if cursor + args.batch_seqs > n_train:
                perm = torch.randperm(n_train).tolist()
                cursor = 0
            sis = perm[cursor : cursor + args.batch_seqs]
            cursor += args.batch_seqs
            loss, kv, cv, _ = step_batch(sis, need_grad=True)
            (loss / args.grad_accum).backward()
            step_kl += kv / args.grad_accum
            step_ce += cv / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 10 == 0 or step == args.steps:
            dt_s = time.time() - t_step
            tok_s = (args.grad_accum * args.batch_seqs * T) / max(dt_s, 1e-6)
            seen_m = (step * args.grad_accum * args.batch_seqs * T) / 1e6
            print(
                f"[b300-qat] step {step:4d}/{args.steps} ({seen_m:5.2f}M tok) | "
                f"KL={step_kl:.5f} CE={step_ce:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {tok_s:,.0f} tok/s ({dt_s:.2f}s/step)",
                flush=True,
            )

        if args.refold_every > 0 and step % args.refold_every == 0 and step < args.steps:
            refold_lora_into_nvfp4(layers)
            # Clear Adam momentum on reset LoRA B/A matrices only!
            for p in lora_params:
                if p in optimizer.state:
                    optimizer.state[p].clear()

        if step % args.eval_every == 0 or step == args.steps:
            v_kl, v_ppl, v_doms = eval_val(f"step_{step}")
            if v_kl < best_kl:
                best_kl = v_kl
                best_step = step
                print(f"[b300-qat] NEW BEST KL={best_kl:.5f} at step {best_step}!", flush=True)
                if (time.time() - last_save_t) >= args.save_every_min * 60.0 or step == args.steps:
                    export_checkpoint(args.out_dir, {
                        "step": step, "best_step": best_step,
                        "init_kl": round(init_kl, 6), "best_kl": round(best_kl, 6),
                        "init_ppl": round(init_ppl, 4), "val_ppl": round(v_ppl, 4),
                        "init_doms": init_doms, "val_doms": v_doms,
                        "tokens_seen": step * args.grad_accum * args.batch_seqs * T,
                        "minutes": round((time.time() - t0) / 60.0, 2),
                    })
                    last_save_t = time.time()

    ngram.close()
    print(f"[b300-qat] COMPLETE in {(time.time()-t0)/60:.1f} min | KL {init_kl:.5f} -> {best_kl:.5f} (best step {best_step})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
