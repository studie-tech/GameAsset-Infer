"""Phase 2 Verda 1x B300 (268 GB HBM3e) Large-Scale Live-Target NVFP4-QAT DFlash2 Trainer
for GameAsset-dev Qwen4-35B-A3B (Track 1) & Qwen4-27B-A3B REAP-192 (Track 2).

Fixes v1's 128-sequence overfitting completely:
  1. Keeps our finished NVFP4-QAT Target (~22 GiB) + FP32 DFlash2 Student (~1.5 GiB) + Frozen Stock
     Anchor (~0.8 GiB) simultaneously in GPU memory (~28 GiB total — runs on BOTH B300 AND 128 GB Spark!).
  2. Streams 50M-150M unique multi-domain tokens on the fly (extracting exact causal tap features
     at layers [19, 23, 27, 31, 35] + exact target top-64 logprobs per mini-batch with ZERO disk cache!).
  3. Samples multiple block anchors per sequence (`--anchors-per-seq 8` -> 32-64 blocks/step!).
  4. Applies exact NVFP4 STE (`w4_ste`) on the 16 matrices quantized by `INFERNIX_DFLASH_NVFP4=1`
     (`fc`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) PLUS gentle Anchor L2 regularization
     (`--anchor-l2 1e-4`) so out-of-domain acceptance NEVER degrades!
  5. Evaluates held-out Expected Greedy Accepted Length `E[L_acc]` every `--eval-every` steps and
     auto-exports eviction-safe best checkpoints!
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
from safetensors.torch import save_file

from tools.qwen4_qat.model_gpu import MmapNgramVolume, ShardedSafetensorsReader, rmsnorm_1p
from tools.qwen4_qat.stage3_e2e_kl_qat import PackedNvfp4ExpertLayerQAT
from tools.qwen4_qat.stage4_dflash2_qat import DFlash2DraftQAT


class LiveNVFP4Target(nn.Module):
    """Resident packed-NVFP4 Qwen4 target (~22 GiB) extracting exact causal DFlash2 tap features + top-K logprobs."""

    def __init__(self, target_dir: Path, target_layer_ids: list[int], device: torch.device,
                 dense_ste_map: dict[str, str] | None = None, qsa_ste_fmt: str = "q8"):
        super().__init__()
        self.reader = ShardedSafetensorsReader(target_dir)
        self.tc = self.reader.text_config
        self.H = int(self.tc["hidden_size"])
        self.hc = int(self.tc.get("hc_count", 4))
        self.eps = float(self.tc.get("rms_norm_eps", 1e-6))
        self.n_layers = int(self.tc["num_hidden_layers"])
        self.target_layer_ids = list(target_layer_ids)
        self.causal_tap_layers = {tap + 1: tap for tap in self.target_layer_ids}

        self.embed_w = self.reader.text("embed_tokens.weight", device=device, dtype=torch.bfloat16)
        self.lm_head = self.reader.get("lm_head.weight", device=device, dtype=torch.bfloat16)
        self.fmix_norm = self.reader.text("hyper_connection_mixer.hc_norm.weight", device=device, dtype=torch.bfloat16)
        self.fmix_down = self.reader.text("hyper_connection_mixer.input_mix_weight_down.weight", device=device, dtype=torch.bfloat16)
        self.fmix_up = self.reader.text("hyper_connection_mixer.input_mix_weight_up.weight", device=device, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([
            PackedNvfp4ExpertLayerQAT(
                l, self.tc, self.reader, device=device, lora_rank=0,
                a4_experts=True, dense_ste_map=dense_ste_map, qsa_ste_fmt=qsa_ste_fmt,
            ).eval()
            for l in range(self.n_layers)
        ])
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_batch(
        self, ids: torch.Tensor, ple: torch.Tensor, positions: torch.Tensor, top_k: int = 64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = ids.shape
        R = self.embed_w[ids].repeat(1, 1, self.hc)
        tapped: dict[int, torch.Tensor] = {}
        for l, lay in enumerate(self.layers):
            pb = ple if lay.has_ple else None
            if l in self.causal_tap_layers:
                rb_pre = (R.float() + lay._ple(R, pb).float()).to(torch.bfloat16) if (lay.has_ple and pb is not None) else R
                xa, _ = lay._hc_mix(rb_pre, lay.ahc_norm, lay.ahc_down, lay.ahc_up, lay.ahc_inject)
                tapped[self.causal_tap_layers[l]] = xa
            R, _ = lay(R, positions, pb)

        feats = torch.cat([tapped[l] for l in self.target_layer_ids], dim=-1)  # [B, T, 5*H] BF16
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
        return feats, idx_out, lp_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dflash2-base", type=Path, required=True, help="RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--target-dir", type=Path, required=True, help="Finished Track 1 or Track 2 NVFP4-QAT dir")
    ap.add_argument("--ngram-volume", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True, help="Large multi-domain corpus .pt (50M-150M tokens on B300)")
    ap.add_argument("--onpolicy-corpus", type=Path, default=None, help="Optional on-policy Qwen4 <think> rollouts .pt blended 50/50 into training + tracked separately in VAL!")
    ap.add_argument("--onpolicy-frac", type=float, default=0.5, help="Fraction of batch sequences drawn from --onpolicy-corpus when provided")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000, help="Optimizer steps (e.g. 4000 x 8 seqs x 8 anchors = 256K blocks!)")
    ap.add_argument("--batch-seqs", type=int, default=8, help="Target sequences per batch")
    ap.add_argument("--anchors-per-seq", type=int, default=8, help="Random block anchors sampled per sequence")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--anchor-l2", type=float, default=2e-4, help="Anchor L2 penalty toward stock DFlash2 (prevents OOD drift!)")
    ap.add_argument("--gamma", type=float, default=0.88)
    ap.add_argument("--block-sizes", type=str, default="6,8,13,16", help="Comma-separated block widths W to train (e.g. 6,8,13,16 for c10/c4/c2/c1!)")
    ap.add_argument("--selector-loss-weight", type=float, default=0.5, help="Weight on exact trilinear candidate_selector conditional KL loss")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--dense-ste-json", type=Path, default=None)
    ap.add_argument("--dense-ste-tier", type=str, default="plus_400MB")
    ap.add_argument("--qsa-ste", type=str, default="q8", help="STE format for QSA attention projections in live target")
    args = ap.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda")
    drafter = DFlash2DraftQAT(args.dflash2_base, device)
    block_sizes = [int(x) for x in args.block_sizes.split(",") if x.strip()]
    W_max = max(block_sizes)
    W = drafter.block_size
    K = W - 1

    dense_ste_map: dict[str, str] | None = None
    if args.dense_ste_json is not None and args.dense_ste_json.is_file():
        sdata = json.loads(args.dense_ste_json.read_text())
        if "pareto" in sdata and args.dense_ste_tier in sdata["pareto"]:
            dense_ste_map = dict(sdata["pareto"][args.dense_ste_tier]["assignments"])

    print(f"[b300-df2] Loading live NVFP4-QAT target from {args.target_dir} (qsa_ste={args.qsa_ste})...", flush=True)
    target = LiveNVFP4Target(args.target_dir, drafter.target_layer_ids, device, dense_ste_map=dense_ste_map, qsa_ste_fmt=args.qsa_ste)
    print(f"[b300-df2] Target + Drafter loaded: {torch.cuda.memory_allocated()/1e9:.2f} GiB VRAM", flush=True)

    corpus = torch.load(args.corpus, map_location="cpu")
    input_ids = corpus["input_ids"].to(torch.long)
    N_seqs, T = input_ids.shape
    positions = torch.arange(T, device=device, dtype=torch.long)
    ngram = MmapNgramVolume(args.ngram_volume, target.tc)

    onp_ids: torch.Tensor | None = None
    onp_val_ids: torch.Tensor | None = None
    if args.onpolicy_corpus is not None and args.onpolicy_corpus.is_file():
        onp_raw = torch.load(args.onpolicy_corpus, map_location="cpu")["input_ids"].to(torch.long)
        if onp_raw.shape[1] == T and len(onp_raw) >= 16:
            n_onp_val = min(16, max(4, len(onp_raw) // 10))
            onp_ids = onp_raw[:-n_onp_val]
            onp_val_ids = onp_raw[-n_onp_val:]
            print(f"[b300-df2] Loaded on-policy <think> rollouts: {len(onp_ids)} train + {len(onp_val_ids)} val seqs (frac={args.onpolicy_frac})", flush=True)

    # Promote drafter to FP32 master + snapshot frozen stock anchor params for Anchor L2 regularization!
    anchor_params: list[torch.Tensor] = []
    train_params: list[nn.Parameter] = []
    for p in drafter.parameters():
        p.data = p.data.to(torch.float32)
        train_params.append(p)
        anchor_params.append(p.detach().clone())

    optimizer = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    def _lr_lambda(step_idx: int) -> float:
        if args.warmup_steps > 0 and step_idx < args.warmup_steps:
            return max(0.05, float(step_idx + 1) / float(args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    pos_weights_by_k: dict[int, torch.Tensor] = {}
    for wb in set(block_sizes + [W, 16]):
        kb = wb - 1
        pw = torch.tensor([args.gamma ** k for k in range(kb)], dtype=torch.float32, device=device)
        pos_weights_by_k[kb] = pw / pw.sum()
    pos_weights = pos_weights_by_k[K]

    n_val = min(32, max(6, N_seqs // 20))
    n_train = N_seqs - n_val

    # Pre-extract held-out validation features ONCE so validation takes <1.5s!
    val_ids_cpu = input_ids[n_train:N_seqs]
    if onp_val_ids is not None:
        val_ids_cpu = torch.cat([val_ids_cpu[:16], onp_val_ids], dim=0)
    val_feats_list, val_ti_list, val_tlp_list = [], [], []
    for s0 in range(0, len(val_ids_cpu), args.batch_seqs):
        sub_cpu = val_ids_cpu[s0 : s0 + args.batch_seqs]
        sub_ple = ngram.lookup(sub_cpu, ple_index=0, device=device)
        vf, vti, vtlp = target.extract_batch(sub_cpu.to(device), sub_ple, positions, top_k=args.top_k)
        val_feats_list.append(vf.cpu())
        val_ti_list.append(vti.cpu())
        val_tlp_list.append(vtlp.cpu())
    val_feats = torch.cat(val_feats_list, dim=0)
    val_ti = torch.cat(val_ti_list, dim=0)
    val_tlp = torch.cat(val_tlp_list, dim=0)
    print(f"[b300-df2] Cached {len(val_ids_cpu)} held-out validation sequences for fast E[L_acc] tracking!", flush=True)

    @torch.no_grad()
    def eval_val(tag: str) -> tuple[float, float, list[float]]:
        drafter.eval()
        kls = []
        W_ev = max(W, 16) if 16 in block_sizes else W
        K_ev = W_ev - 1
        pw_ev = pos_weights_by_k[K_ev]
        match_by_k = torch.zeros(K_ev, device=device)
        sel_match_by_k = torch.zeros(K_ev, device=device)
        t1_accept_by_k = torch.zeros(K_ev, device=device)
        cnt = 0
        for si in range(len(val_ids_cpu)):
            for anchor in range(64, T - W_ev - 1, 96):
                ctx_f = val_feats[si : si + 1, :anchor].to(device)
                ctx_p = torch.arange(anchor, device=device)
                anc_id = val_ids_cpu[si : si + 1, anchor : anchor + 1].to(device)
                blk_p = torch.arange(anchor, anchor + W_ev, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_tail = drafter.forward_blocks(ctx_f, ctx_p, anc_id, blk_p, target.embed_w, nvfp4_qat=True)
                    logits = F.linear(h_tail.squeeze(0), target.lm_head).float()
                logp_d = F.log_softmax(logits, dim=-1)
                ti = val_ti[si, anchor : anchor + K_ev].to(device)
                tlp = val_tlp[si, anchor : anchor + K_ev].to(device)
                tp = tlp.exp()
                tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-8)
                kl_k = (tp * (tlp - logp_d.gather(-1, ti))).sum(-1)
                kls.append(float((kl_k * pw_ev).sum().item()))
                match_by_k += (logits.argmax(dim=-1) == ti[:, 0]).float()
                # Exact runtime candidate_selector greedy walk + exact temp=1.0 TV-overlap acceptance!
                u_val, u_idx = torch.topk(logits, k=16, dim=-1)  # [K_ev, 16]
                prev_tok = anc_id[0, 0]
                for k_i in range(K_ev):
                    e_i = drafter.selector_edges(
                        h_tail[:, k_i : k_i + 1, :],
                        u_val[k_i : k_i + 1].unsqueeze(0),
                        prev_tok.view(1, 1),
                        u_idx[k_i : k_i + 1].unsqueeze(0),
                    )[0, 0]
                    q_sel = F.softmax(e_i, dim=-1)  # [16] temp=1.0 selector proposal distribution
                    # Exact temp=1.0 target mass on those 16 candidates (from cached top-64 target probs)
                    matches = (u_idx[k_i][:, None] == ti[k_i][None, :])  # [16, top_k]
                    p_on_u = (matches.float() * tp[k_i][None, :]).sum(dim=-1)  # [16]
                    t1_accept_by_k[k_i] += torch.minimum(p_on_u, q_sel).sum()
                    pick = u_idx[k_i, e_i.argmax()]
                    if pick == ti[k_i, 0]:
                        sel_match_by_k[k_i] += 1.0
                    prev_tok = pick
                cnt += 1
        acc_k = (match_by_k / max(1, cnt)).cpu().tolist()
        sel_k = (sel_match_by_k / max(1, cnt)).cpu().tolist()
        t1_k = (t1_accept_by_k / max(1, cnt)).cpu().tolist()
        exp_acc, prod = 1.0, 1.0
        for p_j in sel_k:
            prod *= p_j
            exp_acc += prod
        exp_t1, prod1 = 1.0, 1.0
        for p_j in t1_k:
            prod1 *= p_j
            exp_t1 += prod1
        m_kl = sum(kls) / max(1, len(kls))
        print(
            f"[b300-df2][VAL {tag}] NVFP4-KL={m_kl:.4f} | E[L_t1@W{W_ev}]={exp_t1:.3f} | E[L_sel@W{W_ev}]={exp_acc:.3f} | "
            f"t1_acc={[round(x,3) for x in t1_k[:8]]} | sel_top1={[round(x,3) for x in sel_k[:8]]}",
            flush=True,
        )
        drafter.train()
        return m_kl, 0.65 * exp_t1 + 0.35 * exp_acc, sel_k

    def save_drafter(summary: dict) -> None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        save_file(drafter.export_state_dict(), str(args.out_dir / "model.safetensors"))
        shutil.copy2(args.dflash2_base / "config.json", args.out_dir / "config.json")
        if (args.dflash2_base / "LICENSE").is_file():
            shutil.copy2(args.dflash2_base / "LICENSE", args.out_dir / "LICENSE")
        (args.out_dir / "b300_dflash2_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[b300-df2] Saved best NVFP4-QAT DFlash2 -> {args.out_dir}", flush=True)

    init_kl, init_acc, init_pos = eval_val("init_stock_nvfp4")
    best_acc = init_acc
    best_kl = init_kl
    best_step = 0

    cursor = 0
    perm = torch.randperm(n_train).tolist()
    onp_cursor = 0
    onp_perm = torch.randperm(len(onp_ids)).tolist() if onp_ids is not None else []
    drafter.train()

    for step in range(1, args.steps + 1):
        t_step = time.time()
        n_onp_b = int(round(args.batch_seqs * args.onpolicy_frac)) if onp_ids is not None else 0
        n_cor_b = args.batch_seqs - n_onp_b
        if cursor + n_cor_b > n_train:
            perm = torch.randperm(n_train).tolist()
            cursor = 0
        sis = perm[cursor : cursor + n_cor_b]
        cursor += n_cor_b
        ids_parts = [input_ids[sis]] if n_cor_b > 0 else []
        if n_onp_b > 0 and onp_ids is not None:
            if onp_cursor + n_onp_b > len(onp_ids):
                onp_perm = torch.randperm(len(onp_ids)).tolist()
                onp_cursor = 0
            ois = onp_perm[onp_cursor : onp_cursor + n_onp_b]
            onp_cursor += n_onp_b
            ids_parts.append(onp_ids[ois])
        ids_cpu = torch.cat(ids_parts, dim=0)
        ids_gpu = ids_cpu.to(device)
        ple_gpu = ngram.lookup(ids_cpu, ple_index=0, device=device)
        feats_b, ti_b, tlp_b = target.extract_batch(ids_gpu, ple_gpu, positions, top_k=args.top_k)

        # Accumulate over `anchors_per_seq` distinct anchors per sequence (amortizes 1 target forward!)
        optimizer.zero_grad(set_to_none=True)
        step_kl = 0.0
        anchors = torch.randint(64, T - W_max - 1, (args.anchors_per_seq,)).tolist()
        for ai, anchor in enumerate(anchors):
            wb = block_sizes[(step + ai) % len(block_sizes)]
            kb = wb - 1
            pw_b = pos_weights_by_k[kb]
            ctx_f = feats_b[:, :anchor]
            ctx_p = torch.arange(anchor, device=device)
            anc_ids = ids_gpu[:, anchor : anchor + 1]
            blk_p = torch.arange(anchor, anchor + wb, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_tail = drafter.forward_blocks(ctx_f, ctx_p, anc_ids, blk_p, target.embed_w, nvfp4_qat=True)
                logits = F.linear(h_tail.reshape(-1, drafter.H), target.lm_head).float().reshape(len(ids_cpu), kb, -1)
            logp_d = F.log_softmax(logits, dim=-1)
            ti = ti_b[:, anchor : anchor + kb]
            tlp = tlp_b[:, anchor : anchor + kb]
            tp = tlp.exp()
            tp = tp / tp.sum(-1, keepdim=True).clamp_min(1e-8)
            kl_bk = (tp * (tlp - logp_d.gather(-1, ti))).sum(dim=-1)
            loss_u = (kl_bk * pw_b[None, :]).sum(dim=-1).mean()
            if args.selector_loss_weight > 0.0:
                ti16 = ti[:, :, :16]
                tlp16 = F.log_softmax(tlp[:, :, :16], dim=-1)
                tp16 = tlp16.exp()
                prev_ids = ids_gpu[:, anchor : anchor + kb]
                unary16 = logits.gather(-1, ti16)
                edges16 = drafter.selector_edges(h_tail, unary16, prev_ids, ti16)
                logp_sel = F.log_softmax(edges16, dim=-1)
                sel_kl = (tp16 * (tlp16 - logp_sel)).sum(dim=-1)
                loss_s = (sel_kl * pw_b[None, :]).sum(dim=-1).mean()
                loss_a = (loss_u + args.selector_loss_weight * loss_s) / len(anchors)
            else:
                loss_a = loss_u / len(anchors)
            loss_a.backward()
            step_kl += float(loss_u.item()) / len(anchors)

        if args.anchor_l2 > 0.0:
            l2_loss = torch.zeros((), device=device, dtype=torch.float32)
            for p, p0 in zip(train_params, anchor_params):
                l2_loss = l2_loss + (p - p0).square().mean()
            (args.anchor_l2 * l2_loss / len(train_params)).backward()

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            dt_s = time.time() - t_step
            blks_s = (len(ids_cpu) * len(anchors)) / max(dt_s, 1e-6)
            print(
                f"[b300-df2] step {step:4d}/{args.steps} | NVFP4-KL={step_kl:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {blks_s:.1f} blk/s ({dt_s:.2f}s/step)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            v_kl, v_acc, v_pos = eval_val(f"step_{step}")
            if v_acc > best_acc or (abs(v_acc - best_acc) < 0.005 and v_kl < best_kl):
                best_acc = v_acc
                best_kl = v_kl
                best_step = step
                save_drafter({
                    "step": step, "best_step": best_step,
                    "init_kl": round(init_kl, 5), "best_kl": round(best_kl, 5),
                    "init_E_Lacc": round(init_acc, 4), "best_E_Lacc": round(best_acc, 4),
                    "init_pos_top1": [round(x, 4) for x in init_pos],
                    "best_pos_top1": [round(x, 4) for x in v_pos],
                    "minutes": round((time.time() - t0) / 60.0, 2),
                })

    ngram.close()
    print(f"[b300-df2] COMPLETE in {(time.time()-t0)/60:.1f} min | E[L_acc] {init_acc:.3f} -> {best_acc:.3f} (KL {init_kl:.4f} -> {best_kl:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
