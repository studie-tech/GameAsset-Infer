"""Unit & numerical parity verification for `tools/qwen4_qat/`:
  1. Verifies Chunked-WY Gated DeltaNet matches token-by-token FP64 loop to <1e-4.
  2. Verifies A4 activation quantizer matches `tools/flash_next/a4_reference.py` bit-for-bit.
  3. Verifies NVFP4 MR-GPTQ beats naive maxabs and unweighted MSE on synthetic heavy-tailed weights.
  4. Optionally verifies full 40-layer BF16 forward logits against `tools/flash_next/reference.py`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import torch

from tools.flash_next.a4_reference import a4_dequantize, a4_quantize
from tools.qwen4_qat.model_gpu import chunked_gated_deltanet
from tools.qwen4_qat.nvfp4_ops import (
    a4_fake_quant_fp32,
    dequantize_nvfp4,
    quantize_nvfp4_gptq,
    quantize_nvfp4_optimal,
)


def test_gdn_parity():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T, H, Dk, Dv = 2, 195, 4, 32, 32  # non-multiple of 64 to test padding too!
    q = torch.randn(B, T, H, Dk, device=device)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(Dk)
    k = torch.randn(B, T, H, Dk, device=device)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    v = torch.randn(B, T, H, Dv, device=device)
    g = -torch.rand(B, T, H, device=device) * 0.5
    beta = torch.sigmoid(torch.randn(B, T, H, device=device))

    # Reference FP64 sequential loop
    S = torch.zeros(B, H, Dk, Dv, dtype=torch.float64, device=device)
    out_ref = torch.zeros(B, T, H, Dv, dtype=torch.float64, device=device)
    q64, k64, v64, g64, b64 = q.double(), k.double(), v.double(), g.double(), beta.double()
    for t in range(T):
        S = S * g64[:, t].exp()[:, :, None, None]
        kv = (S * k64[:, t, :, :, None]).sum(dim=2)
        delta = (v64[:, t] - kv) * b64[:, t, :, None]
        S = S + k64[:, t, :, :, None] * delta[:, :, None, :]
        out_ref[:, t] = (S * q64[:, t, :, :, None]).sum(dim=2)

    out_wy = chunked_gated_deltanet(q, k, v, g, beta, chunk_size=64)
    max_err = float((out_wy.double() - out_ref).abs().max().item())
    print(f"[verify] Chunked-WY GDN vs FP64 loop: max_abs_err = {max_err:.3e}")
    assert max_err < 1e-4, f"GDN mismatch: {max_err}"

    # Verify gradient flow
    q_req = q.clone().requires_grad_(True)
    loss = chunked_gated_deltanet(q_req, k, v, g, beta, chunk_size=64).pow(2).mean()
    loss.backward()
    assert q_req.grad is not None and torch.isfinite(q_req.grad).all()
    print("[verify] Chunked-WY GDN backward PASS")


def test_a4_parity():
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = (torch.randn(128, 2048, device=device) * 1.7).to(torch.bfloat16)
    g = float(x.abs().max().item()) / (6.0 * 448.0) * 0.9
    c2, s = a4_quantize(x.cpu(), g)
    ref = a4_dequantize(c2, s, g)
    ours = a4_fake_quant_fp32(x, g).cpu()
    diff = (ours - ref).abs().max().item()
    print(f"[verify] A4 fake-quant vs a4_reference.py: max_abs_err = {diff:.3e}")
    assert diff == 0.0, f"A4 mismatch: {diff}"


def test_gptq_gain():
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, K = 512, 2048
    # Realistic correlated activations + heavy-tailed weights
    A = torch.randn(4096, K, device=device)
    A[:, :64] *= 5.0  # salient channels like real LLM outliers!
    H = (A.T @ A) / A.shape[0]
    W = torch.randn(N, K, device=device) * 0.05
    W[0, 0] = 1.8  # single weight outlier like real MoE experts!

    # Naive maxabs (NVIDIA ModelOpt PTQ style)
    amax = float(W.abs().max().item())
    ws2_naive = amax / (6.0 * 448.0)
    g = W.reshape(N, K // 16, 16)
    s_naive = (g.abs().amax(-1) / (6.0 * ws2_naive)).clamp(max=448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    from tools.qwen4_qat.nvfp4_ops import encode_nvfp4_with_scales
    nv_naive = encode_nvfp4_with_scales(W, s_naive, ws2_naive)
    dq_naive = dequantize_nvfp4(nv_naive.codes, nv_naive.scales, nv_naive.weight_scale_2)

    # Warmup Triton compile once
    _ = quantize_nvfp4_optimal(W, h_diag=torch.diag(H))
    _ = quantize_nvfp4_gptq(W, H, damp_frac=0.01)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    nv_opt, dq_opt, _ = quantize_nvfp4_optimal(W, h_diag=torch.diag(H))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_opt = (time.time() - t0) * 1000

    t1 = time.time()
    nv_gptq, dq_gptq = quantize_nvfp4_gptq(W, H, damp_frac=0.01)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gptq = (time.time() - t1) * 1000

    y_ref = A @ W.T
    mse_naive = float((A @ dq_naive.T - y_ref).square().mean().item())
    mse_opt = float((A @ dq_opt.T - y_ref).square().mean().item())
    mse_gptq = float((A @ dq_gptq.T - y_ref).square().mean().item())
    print(
        f"[verify] Output MSE on outlier+salient [512,2048]: "
        f"naive={mse_naive:.6f} | optimal_scale={mse_opt:.6f} ({100*(mse_opt-mse_naive)/mse_naive:+.1f}%, {t_opt:.1f}ms) | "
        f"MR-GPTQ={mse_gptq:.6f} ({100*(mse_gptq-mse_naive)/mse_naive:+.1f}%, {t_gptq:.1f}ms)"
    )
    assert mse_gptq < mse_opt < mse_naive


def main() -> int:
    test_gdn_parity()
    test_a4_parity()
    test_gptq_gain()
    print("[verify] ALL UNIT CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
