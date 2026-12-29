"""Blackwell-exact NVFP4 quantization, Hessian-weighted scale search, MR-GPTQ, W4A4 input_scale
calibration, and Straight-Through Estimator (STE) fake-quantization for Qwen4-35B-A3B.

Matches both NVIDIA ModelOpt / vLLM / TensorRT-LLM safetensors format:
  - weight:         uint8 [N, K//2] (even K in low nibble; bit3=sign, bits2:0=E2M1 mag index)
  - weight_scale:   float8_e4m3fn [N, K//16] (non-negative finite 0x00..0x7E)
  - weight_scale_2: float32 scalar multiplier (W ≈ e2m1(c) * e4m3(s) * weight_scale_2)
  - input_scale:    float32 scalar multiplier (A ≈ e2m1(a) * e4m3(sa) * input_scale)

and GameAsset-Infer's `nvfp4_expert_rg16_v1` / `canon::quantize_a4_block` (design §16.2) bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

GROUP = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0

_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_FULL = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
# Positive finite E4M3FN byte values: 0x01..0x7E (126 values; 0x00 is 0.0, 0x7F is NaN).
_E4M3_POS_BYTES = torch.arange(1, 0x7F, dtype=torch.uint8)
_E4M3_POS_VALS_CPU = _E4M3_POS_BYTES.view(torch.float8_e4m3fn).to(torch.float32)

_DEVICE_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _const(device: torch.device) -> dict[str, torch.Tensor]:
    c = _DEVICE_CACHE.get(device)
    if c is None:
        c = {
            "e2m1_mags": torch.tensor(_E2M1_MAGS, dtype=torch.float32, device=device),
            "e2m1_full": torch.tensor(_E2M1_FULL, dtype=torch.float32, device=device),
            "e4m3_bytes": _E4M3_POS_BYTES.to(device),
            "e4m3_vals": _E4M3_POS_VALS_CPU.to(device),
        }
        _DEVICE_CACHE[device] = c
    return c


@dataclass
class Nvfp4Tensor:
    codes: torch.Tensor          # uint8 [N, K//2]
    scales: torch.Tensor         # uint8 [N, K//16] (view as float8_e4m3fn)
    weight_scale_2: torch.Tensor # float32 scalar
    input_scale: torch.Tensor | None = None  # float32 scalar


def e2m1_round_mag_fp32(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round nonnegative FP32 `a` to E2M1 magnitude code (int32 0..7) and value (FP32), ties to even."""
    c = _const(a.device)["e2m1_mags"]
    # Ties to even: 0.25->0(even), 0.75->2(1.0,even), 1.25->2(1.0,even), 1.75->4(2.0,even),
    # 2.5->4(2.0,even), 3.5->6(4.0,even), 5.0->6(4.0,even).
    code = torch.zeros_like(a, dtype=torch.int32)
    code = code + (a > 0.25).to(torch.int32)
    code = code + (a >= 0.75).to(torch.int32)
    code = code + (a > 1.25).to(torch.int32)
    code = code + (a >= 1.75).to(torch.int32)
    code = code + (a > 2.50).to(torch.int32)
    code = code + (a >= 3.50).to(torch.int32)
    code = code + (a > 5.00).to(torch.int32)
    return code, c[code]


def e2m1_round_signed_fp32(x: torch.Tensor) -> torch.Tensor:
    """Round signed FP32 `x` to E2M1 grid values, ties to even."""
    _, mag = e2m1_round_mag_fp32(x.abs())
    return torch.copysign(mag, x)


def dequantize_nvfp4(codes: torch.Tensor, scales: torch.Tensor, weight_scale_2: float | torch.Tensor,
                     dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact dequantization of ModelOpt NVFP4: e2m1(c) * e4m3(s) * weight_scale_2.
    Supports both 2D `[N, K//2]` (scalar ws2) AND 3D `[E, N, K//2]` (`ws2` shape `[E]`)."""
    orig_prefix = codes.shape[:-1]
    half_k = codes.shape[-1]
    c = _const(codes.device)["e2m1_full"]
    unpacked = torch.stack((codes & 0x0F, codes >> 4), dim=-1).reshape(*orig_prefix, half_k * 2).to(torch.int64)
    vals = c[unpacked]
    s_u8 = scales.view(torch.uint8)
    s_f32 = s_u8.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(GROUP, dim=-1)
    ws2 = torch.as_tensor(weight_scale_2, dtype=torch.float32, device=codes.device)
    while ws2.dim() < vals.dim():
        ws2 = ws2.unsqueeze(-1)
    out = vals * s_f32 * ws2
    return out.to(dtype)


def encode_nvfp4_with_scales(w: torch.Tensor, scale_u8: torch.Tensor, ws2: float) -> Nvfp4Tensor:
    """Pack FP32 matrix W [N, K] into ModelOpt NVFP4 using given E4M3FN scale bytes [N, K//16] and ws2."""
    n, k = w.shape
    g = w.to(torch.float32).reshape(n, k // GROUP, GROUP)
    s_f32 = scale_u8.view(torch.float8_e4m3fn).to(torch.float32)
    live = scale_u8 > 0
    step = torch.where(live, s_f32 * float(ws2), torch.ones_like(s_f32))
    norm = torch.clamp(g.abs() / step.unsqueeze(-1), max=E2M1_MAX)
    code, _ = e2m1_round_mag_fp32(norm)
    code = torch.where(live.unsqueeze(-1), code, torch.zeros_like(code))
    neg = (g < 0) & (code > 0)
    nibbles = (code | (neg.to(torch.int32) << 3)).to(torch.uint8).reshape(n, k)
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    return Nvfp4Tensor(
        codes=packed,
        scales=scale_u8.contiguous(),
        weight_scale_2=torch.tensor(float(ws2), dtype=torch.float32, device=w.device),
    )


def _e4m3_scale_search_body(
    mag: torch.Tensor,
    cand_steps: torch.Tensor,
    hw: torch.Tensor | None,
) -> torch.Tensor:
    """Fused-friendly error evaluation across C candidate steps: returns err [R, G, C]."""
    mag_e = mag.unsqueeze(-2)           # [R, G, 1, 16]
    steps = cand_steps.unsqueeze(-1)    # [R, G, C, 1]
    a = (mag_e / steps).clamp(max=E2M1_MAX)
    # Branchless E2M1 magnitude rounding (fuses into 1 Triton kernel under torch.compile!)
    q = torch.where(a <= 0.25, 0.0,
        torch.where(a < 0.75, 0.5,
        torch.where(a <= 1.25, 1.0,
        torch.where(a < 1.75, 1.5,
        torch.where(a <= 2.50, 2.0,
        torch.where(a < 3.50, 3.0,
        torch.where(a <= 5.00, 4.0, 6.0)))))))
    diff2 = (q * steps - mag_e).square()
    if hw is not None:
        diff2 = diff2 * hw.unsqueeze(-2)
    return diff2.sum(dim=-1)


try:
    _e4m3_scale_search_compiled = torch.compile(_e4m3_scale_search_body, dynamic=True)
except Exception:
    _e4m3_scale_search_compiled = _e4m3_scale_search_body


@torch.no_grad()
def best_e4m3_scales_weighted(
    w_groups: torch.Tensor,
    ws2: float,
    h_diag_groups: torch.Tensor | None = None,
    chunk_scales: int = 17,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton-compiled search over E4M3FN scales around maxabs per 16-element group,
    minimizing activation-weighted squared error: sum_{j=0..15} h_j * (w_j - q(w_j, s))^2."""
    device = w_groups.device
    const = _const(device)
    e4m3_bytes = const["e4m3_bytes"]
    e4m3_vals = const["e4m3_vals"]
    mag = w_groups.abs()  # [R, G, 16]

    if h_diag_groups is not None:
        hw = h_diag_groups.to(device=device, dtype=torch.float32)
        if hw.dim() == 2:
            hw = hw.unsqueeze(0)
    else:
        hw = None

    raw_scale = (mag.amax(dim=-1) / (E2M1_MAX * float(ws2))).clamp(max=E4M3_MAX)
    raw_idx = torch.searchsorted(e4m3_vals, raw_scale).clamp(0, 125)
    # 14 E4M3FN steps [-10..+3] covers ~0.40x..1.35x around maxabs in 1 fused Triton kernel!
    offsets = torch.arange(-10, 4, device=device, dtype=torch.int64)  # [14]
    cand_idx = (raw_idx.unsqueeze(-1) + offsets.view(1, 1, -1)).clamp(0, 125)  # [R, G, 9]
    cand_steps = e4m3_vals[cand_idx] * float(ws2)

    fn = _e4m3_scale_search_compiled if device.type == "cuda" else _e4m3_scale_search_body
    err = fn(mag, cand_steps, hw)  # [R, G, 9]
    best_err, arg = err.min(dim=-1)
    best_idx = torch.gather(cand_idx, -1, arg.unsqueeze(-1)).squeeze(-1)

    best_u8 = e4m3_bytes[best_idx]
    zero = mag.amax(dim=-1) == 0
    best_u8 = torch.where(zero, torch.zeros_like(best_u8), best_u8)
    best_err = torch.where(zero, torch.zeros_like(best_err), best_err)
    return best_u8, best_err


@torch.no_grad()
def quantize_nvfp4_optimal(
    w: torch.Tensor,
    h_diag: torch.Tensor | None = None,
    target_grid: tuple[float, ...] = (6.0, 5.0),
) -> tuple[Nvfp4Tensor, torch.Tensor, float]:
    """Quantize FP32/BF16 matrix W [N, K] to ModelOpt NVFP4 using optimal clipped global
    multiplier `weight_scale_2` + Hessian-weighted per-16-group E4M3FN scale search.

    Returns:
        (Nvfp4Tensor, dequantized_w [N, K] FP32, total_weighted_mse)
    """
    w_f32 = w.to(torch.float32)
    n, k = w_f32.shape
    assert k % GROUP == 0
    w_groups = w_f32.reshape(n, k // GROUP, GROUP)
    h_groups = h_diag.to(device=w.device, dtype=torch.float32).reshape(k // GROUP, GROUP) if h_diag is not None else None

    amax = float(w_f32.abs().max().item())
    if amax == 0.0 or not math.isfinite(amax):
        z_codes = torch.zeros((n, k // 2), dtype=torch.uint8, device=w.device)
        z_scales = torch.zeros((n, k // GROUP), dtype=torch.uint8, device=w.device)
        return Nvfp4Tensor(z_codes, z_scales, torch.tensor(1.0, dtype=torch.float32, device=w.device)), torch.zeros_like(w_f32), 0.0

    # Also test percentile-based amax for global ws2 in case 1 extreme outlier inflates ws2!
    # For ws2 = amax / (448 * target), lowering target raises ws2; clipping amax lowers ws2 so
    # all normal groups get finer E4M3FN exponent resolution!
    q9999 = float(torch.quantile(w_f32.abs().reshape(-1), 0.9999).item()) if w_f32.numel() <= 4_194_304 else amax
    ws2_candidates: list[float] = []
    for t in target_grid:
        ws2_candidates.append(amax / (E4M3_MAX * t))
    if q9999 > 0 and q9999 < 0.90 * amax:
        ws2_candidates.append(q9999 / (E4M3_MAX * E2M1_MAX))

    best_loss = float("inf")
    best_ws2 = ws2_candidates[0]
    best_scales = None
    for ws2 in ws2_candidates:
        if not (0.0 < ws2 < float("inf")):
            continue
        s_u8, err = best_e4m3_scales_weighted(w_groups, ws2, h_groups)
        loss = float(err.sum().item())
        if loss < best_loss:
            best_loss = loss
            best_ws2 = ws2
            best_scales = s_u8

    nv = encode_nvfp4_with_scales(w_f32, best_scales, best_ws2)
    dq = dequantize_nvfp4(nv.codes, nv.scales, nv.weight_scale_2, dtype=torch.float32)
    return nv, dq, best_loss


@torch.no_grad()
def factorize_hessian_for_gptq(H: torch.Tensor, damp_frac: float = 0.01) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute (H_damped, Hinv_U, dead_mask) once so gate_proj & up_proj share the same Cholesky!"""
    device = H.device
    k = H.shape[0]
    H_f = H.to(device=device, dtype=torch.float32).clone()
    diag = torch.diag(H_f)
    dead = diag <= 0
    if dead.any():
        H_f[dead, dead] = 1.0
    mean_diag = float(torch.diag(H_f).mean().item())
    damp = max(damp_frac * mean_diag, 1e-6)
    idx = torch.arange(k, device=device)
    H_f[idx, idx] += damp
    try:
        L = torch.linalg.cholesky(H_f)
        Hinv = torch.cholesky_inverse(L)
        Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H_f[idx, idx] += 10.0 * damp
        L = torch.linalg.cholesky(H_f)
        Hinv = torch.cholesky_inverse(L)
        Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
    return H_f, Hinv_U, dead


@torch.no_grad()
def quantize_nvfp4_gptq(
    w: torch.Tensor,
    H: torch.Tensor,
    damp_frac: float = 0.01,
    block_size: int = 128,
    target_grid: tuple[float, ...] = (6.0, 5.2, 4.5),
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[Nvfp4Tensor, torch.Tensor]:
    """Cholesky MR-GPTQ quantization to ModelOpt NVFP4 (group=16 aligned!).

    Uses full empirical input Hessian H = (1/N) X^T X [K, K] to propagate quantization error
    from each 16-column NVFP4 group to all remaining unquantized columns, while choosing
    the optimal Hessian-weighted E4M3FN group scale for every 16-element group.
    """
    device = w.device
    w_orig = w.to(torch.float32)
    n, k = w_orig.shape
    assert k % GROUP == 0 and block_size % GROUP == 0

    if precomputed is not None:
        H_f, Hinv_U, dead = precomputed
    else:
        H_f, Hinv_U, dead = factorize_hessian_for_gptq(H, damp_frac=damp_frac)
    if dead.any():
        w_orig = w_orig.clone()
        w_orig[:, dead] = 0.0

    h_diag = torch.diag(H_f).clamp_min(1e-8)

    # First select optimal global weight_scale_2 via fast Hessian-diagonal search
    nv0, _, _ = quantize_nvfp4_optimal(w_orig, h_diag=h_diag, target_grid=target_grid)
    ws2 = float(nv0.weight_scale_2.item())

    # Block-128 Cholesky MR-GPTQ: 1 batched E4M3 scale search + 1 triangular solve per 128-col block!
    # 8x-10x fewer CUDA launches than group-by-group loop with near-identical Hessian error compensation!
    W = w_orig.clone()
    Q = torch.zeros_like(W)
    all_scales = torch.zeros((n, k // GROUP), dtype=torch.uint8, device=device)

    for b0 in range(0, k, block_size):
        b1 = min(b0 + block_size, k)
        bw = b1 - b0
        g_cnt = bw // GROUP
        W_blk = W[:, b0:b1]
        w_g = W_blk.reshape(n, g_cnt, GROUP)
        h_g = h_diag[b0:b1].reshape(1, g_cnt, GROUP)
        s_u8, _ = best_e4m3_scales_weighted(w_g, ws2, h_g, chunk_scales=17)  # [N, g_cnt]
        all_scales[:, b0 // GROUP : b1 // GROUP] = s_u8

        s_f32 = s_u8.view(torch.float8_e4m3fn).to(torch.float32)  # [N, g_cnt]
        live = s_u8 > 0
        step = torch.where(live, s_f32 * ws2, torch.ones_like(s_f32)).unsqueeze(-1)  # [N, g_cnt, 1]
        norm = torch.clamp(w_g.abs() / step, max=E2M1_MAX)
        _, qm = e2m1_round_mag_fp32(norm)
        q_g = torch.where(live.unsqueeze(-1), torch.copysign(qm * step, w_g), torch.zeros_like(w_g))
        Q_blk = q_g.reshape(n, bw)
        Q[:, b0:b1] = Q_blk

        if b1 < k:
            Hinv_blk = Hinv_U[b0:b1, b0:b1]
            Err_blk = torch.linalg.solve_triangular(Hinv_blk.T, (W_blk - Q_blk).T, upper=False).T
            W[:, b1:] -= Err_blk @ Hinv_U[b0:b1, b1:]

    # Final exact pack of Q (which already lies on the exact E2M1 * E4M3 * ws2 grid!)
    nv_gptq = encode_nvfp4_with_scales(Q, all_scales, ws2)
    dq_gptq = dequantize_nvfp4(nv_gptq.codes, nv_gptq.scales, nv_gptq.weight_scale_2, dtype=torch.float32)

    # Safety check: if GPTQ ever worsens actual Hessian output error (e.g. tiny routed sample count),
    # fall back cleanly to nv0!
    diff_gptq = dq_gptq - w_orig
    diff_0 = dequantize_nvfp4(nv0.codes, nv0.scales, nv0.weight_scale_2, dtype=torch.float32) - w_orig
    err_gptq = float(((diff_gptq @ H_f) * diff_gptq).sum().item())
    err_0 = float(((diff_0 @ H_f) * diff_0).sum().item())
    if not math.isfinite(err_gptq) or err_gptq > err_0:
        return nv0, dequantize_nvfp4(nv0.codes, nv0.scales, nv0.weight_scale_2, dtype=torch.float32)
    return nv_gptq, dq_gptq


@torch.no_grad()
def calibrate_w4a4_input_scale(
    X: torch.Tensor,
    W_dq: torch.Tensor,
    W_ref: torch.Tensor | None = None,
    clip_grid: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.78),
) -> float:
    """Calibrate optimal ModelOpt FP32 `input_scale` for W4A4 activation quantization
    directly minimizing output error `||X @ W_ref.T - Q_A4(X, g) @ W_dq.T||_F^2`."""
    if X.numel() == 0:
        return 1.0 / (E2M1_MAX * E4M3_MAX)
    x_f = X.to(torch.bfloat16).to(torch.float32)
    amax = float(x_f.abs().max().item())
    if amax <= 0.0 or not math.isfinite(amax):
        return 1.0 / (E2M1_MAX * E4M3_MAX)

    w_t = W_dq.to(torch.float32).T
    y_ref = x_f @ (W_ref.to(torch.float32).T if W_ref is not None else w_t)

    # Also include 99.95% quantile in case one extreme activation spike ruins scale resolution
    q9995 = float(torch.quantile(x_f.abs().reshape(-1), 0.9995).item()) if x_f.numel() <= 4_194_304 else amax
    candidates = [amax * c / (E2M1_MAX * E4M3_MAX) for c in clip_grid]
    if q9995 > 0 and q9995 < 0.85 * amax:
        candidates.append(q9995 / (E2M1_MAX * E4M3_MAX))

    best_err = float("inf")
    best_g = candidates[0]
    for g in candidates:
        if not (0.0 < g < float("inf")):
            continue
        x_q = a4_fake_quant_fp32(x_f, g)
        err = float((x_q @ w_t - y_ref).square().mean().item())
        if err < best_err:
            best_err = err
            best_g = g
    return float(best_g)


def _a4_fake_quant_body(x_f32: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused-friendly exact Blackwell §16.2 A4 quantize+dequantize on [N, K//16, 16]."""
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    s = (amax / (6.0 * g)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    d = s * g
    safe_d = torch.where(s > 0, d, torch.ones_like(d))
    a = (x_f32 / safe_d).abs()
    q_mag = torch.where(a <= 0.25, 0.0,
            torch.where(a < 0.75, 0.5,
            torch.where(a <= 1.25, 1.0,
            torch.where(a < 1.75, 1.5,
            torch.where(a <= 2.50, 2.0,
            torch.where(a < 3.50, 3.0,
            torch.where(a <= 5.00, 4.0, 6.0)))))))
    q = torch.copysign(q_mag, x_f32) * d
    return torch.where(s > 0, q, torch.zeros_like(q))


try:
    _a4_fake_quant_compiled = torch.compile(_a4_fake_quant_body, dynamic=True)
except Exception:
    _a4_fake_quant_compiled = _a4_fake_quant_body


def a4_fake_quant_fp32(x: torch.Tensor, input_scale: float | torch.Tensor) -> torch.Tensor:
    """Exact Blackwell §16.2 A4 activation fake-quantization (Triton-fused on CUDA).
    Supports scalar `input_scale` OR per-row 1D `[M]` `input_scale` for batched MoE."""
    orig_shape = x.shape
    g = torch.as_tensor(input_scale, dtype=torch.float32, device=x.device)
    if g.dim() == 1:
        g = g.reshape(-1, 1, 1)
    v = x.to(torch.bfloat16).to(torch.float32).reshape(-1, orig_shape[-1] // GROUP, GROUP)
    fn = _a4_fake_quant_compiled if x.is_cuda else _a4_fake_quant_body
    return fn(v, g).reshape(orig_shape)


def a4_ste(x: torch.Tensor, input_scale: float | torch.Tensor) -> torch.Tensor:
    """Blackwell-exact A4 activation fake-quant with Straight-Through Estimator for W4A4 QAT."""
    with torch.no_grad():
        xq = a4_fake_quant_fp32(x, input_scale).to(x.dtype)
    return x + (xq - x).detach()


def _w4_fake_quant_body(g: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    g_amax = g.abs().amax(dim=-1, keepdim=True)
    s = (g_amax / (E2M1_MAX * s2)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    step = s * s2
    safe_step = torch.where(s > 0, step, torch.ones_like(step))
    a = (g / safe_step).abs()
    q_mag = torch.where(a <= 0.25, 0.0,
            torch.where(a < 0.75, 0.5,
            torch.where(a <= 1.25, 1.0,
            torch.where(a < 1.75, 1.5,
            torch.where(a <= 2.50, 2.0,
            torch.where(a < 3.50, 3.0,
            torch.where(a <= 5.00, 4.0, 6.0)))))))
    q = torch.copysign(q_mag, g) * step
    return torch.where(s > 0, q, torch.zeros_like(q))


try:
    _w4_fake_quant_compiled = torch.compile(_w4_fake_quant_body, dynamic=True)
except Exception:
    _w4_fake_quant_compiled = _w4_fake_quant_body


def w4_ste(w: torch.Tensor, ws2: torch.Tensor | float | None = None) -> torch.Tensor:
    """Blackwell-exact NVFP4 weight fake-quant with Straight-Through Estimator for QAT.
    Supports both 2D `[N, K]` (scalar ws2) AND 3D `[E, N, K]` (ws2 `[E]` or None) in ONE
    Triton-fused CUDA pass (15x faster for MoE QAT!)."""
    with torch.no_grad():
        orig_dtype = w.dtype
        orig_shape = w.shape
        wf = w.to(torch.float32)
        k = orig_shape[-1]
        g = wf.reshape(*orig_shape[:-1], k // GROUP, GROUP)
        if ws2 is None:
            amax = wf.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            s2 = (amax / (E4M3_MAX * E2M1_MAX)).unsqueeze(-1)
        else:
            s2 = torch.as_tensor(ws2, dtype=torch.float32, device=w.device).clamp_min(1e-12)
            while s2.dim() < g.dim():
                s2 = s2.unsqueeze(-1)
        fn = _w4_fake_quant_compiled if w.is_cuda else _w4_fake_quant_body
        wq = fn(g, s2).reshape(orig_shape).to(orig_dtype)
    return w + (wq - w).detach()
