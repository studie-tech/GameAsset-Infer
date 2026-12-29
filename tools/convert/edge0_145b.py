"""Bit-exact converter from Edge0/Edge0-145B-NVFP4 (Strata latent MoE pack) to Infernix v3.

Reads:
  - model-skeleton.gguf   (dense Q8_0 / BF16 / F32 weights -> native q8_g32_fp16 / bf16 / fp32)
  - experts.bin           (48 x 512 NVFP4 experts [1792, 640] + 16B scale tail -> nvfp4_expert_rg16_v1)
  - latent_dense_q8.bin   (48 x {D [8*1792, 2560], U [8, 2560, 1792]} Q8_0 -> q8_g32_fp16)
  - labels.bin            (48 x 512 int32 group labels 0..7 -> int32 [512])
  - ple-fp8.gguf          (FP8 E4M3FN n-gram table + strata.ple.scale -> .ngram volume + bf16 scale)
  - tokenizer/chat_template.jinja + Qwen3.8-Flash-Next config/tokenizer metadata

Zero re-quantization of any dense, latent D/U, routed NVFP4 expert, or PLE n-gram weight!
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch

from tools.artifact.codecs.ggml import GGUF_BF16, GGUF_F16, GGUF_F32, GGUF_Q8_0, decode_q8_0
from tools.artifact.codecs.nvfp4_expert import encode_nvfp4_expert_bank
from tools.artifact.layouts import expert_bank_geometry
from tools.flash_next.ngram import head_tables, layer_multipliers

from . import qwen4_exp, qwen4_exp_gguf
from .methods import PrepareRequest, PreparedMethod, cast_direct, import_encoded
from .model import Model, Parameter
from .pipeline import DEFAULT_MAX_BUFFERED_BYTES, convert
from .recipe import Recipe
from .resources import load_resources
from .screen import add_screen_heads
from .sources.gguf_logical import ggml_or_plain, head_rows, permute_vector, plain, value_head_columns
from .sources.gguf_raw import GgufStore
from .sources.logical import EncodedRows, LogicalSource, select_rows, transpose_source
from .sources.safetensors import SafetensorsSource

EXPERT_HIDDEN = 1792
EXPERT_INTER = 640
LATENT_GROUPS = 8
EXPERT_RECORD_STRATA_BYTES = 1_935_376  # 3 * 645_120 + 16-byte {s_gate, s_up, s_down, 0} tail
MATRIX_BYTES = 645_120  # 640*(1792/64)*36 == 1792*(640/64)*36


# ---------------------------------------------------------------------------- bit-exact sources


class Edge0ExpertBankSource:
    """One layer's 512 NVFP4 experts [1792, 640] from strata experts.bin."""

    def __init__(self, mm: np.memmap, layer: int, shape: tuple[int, int, int]):
        self.mm = mm
        self.layer = layer
        self.shape = shape
        self.label = f"experts.bin:layer{layer}"
        self.read_encoded = None

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise ValueError(f"{self.label}: imported bit-exactly via import_edge0_expert_bank")


def _repack_ggml_nvfp4(raw: np.ndarray, rows: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GGML type-40 NVFP4 [C, rows*(k/64)*36] -> ModelOpt packed codes [C, rows, k/2], scales [C, rows, k/16].

    In GGML block_nvfp4 (64 vals = 36 B = 4 UE4M3 scales + 32 nibble bytes):
      - Within each 16-elem sub-block s (8 bytes): byte j low nibble = elem j (0..7), high nibble = elem j+8 (8..15).
      - ggml_ue4m3_to_fp32(0x7F) == 0.0 -> map any 0x7F scale byte to 0x00 for E4M3FN finite-scale check.
    ModelOpt / Infernix nvfp4_expert_rg16_v1 expects even elem in low nibble, odd elem in high nibble.
    """
    c = raw.shape[0]
    blocks = raw.reshape(c, rows, k // 64, 36)
    scales = blocks[..., :4].reshape(c, rows, k // 16).copy()
    if (scales == 0x7F).any():
        scales[scales == 0x7F] = 0
    qs = blocks[..., 4:].reshape(c, rows, k // 16, 8)
    lo = qs & 0x0F
    hi = qs >> 4
    unpacked = np.concatenate((lo, hi), axis=-1)  # [c, rows, k//16, 16] in exact 0..15 order
    packed = (unpacked[..., 0::2] | (unpacked[..., 1::2] << 4)).reshape(c, rows, k // 2)
    return torch.from_numpy(np.ascontiguousarray(packed)), torch.from_numpy(np.ascontiguousarray(scales))


def import_edge0_expert_bank(request: PrepareRequest) -> PreparedMethod:
    if request.target.format != "nvfp4_mul" or request.target.layout != "nvfp4_expert_rg16_v1":
        raise ValueError("import_edge0_expert_bank requires nvfp4_mul / nvfp4_expert_rg16_v1")
    source = request.inputs[0].source
    if not isinstance(source, Edge0ExpertBankSource):
        raise ValueError("import_edge0_expert_bank requires Edge0ExpertBankSource")
    experts, hidden, inter = source.shape
    geometry = expert_bank_geometry("nvfp4_mul", source.shape)
    chunk = 32

    def produce(output):
        layer_base = source.layer * experts * EXPERT_RECORD_STRATA_BYTES
        all_mult = []
        for first in range(0, experts, chunk):
            count = min(chunk, experts - first)
            off = layer_base + first * EXPERT_RECORD_STRATA_BYTES
            blob = np.asarray(source.mm[off : off + count * EXPERT_RECORD_STRATA_BYTES]).reshape(
                count, EXPERT_RECORD_STRATA_BYTES
            )
            gc, gs = _repack_ggml_nvfp4(blob[:, :MATRIX_BYTES], inter, hidden)
            uc, us = _repack_ggml_nvfp4(blob[:, MATRIX_BYTES : 2 * MATRIX_BYTES], inter, hidden)
            dc, ds = _repack_ggml_nvfp4(blob[:, 2 * MATRIX_BYTES : 3 * MATRIX_BYTES], hidden, inter)
            tail = np.ascontiguousarray(blob[:, 3 * MATRIX_BYTES :]).view("<f4").reshape(count, 4)
            mult = torch.from_numpy(np.ascontiguousarray(tail[:, :3]))
            part = encode_nvfp4_expert_bank(gc, gs, uc, us, dc, ds, mult, (count, hidden, inter))
            output.write_bytes(first * geometry.record_stride, memoryview(part)[: count * geometry.record_stride])
            all_mult.append(mult)
        plane = torch.cat(all_mult, dim=0).contiguous()
        output.write_bytes(geometry.multiplier_offset, plane.numpy().tobytes())

    return request.job(produce=produce)


def latent_down_source(mm: np.memmap, layer: int, hidden: int, latent_dim: int, groups: int) -> LogicalSource:
    """D_q8 [groups*latent_dim, hidden] -> bit-exact q8_g32_fp16."""
    n = groups * latent_dim
    k = hidden
    row_bytes = (k // 32) * 34
    d_bytes = n * row_bytes
    u_bytes = groups * hidden * (latent_dim // 32) * 34
    base = layer * (d_bytes + u_bytes)

    def encoded(begin: int, end: int) -> EncodedRows:
        raw = np.ascontiguousarray(mm[base + begin * row_bytes : base + end * row_bytes]).reshape(end - begin, row_bytes)
        codes, scales = decode_q8_0(raw, end - begin, k)
        if (codes == -128).any():
            raise ValueError(f"latent_down L{layer}: Q8_0 code -128 unsupported")
        return EncodedRows(
            "q8_g32_fp16",
            torch.from_numpy(codes.copy()).reshape(end - begin, k // 32, 32),
            torch.from_numpy(scales.copy()).view(torch.float16),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        r0, r1 = begin // k, -(-end // k)
        rows = encoded(r0, r1)
        v = (rows.codes.to(torch.float64) * rows.scales.to(torch.float64)[..., None]).reshape(-1)
        s = begin - r0 * k
        return v[s : s + end - begin]

    return LogicalSource((n, k), f"latent_dense_q8.bin:L{layer}.D", values, encoded)


def latent_up_source(mm: np.memmap, layer: int, hidden: int, latent_dim: int, groups: int) -> LogicalSource:
    """U_q8 [groups, hidden, latent_dim] block-transposed -> U_cat [hidden, groups*latent_dim] bit-exact q8_g32_fp16."""
    n = hidden
    k = groups * latent_dim
    d_bytes = groups * latent_dim * (hidden // 32) * 34
    u_row_blocks = latent_dim // 32
    u_row_bytes = u_row_blocks * 34
    u_bytes = groups * hidden * u_row_bytes
    u_base = layer * (d_bytes + u_bytes) + d_bytes
    u_view = mm[u_base : u_base + u_bytes].reshape(groups, hidden, u_row_bytes)

    def encoded(begin: int, end: int) -> EncodedRows:
        # [groups, end-begin, u_row_bytes] -> [end-begin, groups * u_row_bytes]
        sub = np.ascontiguousarray(u_view[:, begin:end, :].transpose(1, 0, 2)).reshape(end - begin, groups * u_row_bytes)
        codes, scales = decode_q8_0(sub, end - begin, k)
        if (codes == -128).any():
            raise ValueError(f"latent_up L{layer}: Q8_0 code -128 unsupported")
        return EncodedRows(
            "q8_g32_fp16",
            torch.from_numpy(codes.copy()).reshape(end - begin, k // 32, 32),
            torch.from_numpy(scales.copy()).view(torch.float16),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        r0, r1 = begin // k, -(-end // k)
        rows = encoded(r0, r1)
        v = (rows.codes.to(torch.float64) * rows.scales.to(torch.float64)[..., None]).reshape(-1)
        s = begin - r0 * k
        return v[s : s + end - begin]

    return LogicalSource((n, k), f"latent_dense_q8.bin:L{layer}.U_cat", values, encoded)


def static_tensor_source(tensor: torch.Tensor, label: str) -> LogicalSource:
    flat = tensor.contiguous().reshape(-1)

    def read(begin: int, end: int) -> torch.Tensor:
        return flat[begin:end]

    return LogicalSource(tuple(tensor.shape), label, read)


def plain_flexible(store: GgufStore, name: str, shape: tuple[int, ...], *, minus_one: bool = False) -> tuple[LogicalSource, str]:
    """Read F32/F16/BF16 tensor; return (source, 'bf16' if exact in bf16 else 'fp32')."""
    t = store.tensor(name)
    if t.ggml_type not in (GGUF_F32, GGUF_F16, GGUF_BF16):
        raise ValueError(f"{name}: expected F32/F16/BF16, got ggml_type={t.ggml_type}")
    v = torch.from_numpy(store.plain(name).reshape(-1).astype(np.float64))
    if minus_one:
        v = v - 1.0
    exact_bf16 = torch.equal(v.to(torch.bfloat16).to(torch.float64), v)
    dtype_str = "bf16" if exact_bf16 else "fp32"

    def read(begin: int, end: int) -> torch.Tensor:
        return v[begin:end]

    return LogicalSource(tuple(shape), f"{store.path}:{name}" + (" - 1" if minus_one else ""), read), dtype_str


# ---------------------------------------------------------------------------- PLE FP8 GGUF -> .ngram


def parse_ple_fp8_gguf(path: Path) -> tuple[float, int, int, int]:
    """Return (scale_f32, rows, row_bytes, data_offset) from strata ple-fp8.gguf."""
    with path.open("rb") as f:
        head = f.read(1 << 20)
    off = 0

    def take(fmt):
        nonlocal off
        s = struct.calcsize(fmt)
        v = struct.unpack_from(fmt, head, off)
        off += s
        return v[0] if len(v) == 1 else v

    def rstr():
        nonlocal off
        n = take("<Q")
        s = head[off : off + n].decode("utf-8")
        off += n
        return s

    sc = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rval(k):
        nonlocal off
        if k in sc:
            return take(sc[k])
        if k == 8:
            return rstr()
        if k == 9:
            ik, cnt = take("<I"), take("<Q")
            if ik in sc and ik != 7:
                off += struct.calcsize(sc[ik]) * cnt
                return None
            return [rval(ik) for _ in range(cnt)]
        raise ValueError(f"unknown gguf kv type {k}")

    if take("4s") != b"GGUF":
        raise ValueError(f"{path}: not GGUF")
    ver = take("<I")
    if ver != 3:
        raise ValueError(f"{path}: unsupported GGUF version {ver}")
    n_tensors, n_kv = take("<Q"), take("<Q")
    meta = {}
    for _ in range(n_kv):
        k = rstr()
        meta[k] = rval(take("<I"))
    if meta.get("strata.ple.format") != "f8_e4m3":
        raise ValueError(f"{path}: expected strata.ple.format=f8_e4m3, got {meta.get('strata.ple.format')!r}")
    scale = float(meta["strata.ple.scale"])
    infos = []
    for _ in range(n_tensors):
        name = rstr()
        nd = take("<I")
        dims = tuple(take("<Q") for _ in range(nd))
        kind = take("<I")
        toff = take("<Q")
        infos.append((name, dims, kind, toff))
    alignment = int(meta.get("general.alignment", 32))
    data_start = (off + alignment - 1) // alignment * alignment
    for name, dims, kind, toff in infos:
        if name == "per_layer_token_embd.weight":
            if kind != 24 or len(dims) != 2:  # GGML_TYPE_I8 == 24
                raise ValueError(f"{path}: unexpected tensor kind={kind}, dims={dims}")
            return scale, int(dims[1]), int(dims[0]), data_start + int(toff)
    raise ValueError(f"{path}: per_layer_token_embd.weight not found")


def write_ple_fp8_ngram_volume(ple_path: Path, out_path: Path, volume_id: bytes) -> tuple[dict, float]:
    """Stream raw FP8 rows from ple-fp8.gguf into an Infernix NINFERNG volume."""
    scale, rows, row_bytes, data_offset = parse_ple_fp8_gguf(ple_path)
    geometry = qwen4_exp.ngram_geometry(rows, row_bytes)
    per_block = geometry["rows_per_block"]
    if out_path.exists():
        raise FileExistsError(f"n-gram volume already exists: {out_path}")
    bf16_scale_bits = qwen4_exp.bf16_bits(torch.tensor(scale, dtype=torch.bfloat16))
    header = qwen4_exp.NGRAM_HEADER.pack(
        qwen4_exp.NGRAM_MAGIC,
        qwen4_exp.NGRAM_VERSION,
        qwen4_exp.NGRAM_BLOCK_BYTES,
        rows,
        row_bytes,
        per_block,
        qwen4_exp.NGRAM_BLOCK_BYTES,
        geometry["blocks"],
        volume_id,
    ) + qwen4_exp.NGRAM_SCALE.pack(bf16_scale_bits)
    tmp = out_path.with_name(out_path.name + ".tmp")
    batch_blocks = 16384  # 64 MiB output blocks per write
    batch_rows = batch_blocks * per_block
    t0 = time.monotonic()
    try:
        with ple_path.open("rb") as src, tmp.open("xb") as dst:
            dst.write(header + bytes(qwen4_exp.NGRAM_BLOCK_BYTES - len(header)))
            src.seek(data_offset)
            remaining = rows
            written_blocks = 0
            out_buf = np.zeros((batch_blocks, qwen4_exp.NGRAM_BLOCK_BYTES), dtype=np.uint8)
            while remaining > 0:
                take_rows = min(remaining, batch_rows)
                raw = src.read(take_rows * row_bytes)
                if len(raw) != take_rows * row_bytes:
                    raise ValueError(f"{ple_path}: truncated PLE table")
                whole = take_rows // per_block
                rem = take_rows % per_block
                if whole > 0:
                    view = out_buf[:whole]
                    view[:, : per_block * row_bytes] = np.frombuffer(
                        raw, dtype=np.uint8, count=whole * per_block * row_bytes
                    ).reshape(whole, per_block * row_bytes)
                    dst.write(memoryview(view))
                    written_blocks += whole
                if rem > 0:
                    last = np.zeros(qwen4_exp.NGRAM_BLOCK_BYTES, dtype=np.uint8)
                    last[: rem * row_bytes] = np.frombuffer(
                        raw, dtype=np.uint8, offset=whole * per_block * row_bytes, count=rem * row_bytes
                    )
                    dst.write(memoryview(last))
                    written_blocks += 1
                remaining -= take_rows
                if written_blocks % (batch_blocks * 16) == 0 or remaining == 0:
                    pct = 100.0 * (rows - remaining) / rows
                    print(
                        f"  ngram volume: {pct:5.1f}% ({written_blocks}/{geometry['blocks']} blocks, {time.monotonic()-t0:.1f}s)",
                        flush=True,
                    )
        if tmp.stat().st_size != geometry["file_bytes"]:
            raise ValueError(f"ngram size {tmp.stat().st_size} != expected {geometry['file_bytes']}")
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return geometry, scale


# ---------------------------------------------------------------------------- model & recipe builder


def build_edge0_model(
    qwen_meta: Path,
    raw_dir: Path,
    *,
    volume_id: bytes,
    ple_scale: float,
    ple_rows: int,
    ple_row_bytes: int,
) -> tuple[Model, GgufStore, np.memmap, np.memmap]:
    base = SafetensorsSource(qwen_meta)
    store = GgufStore([raw_dir / "model-skeleton.gguf"])
    experts_mm = np.memmap(raw_dir / "experts.bin", dtype=np.uint8, mode="r")
    latent_du_mm = np.memmap(raw_dir / "latent_dense_q8.bin", dtype=np.uint8, mode="r")
    labels = np.fromfile(raw_dir / "labels.bin", dtype="<i4")

    raw_cfg = dict(base.config)
    text_raw = dict(raw_cfg.get("text_config", raw_cfg))
    text_raw.pop("ple_embedding_dtype", None)
    if "text_config" in raw_cfg:
        raw_cfg["text_config"] = text_raw
    else:
        raw_cfg = text_raw
    config = qwen4_exp.text_config(raw_cfg, mtp=False)
    qwen4_exp_gguf._metadata_checks(store, config, ple_rows)
    config["gdn_output_order"] = "ggml_tiled"
    config["gdn_a"] = "direct"
    config["moe_latent_dim"] = EXPERT_HIDDEN
    config["moe_latent_groups"] = LATENT_GROUPS
    config["ngram_table"] = {
        "format": "fp8_e4m3fn",
        **qwen4_exp.ngram_geometry(ple_rows, ple_row_bytes),
        "volume_id": volume_id.hex(),
    }

    layers = config["num_hidden_layers"]
    n_exp = config["num_experts"]
    if labels.shape != (layers * n_exp,):
        raise ValueError(f"labels.bin shape {labels.shape} != ({layers * n_exp},)")
    labels_2d = labels.reshape(layers, n_exp)

    overrides = {}
    edge0_chat = raw_dir / "tokenizer" / "chat_template.jinja"
    if edge0_chat.exists():
        overrides["chat_template.jinja"] = edge0_chat
    refs, resources, count, special = load_resources(
        qwen_meta,
        vocab_size=config["vocab_size"],
        vision_config=None,
        overrides=overrides,
        model_family="qwen4_exp",
    )
    records = {"text": {"config": config, "resources": refs["text"]}}
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)

    h, v = config["hidden_size"], config["vocab_size"]
    ir, shared = config["moe_intermediate_size"], config["shared_expert_intermediate_size"]

    def add_param(name, source, *, inputs=(), direct="bf16"):
        model.add(Parameter(name, tuple(source.shape), source, None, tuple(inputs), direct, residency="text"))

    def add_matrix(name, tensor_name, shape, *, inputs=()):
        add_param(name, ggml_or_plain(store, tensor_name, shape), inputs=inputs)

    def add_norm(name, tensor_name, shape, *, minus_one=True):
        src, dtype_str = plain_flexible(store, tensor_name, shape, minus_one=minus_one)
        add_param(name, src, direct=dtype_str)

    def add_hc(prefix, gguf_prefix, *, combine=True):
        width, rank = config["hc_count"] * h, config["hc_lowrank"]
        add_norm(prefix + "norm", gguf_prefix + "norm.weight", (width,), minus_one=True)
        add_matrix(prefix + "down", gguf_prefix + "down.weight", (rank, width), inputs=(prefix + "input",))
        add_matrix(prefix + "up", gguf_prefix + "up.weight", (width, rank), inputs=(prefix + "mix_activation",))
        if combine:
            add_matrix(prefix + "inject", gguf_prefix + "inject.weight", (config["hc_count"], width), inputs=(prefix + "input",))
            model.packing_groups.append((prefix + "down", prefix + "inject"))

    # Token embedding (Q8_0 in skeleton -> dequantize losslessly to BF16 since qwen4_exp requires BF16/IQ4_XS)
    add_matrix("text/token_embedding", "token_embd.weight", (v, h))
    # Output head (Q8_0 -> native q8_g32_fp16!)
    add_matrix("text/output_head", "output.weight", (v, h), inputs=("text/final_hidden",))
    add_hc("text/final_mixer/", "output_hc_", combine=False)

    (ple_layer,) = config["ple_layer_ids"]
    for i, kind in enumerate(config["layer_types"]):
        prefix, blk = f"text/layers/{i}/", f"blk.{i}."
        if i + 1 == ple_layer:
            width, dim = config["hc_count"] * h, config["ple_embed_dim"]
            p, embeddings = prefix + "ple/", prefix + "ple/embeddings"
            add_matrix(p + "key_projection", blk + "ple_key.weight", (width, dim), inputs=(embeddings,))
            add_matrix(p + "value_projection", blk + "ple_value.weight", (h, dim), inputs=(embeddings,))
            model.packing_groups.append((p + "key_projection", p + "value_projection"))
            for role, tname in (("key_norm", "ple_norm_key"), ("query_norm", "ple_norm_query"), ("conv_norm", "ple_norm_conv")):
                add_norm(p + role, blk + tname + ".weight", (width,), minus_one=True)
            taps = config["ple_conv_kernel_size"]
            conv = plain(store, blk + "ple_conv1d.weight", (width, taps), bf16_exact=False)
            add_param(p + "convolution", transpose_source(conv, (1, 0), (taps, width)), direct="bf16")
            add_param(p + "ngram_scale", static_tensor_source(torch.tensor([ple_scale], dtype=torch.bfloat16), "ple_scale"), direct="bf16")

        add_hc(prefix + "attn_hc/", blk + "hc_attn_")
        if kind == "full_attention":
            d = config["head_dim"]
            heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
            q_w, k_w = heads * d, kv * d
            p, inputs = prefix + "attention/", (prefix + "mixer_input",)
            fused = ggml_or_plain(store, blk + "attn_q.weight", (2 * q_w, h))
            for role, gate in (("query", False), ("gate", True)):
                ranges = tuple((head * 2 * d + int(gate) * d, head * 2 * d + (int(gate) + 1) * d) for head in range(heads))
                add_param(p + role, select_rows(fused, ranges), inputs=inputs)
            add_matrix(p + "key", blk + "attn_k.weight", (k_w, h), inputs=inputs)
            add_matrix(p + "value", blk + "attn_v.weight", (k_w, h), inputs=inputs)
            iq = config["indexer_n_heads"] * config["indexer_head_dim"]
            add_matrix(p + "index_query", blk + "indexer.q_proj.weight", (iq, h), inputs=inputs)
            add_matrix(p + "index_key", blk + "indexer.k_proj.weight", (config["indexer_head_dim"], h), inputs=inputs)
            for role, tname, width in (
                ("query_norm", "attn_q_norm.weight", d),
                ("key_norm", "attn_k_norm.weight", d),
                ("index_query_norm", "indexer.q_norm.weight", config["indexer_head_dim"]),
                ("index_key_norm", "indexer.k_norm.weight", config["indexer_head_dim"]),
            ):
                add_param(p + role, plain(store, blk + tname, (width,), minus_one=True, bf16_exact=False), direct="bf16")
            add_matrix(p + "output", blk + "attn_output.weight", (h, q_w), inputs=(p + "gated_output",))
            roles = ("query", "gate", "key", "value", "index_query", "index_key")
            model.packing_groups.extend(
                (tuple(p + r for r in roles), tuple(p + r for r in roles[:4]), (p + "query", p + "gate"), tuple(p + r for r in roles[4:]))
            )
        else:
            nk, dk = config["linear_num_key_heads"], config["linear_key_head_dim"]
            nv, dv = config["linear_num_value_heads"], config["linear_value_head_dim"]
            kg, vg, taps = nk * dk, nv * dv, config["linear_conv_kernel_dim"]
            channels = 2 * kg + vg
            p, inputs = prefix + "gdn/", (prefix + "mixer_input",)
            qkv = ggml_or_plain(store, blk + "attn_qkv.weight", (channels, h))
            add_param(p + "query", select_rows(qkv, ((0, kg),)), inputs=inputs)
            add_param(p + "key", select_rows(qkv, ((kg, 2 * kg),)), inputs=inputs)
            add_param(p + "value", head_rows(qkv, nv, dv, nk, row_offset=2 * kg), inputs=inputs)
            add_param(p + "z", head_rows(ggml_or_plain(store, blk + "attn_gate.weight", (vg, h)), nv, dv, nk), inputs=inputs)
            for role, tname in (("a_projection", "ssm_alpha.weight"), ("b_projection", "ssm_beta.weight")):
                add_param(p + role, head_rows(ggml_or_plain(store, blk + tname, (nv, h)), nv, 1, nk), inputs=inputs)
            add_param(p + "a", permute_vector(plain(store, blk + "ssm_a", (nv,), bf16_exact=False), nv, nk), direct="fp32")
            add_param(p + "dt_bias", permute_vector(plain(store, blk + "ssm_dt.bias", (nv,), bf16_exact=False), nv, nk), direct="fp32")
            conv = plain(store, blk + "ssm_conv1d.weight", (channels, taps), bf16_exact=False)
            conv = select_rows(
                conv,
                ((0, 2 * kg),)
                + tuple(
                    (
                        2 * kg + ((h_ % (nv // nk)) * nk + h_ // (nv // nk)) * dv,
                        2 * kg + ((h_ % (nv // nk)) * nk + h_ // (nv // nk)) * dv + dv,
                    )
                    for h_ in range(nv)
                ),
            )
            add_param(p + "convolution", transpose_source(conv, (1, 0), (taps, channels)), direct="bf16")
            add_param(p + "norm", plain(store, blk + "ssm_norm.weight", (dv,), bf16_exact=False), direct="bf16")
            add_param(p + "output", qwen4_exp_gguf.gdn_output(store, blk + "ssm_out.weight", (h, vg), nv, dv, nk), inputs=(p + "gated_output",))
            roles = [p + role for role in ("query", "key", "value", "z")]
            model.packing_groups.extend((tuple(roles), tuple(roles[:2]), tuple(roles[2:]), (p + "a_projection", p + "b_projection")))

        add_hc(prefix + "mlp_hc/", blk + "hc_ffn_")
        p, inputs = prefix + "moe/", (prefix + "ffn_input",)
        add_matrix(p + "router", blk + "ffn_gate_inp.weight", (n_exp, h), inputs=inputs)
        add_param(p + "shared_score", plain(store, blk + "ffn_gate_inp_shexp.weight", (1, h), bf16_exact=False), inputs=inputs)
        model.packing_groups.append((p + "router", p + "shared_score"))
        add_matrix(p + "shared/gate", blk + "ffn_gate_shexp.weight", (shared, h), inputs=inputs)
        add_matrix(p + "shared/up", blk + "ffn_up_shexp.weight", (shared, h), inputs=inputs)
        add_matrix(p + "shared/down", blk + "ffn_down_shexp.weight", (h, shared), inputs=(p + "shared/product",))
        model.packing_groups.append((p + "shared/gate", p + "shared/up"))
        # Latent D/U projections + expert labels + NVFP4 routed expert bank
        add_param(p + "latent_down", latent_down_source(latent_du_mm, i, h, EXPERT_HIDDEN, LATENT_GROUPS), inputs=inputs)
        add_param(p + "latent_up", latent_up_source(latent_du_mm, i, h, EXPERT_HIDDEN, LATENT_GROUPS), inputs=(p + "latent_combined",))
        add_param(
            p + "latent_labels",
            static_tensor_source(torch.from_numpy(labels_2d[i].copy()), f"labels.bin:L{i}"),
            direct="int32",
        )
        bank = Edge0ExpertBankSource(experts_mm, i, (n_exp, EXPERT_HIDDEN, ir))
        model.add(Parameter(p + "experts", (n_exp, EXPERT_HIDDEN, ir), bank, None, (p + "latent_input",), "nvfp4_mul", residency="text"))

    return model, store, experts_mm, latent_du_mm


def configure_edge0_recipe(model: Model, recipe: Recipe) -> None:
    for name, parameter in model.parameters.items():
        if not name.startswith("text/"):
            continue
        source = parameter.source
        if isinstance(source, Edge0ExpertBankSource):
            recipe.assign(
                name,
                format="nvfp4_mul",
                layout="nvfp4_expert_rg16_v1",
                method=import_edge0_expert_bank,
                activation_policy="A16Only",
            )
            recipe.group(name, shape=parameter.shape)
        elif name == "text/token_embedding":
            # qwen4_exp requires BF16 (or IQ4_XS) token embeddings; dequantize Q8_0 cleanly to BF16
            recipe.assign(name, format="bf16", method=cast_direct)
        elif getattr(source, "read_encoded", None) is not None:
            stored = source.read_encoded(0, 1).format
            if stored == "q8_g32_fp16":
                recipe.assign(name, format="q8_g32_fp16", method=import_encoded, activation_policy="A16Only")
            else:
                raise ValueError(f"{name}: unexpected encoded format {stored!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, required=True, help="Edge0/Edge0-145B-NVFP4 directory")
    ap.add_argument("--qwen-meta", type=Path, required=True, help="Qwen3.8-Flash-Next metadata/tokenizer directory")
    ap.add_argument("--out", type=Path, required=True, help="Output .infernix artifact path")
    ap.add_argument("--ngram-out", type=Path, help="Output .ngram volume path (default: OUT + '.ngram')")
    ap.add_argument("--ngram-reuse", type=Path, help="Reuse an existing .ngram volume (reads volume_id from header)")
    ap.add_argument("--screen-heads", action="store_true", help="Add 2-bit screen of output_head for screened-lm-head")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="Edge0/Edge0-145B-NVFP4")
    ap.add_argument("--max-file-bytes", type=int, default=64_000_000_000)
    args = ap.parse_args(argv)

    ple_path = args.raw_dir / "ple-fp8.gguf"
    ple_scale, ple_rows, ple_row_bytes, _ = parse_ple_fp8_gguf(ple_path)
    print(f"PLE FP8 table: rows={ple_rows}, row_bytes={ple_row_bytes}, scale={ple_scale}", flush=True)

    if args.ngram_reuse is not None:
        with args.ngram_reuse.open("rb") as f:
            hdr = qwen4_exp.NGRAM_HEADER.unpack(f.read(qwen4_exp.NGRAM_HEADER.size))
        volume_id = hdr[8]
        ngram_out = None
        print(f"Reusing existing ngram volume {args.ngram_reuse} (id={volume_id.hex()})", flush=True)
    else:
        ngram_out = args.ngram_out or Path(str(args.out) + ".ngram")
        if ngram_out.exists():
            raise FileExistsError(f"n-gram volume already exists: {ngram_out}")
        volume_id = os.urandom(16)

    with ExitStack():
        model, _store, _exp_mm, _du_mm = build_edge0_model(
            args.qwen_meta,
            args.raw_dir,
            volume_id=volume_id,
            ple_scale=ple_scale,
            ple_rows=ple_rows,
            ple_row_bytes=ple_row_bytes,
        )
        recipe = Recipe(model)
        configure_edge0_recipe(model, recipe)
        if args.screen_heads:
            add_screen_heads(recipe)

        t0 = time.monotonic()

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            if index % 25 == 0 or index + 1 == total or "experts" in label:
                print(
                    f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

        convert(
            model,
            recipe,
            args.out,
            device=args.device,
            max_file_bytes=args.max_file_bytes,
            max_buffered_bytes=DEFAULT_MAX_BUFFERED_BYTES,
            name=args.name,
            provenance={"source": "Edge0/Edge0-145B-NVFP4", "converter": "tools/convert/edge0_145b.py"},
            progress=progress,
        )
        print(f"Wrote artifact {args.out} in {time.monotonic()-t0:.1f}s", flush=True)

        if ngram_out is not None:
            print(f"Writing n-gram volume {ngram_out}...", flush=True)
            write_ple_fp8_ngram_volume(ple_path, ngram_out, volume_id)
            print(f"Wrote n-gram volume {ngram_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
