"""Liquid AI LFM architecture adapter (LFM2 / LFM2.5, LFM3, LFM2.5-MoE, and LFM3-DFlash2).

Supports:
  - Lfm2ForCausalLM (model_type: "lfm2") — e.g. LiquidAI/LFM2.5-230M, LiquidAI/LFM2.5-350M
  - Lfm3ForCausalLM (model_type: "lfm3") — e.g. LiquidAI/LFM3-1.7B (+ optional DFlash2DraftLfm3)
  - Lfm2MoeForCausalLM (model_type: "lfm2_moe") — e.g. LiquidAI/LFM2.5-24B-A2B
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .model import Model, Parameter
from .qwen3_5 import _f32, _positive
from .resources import token_domain
from .sources.logical import transpose_source
from .sources.safetensors import SafetensorsSource, tensor_source

LFM_ARCHITECTURES = frozenset({
    "Lfm2ForCausalLM",
    "Lfm3ForCausalLM",
    "Lfm2MoeForCausalLM",
})

LFM_MODEL_TYPES = frozenset({
    "lfm2",
    "lfm3",
    "lfm2_moe",
})


def is_lfm(config: Mapping) -> bool:
    archs = config.get("architectures")
    mtype = config.get("model_type")
    if isinstance(archs, list) and len(archs) == 1 and archs[0] in LFM_ARCHITECTURES:
        return True
    return mtype in LFM_MODEL_TYPES


def _read_rope(raw: Mapping, layer_type: str, default_theta: float) -> tuple[float, float]:
    """Return (rope_theta, partial_rotary_factor) for a given attention layer type."""
    rp = raw.get("rope_parameters")
    if isinstance(rp, dict):
        if layer_type in rp and isinstance(rp[layer_type], dict):
            sub = rp[layer_type]
            theta = float(sub.get("rope_theta", default_theta))
            partial = float(sub.get("partial_rotary_factor", 1.0))
            return theta, partial
        if "rope_theta" in rp:
            theta = float(rp["rope_theta"])
            partial = float(rp.get("partial_rotary_factor", 1.0))
            return theta, partial
    theta = float(raw.get("rope_theta", default_theta))
    partial = float(raw.get("partial_rotary_factor", 1.0))
    return theta, partial


def text_config(raw: Mapping) -> dict:
    archs = raw.get("architectures")
    if not isinstance(archs, list) or len(archs) != 1 or archs[0] not in LFM_ARCHITECTURES:
        raise ValueError(f"unsupported LFM architecture {archs!r}")
    arch = archs[0]
    mtype = str(raw.get("model_type", ""))
    if mtype not in LFM_MODEL_TYPES:
        raise ValueError(f"unsupported LFM model_type {mtype!r}")

    hidden = _positive(raw.get("hidden_size"), "text.hidden_size")
    vocab = _positive(raw.get("vocab_size"), "text.vocab_size")
    layers = _positive(raw.get("num_hidden_layers"), "text.num_hidden_layers")
    max_pos = _positive(raw.get("max_position_embeddings"), "text.max_position_embeddings")
    heads = _positive(raw.get("num_attention_heads"), "text.num_attention_heads")
    kv_heads = _positive(raw.get("num_key_value_heads"), "text.num_key_value_heads")
    if heads % kv_heads != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    head_dim = int(raw.get("head_dim") or (hidden // heads))
    norm_eps = _f32(raw.get("norm_eps", raw.get("rms_norm_eps", 1e-5)), "text.norm_eps")
    conv_l_cache = _positive(raw.get("conv_L_cache", 3), "text.conv_L_cache")
    conv_bias = bool(raw.get("conv_bias", False))
    if conv_bias:
        raise ValueError("LFM conv_bias=true is not supported yet")
    tie_embeddings = bool(raw.get("tie_word_embeddings", True))
    use_sandwich_norm = bool(raw.get("use_sandwich_norm", False))
    sliding_window = int(raw.get("sliding_window") or 0)
    is_lfm3 = mtype == "lfm3"
    is_moe = mtype == "lfm2_moe"

    layer_types = raw.get("layer_types")
    if layer_types is None and isinstance(raw.get("full_attn_idxs"), list):
        full_set = set(int(i) for i in raw["full_attn_idxs"])
        layer_types = ["full_attention" if i in full_set else "conv" for i in range(layers)]
    if not isinstance(layer_types, list) or len(layer_types) != layers:
        raise ValueError(f"layer_types must have {layers} entries")
    for lt in layer_types:
        if lt not in ("conv", "full_attention", "sliding_attention"):
            raise ValueError(f"unsupported LFM layer_type {lt!r}")

    full_theta, full_partial = _read_rope(raw, "full_attention", 1_000_000.0)
    sw_theta, sw_partial = _read_rope(raw, "sliding_attention", 10_000.0)

    intermediate = int(raw.get("intermediate_size") or raw.get("block_ff_dim") or 0)

    cfg: dict = {
        "architectures": [arch],
        "model_type": mtype,
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": layers,
        "max_position_embeddings": max_pos,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate,
        "norm_eps": norm_eps,
        "conv_L_cache": conv_l_cache,
        "conv_bias": conv_bias,
        "tie_word_embeddings": tie_embeddings,
        "use_sandwich_norm": use_sandwich_norm,
        "has_attn_gate": is_lfm3,
        "sliding_window": sliding_window,
        "layer_types": list(layer_types),
        "rope_theta": full_theta,
        "partial_rotary_factor": full_partial,
        "sliding_rope_theta": sw_theta,
        "sliding_partial_rotary_factor": sw_partial,
        "bos_token_id": int(raw.get("bos_token_id", 1)),
        "eos_token_id": int(raw.get("eos_token_id", 7)),
        "pad_token_id": int(raw.get("pad_token_id", 0)),
    }
    if is_moe:
        cfg.update({
            "num_dense_layers": int(raw.get("num_dense_layers", 2)),
            "num_experts": _positive(raw.get("num_experts"), "text.num_experts"),
            "num_experts_per_tok": _positive(raw.get("num_experts_per_tok"), "text.num_experts_per_tok"),
            "moe_intermediate_size": _positive(raw.get("moe_intermediate_size"), "text.moe_intermediate_size"),
            "use_expert_bias": bool(raw.get("use_expert_bias", True)),
            "norm_topk_prob": bool(raw.get("norm_topk_prob", True)),
            "routed_scaling_factor": float(raw.get("routed_scaling_factor", 1.0)),
        })
    return cfg


def dflash2_config(raw: Mapping, text: Mapping) -> dict:
    if raw.get("architectures") != ["DFlash2DraftLfm3"] and raw.get("model_type") != "lfm3_dflash2_draft":
        raise ValueError(f"unsupported LFM DFlash2 drafter config: {raw.get('architectures')!r}")
    hidden = _positive(raw.get("hidden_size"), "dflash2.hidden_size")
    if hidden != text["hidden_size"]:
        raise ValueError("dflash2.hidden_size must match target hidden_size")
    target_layers = raw.get("target_layer_ids")
    if not isinstance(target_layers, list) or not target_layers:
        raise ValueError("dflash2.target_layer_ids must be a non-empty list")
    return {
        "architectures": ["DFlash2DraftLfm3"],
        "model_type": "lfm3_dflash2_draft",
        "hidden_size": hidden,
        "num_attention_heads": _positive(raw.get("num_attention_heads"), "dflash2.num_attention_heads"),
        "num_key_value_heads": _positive(raw.get("num_key_value_heads"), "dflash2.num_key_value_heads"),
        "head_dim": _positive(raw.get("head_dim"), "dflash2.head_dim"),
        "intermediate_size": _positive(raw.get("intermediate_size"), "dflash2.intermediate_size"),
        "num_hidden_layers": _positive(raw.get("num_hidden_layers"), "dflash2.num_hidden_layers"),
        "block_size": _positive(raw.get("block_size", 16), "dflash2.block_size"),
        "prediction_tokens": _positive(raw.get("prediction_tokens", 15), "dflash2.prediction_tokens"),
        "target_layer_ids": [int(x) for x in target_layers],
        "max_position_embeddings": _positive(raw.get("max_position_embeddings", 128000), "dflash2.max_pos"),
        "rope_theta": _f32(raw.get("rope_theta", 1_000_000.0), "dflash2.rope_theta"),
        "norm_eps": _f32(raw.get("norm_eps", 1e-5), "dflash2.norm_eps"),
        "conv_kernel_size": _positive(raw.get("conv_kernel_size", 2), "dflash2.conv_kernel_size"),
        "conv_group_size": _positive(raw.get("conv_group_size", 16), "dflash2.conv_group_size"),
        "selector_rank": _positive(raw.get("selector_rank", 256), "dflash2.selector_rank"),
        "selector_top_k": _positive(raw.get("selector_top_k", 16), "dflash2.selector_top_k"),
        "vocab_size": _positive(raw.get("vocab_size", text["vocab_size"]), "dflash2.vocab_size"),
        "rope_is_neox_style": bool(raw.get("rope_is_neox_style", False)),
    }


def _load_lfm_resources(root: Path, overrides: Mapping[str, Path], vocab_size: int):
    files: dict[str, bytes] = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        path = overrides.get(name) or (root / name)
        if not path.is_file():
            if name == "generation_config.json":
                files[name] = b"{}"
                continue
            raise ValueError(f"{root}: missing required LFM frontend resource {name}")
        files[name] = path.read_bytes()

    chat_path = overrides.get("chat_template.jinja") or (root / "chat_template.jinja")
    if chat_path.is_file():
        files["chat_template.jinja"] = chat_path.read_bytes()
    else:
        tc = json.loads(files["tokenizer_config.json"])
        tmpl = tc.get("chat_template", "")
        files["chat_template.jinja"] = tmpl.encode("utf-8")

    refs = {name: f"resource/text/{name}" for name in files}
    resources = {object_id: files[name] for name, object_id in refs.items()}
    tok_count, specials = token_domain(
        json.loads(files["tokenizer.json"]),
        json.loads(files["tokenizer_config.json"]),
        vocab_size,
    )
    return refs, resources, tok_count, specials


def _add_direct(model: Model, src: SafetensorsSource, logical: str, tensor_name: str, *, residency: str = "text", projection: bool = False):
    info = src.describe(tensor_name)
    if info.dtype not in ("BF16", "F32", "F16"):
        raise ValueError(f"{tensor_name}: expected BF16/F32/F16, got {info.dtype}")
    shape = tuple(info.shape)
    direct = "fp32" if info.dtype == "F32" else "bf16"
    model.add(
        Parameter(
            logical,
            shape,
            tensor_source(src, tensor_name, shape),
            inputs=(logical,) if projection else (),
            direct_format=direct,
            residency=residency,
        )
    )


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, Path] | None = None,
) -> Model:
    selected = tuple(components)
    if "text" not in selected or set(selected) - {"text", "dflash2"}:
        raise ValueError(f"LFM supports components text and optional dflash2, got {selected!r}")
    companions = companions or {}
    overrides = resource_overrides or {}

    cfg = text_config(base.config)
    refs, resources, tok_count, specials = _load_lfm_resources(base.root, overrides, cfg["vocab_size"])

    records: dict = {"text": {"config": cfg, "resources": refs}}
    if "dflash2" in selected:
        if "dflash2" not in companions:
            raise ValueError("dflash2 component requires --source dflash2=PATH")
        dsrc = companions["dflash2"]
        dcfg = dflash2_config(dsrc.config, cfg)
        records["dflash2"] = {"config": dcfg, "target": "text"}

    # Infer actual dense FFN intermediate size from layer 0 w1 if config omitted or used block_ff_dim
    w1_0_info = base.describe("model.layers.0.feed_forward.w1.weight")
    cfg["intermediate_size"] = int(w1_0_info.shape[0])

    model = Model(records, resources=resources, token_count=tok_count, special_token_ids=specials)

    is_lfm3 = cfg["model_type"] == "lfm3"
    is_moe = cfg["model_type"] == "lfm2_moe"
    num_dense = cfg.get("num_dense_layers", cfg["num_hidden_layers"]) if is_moe else cfg["num_hidden_layers"]
    use_sandwich = cfg["use_sandwich_norm"]
    conv_k = cfg["conv_L_cache"]

    _add_direct(model, base, "text/token_embedding", "model.embed_tokens.weight")
    _add_direct(model, base, "text/final_norm", "model.embedding_norm.weight")
    if not cfg["tie_word_embeddings"] and "lm_head.weight" in base.weight_map:
        _add_direct(model, base, "text/output_head", "lm_head.weight", projection=True)

    for i, lt in enumerate(cfg["layer_types"]):
        sp = f"model.layers.{i}."
        lp = f"text/layers/{i}/"
        _add_direct(model, base, lp + "operator_norm", sp + "operator_norm.weight")
        _add_direct(model, base, lp + "ffn_norm", sp + "ffn_norm.weight")
        if use_sandwich:
            _add_direct(model, base, lp + "post_operator_norm", sp + "post_operator_norm.weight")
            _add_direct(model, base, lp + "post_ffn_norm", sp + "post_ffn_norm.weight")

        if lt == "conv":
            _add_direct(model, base, lp + "conv/in_proj", sp + "conv.in_proj.weight", projection=True)
            _add_direct(model, base, lp + "conv/out_proj", sp + "conv.out_proj.weight", projection=True)
            # Transpose [H, 1, K] -> [K, H] tap-major for coalesced GPU loads
            cname = sp + "conv.conv.weight"
            cinfo = base.describe(cname)
            if len(cinfo.shape) != 3 or cinfo.shape[1] != 1 or cinfo.shape[2] != conv_k:
                raise ValueError(f"{cname}: expected [{cfg['hidden_size']}, 1, {conv_k}], got {cinfo.shape}")
            c_h = int(cinfo.shape[0])
            raw_conv = tensor_source(base, cname, (c_h, 1, conv_k))
            c_src = transpose_source(
                raw_conv,
                (2, 0, 1),
                (conv_k, c_h),
            )
            model.add(Parameter(lp + "conv/conv", (conv_k, c_h), c_src, direct_format="bf16", residency="text"))
        else:
            _add_direct(model, base, lp + "attention/q_proj", sp + "self_attn.q_proj.weight", projection=True)
            _add_direct(model, base, lp + "attention/k_proj", sp + "self_attn.k_proj.weight", projection=True)
            _add_direct(model, base, lp + "attention/v_proj", sp + "self_attn.v_proj.weight", projection=True)
            out_key = "self_attn.o_proj.weight" if is_lfm3 else "self_attn.out_proj.weight"
            qn_key = "self_attn.q_norm.weight" if is_lfm3 else "self_attn.q_layernorm.weight"
            kn_key = "self_attn.k_norm.weight" if is_lfm3 else "self_attn.k_layernorm.weight"
            _add_direct(model, base, lp + "attention/out_proj", sp + out_key, projection=True)
            _add_direct(model, base, lp + "attention/q_norm", sp + qn_key)
            _add_direct(model, base, lp + "attention/k_norm", sp + kn_key)
            if is_lfm3:
                _add_direct(model, base, lp + "attention/gate_proj", sp + "self_attn.gate_proj.weight")

        if is_moe and i >= num_dense:
            _add_direct(model, base, lp + "moe/gate", sp + "feed_forward.gate.weight")
            _add_direct(model, base, lp + "moe/expert_bias", sp + "feed_forward.expert_bias")
            for e in range(cfg["num_experts"]):
                ep = f"{lp}moe/experts/{e}/"
                sep = f"{sp}feed_forward.experts.{e}."
                _add_direct(model, base, ep + "w1", sep + "w1.weight", projection=True)
                _add_direct(model, base, ep + "w2", sep + "w2.weight", projection=True)
                _add_direct(model, base, ep + "w3", sep + "w3.weight", projection=True)
        else:
            _add_direct(model, base, lp + "mlp/w1", sp + "feed_forward.w1.weight", projection=True)
            _add_direct(model, base, lp + "mlp/w2", sp + "feed_forward.w2.weight", projection=True)
            _add_direct(model, base, lp + "mlp/w3", sp + "feed_forward.w3.weight", projection=True)

    if "dflash2" in selected:
        dsrc = companions["dflash2"]
        dcfg = records["dflash2"]["config"]
        _add_direct(model, dsrc, "dflash2/fc", "fc.weight", residency="dflash2", projection=True)
        _add_direct(model, dsrc, "dflash2/hidden_norm", "hidden_norm.weight", residency="dflash2")
        _add_direct(model, dsrc, "dflash2/norm", "norm.weight", residency="dflash2")
        _add_direct(model, dsrc, "dflash2/candidate_selector/hidden_projection", "candidate_selector.hidden_projection.weight", residency="dflash2")
        _add_direct(model, dsrc, "dflash2/candidate_selector/predecessor_codebook", "candidate_selector.predecessor_codebook", residency="dflash2")
        _add_direct(model, dsrc, "dflash2/candidate_selector/successor_codebook", "candidate_selector.successor_codebook", residency="dflash2")
        for i in range(dcfg["num_hidden_layers"]):
            sp = f"layers.{i}."
            lp = f"dflash2/layers/{i}/"
            _add_direct(model, dsrc, lp + "input_layernorm", sp + "input_layernorm.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "post_attention_layernorm", sp + "post_attention_layernorm.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "attention_conv/base_kernel", sp + "attention_conv.base_kernel", residency="dflash2")
            _add_direct(model, dsrc, lp + "attention_conv/kernel_projection", sp + "attention_conv.kernel_projection.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "mlp_conv/base_kernel", sp + "mlp_conv.base_kernel", residency="dflash2")
            _add_direct(model, dsrc, lp + "mlp_conv/kernel_projection", sp + "mlp_conv.kernel_projection.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "attention/q_proj", sp + "self_attn.q_proj.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "attention/k_proj", sp + "self_attn.k_proj.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "attention/v_proj", sp + "self_attn.v_proj.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "attention/out_proj", sp + "self_attn.out_proj.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "attention/q_norm", sp + "self_attn.q_layernorm.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "attention/k_norm", sp + "self_attn.k_layernorm.weight", residency="dflash2")
            _add_direct(model, dsrc, lp + "mlp/w1", sp + "mlp.w1.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "mlp/w2", sp + "mlp.w2.weight", residency="dflash2", projection=True)
            _add_direct(model, dsrc, lp + "mlp/w3", sp + "mlp.w3.weight", residency="dflash2", projection=True)

    return model
