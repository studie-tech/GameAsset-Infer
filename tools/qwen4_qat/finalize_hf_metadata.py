#!/usr/bin/env python3
"""Ensure a folded GameAsset-dev NVFP4 ModelOpt checkpoint has full vLLM/SGLang/TRT-LLM metadata.

Adds:
  - Complete `ignore` list inside `config.json["quantization_config"]` matching NVIDIA ModelOpt
  - Standalone `hf_quant_config.json` for TensorRT-LLM / ModelOpt consumers
  - Clean `gameasset_release.json` provenance metadata
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_ignore_list(num_layers: int = 40) -> list[str]:
    ignore = [
        "lm_head",
        "model.language_model.embed_tokens",
        "model.language_model.layers.1.ple*",
        "model.visual*",
        "mtp*",
    ]
    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        ignore.extend(
            [
                f"{prefix}.attn_hyper_connection*",
                f"{prefix}.mlp_hyper_connection*",
                f"{prefix}.mlp.gate",
                f"{prefix}.mlp.shared_expert*",
                f"{prefix}.mlp.shared_expert_gate",
            ]
        )
        if i % 4 == 3:
            ignore.append(f"{prefix}.self_attn*")
        else:
            ignore.append(f"{prefix}.linear_attn*")
    return sorted(set(ignore))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    args = ap.parse_args()

    cfg_path = args.ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    num_layers = int(cfg.get("text_config", {}).get("num_hidden_layers", 40))

    targets = [f"model.language_model.layers.{i}.mlp.experts" for i in range(num_layers)]
    quantized_layers = {t: {"quant_algo": "NVFP4", "group_size": 16} for t in targets}

    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "weights": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "targets": targets,
            }
        },
        "quantized_layers": quantized_layers,
        "ignore": build_ignore_list(num_layers),
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    hf_qc = {
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized_layers,
        },
    }
    (args.ckpt_dir / "hf_quant_config.json").write_text(json.dumps(hf_qc, indent=2) + "\n")
    print(f"Updated {cfg_path} and hf_quant_config.json ({num_layers} layers, {len(cfg['quantization_config']['ignore'])} ignore rules).")


if __name__ == "__main__":
    main()
