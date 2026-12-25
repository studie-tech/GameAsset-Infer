# GameAsset-Infer

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-16a34a?style=for-the-badge)](LICENSE)
[![Spark Arena](https://img.shields.io/badge/Spark%20Arena-Leaderboard%20Profile-76b900?style=for-the-badge)](https://spark-arena.com/mathias2)
[![GameAsset.dev](https://img.shields.io/badge/Powered%20By-GameAsset.dev-4f46e5?style=for-the-badge)](https://www.gameasset.dev)
[![TheNinja-RPG](https://img.shields.io/badge/Production%20Game-TheNinja--RPG-dc2626?style=for-the-badge)](https://www.theninja-rpg.com)
[![ReviewDuck.ai](https://img.shields.io/badge/AI%20Code%20Review-ReviewDuck.ai-f59e0b?style=for-the-badge)](https://www.reviewduck.ai)

**GameAsset-Infer** is an open-source, high-throughput **C++20 / CUDA** LLM inference engine tuned from first principles for **NVIDIA Blackwell** GPUs — spanning **DGX Spark (`NVIDIA GB10`, `sm_121a`)** and **B300 / GB300 (`sm_103a`)** — forked from [Infernix](https://github.com/Wallawalla47) and [NInfer](https://github.com/Neroued/ninfer) under the Apache 2.0 license.

Developed and maintained internally by **[GameAsset.dev](https://www.gameasset.dev)** (**Studie-Tech ApS**) to power our production Blackwell inference fleet alongside our open-source 3D texturing model **[GameAsset-Tex-4B](https://github.com/studie-tech/GameAsset-Tex-4B)**, our online RPG **[TheNinja-RPG](https://www.theninja-rpg.com)** ([GitHub](https://github.com/studie-tech/TheNinjaRPG)), and our AI code-review platform **[ReviewDuck.ai](https://www.reviewduck.ai)** ([Open-Review-Duck](https://github.com/studie-tech/open-review-duck)).

---

## Verified Blackwell Performance Highlights

All numbers below are measured on **unmodified public Hugging Face weights** with full quality / perplexity verification (`0-TV` lossless speculative verification and `llama-benchy` coherence checks).

### 1. NVIDIA DGX Spark (`GB10`, `sm_121a`, Single Node — 128 GB Unified LPDDR5X)
Model: [`eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) + stock [`DFlash2`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix), FP8 KV (`262K` context, `1.57M` KV capacity), clean 2-term W4A4 routed experts (`--expert-a4-activations`):

| Metric (`llama-benchy`) | `c=1` | `c=2` | `c=5` | `c=10` |
|---|---:|---:|---:|---:|
| **`tg128 @ d0`** | **212.4 tok/s** | **283.7 tok/s** | **434.7 tok/s** | **645.9 tok/s** (`697` peak) |
| **`tg128 @ d16384`** *(Spark Arena headline)* | **193.4 tok/s** | **251.9 tok/s** | **373.4 tok/s** | **557.1 tok/s** (`621` peak) |
| **`pp2048 @ d0`** | **7,624 tok/s** | **7,575 tok/s** | **7,597 tok/s** | **7,645 tok/s** |
| **`ctx_pp @ d16384..d100000`** | **8,702–8,996 tok/s** | **8,728–9,013 tok/s** | **8,749–9,028 tok/s** | **8,732–8,993 tok/s** |

### 2. NVIDIA B300 SXM6 / GB300 (`sm_103a`, Single GPU — 268 GB HBM3e)
Native `tcgen05` UMMA NVFP4/MXFP4 MoE kernels, pre-autotuned BF16/FP8/NVFP4 cuBLASLt paths with `N=264` 16-byte HC alignment, cached `(n, k, t, mode)` plan lookup, and variable-width packed prefill:

| Workload | `pp2048` (`c1` → `c128`) | `ctx_pp @ d16384` | `tg128 @ d0` (`c1` / `c10` / `c128`) | Quality (`infernix-perplexity`) |
|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B` (NVFP4 + DFlash2)** | **37.7k → 50.1k tok/s** (`50.8 ms` TTFT) | **51.0k tok/s** | **573 / 2,275 / 5,536 tok/s** (`7,020` peak) | **PPL `1.27799`**, `96.69%` top-1 (`fp8` KV) |
| **`NemoChonk-Flash-422B-A24B` (MXFP4/FP8 + MTP)** | **10.0k–13.1k tok/s** (packed prefill) | **11.5k+ tok/s** | **300+ (`c1`) / 1,000+ (`c10`) tok/s** | Verified lossless (`0-TV` MTP & DSA) |

---

## Key Engine Optimizations (On Top of Upstream Infernix)

- **GB10 (`sm_121a`) Kernel & Scheduler Stack**:
  - `FP16` GDN recurrent state with **Fused Lazy GDN Fold** and per-row `valid_columns` early-stop.
  - Weight-reusing dual-chunk `OMMA14` NVFP4 MoE (`7 blocks/SM`, zero register spills) + `INT8×INT8` Tensor Cores (`Q8A8` above threshold).
  - Exact `0-TV` tiered LM head (`m48–m80`, `64K` hot rows, live-column compaction) and heterogeneous per-row DFlash2 draft trimming + `0-TV` proposal temperature cap.
- **B300 / GB300 (`sm_103a`) Native Blackwell Ultra Backend**:
  - Native `tcgen05.mma` NVFP4 & MXFP4 MoE prefill and decode kernels with TMA multicast / `live_mask` compaction.
  - Autotuned BF16 / FP8 / NVFP4 cuBLASLt dispatch with `(n, k, t, mode)` plan caching and 16-byte alignment padding (`N=260 → 264`).
  - Lossless **multi-request variable-width packed prefill** with hoisted dense GEMMs and batched admission (`c=1..128`).
  - Batched sparse DSA decode and fused `uint4` FP8 quantization / wide-residual / norm kernels for `NemoChonkForCausalLM`.

---

## Supported Models

| Model | Architecture | Quantization / Artifact | Targets |
|---|---|---|---|
| **Qwen4-35B-A3B** | `Qwen4ExpForCausalLM` | [`eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix) + [`DFlash2`](https://huggingface.co/eugene-kamenev/Qwen4-35B-A3B-Dflash2-Infernix) | GB10, RTX 5090, B300/GB300 |
| **Qwen3.8-Flash-Next (180B)** | `Qwen4ExpForCausalLM` | [`eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ`](https://huggingface.co/eugene-kamenev/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-FastQ) | GB10 (1-Spark), B300/GB300 |
| **NemoChonk-Flash-422B-A24B** | `NemoChonkForCausalLM` | MXFP4/NVFP4/FP8 (`.infernix` + MTP + DSA) | B300 / GB300 (`268 GB+`) |
| **NemoChonk-Nano-95B-A7B-Preview** | `NemoChonkForCausalLM` | [`agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix`](https://huggingface.co/agostino-code/NemoChonk-Nano-95B-A7B-Preview-NVFP4-Infernix) | GB10 (1-Spark), B300/GB300 |
| **Qwen3.5 / Qwen3.6 / Qwen3.8** | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | Dense & MoE checkpoints ([`wallawalla47`](https://huggingface.co/wallawalla47)) | GB10, RTX 5090, B300/GB300 |
| **Inkling 2 Mini** | `Inkling2` | [`wallawalla47/Inkling-2-Mini-Infernix`](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) | GB10, RTX 5090 |

---

## Quick Start

### Prerequisites
Ubuntu 24.04 / 26.04 (`aarch64` for DGX Spark / GB300, or `x86_64` for B300 / RTX 5090), CUDA 13.0+, GCC 13.3+:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev
```

### Build

**DGX Spark (`GB10`, `sm_121a`):**
```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a
ninja -C build-native -j "$(nproc)" infernix-serve infernix_bench infernix-perplexity
```

**B300 / GB300 (`sm_103a`):**
```bash
cmake -B build-b300 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=103a
ninja -C build-b300 -j "$(nproc)" infernix-serve infernix_bench infernix-perplexity
```

**GeForce RTX 5090 (`sm_120a`, `x86_64`):**
```bash
sudo apt-get install -y libjpeg-turbo8-dev
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a
ninja -C build-native -j "$(nproc)" infernix-serve
```

### Serve (`Qwen4-35B-A3B` on DGX Spark GB10)

```bash
INFERNIX_EXPERTS_ON_GPU=1 \
INFERNIX_TIERED_LM_HEAD=1 \
INFERNIX_DRAFT_LM_HEAD_HOT_ONLY=1 \
INFERNIX_TIERED_HOT_ROWS=65536 \
INFERNIX_ADAPTIVE_GAMMA=1 \
INFERNIX_DFLASH_TRIM_W=1 \
INFERNIX_DEFERRED_GDN_FOLD=1 \
INFERNIX_OMMA_MAX16=1 \
INFERNIX_Q8_A8_MIN_TOKENS=48 \
INFERNIX_DRAFT_EXPERT_PRUNE=0.20 \
INFERNIX_DRAFT_TEMP_CAP=0.3 \
./build-native/apps/infernix-serve /path/to/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix \
  --model-id qwen4-35b-a3b \
  --ngram-volume /path/to/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram \
  --ngram-residency ram \
  --max-context 262144 --kv-capacity 1572864 --kv-dtype fp8 \
  --max-concurrency 10 --prefill-chunk 4096 --host-context-mib 16384 \
  --expert-a4-activations --a8-activations \
  --fast-path screened-lm-head --fast-path hc-i8-residual \
  --fast-path qsa-blk8-pool --fast-path fp16-gdn-state \
  --spec dflash2 --draft-model /path/to/Qwen4-35B-A3B-DFlash2-IncoAI-Infernix.infernix \
  --draft-tokens auto --ngram-draft-tokens 63 --ngram-min-match 8 \
  --host 0.0.0.0 --port 8000
```

Ready-to-use presets and TOML recipes live in [`presets/`](presets/README.md) and [`recipes/`](recipes/README.md) (including [`presets/nemochonk-flash-b300.sh`](presets/nemochonk-flash-b300.sh), [`presets/nemochonk-nano-fast.sh`](presets/nemochonk-nano-fast.sh), and [`presets/qwen3.8-fastq-262k-4lane-524k-pool.sh`](presets/qwen3.8-fastq-262k-4lane-524k-pool.sh)).

---

## About Studie-Tech ApS & Our Ecosystem

GameAsset-Infer is built for internal production workloads and shared openly with the NVIDIA DGX Spark & Blackwell developer community:

- **[GameAsset.dev](https://www.gameasset.dev)** — Production AI pipeline for 3D models, rigging, animation, and looping sprites for game developers (see also **[GameAsset-Tex-4B](https://github.com/studie-tech/GameAsset-Tex-4B)**).
- **[TheNinja-RPG](https://www.theninja-rpg.com)** — Long-running browser ninja RPG ([open-source Core 4](https://github.com/studie-tech/TheNinjaRPG)) utilizing our local AI asset and inference stack.
- **[ReviewDuck.ai](https://www.reviewduck.ai)** — Human-centric AI code & research review platform ([open-review-duck](https://github.com/studie-tech/open-review-duck)).
- **Spark Arena Benchmarks** — Follow our verified DGX Spark cluster benchmarks at **[spark-arena.com/mathias2](https://spark-arena.com/mathias2)** and on the **[NVIDIA Developer Forums](https://forums.developer.nvidia.com/u/nano.mathias)**.

---

## Documentation

- [CLI Guide](docs/cli.md) · [HTTP Serving & API Reference](docs/serving.md)
- [Serving Recipes](recipes/README.md) · [Launch Presets](presets/README.md)
- [Qwen3.8-Flash-Next Guide](docs/qwen3_8-flash-next.md) · [Weight Conversion Guide](docs/weight-conversion.md) · [Perplexity & Quality Evaluation](docs/perplexity.md)
- [Performance Overview](docs/performance.md) · [GB10 Optimization Roadmap](docs/gb10_roadmap.md) · [Engine Architecture](docs/maintainer/engine-architecture.md)

---

## Upstream Credits & License

Licensed under **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

Built on the outstanding work of:
- **[Infernix](https://github.com/Wallawalla47)** ([Wallawalla47](https://github.com/Wallawalla47)) — base engine, `.infernix` v3 container, hybrid prefix cache, and `Qwen3.8` / `Qwen4` / `NemoChonk` runtime
- **[NInfer](https://github.com/Neroued/ninfer)** ([Neroued](https://github.com/Neroued/ninfer)) — original C++/CUDA engine and artifact architecture
- **[Strata](https://github.com/Niko1221/Strata)** ([Niko1221](https://github.com/Niko1221/Strata)) — single-GPU `Qwen3.8-Flash-Next` execution
- [eugene-kamenev](https://huggingface.co/eugene-kamenev), [agostino-code](https://huggingface.co/agostino-code), [IST-DASLab](https://github.com/IST-DASLab) (`llmq`), HyperQuant, Four Over Six, Qwen, Mistral AI, and NVIDIA
