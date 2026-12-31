# GameAsset-Infer `sparkrun` Recipe Registry

Curated `sparkrun` v2 recipes for running public Hugging Face `.infernix` checkpoints on NVIDIA DGX Spark (GB10 `sm_121a`) with [`ghcr.io/studie-tech/gameasset-infer:latest`](https://github.com/studie-tech/GameAsset-Infer/pkgs/container/gameasset-infer) (requires the `infernix` runtime from `spark-arena/sparkrun#355`).

## Usage

```bash
sparkrun registry add https://github.com/studie-tech/GameAsset-Infer.git --trust
sparkrun run @gameasset/qwen4-35b-a3b-nvfp4 --solo
```

Every recipe in this directory uses a public GHCR container image and public Hugging Face `.infernix` weights — no local builds or hardcoded `/models` paths.
