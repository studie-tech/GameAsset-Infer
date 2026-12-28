# HyperFlare 4-Node DGX Spark (GB10) TP=4 Tooling & Empirical Notes

Maintained by Studie-Tech ApS ([GameAsset.dev](https://www.gameasset.dev), [TheNinja-RPG](https://www.theninja-rpg.com), [ReviewDuck.ai](https://www.reviewduck.ai)) alongside `GameAsset-Infer` (Blackwell SM121a/SM103a inference engine).

## Included Files

- `rounds-packed-tuner.patch` — Adds zero-quality-loss speculative packed-shape bounds (`FLARE_MAX_PACKED_B1/B2/B4/B16`, `FLARE_MIN_PACKED_B2`, `FLARE_ALPHA_B2`, `FLARE_ALPHA`, `FLARE_LOG_PACKED`) to `helios/src/scheduler/{rounds.rs,policy.rs}`. On 4-node GB10 `DeepSeek-V4.1-Flash-1214` (unmodified Native MXFP4 + DSpark), pruning suboptimal `b=2` packed shapes while keeping exact 0-TV speculative verification improves `c=2` decode throughput without altering sampling or output distribution.
- `deepseek41-dfly2-fixes.patch` — Fixes three upstream `hyperflare-recipes` bugs encountered when exporting `DeepSeek-V4.1-Flash-1214` with `AngelSlim/DS-V4.1-Flash-DFly2-B6` (`DFly2Config.index_capture_layers`, `PreparedDecoder` `dfly_target_layer=None`, `PreparedDFly2Context.__call__` kwargs).
- `b12x-varlen-symint.patch` — Allows PyTorch Dynamo AOT tracing of `b12x` varlen attention (`_run_out_fake`) when the plan handle is an unbacked `torch.SymInt` during vision-encoder export.
- `setup-4node-ring-routes.sh` — Sets up full all-to-all IPv4 forwarding across a 4-node dual-rail 200GbE QSFP56 ConnectX-7 closed ring (MTU 9000, verified 196.0 Gb/s per link) so opposite ring corners (`rank 0 <-> rank 2`, `rank 1 <-> rank 3`) can complete TCP rendezvous and PyTorch distributed export.

## Key Engineering Lessons (Strictly Lossless Native MXFP4 on 4× GB10)

1. **DSpark vs DFly2-B6 on GB10 LPDDR5X (Measured Negative Result for DFly2-B6):**
   - Exporting unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214` with `AngelSlim/DS-V4.1-Flash-DFly2-B6` (`gb10-tp4-202612271525`, 116 graphs, Coherence PASSED) measured `81.97 ± 2.41 tok/s` at `tg128 @ d16384 (c2)` (`48.48` at `c1`, `179.31` at `c10`), significantly slower than native `DSpark` (`106–114 tok/s` at `c2`, `220–231 tok/s` at `c10`).
   - Root cause: `DFly2-B6`'s 3-layer 128-expert MoE + block-attention drafter took `43.8–55.1 ms/round` at `b=2` on GB10's 273 GB/s LPDDR5X bus while accepting only `0.81` drafts/req (vs `~2.4–2.6` drafts/req for `DSpark`).
2. **Prefix Cache Offload (`--prefix-cache-disk`) Is Mandatory for Full 104-Row `d0..d100000` Sweeps:**
   - Even with `2.5M` GPU KV tokens (`2.1 GiB`), GPU VRAM holds only `592` shared snapshot slots. Disabling `--prefix-cache-disk` causes `llama-benchy`'s multi-depth sweep (`d16384` through `d100000`) to evict prefix snapshots and re-prefill full contexts. Keeping `--prefix-cache-disk /tmp/flare_pcache --prefix-cache-disk-limit 20G` preserves high cache reuse across all 104 rows.
3. **Engram RAM Promotion & Scale Residency (`24G`–`24.4G` on 121 GiB Unified GB10):**
   - Each GB10 holds `~72–74 GiB` sharded model weights + `23.6–24.3 GiB` Layer-1 Engram table in RAM (+ Layer-14 scales when budget allows), leaving `~2.4 GiB` GPU KV (`~2.5M` tokens) and `~4 GiB` OS headroom with zero active swapping.
4. **Blackwell PDL Ported to `GameAsset-Infer` (`tiered_lm_head.cu`):**
   - Ported Blackwell Programmatic Dependent Launch (`INFERNIX_TIERED_PDL=1`, default enabled) to `GameAsset-Infer`'s tiered screened LM head (`src/ops/screened_head/tiered_lm_head.cu`), verified 0-TV exact (`temperature=0.0`, Coherence PASSED) with `+1.6%` warm `c=1` decode speedup on `Qwen4-35B-A3B` on GB10 (`sm_121a`).
