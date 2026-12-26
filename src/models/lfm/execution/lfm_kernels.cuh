#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/lfm/execution/parameters.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::models::lfm::execution {

inline constexpr std::int32_t kPageTokens = 64;
inline constexpr std::int32_t kMaxVerifyTokens = 16;

enum class KvCacheFormat : std::uint8_t {
    BF16 = 0,
    FP8  = 1,
    Q4   = 2, // 4-bit symmetric per-head-token (half the KV bandwidth of FP8!)
};

// Initialize / destroy thread-safe cuBLAS handle for prefill Tensor Core GEMMs.
cublasHandle_t get_cublas_handle();

// Build the 0-TV Hadamard-32 1-bit + Cauchy-Schwarz screened LM head on GPU from BF16 [V, H].
ScreenedLmHead build_screened_lm_head(const Tensor& embed_bf16, cudaStream_t stream);

// Embedding lookup: ids I32 [M] -> out BF16 [H, M].
void lfm_embedding(const std::int32_t* ids, const Tensor& table_bf16, Tensor& out, std::int32_t M,
                   cudaStream_t stream);

// RMSNorm: x BF16 [D, M], weight BF16 [D] -> out BF16 [D, M].
void lfm_rmsnorm(const Tensor& x, const Tensor& weight, float eps, Tensor& out, cudaStream_t stream);

// Fused sandwich post-norm + residual add: h += rmsnorm(x, weight, eps).
void lfm_post_norm_residual_add(Tensor& h, const Tensor& x, const Tensor& weight, float eps,
                                cudaStream_t stream);

// Plain residual add: h += x.
void lfm_residual_add(Tensor& h, const Tensor& x, cudaStream_t stream);

// Unified multi-format linear projection: out[N, M] = W[N, K] * x[K, M] (or += if accumulate=true).
// Supports BF16, FP8_E4M3FN_ROW_BF16, Q8_G32_FP16, NVFP4 (standard & RHT16), MXFP4_E2M1_G32_E8M0.
void lfm_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& work,
                cudaStream_t stream, bool accumulate = false);

// Fused SwiGLU MLP up/gate: out[I, M] = silu(W1 * x) * (W3 * x).
void lfm_linear_swiglu(const Tensor& x, const Weight& w1, const Weight& w3, Tensor& out,
                       WorkspaceArena& work, cudaStream_t stream);

// Fused Q/K/V projection reading x once (for decode/verify M<=16; delegates to lfm_linear for prefill).
void lfm_qkv_proj(const Tensor& x, const Weight& wq, const Weight& wk, const Weight& wv,
                  Tensor& q_out, Tensor& k_out, Tensor& v_out, WorkspaceArena& work,
                  cudaStream_t stream);

// Tiny BF16 linear projection (e.g., LFM3 gate_proj [Hq, H] or MoE router [E, H]) -> BF16 or FP32.
void lfm_small_bf16_linear(const Tensor& x, const Tensor& w_bf16, std::int32_t N, Tensor& out,
                           cudaStream_t stream);

// Fused ShortConv step for batched decode/verify:
//   bcx: BF16 [3*H, T*B] (lane b occupies columns [b*T, (b+1)*T))
//   conv_w: BF16 [H, K] (stored tap-major [K, H])
//   conv_state_pool: BF16 [max_lanes, K-1, H]
//   conv_state_ring: optional BF16 [max_lanes, kMaxVerifyTokens, K-1, H]; when non-null and T > 1,
//                    saves post-token conv state at slot t = 0..T-1 for 0-replay speculative rollback!
//   out: BF16 [H, T*B]
//   lane_ids: device I32 [B] selecting physical state slot in conv_state_pool
void lfm_short_conv_batched(const Tensor& bcx, const Tensor& conv_w, void* conv_state_pool,
                            const std::int32_t* lane_ids, std::int32_t B, std::int32_t T,
                            std::int32_t H, std::int32_t K, Tensor& out, cudaStream_t stream,
                            void* conv_state_ring = nullptr);

// Restore exact ShortConv state for all B lanes from snapshot ring at slot acc_slots[b] (0..T-1) in 1 launch!
void lfm_short_conv_restore_ring(void* const* d_state_pools, const void* const* d_state_rings,
                                 const std::int32_t* d_lane_ids, const std::int32_t* d_acc_slots,
                                 std::int32_t num_conv_layers, std::int32_t B,
                                 std::int32_t state_taps, std::int32_t H, cudaStream_t stream);

// Fused ShortConv prefill for a single lane over T tokens (updates conv_state in place).
void lfm_short_conv_prefill(const Tensor& bcx, const Tensor& conv_w, void* lane_conv_state,
                            std::int32_t T, std::int32_t H, std::int32_t K, Tensor& out,
                            cudaStream_t stream);

// Fused QK-RMSNorm + RoPE (NeoX full, LFM3 zero-tail partial, or interleaved) + Paged KV Append.
//   q: BF16 [Hq*D, T*B] (modified in place)
//   k, v: BF16 [Hkv*D, T*B]
//   positions: device I32 [T*B]
//   block_tables: device I32 [max_lanes, max_pages_per_lane]
//   lane_ids: device I32 [B]
void lfm_qk_norm_rope_kv_append(Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor& q_norm, const Tensor& k_norm,
                                const std::int32_t* positions, const std::int32_t* block_tables,
                                std::int32_t max_pages_per_lane, const std::int32_t* lane_ids,
                                void* k_pages, void* v_pages, float* k_scales, float* v_scales,
                                KvCacheFormat kv_fmt, std::int32_t B, std::int32_t T,
                                std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                float norm_eps, float rope_theta, float partial_rotary_factor,
                                bool neox_style, cudaStream_t stream);

// Split-K Paged FlashDecoding for batched decode/verify (B lanes, T=1..16 tokens/lane).
//   seq_lens: device I32 [B] = total visible KV length AFTER appending current T tokens (pos_last + 1).
//   gate_logits: optional BF16 [Hq, T*B] for LFM3 fused per-head sigmoid output gate (nullptr for LFM2).
//   sliding_window: 0 = full causal; >0 = sliding window (distance < sliding_window).
void lfm_paged_attention_decode(const Tensor& q, const std::int32_t* block_tables,
                                std::int32_t max_pages_per_lane, const std::int32_t* lane_ids,
                                const std::int32_t* seq_lens, const void* k_pages,
                                const void* v_pages, const float* k_scales, const float* v_scales,
                                KvCacheFormat kv_fmt, const void* gate_logits,
                                std::int32_t B, std::int32_t T, std::int32_t Hq, std::int32_t Hkv,
                                std::int32_t D, std::int32_t sliding_window,
                                std::int32_t num_splits, WorkspaceArena& work, Tensor& out,
                                cudaStream_t stream);

// Tiled Paged FlashPrefill for a single lane over T query tokens starting at absolute position pos0.
// Uses Blackwell BF16 Tensor Cores (cublasGemmStridedBatchedEx FlashAttention-2) for long context/chunks!
void lfm_paged_attention_prefill(const Tensor& q, const std::int32_t* lane_block_table,
                                 const void* k_pages, const void* v_pages, const float* k_scales,
                                 const float* v_scales, KvCacheFormat kv_fmt,
                                 const void* gate_logits, std::int32_t pos0, std::int32_t T,
                                 std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                 std::int32_t sliding_window, WorkspaceArena& work,
                                 Tensor& out, cudaStream_t stream);

// Exact FP32 LM head: logits_fp32 [V, M] = W_head[V, H] * x[H, M].
void lfm_exact_lm_head(const Tensor& x, const Weight& head, Tensor& logits_fp32,
                       WorkspaceArena& work, cudaStream_t stream);

// Per-row GPU sampling parameters for CUDA-Graph-captured Screened LM Head (both greedy & stochastic!).
struct LfmSampleParam {
    float temperature = 0.0F;
    std::int32_t top_k = 20;
    float top_p = 0.95F;
    std::uint32_t rng_state = 0U;
};

// L2-resident 2-bit Hadamard-32 + exact BF16 Top-128 Screened LM Head for greedy argmax or Top-K/Top-P sampling.
// Supports any M >= 1 (chunks internally by 16). If d_sample_params is nullptr, executes exact greedy argmax.
void lfm_screened_lm_head_argmax(const Tensor& x, const Tensor& embed_bf16,
                                 const ScreenedLmHead& screened, std::int32_t valid_vocab,
                                 std::int32_t* out_ids, const LfmSampleParam* d_sample_params,
                                 WorkspaceArena& work, cudaStream_t stream);

// Screened LM Head exact Top-K (topk <= 64) token IDs + exact BF16 dot-product FP32 logits per column!
// out_ids: I32 [topk, M], out_logits: FP32 [topk, M] (sorted descending per column, distinct token IDs).
void lfm_screened_lm_head_topk(const Tensor& x, const Tensor& embed_bf16,
                               const ScreenedLmHead& screened, std::int32_t valid_vocab,
                               std::int32_t topk, std::int32_t* out_ids, float* out_logits,
                               WorkspaceArena& work, cudaStream_t stream);

// LFM2.5-24B-A2B MoE layer forward (supports BF16/FP8/Q8/NVFP4/MXFP4 experts, both decode M<=16 & prefill M>16).
void lfm_moe_forward(const Tensor& x, const MoeParameters& moe, std::int32_t E, std::int32_t top_k,
                     std::int32_t Ie, bool use_expert_bias, bool norm_topk_prob,
                     float routed_scaling_factor, Tensor& out, WorkspaceArena& work,
                     cudaStream_t stream, bool accumulate = false);

// DFlash2 exact split two-sided dynamic grouped conv (side=0 prepare before attn/MLP, side=1 finish+residual after).
void lfm_dflash2_conv_prepare(const Tensor& residual, const Tensor& norm_w, float eps,
                              const Tensor& base_kernel, const Tensor& kernel_proj,
                              std::int32_t B, std::int32_t T, std::int32_t H, std::int32_t G,
                              Tensor& prepared, Tensor& delta, WorkspaceArena& work,
                              cudaStream_t stream);

void lfm_dflash2_conv_finish_add(const Tensor& z, const Tensor& base_kernel, const Tensor& delta,
                                 std::int32_t B, std::int32_t T, std::int32_t H, std::int32_t G,
                                 Tensor& residual, cudaStream_t stream);

// RMSNorm + pack non-anchor tail columns [1..K_out] of [H, W, B] into contiguous BF16 [H, K_out * B].
void lfm_dflash2_rmsnorm_pack_tail(const Tensor& residual, const Tensor& norm_w, float eps,
                                   std::int32_t B, std::int32_t W, std::int32_t K_out,
                                   Tensor& out_hidden, cudaStream_t stream);

// Conditional autoregressive candidate selector over Top-16 lattice (greedy or stochastic with exact proposal_q!).
void lfm_dflash2_candidate_selector(const std::int32_t* cand_ids, const float* unary_scores,
                                    const Tensor& proj_hidden, const std::int32_t* anchors,
                                    const Tensor& pred_codebook, const Tensor& succ_codebook,
                                    const LfmSampleParam* d_sample_params,
                                    std::int32_t B, std::int32_t K_out, std::int32_t rank,
                                    std::int32_t* out_drafts, float* out_proposal_q,
                                    cudaStream_t stream);

void lfm_dflash2_bidirectional_attn(const Tensor& q, const Tensor& q_k, const Tensor& q_v,
                                    const void* ctx_k, const void* ctx_v,
                                    const std::int32_t* ctx_lens, const std::int32_t* lane_ids,
                                    std::int32_t ctx_cap, std::int32_t B, std::int32_t T,
                                    std::int32_t Hq, std::int32_t Hkv, std::int32_t D,
                                    Tensor& out, cudaStream_t stream);

void lfm_dflash2_rope_interleaved(Tensor& x, const std::int32_t* positions, std::int32_t B,
                                  std::int32_t T, std::int32_t heads, std::int32_t D,
                                  float rope_theta, cudaStream_t stream);

// Fast GPU argmax over logits_fp32 [V, M] -> out_ids I32 [M].
void lfm_argmax_fp32(const Tensor& logits_fp32, std::int32_t valid_vocab, std::int32_t* out_ids,
                     cudaStream_t stream);

} // namespace infernix::models::lfm::execution
