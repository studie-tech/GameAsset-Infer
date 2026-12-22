// Per-shape NVFP4 A16 dispatch tables for all 16 NemoChonk-Flash-422B-A24B-Preview linear
// geometries (dim=5632, 92 layers, 512 experts, top_k=10, latent=1536, inter=7168, ffn=22528).
// Targets Blackwell Ultra (sm_103a B300/GB300) and sm_120a/sm_121a without warp block-scaled MMA.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"

namespace infernix::ops::detail {
namespace {

using GemvR16Staged =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GemvR4Staged =
    Nvfp4A16GemvSchedule<4, 1, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using Mma32x16K128  = Nvfp4A16MmaSchedule<32, 16, 128, 16, 8, 2, 3>;
using Mma32x32K128  = Nvfp4A16MmaSchedule<32, 32, 128, 16, 16, 2, 2>;
using Mma64x64K128S2 = Nvfp4A16MmaSchedule<64, 64, 128, 32, 16, 2, 1>;
using Mma64x128K128 = Nvfp4A16MmaSchedule<64, 128, 128, 32, 16, 2, 1>;
using Mma64x128K64  = Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>;
using Mma128x64K64  = Nvfp4A16MmaSchedule<128, 64, 64, 64, 16, 2, 2>;
using Mma128x128K64 = Nvfp4A16MmaSchedule<128, 128, 64, 64, 32, 2, 1>;

bool no_a4(std::int32_t, std::int32_t) { return false; }

template <int N, int K, class GemvSched>
struct FlashNvfp4Shape {
    using G    = Nvfp4Geometry<N, K>;
    using Gemv = GemvSched;
    static Nvfp4Launch select(int t) {
        if (t == 1) return nvfp4_linear_a16_gemv<G, Gemv>;
        if (t <= 8) return nvfp4_linear_a16_sliced_k<G, Nvfp4SlicedInstance<8, 16, 2>>;
        if (t <= 16) return nvfp4_linear_a16_sliced_k_dyn<G, Nvfp4SlicedInstance<16, 8, 2, 2>>;
        if (t <= 32) return nvfp4_linear_a16_mma<G, Mma32x32K128>;
        if (t <= 64) return nvfp4_linear_a16_mma<G, Mma64x64K128S2>;
        if (t <= 128) return nvfp4_linear_a16_mma<G, Mma64x128K128>;
        if (t <= 1536) return nvfp4_linear_a16_mma<G, Mma64x128K64>;
        return nvfp4_linear_a16_mma<G, Mma128x64K64>;
    }
    static void launch(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t s) {
        select(x.ne[1])(x, w, y, s);
    }
};

#define INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(SYM, N, K, GEMV)                                       \
    const Nvfp4LinearShape SYM{                                                                   \
        N, K, FlashNvfp4Shape<N, K, GEMV>::launch, nullptr, no_a4,                                \
        nullptr, 0, nvfp4_linear_a16_gemv_rht16<Nvfp4Geometry<N, K>, GEMV>};

} // namespace

// [256, 5632] — DSA wk/wv (12 trunk + 1 MTP)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N256K5632, 256, 5632, GemvR4Staged)
// [1024, 5632] — DSA indexer wq_b (12 trunk + 1 MTP)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N1024K5632, 1024, 5632, GemvR4Staged)
// [1536, 5632] — MoE routed_down_proj
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N1536K5632, 1536, 5632, GemvR4Staged)
// [2560, 5632] — GDP wo_gate (40*64)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N2560K5632, 2560, 5632, GemvR16Staged)
// [5120, 5632] — GDP wq (40*128)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5120K5632, 5120, 5632, GemvR16Staged)
// [7168, 5632] — MoE shared_w1
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N7168K5632, 7168, 5632, GemvR16Staged)
// [7680, 5632] — GDP wv (40*64*3)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N7680K5632, 7680, 5632, GemvR16Staged)
// [8192, 5632] — DSA wq (32*256)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N8192K5632, 8192, 5632, GemvR16Staged)
// [15360, 5632] — GDP wk (40*128*3)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N15360K5632, 15360, 5632, GemvR16Staged)
// [22528, 5632] — Dense FFN mlp/w1
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N22528K5632, 22528, 5632, GemvR16Staged)
// [5632, 1536] — MoE routed_up_proj
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K1536, 5632, 1536, GemvR16Staged)
// [5632, 2560] — GDP wo
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K2560, 5632, 2560, GemvR16Staged)
// [5632, 7168] — MoE shared_w2
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K7168, 5632, 7168, GemvR16Staged)
// [5632, 8192] — DSA wo
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K8192, 5632, 8192, GemvR16Staged)
// [5632, 11264] — MTP input_projection (2*5632)
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K11264, 5632, 11264, GemvR16Staged)
// [5632, 22528] — Dense FFN mlp/w2
INFERNIX_NEMOCHONK_FLASH_NVFP4_REG(kNvfp4N5632K22528, 5632, 22528, GemvR16Staged)

#undef INFERNIX_NEMOCHONK_FLASH_NVFP4_REG

} // namespace infernix::ops::detail
