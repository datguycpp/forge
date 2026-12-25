// NEON DotProd Q8 and Q4 matmul kernels (arm64, FEAT_DotProd, ADR 0018).
// Built with -ffp-contract=off.

#include "quant_kernels.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif

#include <cstdint>
#include <cstring>
#include <forge/quant.hpp>

namespace forge::cpu {
namespace {

#if defined(__clang__)
#define FORGE_DOTPROD __attribute__((target("dotprod")))
#else
#define FORGE_DOTPROD __attribute__((target("+dotprod")))
#endif

bool has_dotprod() noexcept {
#if defined(__APPLE__)
  int value = 0;
  std::size_t size = sizeof value;
  return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr,
                      0) == 0 &&
         value != 0;
#elif defined(__linux__)
  return (getauxval(AT_HWCAP) & (1UL << 20)) != 0;  // HWCAP_ASIMDDP
#else
  return false;
#endif
}

FORGE_DOTPROD inline void load_group_16(const std::byte* grp, Dim o0,
                                        bool is_q4, int8x16_t& w0,
                                        int8x16_t& w1, int8x16_t& w2,
                                        int8x16_t& w3) noexcept {
  if (is_q4) {
    const auto* q = reinterpret_cast<const int8_t*>(grp + o0 * 2);
    const int8x16_t v0 = vld1q_s8(q);
    const int8x16_t v1 = vld1q_s8(q + 16);
    const int8x16_t lo0 = vshrq_n_s8(vshlq_n_s8(v0, 4), 4);
    const int8x16_t hi0 = vshrq_n_s8(v0, 4);
    const int8x16_t lo1 = vshrq_n_s8(vshlq_n_s8(v1, 4), 4);
    const int8x16_t hi1 = vshrq_n_s8(v1, 4);
    w0 = vzip1q_s8(lo0, hi0);
    w1 = vzip2q_s8(lo0, hi0);
    w2 = vzip1q_s8(lo1, hi1);
    w3 = vzip2q_s8(lo1, hi1);
  } else {
    const auto* q = reinterpret_cast<const int8_t*>(grp + o0 * 4);
    w0 = vld1q_s8(q);
    w1 = vld1q_s8(q + 16);
    w2 = vld1q_s8(q + 32);
    w3 = vld1q_s8(q + 48);
  }
}

FORGE_DOTPROD inline void load_scales_16(const std::byte* blk, Dim o0,
                                         float32x4_t& s0, float32x4_t& s1,
                                         float32x4_t& s2,
                                         float32x4_t& s3) noexcept {
  const auto* sc = reinterpret_cast<const std::uint16_t*>(blk) + o0;
  const uint16x8_t z = vdupq_n_u16(0);
  const uint16x8_t h0 = vld1q_u16(sc);
  const uint16x8_t h1 = vld1q_u16(sc + 8);
  s0 = vreinterpretq_f32_u16(vzip1q_u16(z, h0));
  s1 = vreinterpretq_f32_u16(vzip2q_u16(z, h0));
  s2 = vreinterpretq_f32_u16(vzip1q_u16(z, h1));
  s3 = vreinterpretq_f32_u16(vzip2q_u16(z, h1));
}

FORGE_DOTPROD inline int8x16_t load_dup_s32(const std::int8_t* p) noexcept {
  std::int32_t v = 0;
  std::memcpy(&v, p, sizeof v);
  return vreinterpretq_s8_s32(vdupq_n_s32(v));
}

template <bool IsQ4>
FORGE_DOTPROD void row_kernel(const std::int8_t* x, const float* sx,
                              const std::byte* w, Dim blocks, Dim panels,
                              float* c) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  for (Dim p = 0; p < panels; ++p) {
    float32x4_t acc[16];
    for (int i = 0; i < 16; ++i) acc[i] = vdupq_n_f32(0.0f);
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const float32x4_t vsx = vdupq_n_f32(sx[b]);
      const int8x16_t x0 = vld1q_s8(x + b * quant::kBlockIn);
      const int8x16_t x1 = vld1q_s8(x + b * quant::kBlockIn + 16);
      for (int q = 0; q < 4; ++q) {
        const Dim o0 = q * 16;
        int32x4_t d0 = vdupq_n_s32(0);
        int32x4_t d1 = vdupq_n_s32(0);
        int32x4_t d2 = vdupq_n_s32(0);
        int32x4_t d3 = vdupq_n_s32(0);
        for (int g = 0; g < quant::kGroups; ++g) {
          int8x16_t w0, w1, w2, w3;
          load_group_16(blk + quant::kScaleBytes +
                            static_cast<std::size_t>(g) * kGroupBytes,
                        o0, IsQ4, w0, w1, w2, w3);
          const int8x16_t xg = g < 4 ? x0 : x1;
          switch (g & 3) {
            case 0:
              d0 = vdotq_laneq_s32(d0, w0, xg, 0);
              d1 = vdotq_laneq_s32(d1, w1, xg, 0);
              d2 = vdotq_laneq_s32(d2, w2, xg, 0);
              d3 = vdotq_laneq_s32(d3, w3, xg, 0);
              break;
            case 1:
              d0 = vdotq_laneq_s32(d0, w0, xg, 1);
              d1 = vdotq_laneq_s32(d1, w1, xg, 1);
              d2 = vdotq_laneq_s32(d2, w2, xg, 1);
              d3 = vdotq_laneq_s32(d3, w3, xg, 1);
              break;
            case 2:
              d0 = vdotq_laneq_s32(d0, w0, xg, 2);
              d1 = vdotq_laneq_s32(d1, w1, xg, 2);
              d2 = vdotq_laneq_s32(d2, w2, xg, 2);
              d3 = vdotq_laneq_s32(d3, w3, xg, 2);
              break;
            case 3:
              d0 = vdotq_laneq_s32(d0, w0, xg, 3);
              d1 = vdotq_laneq_s32(d1, w1, xg, 3);
              d2 = vdotq_laneq_s32(d2, w2, xg, 3);
              d3 = vdotq_laneq_s32(d3, w3, xg, 3);
              break;
          }
        }
        float32x4_t s0, s1, s2, s3;
        load_scales_16(blk, o0, s0, s1, s2, s3);
        acc[q * 4 + 0] =
            vfmaq_f32(acc[q * 4 + 0], vmulq_f32(vcvtq_f32_s32(d0), vsx), s0);
        acc[q * 4 + 1] =
            vfmaq_f32(acc[q * 4 + 1], vmulq_f32(vcvtq_f32_s32(d1), vsx), s1);
        acc[q * 4 + 2] =
            vfmaq_f32(acc[q * 4 + 2], vmulq_f32(vcvtq_f32_s32(d2), vsx), s2);
        acc[q * 4 + 3] =
            vfmaq_f32(acc[q * 4 + 3], vmulq_f32(vcvtq_f32_s32(d3), vsx), s3);
      }
    }
    float* dst = c + p * quant::kPanelOut;
    for (int i = 0; i < 16; ++i) vst1q_f32(dst + i * 4, acc[i]);
  }
}

template <bool IsQ4>
FORGE_DOTPROD void tile_kernel(const std::int8_t* x, const float* sx,
                               const std::byte* w, Dim blocks, Dim panels,
                               float* c, Dim ldc, Dim rows) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  for (Dim p = 0; p < panels; ++p) {
    float32x4_t acc[kQuantTileRows][16];
    for (Dim r = 0; r < rows; ++r) {
      for (int i = 0; i < 16; ++i) acc[r][i] = vdupq_n_f32(0.0f);
    }
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const float* sb = sx + b * kQuantTileRows;
      for (int q = 0; q < 4; ++q) {
        const Dim o0 = q * 16;
        float32x4_t s0, s1, s2, s3;
        load_scales_16(blk, o0, s0, s1, s2, s3);
        for (Dim r0 = 0; r0 < rows; r0 += 4) {
          int32x4_t d[4][4];
          for (int k = 0; k < 4; ++k) {
            for (int v = 0; v < 4; ++v) d[k][v] = vdupq_n_s32(0);
          }
          for (int g = 0; g < quant::kGroups; ++g) {
            int8x16_t w0, w1, w2, w3;
            load_group_16(blk + quant::kScaleBytes +
                              static_cast<std::size_t>(g) * kGroupBytes,
                          o0, IsQ4, w0, w1, w2, w3);
            const std::int8_t* xg =
                x + (b * quant::kGroups + g) * kQuantTileRows * quant::kGroupIn;
            for (int k = 0; k < 4; ++k) {
              if (r0 + k >= rows) break;
              const int8x16_t xr =
                  load_dup_s32(xg + (r0 + k) * quant::kGroupIn);
              d[k][0] = vdotq_s32(d[k][0], w0, xr);
              d[k][1] = vdotq_s32(d[k][1], w1, xr);
              d[k][2] = vdotq_s32(d[k][2], w2, xr);
              d[k][3] = vdotq_s32(d[k][3], w3, xr);
            }
          }
          for (int k = 0; k < 4; ++k) {
            if (r0 + k >= rows) break;
            const float32x4_t vsx = vdupq_n_f32(sb[r0 + k]);
            acc[r0 + k][q * 4 + 0] =
                vfmaq_f32(acc[r0 + k][q * 4 + 0],
                          vmulq_f32(vcvtq_f32_s32(d[k][0]), vsx), s0);
            acc[r0 + k][q * 4 + 1] =
                vfmaq_f32(acc[r0 + k][q * 4 + 1],
                          vmulq_f32(vcvtq_f32_s32(d[k][1]), vsx), s1);
            acc[r0 + k][q * 4 + 2] =
                vfmaq_f32(acc[r0 + k][q * 4 + 2],
                          vmulq_f32(vcvtq_f32_s32(d[k][2]), vsx), s2);
            acc[r0 + k][q * 4 + 3] =
                vfmaq_f32(acc[r0 + k][q * 4 + 3],
                          vmulq_f32(vcvtq_f32_s32(d[k][3]), vsx), s3);
          }
        }
      }
    }
    for (Dim r = 0; r < rows; ++r) {
      float* dst = c +
                   static_cast<std::size_t>(r) * static_cast<std::size_t>(ldc) +
                   p * quant::kPanelOut;
      for (int i = 0; i < 16; ++i) vst1q_f32(dst + i * 4, acc[r][i]);
    }
  }
}

#undef FORGE_DOTPROD

}  // namespace

void add_neon_quant_kernels(QuantKernelList& list) noexcept {
  if (!has_dotprod()) return;
  list.add({"neon", &row_kernel<false>, &row_kernel<true>, &tile_kernel<false>,
            &tile_kernel<true>, false});
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_neon_quant_kernels(QuantKernelList&) noexcept {}
}  // namespace forge::cpu

#endif
