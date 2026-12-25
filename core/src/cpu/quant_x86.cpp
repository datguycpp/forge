// AVX2+FMA Q8 and Q4 matmul kernels (x86-64, ADR 0018).
// Built with -ffp-contract=off.

#include "quant_kernels.hpp"
#include "vecmath_kernels.hpp"

#if defined(__x86_64__)
#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <forge/quant.hpp>

namespace forge::cpu {
namespace {

#define FORGE_AVX2 __attribute__((target("avx2,fma")))

// 8 outputs x 4 int8 codes = 32 bytes.
FORGE_AVX2 inline __m256i load_group_8(const std::byte* grp, Dim o0,
                                       bool is_q4) noexcept {
  if (is_q4) {
    const __m128i raw =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + o0 * 2));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo_n = _mm_and_si128(raw, mask);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i v0 = _mm_unpacklo_epi8(lo_n, hi_n);
    const __m128i v1 = _mm_unpackhi_epi8(lo_n, hi_n);
    const __m256i v =
        _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
    const __m256i eight = _mm256_set1_epi8(8);
    // Sign-extend 4-bit two's complement (0..15 -> -8..7).
    return _mm256_sub_epi8(_mm256_xor_si256(v, eight), eight);
  }
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(grp + o0 * 4));
}

FORGE_AVX2 inline __m256 load_scales_8(const std::byte* blk, Dim o0) noexcept {
  const __m128i h = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(blk + static_cast<std::size_t>(o0) * 2));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

// Signed dot product of 4-byte groups across 8 outputs. Safe from saturation
// because codes are within -127 .. 127.
FORGE_AVX2 inline __m256i dot_s8(__m256i x, __m256i w, __m256i ones) noexcept {
  const __m256i ax = _mm256_abs_epi8(x);
  const __m256i sw = _mm256_sign_epi8(w, x);
  const __m256i prod16 = _mm256_maddubs_epi16(ax, sw);
  return _mm256_madd_epi16(prod16, ones);
}

FORGE_AVX2 inline __m256i load_dup_s32(const std::int8_t* p) noexcept {
  std::int32_t v = 0;
  std::memcpy(&v, p, sizeof v);
  return _mm256_set1_epi32(v);
}

template <bool IsQ4>
FORGE_AVX2 void row_kernel(const std::int8_t* x, const float* sx,
                           const std::byte* w, Dim blocks, Dim panels,
                           float* c) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  const __m256i ones = _mm256_set1_epi16(1);
  for (Dim p = 0; p < panels; ++p) {
    __m256 acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = _mm256_setzero_ps();
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const __m256 vsx = _mm256_set1_ps(sx[b]);
      const std::int8_t* xb = x + b * quant::kBlockIn;
      __m256i xg[quant::kGroups];
      for (int g = 0; g < quant::kGroups; ++g) {
        xg[g] = load_dup_s32(xb + g * quant::kGroupIn);
      }
      for (int q = 0; q < 8; ++q) {
        const Dim o0 = q * 8;
        __m256i sum = _mm256_setzero_si256();
        for (int g = 0; g < quant::kGroups; ++g) {
          const __m256i wv =
              load_group_8(blk + quant::kScaleBytes +
                               static_cast<std::size_t>(g) * kGroupBytes,
                           o0, IsQ4);
          sum = _mm256_add_epi32(sum, dot_s8(xg[g], wv, ones));
        }
        const __m256 sw = load_scales_8(blk, o0);
        const __m256 prod = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), vsx);
        acc[q] = _mm256_fmadd_ps(prod, sw, acc[q]);
      }
    }
    float* dst = c + p * quant::kPanelOut;
    for (int i = 0; i < 8; ++i) _mm256_storeu_ps(dst + i * 8, acc[i]);
  }
}

template <bool IsQ4>
FORGE_AVX2 void tile_kernel(const std::int8_t* x, const float* sx,
                            const std::byte* w, Dim blocks, Dim panels,
                            float* c, Dim ldc, Dim rows) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  const __m256i ones = _mm256_set1_epi16(1);
  for (Dim p = 0; p < panels; ++p) {
    __m256 acc[kQuantTileRows][8];
    for (Dim r = 0; r < rows; ++r) {
      for (int i = 0; i < 8; ++i) acc[r][i] = _mm256_setzero_ps();
    }
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const float* sb = sx + b * kQuantTileRows;
      for (int q = 0; q < 4; ++q) {
        const Dim o0 = q * 16;
        const __m256 sw0 = load_scales_8(blk, o0);
        const __m256 sw1 = load_scales_8(blk, o0 + 8);
        for (Dim r0 = 0; r0 < rows; r0 += 4) {
          __m256i d[4][2];
          for (int k = 0; k < 4; ++k) {
            d[k][0] = _mm256_setzero_si256();
            d[k][1] = _mm256_setzero_si256();
          }
          for (int g = 0; g < quant::kGroups; ++g) {
            const std::byte* grp = blk + quant::kScaleBytes +
                                   static_cast<std::size_t>(g) * kGroupBytes;
            const __m256i w0 = load_group_8(grp, o0, IsQ4);
            const __m256i w1 = load_group_8(grp, o0 + 8, IsQ4);
            const std::int8_t* xg =
                x + (b * quant::kGroups + g) * kQuantTileRows * quant::kGroupIn;
            for (int k = 0; k < 4; ++k) {
              if (r0 + k >= rows) break;
              const __m256i xr = load_dup_s32(xg + (r0 + k) * quant::kGroupIn);
              d[k][0] = _mm256_add_epi32(d[k][0], dot_s8(xr, w0, ones));
              d[k][1] = _mm256_add_epi32(d[k][1], dot_s8(xr, w1, ones));
            }
          }
          for (int k = 0; k < 4; ++k) {
            if (r0 + k >= rows) break;
            const __m256 vsx = _mm256_set1_ps(sb[r0 + k]);
            acc[r0 + k][q * 2 + 0] =
                _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d[k][0]), vsx),
                                sw0, acc[r0 + k][q * 2 + 0]);
            acc[r0 + k][q * 2 + 1] =
                _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(d[k][1]), vsx),
                                sw1, acc[r0 + k][q * 2 + 1]);
          }
        }
      }
    }
    for (Dim r = 0; r < rows; ++r) {
      float* dst = c +
                   static_cast<std::size_t>(r) * static_cast<std::size_t>(ldc) +
                   p * quant::kPanelOut;
      for (int i = 0; i < 8; ++i) _mm256_storeu_ps(dst + i * 8, acc[r][i]);
    }
  }
}

#undef FORGE_AVX2

}  // namespace

void add_x86_quant_kernels(QuantKernelList& list) noexcept {
  if (!cpu_has_avx2_fma()) return;
  list.add({"avx2", &row_kernel<false>, &row_kernel<true>, &tile_kernel<false>,
            &tile_kernel<true>, false});
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_x86_quant_kernels(QuantKernelList&) noexcept {}
}  // namespace forge::cpu

#endif
