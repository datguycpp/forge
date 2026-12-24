// Vectorized exp-based ops: one body (vecmath_body.hpp) per instruction set,
// chosen as the matmul kernels are (ADR 0009). NEON and AVX2 fuse, SSE2 and
// the portable kernel do not; kernels with the same rounding give the same
// bits.

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "vecmath_kernels.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace forge::cpu {
namespace {

// Adding 1.5 * 2^23 rounds to an integer and leaves it in the low bits.
constexpr float kShifter = 0x1.8p+23f;
constexpr std::uint32_t kShifterBits = std::bit_cast<std::uint32_t>(kShifter);

// Lanes of the reductions, the same on every architecture (ops.hpp).
inline constexpr Dim kLanes = 16;

namespace portable {

#define FORGE_TARGET
using Vec = float;
inline constexpr Dim kW = 1;

inline Vec vload(const float* p) noexcept { return *p; }
inline void vstore(float* p, Vec v) noexcept { *p = v; }
inline Vec vdup(float x) noexcept { return x; }
inline Vec vadd(Vec a, Vec b) noexcept { return a + b; }
inline Vec vsub(Vec a, Vec b) noexcept { return a - b; }
inline Vec vmul(Vec a, Vec b) noexcept { return a * b; }
inline Vec vdiv(Vec a, Vec b) noexcept { return a / b; }
inline Vec vmax(Vec a, Vec b) noexcept { return a > b ? a : b; }
inline Vec vmadd(Vec a, Vec b, Vec c) noexcept { return a * b + c; }
inline Vec vclamp(Vec x, Vec lo, Vec hi) noexcept {
  x = x < lo ? lo : x;
  return x > hi ? hi : x;
}
inline float pow2(std::int32_t e) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(e + 127) << 23);
}
inline Vec vldexp(Vec p, Vec z) noexcept {
  // Unsigned: a NaN z has arbitrary bits.
  const auto n =
      static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(z) - kShifterBits);
  const std::int32_t half = n >> 1;
  return p * pow2(half) * pow2(n - half);
}

#include "vecmath_body.hpp"
#undef FORGE_TARGET

}  // namespace portable

#if defined(__aarch64__)
namespace neon {

#define FORGE_TARGET
using Vec = float32x4_t;
inline constexpr Dim kW = 4;

inline Vec vload(const float* p) noexcept { return vld1q_f32(p); }
inline void vstore(float* p, Vec v) noexcept { vst1q_f32(p, v); }
inline Vec vdup(float x) noexcept { return vdupq_n_f32(x); }
inline Vec vadd(Vec a, Vec b) noexcept { return vaddq_f32(a, b); }
inline Vec vsub(Vec a, Vec b) noexcept { return vsubq_f32(a, b); }
inline Vec vmul(Vec a, Vec b) noexcept { return vmulq_f32(a, b); }
inline Vec vdiv(Vec a, Vec b) noexcept { return vdivq_f32(a, b); }
inline Vec vmax(Vec a, Vec b) noexcept { return vmaxq_f32(a, b); }
inline Vec vmadd(Vec a, Vec b, Vec c) noexcept { return vfmaq_f32(c, a, b); }
inline Vec vclamp(Vec x, Vec lo, Vec hi) noexcept {
  x = vbslq_f32(vcltq_f32(x, lo), lo, x);
  return vbslq_f32(vcgtq_f32(x, hi), hi, x);
}
inline Vec vpow2(int32x4_t e) noexcept {
  return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(e, vdupq_n_s32(127)), 23));
}
inline Vec vldexp(Vec p, Vec z) noexcept {
  const int32x4_t n = vreinterpretq_s32_u32(
      vsubq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(kShifterBits)));
  const int32x4_t half = vshrq_n_s32(n, 1);
  return vmulq_f32(vmulq_f32(p, vpow2(half)), vpow2(vsubq_s32(n, half)));
}

#include "vecmath_body.hpp"
#undef FORGE_TARGET

}  // namespace neon
#endif

#if defined(__x86_64__)
namespace sse2 {

#define FORGE_TARGET
using Vec = __m128;
inline constexpr Dim kW = 4;

inline Vec vload(const float* p) noexcept { return _mm_loadu_ps(p); }
inline void vstore(float* p, Vec v) noexcept { _mm_storeu_ps(p, v); }
inline Vec vdup(float x) noexcept { return _mm_set1_ps(x); }
inline Vec vadd(Vec a, Vec b) noexcept { return _mm_add_ps(a, b); }
inline Vec vsub(Vec a, Vec b) noexcept { return _mm_sub_ps(a, b); }
inline Vec vmul(Vec a, Vec b) noexcept { return _mm_mul_ps(a, b); }
inline Vec vdiv(Vec a, Vec b) noexcept { return _mm_div_ps(a, b); }
inline Vec vmax(Vec a, Vec b) noexcept { return _mm_max_ps(a, b); }
inline Vec vmadd(Vec a, Vec b, Vec c) noexcept {
  return _mm_add_ps(_mm_mul_ps(a, b), c);
}
// min and max return their second operand when one is NaN.
inline Vec vclamp(Vec x, Vec lo, Vec hi) noexcept {
  return _mm_min_ps(hi, _mm_max_ps(lo, x));
}
inline Vec vpow2(__m128i e) noexcept {
  return _mm_castsi128_ps(
      _mm_slli_epi32(_mm_add_epi32(e, _mm_set1_epi32(127)), 23));
}
inline Vec vldexp(Vec p, Vec z) noexcept {
  const __m128i n = _mm_sub_epi32(
      _mm_castps_si128(z), _mm_set1_epi32(static_cast<int>(kShifterBits)));
  const __m128i half = _mm_srai_epi32(n, 1);
  return _mm_mul_ps(_mm_mul_ps(p, vpow2(half)), vpow2(_mm_sub_epi32(n, half)));
}

#include "vecmath_body.hpp"
#undef FORGE_TARGET

}  // namespace sse2

namespace avx2 {

#define FORGE_TARGET __attribute__((target("avx2,fma")))
using Vec = __m256;
inline constexpr Dim kW = 8;

FORGE_TARGET inline Vec vload(const float* p) noexcept {
  return _mm256_loadu_ps(p);
}
FORGE_TARGET inline void vstore(float* p, Vec v) noexcept {
  _mm256_storeu_ps(p, v);
}
FORGE_TARGET inline Vec vdup(float x) noexcept { return _mm256_set1_ps(x); }
FORGE_TARGET inline Vec vadd(Vec a, Vec b) noexcept {
  return _mm256_add_ps(a, b);
}
FORGE_TARGET inline Vec vsub(Vec a, Vec b) noexcept {
  return _mm256_sub_ps(a, b);
}
FORGE_TARGET inline Vec vmul(Vec a, Vec b) noexcept {
  return _mm256_mul_ps(a, b);
}
FORGE_TARGET inline Vec vdiv(Vec a, Vec b) noexcept {
  return _mm256_div_ps(a, b);
}
FORGE_TARGET inline Vec vmax(Vec a, Vec b) noexcept {
  return _mm256_max_ps(a, b);
}
FORGE_TARGET inline Vec vmadd(Vec a, Vec b, Vec c) noexcept {
  return _mm256_fmadd_ps(a, b, c);
}
FORGE_TARGET inline Vec vclamp(Vec x, Vec lo, Vec hi) noexcept {
  return _mm256_min_ps(hi, _mm256_max_ps(lo, x));
}
FORGE_TARGET inline Vec vpow2(__m256i e) noexcept {
  return _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(127)), 23));
}
FORGE_TARGET inline Vec vldexp(Vec p, Vec z) noexcept {
  const __m256i n =
      _mm256_sub_epi32(_mm256_castps_si256(z),
                       _mm256_set1_epi32(static_cast<int>(kShifterBits)));
  const __m256i half = _mm256_srai_epi32(n, 1);
  return _mm256_mul_ps(_mm256_mul_ps(p, vpow2(half)),
                       vpow2(_mm256_sub_epi32(n, half)));
}

#include "vecmath_body.hpp"
#undef FORGE_TARGET

}  // namespace avx2
#endif

#define FORGE_KERNEL(ns, label, mode)                                          \
  VecKernel {                                                                  \
    label, ops::MatmulRounding::mode, &ns::exp_n, &ns::sigmoid_n, &ns::silu_n, \
        &ns::swiglu_n, &ns::softmax_row, &ns::rmsnorm_row                      \
  }

struct Kernels {
  VecKernel items[3];
  std::size_t size = 0;
  Kernels() noexcept {
    items[size++] = FORGE_KERNEL(portable, "portable", MulThenAdd);
#if defined(__aarch64__)
    items[size++] = FORGE_KERNEL(neon, "neon", Fused);
#elif defined(__x86_64__)
    items[size++] = FORGE_KERNEL(sse2, "sse2", MulThenAdd);
    if (cpu_has_avx2_fma()) {
      items[size++] = FORGE_KERNEL(avx2, "avx2", Fused);
    }
#endif
  }
};

#undef FORGE_KERNEL

const Kernels& kernels() noexcept {
  static const Kernels list;
  return list;
}

}  // namespace

std::span<const VecKernel> vec_kernels() noexcept {
  return {kernels().items, kernels().size};
}

const VecKernel& vec_kernel() noexcept {
  return kernels().items[kernels().size - 1];
}

}  // namespace forge::cpu
