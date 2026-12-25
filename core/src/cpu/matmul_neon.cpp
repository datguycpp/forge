// NEON matmul: the arm64 baseline (no run-time check needed). Fused (FMLA).

#include "matmul_kernels.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>

#include <cmath>
#include <cstdint>
#include <forge/quant.hpp>
#include <type_traits>

namespace forge::cpu {
namespace {
namespace neon {

#define FORGE_TARGET
using Vec = float32x4_t;
inline constexpr Dim kW = 4;
inline constexpr int kMR = 4;
inline constexpr int kNV = 4;
inline constexpr Dim kKC = 128;
inline constexpr Dim kRowsPath = 1;
// Packing b never paid on Apple M4 (16 KiB pages): measured slower for few
// rows and no faster for many.
inline constexpr Dim kPackRows = 0;

inline Vec vzero() noexcept { return vdupq_n_f32(0.0f); }
inline Vec vload(const float* p) noexcept { return vld1q_f32(p); }
inline Vec vload(const std::uint16_t* p) noexcept {
  return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
}
inline void vstore(float* p, Vec v) noexcept { vst1q_f32(p, v); }
inline Vec vdup(float x) noexcept { return vdupq_n_f32(x); }
inline Vec vmadd(Vec acc, Vec b, Vec x) noexcept {
  return vfmaq_f32(acc, b, x);
}
inline float smadd(float acc, float b, float x) noexcept {
  return std::fma(b, x, acc);
}

#include "matmul_tile.hpp"
#undef FORGE_TARGET

}  // namespace neon
}  // namespace

void add_neon_kernels(KernelList& list) noexcept {
  list.add({"neon", ops::MatmulRounding::Fused, true, &neon::kernel<float>,
            neon::kKC, neon::kMR, neon::kNR, neon::kRowsPath, neon::kPackRows,
            false, 0, &neon::kernel<std::uint16_t>});
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_neon_kernels(KernelList&) noexcept {}
}  // namespace forge::cpu

#endif
