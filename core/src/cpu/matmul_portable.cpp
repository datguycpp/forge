// Portable matmul for targets that are neither arm64 nor x86-64. Plain C++,
// multiply then add. Built on every target so that it is compiled and tested
// even where it is never selected.

#include <cstdint>
#include <forge/quant.hpp>
#include <type_traits>

#include "matmul_kernels.hpp"

namespace forge::cpu {
namespace {
namespace portable {

#define FORGE_TARGET
using Vec = float;
inline constexpr Dim kW = 1;
inline constexpr int kMR = 4;
inline constexpr int kNV = 4;
inline constexpr Dim kKC = 256;
inline constexpr Dim kRowsPath = 1;
inline constexpr Dim kPackRows = 4;

inline Vec vzero() noexcept { return 0.0f; }
inline Vec vload(const float* p) noexcept { return *p; }
inline Vec vload(const std::uint16_t* p) noexcept {
  return quant::bf16_to_f32(*p);
}
inline void vstore(float* p, Vec v) noexcept { *p = v; }
inline Vec vdup(float x) noexcept { return x; }
inline Vec vmadd(Vec acc, Vec b, Vec x) noexcept { return acc + b * x; }
inline float smadd(float acc, float b, float x) noexcept { return acc + b * x; }

#include "matmul_tile.hpp"
#undef FORGE_TARGET

}  // namespace portable
}  // namespace

void add_portable_kernels(KernelList& list) noexcept {
  list.add({"portable", ops::MatmulRounding::MulThenAdd, true,
            &portable::kernel<float>, portable::kKC, portable::kMR,
            portable::kNR, portable::kRowsPath, portable::kPackRows, false, 0,
            &portable::kernel<std::uint16_t>});
}

}  // namespace forge::cpu
