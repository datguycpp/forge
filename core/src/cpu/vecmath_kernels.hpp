#pragma once

// Internal: the vectorized exp-based ops and reductions (ADR 0009 §9), and the
// way to run a chosen kernel so tests and tools cover every path.

#include <forge/ops.hpp>
#include <forge/shape.hpp>
#include <span>

namespace forge::cpu {

// Each function takes n >= 0 elements; out overlaps no input. A value depends
// only on its own inputs, never on its position or on n.
struct VecKernel {
  const char* name;
  // Whether the steps of the exp polynomial are fused.
  ops::MatmulRounding rounding;
  void (*exp)(const float* x, float* out, Dim n) noexcept;
  void (*sigmoid)(const float* x, float* out, Dim n) noexcept;
  void (*silu)(const float* x, float* out, Dim n) noexcept;
  void (*swiglu)(const float* gate, const float* up, float* out,
                 Dim n) noexcept;
  // One row, n > 0.
  void (*softmax)(const float* x, float* out, Dim n) noexcept;
  void (*rmsnorm)(const float* x, float* out, Dim n, float eps) noexcept;
};

// The kernels this binary holds and this machine can execute; the last one is
// what the ops use. Never empty.
std::span<const VecKernel> vec_kernels() noexcept;
const VecKernel& vec_kernel() noexcept;

#if defined(__x86_64__)
// CPUID reports AVX2 and FMA and the OS saves the YMM registers.
bool cpu_has_avx2_fma() noexcept;
#endif

}  // namespace forge::cpu
