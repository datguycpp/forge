#include <atomic>
#include <cmath>
#include <forge/ops.hpp>
#include <stdexcept>
#include <string>

#include "../cpu/matmul_kernels.hpp"
#include "../cpu/quant_kernels.hpp"
#include "../cpu/thread_pool.hpp"
#include "../raw_ops.hpp"
#include "ops_util.hpp"

namespace forge::ops {
namespace {

struct MatmulPlan {
  const float* a;
  const float* b;
  float* out;
  Dim m;
  Dim k;
  Dim n;
};

// All ADR 0002 §6 checks, before any output write: 2-D operands with matching
// inner dimension, contiguous F32 a/b, writable exact-shape out, no overlap.
MatmulPlan plan_matmul(const Tensor& a, const Tensor& b, Tensor& out) {
  if (a.sizes().size() != 2 || b.sizes().size() != 2) {
    throw std::invalid_argument("matmul: a and b must be 2-D");
  }
  const Dim m = a.sizes()[0];
  const Dim k = a.sizes()[1];
  const Dim n = b.sizes()[1];
  if (b.sizes()[0] != k) {
    throw std::invalid_argument(
        "matmul: inner dimensions differ (a is MxK, b is KxN)");
  }
  const float* pa = ops_internal::require_f32_contiguous(a, "matmul");
  const float* pb = ops_internal::require_f32_contiguous(b, "matmul");
  const Dim expected[2] = {m, n};
  float* po = ops_internal::require_writable_f32_out(out, expected, "matmul");
  const Tensor* inputs[] = {&a, &b};
  ops_internal::require_out_disjoint(out, inputs, 2, "matmul");
  return MatmulPlan{pa, pb, po, m, k, n};
}

// 0 = not set, use the default.
std::atomic<int> g_threads{0};

}  // namespace

void matmul(const Tensor& a, const Tensor& b, Tensor& out) {
  const MatmulPlan p = plan_matmul(a, b, out);
  cpu::matmul_dispatch(p.a, p.b, p.out, p.m, p.k, p.n, num_threads());
}

void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out,
                  MatmulRounding rounding) {
  const MatmulPlan p = plan_matmul(a, b, out);
  // This file is built with -ffp-contract=off: the arithmetic below is what
  // the source says on every compiler.
  const bool fused = rounding == MatmulRounding::Fused;
  for (Dim i = 0; i < p.m; ++i) {
    for (Dim j = 0; j < p.n; ++j) {
      float acc = 0.0f;
      for (Dim kk = 0; kk < p.k; ++kk) {
        const float x = p.a[i * p.k + kk];
        const float y = p.b[kk * p.n + j];
        acc = fused ? std::fma(x, y, acc) : acc + x * y;
      }
      p.out[i * p.n + j] = acc;
    }
  }
}

MatmulRounding matmul_rounding() noexcept {
  return cpu::matmul_kernels().back().rounding;
}

void set_num_threads(int n) {
  if (n < 0) {
    throw std::invalid_argument("set_num_threads: n must be >= 0");
  }
  g_threads.store(n < cpu::kMaxThreads ? n : cpu::kMaxThreads);
}

int num_threads() noexcept {
  const int n = g_threads.load();
  if (n != 0) return n;
  static const int fallback =
      cpu::default_thread_count(cpu::matmul_kernels().back().streaming);
  return fallback;
}

}  // namespace forge::ops

namespace forge::raw {

void matmul(const float* a, Dim lda, const float* b, Dim ldb, float* c, Dim ldc,
            Dim m, Dim k, Dim n) noexcept {
  cpu::matmul_dispatch_strided(a, lda, b, ldb, c, ldc, m, k, n,
                               ops::num_threads());
}

std::size_t weight_scratch_bytes(Dim m, Dim in) noexcept {
  return cpu::quant_scratch_bytes(m, in);
}

void matmul(const float* a, Dim lda, const Weight& w, float* c, Dim ldc, Dim m,
            std::byte* scratch) noexcept {
  switch (w.dtype) {
    case DType::F32:
      cpu::matmul_dispatch_strided(a, lda, static_cast<const float*>(w.data),
                                   w.out, c, ldc, m, w.in, w.out,
                                   ops::num_threads());
      return;
    case DType::BF16:
      cpu::matmul_dispatch_strided(
          a, lda, static_cast<const std::uint16_t*>(w.data), w.out, c, ldc, m,
          w.in, w.out, ops::num_threads());
      return;
    case DType::Q8:
    case DType::Q4:
      cpu::quant_matmul_dispatch(w.dtype, a, lda,
                                 static_cast<const std::byte*>(w.data), c, ldc,
                                 m, w.in, w.out, ops::num_threads(), scratch);
      return;
  }
}

void reserve_threads() noexcept { cpu::reserve_workers(ops::num_threads()); }

}  // namespace forge::raw
