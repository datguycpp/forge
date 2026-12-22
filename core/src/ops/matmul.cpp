#include <forge/ops.hpp>
#include <stdexcept>
#include <string>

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

}  // namespace

void matmul(const Tensor& a, const Tensor& b, Tensor& out) {
  const MatmulPlan p = plan_matmul(a, b, out);
  // Naive i-j-k: one ascending-k F32 accumulator per output element. The
  // summation order is part of the kernel's definition (ops.hpp) and the
  // order ADR 0003's matmul tolerance row covers — no blocking, no reordering.
  for (Dim i = 0; i < p.m; ++i) {
    for (Dim j = 0; j < p.n; ++j) {
      float acc = 0.0f;
      for (Dim kk = 0; kk < p.k; ++kk) {
        acc += p.a[i * p.k + kk] * p.b[kk * p.n + j];
      }
      p.out[i * p.n + j] = acc;
    }
  }
}

}  // namespace forge::ops
