#include <string>
#include <vector>

#include "../cpu/vecmath_kernels.hpp"
#include "../raw_ops.hpp"
#include "ops_util.hpp"

namespace forge::ops {
namespace {

// Shared prelude for the binary element-wise ops: equal-shape contiguous F32
// inputs, a writable disjoint out, all validated before any write.
struct BinaryPlan {
  const float* a;
  const float* b;
  float* out;
  Dim n;
};

BinaryPlan plan_binary(const Tensor& a, const Tensor& b, Tensor& out,
                       const char* op) {
  if (!ops_internal::same_shape(a.sizes(), b.sizes())) {
    throw std::invalid_argument(
        std::string(op) + ": input shapes differ (no broadcasting in M1)");
  }
  const float* pa = ops_internal::require_f32_contiguous(a, op);
  const float* pb = ops_internal::require_f32_contiguous(b, op);
  float* po = ops_internal::require_writable_f32_out(out, a.sizes(), op);
  const Tensor* inputs[] = {&a, &b};
  ops_internal::require_out_disjoint(out, inputs, 2, op);
  return BinaryPlan{pa, pb, po, out.numel()};
}

// Shared prelude for the unary element-wise ops.
struct UnaryPlan {
  const float* x;
  float* out;
  Dim n;
};

UnaryPlan plan_unary(const Tensor& x, Tensor& out, const char* op) {
  const float* px = ops_internal::require_f32_contiguous(x, op);
  float* po = ops_internal::require_writable_f32_out(out, x.sizes(), op);
  const Tensor* inputs[] = {&x};
  ops_internal::require_out_disjoint(out, inputs, 1, op);
  return UnaryPlan{px, po, out.numel()};
}

}  // namespace

void add(const Tensor& a, const Tensor& b, Tensor& out) {
  const BinaryPlan p = plan_binary(a, b, out, "add");
  raw::add(p.a, p.b, p.out, p.n);
}

void mul(const Tensor& a, const Tensor& b, Tensor& out) {
  const BinaryPlan p = plan_binary(a, b, out, "mul");
  raw::mul(p.a, p.b, p.out, p.n);
}

void sigmoid(const Tensor& x, Tensor& out) {
  const UnaryPlan p = plan_unary(x, out, "sigmoid");
  // exp(-x) overflows to +Inf for very negative x; 1/(1+Inf) = 0 is the
  // correct limit, so saturation needs no special case (IEEE, documented in
  // ops.hpp).
  cpu::vec_kernel().sigmoid(p.x, p.out, p.n);
}

void silu(const Tensor& x, Tensor& out) {
  const UnaryPlan p = plan_unary(x, out, "silu");
  // x / (1 + exp(-x)): one exp per element. silu(+Inf) = +Inf; silu(-Inf) =
  // -Inf/Inf = NaN (0×∞ indeterminate), documented in ops.hpp and owned by
  // 0003's non-finite rows rather than special-cased here.
  cpu::vec_kernel().silu(p.x, p.out, p.n);
}

void scale(const Tensor& x, float alpha, Tensor& out) {
  const UnaryPlan p = plan_unary(x, out, "scale");
  // One multiply per element (F-11, ADR 0006 §1.2): the attention score
  // scale folded into q before Q K^T. IEEE: alpha * Inf = +-Inf, 0 * Inf =
  // NaN, NaN propagates.
  raw::scale(p.x, alpha, p.out, p.n);
}

void swiglu(const Tensor& gate, const Tensor& up, Tensor& out) {
  const BinaryPlan p = plan_binary(gate, up, out, "swiglu");
  // silu(gate) * up in one pass (F-12). The +Inf*0 indeterminate gives NaN
  // per IEEE — declared in ops.hpp and the ADR 0003 swiglu row, not
  // special-cased.
  cpu::vec_kernel().swiglu(p.a, p.b, p.out, p.n);
}

}  // namespace forge::ops

namespace forge::raw {

void add(const float* a, const float* b, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) {
    out[i] = a[i] + b[i];
  }
}

void mul(const float* a, const float* b, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) {
    out[i] = a[i] * b[i];
  }
}

void scale(const float* x, float alpha, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) {
    out[i] = alpha * x[i];
  }
}

}  // namespace forge::raw
