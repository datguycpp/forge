#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

#include "ops_util.hpp"

namespace forge::ops {
namespace {

// Shared prelude for the last-dim reduction ops: contiguous F32 input, exact
// out shape, disjoint from the input, all validated before any write.
struct ReducePlan {
  const float* x;
  float* out;
  Dim outer;  // number of independent last-dim rows (0 only when numel == 0)
  Dim depth;  // size of the last dimension
};

ReducePlan plan_reduce(const Tensor& x, Tensor& out, const char* op) {
  const float* px = ops_internal::require_f32_contiguous(x, op);
  float* po = ops_internal::require_writable_f32_out(out, x.sizes(), op);
  const Tensor* inputs[] = {&x};
  ops_internal::require_out_disjoint(out, inputs, 1, op);

  ReducePlan p;
  p.x = px;
  p.out = po;
  const std::span<const Dim> sizes = x.sizes();
  if (sizes.empty()) {
    // Rank-0 scalar: one row of depth 1.
    p.outer = 1;
    p.depth = 1;
    return p;
  }
  p.depth = sizes.back();
  Dim outer = 1;
  for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
    outer *= sizes[i];
  }
  p.outer = outer;
  return p;
}

}  // namespace

void softmax(const Tensor& x, Tensor& out) {
  const ReducePlan p = plan_reduce(x, out, "softmax");
  if (p.depth == 0) return;  // all rows empty; never dereference null data
  for (Dim row = 0; row < p.outer; ++row) {
    const float* xr = p.x + row * p.depth;
    float* orow = p.out + row * p.depth;
    // Max subtraction keeps exp in range; mathematically exact shift.
    float m = xr[0];
    for (Dim i = 1; i < p.depth; ++i) {
      m = std::max(m, xr[i]);
    }
    float sum = 0.0f;
    for (Dim i = 0; i < p.depth; ++i) {
      orow[i] = std::exp(xr[i] - m);
      sum += orow[i];
    }
    for (Dim i = 0; i < p.depth; ++i) {
      orow[i] /= sum;
    }
  }
}

void rmsnorm(const Tensor& x, Tensor& out, const float eps) {
  if (!(eps > 0.0f) || !std::isfinite(eps)) {
    throw std::invalid_argument("rmsnorm: eps must be finite and > 0");
  }
  const ReducePlan p = plan_reduce(x, out, "rmsnorm");
  if (p.depth == 0) return;
  const float inv_depth = 1.0f / static_cast<float>(p.depth);
  for (Dim row = 0; row < p.outer; ++row) {
    const float* xr = p.x + row * p.depth;
    float* orow = p.out + row * p.depth;
    float acc = 0.0f;
    for (Dim i = 0; i < p.depth; ++i) {
      acc += xr[i] * xr[i];
    }
    const float denom = std::sqrt(acc * inv_depth + eps);
    for (Dim i = 0; i < p.depth; ++i) {
      orow[i] = xr[i] / denom;
    }
  }
}

}  // namespace forge::ops
