#include <cstring>
#include <forge/ops.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops_util.hpp"

namespace forge::ops {
namespace {

// Exact contiguous copy of a whole-tensor half view into scratch: the half
// view {S, d/2} with strides {d, 1} is not contiguous, so the composed
// rotation runs on explicit copies (ADR 0005 §1.1 copy path; zero
// arithmetic, like the attention k^T copy).
void copy_half(const Tensor& x, bool second, Tensor& dst) {
  const auto* src = static_cast<const float*>(x.data());
  auto* d = static_cast<float*>(dst.data());
  const Dim s = x.sizes()[0];
  const Dim half = x.sizes()[1] / 2;
  for (Dim i = 0; i < s; ++i) {
    const float* row = src + i * x.sizes()[1] + (second ? half : 0);
    std::memcpy(d + i * half, row,
                static_cast<std::size_t>(half) * sizeof(float));
  }
}

// Exact scatter of a contiguous [S, d/2] scratch buffer back into out's
// (non-contiguous) half view.
void scatter_half(const Tensor& src, bool second, Tensor& out) {
  const auto* s = static_cast<const float*>(src.data());
  auto* d = static_cast<float*>(out.data());
  const Dim rows = out.sizes()[0];
  const Dim half = out.sizes()[1] / 2;
  for (Dim i = 0; i < rows; ++i) {
    float* row = d + i * out.sizes()[1] + (second ? half : 0);
    std::memcpy(row, s + i * half,
                static_cast<std::size_t>(half) * sizeof(float));
  }
}

}  // namespace

void rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
          RopeScratch& scratch, Tensor& out) {
  const char* op = "rope";
  if (x.sizes().size() != 2 || x.sizes()[1] % 2 != 0) {
    throw std::invalid_argument(std::string(op) +
                                ": x must be rank 2 with even d (half-split)");
  }
  const Dim s = x.sizes()[0];
  const Dim half = x.sizes()[1] / 2;
  ops_internal::require_f32_contiguous(x, "x");
  const float* pc = ops_internal::require_f32_contiguous(cos, "cos");
  const float* ps = ops_internal::require_f32_contiguous(sin, "sin");
  if (cos.sizes().size() != 2 || cos.sizes()[0] != s ||
      cos.sizes()[1] != half) {
    throw std::invalid_argument(std::string(op) + ": cos must be [S, d/2]");
  }
  if (!ops_internal::same_shape(sin.sizes(), cos.sizes())) {
    throw std::invalid_argument(std::string(op) + ": sin must be [S, d/2]");
  }
  if (!ops_internal::same_shape(out.sizes(), x.sizes())) {
    throw std::invalid_argument(std::string(op) + ": out must match x");
  }
  float* pout = ops_internal::require_writable_f32_out(out, x.sizes(), op);
  const Tensor* inputs[] = {&x, &cos, &sin};
  ops_internal::require_out_disjoint(out, inputs, 3, op);

  // Scratch shape validation: five [S, d/2] contiguous F32 members.
  const std::vector<Dim> want = {s, half};
  Tensor* members[] = {&scratch.x1c, &scratch.x2c, &scratch.t1, &scratch.t2,
                       &scratch.t3};
  const char* names[] = {"x1c", "x2c", "t1", "t2", "t3"};
  for (int i = 0; i < 5; ++i) {
    Tensor& m = *members[i];
    if (m.sizes().size() != 2 || m.sizes()[0] != s || m.sizes()[1] != half ||
        !m.is_contiguous() || m.dtype() != DType::F32 || m.is_read_only()) {
      throw std::invalid_argument(std::string(op) + ": scratch." + names[i] +
                                  " must be a writable contiguous [S, d/2] "
                                  "F32 tensor");
    }
  }

  // Scratch disjointness (ops.hpp rope section): each member is written
  // before out, so it must not alias x, cos, sin or out, nor another member.
  // Checked here, before any write; empty tensors never overlap.
  const Tensor* others[] = {&x, &cos, &sin, &out};
  const char* other_names[] = {"x", "cos", "sin", "out"};
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 4; ++j) {
      if (ops_internal::byte_ranges_overlap(*members[i], *others[j])) {
        throw std::invalid_argument(std::string(op) + ": scratch." + names[i] +
                                    " overlaps " + other_names[j]);
      }
    }
    for (int j = i + 1; j < 5; ++j) {
      if (ops_internal::byte_ranges_overlap(*members[i], *members[j])) {
        throw std::invalid_argument(std::string(op) + ": scratch." + names[i] +
                                    " overlaps scratch." + names[j]);
      }
    }
  }

  // Copies (zero arithmetic).
  copy_half(x, false, scratch.x1c);
  copy_half(x, true, scratch.x2c);

  // out1 = x1*cos - x2*sin; out2 = x2*cos + x1*sin, composed from ops.
  // scale-by-(−1) is an exact sign flip, so add-after-negate rounds
  // identically to a native subtract (no FMA across op calls).
  mul(scratch.x1c, cos, scratch.t1);         // t1 = x1*cos
  mul(scratch.x2c, sin, scratch.t2);         // t2 = x2*sin
  mul(scratch.x2c, cos, scratch.t3);         // t3 = x2*cos
  mul(scratch.x1c, sin, scratch.x2c);        // x2c = x1*sin (x2 consumed)
  scale(scratch.t2, -1.0f, scratch.x1c);     // x1c = -(x2*sin)
  add(scratch.t1, scratch.x1c, scratch.t2);  // t2 = out_first values
  add(scratch.t3, scratch.x2c, scratch.t1);  // t1 = out_second values
  scatter_half(scratch.t2, false, out);
  scatter_half(scratch.t1, true, out);
}

}  // namespace forge::ops
