#include <cstring>
#include <forge/ops.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "../raw_ops.hpp"
#include "ops_util.hpp"

namespace forge::ops {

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
  ops_internal::require_f32_contiguous(cos, "cos");
  ops_internal::require_f32_contiguous(sin, "sin");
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
  ops_internal::require_writable_f32_out(out, x.sizes(), op);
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

  // The arithmetic is raw::rope_row, one row at a time; each scratch member
  // holds what it held when the whole tensor went through each step at once.
  const auto* px = static_cast<const float*>(x.data());
  const auto* pc = static_cast<const float*>(cos.data());
  const auto* ps = static_cast<const float*>(sin.data());
  auto* po = static_cast<float*>(out.data());
  float* parts[5];
  for (int i = 0; i < 5; ++i) {
    parts[i] = static_cast<float*>(members[i]->data());
  }
  for (Dim i = 0; i < s; ++i) {
    const Dim at = i * half;
    raw::rope_row(px + i * 2 * half, pc + at, ps + at, po + i * 2 * half, half,
                  parts[0] + at, parts[1] + at, parts[2] + at, parts[3] + at,
                  parts[4] + at);
  }
}

}  // namespace forge::ops

namespace forge::raw {

// out1 = x1*cos - x2*sin; out2 = x2*cos + x1*sin, as rounded multiplies and
// adds of their own. scale-by-(−1) is an exact sign flip, so add-after-negate
// rounds identically to a native subtract.
void rope_row(const float* x, const float* cos, const float* sin, float* out,
              Dim half, float* x1c, float* x2c, float* t1, float* t2,
              float* t3) noexcept {
  const auto bytes = static_cast<std::size_t>(half) * sizeof(float);
  // Copies (zero arithmetic).
  std::memcpy(x1c, x, bytes);
  std::memcpy(x2c, x + half, bytes);
  mul(x1c, cos, t1, half);      // t1 = x1*cos
  mul(x2c, sin, t2, half);      // t2 = x2*sin
  mul(x2c, cos, t3, half);      // t3 = x2*cos
  mul(x1c, sin, x2c, half);     // x2c = x1*sin (x2 consumed)
  scale(t2, -1.0f, x1c, half);  // x1c = -(x2*sin)
  add(t1, x1c, t2, half);       // t2 = out_first values
  add(t3, x2c, t1, half);       // t1 = out_second values
  std::memcpy(out, t2, bytes);
  std::memcpy(out + half, t1, bytes);
}

}  // namespace forge::raw
