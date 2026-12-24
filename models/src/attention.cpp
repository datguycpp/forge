#include <cmath>
#include <cstddef>
#include <cstdint>
#include <forge/models/attention.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "slice_view.hpp"

namespace forge::models {
namespace {

void require_f32_contiguous(const Tensor& t, const char* what) {
  if (t.dtype() != DType::F32) {
    throw std::invalid_argument(std::string(what) + ": dtype is not F32");
  }
  if (!t.is_contiguous()) {
    throw std::invalid_argument(std::string(what) +
                                ": tensor is not contiguous");
  }
}

void require_shape(const Tensor& t, const std::vector<Dim>& want,
                   const char* what) {
  if (t.sizes().size() != want.size() ||
      !std::equal(t.sizes().begin(), t.sizes().end(), want.begin())) {
    throw std::invalid_argument(std::string(what) + ": shape mismatch");
  }
}

void require_writable(const Tensor& t, const char* what) {
  if (t.is_read_only()) {
    throw std::invalid_argument(std::string(what) + ": tensor is read-only");
  }
}

bool overlaps(const Tensor& a, const Tensor& b) {
  const auto a0 = reinterpret_cast<std::uintptr_t>(a.data());
  const auto b0 = reinterpret_cast<std::uintptr_t>(b.data());
  const auto a1 = a0 + static_cast<std::uintptr_t>(a.numel()) * sizeof(float);
  const auto b1 = b0 + static_cast<std::uintptr_t>(b.numel()) * sizeof(float);
  return a0 < b1 && b0 < a1;
}

struct Plan {
  Dim h;
  Dim kv;
  Dim s;
  Dim d;
  float alpha;
};

Plan validate(const Tensor& q, const Tensor& k, const Tensor& v,
              const Tensor& mask, const AttentionScratch& scratch,
              Tensor& out) {
  require_f32_contiguous(q, "attention: q");
  require_f32_contiguous(k, "attention: k");
  require_f32_contiguous(v, "attention: v");
  require_f32_contiguous(out, "attention: out");
  require_writable(out, "attention: out");
  if (q.sizes().size() != 3) {
    throw std::invalid_argument("attention: q must be rank 3 [H, S, d]");
  }
  const Dim h = q.sizes()[0];
  const Dim s = q.sizes()[1];
  const Dim d = q.sizes()[2];
  if (h <= 0 || s <= 0 || d <= 0) {
    throw std::invalid_argument("attention: H, S, d must be positive");
  }
  // Grouped-query attention (ADR 0008 §2): k and v carry KV head counts that
  // divide H; query head h reads KV head h / (H / KV). KV == H is the
  // ungrouped case. The KV count is inferred from k's shape.
  if (k.sizes().size() != 3 || k.sizes()[0] <= 0 || h % k.sizes()[0] != 0) {
    throw std::invalid_argument(
        "attention: k must be rank 3 [KV, S, d] with KV dividing H");
  }
  const Dim kv = k.sizes()[0];
  require_shape(k, {kv, s, d}, "attention: k vs q");
  require_shape(v, {kv, s, d}, "attention: v vs k");
  require_shape(out, {h, s, d}, "attention: out vs q");
  if (mask.sizes().size() != 2) {
    throw std::invalid_argument("attention: mask must be rank 2 [S, S]");
  }
  require_shape(mask, {s, s}, "attention: mask");
  require_f32_contiguous(mask, "attention: mask");

  require_f32_contiguous(scratch.q_s, "attention: scratch.q_s");
  require_f32_contiguous(scratch.k_t, "attention: scratch.k_t");
  require_f32_contiguous(scratch.scores, "attention: scratch.scores");
  require_f32_contiguous(scratch.masked, "attention: scratch.masked");
  require_shape(scratch.q_s, {s, d}, "attention: scratch.q_s");
  require_shape(scratch.k_t, {d, s}, "attention: scratch.k_t");
  require_shape(scratch.scores, {s, s}, "attention: scratch.scores");
  require_shape(scratch.masked, {s, s}, "attention: scratch.masked");

  // Writable members must not be read-only; inputs may alias each other
  // (§6), but out and the scratch members must be disjoint from everything.
  require_writable(scratch.q_s, "attention: scratch.q_s");
  require_writable(scratch.k_t, "attention: scratch.k_t");
  require_writable(scratch.scores, "attention: scratch.scores");
  require_writable(scratch.masked, "attention: scratch.masked");

  const Tensor* inputs[] = {&q, &k, &v, &mask};
  const Tensor* owned[] = {&out, &scratch.q_s, &scratch.k_t, &scratch.scores,
                           &scratch.masked};
  for (std::size_t i = 0; i < 5; ++i) {
    for (const Tensor* in : inputs) {
      if (overlaps(*owned[i], *in)) {
        throw std::invalid_argument(
            "attention: out/scratch overlaps an input tensor");
      }
    }
    for (std::size_t j = i + 1; j < 5; ++j) {
      if (overlaps(*owned[i], *owned[j])) {
        throw std::invalid_argument(
            "attention: out and scratch members must be pairwise disjoint");
      }
    }
  }
  return Plan{h, kv, s, d, 1.0f / std::sqrt(static_cast<float>(d))};
}

// The explicit k^T materialisation (ADR 0006 §1.4): plain layout copy into
// the preallocated scratch.k_t, no allocation, no arithmetic.
void transpose_copy(const float* src, Dim rows, Dim cols, float* dst) {
  for (Dim r = 0; r < rows; ++r) {
    const float* row = src + r * cols;
    for (Dim c = 0; c < cols; ++c) {
      dst[c * rows + r] = row[c];
    }
  }
}

}  // namespace

void attention(const Tensor& q, const Tensor& k, const Tensor& v,
               const Tensor& mask, AttentionScratch& scratch, Tensor& out) {
  const Plan p = validate(q, k, v, mask, scratch, out);
  // Query heads are processed in ascending order and each KV group is
  // contiguous, so the k^T copy is redone only when the group changes. After
  // the call k_t holds the last head's KV group's k^T (the last group).
  const Dim group = p.h / p.kv;
  Dim copied_kv = -1;
  for (Dim h = 0; h < p.h; ++h) {
    const Dim kv_h = h / group;
    const Tensor q_h = detail::head_ro_view(q, h, p.s, p.d);
    const Tensor k_h = detail::head_ro_view(k, kv_h, p.s, p.d);
    const Tensor v_h = detail::head_ro_view(v, kv_h, p.s, p.d);
    Tensor out_h = detail::head_rw_view(out, h, p.s, p.d);
    ops::scale(q_h, p.alpha, scratch.q_s);
    if (kv_h != copied_kv) {
      transpose_copy(static_cast<const float*>(k_h.data()), p.s, p.d,
                     static_cast<float*>(scratch.k_t.data()));
      copied_kv = kv_h;
    }
    ops::matmul(scratch.q_s, scratch.k_t, scratch.scores);
    ops::add(scratch.scores, mask, scratch.masked);
    ops::softmax(scratch.masked, scratch.scores);
    ops::matmul(scratch.scores, v_h, out_h);
  }
}

}  // namespace forge::models
