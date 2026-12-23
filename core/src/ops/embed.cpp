#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ops_util.hpp"

namespace forge::ops {

void embed(const Tensor& ids, const Tensor& table, Tensor& out) {
  const char* op = "embed";
  if (ids.sizes().size() != 1) {
    throw std::invalid_argument(std::string(op) + ": ids must be rank 1");
  }
  const float* pid = ops_internal::require_f32_contiguous(ids, "ids");
  const float* ptab = ops_internal::require_f32_contiguous(table, "table");
  if (table.sizes().size() != 2) {
    throw std::invalid_argument(std::string(op) + ": table must be rank 2");
  }
  if (out.sizes().size() != 2 || out.sizes()[0] != ids.sizes()[0] ||
      out.sizes()[1] != table.sizes()[1]) {
    throw std::invalid_argument(std::string(op) + ": out must be [S, d]");
  }
  const Dim vocab = table.sizes()[0];
  const Dim d = table.sizes()[1];
  // Regime bound (bob's #29 probe finding): F32 carries exact integers only
  // up to 2^24 — beyond it the range and integrality checks both pass on a
  // *rounded* id and the gather is silently wrong. State the boundary; do
  // not silently cross it.
  if (vocab > 16777216.0f) {  // 2^24, exactly representable threshold
    throw std::invalid_argument(
        std::string(op) +
        ": vocab exceeds 2^24 — ids are no longer exactly representable in "
        "F32; ids would round silently");
  }
  float* pout = ops_internal::require_writable_f32_out(out, out.sizes(), op);
  const Tensor* inputs[] = {&ids, &table};
  ops_internal::require_out_disjoint(out, inputs, 2, op);

  const Dim s = ids.sizes()[0];
  if (s == 0) return;  // vacuous; no dereference of a null buffer
  for (Dim i = 0; i < s; ++i) {
    const float v = pid[i];
    // NaN fails both tests: !(NaN >= 0) and NaN != floor(NaN).
    if (!(v >= 0.0f && v < static_cast<float>(vocab))) {
      throw std::invalid_argument(std::string(op) + ": id out of range at [" +
                                  std::to_string(i) + "]");
    }
    if (v != std::floor(v)) {
      throw std::invalid_argument(std::string(op) + ": id not integral at [" +
                                  std::to_string(i) + "]");
    }
  }
  // Exact row copies — gather is data movement, no arithmetic.
  const auto* tab = static_cast<const char*>(static_cast<const void*>(ptab));
  auto* dst = static_cast<char*>(static_cast<void*>(pout));
  const std::size_t row_bytes = static_cast<std::size_t>(d) * sizeof(float);
  for (Dim i = 0; i < s; ++i) {
    const Dim id = static_cast<Dim>(pid[i]);
    std::memcpy(dst + i * row_bytes, tab + id * row_bytes, row_bytes);
  }
}

}  // namespace forge::ops
