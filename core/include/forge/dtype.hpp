#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace forge {

// M1 implements F32 only; new values arrive with their kernels (ADR 0002 §3).
enum class DType : std::uint8_t { F32 };

// Bytes per element of `dtype`.
constexpr std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return sizeof(float);
  }
  throw std::invalid_argument("forge::dtype_size: unsupported dtype");
}

}  // namespace forge
