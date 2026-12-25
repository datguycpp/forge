#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace forge {

// F32 is the compute type. The others are weight storage types (ADR 0018): only
// a weight matrix can have them, and only the matmul and embedding paths of the
// cached decoders read them. The public ops take F32 alone.
//
// Q8 and Q4 are block formats, laid out by forge/quant.hpp. A tensor of such a
// type has rank 2, [in, out], and no meaningful strides.
enum class DType : std::uint8_t { F32, BF16, Q8, Q4 };

constexpr bool is_block_dtype(DType dtype) {
  return dtype == DType::Q8 || dtype == DType::Q4;
}

constexpr const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return "F32";
    case DType::BF16:
      return "BF16";
    case DType::Q8:
      return "Q8";
    case DType::Q4:
      return "Q4";
  }
  return "?";
}

// Bytes per element of `dtype`. Block formats have none: throws
// std::invalid_argument (use Tensor::byte_size).
constexpr std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return sizeof(float);
    case DType::BF16:
      return 2;
    case DType::Q8:
    case DType::Q4:
      break;
  }
  throw std::invalid_argument("forge::dtype_size: unsupported dtype");
}

}  // namespace forge
