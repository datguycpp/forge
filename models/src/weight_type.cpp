#include <forge/models/weight_type.hpp>
#include <stdexcept>

namespace forge::models {

std::optional<WeightType> parse_weight_type(std::string_view name) {
  for (const WeightType type :
       {WeightType::Auto, WeightType::F32, WeightType::BF16, WeightType::Int8,
        WeightType::Int4}) {
    if (name == weight_type_name(type)) return type;
  }
  return std::nullopt;
}

const char* weight_type_name(WeightType type) {
  switch (type) {
    case WeightType::Auto:
      return "auto";
    case WeightType::F32:
      return "f32";
    case WeightType::BF16:
      return "bf16";
    case WeightType::Int8:
      return "int8";
    case WeightType::Int4:
      return "int4";
  }
  return "unknown";
}

DType matrix_dtype(WeightType type, MatrixRole role) {
  switch (type) {
    case WeightType::F32:
      return DType::F32;
    case WeightType::BF16:
      return DType::BF16;
    case WeightType::Int8:
      return DType::Q8;
    case WeightType::Int4:
      switch (role) {
        case MatrixRole::Token:
        case MatrixRole::Head:
        case MatrixRole::V:
        case MatrixRole::Down:
          return DType::Q8;
        case MatrixRole::Q:
        case MatrixRole::K:
        case MatrixRole::O:
        case MatrixRole::Gate:
        case MatrixRole::Up:
          return DType::Q4;
      }
      break;
    case WeightType::Auto:
      break;
  }
  throw std::invalid_argument("matrix_dtype: no such weight type");
}

}  // namespace forge::models
