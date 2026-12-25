#pragma once

#include <forge/dtype.hpp>
#include <optional>
#include <string_view>

// How a model's weight matrices are held in memory (ADR 0018). Norm gains and
// biases are F32 whatever the choice.

namespace forge::models {

enum class WeightType {
  // What the files hold: BF16 when every matrix is stored as BF16, else F32.
  // Loses nothing.
  Auto,
  F32,
  // Exact for weights stored as BF16; F32 ones are rounded.
  BF16,
  // Q8 for every matrix.
  Int8,
  // Q4, except for Q8 in the matrices that INT4 hurts most: the token matrix,
  // an untied head, v_proj and down_proj.
  Int4,
};

enum class MatrixRole { Token, Head, Q, K, V, O, Gate, Up, Down };

// "auto", "f32", "bf16", "int8" or "int4".
std::optional<WeightType> parse_weight_type(std::string_view name);
const char* weight_type_name(WeightType type);

// The dtype of a matrix. `type` is not Auto (std::invalid_argument).
DType matrix_dtype(WeightType type, MatrixRole role);

}  // namespace forge::models
