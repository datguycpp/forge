#pragma once

#include <forge/models/block.hpp>

namespace forge::models::detail {

// validate_block_weights(), and with `any_matrix_dtype` the same without the
// demand that the matrices are F32 (ADR 0018). Vectors always are.
void check_block_weights(const BlockWeights& weights, Dim d_model, Dim kv_dim,
                         Dim ffn, bool any_matrix_dtype);

}  // namespace forge::models::detail
