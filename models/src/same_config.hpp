#pragma once

#include <forge/models/decoder.hpp>

namespace forge::models::detail {

inline bool same_config(const DecoderConfig& a, const DecoderConfig& b) {
  return a.vocab == b.vocab && a.d_model == b.d_model && a.layers == b.layers &&
         a.heads == b.heads && a.kv_heads == b.kv_heads &&
         a.d_head == b.d_head && a.ffn == b.ffn &&
         a.max_positions == b.max_positions && a.rms_eps == b.rms_eps &&
         a.rope_base == b.rope_base && a.tied_embeddings == b.tied_embeddings;
}

}  // namespace forge::models::detail
