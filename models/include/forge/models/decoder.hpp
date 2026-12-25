#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/allocator.hpp>
#include <forge/models/block.hpp>
#include <forge/tensor.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

// The assembled decoder (F-16, ADR 0010):
//
//   ids -> embedding -> layers x models::block() -> final RMSNorm * gain
//       -> logits
//
// Every projection is matmul(x [S, in], w [in, out]). The token matrix is kept
// as [d_model, vocab]: logits use it as it is (out = vocab), and the embedding
// gathers its columns. A model with tied embeddings therefore holds one copy.
// Positions are 0 .. S-1; there is no KV cache yet.
//
// All checks run before anything is written. A throwing call leaves `logits`
// untouched.

namespace forge::models {

struct DecoderConfig {
  Dim vocab;
  Dim d_model;  // must equal heads * d_head
  Dim layers;
  Dim heads;
  Dim kv_heads;  // divides heads
  Dim d_head;    // even (RoPE half-split)
  Dim ffn;
  Dim max_positions;
  float rms_eps;
  double rope_base;
  bool tied_embeddings;
};

// Throws std::invalid_argument on a geometry the decoder cannot run.
void validate_decoder_config(const DecoderConfig& config);

// One layer's weights, shapes as in BlockWeights: matrices [in, out], vectors
// rank 1. A matrix may have any DType (ADR 0018), each its own; vectors are
// F32. A Tensor is a handle: it may own its buffer or view a caller's (for
// example mapped file memory, which must then outlive the weights). The norm
// gains are required (Qwen2 has them; a model without can pass ones, which
// changes no bit). Each q/k/v bias is optional.
struct DecoderLayerWeights {
  Tensor wq;      // [d_model, heads*d_head]
  Tensor wk;      // [d_model, kv_heads*d_head]
  Tensor wv;      // [d_model, kv_heads*d_head]
  Tensor wo;      // [heads*d_head, d_model]
  Tensor w_gate;  // [d_model, ffn]
  Tensor w_up;    // [d_model, ffn]
  Tensor w_down;  // [ffn, d_model]
  Tensor g1;      // [d_model] gain of the norm before attention
  Tensor g2;      // [d_model] gain of the norm before the MLP
  std::optional<Tensor> bq = std::nullopt;  // [heads*d_head]
  std::optional<Tensor> bk = std::nullopt;  // [kv_heads*d_head]
  std::optional<Tensor> bv = std::nullopt;  // [kv_heads*d_head]
};

struct DecoderWeights {
  // [d_model, vocab]: column t is the vector of token t. This is the transpose
  // of the [vocab, d_model] layout of a PyTorch embedding.
  Tensor embedding;
  std::vector<DecoderLayerWeights> layers;  // config.layers entries, in order
  Tensor final_gain;                        // [d_model]
  // Output projection [d_model, vocab]. Present exactly when the config's
  // tied_embeddings is false; when tied, `embedding` is the head.
  std::optional<Tensor> head = std::nullopt;
};

// Load-time audit: counts, dtypes, contiguity and exact shapes. The message
// names the layer and the weight.
void validate_decoder_weights(const DecoderConfig& config,
                              const DecoderWeights& weights);

// Memory the weights take, padding of block formats included; a tied token
// matrix counts once.
std::size_t weight_bytes(const DecoderWeights& weights);

enum class DecoderStage {
  Embedding,  // [S, d_model], layer = -1
  Layer,      // [S, d_model] output of block `layer` (0-based)
  FinalNorm,  // [S, d_model] after the final gain, layer = -1
};

// Called with a read-only view that is valid only during the call. It must not
// use the workspace of the running forward. If it throws, `logits` is
// untouched. Unset costs nothing.
using DecoderObserver =
    std::function<void(DecoderStage stage, Dim layer, const Tensor& out)>;

// Every buffer of a forward pass for up to `capacity` positions, in one
// allocation of bytes_required() bytes, with the RoPE tables for positions
// 0 .. capacity-1 (computed in F64, cast to F32: ADR 0005). `allocator` is
// borrowed (nullptr: the default CPU allocator) and must outlive the
// workspace. Move-only; one forward at a time. A moved-from workspace can only
// be destroyed or assigned to: decoder_forward and the accessors below throw
// std::invalid_argument on it.
class DecoderWorkspace {
 public:
  DecoderWorkspace(const DecoderConfig& config, Dim capacity,
                   Allocator* allocator = nullptr);
  DecoderWorkspace(DecoderWorkspace&&) noexcept;
  DecoderWorkspace& operator=(DecoderWorkspace&&) noexcept;
  DecoderWorkspace(const DecoderWorkspace&) = delete;
  DecoderWorkspace& operator=(const DecoderWorkspace&) = delete;
  ~DecoderWorkspace();

  // Bytes the workspace takes from its allocator. Grows with capacity^2
  // (attention scores). Throws std::invalid_argument on a bad config or
  // capacity, including a size that does not fit.
  static std::size_t bytes_required(const DecoderConfig& config, Dim capacity);

  const DecoderConfig& config() const;
  Dim capacity() const;

  // The RoPE tables in use, [capacity, d_head/2], read-only.
  const Tensor& rope_cos() const;
  const Tensor& rope_sin() const;

 private:
  struct Impl;
  Impl& impl() const;  // throws when moved-from
  friend void decoder_forward(const DecoderConfig&, const DecoderWeights&,
                              std::span<const std::int32_t>, DecoderWorkspace&,
                              Tensor&, const DecoderObserver&);
  std::unique_ptr<Impl> impl_;
};

// The reference path: F32 weights only (std::invalid_argument for a matrix of
// another dtype; CachedDecoder and the Metal decoder run those).
//
// Runs the decoder over `ids` (1 <= S <= workspace capacity, every id in
// [0, vocab)). `logits` is a writable contiguous F32 [n, vocab] with
// 1 <= n <= S and receives the logits of the LAST n positions: n = 1 for
// generation, n = S for every position. The rows are bit-identical either way.
// `config` must equal the one the workspace was made with.
void decoder_forward(const DecoderConfig& config, const DecoderWeights& weights,
                     std::span<const std::int32_t> ids,
                     DecoderWorkspace& workspace, Tensor& logits,
                     const DecoderObserver& observer = {});

}  // namespace forge::models
