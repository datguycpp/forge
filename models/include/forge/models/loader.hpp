#pragma once

// Loading a model directory into DecoderWeights (F-19, ADR 0014).
//
// The directory holds config.json, the weights (formats::TensorFiles: one
// model.safetensors, or shards with an index) and optionally
// generation_config.json. Only Qwen2ForCausalLM with BF16 or F32 weights is
// loaded. The files are untrusted (ADR 0011).
//
// Every tensor is converted into memory the result owns: gains and biases to
// F32, matrices to the dtype that LoadOptions::weights asks for (ADR 0018),
// transposed from the file's [out, in] to [in, out]. The files are read with
// pread() and closed before load_model returns, so the directory may change
// afterwards. While it runs, the peak footprint is the result plus a few MiB of
// conversion buffers per thread: on the way to another dtype, only the rows
// being converted are held in F32.

#include <cstdint>
#include <filesystem>
#include <forge/allocator.hpp>
#include <forge/formats/model_config.hpp>
#include <forge/models/decoder.hpp>
#include <forge/models/weight_type.hpp>
#include <optional>
#include <vector>

namespace forge::models {

struct LoadOptions {
  // Conversion threads; 0 chooses from the hardware (at most 8).
  int threads = 0;
  // Borrowed by the weight tensors: must outlive the LoadedModel.
  // nullptr: the default CPU allocator.
  Allocator* allocator = nullptr;
  // F32 is what decoder_forward() needs; the command line, the C interface and
  // Rust ask for Auto unless told otherwise.
  WeightType weights = WeightType::F32;
};

struct LoadedModel {
  DecoderConfig config;
  DecoderWeights weights;
  formats::ModelConfig model_config;
  // Absent when the directory has no generation_config.json.
  std::optional<formats::GenerationConfig> generation;
  // What Auto became, or the type that was asked for. Never Auto.
  WeightType weight_type = WeightType::F32;

  // The ids that end a generation: those of generation_config.json, or else
  // those of config.json. May be empty.
  const std::vector<std::int64_t>& eos_token_ids() const;
};

// Throws formats::ParseError on anything wrong with the files (the message
// names the tensor or key), std::invalid_argument on a negative thread count,
// std::runtime_error when the converted weights cannot fit in physical memory,
// and std::bad_alloc. Nothing partial is returned.
LoadedModel load_model(const std::filesystem::path& dir,
                       const LoadOptions& options = {});

}  // namespace forge::models
