#pragma once

// Loading a model directory into DecoderWeights (F-19, ADR 0014).
//
// The directory holds config.json and model.safetensors, and optionally
// generation_config.json. Only Qwen2ForCausalLM in one unsharded file, with
// BF16 or F32 weights, is loaded. The files are untrusted (ADR 0011).
//
// Every tensor is converted to F32 into memory the result owns; matrices are
// transposed from the file's [out, in] to [in, out]. The file is read with
// pread() and closed before load_model returns, so the directory may change
// afterwards. While it runs, the peak footprint is the F32 copy plus a few MiB
// of conversion buffers.

#include <cstdint>
#include <filesystem>
#include <forge/allocator.hpp>
#include <forge/formats/model_config.hpp>
#include <forge/models/decoder.hpp>
#include <optional>
#include <vector>

namespace forge::models {

struct LoadOptions {
  // Conversion threads; 0 chooses from the hardware (at most 8).
  int threads = 0;
  // Borrowed by the weight tensors: must outlive the LoadedModel.
  // nullptr: the default CPU allocator.
  Allocator* allocator = nullptr;
};

struct LoadedModel {
  DecoderConfig config;
  DecoderWeights weights;
  formats::ModelConfig model_config;
  // Absent when the directory has no generation_config.json.
  std::optional<formats::GenerationConfig> generation;

  // The ids that end a generation: those of generation_config.json, or else
  // those of config.json. May be empty.
  const std::vector<std::int64_t>& eos_token_ids() const;
};

// Throws formats::ParseError on anything wrong with the files (the message
// names the tensor or key), std::invalid_argument on a negative thread count,
// std::runtime_error when the F32 weights cannot fit in physical memory, and
// std::bad_alloc. Nothing partial is returned.
LoadedModel load_model(const std::filesystem::path& dir,
                       const LoadOptions& options = {});

}  // namespace forge::models
