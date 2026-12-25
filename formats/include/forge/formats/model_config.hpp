#pragma once

// config.json and generation_config.json (ADR 0011). Strict about everything
// that changes the math: FORGE implements one architecture, and a setting it
// does not implement is an error that names the key and value.

#include <cstdint>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace forge::formats {

// A Qwen2ForCausalLM configuration: silu MLP, q/k/v biases and no o bias,
// plain rotary embedding, full causal attention.
struct ModelConfig {
  std::int64_t vocab_size = 0;
  std::int64_t hidden_size = 0;
  std::int64_t num_hidden_layers = 0;
  std::int64_t num_attention_heads = 0;
  std::int64_t num_key_value_heads = 0;  // divides num_attention_heads
  std::int64_t head_dim = 0;  // hidden_size / num_attention_heads, even
  std::int64_t intermediate_size = 0;
  std::int64_t max_position_embeddings = 0;
  float rms_norm_eps = 0;
  double rope_theta = 0;
  bool tie_word_embeddings = false;
  std::int64_t parameter_count = 0;  // tied embeddings counted once
  std::optional<std::int64_t> bos_token_id;
  std::vector<std::int64_t> eos_token_ids;  // empty when absent
  // Keys FORGE does not know. They had no effect; show them to the user.
  // Raw file text: pass each through printable() (formats/printable.hpp).
  std::vector<std::string> ignored_keys;
};

// Every field is optional; absent and null are the same.
struct GenerationConfig {
  std::optional<std::int64_t> bos_token_id;
  std::optional<std::int64_t> pad_token_id;
  std::vector<std::int64_t> eos_token_ids;
  std::optional<double> temperature;         // [0, 100]
  std::optional<double> top_p;               // (0, 1]
  std::optional<std::int64_t> top_k;         // [0, 2^31), 0 is off
  std::optional<double> repetition_penalty;  // (0, 100]
  std::optional<bool> do_sample;
  std::vector<std::string> ignored_keys;  // raw file text, see above
};

// All throw ParseError.
ModelConfig parse_model_config(std::string_view json);
ModelConfig load_model_config(const std::filesystem::path& config_json);
GenerationConfig parse_generation_config(std::string_view json);
GenerationConfig load_generation_config(
    const std::filesystem::path& generation_config_json);

}  // namespace forge::formats
