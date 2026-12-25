#pragma once

// What a model directory says about generating with it. The command-line
// program and the C ABI both start from these.

#include <algorithm>
#include <cstdint>
#include <forge/formats/model_config.hpp>
#include <forge/models/loader.hpp>
#include <forge/sampling.hpp>
#include <optional>
#include <vector>

namespace forge::models {

// The ids that end a generation: every one of generation_config.json and of
// config.json, ascending, without repeats.
inline std::vector<std::int64_t> generation_stop_ids(const LoadedModel& model) {
  std::vector<std::int64_t> out = model.model_config.eos_token_ids;
  if (model.generation) {
    const auto& more = model.generation->eos_token_ids;
    out.insert(out.end(), more.begin(), more.end());
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// The sampling parameters of generation_config.json: greedy when it says
// do_sample is false, neutral values for absent keys (and for an absent file).
inline sampling::SamplingParams generation_sampling_defaults(
    const std::optional<formats::GenerationConfig>& generation) {
  sampling::SamplingParams p;
  if (!generation) return p;
  const formats::GenerationConfig& g = *generation;
  if (g.temperature) p.temperature = static_cast<float>(*g.temperature);
  if (g.top_k) p.top_k = static_cast<int>(*g.top_k);
  if (g.top_p) p.top_p = static_cast<float>(*g.top_p);
  if (g.repetition_penalty) {
    p.repetition_penalty = static_cast<float>(*g.repetition_penalty);
  }
  p.greedy = g.do_sample.has_value() && !*g.do_sample;
  return p;
}

}  // namespace forge::models
