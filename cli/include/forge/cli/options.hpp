// Command-line arguments of `forge`, and the text checks it needs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/accelerators/backend.hpp>
#include <forge/models/weight_type.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace forge::cli {

struct Options {
  bool help = false;
  bool version = false;
  std::string model;
  std::optional<std::string> prompt;  // "-": read standard input
  std::optional<std::string> system;
  bool raw = false;
  std::optional<std::int64_t> max_tokens;
  std::optional<float> temperature;
  std::optional<int> top_k;
  std::optional<float> top_p;
  std::optional<float> repetition_penalty;
  bool greedy = false;
  std::optional<std::uint64_t> seed;
  std::optional<int> threads;
  bool stats = false;
  bool print_ids = false;
  bool no_cache = false;
  // Auto unless --backend is given. --no-cache runs on the CPU only.
  accelerators::BackendChoice backend = accelerators::BackendChoice::Auto;
  // Auto unless --weights is given. --no-cache runs with f32 weights only.
  models::WeightType weights = models::WeightType::Auto;
};

// Parses argv without its first element. Returns a message for the user when
// the arguments are not acceptable; nothing is guessed or repaired.
std::optional<std::string> parse_options(std::span<const char* const> args,
                                         Options& out);

std::string_view usage_text();

bool is_valid_utf8(std::string_view bytes);

// Model output made safe for a terminal: C0 controls except newline and tab,
// DEL and C1 controls become visible escapes. `text` is valid UTF-8.
std::string terminal_safe(std::string_view text);

}  // namespace forge::cli
