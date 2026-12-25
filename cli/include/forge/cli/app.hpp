// The `forge` program, with its input and output behind an interface so that
// tests can drive it.
#pragma once

#include <atomic>
#include <cstddef>
#include <forge/accelerators/backend.hpp>
#include <forge/cli/options.hpp>
#include <forge/formats/model_config.hpp>
#include <forge/sampling.hpp>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace forge::cli {

enum class Read { Ok, End, Interrupted, Failed, TooLong };

class Io {
 public:
  virtual ~Io() = default;

  // Writes all of `text` to standard output and flushes. 0, or an errno value.
  virtual int write_out(std::string_view text) = 0;
  virtual void write_err(std::string_view text) = 0;
  virtual Read read_all(std::string& into, std::size_t max_bytes) = 0;
  // One line without its newline; a last line without one counts.
  virtual Read read_line(std::string& into, std::size_t max_bytes) = 0;
  virtual bool out_is_terminal() const = 0;
  virtual bool in_is_terminal() const = 0;
  // Starts catching Ctrl-C for an interactive session and returns the flag it
  // sets.
  virtual const std::atomic<bool>* catch_interrupts() = 0;
  virtual void clear_interrupt() = 0;
};

struct Settings {
  // Cap on the decoder's memory (KV cache and scratch; the workspace with
  // --no-cache). 0: half of the physical memory.
  std::size_t memory_limit = 0;
  // For tests; empty uses accelerators::open_engine.
  std::function<accelerators::OpenedEngine(accelerators::BackendChoice)>
      open_engine;
};

// The model's sampling defaults with the options applied on top (ADR 0015).
sampling::SamplingParams sampling_params(
    const Options& options,
    const std::optional<formats::GenerationConfig>& generation);

// Returns the exit code: 0 ok, 1 runtime error, 2 usage error.
int run(const Options& options, Io& io, const Settings& settings = {});

}  // namespace forge::cli
