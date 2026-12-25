#pragma once

#include <cstddef>
#include <forge/allocator.hpp>
#include <forge/models/decoder.hpp>
#include <forge/models/sequence_runner.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

// Choosing where a model runs (ADR 0004 §2).

namespace forge::accelerators {

enum class Backend { Cpu, Metal };
enum class BackendChoice { Auto, Cpu, Metal };

// "auto", "cpu" or "metal".
std::optional<BackendChoice> parse_backend(std::string_view name);
const char* backend_name(Backend backend);

// A backend that is ready to run models. Must outlive the weights made with
// weight_allocator() and every runner.
class Engine {
 public:
  virtual ~Engine() = default;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  virtual Backend backend() const = 0;
  // The GPU's name, or "" on the CPU.
  virtual std::string device_name() const = 0;
  // For models::LoadOptions::allocator: memory this backend uses in place.
  virtual Allocator* weight_allocator() = 0;
  // `weights` is borrowed by the runner.
  virtual std::unique_ptr<models::SequenceRunner> make_runner(
      const models::DecoderConfig& config,
      const models::DecoderWeights& weights,
      const models::RunnerOptions& options) = 0;
  virtual std::size_t runner_bytes(
      const models::DecoderConfig& config,
      const models::RunnerOptions& options) const = 0;

 protected:
  Engine() = default;
};

struct OpenedEngine {
  std::shared_ptr<Engine> engine;
  // Only after Auto fell back to the CPU: why Metal could not be used.
  std::string fallback_reason;
};

// Cpu always succeeds. Metal throws metal::Unavailable, metal::ShaderError or
// std::bad_alloc and never gives a CPU engine. Auto takes Metal when it can be
// opened and the CPU otherwise.
OpenedEngine open_engine(BackendChoice choice);

}  // namespace forge::accelerators
