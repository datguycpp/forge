#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/accelerators/metal_decoder.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace forge::accelerators {
namespace {

class CpuEngine final : public Engine {
 public:
  Backend backend() const override { return Backend::Cpu; }
  std::string device_name() const override { return ""; }
  Allocator* weight_allocator() override { return nullptr; }

  std::unique_ptr<models::SequenceRunner> make_runner(
      const models::DecoderConfig& config,
      const models::DecoderWeights& weights,
      const models::RunnerOptions& options) override {
    return models::make_cpu_runner(config, weights, options);
  }

  std::size_t runner_bytes(
      const models::DecoderConfig& config,
      const models::RunnerOptions& options) const override {
    return models::cpu_runner_bytes(config, options);
  }
};

class MetalEngine final : public Engine {
 public:
  explicit MetalEngine(std::shared_ptr<metal::Context> context)
      : context_(std::move(context)) {}

  Backend backend() const override { return Backend::Metal; }
  std::string device_name() const override { return context_->device().name; }
  Allocator* weight_allocator() override { return &context_->allocator(); }

  std::unique_ptr<models::SequenceRunner> make_runner(
      const models::DecoderConfig& config,
      const models::DecoderWeights& weights,
      const models::RunnerOptions& options) override {
    return std::make_unique<metal::Decoder>(context_, config, weights, options);
  }

  std::size_t runner_bytes(
      const models::DecoderConfig& config,
      const models::RunnerOptions& options) const override {
    return metal::Decoder::bytes_required(config, options);
  }

 private:
  std::shared_ptr<metal::Context> context_;
};

}  // namespace

std::optional<BackendChoice> parse_backend(std::string_view name) {
  if (name == "auto") return BackendChoice::Auto;
  if (name == "cpu") return BackendChoice::Cpu;
  if (name == "metal") return BackendChoice::Metal;
  return std::nullopt;
}

const char* backend_name(Backend backend) {
  switch (backend) {
    case Backend::Cpu:
      return "cpu";
    case Backend::Metal:
      return "metal";
  }
  return "unknown";
}

OpenedEngine open_engine(BackendChoice choice) {
  if (choice == BackendChoice::Cpu) {
    return {std::make_shared<CpuEngine>(), {}};
  }
  if (choice == BackendChoice::Metal) {
    return {std::make_shared<MetalEngine>(metal::Context::create()), {}};
  }
  // Auto falls back only when Metal cannot be opened; std::bad_alloc escapes.
  try {
    return {std::make_shared<MetalEngine>(metal::Context::create()), {}};
  } catch (const metal::Unavailable& e) {
    return {std::make_shared<CpuEngine>(), e.what()};
  } catch (const metal::ShaderError& e) {
    return {std::make_shared<CpuEngine>(), e.what()};
  }
}

}  // namespace forge::accelerators
