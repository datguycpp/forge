#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/accelerators/metal_decoder.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace forge::accelerators {
namespace {

class CpuEngine final : public Engine {
 public:
  // `weights_owner`: the engine whose allocator the weights came from, if any.
  explicit CpuEngine(std::shared_ptr<Engine> weights_owner = nullptr)
      : weights_owner_(std::move(weights_owner)) {}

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

 private:
  std::shared_ptr<Engine> weights_owner_;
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

  std::string refuses(const models::DecoderConfig& config) const override {
    try {
      metal::Decoder::bytes_required(config, {1, 1});
    } catch (const std::invalid_argument& e) {
      return e.what();
    }
    return {};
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

void settle_engine(OpenedEngine& opened, BackendChoice choice,
                   const models::DecoderConfig& config) {
  std::string why = opened.engine->refuses(config);
  if (why.empty()) return;
  if (choice != BackendChoice::Auto) throw metal::Unavailable(why);
  opened = {std::make_shared<CpuEngine>(opened.engine), std::move(why)};
}

}  // namespace forge::accelerators
