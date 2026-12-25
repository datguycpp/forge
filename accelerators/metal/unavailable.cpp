#include "commands.hpp"

namespace forge::metal {

namespace {

constexpr const char* kUnavailableReason =
    "Metal is only available on Apple platforms";

}  // namespace

struct Context::Impl {};
struct Commands::Impl {};

Availability availability() {
  Availability out;
  out.usable = false;
  out.reason = kUnavailableReason;
  return out;
}

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Context::~Context() = default;

std::shared_ptr<Context> Context::create() {
  throw Unavailable(kUnavailableReason);
}

const DeviceInfo& Context::device() const {
  throw Unavailable(kUnavailableReason);
}

Allocator& Context::allocator() { throw Unavailable(kUnavailableReason); }

std::size_t Context::allocated_bytes() const { return 0; }

std::optional<Ref> find(const Context&, const void*, std::size_t) {
  return std::nullopt;
}

Commands::Commands(Context&) { throw Unavailable(kUnavailableReason); }

Commands::~Commands() = default;

void Commands::matmul(Ref, Weight, Ref, Dim, Dim, Dim, Ref) {
  throw Unavailable(kUnavailableReason);
}

void Commands::gather(Weight, Ref, Ref, Dim, Dim, Dim) {
  throw Unavailable(kUnavailableReason);
}

void Commands::norm(Ref, Ref, Ref, Dim, Dim, float) {
  throw Unavailable(kUnavailableReason);
}

void Commands::rope(Ref, Ref, Ref, Dim, Dim, Dim, Dim, float) {
  throw Unavailable(kUnavailableReason);
}

void Commands::attention(Ref, Ref, Ref, Ref, Dim, Dim, Dim, Dim, Dim) {
  throw Unavailable(kUnavailableReason);
}

void Commands::swiglu(Ref, Ref, Ref, Dim) {
  throw Unavailable(kUnavailableReason);
}

void Commands::add(Ref, Ref, Dim) { throw Unavailable(kUnavailableReason); }

void Commands::overlap() {}

void Commands::run(GpuCounters&) { throw Unavailable(kUnavailableReason); }

std::shared_ptr<Context> create_context_for_test(const TestHooks&) {
  throw Unavailable(kUnavailableReason);
}

std::string apple_families() { return {}; }

}  // namespace forge::metal
