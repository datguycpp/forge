#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/accelerators/metal.hpp>
#include <forge/shape.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <string>

// Internal: the kernels, for the Metal decoder and for the kernel tests.
// Plain C++, no Metal type.

namespace forge::metal {

// Bytes inside an allocation of Context::allocator(): the buffer and an offset.
// Borrowed: the allocation must stay alive until the commands that use it ran.
struct Ref {
  void* buffer = nullptr;  // id<MTLBuffer>, not retained
  std::size_t offset = 0;

  explicit operator bool() const { return buffer != nullptr; }
  Ref floats(Dim n) const {
    return {buffer, offset + static_cast<std::size_t>(n) * sizeof(float)};
  }
};

// Where `bytes` bytes at `p` live, or nullopt when any of them is outside the
// context's allocations.
std::optional<Ref> find(const Context& context, const void* p,
                        std::size_t bytes);

// One command buffer with one serial compute encoder: every kernel sees what
// the ones before it wrote. Matrices are row-major and packed. Sizes are
// checked (std::invalid_argument for a size below 1 or one that does not fit in
// 32 bits); the caller guarantees that the Refs are large enough and that an
// output overlaps no input unless said otherwise.
//
// CPU writes must be finished before run(); outputs may be read by the CPU
// after run() returned. No kernel reads or writes outside the given sizes.
class Commands {
 public:
  explicit Commands(Context& context);
  ~Commands();  // without run(): nothing is executed
  Commands(const Commands&) = delete;
  Commands& operator=(const Commands&) = delete;

  // out[m, n] = a[m, k] @ w[k, n], plus bias[n] on every row if given: the sum
  // over k first, then one rounded addition.
  void matmul(Ref a, Ref w, Ref out, Dim m, Dim k, Dim n, Ref bias = {});

  // Commits, waits until the GPU is done, and adds to `counters`. Throws
  // DeviceError when the command buffer did not complete; `counters` is then
  // unchanged. Call once.
  void run(GpuCounters& counters);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Failures that cannot be produced on demand, for the tests of what follows
// them.
struct TestHooks {
  // Compiled instead of the kernels when not empty.
  std::string source;
  // allocate() behaves as if Metal had refused a buffer above this many bytes.
  std::size_t refuse_buffers_above = static_cast<std::size_t>(-1);
  // Asked after each completed command buffer; true makes run() treat it as
  // failed, with an error made up by the hook's caller.
  std::function<bool()> fail_command_buffer;
  // create() behaves as on a machine without a Metal device.
  bool no_device = false;
  // Go on with a device that lacks the required GPU family, to see how far it
  // gets.
  bool any_family = false;
};
std::shared_ptr<Context> create_context_for_test(const TestHooks& hooks);

// The Apple GPU families the device reports, as " 1 2 3"; "" without a device.
std::string apple_families();

}  // namespace forge::metal
