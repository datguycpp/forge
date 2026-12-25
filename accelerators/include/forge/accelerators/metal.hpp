#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/allocator.hpp>
#include <memory>
#include <stdexcept>
#include <string>

// The Metal backend's device layer (ADR 0004). Plain C++: no Metal type is
// named here, and on a platform without Metal the same functions exist and say
// so.

namespace forge::metal {

// No usable GPU: not an Apple platform, no Metal device, or a GPU without the
// features the kernels need. what() says which.
class Unavailable : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The kernels did not compile or a pipeline could not be made. what() holds the
// compiler's message.
class ShaderError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A command buffer did not complete. what() holds Metal's error domain, code
// and description. Nothing the command buffer wrote may be used.
class DeviceError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct DeviceInfo {
  std::string name;
  std::size_t working_set_bytes = 0;  // recommendedMaxWorkingSetSize
  std::size_t max_buffer_bytes = 0;   // maxBufferLength
  std::size_t threadgroup_bytes = 0;  // maxThreadgroupMemoryLength
};

struct Availability {
  bool usable = false;
  std::string reason;  // why not; empty when usable
  DeviceInfo device;   // filled in whenever there is a device
};

// Looks for a device and checks its features. Compiles nothing; never throws
// except std::bad_alloc.
Availability availability();

// Counted from command buffers that Metal reported as completed, and from their
// GPUStartTime and GPUEndTime: work the CPU did cannot raise them.
struct GpuCounters {
  std::uint64_t command_buffers = 0;
  std::uint64_t dispatches = 0;
  double gpu_seconds = 0;  // sum of GPUEndTime - GPUStartTime
};

// One device with its queue, compiled kernels and memory. Immutable after
// creation apart from the allocator, which is thread-safe: a Context may be
// shared by any number of threads.
class Context {
 public:
  // Throws Unavailable, ShaderError or std::bad_alloc.
  static std::shared_ptr<Context> create();
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  const DeviceInfo& device() const;

  // Memory that the CPU and the GPU both address, one MTLBuffer in shared
  // storage per allocation, page aligned. Tensors made with it can be bound to
  // a kernel without a copy. allocate() throws std::bad_alloc when Metal
  // refuses the buffer, and std::invalid_argument on a bad alignment (more than
  // the page size included). The allocator lives as long as the Context, which
  // must therefore outlive every tensor made with it.
  Allocator& allocator();
  // Bytes in live allocations of allocator().
  std::size_t allocated_bytes() const;

  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  explicit Context(std::unique_ptr<Impl> impl);
  friend struct ContextFactory;
  std::unique_ptr<Impl> impl_;
};

}  // namespace forge::metal
