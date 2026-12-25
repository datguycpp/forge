#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>

#include "commands.hpp"

namespace forge::metal {

struct MatmulParams {
  std::uint32_t m;
  std::uint32_t k;
  std::uint32_t n;
  std::uint32_t has_bias;
};

class MetalAllocator final : public Allocator {
 public:
  MetalAllocator(id<MTLDevice> device, std::size_t max_buffer_bytes,
                 std::size_t refuse_buffers_above);

  void* allocate(std::size_t bytes, std::size_t alignment) override;
  void deallocate(void* ptr, std::size_t bytes, std::size_t alignment) noexcept override;

  std::size_t allocated_bytes() const;
  std::optional<Ref> find(const void* p, std::size_t bytes) const;

 private:
  struct Allocation {
    id<MTLBuffer> buffer;
    std::size_t size;
  };

  id<MTLDevice> device_;
  std::size_t max_buffer_bytes_;
  std::size_t refuse_buffers_above_;
  std::size_t page_size_;
  mutable std::mutex mu_;
  std::map<std::uintptr_t, Allocation> allocations_;
  std::size_t allocated_bytes_ = 0;
};

struct Context::Impl {
  DeviceInfo info;
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> matmul_one_row;
  id<MTLComputePipelineState> matmul_tiled;
  std::function<bool()> fail_command_buffer;
  MetalAllocator allocator;

  Impl(DeviceInfo info_in, id<MTLDevice> device_in, id<MTLCommandQueue> q,
       id<MTLComputePipelineState> one_row, id<MTLComputePipelineState> tiled,
       std::function<bool()> fail_hook, std::size_t refuse_above)
      : info(std::move(info_in)),
        device(device_in),
        queue(q),
        matmul_one_row(one_row),
        matmul_tiled(tiled),
        fail_command_buffer(std::move(fail_hook)),
        allocator(device_in, info.max_buffer_bytes, refuse_above) {}
};

std::string format_command_buffer_error(MTLCommandBufferStatus status, NSError* error);

}  // namespace forge::metal
