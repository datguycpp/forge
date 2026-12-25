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

struct GatherParams {
  std::uint32_t m;
  std::uint32_t d;
  std::uint32_t vocab;
};

struct NormParams {
  std::uint32_t m;
  std::uint32_t d;
  float eps;
};

struct RopeParams {
  std::uint32_t m;
  std::uint32_t heads;
  std::uint32_t half_d;
  std::uint32_t first;
  float scale;
};

struct AttentionParams {
  std::uint32_t m;
  std::uint32_t past;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t d_head;
  std::uint32_t num_sg;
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

struct Pipelines {
  id<MTLComputePipelineState> matmul_one_row;
  id<MTLComputePipelineState> matmul_tiled;
  id<MTLComputePipelineState> matmul_one_row_bf16;
  id<MTLComputePipelineState> matmul_tiled_bf16;
  id<MTLComputePipelineState> matmul_one_row_q8;
  id<MTLComputePipelineState> matmul_tiled_q8;
  id<MTLComputePipelineState> matmul_one_row_q4;
  id<MTLComputePipelineState> matmul_tiled_q4;
  id<MTLComputePipelineState> gather;
  id<MTLComputePipelineState> gather_bf16;
  id<MTLComputePipelineState> gather_q8;
  id<MTLComputePipelineState> gather_q4;
  id<MTLComputePipelineState> norm;
  id<MTLComputePipelineState> rope;
  id<MTLComputePipelineState> attention;
  id<MTLComputePipelineState> attention_rows;
  id<MTLComputePipelineState> swiglu;
  id<MTLComputePipelineState> add;
};

struct Context::Impl {
  DeviceInfo info;
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  Pipelines pipelines;
  std::function<bool()> fail_command_buffer;
  MetalAllocator allocator;

  Impl(DeviceInfo info_in, id<MTLDevice> device_in, id<MTLCommandQueue> q, Pipelines pso,
       std::function<bool()> fail_hook, std::size_t refuse_above)
      : info(std::move(info_in)),
        device(device_in),
        queue(q),
        pipelines(std::move(pso)),
        fail_command_buffer(std::move(fail_hook)),
        allocator(device_in, info.max_buffer_bytes, refuse_above) {}
};

std::string format_command_buffer_error(MTLCommandBufferStatus status, NSError* error);

}  // namespace forge::metal
