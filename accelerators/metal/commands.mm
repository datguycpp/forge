#include <cstdint>
#include <limits>
#include <stdexcept>

#include "commands.hpp"
#include "context_impl.h"

namespace forge::metal {

namespace {

std::uint32_t check_dim(Dim d, const char* name) {
  if (d < 1 || d > static_cast<Dim>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument(std::string("Commands::matmul: ") + name +
                                " must be in [1, UINT32_MAX]");
  }
  return static_cast<std::uint32_t>(d);
}

}  // namespace

struct Commands::Impl {
  Context& context;
  id<MTLCommandBuffer> command_buffer = nil;
  id<MTLComputeCommandEncoder> encoder = nil;
  std::uint64_t dispatches = 0;
  bool ran = false;

  explicit Impl(Context& ctx) : context(ctx) {}
};

Commands::Commands(Context& context) : impl_(std::make_unique<Impl>(context)) {
  @autoreleasepool {
    MTLCommandBufferDescriptor* desc = [[MTLCommandBufferDescriptor alloc] init];
    desc.retainedReferences = YES;
    desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    id<MTLCommandBuffer> cb = [context.impl().queue commandBufferWithDescriptor:desc];
    if (cb == nil) {
      throw std::bad_alloc();
    }
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (enc == nil) {
      throw std::bad_alloc();
    }
    impl_->command_buffer = cb;
    impl_->encoder = enc;
  }
}

Commands::~Commands() {
  @autoreleasepool {
    if (impl_ != nullptr && impl_->encoder != nil) {
      [impl_->encoder endEncoding];
      impl_->encoder = nil;
    }
  }
}

void Commands::matmul(Ref a, Ref w, Ref out, Dim m, Dim k, Dim n, Ref bias) {
  if (impl_->ran) {
    throw std::logic_error("Commands::matmul: run() was already called");
  }
  if (!a || !w || !out) {
    throw std::invalid_argument("Commands::matmul: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "m");
  const std::uint32_t ku = check_dim(k, "k");
  const std::uint32_t nu = check_dim(n, "n");

  const MatmulParams params{mu, ku, nu, bias ? 1u : 0u};
  // Bind a read-only buffer at index 3 when no bias is given so Metal shader
  // validation sees a valid binding at every parameter slot.
  const Ref bias_ref = bias ? bias : a;

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    if (mu == 1u) {
      [enc setComputePipelineState:ctx.matmul_one_row];
    } else {
      [enc setComputePipelineState:ctx.matmul_tiled];
    }
    [enc setBuffer:(__bridge id<MTLBuffer>)a.buffer offset:a.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.buffer offset:w.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)bias_ref.buffer offset:bias_ref.offset atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];

    if (mu == 1u) {
      const NSUInteger groups_x = (static_cast<NSUInteger>(nu) + 127u) / 128u;
      [enc dispatchThreadgroups:MTLSizeMake(groups_x, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      const NSUInteger groups_x = (static_cast<NSUInteger>(nu) + 31u) / 32u;
      const NSUInteger groups_y = (static_cast<NSUInteger>(mu) + 15u) / 16u;
      [enc dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }
  impl_->dispatches += 1;
}

void Commands::run(GpuCounters& counters) {
  if (impl_->ran) {
    throw std::logic_error("Commands::run: called more than once");
  }
  impl_->ran = true;

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    impl_->encoder = nil;
    id<MTLCommandBuffer> cb = impl_->command_buffer;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const MTLCommandBufferStatus status = cb.status;
    if (status != MTLCommandBufferStatusCompleted) {
      throw DeviceError(format_command_buffer_error(status, cb.error));
    }

    const auto& fail_hook = impl_->context.impl().fail_command_buffer;
    if (fail_hook && fail_hook()) {
      NSError* synthetic = [NSError
          errorWithDomain:@"forge.metal.test"
                     code:1
                 userInfo:@{NSLocalizedDescriptionKey : @"simulated command buffer failure"}];
      throw DeviceError(format_command_buffer_error(MTLCommandBufferStatusError, synthetic));
    }

    const double start = cb.GPUStartTime;
    const double end = cb.GPUEndTime;
    counters.command_buffers += 1;
    counters.dispatches += impl_->dispatches;
    if (end > start) {
      counters.gpu_seconds += end - start;
    }
  }
}

}  // namespace forge::metal
