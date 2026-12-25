#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "commands.hpp"
#include "context_impl.h"

namespace forge::metal {

namespace {

std::uint32_t check_dim(Dim d, const char* op, const char* name) {
  if (d < 1 || d > static_cast<Dim>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument(std::string(op) + ": " + name + " must be in [1, UINT32_MAX]");
  }
  return static_cast<std::uint32_t>(d);
}

std::uint32_t check_nonneg_dim(Dim d, const char* op, const char* name) {
  if (d < 0 || d > static_cast<Dim>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::invalid_argument(std::string(op) + ": " + name + " must be in [0, UINT32_MAX]");
  }
  return static_cast<std::uint32_t>(d);
}

// SIMD-groups that share the positions of eight rows of attention.
constexpr std::size_t kRowsSimdGroups = 2;  // measured, ADR 0004 §7

}  // namespace

struct Commands::Impl {
  Context& context;
  id<MTLCommandBuffer> command_buffer = nil;
  id<MTLComputeCommandEncoder> encoder = nil;
  std::uint64_t dispatches = 0;
  bool ran = false;
  bool overlap_next = false;

  explicit Impl(Context& ctx) : context(ctx) {}

  // Before every dispatch. The encoder is concurrent, so the order comes from
  // these barriers alone.
  void begin_dispatch() {
    if (dispatches != 0 && !overlap_next) {
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    overlap_next = false;
    dispatches += 1;
  }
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
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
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

void Commands::matmul(Ref a, Weight w, Ref out, Dim m, Dim k, Dim n, Ref bias) {
  if (impl_->ran) {
    throw std::logic_error("Commands::matmul: run() was already called");
  }
  if (!a || !w.ref || !out) {
    throw std::invalid_argument("Commands::matmul: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "Commands::matmul", "m");
  const std::uint32_t ku = check_dim(k, "Commands::matmul", "k");
  const std::uint32_t nu = check_dim(n, "Commands::matmul", "n");

  const MatmulParams params{mu, ku, nu, bias ? 1u : 0u};
  // Bind a read-only buffer at index 3 when no bias is given so Metal shader
  // validation sees a valid binding at every parameter slot.
  const Ref bias_ref = bias ? bias : a;

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    id<MTLComputePipelineState> pso = nil;
    NSUInteger cols_per_group = 128u;
    switch (w.dtype) {
      case DType::F32:
        pso = mu == 1u ? ctx.pipelines.matmul_one_row : ctx.pipelines.matmul_tiled;
        cols_per_group = 128u;
        break;
      case DType::BF16:
        pso = mu == 1u ? ctx.pipelines.matmul_one_row_bf16 : ctx.pipelines.matmul_tiled_bf16;
        cols_per_group = 128u;
        break;
      case DType::Q8:
        pso = mu == 1u ? ctx.pipelines.matmul_one_row_q8 : ctx.pipelines.matmul_tiled_q8;
        cols_per_group = 64u;
        break;
      case DType::Q4:
        pso = mu == 1u ? ctx.pipelines.matmul_one_row_q4 : ctx.pipelines.matmul_tiled_q4;
        cols_per_group = 64u;
        break;
    }
    if (pso == nil) {
      throw std::invalid_argument("Commands::matmul: unsupported weight dtype");
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)a.buffer offset:a.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w.ref.buffer offset:w.ref.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)bias_ref.buffer offset:bias_ref.offset atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];

    if (mu == 1u) {
      const NSUInteger groups_x =
          (static_cast<NSUInteger>(nu) + cols_per_group - 1u) / cols_per_group;
      impl_->begin_dispatch();
      [enc dispatchThreadgroups:MTLSizeMake(groups_x, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      const NSUInteger groups_x = (static_cast<NSUInteger>(nu) + 31u) / 32u;
      const NSUInteger groups_y = (static_cast<NSUInteger>(mu) + 15u) / 16u;
      impl_->begin_dispatch();
      [enc dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
  }
}

void Commands::gather(Weight table, Ref ids, Ref out, Dim m, Dim d, Dim vocab) {
  if (impl_->ran) {
    throw std::logic_error("Commands::gather: run() was already called");
  }
  if (!table.ref || !ids || !out) {
    throw std::invalid_argument("Commands::gather: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "Commands::gather", "m");
  const std::uint32_t du = check_dim(d, "Commands::gather", "d");
  const std::uint32_t vocabu = check_dim(vocab, "Commands::gather", "vocab");
  const GatherParams params{mu, du, vocabu};

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    id<MTLComputePipelineState> pso = nil;
    switch (table.dtype) {
      case DType::F32:
        pso = ctx.pipelines.gather;
        break;
      case DType::BF16:
        pso = ctx.pipelines.gather_bf16;
        break;
      case DType::Q8:
        pso = ctx.pipelines.gather_q8;
        break;
      case DType::Q4:
        pso = ctx.pipelines.gather_q4;
        break;
    }
    if (pso == nil) {
      throw std::invalid_argument("Commands::gather: unsupported table dtype");
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:(__bridge id<MTLBuffer>)table.ref.buffer offset:table.ref.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ids.buffer offset:ids.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    const NSUInteger groups_x = (static_cast<NSUInteger>(du) + 255u) / 256u;
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(groups_x, mu, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void Commands::norm(Ref x, Ref gain, Ref out, Dim m, Dim d, float eps) {
  if (impl_->ran) {
    throw std::logic_error("Commands::norm: run() was already called");
  }
  if (!x || !gain || !out) {
    throw std::invalid_argument("Commands::norm: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "Commands::norm", "m");
  const std::uint32_t du = check_dim(d, "Commands::norm", "d");
  const NormParams params{mu, du, eps};

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    [enc setComputePipelineState:ctx.pipelines.norm];
    [enc setBuffer:(__bridge id<MTLBuffer>)x.buffer offset:x.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gain.buffer offset:gain.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(mu, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

void Commands::rope(Ref x, Ref cos, Ref sin, Dim m, Dim heads, Dim half, Dim first, float scale) {
  if (impl_->ran) {
    throw std::logic_error("Commands::rope: run() was already called");
  }
  if (!x || !cos || !sin) {
    throw std::invalid_argument("Commands::rope: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "Commands::rope", "m");
  const std::uint32_t headsu = check_dim(heads, "Commands::rope", "heads");
  const std::uint32_t halfu = check_dim(half, "Commands::rope", "half");
  const std::uint32_t firstu = check_nonneg_dim(first, "Commands::rope", "first");
  if (static_cast<std::uint64_t>(firstu) + static_cast<std::uint64_t>(mu) >
      std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("Commands::rope: first + m exceeds UINT32_MAX");
  }
  const RopeParams params{mu, headsu, halfu, firstu, scale};

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    [enc setComputePipelineState:ctx.pipelines.rope];
    [enc setBuffer:(__bridge id<MTLBuffer>)x.buffer offset:x.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)cos.buffer offset:cos.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sin.buffer offset:sin.offset atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    const NSUInteger groups_x = (static_cast<NSUInteger>(halfu) + 31u) / 32u;
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(groups_x, headsu, mu)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

void Commands::attention(Ref q, Ref keys, Ref values, Ref out, Dim m, Dim past, Dim heads,
                         Dim kv_heads, Dim d_head) {
  if (impl_->ran) {
    throw std::logic_error("Commands::attention: run() was already called");
  }
  if (!q || !keys || !values || !out) {
    throw std::invalid_argument("Commands::attention: invalid buffer reference");
  }
  const std::uint32_t mu = check_dim(m, "Commands::attention", "m");
  const std::uint32_t pastu = check_nonneg_dim(past, "Commands::attention", "past");
  const std::uint32_t headsu = check_dim(heads, "Commands::attention", "heads");
  const std::uint32_t kv_headsu = check_dim(kv_heads, "Commands::attention", "kv_heads");
  const std::uint32_t d_headu = check_dim(d_head, "Commands::attention", "d_head");
  if (static_cast<std::uint64_t>(pastu) + static_cast<std::uint64_t>(mu) >
      std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("Commands::attention: past + m exceeds UINT32_MAX");
  }
  if (headsu % kv_headsu != 0u) {
    throw std::invalid_argument("Commands::attention: heads must be divisible by kv_heads");
  }
  if (d_headu > 256u) {
    throw std::invalid_argument("Commands::attention: d_head must be <= 256");
  }

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    const std::size_t positions = static_cast<std::size_t>(pastu) + static_cast<std::size_t>(mu);
    const std::size_t tg_limit =
        std::min<std::size_t>(ctx.info.threadgroup_bytes, 32768u) & ~std::size_t{15u};
    const bool by_rows = mu > 1u && d_headu % 8u == 0u;
    if (by_rows) {
      // Memory as laid out in the kernel: q rows, a slot per SIMD-group and one
      // more, scratch.
      const std::size_t slot = 16u + 8u * std::size_t{d_headu};
      const std::size_t fixed = 8u * std::size_t{d_headu} + slot;
      const std::size_t groups = std::clamp<std::size_t>(
          (tg_limit / sizeof(float) - fixed) / (slot + 136u), 1u, kRowsSimdGroups);
      const AttentionParams rows_params{mu,        pastu,   headsu,
                                        kv_headsu, d_headu, static_cast<std::uint32_t>(groups)};
      const std::size_t bytes = (fixed + groups * (slot + 136u)) * sizeof(float);
      [enc setComputePipelineState:ctx.pipelines.attention_rows];
      [enc setBuffer:(__bridge id<MTLBuffer>)q.buffer offset:q.offset atIndex:0];
      [enc setBuffer:(__bridge id<MTLBuffer>)keys.buffer offset:keys.offset atIndex:1];
      [enc setBuffer:(__bridge id<MTLBuffer>)values.buffer offset:values.offset atIndex:2];
      [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:3];
      [enc setBytes:&rows_params length:sizeof(rows_params) atIndex:4];
      [enc setThreadgroupMemoryLength:(bytes + 15u) / 16u * 16u atIndex:0];
      impl_->begin_dispatch();
      [enc dispatchThreadgroups:MTLSizeMake(headsu, (std::size_t{mu} + 7u) / 8u, 1)
          threadsPerThreadgroup:MTLSizeMake(groups * 32u, 1, 1)];
      return;
    }
    const std::size_t per_sg_bytes = (static_cast<std::size_t>(d_headu) + 2u) * sizeof(float);
    const std::size_t max_s_mem = tg_limit / per_sg_bytes;
    const std::size_t max_s_threads =
        static_cast<std::size_t>(ctx.pipelines.attention.maxTotalThreadsPerThreadgroup) / 32u;
    const std::size_t num_sg = std::max<std::size_t>(
        1u, std::min({std::size_t{32u}, positions, max_s_mem, max_s_threads}));
    const NSUInteger tg_bytes =
        static_cast<NSUInteger>(((num_sg * per_sg_bytes + 15u) / 16u) * 16u);
    const AttentionParams params{mu,        pastu,   headsu,
                                 kv_headsu, d_headu, static_cast<std::uint32_t>(num_sg)};

    [enc setComputePipelineState:ctx.pipelines.attention];
    [enc setBuffer:(__bridge id<MTLBuffer>)q.buffer offset:q.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)keys.buffer offset:keys.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)values.buffer offset:values.offset atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(headsu, mu, 1)
        threadsPerThreadgroup:MTLSizeMake(num_sg * 32u, 1, 1)];
  }
}

void Commands::swiglu(Ref gate, Ref up, Ref out, Dim n) {
  if (impl_->ran) {
    throw std::logic_error("Commands::swiglu: run() was already called");
  }
  if (!gate || !up || !out) {
    throw std::invalid_argument("Commands::swiglu: invalid buffer reference");
  }
  const std::uint32_t nu = check_dim(n, "Commands::swiglu", "n");

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    [enc setComputePipelineState:ctx.pipelines.swiglu];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate.buffer offset:gate.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)up.buffer offset:up.offset atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out.buffer offset:out.offset atIndex:2];
    [enc setBytes:&nu length:sizeof(nu) atIndex:3];
    const NSUInteger groups_x = (static_cast<NSUInteger>(nu) + 255u) / 256u;
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(groups_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void Commands::add(Ref a, Ref b, Dim n) {
  if (impl_->ran) {
    throw std::logic_error("Commands::add: run() was already called");
  }
  if (!a || !b) {
    throw std::invalid_argument("Commands::add: invalid buffer reference");
  }
  const std::uint32_t nu = check_dim(n, "Commands::add", "n");

  @autoreleasepool {
    id<MTLComputeCommandEncoder> enc = impl_->encoder;
    Context::Impl& ctx = impl_->context.impl();
    [enc setComputePipelineState:ctx.pipelines.add];
    [enc setBuffer:(__bridge id<MTLBuffer>)a.buffer offset:a.offset atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)b.buffer offset:b.offset atIndex:1];
    [enc setBytes:&nu length:sizeof(nu) atIndex:2];
    const NSUInteger groups_x = (static_cast<NSUInteger>(nu) + 255u) / 256u;
    impl_->begin_dispatch();
    [enc dispatchThreadgroups:MTLSizeMake(groups_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void Commands::overlap() { impl_->overlap_next = true; }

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
