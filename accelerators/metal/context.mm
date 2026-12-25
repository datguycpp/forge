#include <unistd.h>

#include <forge/accelerators/metal.hpp>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>

#include "context_impl.h"

namespace forge::metal {

struct ContextFactory {
  static std::shared_ptr<Context> make(std::unique_ptr<Context::Impl> impl) {
    return std::shared_ptr<Context>(new Context(std::move(impl)));
  }
};

namespace {

constexpr const char* kMetalSource =
#include "forge_metal_source.inc"
    ;

constexpr NSUInteger kRequiredSimdWidth = 32;
constexpr NSUInteger kMostThreads = 256;  // of a threadgroup of any kernel

std::size_t system_page_size() {
  const long pagesz = ::sysconf(_SC_PAGESIZE);
  return pagesz > 0 ? static_cast<std::size_t>(pagesz) : 16384;
}

std::string to_std_string(NSString* s) {
  if (s == nil) return {};
  const char* utf8 = [s UTF8String];
  return utf8 != nullptr ? std::string(utf8) : std::string();
}

DeviceInfo read_device_info(id<MTLDevice> device) {
  DeviceInfo info;
  info.name = to_std_string(device.name);
  info.working_set_bytes = static_cast<std::size_t>(device.recommendedMaxWorkingSetSize);
  info.max_buffer_bytes = static_cast<std::size_t>(device.maxBufferLength);
  info.threadgroup_bytes = static_cast<std::size_t>(device.maxThreadgroupMemoryLength);
  return info;
}

std::string format_ns_error(NSError* error) {
  if (error == nil) return "no error detail";
  std::ostringstream os;
  os << to_std_string(error.domain) << " code " << static_cast<long long>(error.code);
  const std::string desc = to_std_string(error.localizedDescription);
  if (!desc.empty()) {
    os << ": " << desc;
  }
  return os.str();
}

const char* status_name(MTLCommandBufferStatus status) {
  switch (status) {
    case MTLCommandBufferStatusNotEnqueued:
      return "not enqueued";
    case MTLCommandBufferStatusEnqueued:
      return "enqueued";
    case MTLCommandBufferStatusCommitted:
      return "committed";
    case MTLCommandBufferStatusScheduled:
      return "scheduled";
    case MTLCommandBufferStatusCompleted:
      return "completed";
    case MTLCommandBufferStatusError:
      return "error";
  }
  return "unknown";
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                          NSString* name,
                                          MTLFunctionConstantValues* constants = nil) {
  NSError* error = nil;
  id<MTLFunction> fn = constants != nil ? [library newFunctionWithName:name
                                                        constantValues:constants
                                                                 error:&error]
                                        : [library newFunctionWithName:name];
  if (fn == nil) {
    const std::string detail = error != nil ? ": " + format_ns_error(error) : "";
    throw ShaderError("missing Metal kernel function: " + to_std_string(name) + detail);
  }
  error = nil;
  id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
  if (pso == nil) {
    throw ShaderError("failed to create Metal pipeline " + to_std_string(name) + ": " +
                      format_ns_error(error));
  }
  if (pso.maxTotalThreadsPerThreadgroup < kMostThreads) {
    throw ShaderError("Metal pipeline " + to_std_string(name) +
                      " allows too few threads in a threadgroup");
  }
  if (pso.threadExecutionWidth != kRequiredSimdWidth) {
    std::ostringstream os;
    os << "Metal pipeline " << to_std_string(name) << " has threadExecutionWidth "
       << static_cast<unsigned long long>(pso.threadExecutionWidth) << ", expected "
       << static_cast<unsigned long long>(kRequiredSimdWidth);
    throw ShaderError(os.str());
  }
  return pso;
}

// The kernels for BF16 weights need Metal 3.1.
constexpr const char* kOldSystem = "the Metal backend needs macOS 14 or later";

bool system_is_new_enough() {
  if (@available(macOS 14.0, *)) return true;
  return false;
}

id<MTLDevice> require_supported_device(const TestHooks& hooks) {
  if (hooks.no_device) {
    throw Unavailable("no Metal device (disabled by test hook)");
  }
  if (!system_is_new_enough()) throw Unavailable(kOldSystem);
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (device == nil) {
    throw Unavailable("no Metal device");
  }
  if (!hooks.any_family && ![device supportsFamily:MTLGPUFamilyApple7]) {
    throw Unavailable("Metal device " + to_std_string(device.name) +
                      " does not support MTLGPUFamilyApple7");
  }
  return device;
}

}  // namespace

MetalAllocator::MetalAllocator(id<MTLDevice> device, std::size_t max_buffer_bytes,
                               std::size_t refuse_buffers_above)
    : device_(device),
      max_buffer_bytes_(max_buffer_bytes),
      refuse_buffers_above_(refuse_buffers_above),
      page_size_(system_page_size()) {}

void* MetalAllocator::allocate(std::size_t bytes, std::size_t alignment) {
  if (alignment < kTensorAlignment || (alignment & (alignment - 1)) != 0 ||
      alignment > page_size_) {
    throw std::invalid_argument("MetalAllocator::allocate: alignment must be a power of two in "
                                "[kTensorAlignment, page_size]");
  }
  if (bytes > refuse_buffers_above_ || bytes > max_buffer_bytes_) {
    throw std::bad_alloc();
  }
  // Whole pages: Metal packs small buffers together at a lower alignment. At
  // least one, so that a request for nothing gets an address of its own.
  const std::size_t pages = bytes == 0 ? 1 : bytes / page_size_ + (bytes % page_size_ != 0);
  const NSUInteger alloc_bytes = pages * page_size_;
  id<MTLBuffer> buffer = nil;
  void* ptr = nullptr;
  @autoreleasepool {
    buffer = [device_ newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (buffer == nil) {
      throw std::bad_alloc();
    }
    ptr = buffer.contents;
    if (ptr == nullptr || reinterpret_cast<std::uintptr_t>(ptr) % alignment != 0) {
      throw std::bad_alloc();
    }
  }
  std::lock_guard<std::mutex> lock(mu_);
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  const auto [it, inserted] = allocations_.emplace(addr, Allocation{buffer, bytes});
  if (!inserted) {
    throw std::bad_alloc();
  }
  allocated_bytes_ += bytes;
  return ptr;
}

void MetalAllocator::deallocate(void* ptr, std::size_t /*bytes*/,
                                std::size_t /*alignment*/) noexcept {
  if (ptr == nullptr) return;
  id<MTLBuffer> dead = nil;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = allocations_.find(reinterpret_cast<std::uintptr_t>(ptr));
    if (it == allocations_.end()) return;
    allocated_bytes_ -= it->second.size;
    dead = it->second.buffer;
    allocations_.erase(it);
  }
  @autoreleasepool {
    dead = nil;
  }
}

std::size_t MetalAllocator::allocated_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return allocated_bytes_;
}

std::optional<Ref> MetalAllocator::find(const void* p, std::size_t bytes) const {
  if (p == nullptr) return std::nullopt;
  const auto addr = reinterpret_cast<std::uintptr_t>(p);
  std::lock_guard<std::mutex> lock(mu_);
  auto it = allocations_.upper_bound(addr);
  if (it == allocations_.begin()) return std::nullopt;
  --it;
  const std::uintptr_t start = it->first;
  const std::size_t size = it->second.size;
  const std::size_t offset = addr - start;
  if (size == 0) {
    if (offset != 0 || bytes != 0) return std::nullopt;
  } else {
    if (offset >= size || bytes > size - offset) return std::nullopt;
  }
  return Ref{(__bridge void*)it->second.buffer, offset};
}

std::string format_command_buffer_error(MTLCommandBufferStatus status, NSError* error) {
  std::ostringstream os;
  os << "Metal command buffer failed (status: " << status_name(status) << ", "
     << static_cast<long long>(status) << "): " << format_ns_error(error);
  return os.str();
}

Availability availability() {
  @autoreleasepool {
    Availability out;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      out.usable = false;
      out.reason = "no Metal device";
      return out;
    }
    out.device = read_device_info(device);
    if (!system_is_new_enough()) {
      out.usable = false;
      out.reason = kOldSystem;
      return out;
    }
    if (![device supportsFamily:MTLGPUFamilyApple7]) {
      out.usable = false;
      out.reason = "Metal device " + out.device.name + " does not support MTLGPUFamilyApple7";
      return out;
    }
    out.usable = true;
    return out;
  }
}

std::string apple_families() {
  @autoreleasepool {
    std::string out;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    for (NSInteger n = 1; device != nil && n <= 10; ++n) {
      const auto family = static_cast<MTLGPUFamily>(MTLGPUFamilyApple1 + n - 1);
      if ([device supportsFamily:family]) out += " " + std::to_string(n);
    }
    return out;
  }
}

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Context::~Context() = default;

std::shared_ptr<Context> Context::create() { return create_context_for_test({}); }

const DeviceInfo& Context::device() const { return impl_->info; }

Allocator& Context::allocator() { return impl_->allocator; }

std::size_t Context::allocated_bytes() const { return impl_->allocator.allocated_bytes(); }

std::optional<Ref> find(const Context& context, const void* p, std::size_t bytes) {
  return context.impl().allocator.find(p, bytes);
}

std::shared_ptr<Context> create_context_for_test(const TestHooks& hooks) {
  @autoreleasepool {
    id<MTLDevice> device = require_supported_device(hooks);
    DeviceInfo info = read_device_info(device);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (queue == nil) {
      throw std::bad_alloc();
    }

    const char* src_cstr = hooks.source.empty() ? kMetalSource : hooks.source.c_str();
    NSString* source = [NSString stringWithUTF8String:src_cstr];
    if (source == nil) {
      throw ShaderError("Metal shader source is not valid UTF-8");
    }

    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    if (@available(macOS 14.0, *)) {
      options.languageVersion = MTLLanguageVersion3_1;
    }
    if (@available(macOS 15.0, *)) {
      options.mathMode = MTLMathModeSafe;
      options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (library == nil) {
      throw ShaderError("Metal shader compilation failed: " + format_ns_error(error));
    }

    MTLFunctionConstantValues* q8_const = [[MTLFunctionConstantValues alloc] init];
    const bool is_q8 = false;
    [q8_const setConstantValue:&is_q8 type:MTLDataTypeBool atIndex:0];
    MTLFunctionConstantValues* q4_const = [[MTLFunctionConstantValues alloc] init];
    const bool is_q4 = true;
    [q4_const setConstantValue:&is_q4 type:MTLDataTypeBool atIndex:0];

    Pipelines pipelines;
    pipelines.matmul_one_row = make_pipeline(device, library, @"matmul_one_row");
    pipelines.matmul_tiled = make_pipeline(device, library, @"matmul_tiled");
    pipelines.matmul_one_row_bf16 = make_pipeline(device, library, @"matmul_one_row_bf16");
    pipelines.matmul_tiled_bf16 = make_pipeline(device, library, @"matmul_tiled_bf16");
    pipelines.matmul_one_row_q8 = make_pipeline(device, library, @"matmul_one_row_quant", q8_const);
    pipelines.matmul_tiled_q8 = make_pipeline(device, library, @"matmul_tiled_quant", q8_const);
    pipelines.matmul_one_row_q4 = make_pipeline(device, library, @"matmul_one_row_quant", q4_const);
    pipelines.matmul_tiled_q4 = make_pipeline(device, library, @"matmul_tiled_quant", q4_const);
    pipelines.gather = make_pipeline(device, library, @"gather_rows");
    pipelines.gather_bf16 = make_pipeline(device, library, @"gather_rows_bf16");
    pipelines.gather_q8 = make_pipeline(device, library, @"gather_rows_quant", q8_const);
    pipelines.gather_q4 = make_pipeline(device, library, @"gather_rows_quant", q4_const);
    pipelines.norm = make_pipeline(device, library, @"norm_rows");
    pipelines.rope = make_pipeline(device, library, @"rope_inplace");
    pipelines.attention = make_pipeline(device, library, @"attention_causal");
    pipelines.attention_rows = make_pipeline(device, library, @"attention_rows");
    pipelines.swiglu = make_pipeline(device, library, @"swiglu_elements");
    pipelines.add = make_pipeline(device, library, @"add_inplace");

    auto impl =
        std::make_unique<Context::Impl>(std::move(info), device, queue, std::move(pipelines),
                                        hooks.fail_command_buffer, hooks.refuse_buffers_above);
    return ContextFactory::make(std::move(impl));
  }
}

}  // namespace forge::metal
