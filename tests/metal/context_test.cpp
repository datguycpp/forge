#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <forge/accelerators/metal.hpp>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "commands.hpp"
#include "metal_test_util.hpp"

#if defined(__APPLE__)
#include <unistd.h>
#endif

namespace forge::metal {
namespace {

std::size_t get_page_size() {
#if defined(__APPLE__)
  const long sz = ::sysconf(_SC_PAGESIZE);
  return sz > 0 ? static_cast<std::size_t>(sz) : 16384;
#else
  return 4096;
#endif
}

TEST(MetalContextTest, AllocatorPageAlignedWritableAndTracked) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t page = get_page_size();
  const std::size_t base_bytes = ctx->allocated_bytes();
  const std::size_t size = 1024;
  void* p = ctx->allocator().allocate(size, kTensorAlignment);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % page, 0u);
  EXPECT_EQ(ctx->allocated_bytes(), base_bytes + size);

  std::memset(p, 0x5A, size);
  EXPECT_EQ(static_cast<unsigned char*>(p)[0], 0x5A);
  EXPECT_EQ(static_cast<unsigned char*>(p)[size - 1], 0x5A);

  ctx->allocator().deallocate(p, size, kTensorAlignment);
  EXPECT_EQ(ctx->allocated_bytes(), base_bytes);
}

TEST(MetalContextTest, ZeroSizedAllocationsAreUnique) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t base_bytes = ctx->allocated_bytes();
  void* a = ctx->allocator().allocate(0, kTensorAlignment);
  void* b = ctx->allocator().allocate(0, kTensorAlignment);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_NE(a, b);
  EXPECT_EQ(ctx->allocated_bytes(), base_bytes);
  ctx->allocator().deallocate(a, 0, kTensorAlignment);
  ctx->allocator().deallocate(b, 0, kTensorAlignment);
  EXPECT_EQ(ctx->allocated_bytes(), base_bytes);
}

TEST(MetalContextTest, FindBoundsAndOverflow) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t size = 256;
  void* raw = ctx->allocator().allocate(size, kTensorAlignment);
  auto* base = static_cast<unsigned char*>(raw);

  const auto at_start = find(*ctx, base, size);
  ASSERT_TRUE(at_start.has_value());
  EXPECT_EQ(at_start->offset, 0u);

  const auto at_mid = find(*ctx, base + 100, 50);
  ASSERT_TRUE(at_mid.has_value());
  EXPECT_EQ(at_mid->offset, 100u);
  EXPECT_EQ(at_mid->buffer, at_start->buffer);

  const auto at_last = find(*ctx, base + size - 1, 1);
  ASSERT_TRUE(at_last.has_value());
  EXPECT_EQ(at_last->offset, size - 1);

  EXPECT_FALSE(find(*ctx, base + size - 1, 2).has_value());
  EXPECT_FALSE(find(*ctx, base + size, 1).has_value());
  EXPECT_FALSE(find(*ctx, base + size, 0).has_value());
  EXPECT_FALSE(find(*ctx, base - 1, 1).has_value());
  EXPECT_FALSE(
      find(*ctx, base, std::numeric_limits<std::size_t>::max()).has_value());
  EXPECT_FALSE(find(*ctx, base + 16, std::numeric_limits<std::size_t>::max())
                   .has_value());

  unsigned char foreign[64] = {};
  EXPECT_FALSE(find(*ctx, foreign, 16).has_value());
  EXPECT_FALSE(find(*ctx, nullptr, 0).has_value());

  ctx->allocator().deallocate(raw, size, kTensorAlignment);
  EXPECT_FALSE(find(*ctx, base, 1).has_value());
}

TEST(MetalContextTest, ConcurrentAllocationsFromEightThreads) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t base_bytes = ctx->allocated_bytes();
  constexpr int kThreads = 8;
  constexpr int kIters = 16;
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kIters; ++i) {
        const std::size_t sz = static_cast<std::size_t>(128 + (t * 32) + i);
        void* p = ctx->allocator().allocate(sz, kTensorAlignment);
        if (p == nullptr || !find(*ctx, p, sz).has_value()) {
          failed.store(true);
        }
        std::memset(p, t, sz);
        ctx->allocator().deallocate(p, sz, kTensorAlignment);
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_FALSE(failed.load());
  EXPECT_EQ(ctx->allocated_bytes(), base_bytes);
}

TEST(MetalContextTest, BadAlignmentThrowsInvalidArgument) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t page = get_page_size();
  for (const std::size_t bad : {std::size_t{0}, std::size_t{1}, std::size_t{32},
                                std::size_t{96}, page * 2}) {
    EXPECT_THROW(ctx->allocator().allocate(64, bad), std::invalid_argument)
        << "alignment=" << bad;
  }
}

TEST(MetalContextTest, RefuseBuffersAboveAndContextStaysUsable) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.refuse_buffers_above = 1024;
  auto ctx = create_context_for_test(hooks);
  EXPECT_THROW(ctx->allocator().allocate(1025, kTensorAlignment),
               std::bad_alloc);
  EXPECT_EQ(ctx->allocated_bytes(), 0u);
  void* p = ctx->allocator().allocate(1024, kTensorAlignment);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(ctx->allocated_bytes(), 1024u);
  ctx->allocator().deallocate(p, 1024, kTensorAlignment);
  EXPECT_EQ(ctx->allocated_bytes(), 0u);
}

TEST(MetalContextTest, NoDeviceHookThrowsUnavailable) {
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.no_device = true;
  EXPECT_THROW(create_context_for_test(hooks), Unavailable);
}

TEST(MetalContextTest, UncompilableSourceThrowsShaderErrorWithMessage) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.source = "kernel void broken_kernel( { this_is_not_valid_msl; }";
  try {
    (void)create_context_for_test(hooks);
    FAIL() << "expected ShaderError";
  } catch (const ShaderError& e) {
    const std::string msg = e.what();
    EXPECT_FALSE(msg.empty());
    EXPECT_NE(msg.find("error"), std::string::npos) << msg;
  }
}

TEST(MetalContextTest, MissingExpectedKernelsThrowsShaderError) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.source =
      "#include <metal_stdlib>\n"
      "using namespace metal;\n"
      "kernel void unrelated_kernel(device float* p [[buffer(0)]]) {\n"
      "  p[0] = 1.0f;\n"
      "}\n";
  EXPECT_THROW(create_context_for_test(hooks), ShaderError);
}

TEST(MetalContextTest, FailCommandBufferThrowsAndLeavesCountersUnchanged) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;
  bool should_fail = true;
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.fail_command_buffer = [&] { return should_fail; };
  auto ctx = create_context_for_test(hooks);

  const std::size_t bytes = 16 * sizeof(float);
  void* a = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* w = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* out = ctx->allocator().allocate(bytes, kTensorAlignment);
  std::memset(a, 0, bytes);
  std::memset(w, 0, bytes);
  std::memset(out, 0, bytes);
  const auto a_ref = *find(*ctx, a, bytes);
  const auto w_ref = *find(*ctx, w, bytes);
  const auto out_ref = *find(*ctx, out, bytes);

  GpuCounters counters;
  {
    Commands cmd(*ctx);
    cmd.matmul(a_ref, w_ref, out_ref, 1, 4, 4);
    EXPECT_THROW(cmd.run(counters), DeviceError);
  }
  EXPECT_EQ(counters.command_buffers, 0u);
  EXPECT_EQ(counters.dispatches, 0u);
  EXPECT_DOUBLE_EQ(counters.gpu_seconds, 0.0);

  should_fail = false;
  auto* af = static_cast<float*>(a);
  auto* wf = static_cast<float*>(w);
  auto* outf = static_cast<float*>(out);
  af[0] = 2.0f;
  wf[0] = 3.0f;
  {
    Commands cmd(*ctx);
    cmd.matmul(a_ref, w_ref, out_ref, 1, 4, 4);
    cmd.run(counters);
  }
  EXPECT_FLOAT_EQ(outf[0], 6.0f);
  EXPECT_EQ(counters.command_buffers, 1u);
  EXPECT_EQ(counters.dispatches, 1u);

  ctx->allocator().deallocate(a, bytes, kTensorAlignment);
  ctx->allocator().deallocate(w, bytes, kTensorAlignment);
  ctx->allocator().deallocate(out, bytes, kTensorAlignment);
}

TEST(MetalContextTest, CommandsDestroyedWithoutRunDoesNotExecute) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t bytes = 16 * sizeof(float);
  void* a = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* w = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* out = ctx->allocator().allocate(bytes, kTensorAlignment);
  auto* af = static_cast<float*>(a);
  auto* wf = static_cast<float*>(w);
  auto* outf = static_cast<float*>(out);
  for (std::size_t i = 0; i < 16; ++i) {
    af[i] = 1.0f;
    wf[i] = 2.0f;
    outf[i] = 123.5f;
  }
  {
    Commands cmd(*ctx);
    cmd.matmul(*find(*ctx, a, bytes), *find(*ctx, w, bytes),
               *find(*ctx, out, bytes), 1, 4, 4);
  }
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_FLOAT_EQ(outf[i], 123.5f);
  }
  ctx->allocator().deallocate(a, bytes, kTensorAlignment);
  ctx->allocator().deallocate(w, bytes, kTensorAlignment);
  ctx->allocator().deallocate(out, bytes, kTensorAlignment);
}

TEST(MetalContextTest, CountersAccumulateAcrossTwoRuns) {
  FORGE_METAL_CONTEXT(ctx);
  const std::size_t bytes = 16 * sizeof(float);
  void* a = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* w = ctx->allocator().allocate(bytes, kTensorAlignment);
  void* out = ctx->allocator().allocate(bytes, kTensorAlignment);
  std::memset(a, 0, bytes);
  std::memset(w, 0, bytes);
  std::memset(out, 0, bytes);
  const auto a_ref = *find(*ctx, a, bytes);
  const auto w_ref = *find(*ctx, w, bytes);
  const auto out_ref = *find(*ctx, out, bytes);

  GpuCounters counters;
  {
    Commands cmd(*ctx);
    cmd.matmul(a_ref, w_ref, out_ref, 1, 4, 4);
    cmd.run(counters);
  }
  EXPECT_EQ(counters.command_buffers, 1u);
  EXPECT_EQ(counters.dispatches, 1u);
  EXPECT_GT(counters.gpu_seconds, 0.0);

  const double first_seconds = counters.gpu_seconds;
  {
    Commands cmd(*ctx);
    cmd.matmul(a_ref, w_ref, out_ref, 1, 4, 4);
    cmd.matmul(a_ref, w_ref, out_ref, 2, 4, 4);
    cmd.run(counters);
  }
  EXPECT_EQ(counters.command_buffers, 2u);
  EXPECT_EQ(counters.dispatches, 3u);
  EXPECT_GE(counters.gpu_seconds, first_seconds);

  ctx->allocator().deallocate(a, bytes, kTensorAlignment);
  ctx->allocator().deallocate(w, bytes, kTensorAlignment);
  ctx->allocator().deallocate(out, bytes, kTensorAlignment);
}

#if !defined(__APPLE__)
TEST(MetalUnavailableTest, ReportsUnavailableOnNonApple) {
  const auto avail = availability();
  EXPECT_FALSE(avail.usable);
  EXPECT_FALSE(avail.reason.empty());
  EXPECT_THROW(Context::create(), Unavailable);
}
#endif

}  // namespace
}  // namespace forge::metal
