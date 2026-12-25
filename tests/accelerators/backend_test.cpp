#include <gtest/gtest.h>

#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>

namespace forge::testing {
namespace {

using accelerators::Backend;
using accelerators::BackendChoice;
using accelerators::OpenedEngine;

TEST(Backend, ParseBackendAndNames) {
  EXPECT_EQ(accelerators::parse_backend("auto"), BackendChoice::Auto);
  EXPECT_EQ(accelerators::parse_backend("cpu"), BackendChoice::Cpu);
  EXPECT_EQ(accelerators::parse_backend("metal"), BackendChoice::Metal);
  EXPECT_EQ(accelerators::parse_backend(""), std::nullopt);
  EXPECT_EQ(accelerators::parse_backend("CPU"), std::nullopt);
  EXPECT_EQ(accelerators::parse_backend("gpu"), std::nullopt);
  EXPECT_EQ(accelerators::parse_backend("auto "), std::nullopt);

  EXPECT_STREQ(accelerators::backend_name(Backend::Cpu), "cpu");
  EXPECT_STREQ(accelerators::backend_name(Backend::Metal), "metal");
}

TEST(Backend, CpuAlwaysOpensWithoutAllocatorOrDeviceName) {
  const OpenedEngine opened = accelerators::open_engine(BackendChoice::Cpu);
  ASSERT_NE(opened.engine, nullptr);
  EXPECT_EQ(opened.engine->backend(), Backend::Cpu);
  EXPECT_EQ(opened.engine->device_name(), "");
  EXPECT_EQ(opened.engine->weight_allocator(), nullptr);
  EXPECT_TRUE(opened.fallback_reason.empty());
}

TEST(Backend, MetalMatchesAvailability) {
  const metal::Availability avail = metal::availability();
  if (avail.usable) {
    try {
      const OpenedEngine opened =
          accelerators::open_engine(BackendChoice::Metal);
      ASSERT_NE(opened.engine, nullptr);
      EXPECT_EQ(opened.engine->backend(), Backend::Metal);
      EXPECT_FALSE(opened.engine->device_name().empty());
      EXPECT_NE(opened.engine->weight_allocator(), nullptr);
      EXPECT_TRUE(opened.fallback_reason.empty());
    } catch (const metal::ShaderError& e) {
      EXPECT_NE(std::string(e.what()), "");
    }
  } else {
    EXPECT_THROW(accelerators::open_engine(BackendChoice::Metal),
                 metal::Unavailable);
  }
}

TEST(Backend, AutoNeverThrowsAndSetsReasonExactlyOnCpu) {
  OpenedEngine opened;
  ASSERT_NO_THROW(opened = accelerators::open_engine(BackendChoice::Auto));
  ASSERT_NE(opened.engine, nullptr);
  if (opened.engine->backend() == Backend::Cpu) {
    EXPECT_FALSE(opened.fallback_reason.empty());
  } else {
    EXPECT_EQ(opened.engine->backend(), Backend::Metal);
    EXPECT_TRUE(opened.fallback_reason.empty());
  }
}

models::DecoderConfig wide_head_config() {
  return {/*vocab=*/8,
          /*d_model=*/258,
          /*layers=*/1,
          /*heads=*/1,
          /*kv_heads=*/1,
          /*d_head=*/258,
          /*ffn=*/4,
          /*max_positions=*/8,
          /*rms_eps=*/1e-6f,
          /*rope_base=*/10000.0,
          /*tied_embeddings=*/true};
}

TEST(Backend, SettleEngineLeavesTheCpuAlone) {
  OpenedEngine opened = accelerators::open_engine(BackendChoice::Cpu);
  const auto* before = opened.engine.get();
  accelerators::settle_engine(opened, BackendChoice::Cpu, wide_head_config());
  EXPECT_EQ(opened.engine.get(), before);
  EXPECT_TRUE(opened.fallback_reason.empty());
}

TEST(Backend, SettleEngineOnAModelMetalCannotRun) {
  if (!metal::availability().usable) {
    GTEST_SKIP() << metal::availability().reason;
  }
  models::DecoderConfig fits = wide_head_config();
  fits.d_model = fits.d_head = 256;
  OpenedEngine opened = accelerators::open_engine(BackendChoice::Auto);
  accelerators::settle_engine(opened, BackendChoice::Auto, fits);
  EXPECT_EQ(opened.engine->backend(), Backend::Metal);

  EXPECT_THROW(accelerators::settle_engine(opened, BackendChoice::Metal,
                                           wide_head_config()),
               metal::Unavailable);
  EXPECT_EQ(opened.engine->backend(), Backend::Metal);

  // Memory from the refused engine stays usable.
  Allocator* weights = opened.engine->weight_allocator();
  void* p = weights->allocate(64, kTensorAlignment);
  accelerators::settle_engine(opened, BackendChoice::Auto, wide_head_config());
  EXPECT_EQ(opened.engine->backend(), Backend::Cpu);
  EXPECT_NE(opened.fallback_reason.find("256"), std::string::npos)
      << opened.fallback_reason;
  weights->deallocate(p, 64, kTensorAlignment);
}

}  // namespace
}  // namespace forge::testing
