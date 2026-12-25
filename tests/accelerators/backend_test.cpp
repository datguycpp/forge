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

}  // namespace
}  // namespace forge::testing
