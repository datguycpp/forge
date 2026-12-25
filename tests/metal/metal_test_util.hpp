#pragma once

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <forge/accelerators/metal.hpp>
#include <memory>

namespace forge::metal::testing {

inline bool require_metal() {
  const char* env = std::getenv("FORGE_REQUIRE_METAL");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

inline std::shared_ptr<Context> shared_context() {
  static const auto avail = availability();
  if (!avail.usable) return nullptr;
  static std::shared_ptr<Context> ctx = Context::create();
  return ctx;
}

}  // namespace forge::metal::testing

#define FORGE_METAL_CONTEXT(var)                                          \
  std::shared_ptr<::forge::metal::Context> var;                           \
  do {                                                                    \
    const auto forge_metal_avail_ = ::forge::metal::availability();       \
    if (!forge_metal_avail_.usable) {                                     \
      if (::forge::metal::testing::require_metal()) {                     \
        FAIL() << "FORGE_REQUIRE_METAL=1: " << forge_metal_avail_.reason; \
      }                                                                   \
      GTEST_SKIP() << forge_metal_avail_.reason;                          \
    }                                                                     \
    var = ::forge::metal::testing::shared_context();                      \
  } while (false)
