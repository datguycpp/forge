#pragma once

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <forge/accelerators/metal.hpp>
#include <memory>
#include <string>

#include "commands.hpp"

namespace forge::metal::testing {

inline bool require_metal() {
  const char* env = std::getenv("FORGE_REQUIRE_METAL");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

// FORGE_TEST_METAL_ANY_FAMILY=1 runs the tests on a GPU the backend refuses,
// such as the virtual one of CI's macOS machines: it lacks the family, and
// computes the kernels correctly all the same.
inline bool any_family() {
  const char* env = std::getenv("FORGE_TEST_METAL_ANY_FAMILY");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

// Why these tests cannot run here; empty when they can.
inline std::string why_no_metal() {
  const Availability now = availability();
  const bool device = !now.device.name.empty();
  return now.usable || (any_family() && device) ? "" : now.reason;
}

inline std::shared_ptr<Context> shared_context() {
  static const std::shared_ptr<Context> context = [] {
    TestHooks hooks;
    hooks.any_family = any_family();
    return create_context_for_test(hooks);
  }();
  return context;
}

}  // namespace forge::metal::testing

#define FORGE_METAL_CONTEXT(var)                                            \
  std::shared_ptr<::forge::metal::Context> var;                             \
  do {                                                                      \
    const std::string forge_why_ = ::forge::metal::testing::why_no_metal(); \
    if (!forge_why_.empty()) {                                              \
      if (::forge::metal::testing::require_metal()) {                       \
        FAIL() << "FORGE_REQUIRE_METAL=1: " << forge_why_;                  \
      }                                                                     \
      GTEST_SKIP() << forge_why_;                                           \
    }                                                                       \
    var = ::forge::metal::testing::shared_context();                        \
  } while (false)
