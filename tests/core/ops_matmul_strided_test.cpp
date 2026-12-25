// F-22: matmul with row strides, as the raw layer uses it, matches the
// reference on every kernel and leaves what lies between the rows alone.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <random>
#include <vector>

#include "cpu/matmul_kernels.hpp"

namespace forge {
namespace {

std::vector<float> random_values(std::size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> v(n);
  for (float& x : v) x = normal(rng);
  return v;
}

TEST(MatmulStrided, EveryKernelMatchesTheReference) {
  struct Shape {
    Dim m, k, n;
  };
  const Shape shapes[] = {{1, 7, 300}, {1, 300, 9},   {2, 64, 100},
                          {3, 5, 17},  {17, 64, 257}, {70, 300, 70},
                          {64, 64, 1}, {5, 0, 6}};
  for (const cpu::MatmulKernel& kernel : cpu::matmul_kernels()) {
    for (const Shape& s : shapes) {
      for (const int threads : {1, 3}) {
        SCOPED_TRACE(std::string(kernel.name) + " " + std::to_string(s.m) +
                     "x" + std::to_string(s.k) + "x" + std::to_string(s.n));
        const Dim lda = s.k + 5, ldb = s.n + 3, ldc = s.n + 7;
        const auto a = random_values(static_cast<std::size_t>(s.m * lda), 1);
        const auto b = random_values(
            static_cast<std::size_t>(std::max<Dim>(s.k, 1) * ldb), 2);
        const float guard = 12345.0f;
        std::vector<float> c(static_cast<std::size_t>(s.m * ldc), guard);
        cpu::matmul_run_strided(kernel, a.data(), lda, b.data(), ldb, c.data(),
                                ldc, s.m, s.k, s.n, threads, 0);
        for (Dim i = 0; i < s.m; ++i) {
          for (Dim j = 0; j < ldc; ++j) {
            float want = guard;
            if (j < s.n) {
              want = 0.0f;
              for (Dim p = 0; p < s.k; ++p) {
                const float x = a[static_cast<std::size_t>(i * lda + p)];
                const float y = b[static_cast<std::size_t>(p * ldb + j)];
                volatile float product = x * y;  // never fused
                want = kernel.rounding == ops::MatmulRounding::Fused
                           ? std::fma(x, y, want)
                           : want + product;
              }
            }
            const float got = c[static_cast<std::size_t>(i * ldc + j)];
            ASSERT_EQ(std::memcmp(&got, &want, sizeof(float)), 0)
                << i << " " << j;
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace forge
