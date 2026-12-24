// Re-measures the ADR 0003 §2 matmul row margin for every kernel this machine
// can run: N(0,1) inputs, 256 x K @ K x 256, K = 64 ... 16384, against an F64
// reference computed from the same F32 bits.
//
//   error  = max |got - ref| / max |ref|
//   margin = min over elements of bound / |got - ref|, where
//            bound = atol_scale * max |ref| + rtol * |ref|
//
// The worst of eight seeds is reported. Usage: forge_matmul_margin [max_k]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <numbers>
#include <vector>

#include "cpu/matmul_kernels.hpp"

namespace {

using forge::Dim;
using forge::DType;
using forge::Tensor;

constexpr double kAtolScale = 2e-5;  // tests/fixtures.hpp, row "matmul"
constexpr double kRtol = 1e-5;
constexpr Dim kSide = 256;
constexpr int kSeeds = 8;

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// N(0,1) by Box-Muller, rounded to F32.
std::vector<float> normal_values(Dim n, std::uint64_t seed) {
  std::uint64_t state = seed;
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) {
    const double u = (static_cast<double>(splitmix64(state) >> 11) + 1.0) *
                     (1.0 / 9007199254740992.0);
    const double w = static_cast<double>(splitmix64(state) >> 11) *
                     (1.0 / 9007199254740992.0);
    x = static_cast<float>(std::sqrt(-2.0 * std::log(u)) *
                           std::cos(2.0 * std::numbers::pi * w));
  }
  return v;
}

std::vector<double> reference(const std::vector<float>& a,
                              const std::vector<float>& b, Dim k) {
  std::vector<double> c(static_cast<std::size_t>(kSide * kSide), 0.0);
  for (Dim i = 0; i < kSide; ++i) {
    for (Dim p = 0; p < k; ++p) {
      const double x = a[static_cast<std::size_t>(i * k + p)];
      for (Dim j = 0; j < kSide; ++j) {
        c[static_cast<std::size_t>(i * kSide + j)] +=
            x * static_cast<double>(b[static_cast<std::size_t>(p * kSide + j)]);
      }
    }
  }
  return c;
}

struct Result {
  double error = 0.0;
  double margin = std::numeric_limits<double>::infinity();

  void add(const std::vector<float>& got, const std::vector<double>& want) {
    double scale = 0.0;
    for (const double w : want) scale = std::max(scale, std::abs(w));
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::abs(static_cast<double>(got[i]) - want[i]);
      if (d == 0.0) continue;
      error = std::max(error, d / scale);
      margin = std::min(margin,
                        (kAtolScale * scale + kRtol * std::abs(want[i])) / d);
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  const Dim max_k = argc > 1 ? std::atoll(argv[1]) : 16384;
  const auto kernels = forge::cpu::matmul_kernels();
  std::printf("%-8s", "K");
  for (const auto& kernel : kernels) std::printf(" %-19s", kernel.name);
  std::printf(" %-19s %-19s\n", "naive fused", "naive mul+add");
  for (Dim k = 64; k <= max_k; k *= 2) {
    std::vector<Result> results(kernels.size() + 2);
    for (int seed = 0; seed < kSeeds; ++seed) {
      const auto a = normal_values(kSide * k, 0xC0FFEE + 100u * seed);
      const auto b = normal_values(k * kSide, 0xF00D + 100u * seed);
      const auto want = reference(a, b, k);
      std::vector<float> c(static_cast<std::size_t>(kSide * kSide));
      std::size_t column = 0;
      for (const auto& kernel : kernels) {
        forge::cpu::matmul_run(kernel, a.data(), b.data(), c.data(), kSide, k,
                               kSide, 1);
        results[column++].add(c, want);
      }
      const Tensor ta = Tensor::view(static_cast<const float*>(a.data()),
                                     {kSide, k}, DType::F32);
      const Tensor tb = Tensor::view(static_cast<const float*>(b.data()),
                                     {k, kSide}, DType::F32);
      Tensor tc = Tensor::view(c.data(), {kSide, kSide}, DType::F32);
      for (const auto rounding : {forge::ops::MatmulRounding::Fused,
                                  forge::ops::MatmulRounding::MulThenAdd}) {
        forge::ops::matmul_naive(ta, tb, tc, rounding);
        results[column++].add(c, want);
      }
    }
    std::printf("%-8lld", static_cast<long long>(k));
    for (const Result& r : results) {
      // Margins are rounded down: a printed margin is never more than measured.
      std::printf(" %.2e %7.1fx ", r.error, std::floor(r.margin * 10.0) / 10.0);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}
