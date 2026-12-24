// forge_op_margin: re-measures the ADR 0003 §2 row margins of the exp-based
// ops for every vecmath kernel this machine can run: N(0,1) inputs against an
// F64 reference computed from the same F32 bits.
//
//   error  = max |got - ref| / max |ref|
//   margin = min over elements of bound / |got - ref|, where
//            bound = atol_scale * max |ref| + rtol * |ref|
//
// The worst of eight seeds is reported.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numbers>
#include <vector>

#include "cpu/vecmath_kernels.hpp"

namespace {

using forge::Dim;

constexpr double kRtol = 1e-5;
constexpr Dim kCount = Dim{1} << 20;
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

struct Result {
  double error = 0.0;
  double margin = std::numeric_limits<double>::infinity();

  void add(const std::vector<float>& got, const std::vector<double>& want,
           double atol_scale) {
    double scale = 0.0;
    for (const double w : want) scale = std::max(scale, std::abs(w));
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::abs(static_cast<double>(got[i]) - want[i]);
      if (d == 0.0) continue;
      error = std::max(error, d / scale);
      margin = std::min(margin,
                        (atol_scale * scale + kRtol * std::abs(want[i])) / d);
    }
  }

  // Margins are rounded down: a printed margin is never more than measured.
  void print(const char* kernel, const char* op) const {
    std::printf("%-8s %-8s error %.2e  margin %.1fx\n", kernel, op, error,
                std::floor(margin * 10.0) / 10.0);
  }
};

// The scalar loops the kernels replaced, for comparison.
void libm_sigmoid(const float* x, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
void libm_silu(const float* x, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
}
void libm_swiglu(const float* gate, const float* up, float* out,
                 Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) {
    out[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
  }
}

// One ascending accumulator, as before the lanes.
void libm_softmax(const float* x, float* out, Dim n) noexcept {
  float m = x[0];
  for (Dim i = 1; i < n; ++i) m = std::max(m, x[i]);
  float sum = 0.0f;
  for (Dim i = 0; i < n; ++i) sum += out[i] = std::exp(x[i] - m);
  for (Dim i = 0; i < n; ++i) out[i] /= sum;
}
void libm_rmsnorm(const float* x, float* out, Dim n, float eps) noexcept {
  float acc = 0.0f;
  for (Dim i = 0; i < n; ++i) acc += x[i] * x[i];
  const float denom = std::sqrt(acc * (1.0f / static_cast<float>(n)) + eps);
  for (Dim i = 0; i < n; ++i) out[i] = x[i] / denom;
}

constexpr float kEps = 1e-5f;

// Softmax and RMSNorm rows of `depth`; each row is its own scale.
void rows(const forge::cpu::VecKernel& kernel, Dim depth) {
  Result softmax, rmsnorm;
  const auto size = static_cast<std::size_t>(depth);
  std::vector<float> got(size);
  std::vector<double> want(size);
  for (int seed = 0; seed < kSeeds; ++seed) {
    const auto x = normal_values(kCount, 0xC0FFEE + 100u * seed);
    for (Dim row = 0; row + depth <= kCount; row += depth) {
      const float* in = x.data() + row;
      double m = in[0], sum = 0.0, squares = 0.0;
      for (std::size_t i = 0; i < size; ++i) {
        m = std::max(m, static_cast<double>(in[i]));
      }
      for (std::size_t i = 0; i < size; ++i) {
        const double v = in[i];
        sum += want[i] = std::exp(v - m);
        squares += v * v;
      }
      for (double& w : want) w /= sum;
      kernel.softmax(in, got.data(), depth);
      softmax.add(got, want, 4e-6);
      const double denom = std::sqrt(squares / static_cast<double>(depth) +
                                     static_cast<double>(kEps));
      for (std::size_t i = 0; i < size; ++i) want[i] = in[i] / denom;
      kernel.rmsnorm(in, got.data(), depth, kEps);
      rmsnorm.add(got, want, 4e-6);
    }
  }
  std::printf("depth %lld\n", static_cast<long long>(depth));
  softmax.print(kernel.name, "softmax");
  rmsnorm.print(kernel.name, "rmsnorm");
}

}  // namespace

int main() {
  std::vector<forge::cpu::VecKernel> kernels{
      {"libm", forge::ops::MatmulRounding::Fused, nullptr, &libm_sigmoid,
       &libm_silu, &libm_swiglu, &libm_softmax, &libm_rmsnorm}};
  for (const auto& k : forge::cpu::vec_kernels()) kernels.push_back(k);
  for (const forge::cpu::VecKernel& kernel : kernels) {
    Result sigmoid, silu, swiglu;
    for (int seed = 0; seed < kSeeds; ++seed) {
      const auto x = normal_values(kCount, 0xC0FFEE + 100u * seed);
      const auto up = normal_values(kCount, 0xF00D + 100u * seed);
      std::vector<float> got(x.size());
      std::vector<double> s(x.size()), l(x.size()), g(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = static_cast<double>(x[i]);
        const double d = 1.0 + std::exp(-v);
        s[i] = 1.0 / d;
        l[i] = v / d;
        g[i] = l[i] * static_cast<double>(up[i]);
      }
      // The atol_scale of the rows in tests/fixtures.hpp.
      kernel.sigmoid(x.data(), got.data(), kCount);
      sigmoid.add(got, s, 1e-6);
      kernel.silu(x.data(), got.data(), kCount);
      silu.add(got, l, 1e-6);
      kernel.swiglu(x.data(), up.data(), got.data(), kCount);
      swiglu.add(got, g, 1e-6);
    }
    sigmoid.print(kernel.name, "sigmoid");
    silu.print(kernel.name, "silu");
    swiglu.print(kernel.name, "swiglu");
    for (const Dim depth : {Dim{64}, Dim{896}, Dim{4096}, Dim{16384}}) {
      rows(kernel, depth);
    }
  }
  return 0;
}
