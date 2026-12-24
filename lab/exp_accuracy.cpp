// forge_exp_accuracy: every one of the 2^32 F32 inputs through each vecmath
// kernel this machine can run, against the F64 value. Prints the worst error
// of exp, sigmoid and silu in ulps (the F32 spacing at the F64 value) and the
// input where it occurs, and counts wrong non-finite results. ADR 0009 §9.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "cpu/vecmath_kernels.hpp"

namespace {

using forge::Dim;
using forge::cpu::VecKernel;

struct Worst {
  double ulp = 0.0;
  float at = 0.0f;
  std::uint64_t wrong = 0;  // non-finite or class mismatches

  void merge(const Worst& o) {
    if (o.ulp > ulp) {
      ulp = o.ulp;
      at = o.at;
    }
    wrong += o.wrong;
  }

  void see(float got, double want, float x) {
    const float rounded = static_cast<float>(want);
    if (std::isnan(want) || std::isinf(rounded)) {
      const bool same = std::isnan(want) ? std::isnan(got) : got == rounded;
      wrong += same ? 0 : 1;
      return;
    }
    if (!std::isfinite(got)) {
      ++wrong;
      return;
    }
    int exponent = 0;
    std::frexp(want, &exponent);
    const double spacing = std::ldexp(1.0, std::max(exponent - 24, -149));
    const double e = std::abs(static_cast<double>(got) - want) / spacing;
    if (e > ulp) {
      ulp = e;
      at = x;
    }
  }
};

struct Result {
  Worst exp, sigmoid, silu;
};

// The inputs with bit patterns in [begin, end).
Result check(const VecKernel& kernel, std::uint64_t begin, std::uint64_t end) {
  constexpr std::uint64_t kBatch = 4096;
  std::vector<float> x(kBatch), y(kBatch), s(kBatch), l(kBatch);
  Result r;
  for (std::uint64_t base = begin; base < end; base += kBatch) {
    const auto n = static_cast<Dim>(std::min(kBatch, end - base));
    for (Dim i = 0; i < n; ++i) {
      x[static_cast<std::size_t>(i)] = std::bit_cast<float>(
          static_cast<std::uint32_t>(base + static_cast<std::uint64_t>(i)));
    }
    kernel.exp(x.data(), y.data(), n);
    kernel.sigmoid(x.data(), s.data(), n);
    kernel.silu(x.data(), l.data(), n);
    for (Dim i = 0; i < n; ++i) {
      const auto u = static_cast<std::size_t>(i);
      const double v = static_cast<double>(x[u]);
      const double e = std::exp(v);
      // The F64 value of the formulas in ops.hpp; silu(-Inf) is NaN there.
      const double inverse = std::exp(-v);
      const double d = 1.0 + inverse;
      r.exp.see(y[u], e, x[u]);
      // Once exp(-x) overflows F32, the declared result is a signed zero,
      // though the true value is still a small subnormal.
      const bool overflows = std::isinf(static_cast<float>(inverse));
      const bool finite = std::isfinite(x[u]);
      r.sigmoid.see(s[u], overflows && finite ? 0.0 : 1.0 / d, x[u]);
      r.silu.see(l[u], overflows && finite ? -0.0 : v / d, x[u]);
    }
  }
  return r;
}

void print(const char* kernel, const char* op, const Worst& w) {
  std::printf("%-8s %-7s worst %.4f ulp at %a; wrong non-finite: %llu\n",
              kernel, op, w.ulp, static_cast<double>(w.at),
              static_cast<unsigned long long>(w.wrong));
}

}  // namespace

// The scalar loops the kernels replaced, for comparison.
void libm_exp(const float* x, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) out[i] = std::exp(x[i]);
}
void libm_sigmoid(const float* x, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) out[i] = 1.0f / (1.0f + std::exp(-x[i]));
}
void libm_silu(const float* x, float* out, Dim n) noexcept {
  for (Dim i = 0; i < n; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
}

int main() {
  const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
  std::vector<VecKernel> kernels{{"libm", forge::ops::MatmulRounding::Fused,
                                  &libm_exp, &libm_sigmoid, &libm_silu, nullptr,
                                  nullptr, nullptr}};
  for (const VecKernel& k : forge::cpu::vec_kernels()) kernels.push_back(k);
  for (const VecKernel& kernel : kernels) {
    std::vector<Result> parts(threads);
    std::vector<std::thread> pool;
    const std::uint64_t all = std::uint64_t{1} << 32;
    for (unsigned t = 0; t < threads; ++t) {
      pool.emplace_back([&, t] {
        parts[t] = check(kernel, all * t / threads, all * (t + 1) / threads);
      });
    }
    for (std::thread& t : pool) t.join();
    Result total;
    for (const Result& p : parts) {
      total.exp.merge(p.exp);
      total.sigmoid.merge(p.sigmoid);
      total.silu.merge(p.silu);
    }
    print(kernel.name, "exp", total.exp);
    print(kernel.name, "sigmoid", total.sigmoid);
    print(kernel.name, "silu", total.silu);
  }
  return 0;
}
