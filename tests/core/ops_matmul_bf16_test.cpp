// ADR 0018: every CPU matmul kernel taking a BF16 right-hand matrix produces
// the exact F32 bits of the same kernel run on the widened matrix. No
// tolerances anywhere in this file.

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <forge/quant.hpp>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cpu/matmul_kernels.hpp"

namespace forge {
namespace {

using cpu::MatmulKernel;

constexpr float kCanary = -12345.5f;

std::vector<int> thread_counts() {
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  return {1, 2, 3, cores + 3};
}

std::vector<float> random_f32(Dim n, std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) {
    x = static_cast<float>(rng() >> 40) * (4.0f / 16777216.0f) - 2.0f;
  }
  return v;
}

// Random finite BF16 patterns with moderate biased exponents (120..134),
// plus +-0, subnormals, and largest finite values placed in the buffer.
std::vector<std::uint16_t> random_bf16(Dim n, std::uint64_t seed) {
  constexpr std::uint16_t kEdges[] = {
      0x0000u,  // +0
      0x8000u,  // -0
      0x0001u,  // smallest +subnormal
      0x8001u,  // smallest -subnormal
      0x007Fu,  // largest +subnormal
      0x807Fu,  // largest -subnormal
      0x7F7Fu,  // largest +finite
      0xFF7Fu,  // largest -finite
  };
  std::mt19937_64 rng{seed};
  std::vector<std::uint16_t> v(static_cast<std::size_t>(n));
  for (std::uint16_t& x : v) {
    const std::uint64_t r = rng();
    const auto sign = static_cast<std::uint16_t>((r & 1u) << 15);
    const auto exp = static_cast<std::uint16_t>((120u + ((r >> 1) % 15u)) << 7);
    const auto mant = static_cast<std::uint16_t>((r >> 8) & 0x7Fu);
    x = static_cast<std::uint16_t>(sign | exp | mant);
  }
  if (!v.empty()) {
    const std::size_t count = std::min(v.size(), std::size(kEdges));
    for (std::size_t i = 0; i < count; ++i) {
      const std::size_t idx =
          (i * 131u + static_cast<std::size_t>(seed)) % v.size();
      v[idx] = kEdges[i];
    }
  }
  return v;
}

std::vector<float> widen_bf16(const std::vector<std::uint16_t>& b) {
  std::vector<float> out(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) {
    out[i] = quant::bf16_to_f32(b[i]);
  }
  return out;
}

// Bit equality, except that any NaN equals any NaN.
Dim first_difference(const float* got, const float* want, Dim n) {
  for (Dim i = 0; i < n; ++i) {
    if (std::isnan(got[i]) && std::isnan(want[i])) continue;
    if (std::bit_cast<std::uint32_t>(got[i]) !=
        std::bit_cast<std::uint32_t>(want[i])) {
      return i;
    }
  }
  return -1;
}

std::vector<Dim> unique_positive(std::vector<Dim> v) {
  std::erase_if(v, [](Dim x) { return x <= 0; });
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

std::string describe(const MatmulKernel& kernel, Dim m, Dim k, Dim n, int t) {
  return std::string(kernel.name) + " m=" + std::to_string(m) +
         " k=" + std::to_string(k) + " n=" + std::to_string(n) +
         " threads=" + std::to_string(t);
}

// Checks output bits and row-stride padding canaries.
void check_strided_match(const MatmulKernel& kernel, const float* a, Dim lda,
                         const std::uint16_t* b_bf16, const float* b_f32,
                         Dim ldb, Dim m, Dim k, Dim n, Dim ldc, int threads) {
  const auto c_size = static_cast<std::size_t>(std::max<Dim>(m, 1) * ldc);
  std::vector<float> got(c_size, kCanary);
  std::vector<float> want(c_size, kCanary);
  cpu::matmul_run_strided(kernel, a, lda, b_f32, ldb, want.data(), ldc, m, k, n,
                          threads, 1);
  cpu::matmul_run_strided(kernel, a, lda, b_bf16, ldb, got.data(), ldc, m, k, n,
                          threads, 1);
  for (Dim i = 0; i < m; ++i) {
    const float* g = got.data() + i * ldc;
    const float* w = want.data() + i * ldc;
    ASSERT_EQ(first_difference(g, w, n), -1)
        << describe(kernel, m, k, n, threads);
    for (Dim j = n; j < ldc; ++j) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(g[j]),
                std::bit_cast<std::uint32_t>(kCanary))
          << describe(kernel, m, k, n, threads);
    }
  }
}

TEST(MatmulBf16, MatchesF32AcrossBlockingEdges) {
  struct Shape {
    Dim m, k, n;
  };
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    ASSERT_NE(kernel.run_bf16, nullptr) << kernel.name;
    const Dim r = kernel.row_tile;
    const Dim cb = kernel.col_tile;
    const Dim kb = kernel.k_block;
    const Dim rp = kernel.rows_path;
    const Dim pr = kernel.pack_rows;

    const std::vector<Dim> ms =
        unique_positive({1, 2, 3, rp - 1, rp, rp + 1, pr - 1, pr, pr + 1,
                         r / 2 - 1, r / 2, r / 2 + 1, r - 1, r, r + 1});
    const std::vector<Dim> ks =
        unique_positive({1, 3, 4, 5, kb - 1, kb, kb + 1});
    const std::vector<Dim> ns =
        unique_positive({1, 2, 3, cb / 2 - 1, cb / 2, cb / 2 + 1, cb - 1, cb,
                         cb + 1, 2 * cb - 1, 2 * cb, 2 * cb + 1});

    // Sweep each dimension's edges against representative values of the others
    // to stay well under the sanitizer runtime budget.
    std::vector<Shape> shapes;
    for (const Dim m : ms) {
      for (const Dim k : unique_positive({1, 5, kb + 1})) {
        shapes.push_back({m, k, cb + 3});
      }
      shapes.push_back({m, 5, cb - 1});
    }
    for (const Dim k : ks) {
      for (const Dim m : unique_positive({1, rp + 1, r + 1})) {
        shapes.push_back({m, k, cb + 1});
      }
    }
    for (const Dim n : ns) {
      for (const Dim m : unique_positive({1, rp + 1, r / 2, r + 1})) {
        shapes.push_back({m, 5, n});
      }
    }
    shapes.push_back({1, 5, cb * cb + 3});

    std::uint64_t seed = 100;
    for (const Shape& s : shapes) {
      const Dim lda = s.k + 3;
      const Dim ldb = s.n + 5;
      const Dim ldc = s.n + 7;
      const auto a = random_f32(s.m * lda, seed++);
      const auto b = random_bf16(s.k * ldb, seed++);
      const auto bf = widen_bf16(b);
      for (const int t : thread_counts()) {
        if (t > 1 && !kernel.threadable) continue;
        check_strided_match(kernel, a.data(), lda, b.data(), bf.data(), ldb,
                            s.m, s.k, s.n, ldc, t);
      }
    }

    // Empty and zero-k cases.
    std::vector<float> c(24, -1.0f);
    cpu::matmul_run_strided(kernel, nullptr, 1,
                            static_cast<const std::uint16_t*>(nullptr), 1,
                            c.data(), 6, 3, 0, 4, 2, 1);
    for (Dim i = 0; i < 3; ++i) {
      for (Dim j = 0; j < 4; ++j) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(c[i * 6 + j]), 0u);
      }
      for (Dim j = 4; j < 6; ++j) {
        EXPECT_EQ(c[i * 6 + j], -1.0f);
      }
    }
    std::fill(c.begin(), c.end(), kCanary);
    cpu::matmul_run_strided(kernel, nullptr, 1,
                            static_cast<const std::uint16_t*>(nullptr), 1,
                            c.data(), 6, 0, 5, 4, 2, 1);
    cpu::matmul_run_strided(kernel, nullptr, 1,
                            static_cast<const std::uint16_t*>(nullptr), 1,
                            c.data(), 6, 3, 5, 0, 2, 1);
    for (const float x : c) EXPECT_EQ(x, kCanary);
  }
}

TEST(MatmulBf16, SpecialValuesMatchByPosition) {
  constexpr std::uint16_t kBSpecials[] = {
      0x7FC0u,  // quiet +NaN
      0xFFC1u,  // quiet -NaN
      0x7F81u,  // signaling +NaN
      0x7F80u,  // +Inf
      0xFF80u,  // -Inf
      0x0000u,  // +0
      0x8000u,  // -0
      0x0001u,  // +subnormal
      0x8001u,  // -subnormal
      0x7F7Fu,  // largest +finite
      0xFF7Fu,  // largest -finite
  };
  const float inf = std::numeric_limits<float>::infinity();
  const float a_specials[] = {
      std::numeric_limits<float>::quiet_NaN(),  inf,     -inf,   0.0f, -0.0f,
      std::numeric_limits<float>::denorm_min(), -1e-38f, 1e-20f, 3e38f};
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    ASSERT_NE(kernel.run_bf16, nullptr) << kernel.name;
    const Dim r = kernel.row_tile;
    const Dim cb = kernel.col_tile;
    const Dim kb = kernel.k_block;
    const Dim shapes[][3] = {{1, 9, 2 * cb + 3},
                             {std::max<Dim>(1, r / 2), 7, cb + 3},
                             {r + 1, kb + 2, cb + 1},
                             {3, 5, 3}};
    for (const auto& s : shapes) {
      const Dim m = s[0], k = s[1], n = s[2];
      const Dim lda = k + 2, ldb = n + 3, ldc = n + 5;
      for (std::uint64_t trial = 0; trial < 8; ++trial) {
        auto a = random_f32(m * lda, 1000 + trial);
        auto b = random_bf16(k * ldb, 2000 + trial);
        std::mt19937_64 rng{3000 + trial};
        const std::size_t count = trial % 2 == 0 ? 1 : 1 + a.size() / 6;
        for (std::size_t i = 0; i < count; ++i) {
          a[rng() % a.size()] = a_specials[rng() % std::size(a_specials)];
        }
        const std::size_t b_count = trial % 2 == 0 ? 1 : 1 + b.size() / 6;
        for (std::size_t i = 0; i < b_count; ++i) {
          b[rng() % b.size()] = kBSpecials[rng() % std::size(kBSpecials)];
        }
        const auto bf = widen_bf16(b);
        for (const int t : {1, 3}) {
          if (t > 1 && !kernel.threadable) continue;
          check_strided_match(kernel, a.data(), lda, b.data(), bf.data(), ldb,
                              m, k, n, ldc, t);
        }
      }
    }
  }
}

TEST(MatmulBf16, DispatchStridedMatchesF32) {
  const Dim shapes[][3] = {
      {3, 7, 13},      // tiny
      {1, 896, 4864},  // one-row decode shape
      {40, 128, 96},   // 40-row shape
  };
  for (const auto& s : shapes) {
    const Dim m = s[0], k = s[1], n = s[2];
    const Dim lda = k + 3, ldb = n + 5, ldc = n + 7;
    const auto a = random_f32(m * lda, 50 + static_cast<std::uint64_t>(m));
    const auto b = random_bf16(k * ldb, 60 + static_cast<std::uint64_t>(n));
    const auto bf = widen_bf16(b);
    for (const int t : {1, 4}) {
      const auto c_size = static_cast<std::size_t>(m * ldc);
      std::vector<float> got(c_size, kCanary);
      std::vector<float> want(c_size, kCanary);
      cpu::matmul_dispatch_strided(a.data(), lda, bf.data(), ldb, want.data(),
                                   ldc, m, k, n, t);
      cpu::matmul_dispatch_strided(a.data(), lda, b.data(), ldb, got.data(),
                                   ldc, m, k, n, t);
      for (Dim i = 0; i < m; ++i) {
        ASSERT_EQ(
            first_difference(got.data() + i * ldc, want.data() + i * ldc, n),
            -1)
            << "m=" << m << " k=" << k << " n=" << n << " threads=" << t;
        for (Dim j = n; j < ldc; ++j) {
          ASSERT_EQ(got[static_cast<std::size_t>(i * ldc + j)], kCanary);
        }
      }
    }
  }
}

template <typename T>
class Fenced {
 public:
  Fenced(Dim count, bool at_end) {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(T);
    const std::size_t inner = (bytes + page - 1) / page * page;
    size_ = inner + 2 * page;
    void* const map =
        mmap(nullptr, size_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) throw std::bad_alloc();
    map_ = static_cast<char*>(map);
    if (mprotect(map_ + page, inner, PROT_READ | PROT_WRITE) != 0) {
      munmap(map_, size_);
      throw std::bad_alloc();
    }
    data_ = reinterpret_cast<T*>(map_ + page + (at_end ? inner - bytes : 0));
  }
  ~Fenced() { munmap(map_, size_); }
  Fenced(const Fenced&) = delete;
  Fenced& operator=(const Fenced&) = delete;
  T* data() const { return data_; }

 private:
  char* map_ = nullptr;
  std::size_t size_ = 0;
  T* data_ = nullptr;
};

char g_fenced_case[160];
std::size_t g_fenced_length = 0;
void report_fault(int) {
  const ssize_t ignored = write(STDERR_FILENO, g_fenced_case, g_fenced_length);
  static_cast<void>(ignored);
}

class ReportFaults {
 public:
  ReportFaults() {
    struct sigaction action{};
    action.sa_handler = &report_fault;
    action.sa_flags = SA_RESETHAND;
    sigaction(SIGBUS, &action, &bus_);
    sigaction(SIGSEGV, &action, &segv_);
  }
  ~ReportFaults() {
    sigaction(SIGBUS, &bus_, nullptr);
    sigaction(SIGSEGV, &segv_, nullptr);
  }
  ReportFaults(const ReportFaults&) = delete;
  ReportFaults& operator=(const ReportFaults&) = delete;

 private:
  struct sigaction bus_{};
  struct sigaction segv_{};
};

TEST(MatmulBf16, NoAccessOutsideOperands) {
  constexpr Dim kPad = 64;
  const ReportFaults report;
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    ASSERT_NE(kernel.run_bf16, nullptr) << kernel.name;
    const Dim r = kernel.row_tile;
    const Dim cb = kernel.col_tile;
    const Dim kb = kernel.k_block;
    const Dim pr = kernel.pack_rows;
    const std::vector<Dim> ms =
        unique_positive({1, 2, r / 2, r - 1, r, r + 1, pr + 1});
    const std::vector<Dim> ns = unique_positive(
        {1, 3, cb / 2 - 1, cb / 2 + 1, cb - 1, cb, cb + 1, cb + 3, 2 * cb + 1});
    const std::vector<Dim> ks = unique_positive({1, 5, kb + 1});

    const auto run = [&](Dim m, Dim k, Dim n) {
      const Dim ldc = n + 5;
      const auto a = random_f32(m * k, 401);
      const auto b = random_bf16(k * n, 402);
      const auto bf = widen_bf16(b);
      std::vector<float> want(static_cast<std::size_t>(m * ldc), kCanary);
      cpu::matmul_run_strided(kernel, a.data(), k, bf.data(), n, want.data(),
                              ldc, m, k, n, 1, 1);
      for (const bool at_end : {true, false}) {
        const Fenced<std::uint16_t> fb(k * n, at_end);
        std::copy(b.begin(), b.end(), fb.data());
        std::vector<float> cbuf(static_cast<std::size_t>(2 * kPad + m * ldc),
                                kCanary);
        float* c = cbuf.data() + kPad;
        for (const int t : {1, 3}) {
          if (t > 1 && !kernel.threadable) continue;
          g_fenced_length = static_cast<std::size_t>(std::snprintf(
              g_fenced_case, sizeof g_fenced_case,
              "fault: %s, bf16 b against the %s guard\n",
              describe(kernel, m, k, n, t).c_str(), at_end ? "end" : "start"));
          cpu::matmul_run_strided(kernel, a.data(), k, fb.data(), n, c, ldc, m,
                                  k, n, t, 1);
          for (Dim i = 0; i < m; ++i) {
            ASSERT_EQ(first_difference(c + i * ldc, want.data() + i * ldc, n),
                      -1)
                << describe(kernel, m, k, n, t);
            for (Dim j = n; j < ldc; ++j) {
              ASSERT_EQ(c[i * ldc + j], kCanary);
            }
          }
          for (Dim i = 0; i < kPad; ++i) {
            ASSERT_EQ(cbuf[static_cast<std::size_t>(i)], kCanary);
            ASSERT_EQ(cbuf[static_cast<std::size_t>(kPad + m * ldc + i)],
                      kCanary);
          }
        }
      }
    };

    for (const Dim m : ms) {
      for (const Dim n : ns) {
        for (const Dim k : ks) run(m, k, n);
      }
    }
    run(1, 5, cb * cb + 3);
  }
}

}  // namespace
}  // namespace forge
