// F-15 / ADR 0009: every matmul kernel this machine can run, at every thread
// count, matches ops::matmul_naive with the same rounding bit for bit. No
// tolerances anywhere in this file.
//
// Shapes are derived from each kernel's blocking constants, so changing a
// constant moves the tested edges with it.

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu/matmul_kernels.hpp"
#include "cpu/thread_pool.hpp"

namespace forge {
namespace {

using cpu::MatmulKernel;
using ops::MatmulRounding;

std::vector<int> thread_counts() {
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  return {1, 2, 3, cores + 3};
}

std::vector<float> random_values(Dim n, std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(static_cast<std::size_t>(n));
  // Uniform in [-2, 2) from the raw bits: no std distribution, so the values
  // are the same with every standard library.
  for (float& x : v) {
    x = static_cast<float>(rng() >> 40) * (4.0f / 16777216.0f) - 2.0f;
  }
  return v;
}

Tensor read_only_matrix(const std::vector<float>& v, Dim rows, Dim cols) {
  return Tensor::view(static_cast<const float*>(v.data()), {rows, cols},
                      DType::F32);
}

std::vector<float> naive(const std::vector<float>& a,
                         const std::vector<float>& b, Dim m, Dim k, Dim n,
                         MatmulRounding rounding) {
  std::vector<float> c(static_cast<std::size_t>(m * n), 7.0f);
  Tensor out = Tensor::view(c.data(), {m, n}, DType::F32);
  ops::matmul_naive(read_only_matrix(a, m, k), read_only_matrix(b, k, n), out,
                    rounding);
  return c;
}

// Bit equality, except that any NaN equals any NaN. Returns the first
// differing index or -1.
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

// True when `kernel` reproduces the reference for this shape at this thread
// count. min_parallel = 1 makes even tiny shapes split.
bool matches(const MatmulKernel& kernel, const std::vector<float>& a,
             const std::vector<float>& b, const std::vector<float>& want, Dim m,
             Dim k, Dim n, int threads) {
  std::vector<float> c(static_cast<std::size_t>(m * n), 7.0f);
  cpu::matmul_run(kernel, a.data(), b.data(), c.data(), m, k, n, threads, 1);
  return first_difference(c.data(), want.data(), m * n) < 0;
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

TEST(MatmulKernels, ListIsUsable) {
  const auto kernels = cpu::matmul_kernels();
  ASSERT_FALSE(kernels.empty());
  EXPECT_EQ(kernels.back().rounding, ops::matmul_rounding());
  for (const MatmulKernel& k : kernels) {
    // Printed so a test log shows which paths a run actually covered.
    std::printf("kernel %s (%s)\n", k.name,
                k.rounding == MatmulRounding::Fused ? "fused" : "mul+add");
  }
#if defined(__aarch64__)
  EXPECT_EQ(ops::matmul_rounding(), MatmulRounding::Fused);
#endif
}

TEST(MatmulKernels, MatchesReferenceAroundEveryBlockingConstant) {
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    const Dim r = kernel.row_tile;
    const Dim cb = kernel.col_tile;
    const Dim kb = kernel.k_block;
    const std::vector<Dim> ms = unique_positive(
        {1, 2, 3, r - 1, r, r + 1, 2 * r + 1, kernel.rows_path,
         kernel.rows_path + 1, kernel.pack_rows, kernel.pack_rows + 1, 37,
         // The SME2 wide tile takes up to half a row tile (V rows).
         r / 2, r / 2 + 1, r + r / 2, r + r / 2 + 1});
    const std::vector<Dim> ks =
        unique_positive({1, 2, 3, 4, 5, 7, kb - 1, kb, kb + 1, 2 * kb + 1});
    const std::vector<Dim> ns =
        unique_positive({1, 2, 3, 5, 7, 13, cb / 2 + 1, cb - 1, cb, cb + 1,
                         cb + cb / 2 + 1, 2 * cb - 1, 2 * cb, 2 * cb + 3});
    for (const Dim m : ms) {
      for (const Dim k : ks) {
        for (const Dim n : ns) {
          const auto a = random_values(m * k, 1 + m * 7919 + k);
          const auto b = random_values(k * n, 2 + k * 7919 + n);
          const auto want = naive(a, b, m, k, n, kernel.rounding);
          for (const int t : thread_counts()) {
            if (t > 1 && !kernel.threadable) continue;
            ASSERT_TRUE(matches(kernel, a, b, want, m, k, n, t))
                << describe(kernel, m, k, n, t);
          }
        }
      }
    }
  }
}

// The row-at-a-time path walks columns in groups; the SME2 one covers
// col_tile * col_tile columns per pass over k.
TEST(MatmulKernels, RowPathColumnEdges) {
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    const Dim cb = kernel.col_tile;
    const std::vector<Dim> ns =
        unique_positive({2 * cb - 1, 2 * cb, 2 * cb + 1, cb * cb - 1, cb * cb,
                         cb * cb + 1, 2 * cb * cb + 5});
    for (const Dim m : unique_positive({1, 2, kernel.rows_path})) {
      for (const Dim k : {1, 3, 4, 5, 66}) {
        for (const Dim n : ns) {
          const auto a = random_values(m * k, 3 + n);
          const auto b = random_values(k * n, 4 + n);
          const auto want = naive(a, b, m, k, n, kernel.rounding);
          for (const int t : thread_counts()) {
            if (t > 1 && !kernel.threadable) continue;
            ASSERT_TRUE(matches(kernel, a, b, want, m, k, n, t))
                << describe(kernel, m, k, n, t);
          }
        }
      }
    }
  }
}

// Tall, wide and prime shapes, large enough to split at the real threshold.
TEST(MatmulKernels, LargeShapes) {
  const Dim shapes[][3] = {{1, 896, 4864}, {521, 67, 1},    {1, 67, 5003},
                           {1009, 31, 29}, {131, 257, 263}, {3, 2053, 131},
                           {256, 521, 17}, {17, 19, 1031},  {128, 896, 128}};
  for (const auto& s : shapes) {
    const Dim m = s[0], k = s[1], n = s[2];
    const auto a = random_values(m * k, 5);
    const auto b = random_values(k * n, 6);
    for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
      const auto want = naive(a, b, m, k, n, kernel.rounding);
      for (const int t : thread_counts()) {
        if (t > 1 && !kernel.threadable) continue;
        ASSERT_TRUE(matches(kernel, a, b, want, m, k, n, t))
            << describe(kernel, m, k, n, t);
      }
    }
  }
}

// A buffer between two PROT_NONE pages, placed against one of them. Any access
// outside it on that side faults and kills the test, whatever instruction made
// it: ASan does not instrument SME2 loads and stores.
class Fenced {
 public:
  Fenced(Dim floats, bool at_end) {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    const std::size_t bytes = static_cast<std::size_t>(floats) * sizeof(float);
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
    data_ =
        reinterpret_cast<float*>(map_ + page + (at_end ? inner - bytes : 0));
  }
  ~Fenced() { munmap(map_, size_); }
  Fenced(const Fenced&) = delete;
  Fenced& operator=(const Fenced&) = delete;
  float* data() const { return data_; }

 private:
  char* map_ = nullptr;
  std::size_t size_ = 0;
  float* data_ = nullptr;
};

// Names the case that faulted, then lets the fault kill the process. A fault
// in an SME2 kernel reaches the handler with the CPU possibly still in
// streaming mode, where NEON (and so most of libc) is illegal: call write()
// and nothing else.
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
    action.sa_flags = SA_RESETHAND;  // the retried access then kills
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

// Every operand and the output END at an unmapped page, then START right after
// one, over shapes that reach every path of every kernel: one and two rows
// (the row paths, narrow and wide), up to half a row tile (the SME2 wide
// tile), full tiles (packed and unpacked) and every kind of tail. A crash here
// means a kernel touched memory outside an operand; the shape is printed.
TEST(MatmulKernels, NoAccessOutsideOperands) {
  const ReportFaults report;
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    const Dim r = kernel.row_tile, cb = kernel.col_tile, kb = kernel.k_block;
    const std::vector<Dim> ms = unique_positive(
        {1, 2, 3, r / 2 - 1, r / 2, r / 2 + 1, r - 1, r, r + 1, r + r / 2});
    const std::vector<Dim> ns = unique_positive(
        {1, 3, cb / 4 + 1, cb / 2 - 1, cb / 2, cb / 2 + 1, cb - 1, cb, cb + 1,
         cb + cb / 2 + 1, 2 * cb, 2 * cb + 3});
    const auto run = [&](Dim m, Dim k, Dim n) {
      const auto a = random_values(m * k, 21);
      const auto b = random_values(k * n, 22);
      const auto want = naive(a, b, m, k, n, kernel.rounding);
      for (const bool at_end : {true, false}) {
        const Fenced fa(m * k, at_end), fb(k * n, at_end), fc(m * n, at_end);
        std::copy(a.begin(), a.end(), fa.data());
        std::copy(b.begin(), b.end(), fb.data());
        for (const int t : {1, 3}) {
          if (t > 1 && !kernel.threadable) continue;
          g_fenced_length = static_cast<std::size_t>(std::snprintf(
              g_fenced_case, sizeof g_fenced_case,
              "fault: %s, operands against the %s guard\n",
              describe(kernel, m, k, n, t).c_str(), at_end ? "end" : "start"));
          cpu::matmul_run(kernel, fa.data(), fb.data(), fc.data(), m, k, n, t,
                          1);
          ASSERT_EQ(first_difference(fc.data(), want.data(), m * n), -1)
              << describe(kernel, m, k, n, t);
        }
      }
    };
    for (const Dim m : ms) {
      for (const Dim n : ns) {
        for (const Dim k : unique_positive({1, 5, 8, kb + 3})) run(m, k, n);
      }
    }
    // The row paths over more than one pass of columns.
    for (const Dim m : {1, 2}) {
      for (const Dim n : {cb * cb - 1, cb * cb + 5}) run(m, 6, n);
    }
  }
}

// Unaligned operands and output, and guard regions on both sides of out.
TEST(MatmulKernels, UnalignedPointersAndNoWriteOutsideOut) {
  constexpr float kGuard = -12345.5f;
  constexpr Dim kPad = 96;
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    const Dim r = kernel.row_tile, cb = kernel.col_tile;
    for (const Dim m : {Dim{1}, Dim{2}, r - 1, r + 3}) {
      for (const Dim n : {Dim{1}, Dim{3}, cb - 1, cb + 5}) {
        if (m <= 0 || n <= 0) continue;
        const Dim k = 19;
        const auto a = random_values(m * k, 7);
        const auto b = random_values(k * n, 8);
        const auto want = naive(a, b, m, k, n, kernel.rounding);
        for (Dim shift = 0; shift < 4; ++shift) {
          std::vector<float> ua(static_cast<std::size_t>(shift + m * k));
          std::vector<float> ub(static_cast<std::size_t>(shift + k * n));
          std::copy(a.begin(), a.end(), ua.begin() + shift);
          std::copy(b.begin(), b.end(), ub.begin() + shift);
          std::vector<float> c(static_cast<std::size_t>(2 * kPad + m * n),
                               kGuard);
          float* out = c.data() + kPad + shift;
          for (const int t : thread_counts()) {
            if (t > 1 && !kernel.threadable) continue;
            cpu::matmul_run(kernel, ua.data() + shift, ub.data() + shift, out,
                            m, k, n, t, 1);
            ASSERT_EQ(first_difference(out, want.data(), m * n), -1)
                << describe(kernel, m, k, n, t);
            for (float* p = c.data(); p < out; ++p) ASSERT_EQ(*p, kGuard);
            for (float* p = out + m * n; p < c.data() + c.size(); ++p) {
              ASSERT_EQ(*p, kGuard) << describe(kernel, m, k, n, t);
            }
          }
        }
      }
    }
  }
}

TEST(MatmulKernels, PublicApiWritesOnlyItsView) {
  constexpr float kGuard = 99.25f;
  const Dim m = 33, k = 70, n = 45;
  const auto a = random_values(m * k, 9);
  const auto b = random_values(k * n, 10);
  const auto want = naive(a, b, m, k, n, ops::matmul_rounding());
  std::vector<float> c(static_cast<std::size_t>(m * n + 14), kGuard);
  Tensor out = Tensor::view(c.data() + 7, {m, n}, DType::F32);
  ops::matmul(read_only_matrix(a, m, k), read_only_matrix(b, k, n), out);
  EXPECT_EQ(first_difference(c.data() + 7, want.data(), m * n), -1);
  for (int i = 0; i < 7; ++i) {
    EXPECT_EQ(c[static_cast<std::size_t>(i)], kGuard);
    EXPECT_EQ(c[static_cast<std::size_t>(m * n + 7 + i)], kGuard);
  }
}

// ops::matmul picks a kernel by shape; sweep across its thresholds (output
// width against the SME2 column tile, multiply-add count).
TEST(MatmulKernels, PublicDispatchMatchesReferenceAcrossItsThresholds) {
  for (const Dim m : {1, 2, 3, 4, 8, 64}) {
    for (const Dim k : {1, 15, 16, 17, 64, 513}) {
      for (const Dim n : {1, 8, 31, 32, 33, 64, 128}) {
        const auto a = random_values(m * k, 19);
        const auto b = random_values(k * n, 20);
        const auto want = naive(a, b, m, k, n, ops::matmul_rounding());
        std::vector<float> c(static_cast<std::size_t>(m * n), 7.0f);
        Tensor out = Tensor::view(c.data(), {m, n}, DType::F32);
        ops::matmul(read_only_matrix(a, m, k), read_only_matrix(b, k, n), out);
        ASSERT_EQ(first_difference(c.data(), want.data(), m * n), -1)
            << "m=" << m << " k=" << k << " n=" << n;
      }
    }
  }
}

// Products whose b is past the size at which dispatch starts to split even the
// SME2 kernel, one and several rows.
TEST(MatmulKernels, PublicDispatchMatchesReferenceWhenItSplits) {
  const Dim k = 896, n = 2400;  // k * n > 2^21
  for (const Dim m : {1, 3, 16, 70}) {
    const auto a = random_values(m * k, 23);
    const auto b = random_values(k * n, 24);
    const auto want = naive(a, b, m, k, n, ops::matmul_rounding());
    for (const int threads : {1, 3, 8}) {
      ops::set_num_threads(threads);
      std::vector<float> c(static_cast<std::size_t>(m * n), 7.0f);
      Tensor out = Tensor::view(c.data(), {m, n}, DType::F32);
      ops::matmul(read_only_matrix(a, m, k), read_only_matrix(b, k, n), out);
      ops::set_num_threads(0);
      ASSERT_EQ(first_difference(c.data(), want.data(), m * n), -1)
          << "m=" << m << " threads=" << threads;
    }
  }
}

TEST(MatmulKernels, ZeroInnerDimensionWritesPositiveZeros) {
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    for (const int t : thread_counts()) {
      std::vector<float> c(15, -1.0f);
      cpu::matmul_run(kernel, nullptr, nullptr, c.data(), 3, 0, 5, t, 1);
      for (const float x : c) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(x), 0u) << kernel.name;
      }
    }
  }
}

// NaN, infinities, subnormals, signed zeros and overflow, by class and
// position: sprinkled over operands, and each alone in a single element.
TEST(MatmulKernels, SpecialValuesMatchByClassAndPosition) {
  const float inf = std::numeric_limits<float>::infinity();
  const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                            inf,
                            -inf,
                            0.0f,
                            -0.0f,
                            std::numeric_limits<float>::denorm_min(),
                            -1e-41f,
                            1e-38f,
                            -1e-23f,
                            3e38f,
                            -3e38f};
  constexpr std::size_t kCount = std::size(specials);
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    const Dim r = kernel.row_tile, cb = kernel.col_tile;
    const Dim shapes[][3] = {{1, 9, 2 * cb + 3},
                             {3, 5, 3},
                             {r + 1, kernel.k_block + 2, cb + 1},
                             {2 * r + 1, 11, 1}};
    for (const auto& s : shapes) {
      const Dim m = s[0], k = s[1], n = s[2];
      for (std::uint64_t trial = 0; trial < 40; ++trial) {
        auto a = random_values(m * k, 100 + trial);
        auto b = random_values(k * n, 200 + trial);
        std::mt19937_64 rng{300 + trial};
        // Even trials: one special value in each operand. Odd: many.
        const std::size_t count = trial % 2 == 0 ? 1 : 1 + a.size() / 7;
        for (std::size_t i = 0; i < count; ++i) {
          a[rng() % a.size()] = specials[rng() % kCount];
          b[rng() % b.size()] = specials[rng() % kCount];
        }
        const auto want = naive(a, b, m, k, n, kernel.rounding);
        for (const int t : {1, 3}) {
          if (t > 1 && !kernel.threadable) continue;
          ASSERT_TRUE(matches(kernel, a, b, want, m, k, n, t))
              << describe(kernel, m, k, n, t) << " trial=" << trial;
        }
      }
    }
    // All subnormal products and sums, and all negative zeros.
    for (const float x : {1e-20f, -0.0f, 1e-40f}) {
      const Dim m = r + 2, k = 13, n = cb + 2;
      const std::vector<float> a(static_cast<std::size_t>(m * k), x);
      const std::vector<float> b(static_cast<std::size_t>(k * n),
                                 x == 1e-40f ? 0.5f : 1e-20f);
      const auto want = naive(a, b, m, k, n, kernel.rounding);
      ASSERT_TRUE(matches(kernel, a, b, want, m, k, n, 1)) << kernel.name;
    }
  }
}

// The environment reaches the workers, so a caller's rounding mode gives the
// same bits at any thread count.
TEST(MatmulKernels, CallerRoundingModeHoldsOnEveryThread) {
  const Dim m = 61, k = 83, n = 97;
  const auto a = random_values(m * k, 11);
  const auto b = random_values(k * n, 12);
  const int saved = std::fegetround();
  for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    const auto want = naive(a, b, m, k, n, kernel.rounding);
    bool ok = true;
    for (const int t : thread_counts()) {
      ok = ok && matches(kernel, a, b, want, m, k, n, t);
    }
    std::fesetround(saved);
    EXPECT_TRUE(ok) << kernel.name;
    EXPECT_NE(
        first_difference(want.data(),
                         naive(a, b, m, k, n, kernel.rounding).data(), m * n),
        -1)
        << "the rounding mode had no effect, the test proves nothing";
  }
}

TEST(MatmulKernels, ConcurrentCallersAndRepeatedRuns) {
  const Dim m = 128, k = 300, n = 211;  // above the parallel threshold
  const auto a = random_values(m * k, 13);
  const auto b = random_values(k * n, 14);
  const auto want = naive(a, b, m, k, n, ops::matmul_rounding());
  ops::set_num_threads(4);
  std::vector<int> wrong(8, 0);
  std::vector<std::thread> callers;
  for (std::size_t i = 0; i < wrong.size(); ++i) {
    callers.emplace_back([&, i] {
      std::vector<float> c(static_cast<std::size_t>(m * n));
      for (int rep = 0; rep < 10; ++rep) {
        for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
          if (kernel.rounding != ops::matmul_rounding()) continue;
          cpu::matmul_run(kernel, a.data(), b.data(), c.data(), m, k, n, 4);
          if (first_difference(c.data(), want.data(), m * n) >= 0) ++wrong[i];
        }
        Tensor out = Tensor::view(c.data(), {m, n}, DType::F32);
        ops::matmul(read_only_matrix(a, m, k), read_only_matrix(b, k, n), out);
        if (first_difference(c.data(), want.data(), m * n) >= 0) ++wrong[i];
      }
    });
  }
  for (std::thread& t : callers) t.join();
  ops::set_num_threads(0);
  EXPECT_EQ(wrong, std::vector<int>(8, 0));
}

// A pool that always ran serially would pass every bit-exactness test. Here
// two chunks wait for each other, so they can only both arrive if two threads
// run them at once; the wait gives up after a while instead of hanging.
struct Meeting {
  std::mutex mu;
  std::condition_variable cv;
  int arrived = 0;
  bool met[2] = {false, false};
  std::thread::id id[2];
};

void meet(void* ctx, int chunk) noexcept {
  Meeting& m = *static_cast<Meeting*>(ctx);
  std::unique_lock<std::mutex> lock(m.mu);
  m.id[chunk] = std::this_thread::get_id();
  ++m.arrived;
  m.cv.notify_all();
  m.met[chunk] = m.cv.wait_for(lock, std::chrono::seconds(20),
                               [&] { return m.arrived == 2; });
}

TEST(MatmulKernels, AWorkerThreadTakesPart) {
  // Twice: the first call starts the worker, the second wakes it.
  for (int rep = 0; rep < 2; ++rep) {
    Meeting m;
    cpu::parallel_chunks(2, 2, &meet, &m);
    ASSERT_TRUE(m.met[0] && m.met[1]) << "the chunks ran one after the other";
    EXPECT_NE(m.id[0], m.id[1]);
  }
}

// A child of fork() has the pool's memory but none of its threads.
TEST(MatmulKernels, ForkedChildDoesNotWaitForTheParentsWorkers) {
  const Dim m = 128, k = 300, n = 211;
  const auto a = random_values(m * k, 15);
  const auto b = random_values(k * n, 16);
  const MatmulRounding rounding = ops::matmul_rounding();
  const auto want = naive(a, b, m, k, n, rounding);
  std::vector<float> c(static_cast<std::size_t>(m * n));
  const auto run_all = [&] {
    bool ok = true;
    for (const MatmulKernel& kernel : cpu::matmul_kernels()) {
      if (kernel.rounding != rounding) continue;
      cpu::matmul_run(kernel, a.data(), b.data(), c.data(), m, k, n, 4);
      ok = ok && first_difference(c.data(), want.data(), m * n) < 0;
    }
    return ok;
  };
  ASSERT_TRUE(run_all());  // the pool exists now
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(30);
    _exit(run_all() ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(MatmulKernels, ThreadCountSetting) {
  const int fallback = ops::num_threads();
  EXPECT_GE(fallback, 1);
  EXPECT_LE(fallback, 8);
  ops::set_num_threads(3);
  EXPECT_EQ(ops::num_threads(), 3);
  ops::set_num_threads(100000);
  EXPECT_EQ(ops::num_threads(), 64);
  EXPECT_THROW(ops::set_num_threads(-1), std::invalid_argument);
  EXPECT_EQ(ops::num_threads(), 64);
  ops::set_num_threads(0);
  EXPECT_EQ(ops::num_threads(), fallback);
}

// The checker must be able to fail. This kernel is the reference loop with one
// step dropped at the first block edge, the mistake blocking code makes.
template <Dim Dropped>
void drops_one_step(const float* a, Dim lda, const float* b, Dim ldb, float* c,
                    Dim ldc, Dim m, Dim k, Dim n) noexcept {
  for (Dim i = 0; i < m; ++i) {
    for (Dim j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (Dim p = 0; p < k; ++p) {
        if (p == Dropped) continue;
        acc = std::fma(a[i * lda + p], b[p * ldb + j], acc);
      }
      c[i * ldc + j] = acc;
    }
  }
}

TEST(MatmulKernels, ADroppedStepAtABlockEdgeIsCaught) {
  const Dim m = 7, n = 9;
  const MatmulKernel broken{"broken", MatmulRounding::Fused,
                            true,     &drops_one_step<256>,
                            256,      6,
                            16,       1,
                            6};
  for (const Dim k : {256, 257}) {
    const auto a = random_values(m * k, 17);
    const auto b = random_values(k * n, 18);
    const auto want = naive(a, b, m, k, n, MatmulRounding::Fused);
    // k = 256 never reaches step 256; k = 257 does.
    EXPECT_EQ(matches(broken, a, b, want, m, k, n, 1), k == 256);
    EXPECT_EQ(matches(broken, a, b, want, m, k, n, 3), k == 256);
  }
}

}  // namespace
}  // namespace forge
