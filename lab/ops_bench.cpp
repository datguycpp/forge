// I-4: M1 baseline benchmarks — the naive kernels, measured as the permanent
// "before" for Phases 5-6 optimization claims. No optimization lives here.
//
// Reproducibility contract for this file:
//   - inputs: splitmix64(seed) -> uniform floats in [-1, 1), bit-identical on
//     every platform (no std::*_distribution involved);
//   - every case pins its shape and seed in the table printed by
//     print_header() below;
//   - the header also pins git SHA, host CPU/OS, compiler and CMake build
//     type/flags, so a run cannot age into an anecdote.

#include <benchmark/benchmark.h>
#include <sys/utsname.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

using forge::Dim;
using forge::DType;
using forge::Tensor;

// ---- deterministic inputs --------------------------------------------------

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Uniform in [-1, 1). 24 random bits map exactly onto a float significand, so
// values are bit-identical across platforms and standard libraries.
void fill_uniform(float* p, std::size_t n, std::uint64_t seed) {
  std::uint64_t state = seed;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t r = static_cast<std::uint32_t>(splitmix64(state) >> 40);
    p[i] = static_cast<float>(r) * (2.0f / 16777216.0f) - 1.0f;
  }
}

Tensor make_tensor(std::vector<Dim> sizes, std::uint64_t seed) {
  Tensor t = Tensor::empty(std::move(sizes), DType::F32);
  if (t.numel() > 0) {
    fill_uniform(static_cast<float*>(t.data()),
                 static_cast<std::size_t>(t.numel()), seed);
  }
  return t;
}

// ---- cases (shape + seed pinned here, printed by print_header) -------------

constexpr Dim kElementwiseN = 1 << 20;  // 1,048,576 elements = 4 MiB tensor
constexpr Dim kReduceRows = 1024;
constexpr Dim kReduceCols = 1024;
constexpr float kRmsnormEps = 1e-5f;

constexpr std::uint64_t kSeedA = 0xA11CE;
constexpr std::uint64_t kSeedB = 0xB0B;
constexpr std::uint64_t kSeedX = 0x51E1D;
constexpr std::uint64_t kSeedReduce = 0x5EED;
constexpr std::uint64_t kSeedMatmulA = 0xC0FFEE;
constexpr std::uint64_t kSeedMatmulB = 0xF00D;

// ---- element-wise (1M elements, two inputs + one output) -------------------

void BM_Add(benchmark::State& state) {
  Tensor a = make_tensor({kElementwiseN}, kSeedA);
  Tensor b = make_tensor({kElementwiseN}, kSeedB);
  Tensor out = Tensor::empty({kElementwiseN}, DType::F32);
  for (auto _ : state) {
    forge::ops::add(a, b, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kElementwiseN);
}
BENCHMARK(BM_Add);

void BM_Mul(benchmark::State& state) {
  Tensor a = make_tensor({kElementwiseN}, kSeedA);
  Tensor b = make_tensor({kElementwiseN}, kSeedB);
  Tensor out = Tensor::empty({kElementwiseN}, DType::F32);
  for (auto _ : state) {
    forge::ops::mul(a, b, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kElementwiseN);
}
BENCHMARK(BM_Mul);

void BM_Sigmoid(benchmark::State& state) {
  Tensor x = make_tensor({kElementwiseN}, kSeedX);
  Tensor out = Tensor::empty({kElementwiseN}, DType::F32);
  for (auto _ : state) {
    forge::ops::sigmoid(x, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kElementwiseN);
}
BENCHMARK(BM_Sigmoid);

void BM_Silu(benchmark::State& state) {
  Tensor x = make_tensor({kElementwiseN}, kSeedX);
  Tensor out = Tensor::empty({kElementwiseN}, DType::F32);
  for (auto _ : state) {
    forge::ops::silu(x, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kElementwiseN);
}
BENCHMARK(BM_Silu);

// ---- softmax / rmsnorm (1024 x 1024, last-dim reduction) -------------------

void BM_Softmax(benchmark::State& state) {
  Tensor x = make_tensor({kReduceRows, kReduceCols}, kSeedReduce);
  Tensor out = Tensor::empty({kReduceRows, kReduceCols}, DType::F32);
  for (auto _ : state) {
    forge::ops::softmax(x, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kReduceRows * kReduceCols);
}
BENCHMARK(BM_Softmax);

void BM_Rmsnorm(benchmark::State& state) {
  Tensor x = make_tensor({kReduceRows, kReduceCols}, kSeedReduce);
  Tensor out = Tensor::empty({kReduceRows, kReduceCols}, DType::F32);
  for (auto _ : state) {
    forge::ops::rmsnorm(x, out, kRmsnormEps);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kReduceRows * kReduceCols);
}
BENCHMARK(BM_Rmsnorm);

// ---- matmul (naive i-j-k, square sizes) -----------------------------------

void BM_Matmul(benchmark::State& state) {
  const Dim n = state.range(0);
  Tensor a = make_tensor({n, n}, kSeedMatmulA);
  Tensor b = make_tensor({n, n}, kSeedMatmulB);
  Tensor out = Tensor::empty({n, n}, DType::F32);
  for (auto _ : state) {
    forge::ops::matmul(a, b, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * n * n * n);
}
BENCHMARK(BM_Matmul)->Arg(64)->Arg(128)->Arg(256)->Arg(512);

// ---- allocation (Tensor::empty + drop, default CPU allocator) --------------

void BM_TensorAllocFree(benchmark::State& state) {
  const Dim n = state.range(0);
  for (auto _ : state) {
    Tensor t = Tensor::empty({n}, DType::F32);
    benchmark::DoNotOptimize(t.data());
  }
}
BENCHMARK(BM_TensorAllocFree)->Arg(1024)->Arg(1 << 20);

// ---- run header ------------------------------------------------------------

std::string os_string() {
  struct utsname u;
  if (uname(&u) != 0) return "unknown";
  return std::string(u.sysname) + " " + u.release + " " + u.machine;
}

std::string host_cpu() {
#if defined(__linux__)
  if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, f) != nullptr) {
      if (std::strncmp(line, "model name", 10) == 0) {
        std::fclose(f);
        std::string v(line);
        const std::size_t colon = v.find(':');
        if (colon == std::string::npos) return "unknown";
        v = v.substr(colon + 1);
        while (!v.empty() && v.front() == ' ') v.erase(v.begin());
        while (!v.empty() && (v.back() == '\n' || v.back() == ' ')) {
          v.pop_back();
        }
        return v;
      }
    }
    std::fclose(f);
  }
#elif defined(__APPLE__)
  char buf[256] = {};
  std::size_t len = sizeof buf;
  if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) {
    return buf;
  }
#endif
  return "unknown";
}

#ifndef FORGE_GIT_SHA
#define FORGE_GIT_SHA "unknown"
#endif
#ifndef FORGE_COMPILER
#define FORGE_COMPILER "unknown"
#endif
#ifndef FORGE_BUILD_TYPE
#define FORGE_BUILD_TYPE "unknown"
#endif
#ifndef FORGE_BUILD_FLAGS
#define FORGE_BUILD_FLAGS ""
#endif

void print_header() {
  std::printf("FORGE benchmark header (I-4, M1 baseline)\n");
  std::printf("  git_sha:     %s\n", FORGE_GIT_SHA);
  std::printf("  os:          %s\n", os_string().c_str());
  std::printf("  cpu:         %s\n", host_cpu().c_str());
  std::printf("  threads:     %u\n", std::thread::hardware_concurrency());
  std::printf("  compiler:    %s\n", FORGE_COMPILER);
  std::printf("  build_type:  %s\n", FORGE_BUILD_TYPE);
  std::printf("  build_flags: %s\n", FORGE_BUILD_FLAGS);
  std::printf(
      "  cases: inputs = splitmix64(seed) uniform [-1, 1), bit-identical\n"
      "    Add/Mul        1 x 1048576      a_seed=0x%llX b_seed=0x%llX\n"
      "    Sigmoid/Silu   1 x 1048576      x_seed=0x%llX\n"
      "    Softmax/RMSNorm 1024 x 1024     x_seed=0x%llX eps=1e-5\n"
      "    Matmul         n x n, n=64,128,256,512  a_seed=0x%llX "
      "b_seed=0x%llX\n"
      "    TensorAllocFree 1 x n, n=1024,1048576\n\n",
      static_cast<unsigned long long>(kSeedA),
      static_cast<unsigned long long>(kSeedB),
      static_cast<unsigned long long>(kSeedX),
      static_cast<unsigned long long>(kSeedReduce),
      static_cast<unsigned long long>(kSeedMatmulA),
      static_cast<unsigned long long>(kSeedMatmulB));
}

}  // namespace

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  print_header();
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
