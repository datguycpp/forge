// Benchmarks of the core ops and the transformer block. The M1 cases (I-4) are
// unchanged in name, shape and seed so numbers stay comparable over time; F-15
// adds the remaining ops, the block and the matmul shapes the block uses, at
// Qwen2.5-0.5B dimensions (ADR 0008 §4).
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
#include <forge/models/attention.hpp>
#include <forge/models/block.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "cpu/matmul_kernels.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#if defined(FORGE_BENCH_ACCELERATE)
#include <Accelerate/Accelerate.h>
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

// ---- F-15: Qwen2.5-0.5B dimensions (ADR 0008 §4) ----------------------------

constexpr Dim kDModel = 896;
constexpr Dim kHeads = 14;
constexpr Dim kKvHeads = 2;
constexpr Dim kDHead = 64;
constexpr Dim kKvDim = kKvHeads * kDHead;
constexpr Dim kFfn = 4864;
constexpr Dim kVocab = 151936;
constexpr float kBlockEps = 1e-6f;
constexpr std::uint64_t kSeedBlock = 0xB10C;  // member i uses kSeedBlock + i

Tensor empty_f32(std::vector<Dim> sizes) {
  return Tensor::empty(std::move(sizes), DType::F32);
}

// Additive causal mask: 0 on and below the diagonal, -inf above.
Tensor make_mask(Dim s) {
  Tensor t = empty_f32({s, s});
  auto* p = static_cast<float*>(t.data());
  for (Dim i = 0; i < s; ++i) {
    for (Dim j = 0; j < s; ++j) {
      p[i * s + j] = j > i ? -std::numeric_limits<float>::infinity() : 0.0f;
    }
  }
  return t;
}

void BM_Scale(benchmark::State& state) {
  Tensor x = make_tensor({kElementwiseN}, kSeedX);
  Tensor out = empty_f32({kElementwiseN});
  for (auto _ : state) {
    forge::ops::scale(x, 0.125f, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * kElementwiseN);
}
BENCHMARK(BM_Scale);

// The block's MLP activation: [S, ffn].
void BM_Swiglu(benchmark::State& state) {
  const Dim s = state.range(0);
  Tensor gate = make_tensor({s, kFfn}, kSeedA);
  Tensor up = make_tensor({s, kFfn}, kSeedB);
  Tensor out = empty_f32({s, kFfn});
  for (auto _ : state) {
    forge::ops::swiglu(gate, up, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * s * kFfn);
}
BENCHMARK(BM_Swiglu)->Arg(1)->Arg(128);

void BM_Embed(benchmark::State& state) {
  const Dim s = state.range(0);
  Tensor table = make_tensor({kVocab, kDModel}, kSeedBlock);
  Tensor ids = empty_f32({s});
  auto* p = static_cast<float*>(ids.data());
  std::uint64_t rng = kSeedX;
  for (Dim i = 0; i < s; ++i) {
    p[i] = static_cast<float>(splitmix64(rng) % kVocab);
  }
  Tensor out = empty_f32({s, kDModel});
  for (auto _ : state) {
    forge::ops::embed(ids, table, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * s * kDModel);
}
BENCHMARK(BM_Embed)->Arg(1)->Arg(128);

// One head slice [S, d_head], as the block calls it.
void BM_Rope(benchmark::State& state) {
  const Dim s = state.range(0);
  constexpr Dim kHalf = kDHead / 2;
  Tensor x = make_tensor({s, kDHead}, kSeedX);
  Tensor cos = make_tensor({s, kHalf}, kSeedA);
  Tensor sin = make_tensor({s, kHalf}, kSeedB);
  forge::ops::RopeScratch scratch{empty_f32({s, kHalf}), empty_f32({s, kHalf}),
                                  empty_f32({s, kHalf}), empty_f32({s, kHalf}),
                                  empty_f32({s, kHalf})};
  Tensor out = empty_f32({s, kDHead});
  for (auto _ : state) {
    forge::ops::rope(x, cos, sin, scratch, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * s * kDHead);
}
BENCHMARK(BM_Rope)->Arg(1)->Arg(128)->Arg(512);

forge::models::AttentionScratch make_attention_scratch(Dim s) {
  return {empty_f32({s, kDHead}), empty_f32({kDHead, s}), empty_f32({s, s}),
          empty_f32({s, s})};
}

void BM_Attention(benchmark::State& state) {
  const Dim s = state.range(0);
  Tensor q = make_tensor({kHeads, s, kDHead}, kSeedA);
  Tensor k = make_tensor({kKvHeads, s, kDHead}, kSeedB);
  Tensor v = make_tensor({kKvHeads, s, kDHead}, kSeedX);
  Tensor mask = make_mask(s);
  auto scratch = make_attention_scratch(s);
  Tensor out = empty_f32({kHeads, s, kDHead});
  for (auto _ : state) {
    forge::models::attention(q, k, v, mask, scratch, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * s);
}
BENCHMARK(BM_Attention)->Arg(1)->Arg(16)->Arg(128)->Arg(512)->UseRealTime();

void BM_Block(benchmark::State& state) {
  const Dim s = state.range(0);
  constexpr Dim kHalf = kDHead / 2;
  std::uint64_t seed = kSeedBlock;
  const auto input = [&seed](std::vector<Dim> sizes) {
    return make_tensor(std::move(sizes), seed++);
  };
  Tensor x = input({s, kDModel});
  Tensor wq = input({kDModel, kDModel});
  Tensor wk = input({kDModel, kKvDim});
  Tensor wv = input({kDModel, kKvDim});
  Tensor wo = input({kDModel, kDModel});
  Tensor w_gate = input({kDModel, kFfn});
  Tensor w_up = input({kDModel, kFfn});
  Tensor w_down = input({kFfn, kDModel});
  Tensor bq = input({kDModel});
  Tensor bk = input({kKvDim});
  Tensor bv = input({kKvDim});
  Tensor cos = input({s, kHalf});
  Tensor sin = input({s, kHalf});
  Tensor mask = make_mask(s);
  const forge::models::BlockWeights weights{wq,   wk,     wv,  wo,  w_gate,
                                            w_up, w_down, &bq, &bk, &bv};
  forge::models::BlockScratch sc{
      make_attention_scratch(s),
      {empty_f32({s, kHalf}), empty_f32({s, kHalf}), empty_f32({s, kHalf}),
       empty_f32({s, kHalf}), empty_f32({s, kHalf})},
      empty_f32({s, kDModel}),
      empty_f32({s, kDModel}),
      empty_f32({s, kDModel}),
      empty_f32({kHeads, s, kDHead}),
      empty_f32({kKvHeads, s, kDHead}),
      empty_f32({kKvHeads, s, kDHead}),
      empty_f32({kHeads, s, kDHead}),
      empty_f32({kKvHeads, s, kDHead}),
      empty_f32({kHeads, s, kDHead}),
      empty_f32({s, kDModel}),
      empty_f32({s, kDModel}),
      empty_f32({s, kDModel}),
      empty_f32({s, kFfn}),
      empty_f32({s, kFfn}),
      empty_f32({s, kFfn}),
      empty_f32({s, kDModel})};
  Tensor out = empty_f32({s, kDModel});
  for (auto _ : state) {
    forge::models::block(x, weights, cos, sin, mask, kHeads, kKvHeads, kDHead,
                         kFfn, kBlockEps, sc, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * s);
}
BENCHMARK(BM_Block)->Arg(1)->Arg(16)->Arg(128)->Arg(512)->UseRealTime()->Unit(
    benchmark::kMillisecond);

// matmul at the block's shapes: M x K x N; items are multiply-adds.
void BM_MatmulShape(benchmark::State& state) {
  const Dim m = state.range(0);
  const Dim k = state.range(1);
  const Dim n = state.range(2);
  Tensor a = make_tensor({m, k}, kSeedMatmulA);
  Tensor b = make_tensor({k, n}, kSeedMatmulB);
  Tensor out = empty_f32({m, n});
  for (auto _ : state) {
    forge::ops::matmul(a, b, out);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * m * k * n);
}

void matmul_block_shapes(benchmark::Benchmark* b) {
  for (const Dim s : {Dim{1}, Dim{16}, Dim{128}, Dim{512}}) {
    b->Args({s, kDModel, kDModel});  // q and o projections
    b->Args({s, kDModel, kKvDim});   // k and v projections
    b->Args({s, kDModel, kFfn});     // gate and up projections
    b->Args({s, kFfn, kDModel});     // down projection
    b->Args({s, kDHead, s});         // attention scores q k^T
    b->Args({s, s, kDHead});         // attention values P v
  }
}
BENCHMARK(BM_MatmulShape)->Apply(matmul_block_shapes)->UseRealTime();

// ---- F-15: each kernel by itself (ADR 0009) ---------------------------------

// The shapes used to compare kernels, thread counts and, if built, Accelerate.
constexpr Dim kKernelShapes[][3] = {
    {1, 896, 4864},   {16, 896, 896},   {128, 896, 896}, {128, 896, 4864},
    {128, 4864, 896}, {512, 896, 4864}, {128, 64, 128},  {64, 64, 64}};

void BM_Kernel(benchmark::State& state, forge::cpu::MatmulKernel kernel,
               int threads, Dim m, Dim k, Dim n) {
  Tensor a = make_tensor({m, k}, kSeedMatmulA);
  Tensor b = make_tensor({k, n}, kSeedMatmulB);
  Tensor out = empty_f32({m, n});
  for (auto _ : state) {
    forge::cpu::matmul_run(kernel, static_cast<const float*>(a.data()),
                           static_cast<const float*>(b.data()),
                           static_cast<float*>(out.data()), m, k, n, threads);
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * m * k * n);
}

#if defined(FORGE_BENCH_ACCELERATE)
// For comparison only: the library does not use Accelerate.
void BM_Accelerate(benchmark::State& state, Dim m, Dim k, Dim n) {
  Tensor a = make_tensor({m, k}, kSeedMatmulA);
  Tensor b = make_tensor({k, n}, kSeedMatmulB);
  Tensor out = empty_f32({m, n});
  for (auto _ : state) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), 1.0f,
                static_cast<const float*>(a.data()), static_cast<int>(k),
                static_cast<const float*>(b.data()), static_cast<int>(n), 0.0f,
                static_cast<float*>(out.data()), static_cast<int>(n));
    benchmark::DoNotOptimize(out.data());
  }
  state.SetItemsProcessed(state.iterations() * m * k * n);
}
#endif

void register_kernel_benchmarks() {
  for (const auto& s : kKernelShapes) {
    const Dim m = s[0], k = s[1], n = s[2];
    const std::string shape = "/" + std::to_string(m) + "/" +
                              std::to_string(k) + "/" + std::to_string(n);
    for (const forge::cpu::MatmulKernel& kernel :
         forge::cpu::matmul_kernels()) {
      for (const int threads : {1, 4, 8}) {
        if (threads > 1 && !kernel.threadable) continue;
        const std::string name = std::string("BM_Kernel/") + kernel.name +
                                 "/t" + std::to_string(threads) + shape;
        benchmark::RegisterBenchmark(name.c_str(), BM_Kernel, kernel, threads,
                                     m, k, n)
            ->UseRealTime();
      }
    }
#if defined(FORGE_BENCH_ACCELERATE)
    benchmark::RegisterBenchmark(("BM_Accelerate" + shape).c_str(),
                                 BM_Accelerate, m, k, n)
        ->UseRealTime();
#endif
  }
}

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
  std::printf("FORGE benchmark header (I-4 + F-15)\n");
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
      "    TensorAllocFree 1 x n, n=1024,1048576\n"
      "    F-15, Qwen2.5-0.5B dims: d_model=896 heads=14 kv_heads=2 "
      "d_head=64 ffn=4864 vocab=151936\n"
      "    Scale          1 x 1048576      x_seed (as Sigmoid)\n"
      "    Swiglu         S x 4864, S=1,128\n"
      "    Embed          S ids into 151936 x 896, S=1,128\n"
      "    Rope           S x 64 (one head), S=1,128,512\n"
      "    Attention      [14 | 2, S, 64], S=1,16,128,512\n"
      "    Block          S x 896, biases on q/k/v, S=1,16,128,512; "
      "member i seed=0x%llX+i\n"
      "    MatmulShape    M x K x N at the block's shapes, S=1,16,128,512\n"
      "    Kernel         each matmul kernel alone, 1, 4 and 8 threads\n\n",
      static_cast<unsigned long long>(kSeedA),
      static_cast<unsigned long long>(kSeedB),
      static_cast<unsigned long long>(kSeedX),
      static_cast<unsigned long long>(kSeedReduce),
      static_cast<unsigned long long>(kSeedMatmulA),
      static_cast<unsigned long long>(kSeedMatmulB),
      static_cast<unsigned long long>(kSeedBlock));
}

}  // namespace

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  print_header();
  std::printf("  matmul_threads: %d\n", forge::ops::num_threads());
  register_kernel_benchmarks();
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
