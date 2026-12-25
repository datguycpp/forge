// Diagnosis only, not for main: which form of the tiled kernels computes
// correctly on a GPU older than Apple9. Prints, never fails.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <forge/accelerators/metal.hpp>
#include <forge/quant.hpp>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "commands.hpp"
#include "metal_test_util.hpp"

namespace forge::metal {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  return {std::istreambuf_iterator<char>(in), {}};
}

std::string replaced(std::string s, const std::string& from,
                     const std::string& to) {
  std::size_t count = 0;
  for (std::size_t i = 0; (i = s.find(from, i)) != s.npos; i += to.size()) {
    s.replace(i, from.size(), to);
    ++count;
  }
  if (count == 0) throw std::runtime_error("nothing to replace: " + from);
  return s;
}

struct Shape {
  Dim m, k, n;
};

void run_variant(const std::string& name, const std::string& source) {
  TestHooks hooks;
  hooks.any_family = true;
  hooks.source = source;
  std::shared_ptr<Context> ctx;
  try {
    ctx = create_context_for_test(hooks);
  } catch (const std::exception& e) {
    std::printf("%-26s %s\n", name.c_str(), e.what());
    return;
  }
  Allocator& al = ctx->allocator();
  constexpr int kRuns = 20;
  for (const DType d : {DType::F32, DType::BF16, DType::Q8, DType::Q4}) {
    for (const Shape s : {Shape{16, 64, 1000}, Shape{19, 200, 131},
                          Shape{40, 896, 1000}, Shape{256, 896, 256}}) {
      std::mt19937 rng(7);
      std::normal_distribution<float> normal;
      const auto kn = static_cast<std::size_t>(s.k * s.n);
      const auto mk = static_cast<std::size_t>(s.m * s.k);
      const auto mn = static_cast<std::size_t>(s.m * s.n);
      std::vector<float> rows(kn), w(kn);
      for (float& x : rows) x = normal(rng);
      const std::size_t bytes = quant::matrix_bytes(d, s.k, s.n);
      auto* wp = static_cast<std::byte*>(al.allocate(bytes, 64));
      auto* a = static_cast<float*>(al.allocate(mk * 4, 64));
      auto* o = static_cast<float*>(al.allocate(mn * 4, 64));
      if (is_block_dtype(d)) {
        quant::quantize_outputs(d, rows, s.k, s.n, 0, s.n, wp);
        quant::dequantize(d, wp, s.k, s.n, w);
      } else {
        for (std::size_t i = 0; i < kn; ++i) {
          const std::uint16_t half = quant::f32_to_bf16(rows[i]);
          w[i] = quant::bf16_to_f32(half);
          if (d == DType::F32) {
            reinterpret_cast<float*>(wp)[i] = w[i];
          } else {
            reinterpret_cast<std::uint16_t*>(wp)[i] = half;
          }
        }
      }
      for (std::size_t i = 0; i < mk; ++i) a[i] = normal(rng);
      std::vector<double> want(mn);
      for (Dim r = 0; r < s.m; ++r) {
        for (Dim i = 0; i < s.k; ++i) {
          for (Dim c = 0; c < s.n; ++c) {
            want[static_cast<std::size_t>(r * s.n + c)] +=
                double(a[r * s.k + i]) *
                double(w[static_cast<std::size_t>(i * s.n + c)]);
          }
        }
      }
      int bad_runs = 0;
      std::size_t bad = 0, nans = 0;
      double best = 1e9;
      std::string where;
      for (int run = 0; run < kRuns; ++run) {
        GpuCounters counters;
        Commands cmd(*ctx);
        cmd.matmul(*find(*ctx, a, mk * 4), Weight{*find(*ctx, wp, bytes), d},
                   *find(*ctx, o, mn * 4), s.m, s.k, s.n);
        cmd.run(counters);
        best = std::min(best, counters.gpu_seconds);
        std::size_t here = 0;
        for (std::size_t i = 0; i < mn; ++i) {
          if (std::abs(double(o[i]) - want[i]) < 1e-2) continue;
          ++here;
          nans += std::isnan(o[i]) ? 1 : 0;
          if (where.size() < 60) {
            where += " (" + std::to_string(i / static_cast<std::size_t>(s.n)) +
                     "," + std::to_string(i % static_cast<std::size_t>(s.n)) +
                     ")";
          }
        }
        bad += here;
        bad_runs += here != 0 ? 1 : 0;
      }
      std::printf(
          "RACE %-26s %-4s %3dx%3dx%4d wrong runs %2d of %d, values %zu, nan "
          "%zu, best %.3f ms%s\n",
          name.c_str(), dtype_name(d), int(s.m), int(s.k), int(s.n), bad_runs,
          kRuns, bad, nans, best * 1e3, where.c_str());
      std::fflush(stdout);
      al.deallocate(wp, bytes, 64);
      al.deallocate(a, mk * 4, 64);
      al.deallocate(o, mn * 4, 64);
    }
  }
}

TEST(TiledRace, Variants) {
  FORGE_METAL_CONTEXT(unused);
  const std::string root = FORGE_SOURCE_DIR;
  const std::string dir = root + "/accelerators/metal/kernels/";
  const std::string head = read_file(dir + "matmul.metal") + "\n" +
                           read_file(dir + "elementwise.metal") + "\n" +
                           read_file(dir + "attention.metal") + "\n";
  const std::string now = read_file(dir + "quant.metal");
  const std::string barrier = "simdgroup_barrier(mem_flags::mem_threadgroup)";
  run_variant("current", head + now);
  run_variant("main 97aba05",
              head + read_file(root + "/tests/metal/quant_97aba05.metal"));
  run_variant("threadgroup_barrier", head + replaced(now, "simdgroup_barrier(",
                                                     "threadgroup_barrier("));
  run_variant("device and threadgroup",
              head + replaced(now, barrier,
                              "simdgroup_barrier(mem_flags::mem_threadgroup | "
                              "mem_flags::mem_device)"));
  const std::string load = "    simdgroup_load(mw3, &w_tile[0][24], 32);\n";
  const std::string last =
      "    simdgroup_multiply_accumulate(c13, ma1, mw3, c13);\n";
  run_variant(
      "barrier after accumulate",
      head + replaced(replaced(now, load + "    " + barrier + ";\n", load),
                      last, last + "    " + barrier + ";\n"));
  run_variant(
      "two tiles in turn",
      head +
          replaced(replaced(now, "threadgroup float w_tile[8][32];",
                            "threadgroup float w_tiles[2][8][32];"),
                   "    simdgroup_float8x8 ma0, ma1",
                   "    threadgroup float (&w_tile)[8][32] = "
                   "w_tiles[(i >> 3) & 1u];\n    simdgroup_float8x8 ma0, ma1"));
}

}  // namespace
}  // namespace forge::metal
