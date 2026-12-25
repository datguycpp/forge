// Reports Metal availability, device limits, pipeline compilation, and a
// quick matmul check against F64 for (1 x 896 x 128) and (32 x 896 x 128).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <forge/accelerators/metal.hpp>
#include <forge/allocator.hpp>
#include <forge/shape.hpp>
#include <memory>
#include <numbers>
#include <vector>

#include "commands.hpp"

namespace {

using forge::Dim;
using forge::metal::Commands;
using forge::metal::Context;
using forge::metal::GpuCounters;
using forge::metal::Ref;

constexpr double kAtolScale = 2e-5;
constexpr double kRtol = 1e-5;

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

std::vector<float> normal_values(std::size_t n, std::uint64_t seed) {
  std::uint64_t state = seed;
  std::vector<float> v(n);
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

std::vector<double> matmul_ref(const std::vector<float>& a,
                               const std::vector<float>& w, Dim m, Dim k,
                               Dim n) {
  std::vector<double> out(static_cast<std::size_t>(m * n), 0.0);
  for (Dim r = 0; r < m; ++r) {
    double* out_row = out.data() + static_cast<std::size_t>(r * n);
    for (Dim i = 0; i < k; ++i) {
      const double av =
          static_cast<double>(a[static_cast<std::size_t>(r * k + i)]);
      const float* w_row = w.data() + static_cast<std::size_t>(i * n);
      for (Dim c = 0; c < n; ++c) {
        out_row[c] += av * static_cast<double>(w_row[c]);
      }
    }
  }
  return out;
}

struct ScopedBuffer {
  forge::Allocator& alloc;
  void* ptr = nullptr;
  std::size_t bytes = 0;

  ScopedBuffer(forge::Allocator& a, std::size_t nbytes)
      : alloc(a), bytes(nbytes) {
    ptr = alloc.allocate(bytes, forge::kTensorAlignment);
  }
  ~ScopedBuffer() { alloc.deallocate(ptr, bytes, forge::kTensorAlignment); }
  ScopedBuffer(const ScopedBuffer&) = delete;
  ScopedBuffer& operator=(const ScopedBuffer&) = delete;
};

bool run_check(Context& ctx, Dim m, Dim k, Dim n, std::uint64_t seed) {
  const std::size_t a_count = static_cast<std::size_t>(m * k);
  const std::size_t w_count = static_cast<std::size_t>(k * n);
  const std::size_t out_count = static_cast<std::size_t>(m * n);

  const auto a_host = normal_values(a_count, seed);
  const auto w_host = normal_values(w_count, seed + 17);
  const auto want = matmul_ref(a_host, w_host, m, k, n);

  ScopedBuffer a_buf(ctx.allocator(), a_count * sizeof(float));
  ScopedBuffer w_buf(ctx.allocator(), w_count * sizeof(float));
  ScopedBuffer out_buf(ctx.allocator(), out_count * sizeof(float));
  std::memcpy(a_buf.ptr, a_host.data(), a_buf.bytes);
  std::memcpy(w_buf.ptr, w_host.data(), w_buf.bytes);
  std::memset(out_buf.ptr, 0, out_buf.bytes);

  const auto a_ref = forge::metal::find(ctx, a_buf.ptr, a_buf.bytes);
  const auto w_ref = forge::metal::find(ctx, w_buf.ptr, w_buf.bytes);
  const auto out_ref = forge::metal::find(ctx, out_buf.ptr, out_buf.bytes);
  if (!a_ref || !w_ref || !out_ref) {
    std::printf("matmul %lldx%lldx%lld: buffer lookup failed\n",
                static_cast<long long>(m), static_cast<long long>(k),
                static_cast<long long>(n));
    return false;
  }

  GpuCounters counters;
  Commands cmd(ctx);
  cmd.matmul(*a_ref, *w_ref, *out_ref, m, k, n);
  cmd.run(counters);

  const auto* got = static_cast<const float*>(out_buf.ptr);
  double scale = 0.0;
  for (const double v : want) {
    scale = std::max(scale, std::abs(v));
  }
  double max_err = 0.0;
  bool ok = true;
  for (std::size_t i = 0; i < out_count; ++i) {
    const double g = static_cast<double>(got[i]);
    if (!std::isfinite(g)) {
      ok = false;
      continue;
    }
    const double d = std::abs(g - want[i]);
    max_err = std::max(max_err, d);
    const double bound = kAtolScale * scale + kRtol * std::abs(want[i]);
    if (d > bound) {
      ok = false;
    }
  }
  const double rel = scale > 0.0 ? max_err / scale : max_err;
  std::printf("matmul %lldx%lldx%lld: rel_err=%.3e gpu_ms=%.4f %s\n",
              static_cast<long long>(m), static_cast<long long>(k),
              static_cast<long long>(n), rel, counters.gpu_seconds * 1e3,
              ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  const auto avail = forge::metal::availability();
  std::printf("usable: %s\n", avail.usable ? "yes" : "no");
  if (!avail.reason.empty()) {
    std::printf("reason: %s\n", avail.reason.c_str());
  }
  if (!avail.device.name.empty()) {
    std::printf("device: %s\n", avail.device.name.c_str());
    std::printf("working_set_bytes: %zu\n", avail.device.working_set_bytes);
    std::printf("max_buffer_bytes: %zu\n", avail.device.max_buffer_bytes);
    std::printf("threadgroup_bytes: %zu\n", avail.device.threadgroup_bytes);
    std::printf("Apple GPU families:%s\n",
                forge::metal::apple_families().c_str());
  }
  if (avail.device.name.empty()) return 0;

  std::shared_ptr<Context> ctx;
  try {
    // Also on a device the backend refuses, to learn what it lacks. Only a
    // supported device can make this program fail.
    forge::metal::TestHooks hooks;
    hooks.any_family = true;
    ctx = forge::metal::create_context_for_test(hooks);
    std::printf("kernels: compiled\n");
  } catch (const std::exception& e) {
    std::printf("kernels: %s\n", e.what());
    return avail.usable ? 1 : 0;
  }

  try {
    const bool ok1 = run_check(*ctx, 1, 896, 128, 0x1234ULL);
    const bool ok2 = run_check(*ctx, 32, 896, 128, 0x5678ULL);
    return (ok1 && ok2) || !avail.usable ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("matmul check failed: %s\n", e.what());
    return avail.usable ? 1 : 0;
  }
}
