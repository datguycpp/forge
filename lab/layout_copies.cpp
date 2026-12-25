// I-5: how much of models::block() is spent in explicit layout copies, at the
// Qwen2.5-0.5B geometry. The library is not instrumented: the copy loops of
// block.cpp, attention.cpp and rope.cpp are replicated here and timed on their
// own, on buffers of the same shapes. Keep the replicas in step with those
// files. Results: docs/benchmarks/2026-12-25-layout-copies.md.
//
// Each repetition times, in this order: block(); one pass of all the copies
// (their buffers as block() and the previous repetition left the cache); the
// average of further passes back to back (buffers in cache).
//
// Usage: forge_layout_copies [matmul_threads]   (default: the library's)

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <forge/models/block.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <vector>

namespace {

using forge::Dim;
using forge::DType;
using forge::Tensor;

// volatile: the library sees these sizes only at run time, so the replicas
// must not get constant-size copies either.
volatile Dim v_heads = 14;
volatile Dim v_kv_heads = 2;
volatile Dim v_d_head = 64;
constexpr Dim kDModel = 896;
constexpr Dim kKvDim = 128;
constexpr Dim kFfn = 4864;

// Makes the compiler assume the buffer is read and written.
void clobber(void* p) { asm volatile("" : : "g"(p) : "memory"); }

// --- replicas ---------------------------------------------------------------

// block.cpp
[[gnu::noinline]] void scatter_to_heads(const float* src, Dim s, Dim h, Dim d,
                                        float* dst) {
  for (Dim i = 0; i < s; ++i) {
    for (Dim hh = 0; hh < h; ++hh) {
      std::copy_n(src + i * (h * d) + hh * d, d, dst + (hh * s + i) * d);
    }
  }
  clobber(dst);
}

// block.cpp
[[gnu::noinline]] void scatter_from_heads(const float* src, Dim s, Dim h, Dim d,
                                          float* dst) {
  for (Dim i = 0; i < s; ++i) {
    for (Dim hh = 0; hh < h; ++hh) {
      std::copy_n(src + (hh * s + i) * d, d, dst + i * (h * d) + hh * d);
    }
  }
  clobber(dst);
}

// attention.cpp
[[gnu::noinline]] void transpose_copy(const float* src, Dim rows, Dim cols,
                                      float* dst) {
  for (Dim r = 0; r < rows; ++r) {
    const float* row = src + r * cols;
    for (Dim c = 0; c < cols; ++c) {
      dst[c * rows + r] = row[c];
    }
  }
  clobber(dst);
}

// rope.cpp copy_half
[[gnu::noinline]] void copy_half(const float* src, Dim s, Dim d, bool second,
                                 float* dst) {
  const Dim half = d / 2;
  for (Dim i = 0; i < s; ++i) {
    const float* row = src + i * d + (second ? half : 0);
    std::memcpy(dst + i * half, row,
                static_cast<std::size_t>(half) * sizeof(float));
  }
  clobber(dst);
}

// rope.cpp scatter_half
[[gnu::noinline]] void scatter_half(const float* src, Dim s, Dim d, bool second,
                                    float* dst) {
  const Dim half = d / 2;
  for (Dim i = 0; i < s; ++i) {
    float* row = dst + i * d + (second ? half : 0);
    std::memcpy(row, src + i * half,
                static_cast<std::size_t>(half) * sizeof(float));
  }
  clobber(dst);
}

// ----------------------------------------------------------------------------

Tensor empty_f32(std::vector<Dim> sizes) {
  return Tensor::empty(std::move(sizes), DType::F32);
}

float* ptr(Tensor& t) { return static_cast<float*>(t.data()); }

Tensor filled(std::vector<Dim> sizes) {
  Tensor t = empty_f32(std::move(sizes));
  float* p = ptr(t);
  // Values in [-1, 1); only the timing matters.
  for (Dim i = 0; i < t.numel(); ++i) {
    p[i] = static_cast<float>((i * 7919 + 13) % 2048) / 1024.0f - 1.0f;
  }
  return t;
}

enum Group { kSplitQkv, kRope, kTranspose, kMerge, kGroups };
const char* const kGroupNames[kGroups] = {"q/k/v head split", "rope halves",
                                          "attention k^T", "head merge"};

struct Run {
  Dim s;
  Dim heads = v_heads, kv = v_kv_heads, d = v_d_head, half = d / 2;

  Tensor x, wq, wk, wv, wo, wg, wu, wd, bq, bk, bv, cos, sin, mask, out;
  forge::models::BlockScratch sc;

  explicit Run(Dim seq)
      : s(seq),
        x(filled({s, kDModel})),
        wq(filled({kDModel, kDModel})),
        wk(filled({kDModel, kKvDim})),
        wv(filled({kDModel, kKvDim})),
        wo(filled({kDModel, kDModel})),
        wg(filled({kDModel, kFfn})),
        wu(filled({kDModel, kFfn})),
        wd(filled({kFfn, kDModel})),
        bq(filled({kDModel})),
        bk(filled({kKvDim})),
        bv(filled({kKvDim})),
        cos(filled({s, half})),
        sin(filled({s, half})),
        mask(empty_f32({s, s})),
        out(empty_f32({s, kDModel})),
        sc{{empty_f32({s, d}), empty_f32({d, s}), empty_f32({s, s}),
            empty_f32({s, s})},
           {empty_f32({s, half}), empty_f32({s, half}), empty_f32({s, half}),
            empty_f32({s, half}), empty_f32({s, half})},
           empty_f32({s, kDModel}),
           empty_f32({s, kDModel}),
           empty_f32({s, kDModel}),
           empty_f32({heads, s, d}),
           empty_f32({kv, s, d}),
           empty_f32({kv, s, d}),
           empty_f32({heads, s, d}),
           empty_f32({kv, s, d}),
           empty_f32({heads, s, d}),
           empty_f32({s, kDModel}),
           empty_f32({s, kDModel}),
           empty_f32({s, kDModel}),
           empty_f32({s, kFfn}),
           empty_f32({s, kFfn}),
           empty_f32({s, kFfn}),
           empty_f32({s, kDModel})} {
    float* m = ptr(mask);
    for (Dim i = 0; i < s; ++i) {
      for (Dim j = 0; j < s; ++j) {
        m[i * s + j] = j > i ? -std::numeric_limits<float>::infinity() : 0.0f;
      }
    }
  }

  void block() {
    const forge::models::BlockWeights w{wq, wk, wv,  wo,  wg,
                                        wu, wd, &bq, &bk, &bv};
    forge::models::block(x, w, cos, sin, mask, heads, kv, d, kFfn, 1e-6f, sc,
                         out);
    clobber(ptr(out));
  }

  void rope_copies(Tensor& in, Tensor& rotated, Dim n) {
    for (Dim h = 0; h < n; ++h) {
      float* src = ptr(in) + h * s * d;
      float* dst = ptr(rotated) + h * s * d;
      copy_half(src, s, d, false, ptr(sc.rope.x1c));
      copy_half(src, s, d, true, ptr(sc.rope.x2c));
      scatter_half(ptr(sc.rope.t2), s, d, false, dst);
      scatter_half(ptr(sc.rope.t1), s, d, true, dst);
    }
  }

  void copies(Group g) {
    switch (g) {
      case kSplitQkv:
        // The library splits from proj, rewritten by each projection.
        scatter_to_heads(ptr(sc.proj), s, heads, d, ptr(sc.q));
        scatter_to_heads(ptr(sc.proj), s, kv, d, ptr(sc.k));
        scatter_to_heads(ptr(sc.proj), s, kv, d, ptr(sc.v));
        break;
      case kRope:
        rope_copies(sc.q, sc.q_rope, heads);
        rope_copies(sc.k, sc.k_rope, kv);
        break;
      case kTranspose:
        for (Dim h = 0; h < kv; ++h) {
          transpose_copy(ptr(sc.k_rope) + h * s * d, s, d, ptr(sc.attn.k_t));
        }
        break;
      case kMerge:
        scatter_from_heads(ptr(sc.attn_out), s, heads, d, ptr(sc.attn_merge));
        break;
      case kGroups:
        break;
    }
  }

  void all_copies() {
    for (int g = 0; g < kGroups; ++g) copies(static_cast<Group>(g));
  }

  // Split then merge, and the two rope halves copied out and back, must give
  // the input again. Catches a replica that skips or misplaces elements.
  bool replicas_round_trip() {
    Tensor in = filled({s, kDModel});
    Tensor split = empty_f32({heads, s, d});
    Tensor back = empty_f32({s, kDModel});
    scatter_to_heads(ptr(in), s, heads, d, ptr(split));
    scatter_from_heads(ptr(split), s, heads, d, ptr(back));
    Tensor t = empty_f32({d, s});
    Tensor tt = empty_f32({s, d});
    transpose_copy(ptr(in), s, d, ptr(t));
    transpose_copy(ptr(t), d, s, ptr(tt));
    Tensor a = empty_f32({s, half});
    Tensor b = empty_f32({s, half});
    Tensor r = empty_f32({s, d});
    copy_half(ptr(in), s, d, false, ptr(a));
    copy_half(ptr(in), s, d, true, ptr(b));
    scatter_half(ptr(a), s, d, false, ptr(r));
    scatter_half(ptr(b), s, d, true, ptr(r));
    // tt and r are [s, d]: compared with the leading s*d values of in.
    const auto same = [](Tensor& got, Tensor& want) {
      return std::memcmp(
                 got.data(), want.data(),
                 static_cast<std::size_t>(got.numel()) * sizeof(float)) == 0;
    };
    return same(back, in) && same(tt, in) && same(r, in);
  }
};

double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Stats {
  double min, median;
};

Stats stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v.front(), v[v.size() / 2]};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) forge::ops::set_num_threads(std::atoi(argv[1]));
  std::printf("matmul_threads: %d\n", forge::ops::num_threads());
  std::printf("times in microseconds, min / median\n");

  struct Case {
    Dim s;
    int reps, inner;  // repetitions; back-to-back copy passes per repetition
  };
  for (const Case c : {Case{1, 301, 1000}, Case{16, 201, 200},
                       Case{128, 101, 20}, Case{512, 41, 5}}) {
    Run run(c.s);
    if (!run.replicas_round_trip()) {
      std::fprintf(stderr, "replica round trip failed at S=%lld\n",
                   static_cast<long long>(c.s));
      return 1;
    }
    run.block();  // warm up: pool, pages
    std::vector<double> block, once, warm, group[kGroups];
    for (int r = 0; r < c.reps; ++r) {
      double t0 = now_us();
      run.block();
      double t1 = now_us();
      run.all_copies();
      double t2 = now_us();
      block.push_back(t1 - t0);
      once.push_back(t2 - t1);
      t0 = now_us();
      for (int i = 0; i < c.inner; ++i) run.all_copies();
      warm.push_back((now_us() - t0) / c.inner);
      for (int g = 0; g < kGroups; ++g) {
        t0 = now_us();
        for (int i = 0; i < c.inner; ++i) run.copies(static_cast<Group>(g));
        group[g].push_back((now_us() - t0) / c.inner);
      }
    }
    const Stats b = stats(block), o = stats(once), w = stats(warm);
    std::printf("\nS=%lld  reps=%d\n", static_cast<long long>(c.s), c.reps);
    std::printf("  block()            %10.2f / %10.2f\n", b.min, b.median);
    std::printf("  copies, one pass   %10.2f / %10.2f   %.2f%% / %.2f%%\n",
                o.min, o.median, 100 * o.min / b.min,
                100 * o.median / b.median);
    std::printf("  copies, in cache   %10.2f / %10.2f   %.2f%% / %.2f%%\n",
                w.min, w.median, 100 * w.min / b.min,
                100 * w.median / b.median);
    for (int g = 0; g < kGroups; ++g) {
      const Stats s = stats(group[g]);
      std::printf("    %-16s %10.3f / %10.3f\n", kGroupNames[g], s.min,
                  s.median);
    }
  }
  return 0;
}
