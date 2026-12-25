#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <forge/ops.hpp>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "fixtures.hpp"
#include "vector_reader.hpp"

// F-7 hermetic-vector runner: every tests/vectors/*.frgv is loaded through
// the §4 reader, run through the real M1 kernel with a garbage-prefilled
// output (so an unwritten element fails instead of passing on fresh pages),
// and judged by the §3 criterion against the F64 reference in the file.

namespace forge::testing {
namespace {

#ifndef FORGE_VECTORS_DIR
#error "FORGE_VECTORS_DIR compile definition missing"
#endif

const std::filesystem::path kVectorsDir = FORGE_VECTORS_DIR;

// Ops whose vector files are executed by a models-layer runner instead:
// forge_core_tests does not link forge::models, so a block pipeline cannot run
// here. Every entry must be run by a tests/models/*_vectors_test.cpp, which
// also fails if an expected file is missing. An op absent from this list and
// from run_op's dispatch still fails below.
constexpr std::string_view kModelsRunnerOps[] = {"block_pipeline",
                                                 "decoder_pipeline"};

// Deterministic finite garbage: an op that leaves an element unwritten
// fails the criterion by magnitude; Tensor::empty never zero-initializes.
void fill_garbage(Tensor& t) {
  auto rng = seeded_rng(0xC0FFEE);
  std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
  auto* p = static_cast<float*>(t.data());
  for (Dim i = 0; i < t.numel(); ++i) {
    p[i] = dist(rng);
  }
}

// Builds the op's output as a fresh garbage-filled owner sized from the
// reference block; empty outputs stay empty (numel 0, null buffer).
std::vector<Tensor> make_outputs(const VectorFile& vf) {
  std::vector<Tensor> outs;
  for (std::size_t i = 0; i < vf.block_count(); ++i) {
    const TensorBlock& b = vf.block(i);
    if (b.kind != 1) continue;
    Tensor out = Tensor::empty(b.sizes, DType::F32);
    fill_garbage(out);
    outs.push_back(std::move(out));
  }
  return outs;
}

Tensor input_tensor(const VectorFile& vf, std::size_t i) {
  if (const std::optional<Tensor>& v = vf.input_view(i)) {
    return *v;  // shares the reader-owned read-only view
  }
  const TensorBlock& b = vf.block(i);
  return Tensor::empty(b.sizes, DType::F32);  // 0-element: no view exists
}

void run_op(const std::string& op, const std::vector<Tensor>& ins,
            std::vector<Tensor>& outs) {
  if (op == "add") {
    ops::add(ins[0], ins[1], outs[0]);
  } else if (op == "mul") {
    ops::mul(ins[0], ins[1], outs[0]);
  } else if (op == "sigmoid") {
    ops::sigmoid(ins[0], outs[0]);
  } else if (op == "silu") {
    ops::silu(ins[0], outs[0]);
  } else if (op == "softmax") {
    ops::softmax(ins[0], outs[0]);
  } else if (op == "rmsnorm") {
    const auto* eps = static_cast<const float*>(ins[1].data());
    ops::rmsnorm(ins[0], outs[0], eps[0]);  // eps rides as a rank-0 input
  } else if (op == "matmul") {
    ops::matmul(ins[0], ins[1], outs[0]);
  } else if (op == "swiglu") {
    ops::swiglu(ins[0], ins[1], outs[0]);
  } else if (op == "embed") {
    ops::embed(ins[0], ins[1], outs[0]);  // ids [S] F32-exact-integers, table
  } else if (op == "rope") {
    const Dim s = ins[0].sizes()[0];
    const Dim half = ins[0].sizes()[1] / 2;
    ops::RopeScratch sc{Tensor::empty({s, half}, DType::F32),
                        Tensor::empty({s, half}, DType::F32),
                        Tensor::empty({s, half}, DType::F32),
                        Tensor::empty({s, half}, DType::F32),
                        Tensor::empty({s, half}, DType::F32)};
    ops::rope(ins[0], ins[1], ins[2], sc, outs[0]);
  } else {
    ADD_FAILURE() << "vector file names an op with no dispatch entry: " << op;
  }
}

// ADR 0006 §1.6 staged attention pipeline, driven with the runner's own
// buffers (the two-layer structure: ops directly, never through a helper
// call where P overwrites scores). Stages are compared at pass boundaries
// — every file input anchors at least one checkpoint computed from its
// bits: q -> q_s, k -> scores (via the exact k^T copy), mask -> masked,
// v -> out. Stage -> row mapping is part of the pipeline spec; the file's
// single row field names the terminal stage.
void run_attention_pipeline(const VectorFile& vf,
                            const std::vector<Tensor>& ins) {
  ASSERT_EQ(ins.size(), 5u);
  const Tensor& q = ins[0];
  const Tensor& k = ins[1];
  const Tensor& v = ins[2];
  const Tensor& mask = ins[3];
  const float alpha = static_cast<const float*>(ins[4].data())[0];
  ASSERT_EQ(q.sizes().size(), 3u);
  const Dim H = q.sizes()[0], S = q.sizes()[1], d = q.sizes()[2];
  ASSERT_EQ(k.sizes()[0], H);
  ASSERT_EQ(k.sizes()[1], S);
  ASSERT_EQ(k.sizes()[2], d);
  ASSERT_EQ(v.sizes()[0], H);
  ASSERT_EQ(v.sizes()[1], S);
  ASSERT_EQ(v.sizes()[2], d);
  ASSERT_EQ(mask.numel(), S * S);

  auto scratch = [&](std::vector<Dim> sizes) {
    Tensor t = Tensor::empty(std::move(sizes), DType::F32);
    fill_garbage(t);
    return t;
  };
  Tensor q_s = scratch({H, S, d});
  Tensor k_t = scratch({H, d, S});
  Tensor scores = scratch({H, S, S});
  Tensor masked = scratch({H, S, S});
  Tensor out = scratch({H, S, d});

  // Per-head 2-D views over contiguous [H, R, C] buffers: the slice {R, C}
  // with strides {C, 1} is itself contiguous, and geometry comes from each
  // tensor's own sizes so k_t's {d, S} heads work like q_s's {S, d} heads.
  // Built up front: op `out` parameters bind to lvalues, not temporaries.
  auto writable_head = [](Tensor& t, Dim h) {
    const Dim rows = t.sizes()[1], cols = t.sizes()[2];
    return Tensor::view(
        static_cast<void*>(static_cast<char*>(t.data()) + h * rows * cols * 4),
        std::vector<Dim>{rows, cols}, DType::F32, std::vector<Dim>{cols, 1});
  };
  auto const_head = [](const Tensor& t, Dim h) {
    const Dim rows = t.sizes()[1], cols = t.sizes()[2];
    return Tensor::view(
        static_cast<const void*>(static_cast<const char*>(t.data()) +
                                 h * rows * cols * 4),
        std::vector<Dim>{rows, cols}, DType::F32, std::vector<Dim>{cols, 1});
  };
  std::vector<Tensor> qh, qsh, kth, vh, sh, mh, oh;
  for (Dim h = 0; h < H; ++h) {
    qh.push_back(const_head(q, h));
    qsh.push_back(writable_head(q_s, h));
    kth.push_back(writable_head(k_t, h));
    vh.push_back(const_head(v, h));
    sh.push_back(writable_head(scores, h));
    mh.push_back(writable_head(masked, h));
    oh.push_back(writable_head(out, h));
  }

  const ToleranceRow& row_elem = row_by_name("elementwise");
  const ToleranceRow& row_mm = row_by_name("matmul");
  const ToleranceRow& row_mask = row_by_name("mask_stage");
  const ToleranceRow& row_msmax = row_by_name("masked_softmax");

  // Stage A: scale into q_s, exact k^T copy, QK^T into scores.
  for (Dim h = 0; h < H; ++h) {
    ops::scale(qh[h], alpha, qsh[h]);
  }
  {
    const auto* kp = static_cast<const float*>(k.data());
    auto* ktp = static_cast<float*>(k_t.data());
    for (Dim h = 0; h < H; ++h) {
      for (Dim i = 0; i < S; ++i) {
        for (Dim j = 0; j < d; ++j) {
          ktp[(h * d + j) * S + i] =
              kp[(h * S + i) * d + j];  // zero arithmetic
        }
      }
    }
  }
  for (Dim h = 0; h < H; ++h) {
    ops::matmul(qsh[h], kth[h], sh[h]);
  }
  expect_close("attention_pipeline.q_s", q_s, vf.reference(0), row_elem);
  expect_close("attention_pipeline.scores", scores, vf.reference(1), row_mm);

  // Stage B: additive mask.
  for (Dim h = 0; h < H; ++h) {
    ops::add(sh[h], mask, mh[h]);
  }
  expect_close("attention_pipeline.masked", masked, vf.reference(2), row_mask);

  // Stage C: masked softmax, P reusing the scores buffer (ADR 0006 §1.6).
  for (Dim h = 0; h < H; ++h) {
    ops::softmax(mh[h], sh[h]);
  }
  expect_close("attention_pipeline.p", scores, vf.reference(3), row_msmax);

  // Stage D: value matmul.
  for (Dim h = 0; h < H; ++h) {
    ops::matmul(sh[h], vh[h], oh[h]);
  }
  expect_close("attention_pipeline.out", out, vf.reference(4), row_mm);
}

// ADR 0005 §3 table drift check, C++ side: rebuild cos/sin from the declared
// positions via the F64-compute-then-cast contract (std::pow/cos/sin — an
// independent libm from the generator's numpy) and compare against the
// file's input bits at <= 1 F32 ulp elementwise. Report fields per the ADR:
// match count, exact-match fraction, max ulp, first differing (pos, dim).
std::int64_t f32_ulp_distance(float a, float b) {
  std::uint32_t ua, ub;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  const auto ordered = [](std::uint32_t u) {
    return (u & 0x80000000u) ? 0xFFFFFFFFu - u : (u | 0x80000000u);
  };
  const std::uint32_t oa = ordered(ua), ob = ordered(ub);
  return oa > ob ? static_cast<std::int64_t>(oa - ob)
                 : static_cast<std::int64_t>(ob - oa);
}

void check_rope_tables(const VectorFile& vf, const std::string& case_name) {
  static const std::map<std::string, std::vector<double>> kPositions = {
      {"rope_small", {0, 1, 2, 3}},
      {"rope_long_positions", {0, 1, 2, 1023, 1024, 4095, 4096, 8191}},
  };
  const auto it = kPositions.find(case_name);
  if (it == kPositions.end()) return;  // no declared position spec
  const auto& positions = it->second;
  const Dim d_half = vf.block(1).sizes[1];
  const double base = 10000.0;
  const float* cos_bits = static_cast<const float*>(vf.input_view(1)->data());
  const float* sin_bits = static_cast<const float*>(vf.input_view(2)->data());
  std::int64_t mismatches = 0, exact = 0, max_ulp = 0;
  std::size_t total = 0, first_pos = 0, first_dim = 0;
  float first_got = 0.0f, first_want = 0.0f;
  for (std::size_t p = 0; p < positions.size(); ++p) {
    for (Dim j = 0; j < d_half; ++j) {
      const double theta =
          std::pow(base, -2.0 * static_cast<double>(j) /
                             (2.0 * static_cast<double>(d_half)));
      const double ang = positions[p] * theta;
      const float want[2] = {static_cast<float>(std::cos(ang)),
                             static_cast<float>(std::sin(ang))};
      const float got[2] = {cos_bits[p * d_half + j], sin_bits[p * d_half + j]};
      for (int k = 0; k < 2; ++k) {
        ++total;
        const std::int64_t ulp = f32_ulp_distance(got[k], want[k]);
        if (ulp == 0) ++exact;
        if (ulp > max_ulp) max_ulp = ulp;
        if (ulp > 1) {
          ++mismatches;
          if (mismatches == 1) {
            first_pos = p;
            first_dim = j;
            first_got = got[k];
            first_want = want[k];
          }
        }
      }
    }
  }
  if (mismatches > 0) {
    ADD_FAILURE() << "rope table drift exceeds 1 F32 ulp (" << case_name
                  << "): mismatches=" << mismatches << "/" << total
                  << " exact_fraction="
                  << (static_cast<double>(exact) / static_cast<double>(total))
                  << " max_ulp=" << max_ulp
                  << " first differing (pos=" << first_pos
                  << ", dim=" << first_dim << ") got=" << first_got
                  << " want=" << first_want;
  }
}

TEST(VectorFiles, AllHermeticVectorsPassTheirRows) {
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(kVectorsDir, ec)) {
    if (entry.path().extension() == ".frgv") files.push_back(entry.path());
  }
  ASSERT_EQ(ec, std::error_code{}) << "cannot list " << kVectorsDir;
  // The committed batch is the §7 starter set plus the F-13 block cases; an
  // empty or shrunk directory must fail loudly rather than pass vacuously.
  ASSERT_GE(files.size(), 40u) << "vector batch unexpectedly small";

  for (const auto& path : files) {
    SCOPED_TRACE(path.filename().string());
    VectorFile vf;
    try {
      vf = VectorFile::load(path.string());
    } catch (const std::exception& e) {
      ADD_FAILURE() << "load failed: " << e.what();
      continue;
    }
    EXPECT_EQ(vf.generator(), std::string("forge-gen 1.0"));

    std::vector<Tensor> ins;
    for (std::size_t i = 0; i < vf.block_count(); ++i) {
      if (vf.block(i).kind == 0) ins.push_back(input_tensor(vf, i));
    }
    if (std::find(std::begin(kModelsRunnerOps), std::end(kModelsRunnerOps),
                  std::string_view(vf.op_name())) !=
        std::end(kModelsRunnerOps)) {
      continue;  // run by forge_models_tests (*_vectors_test.cpp)
    }
    if (vf.op_name() == "attention_pipeline") {
      run_attention_pipeline(vf, ins);
      continue;
    }
    if (vf.op_name() == "rope") {
      check_rope_tables(vf, path.stem().string());
    }
    std::vector<Tensor> outs = make_outputs(vf);
    ASSERT_EQ(outs.size(), 1u) << "single-op cases have exactly one output";
    try {
      run_op(vf.op_name(), ins, outs);
    } catch (const std::exception& e) {
      ADD_FAILURE() << "kernel threw: " << e.what();
      continue;
    }
    expect_close(vf.op_name().c_str(), outs[0], vf.reference(0), vf.row());
  }
}

}  // namespace
}  // namespace forge::testing
