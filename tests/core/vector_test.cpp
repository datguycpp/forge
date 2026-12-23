#include <gtest/gtest.h>

#include <filesystem>
#include <forge/ops.hpp>
#include <optional>
#include <stdexcept>
#include <string>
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

TEST(VectorFiles, AllHermeticVectorsPassTheirRows) {
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(kVectorsDir, ec)) {
    if (entry.path().extension() == ".frgv") files.push_back(entry.path());
  }
  ASSERT_EQ(ec, std::error_code{}) << "cannot list " << kVectorsDir;
  // The committed batch is the §7 starter set; an empty or shrunk directory
  // must fail loudly rather than pass vacuously.
  ASSERT_GE(files.size(), 35u) << "vector batch unexpectedly small";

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
    if (vf.op_name() == "attention_pipeline") {
      run_attention_pipeline(vf, ins);
      continue;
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
