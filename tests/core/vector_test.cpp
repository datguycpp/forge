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
  } else {
    ADD_FAILURE() << "vector file names an op with no dispatch entry: " << op;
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
  // The committed batch is the §7 starter set; an empty or shrunk directory
  // must fail loudly rather than pass vacuously.
  ASSERT_GE(files.size(), 20u) << "vector batch unexpectedly small";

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
    std::vector<Tensor> outs = make_outputs(vf);
    ASSERT_EQ(outs.size(), 1u) << "M1 ops have exactly one output";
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
