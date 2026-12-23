#include <gtest/gtest.h>

#include <cmath>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <stdexcept>
#include <vector>

// F-9 out-contract + exactness tests. The embed row is the exact family
// (floor 0): every value asserted here is bit-exact against the table.

namespace forge {
namespace {

Tensor make_table(std::vector<Dim> shape, const std::vector<float>& vals) {
  Tensor t = Tensor::empty(std::move(shape), DType::F32);
  EXPECT_EQ(t.numel(), static_cast<Dim>(vals.size()));
  auto* p = static_cast<float*>(t.data());
  for (std::size_t i = 0; i < vals.size(); ++i) {
    p[i] = vals[i];
  }
  return t;
}

std::vector<float> read_back(const Tensor& t) {
  const auto* p = static_cast<const float*>(t.data());
  return std::vector<float>(p, p + t.numel());
}

// --- exactness ---------------------------------------------------------------

TEST(EmbedOps, GatheredRowsAreBitIdenticalToTableRows) {
  const std::vector<float> vals = {1.0f,  -2.5f, 0.25f, 3.75f,   // row 0
                                   -1.0f, 0.0f,  2.0f,  -0.25f,  // row 1
                                   9.5f,  -9.5f, 1.0f,  1.0f};   // row 2
  Tensor table = make_table({3, 4}, vals);
  Tensor ids = make_table({3}, {2.0f, 0.0f, 1.0f});
  Tensor out = Tensor::empty({3, 4}, DType::F32);
  ops::embed(ids, table, out);
  const auto got = read_back(out);
  // ids {2, 0, 1} -> out rows are table rows 2, 0, 1 — byte-for-byte.
  EXPECT_EQ(got[0], 9.5f);
  EXPECT_EQ(got[1], -9.5f);
  EXPECT_EQ(got[4], 1.0f);
  EXPECT_EQ(got[5], -2.5f);
  EXPECT_EQ(got[8], -1.0f);
  EXPECT_EQ(got[9], 0.0f);
  EXPECT_EQ(std::signbit(got[9]), false);  // +0 preserved exactly
  EXPECT_EQ(got[11], -0.25f);
}

TEST(EmbedOps, BoundaryIdsGatherFirstAndLastRows) {
  Tensor table = make_table({6, 3}, std::vector<float>(18, 1.0f));
  auto* p = static_cast<float*>(table.data());
  p[0] = 7.0f;    // row 0 marker
  p[15] = -7.0f;  // row 5 marker
  Tensor ids = make_table({2}, {5.0f, 0.0f});
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  ops::embed(ids, table, out);
  EXPECT_EQ(read_back(out)[0], -7.0f);
  EXPECT_EQ(read_back(out)[3], 7.0f);
}

TEST(EmbedOps, ReadOnlyTableWorks) {
  static const float ro[6] = {1, 2, 3, 4, 5, 6};
  Tensor table = Tensor::view(ro, {2, 3}, DType::F32);
  Tensor ids = make_table({1}, {1.0f});
  Tensor out = Tensor::empty({1, 3}, DType::F32);
  ops::embed(ids, table, out);  // weights are read-only views in Phase 3
  EXPECT_EQ(read_back(out), std::vector<float>({4.0f, 5.0f, 6.0f}));
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(EmbedOps, FractionalIdThrowsNamingPosition) {
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor ids = make_table({2}, {0.0f, 1.5f});
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  try {
    ops::embed(ids, table, out);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("[1]"), std::string::npos) << e.what();
  }
}

TEST(EmbedOps, NegativeAndOutOfRangeIdsThrow) {
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({1, 2}, DType::F32);
  EXPECT_THROW(ops::embed(make_table({1}, {-1.0f}), table, out),
               std::invalid_argument);
  EXPECT_THROW(ops::embed(make_table({1}, {4.0f}), table, out),  // == vocab
               std::invalid_argument);
  EXPECT_THROW(
      ops::embed(make_table({1}, {std::numeric_limits<float>::infinity()}),
                 table, out),
      std::invalid_argument);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(ops::embed(make_table({1}, {nan}), table, out),
               std::invalid_argument);
}

TEST(EmbedOps, WrongOutShapeThrows) {
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor ids = make_table({2}, {0.0f, 1.0f});
  Tensor out = Tensor::empty({2, 3}, DType::F32);  // d mismatch
  EXPECT_THROW(ops::embed(ids, table, out), std::invalid_argument);
}

TEST(EmbedOps, NonContiguousInputsThrow) {
  float buf[8] = {};
  Tensor table = Tensor::view(buf, {2, 4}, DType::F32, {4, 2});  // transposed
  Tensor ids = make_table({1}, {0.0f});
  Tensor out = Tensor::empty({1, 4}, DType::F32);
  EXPECT_THROW(ops::embed(ids, table, out), std::invalid_argument);
}

TEST(EmbedOps, AliasedOutThrows) {
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor ids = make_table({2}, {0.0f, 1.0f});
  EXPECT_THROW(ops::embed(ids, table, table), std::invalid_argument);
}

TEST(EmbedOps, ZeroLengthIdsSucceedWithoutWrites) {
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor ids = Tensor::empty({0}, DType::F32);
  Tensor out = Tensor::empty({0, 2}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::embed(ids, table, out);  // vacuous; ids-domain loop never runs
  EXPECT_EQ(out.data(), nullptr);
}

TEST(EmbedOps, ThrowLeavesOutUnchanged) {
  const float sentinel = -31.25f;
  Tensor table = make_table({4, 2}, std::vector<float>(8, 1.0f));
  Tensor ids = make_table({2}, {0.0f, 9.0f});  // 9 >= vocab: throws
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  EXPECT_THROW(ops::embed(ids, table, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);
  }
}

}  // namespace
}  // namespace forge
