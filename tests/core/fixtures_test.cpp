#include "fixtures.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vector_reader.hpp"

// F-7 conformance tests: the §3 criterion against the ADR's pinned cases
// (dyadic sentinel, vacuous empty, all-zero, non-finite policies, report
// fields) and the §4 reader against hostile-format mutations of a
// generator-produced file. The single writer of vector files is
// tools/gen_vectors.py — these tests mutate its output bytes in memory.

namespace forge::testing {
namespace {

#ifndef FORGE_VECTORS_DIR
#error "FORGE_VECTORS_DIR compile definition missing"
#endif

const std::filesystem::path kVectorsDir = FORGE_VECTORS_DIR;

std::vector<std::byte> file_bytes(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + p.string());
  std::vector<char> chars{std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>{}};
  std::vector<std::byte> bytes(chars.size());
  std::memcpy(bytes.data(), chars.data(), chars.size());
  return bytes;
}

// Dyadic sentinel row (ADR 0003 §3): power-of-two constants so every bound
// is exactly representable and verdicts are rounding-free.
constexpr ToleranceRow kSentinel = {"sentinel",
                                    0x1p-8,
                                    0x1p-8,
                                    ReductionClass::None,
                                    NonFinitePolicy::Undeclared,
                                    "dyadic drift guard"};

TEST(Criterion, DyadicSentinelAtBoundPasses) {
  // ref all-ones => scale = 1; atol = 2^-8 * 1; bound = 2^-8 + 2^-8 = 2^-7
  // — exactly representable, so the verdicts are rounding-free.
  const std::vector<double> ref = {1.0, 1.0, 1.0};
  const double bound = 0x1p-8 + 0x1p-8;
  const std::vector<double> got = {1.0 + bound, 1.0, 1.0};
  const CloseReport r = evaluate_close("sentinel", got, ref, kSentinel);
  EXPECT_TRUE(r.pass) << r.detail;  // tie is <=: exactly at bound passes
}

TEST(Criterion, DyadicSentinelUlpInsidePassesUlpOutsideFails) {
  const std::vector<double> ref = {1.0, 1.0, 1.0, 1.0};
  const double bound = 0x1p-8 + 0x1p-8;  // = 2^-7, dyadic
  const std::vector<double> inside = {1.0, 1.0 + bound - 0x1p-52, 1.0, 1.0};
  EXPECT_TRUE(evaluate_close("sentinel", inside, ref, kSentinel).pass);
  const std::vector<double> outside = {1.0, 1.0, 1.0, 1.0 + bound + 0x1p-52};
  const CloseReport r = evaluate_close("sentinel", outside, ref, kSentinel);
  EXPECT_FALSE(r.pass);
  EXPECT_NE(r.detail.find("worst element idx=3"), std::string::npos)
      << r.detail;
}

TEST(Criterion, EmptyOutputPassesVacuously) {
  const CloseReport r =
      evaluate_close("add", {}, {}, row_by_name("elementwise"));
  EXPECT_TRUE(r.pass);
  EXPECT_TRUE(r.detail.empty());
}

TEST(Criterion, AllZeroReferenceIsExactZero) {
  const std::vector<double> ref = {0.0, 0.0, 0.0, 0.0};
  const std::vector<double> exact = {0.0, -0.0, 0.0, 0.0};
  EXPECT_TRUE(
      evaluate_close("add", exact, ref, row_by_name("elementwise")).pass);
  // scale = 0 => atol = 0: any noise fails with zero tolerance budget.
  const std::vector<double> noise = {0.0, 1e-30f, 0.0, 0.0};
  const CloseReport r =
      evaluate_close("add", noise, ref, row_by_name("elementwise"));
  EXPECT_FALSE(r.pass);
  EXPECT_NE(r.detail.find("worst element idx=1"), std::string::npos)
      << r.detail;
}

TEST(Criterion, UndeclaredRefSideInfFailsLoudly) {
  // The silent-pass hole: ref +Inf must not make atol infinite and pass all.
  const std::vector<double> want = {1.0,
                                    std::numeric_limits<double>::infinity()};
  const std::vector<double> got = {1.0, 1e100};
  const CloseReport r =
      evaluate_close("add", got, want, row_by_name("elementwise"));
  EXPECT_FALSE(r.pass);
  EXPECT_NE(r.detail.find("side=reference kind=+inf"), std::string::npos)
      << r.detail;
}

TEST(Criterion, UndeclaredGotSideNanNamesKernelSide) {
  const std::vector<double> want = {1.0, 2.0};
  const std::vector<double> got = {1.0,
                                   std::numeric_limits<double>::quiet_NaN()};
  const CloseReport r =
      evaluate_close("add", got, want, row_by_name("elementwise"));
  EXPECT_FALSE(r.pass);
  EXPECT_NE(r.detail.find("side=got kind=nan"), std::string::npos) << r.detail;
}

TEST(Criterion, DeclaredRowComparesNonFiniteByIdentity) {
  // silu row is Declared: NaN<->NaN and +/-Inf identity pairs pass;
  // finite<->non-finite mismatches fail.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> finite_pair = {1.0, 0.0, -inf, inf};
  const std::vector<double> identity = {1.0, nan, -inf, inf};
  EXPECT_TRUE(
      evaluate_close("silu", identity, identity, row_by_name("silu")).pass);
  const CloseReport mismatch =
      evaluate_close("silu", identity, finite_pair, row_by_name("silu"));
  EXPECT_FALSE(mismatch.pass);
  EXPECT_NE(mismatch.detail.find("non-finite mismatch at idx=1"),
            std::string::npos)
      << mismatch.detail;
}

TEST(Criterion, ElementCountMismatchFails) {
  const std::vector<double> one = {1.0};
  const std::vector<double> two = {1.0, 2.0};
  const CloseReport r =
      evaluate_close("add", one, two, row_by_name("elementwise"));
  EXPECT_FALSE(r.pass);
  EXPECT_NE(r.detail.find("element count mismatch got=1 reference=2"),
            std::string::npos)
      << r.detail;
}

TEST(Criterion, UnknownRowNameThrows) {
  EXPECT_THROW(row_by_name("nope"), std::runtime_error);
}

// --- reader hostile-format tests ---------------------------------------------

// Minimal header walker for the test: reaches the block table of a
// generator-produced file. Test-side format knowledge only — the writer
// stays unique in tools/gen_vectors.py.
struct Walker {
  const std::vector<std::byte>& b;
  std::size_t pos = 0;

  std::uint32_t u32() {
    if (pos + 4 > b.size()) {
      fprintf(stderr, "WALKER OOB u32 @%zu (size %zu)\n", pos, b.size());
      std::abort();
    }
    std::uint32_t v;
    std::memcpy(&v, b.data() + pos, 4);
    pos += 4;
    return v;
  }
  std::uint64_t u64() {
    if (pos + 8 > b.size()) {
      fprintf(stderr, "WALKER OOB u64 @%zu (size %zu)\n", pos, b.size());
      std::abort();
    }
    std::uint64_t v;
    std::memcpy(&v, b.data() + pos, 8);
    pos += 8;
    return v;
  }
  std::string str() {
    const std::uint32_t n = u32();
    if (pos + n > b.size()) {
      fprintf(stderr, "WALKER OOB str len %u @%zu (size %zu)\n", n, pos,
              b.size());
      std::abort();
    }
    std::string s(reinterpret_cast<const char*>(b.data() + pos), n);
    pos += n;
    return s;
  }
};

struct Mutated {
  std::vector<std::byte> bytes;
  std::size_t checksum_pos;  // always 12
  // block 0 fields (byte offsets):
  std::size_t kind_pos, dtype_pos, rank_pos, sizes_pos, strides_pos,
      byte_len_pos, offset_pos;
  std::uint64_t byte_len, payload_offset;
  std::uint64_t n_inputs, n_outputs;
};

Mutated locate(const std::vector<std::byte>& src) {
  Mutated m;
  m.bytes = src;
  m.checksum_pos = 12;
  Walker w{src};
  w.pos = 4 + 4 + 4 + 8;  // magic + version + revision + checksum
  w.u64();                // seed
  w.str();                // generator
  w.str();                // numpy version
  w.str();                // op
  w.str();                // row
  w.u32();                // row dtype
  w.u32();                // reduction class
  m.n_inputs = w.u32();
  m.n_outputs = w.u32();
  const std::size_t blocks = m.n_inputs + m.n_outputs;
  for (std::size_t i = 0; i < blocks; ++i) {
    w.str();  // name
    if (i == 0) {
      m.kind_pos = w.pos;
      w.u32();
      m.dtype_pos = w.pos;
      w.u32();
      m.rank_pos = w.pos;
      const std::uint32_t rank = w.u32();
      m.sizes_pos = w.pos;
      w.pos += 8 * rank;
      m.strides_pos = w.pos;
      w.pos += 8 * rank;
      m.byte_len_pos = w.pos;
      m.byte_len = w.u64();
      m.offset_pos = w.pos;
      m.payload_offset = w.u64();
    } else {
      w.u32();  // kind
      w.u32();  // dtype
      const std::uint32_t rank = w.u32();
      w.pos += 8 * rank * 2 + 16;  // sizes+strides, then byte_len + offset
    }
  }
  return m;
}

void recompute_checksum(Mutated& m) {
  // Same construction as the generator: the entire header with the checksum
  // field zeroed, then declared payload ranges in block order.
  std::uint64_t h = 14695981039346656037ULL;
  h = fnv1a64(m.bytes.data(), m.checksum_pos, h);
  static const std::byte zeros[8] = {};
  h = fnv1a64(zeros, 8, h);
  // Declared ranges: walk all blocks' (offset, byte_len) after mutation.
  Walker w{m.bytes};
  w.pos = 4 + 4 + 4 + 8 + 8;
  w.str();
  w.str();
  w.str();
  w.str();
  w.u32();
  w.u32();
  const std::uint64_t nin = w.u32();
  const std::uint64_t nout = w.u32();
  const std::size_t blocks = static_cast<std::size_t>(nin + nout);
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
  for (std::size_t i = 0; i < blocks; ++i) {
    w.str();
    w.u32();
    w.u32();
    const std::uint32_t rank = w.u32();
    w.pos += 8 * rank * 2;
    const std::uint64_t blen = w.u64();
    const std::uint64_t off = w.u64();
    ranges.emplace_back(off, blen);
  }
  const std::size_t header_end = w.pos;
  h = fnv1a64(m.bytes.data() + m.checksum_pos + 8,
              header_end - m.checksum_pos - 8, h);
  for (const auto& off_len : ranges) {
    h = fnv1a64(m.bytes.data() + off_len.first,
                static_cast<std::size_t>(off_len.second), h);
  }
  std::memcpy(m.bytes.data() + m.checksum_pos, &h, 8);
}

TEST(VectorReader, RejectsBadMagic) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  std::memcpy(m.bytes.data(), "XXXX", 4);
  EXPECT_THROW(VectorFile::parse("mul_small.frgv", m.bytes),
               std::runtime_error);
}

TEST(VectorReader, RejectsUnknownFormatVersion) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  const std::uint32_t two = 2;
  std::memcpy(m.bytes.data() + 4, &two, 4);
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("format_version"), std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, RejectsUnknownCriterionRevision) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  const std::uint32_t two = 2;
  std::memcpy(m.bytes.data() + 8, &two, 4);
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("criterion_revision"),
              std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, RejectsTruncatedFile) {
  auto bytes = file_bytes(kVectorsDir / "mul_small.frgv");
  bytes.resize(bytes.size() / 2);
  EXPECT_THROW(VectorFile::parse("mul_small.frgv", bytes), std::runtime_error);
}

TEST(VectorReader, RejectsChecksumMismatch) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  // Flip one payload byte (inside block 0's declared range).
  m.bytes[m.payload_offset] = static_cast<std::byte>(
      std::to_integer<int>(m.bytes[m.payload_offset]) ^ 0x01);
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("checksum mismatch"),
              std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, RejectsByteLenNumelInconsistency) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  const std::uint64_t bad = m.byte_len + 4;
  std::memcpy(m.bytes.data() + m.byte_len_pos, &bad, 8);
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("byte_len"), std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, RejectsPayloadOutsideFileBounds) {
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  const std::uint64_t far = m.bytes.size() + 1024;
  std::memcpy(m.bytes.data() + m.offset_pos, &far, 8);
  // No recompute here: the bounds check is step (2), strictly before the
  // checksum, and hashing the patched range would read out of bounds.
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("outside file bounds"),
              std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, RejectsStridedSpanExceedingByteLen) {
  // Exercising the overflow-safe division form: a valid byte_len with a
  // hostile stride. Requires a recomputed seal (checksum runs first).
  auto m = locate(file_bytes(kVectorsDir / "mul_small.frgv"));
  // A stride in elements that stays inside Dim but busts the span:
  // required = 1 + 3 * byte_len >> byte_len/elem_size.
  const std::uint64_t hostile = m.byte_len;
  std::memcpy(m.bytes.data() + m.strides_pos, &hostile, 8);
  recompute_checksum(m);
  try {
    VectorFile::parse("mul_small.frgv", m.bytes);
    FAIL() << "expected throw";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string(e.what()).find("strided span exceeds byte_len"),
              std::string::npos)
        << e.what();
  }
}

TEST(VectorReader, ValidFileRoundTripsAndViewsAreReadOnly) {
  VectorFile vf = VectorFile::load((kVectorsDir / "mul_small.frgv").string());
  EXPECT_EQ(vf.op_name(), "mul");
  EXPECT_EQ(vf.row().name, std::string("elementwise"));
  EXPECT_EQ(vf.generator(), std::string("forge-gen 1.0"));
  ASSERT_TRUE(vf.input_view(0).has_value());
  EXPECT_TRUE(vf.input_view(0)->is_read_only());
  EXPECT_FALSE(vf.reference(0).empty());
}

}  // namespace
}  // namespace forge::testing
