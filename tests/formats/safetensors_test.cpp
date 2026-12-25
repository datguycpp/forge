#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <forge/formats/safetensors.hpp>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "mutate.hpp"

namespace {

namespace fs = std::filesystem;
using forge::Dim;
using forge::formats::parse_safetensors;
using forge::formats::ParseError;
using forge::formats::SafetensorsFile;
using forge::formats::SafetensorsIndex;
using forge::formats::SafetensorsLimits;
using forge::formats::StoredDType;

// An exact-size heap block, so the address sanitizer sees any over-read.
using Bytes = std::vector<std::byte>;

Bytes make_file(std::uint64_t header_len, const std::string& header,
                std::size_t data_len) {
  Bytes out(8 + header.size() + data_len);
  std::memcpy(out.data(), &header_len, 8);
  std::memcpy(out.data() + 8, header.data(), header.size());
  for (std::size_t i = 0; i < data_len; ++i) {
    out[8 + header.size() + i] = static_cast<std::byte>(i);
  }
  return out;
}

Bytes make_file(const std::string& header, std::size_t data_len) {
  return make_file(header.size(), header, data_len);
}

std::string entry(const std::string& name, const std::string& dtype,
                  const std::string& shape, const std::string& offsets) {
  return "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":" + shape +
         ",\"data_offsets\":" + offsets + "}";
}

std::string one(const std::string& dtype, const std::string& shape,
                const std::string& offsets) {
  return "{" + entry("t", dtype, shape, offsets) + "}";
}

// Declared out of offset order, with metadata, an empty tensor, a scalar, an
// unaligned F32 payload and space padding.
const std::string kGood = "{\"__metadata__\":{\"format\":\"pt\"}," +
                          entry("b", "F32", "[2,1]", "[7,15]") + "," +
                          entry("a", "BF16", "[3]", "[0,6]") + "," +
                          entry("scalar", "I8", "[]", "[6,7]") + "," +
                          entry("empty", "F32", "[0,4]", "[15,15]") + "}    ";

TEST(Safetensors, ReadsAValidFile) {
  const Bytes file = make_file(kGood, 15);
  const SafetensorsIndex index = parse_safetensors(file);
  ASSERT_EQ(index.tensors.size(), 4u);
  EXPECT_EQ(index.tensors[0].name, "b");  // header order
  ASSERT_EQ(index.metadata.size(), 1u);
  EXPECT_EQ(index.metadata[0].first, "format");
  EXPECT_EQ(index.metadata[0].second, "pt");

  const std::byte* data = file.data() + 8 + kGood.size();
  const auto* a = index.find("a");
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->dtype, StoredDType::BF16);
  EXPECT_EQ(a->shape, std::vector<Dim>({3}));
  EXPECT_EQ(a->data.data(), data);
  EXPECT_EQ(a->data.size(), 6u);
  const auto* b = index.find("b");
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(b->dtype, StoredDType::F32);
  EXPECT_EQ(b->shape, std::vector<Dim>({2, 1}));
  EXPECT_EQ(b->data.data(), data + 7);
  EXPECT_EQ(b->data.size(), 8u);
  EXPECT_TRUE(index.find("scalar")->shape.empty());
  EXPECT_EQ(index.find("scalar")->data.size(), 1u);
  EXPECT_EQ(index.find("empty")->shape, std::vector<Dim>({0, 4}));
  EXPECT_EQ(index.find("empty")->data.size(), 0u);
  EXPECT_EQ(index.find("c"), nullptr);
  EXPECT_EQ(index.find("__metadata__"), nullptr);
}

TEST(Safetensors, AcceptsNoTensors) {
  EXPECT_TRUE(parse_safetensors(make_file("{}", 0)).tensors.empty());
  EXPECT_THROW(parse_safetensors(make_file("{}", 1)), ParseError);
}

TEST(Safetensors, KnowsEveryListedDType) {
  const std::pair<const char*, std::size_t> types[] = {
      {"BOOL", 1}, {"U8", 1},  {"I8", 1},  {"U16", 2}, {"I16", 2},
      {"U32", 4},  {"I32", 4}, {"U64", 8}, {"I64", 8}, {"F16", 2},
      {"BF16", 2}, {"F32", 4}, {"F64", 8}};
  for (const auto& [name, size] : types) {
    const std::string header =
        one(name, "[2]", "[0," + std::to_string(2 * size) + "]");
    const Bytes file = make_file(header, 2 * size);
    const SafetensorsIndex index = parse_safetensors(file);
    EXPECT_STREQ(stored_dtype_name(index.tensors[0].dtype), name);
    EXPECT_EQ(stored_dtype_size(index.tensors[0].dtype), size);
  }
}

struct Bad {
  const char* name;
  std::string header;
  std::size_t data;
  const char* message;  // must appear in the error
};

void expect_error(const Bytes& file, const char* name, const char* message,
                  const SafetensorsLimits& limits = {}) {
  try {
    parse_safetensors(file, limits);
    ADD_FAILURE() << name << ": accepted";
  } catch (const ParseError& e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos)
        << name << ": " << e.what();
  }
}

TEST(Safetensors, RejectsBadHeaders) {
  const std::string ok = one("F32", "[1]", "[0,4]");
  const std::vector<Bad> cases = {
      {"not_brace_first", " " + ok, 4, "start with '{'"},
      {"array", "[]", 0, "start with '{'"},
      {"newline_padding", ok + "\n", 4, "padded with spaces"},
      {"nul_padding", ok + std::string("\0", 1), 4, "padded with spaces"},
      {"spaces_only", "    ", 0, "start with '{'"},
      {"invalid_json", "{\"a\":}", 0, "JSON"},
      {"duplicate_name",
       "{" + entry("t", "F32", "[1]", "[0,4]") + "," +
           entry("t", "F32", "[1]", "[4,8]") + "}",
       8, "duplicate key"},
      {"metadata_not_object", "{\"__metadata__\":[]}", 0, "not an object"},
      {"metadata_null", "{\"__metadata__\":null}", 0, "not an object"},
      {"metadata_number", "{\"__metadata__\":{\"a\":1}}", 0, "not a string"},
      {"entry_not_object", "{\"t\":1}", 0, "not an object"},
      {"missing_dtype", "{\"t\":{\"shape\":[],\"data_offsets\":[0,0]}}", 0,
       "needs exactly"},
      {"extra_field",
       "{\"t\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0],"
       "\"x\":1}}",
       0, "needs exactly"},
      {"dtype_number",
       "{\"t\":{\"dtype\":1,\"shape\":[],"
       "\"data_offsets\":[0,0]}}",
       0, "not a string"},
      {"unknown_dtype", one("F8_E4M3", "[1]", "[0,1]"), 1, "unknown dtype"},
      {"lowercase_dtype", one("f32", "[1]", "[0,4]"), 4, "unknown dtype"},
      {"shape_object", one("F32", "{}", "[0,4]"), 4, "not an array"},
      {"rank_9", one("F32", "[1,1,1,1,1,1,1,1,1]", "[0,4]"), 4,
       "rank too high"},
      {"negative_dim", one("F32", "[-1]", "[0,4]"), 4, "negative"},
      {"fraction_dim", one("F32", "[1.0]", "[0,4]"), 4, "not an integer"},
      {"minus_zero_dim", one("F32", "[-0]", "[0,0]"), 0, "negative"},
      {"minus_zero_begin", one("F32", "[1]", "[-0,4]"), 4, "negative"},
      {"minus_zero_end", one("F32", "[0]", "[0,-0]"), 0, "negative"},
      {"huge_dim", one("F32", "[18446744073709551616]", "[0,4]"), 4,
       "not an integer"},
      // 2^32 * 2^32 wraps to 0, which would match [0,0].
      {"product_wraps_to_zero", one("U8", "[4294967296,4294967296]", "[0,0]"),
       0, "overflows"},
      // 2^62 F32 elements are 2^64 bytes: wraps to 0.
      {"bytes_wrap_to_zero", one("F32", "[4611686018427387904]", "[0,0]"), 0,
       "overflows"},
      // (2^62 + 1) * 4 wraps to 4.
      {"bytes_wrap_to_four", one("F32", "[4611686018427387905]", "[0,4]"), 4,
       "overflows"},
      {"overflow_beside_zero", one("F32", "[0,4611686018427387904,4]", "[0,0]"),
       0, "overflows"},
      {"offsets_not_pair", one("F32", "[1]", "[0,4,4]"), 4, "not a pair"},
      {"offsets_object", one("F32", "[1]", "{}"), 4, "not a pair"},
      {"negative_begin", one("F32", "[1]", "[-4,0]"), 4, "negative"},
      {"fraction_offset", one("F32", "[1]", "[0,4.5]"), 4, "not an integer"},
      {"huge_offset", one("F32", "[1]", "[0,1e400]"), 4, "not an integer"},
      {"begin_after_end", one("F32", "[1]", "[4,0]"), 4, "after end"},
      {"end_outside", one("F32", "[2]", "[0,8]"), 7, "outside the file"},
      {"begin_and_end_outside", one("F32", "[1]", "[100,104]"), 4,
       "outside the file"},
      {"size_too_small", one("F32", "[2]", "[0,4]"), 4, "does not match"},
      {"size_too_large", one("F32", "[1]", "[0,8]"), 8, "does not match"},
      {"zero_dim_with_data", one("F32", "[0]", "[0,4]"), 4, "does not match"},
      {"overlap_same",
       "{" + entry("a", "F32", "[1]", "[0,4]") + "," +
           entry("b", "F32", "[1]", "[0,4]") + "}",
       4, "overlaps"},
      {"overlap_partial",
       "{" + entry("a", "F32", "[1]", "[0,4]") + "," +
           entry("b", "F32", "[1]", "[2,6]") + "}",
       6, "overlaps"},
      {"overlap_nested",
       "{" + entry("a", "U8", "[8]", "[0,8]") + "," +
           entry("b", "U8", "[2]", "[2,4]") + "}",
       8, "overlaps"},
      {"empty_inside_tensor",
       "{" + entry("a", "U8", "[8]", "[0,8]") + "," +
           entry("b", "U8", "[0]", "[4,4]") + "}",
       8, "overlaps"},
      {"hole_at_start", one("F32", "[1]", "[4,8]"), 8, "hole"},
      {"hole_between",
       "{" + entry("a", "F32", "[1]", "[0,4]") + "," +
           entry("b", "F32", "[1]", "[8,12]") + "}",
       12, "hole"},
      {"trailing_bytes", ok, 5, "trailing bytes"},
  };
  for (const Bad& c : cases) {
    expect_error(make_file(c.header, c.data), c.name, c.message);
  }
}

TEST(Safetensors, RejectsBadLengthsAndTruncation) {
  expect_error({}, "empty", "shorter than");
  expect_error(Bytes(7), "seven", "shorter than");
  expect_error(Bytes(8), "zero_header", "start with '{'");
  expect_error(make_file(3, "{}", 0), "beyond", "beyond the file");
  expect_error(make_file(~0ULL, "{}", 0), "all_ones", "exceeds the limit");
  expect_error(make_file(~0ULL - 6, "{}", 0), "wraps", "exceeds the limit");
  constexpr std::uint64_t kDefault = 4u << 20;
  expect_error(make_file(kDefault + 1, "{}", 0), "over", "exceeds the limit");
  expect_error(make_file(kDefault, "{}", 0), "at", "beyond the file");
  SafetensorsLimits wide;
  wide.max_header_bytes = kDefault + 1;
  expect_error(make_file(kDefault + 1, "{}", 0), "raised", "beyond the file",
               wide);
  SafetensorsLimits tight;
  tight.max_header_bytes = 1;
  expect_error(make_file("{}", 0), "limit", "exceeds the limit", tight);

  const Bytes good = make_file(kGood, 15);
  for (std::size_t n = 0; n < good.size(); ++n) {
    const Bytes cut(good.begin(), good.begin() + static_cast<long>(n));
    EXPECT_THROW(parse_safetensors(cut), ParseError) << n;
  }
}

class TempDir {
 public:
  TempDir()
      : path(fs::temp_directory_path() /
             ("forge_st_test_" + std::to_string(::getpid()))) {
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }
  fs::path write(const char* name, const Bytes& bytes) const {
    std::ofstream(path / name, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    return path / name;
  }
  const fs::path path;
};

TEST(SafetensorsFile, MapsAndMoves) {
  const TempDir dir;
  const fs::path path = dir.write("good", make_file(kGood, 15));
  SafetensorsFile file = SafetensorsFile::open(path);
  ASSERT_EQ(file.tensors().size(), 4u);
  const std::byte* a = file.find("a")->data.data();
  EXPECT_EQ(a[5], std::byte{5});

  SafetensorsFile moved = std::move(file);
  EXPECT_EQ(moved.find("a")->data.data(), a);
  EXPECT_EQ(moved.metadata().size(), 1u);
  EXPECT_TRUE(file.tensors().empty());  // NOLINT: moved-from is empty

  SafetensorsFile other = SafetensorsFile::open(
      dir.write("other", make_file(one("U8", "[1]", "[0,1]"), 1)));
  other = std::move(moved);
  EXPECT_EQ(other.find("a")->data.data(), a);
  EXPECT_EQ(other.find("a")->data[5], std::byte{5});
  static_assert(!std::is_copy_constructible_v<SafetensorsFile>);
  static_assert(!std::is_copy_assignable_v<SafetensorsFile>);
}

// msync fails with ENOMEM exactly when the page is not mapped.
bool is_mapped(const std::byte* p) {
  const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
  auto* start = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(p) /
                                        page * page);
  if (::msync(start, 1, MS_ASYNC) == 0) return true;
  EXPECT_EQ(errno, ENOMEM);
  return false;
}

TEST(SafetensorsFile, AssignmentAndDestructionUnmap) {
  const TempDir dir;
  const fs::path path = dir.write("good", make_file(kGood, 15));
  const std::byte* replaced = nullptr;
  const std::byte* kept = nullptr;
  {
    SafetensorsFile target = SafetensorsFile::open(path);
    SafetensorsFile source = SafetensorsFile::open(path);
    replaced = target.find("a")->data.data();
    kept = source.find("a")->data.data();
    ASSERT_TRUE(is_mapped(replaced));
    target = std::move(source);
    EXPECT_FALSE(is_mapped(replaced));  // checked before anything can reuse it
    EXPECT_TRUE(is_mapped(kept));
  }
  EXPECT_FALSE(is_mapped(kept));
}

TEST(SafetensorsFile, RejectsWhatIsNotAGoodFile) {
  const TempDir dir;
  EXPECT_THROW(SafetensorsFile::open(dir.path / "missing"), ParseError);
  EXPECT_THROW(SafetensorsFile::open(dir.path), ParseError);
  EXPECT_THROW(SafetensorsFile::open(dir.write("zero", {})), ParseError);
  EXPECT_THROW(SafetensorsFile::open(dir.write("short", Bytes(7))), ParseError);
  EXPECT_THROW(SafetensorsFile::open(dir.write("bad", make_file("{}", 3))),
               ParseError);
  EXPECT_THROW(SafetensorsFile::open("/dev/null"), ParseError);
  const fs::path fifo = dir.path / "fifo";
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  EXPECT_THROW(SafetensorsFile::open(fifo), ParseError);  // and does not block
}

// Whatever parses must lie inside the file and agree with its own shape.
void check_index(const SafetensorsIndex& index, const Bytes& file) {
  std::size_t total = 0;
  for (const auto& t : index.tensors) {
    ASSERT_GE(t.data.data(), file.data() + 8);
    ASSERT_LE(t.data.data() + t.data.size(), file.data() + file.size());
    std::size_t bytes = stored_dtype_size(t.dtype);
    for (const Dim d : t.shape) bytes *= static_cast<std::size_t>(d);
    ASSERT_EQ(t.data.size(), bytes);
    ASSERT_EQ(index.find(t.name), &t);
    total += bytes;
    unsigned sum = 0;  // touch every byte under the sanitizers
    for (const std::byte b : t.data) sum += static_cast<unsigned>(b);
    static volatile unsigned sink;
    sink = sum;
  }
  std::uint64_t header = 0;
  std::memcpy(&header, file.data(), 8);
  ASSERT_EQ(total, file.size() - 8 - header);
}

TEST(SafetensorsFuzz, MutationsParseInsideTheFileOrThrow) {
  struct Seed {
    std::string header;
    std::size_t data;
  };
  const std::vector<Seed> seeds = {
      {kGood, 15},
      {one("BF16", "[2,3]", "[0,12]"), 12},
      {"{" + entry("a", "U8", "[4]", "[0,4]") + "," +
           entry("b", "F64", "[1,1]", "[4,12]") + "}",
       12},
      {"{}", 0}};
  std::vector<std::string> headers;
  for (const Seed& s : seeds) headers.push_back(s.header);
  std::vector<std::string> files;
  for (const Seed& s : seeds) {
    const Bytes f = make_file(s.header, s.data);
    files.emplace_back(reinterpret_cast<const char*>(f.data()), f.size());
  }

  std::mt19937_64 rng(0x5AFE);
  const std::uint64_t iterations = forge::testing::fuzz_iterations(40000);
  std::uint64_t accepted = 0;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    Bytes file;
    if (i % 2 == 0) {
      // Mutated header with a matching or slightly wrong length field.
      const std::string header = forge::testing::mutate(headers, rng);
      std::uint64_t length = header.size();
      switch (rng() % 8) {
        case 0:
          length += rng() % 5;
          length -= 2;
          break;
        case 1:
          length = rng();
          break;
        default:
          break;
      }
      const std::size_t data = seeds[rng() % seeds.size()].data;
      file = make_file(length, header, data);
    } else {
      // Mutated whole file, length field included.
      const std::string bytes = forge::testing::mutate(files, rng);
      file.resize(bytes.size());
      if (!bytes.empty()) {
        std::memcpy(file.data(), bytes.data(), bytes.size());
      }
    }
    file.shrink_to_fit();
    try {
      const SafetensorsIndex index = parse_safetensors(file);
      ++accepted;
      check_index(index, file);
      if (HasFatalFailure()) FAIL() << "iteration " << i;
    } catch (const ParseError&) {
    }
  }
  EXPECT_GT(accepted, iterations / 1000);
  std::printf("safetensors fuzz: %llu iterations, %llu accepted\n",
              static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(accepted));
}

}  // namespace
