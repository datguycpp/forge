#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <forge/formats/tensor_files.hpp>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "mutate.hpp"

namespace {

namespace fs = std::filesystem;
using forge::Dim;
using forge::formats::parse_shard_index;
using forge::formats::ParseError;
using forge::formats::SafetensorsLimits;
using forge::formats::ShardIndex;
using forge::formats::ShardLimits;
using forge::formats::stored_dtype_name;
using forge::formats::StoredDType;
using forge::formats::TensorFiles;
using forge::formats::TensorInfo;

using Bytes = std::vector<std::byte>;

struct TensorSpec {
  std::string name;
  StoredDType dtype;
  std::vector<Dim> shape;
  Bytes bytes;
};

Bytes make_bytes(std::size_t n, std::uint8_t seed) {
  Bytes out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<std::byte>((seed + i * 37u) & 0xFFu);
  }
  return out;
}

Bytes build_safetensors(const std::vector<TensorSpec>& specs) {
  std::string header = "{";
  std::size_t offset = 0;
  Bytes payload;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i != 0) header += ",";
    const TensorSpec& s = specs[i];
    const std::size_t begin = offset;
    const std::size_t end = offset + s.bytes.size();
    offset = end;
    header += "\"" + s.name + "\":{\"dtype\":\"";
    header += stored_dtype_name(s.dtype);
    header += "\",\"shape\":[";
    for (std::size_t d = 0; d < s.shape.size(); ++d) {
      if (d != 0) header += ",";
      header += std::to_string(s.shape[d]);
    }
    header += "],\"data_offsets\":[";
    header += std::to_string(begin) + "," + std::to_string(end) + "]}";
    payload.insert(payload.end(), s.bytes.begin(), s.bytes.end());
  }
  header += "}";

  const std::uint64_t header_len = header.size();
  Bytes out(8 + header.size() + payload.size());
  std::memcpy(out.data(), &header_len, 8);
  std::memcpy(out.data() + 8, header.data(), header.size());
  if (!payload.empty()) {
    std::memcpy(out.data() + 8 + header.size(), payload.data(), payload.size());
  }
  return out;
}

int count_open_fds() {
  int count = 0;
  for (int fd = 0; fd <= 255; ++fd) {
    if (::fcntl(fd, F_GETFD) != -1) ++count;
  }
  return count;
}

class TempDir {
 public:
  TempDir()
      : path(fs::temp_directory_path() /
             ("forge_tf_test_" + std::to_string(::getpid()) + "_" +
              std::to_string(next_id_++))) {
    fs::create_directories(path);
  }
  ~TempDir() { fs::remove_all(path); }

  fs::path write_bytes(const std::string& name, const Bytes& bytes) const {
    const fs::path p = path / name;
    std::ofstream out(p, std::ios::binary);
    if (!bytes.empty()) {
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    return p;
  }

  fs::path write_text(const std::string& name, const std::string& text) const {
    const fs::path p = path / name;
    std::ofstream out(p, std::ios::binary);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return p;
  }

  fs::path write_shard(const std::string& name,
                       const std::vector<TensorSpec>& specs) const {
    return write_bytes(name, build_safetensors(specs));
  }

  const fs::path path;

 private:
  static inline std::atomic<std::uint64_t> next_id_{0};
};

std::string make_index_json(
    const std::vector<std::pair<std::string, std::string>>& weight_map,
    const std::string& metadata_json = "") {
  std::string out = "{";
  if (!metadata_json.empty()) out += "\"metadata\":" + metadata_json + ",";
  out += "\"weight_map\":{";
  for (std::size_t i = 0; i < weight_map.size(); ++i) {
    if (i != 0) out += ",";
    out += "\"" + weight_map[i].first + "\":\"" + weight_map[i].second + "\"";
  }
  out += "}}";
  return out;
}

std::vector<TensorSpec> sample_model() {
  return {
      {"e", StoredDType::F32, {2, 2}, make_bytes(16, 1)},
      {"a", StoredDType::BF16, {3}, make_bytes(6, 2)},
      {"c", StoredDType::I8, {}, make_bytes(1, 3)},
      {"d", StoredDType::F32, {0, 4}, {}},
      {"b", StoredDType::U8, {11}, make_bytes(11, 4)},
  };
}

std::size_t total_bytes(const std::vector<TensorSpec>& specs) {
  std::size_t sum = 0;
  for (const TensorSpec& s : specs) sum += s.bytes.size();
  return sum;
}

void write_sharded_model(const TempDir& dir,
                         const std::vector<TensorSpec>& specs,
                         const std::string& metadata = "") {
  // 5 tensors across 3 shards.
  const std::string s1 = "s1.safetensors";
  const std::string s2 = "s2.safetensors";
  const std::string s3 = "s3.safetensors";
  dir.write_shard(s1, {specs[0], specs[1]});
  dir.write_shard(s2, {specs[2]});
  dir.write_shard(s3, {specs[3], specs[4]});
  dir.write_text("model.safetensors.index.json",
                 make_index_json({{specs[0].name, s1},
                                  {specs[1].name, s1},
                                  {specs[2].name, s2},
                                  {specs[3].name, s3},
                                  {specs[4].name, s3}},
                                 metadata));
}

template <typename Fn>
void expect_parse_error_containing(
    Fn&& fn, const std::vector<std::string>& must_contain) {
  try {
    fn();
    ADD_FAILURE() << "expected ParseError";
  } catch (const ParseError& e) {
    const std::string msg = e.what();
    for (const std::string& needle : must_contain) {
      EXPECT_NE(msg.find(needle), std::string::npos)
          << "missing '" << needle << "' in error: " << msg;
    }
  }
}

TEST(TensorFiles, FiveTensorsInThreeShardsMatchSingleFile) {
  const std::vector<TensorSpec> specs = sample_model();
  const std::size_t total = total_bytes(specs);

  const TempDir single_dir;
  single_dir.write_shard("model.safetensors", specs);

  const TempDir sharded_dir;
  write_sharded_model(sharded_dir, specs,
                      "{\"total_size\":" + std::to_string(total) + "}");

  // Single-file open ignores shard limits.
  ShardLimits zero_limits;
  zero_limits.max_index_bytes = 0;
  zero_limits.max_shards = 0;
  zero_limits.max_tensors = 0;
  const TensorFiles single =
      TensorFiles::open(single_dir.path, {}, zero_limits);
  TensorFiles sharded = TensorFiles::open(sharded_dir.path);

  EXPECT_EQ(single.file_count(), 1u);
  EXPECT_EQ(sharded.file_count(), 3u);
  ASSERT_EQ(single.tensors().size(), 5u);
  ASSERT_EQ(sharded.tensors().size(), 5u);

  const std::vector<std::string> expected_order = {"a", "b", "c", "d", "e"};
  for (std::size_t i = 0; i < 5; ++i) {
    const TensorInfo& st = *single.tensors()[i];
    const TensorInfo& mt = *sharded.tensors()[i];
    EXPECT_EQ(st.name, expected_order[i]);
    EXPECT_EQ(mt.name, expected_order[i]);
    EXPECT_EQ(st.dtype, mt.dtype);
    EXPECT_EQ(st.shape, mt.shape);
    EXPECT_EQ(st.byte_size(), mt.byte_size());
    EXPECT_EQ(single.find(mt.name), &st);
    EXPECT_EQ(sharded.find(mt.name), &mt);

    Bytes sb(st.byte_size());
    Bytes mb(mt.byte_size());
    single.read(st, 0, sb);
    sharded.read(mt, 0, mb);
    EXPECT_EQ(sb, mb);
  }
  EXPECT_EQ(sharded.find("missing"), nullptr);

  // Piece-wise reads including zero-length and empty tensor.
  const TensorInfo* b = sharded.find("b");
  const TensorInfo* d = sharded.find("d");
  ASSERT_NE(b, nullptr);
  ASSERT_NE(d, nullptr);
  Bytes part(4);
  sharded.read(*b, 3, part);
  for (std::size_t i = 0; i < part.size(); ++i) {
    EXPECT_EQ(part[i], specs[4].bytes[3 + i]);
  }
  Bytes last(1);
  sharded.read(*b, 10, last);
  EXPECT_EQ(last[0], specs[4].bytes[10]);
  sharded.read(*b, 0, {});
  sharded.read(*b, 5, {});
  sharded.read(*b, 11, {});
  sharded.read(*d, 0, {});

  // Concurrent reads from 4 threads across all shards.
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < 100; ++i) {
        const TensorSpec& spec = specs[(t + i) % specs.size()];
        const TensorInfo* info = sharded.find(spec.name);
        if (info == nullptr || info->byte_size() != spec.bytes.size()) {
          ok = false;
          return;
        }
        Bytes buf(spec.bytes.size());
        sharded.read(*info, 0, buf);
        if (buf != spec.bytes) ok = false;
      }
    });
  }
  for (std::thread& th : threads) th.join();
  EXPECT_TRUE(ok);

  // Entries remain valid after move construction, move assignment, self-move.
  const TensorInfo* e_ptr = sharded.find("e");
  ASSERT_NE(e_ptr, nullptr);
  TensorFiles moved = std::move(sharded);
  EXPECT_EQ(moved.find("e"), e_ptr);
  EXPECT_EQ(moved.file_count(), 3u);
  Bytes e_buf(e_ptr->byte_size());
  moved.read(*e_ptr, 0, e_buf);
  EXPECT_EQ(e_buf, specs[0].bytes);

  TensorFiles other = TensorFiles::open(single_dir.path);
  other = std::move(moved);
  EXPECT_EQ(other.find("e"), e_ptr);
  EXPECT_EQ(other.file_count(), 3u);
  other.read(*e_ptr, 0, e_buf);
  EXPECT_EQ(e_buf, specs[0].bytes);

  TensorFiles& self = other;
  other = std::move(self);
  EXPECT_EQ(other.find("e"), e_ptr);
  other.read(*e_ptr, 0, e_buf);
  EXPECT_EQ(e_buf, specs[0].bytes);

  static_assert(!std::is_copy_constructible_v<TensorFiles>);
  static_assert(!std::is_copy_assignable_v<TensorFiles>);
}

TEST(TensorFiles, RejectsShardAndDirectoryErrors) {
  const std::vector<TensorSpec> specs = sample_model();

  // Missing shard.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    dir.write_text("model.safetensors.index.json",
                   make_index_json({{"e", "s1.safetensors"},
                                    {"a", "missing.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"missing.safetensors"});
  }

  // Shard is a directory.
  {
    const TempDir dir;
    fs::create_directory(dir.path / "dir_shard.safetensors");
    dir.write_text("model.safetensors.index.json",
                   make_index_json({{"e", "dir_shard.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"dir_shard.safetensors"});
  }

  // Truncated shard.
  {
    const TempDir dir;
    Bytes raw = build_safetensors({specs[0]});
    raw.resize(raw.size() - 3);
    dir.write_bytes("trunc.safetensors", raw);
    dir.write_text("model.safetensors.index.json",
                   make_index_json({{"e", "trunc.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"trunc.safetensors"});
  }

  // Shard with a bad header.
  {
    const TempDir dir;
    dir.write_text("bad_hdr.safetensors", "not a valid safetensors file");
    dir.write_text("model.safetensors.index.json",
                   make_index_json({{"e", "bad_hdr.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"bad_hdr.safetensors"});
  }

  // Tensor placed in the wrong shard.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    dir.write_shard("s2.safetensors", {specs[1]});
    dir.write_text(
        "model.safetensors.index.json",
        make_index_json({{"e", "s2.safetensors"}, {"a", "s1.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s1.safetensors", "e"});
  }

  // Tensor in index but in no shard.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    dir.write_text("model.safetensors.index.json",
                   make_index_json(
                       {{"e", "s1.safetensors"}, {"ghost", "s1.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s1.safetensors", "ghost"});
  }

  // Tensor in a shard but not in the index.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0], specs[1]});
    dir.write_text("model.safetensors.index.json",
                   make_index_json({{"e", "s1.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s1.safetensors", "a"});
  }

  // Tensor in two shards (both shards are named in the index).
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    dir.write_shard("s2.safetensors", {specs[0], specs[1]});
    dir.write_text(
        "model.safetensors.index.json",
        make_index_json({{"e", "s1.safetensors"}, {"a", "s2.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s2.safetensors", "e"});
  }

  // Hard link: two names for one file.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    fs::create_hard_link(dir.path / "s1.safetensors",
                         dir.path / "s2.safetensors");
    dir.write_text(
        "model.safetensors.index.json",
        make_index_json({{"e", "s1.safetensors"}, {"a", "s2.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s1.safetensors", "s2.safetensors"});
  }

  // Symbolic link: two names for one file.
  {
    const TempDir dir;
    dir.write_shard("s1.safetensors", {specs[0]});
    fs::create_symlink(dir.path / "s1.safetensors",
                       dir.path / "s2.safetensors");
    dir.write_text(
        "model.safetensors.index.json",
        make_index_json({{"e", "s1.safetensors"}, {"a", "s2.safetensors"}}));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"s1.safetensors", "s2.safetensors"});
  }

  // total_size too small / too large.
  {
    const TempDir dir;
    const std::size_t total = total_bytes(specs);
    write_sharded_model(dir, specs,
                        "{\"total_size\":" + std::to_string(total - 1) + "}");
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"total_size"});
    dir.write_text(
        "model.safetensors.index.json",
        make_index_json({{"e", "s1.safetensors"},
                         {"a", "s1.safetensors"},
                         {"c", "s2.safetensors"},
                         {"d", "s3.safetensors"},
                         {"b", "s3.safetensors"}},
                        "{\"total_size\":" + std::to_string(total + 1) + "}"));
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"total_size"});
  }

  // total_size absent (no metadata, empty metadata, other metadata keys) is ok.
  {
    const TempDir dir;
    write_sharded_model(dir, specs, "");
    EXPECT_EQ(TensorFiles::open(dir.path).file_count(), 3u);
    write_sharded_model(dir, specs, "{}");
    EXPECT_EQ(TensorFiles::open(dir.path).file_count(), 3u);
    write_sharded_model(dir, specs, "{\"format\":\"pt\",\"n\":1}");
    EXPECT_EQ(TensorFiles::open(dir.path).file_count(), 3u);
  }

  // Both model.safetensors and index present.
  {
    const TempDir dir;
    dir.write_shard("model.safetensors", specs);
    write_sharded_model(dir, specs);
    expect_parse_error_containing(
        [&] { TensorFiles::open(dir.path); },
        {"model.safetensors", "model.safetensors.index.json"});
  }

  // Neither present.
  {
    const TempDir dir;
    expect_parse_error_containing([&] { TensorFiles::open(dir.path); },
                                  {"no model.safetensors"});
  }

  // Extra unrelated .safetensors file is ignored.
  {
    const TempDir dir;
    write_sharded_model(dir, specs);
    dir.write_text("unrelated.safetensors", "garbage");
    EXPECT_EQ(TensorFiles::open(dir.path).tensors().size(), 5u);

    const TempDir single_dir;
    single_dir.write_shard("model.safetensors", specs);
    single_dir.write_text("unrelated.safetensors", "garbage");
    EXPECT_EQ(TensorFiles::open(single_dir.path).tensors().size(), 5u);
  }
}

TEST(ShardIndex, ValidatesNames) {
  const std::vector<std::string> bad_names = {
      "../x.safetensors",
      "a/b.safetensors",
      "/x.safetensors",
      "",
      ".",
      "..",
      ".hidden.safetensors",
      "a\\u0000b.safetensors",
      "a\\nb.safetensors",
      "a\\\\b.safetensors",
      "café.safetensors",
      std::string(256 - 12, 'a') + ".safetensors",
      "no_ending",
      "x.safetensors.exe",
  };
  for (const std::string& name : bad_names) {
    const std::string json = "{\"weight_map\":{\"t\":\"" + name + "\"}}";
    EXPECT_THROW(parse_shard_index(json), ParseError) << name;
  }

  // 255 characters is accepted.
  const std::string exact_255 = std::string(255 - 12, 'a') + ".safetensors";
  ASSERT_EQ(exact_255.size(), 255u);
  const ShardIndex ok =
      parse_shard_index("{\"weight_map\":{\"t\":\"" + exact_255 + "\"}}");
  EXPECT_EQ(ok.shards.size(), 1u);
  EXPECT_EQ(ok.shards[0], exact_255);

  // Two names differing only in case are rejected.
  const std::string case_dup =
      make_index_json({{"a", "Shard.safetensors"}, {"b", "shard.safetensors"}});
  EXPECT_THROW(parse_shard_index(case_dup), ParseError);
}

TEST(ShardIndex, ValidatesGrammarTotalSizeAndLimits) {
  const std::vector<std::string> bad_json = {
      "[]",
      "\"hello\"",
      "123",
      "{}",
      "{\"metadata\":{}}",
      "{\"weight_map\":{}}",
      "{\"weight_map\":[]}",
      "{\"metadata\":[],\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":null,\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"extra\":1,\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"weight_map\":{\"a\":123}}",
      "{\"weight_map\":{\"a\":null}}",
      "{\"weight_map\":{\"a\":\"s.safetensors\",\"a\":\"s.safetensors\"}}",
      "{\"weight_map\":{\"a\":\"s.safetensors\"}} trailing",
      // total_size invalid values
      "{\"metadata\":{\"total_size\":-1},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":-0},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":123.0},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":1.5},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":1e3},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":9223372036854775808},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":18446744073709551616},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
      "{\"metadata\":{\"total_size\":\"10\"},"
      "\"weight_map\":{\"a\":\"s.safetensors\"}}",
  };
  for (const std::string& json : bad_json) {
    EXPECT_THROW(parse_shard_index(json), ParseError) << json;
  }

  // ShardLimits exactly met and exceeded by 1.
  const std::string index =
      make_index_json({{"b", "s2.safetensors"}, {"a", "s1.safetensors"}},
                      "{\"total_size\":10}");
  {
    ShardLimits lim;
    lim.max_index_bytes = index.size();
    EXPECT_NO_THROW(parse_shard_index(index, lim));
    lim.max_index_bytes = index.size() - 1;
    EXPECT_THROW(parse_shard_index(index, lim), ParseError);
  }
  {
    ShardLimits lim;
    lim.max_shards = 2;
    EXPECT_NO_THROW(parse_shard_index(index, lim));
    lim.max_shards = 1;
    EXPECT_THROW(parse_shard_index(index, lim), ParseError);
  }
  {
    ShardLimits lim;
    lim.max_tensors = 2;
    EXPECT_NO_THROW(parse_shard_index(index, lim));
    lim.max_tensors = 1;
    EXPECT_THROW(parse_shard_index(index, lim), ParseError);
  }

  // Ascending order and find().
  const ShardIndex parsed = parse_shard_index(index);
  ASSERT_EQ(parsed.shards,
            (std::vector<std::string>{"s1.safetensors", "s2.safetensors"}));
  ASSERT_EQ(parsed.tensors.size(), 2u);
  EXPECT_EQ(parsed.tensors[0].first, "a");
  EXPECT_EQ(parsed.tensors[1].first, "b");
  ASSERT_NE(parsed.find("a"), nullptr);
  EXPECT_EQ(*parsed.find("a"), 0u);
  ASSERT_NE(parsed.find("b"), nullptr);
  EXPECT_EQ(*parsed.find("b"), 1u);
  EXPECT_EQ(parsed.find("c"), nullptr);
  EXPECT_EQ(parsed.total_size, std::optional<std::uint64_t>{10});
}

TEST(TensorFiles, ReadErrorsAndTruncationAfterOpen) {
  const std::vector<TensorSpec> specs = sample_model();
  const TempDir dir1;
  write_sharded_model(dir1, specs);
  const TempDir dir2;
  write_sharded_model(dir2, specs);

  const TensorFiles files1 = TensorFiles::open(dir1.path);
  const TensorFiles files2 = TensorFiles::open(dir2.path);

  const TensorInfo* a1 = files1.find("a");
  const TensorInfo* a2 = files2.find("a");
  ASSERT_NE(a1, nullptr);
  ASSERT_NE(a2, nullptr);
  Bytes buf(a1->byte_size());

  // Foreign entry from another object with the same name.
  EXPECT_THROW(files1.read(*a2, 0, buf), std::invalid_argument);
  // Copy of a valid entry is also foreign (different address).
  TensorInfo copy = *a1;
  EXPECT_THROW(files1.read(copy, 0, buf), std::invalid_argument);

  // Range past end / overflowing.
  const std::size_t max_size = std::numeric_limits<std::size_t>::max();
  Bytes one(1);
  EXPECT_THROW(files1.read(*a1, a1->byte_size(), one), std::invalid_argument);
  EXPECT_THROW(files1.read(*a1, a1->byte_size() + 1, {}),
               std::invalid_argument);
  EXPECT_THROW(files1.read(*a1, max_size, one), std::invalid_argument);
  EXPECT_THROW(files1.read(*a1, 1, {one.data(), max_size}),
               std::invalid_argument);

  // Shortening a shard after open gives ParseError on read.
  ASSERT_EQ(::truncate((dir1.path / "s1.safetensors").c_str(), 1), 0);
  EXPECT_THROW(files1.read(*a1, 0, buf), ParseError);
}

TEST(TensorFiles, DoesNotLeakDescriptors) {
  const std::vector<TensorSpec> specs = sample_model();
  const TempDir dir;
  dir.write_shard("s1.safetensors", {specs[0], specs[1]});
  dir.write_shard("s2.safetensors", {specs[2]});
  dir.write_shard("s3.safetensors", {specs[3], specs[4]});

  const int base_fds = count_open_fds();

  // Failing open where shard 0 opens and shard 1 fails.
  dir.write_text("model.safetensors.index.json",
                 make_index_json({{"e", "s1.safetensors"},
                                  {"a", "s1.safetensors"},
                                  {"c", "missing.safetensors"}}));
  EXPECT_THROW(TensorFiles::open(dir.path), ParseError);
  EXPECT_EQ(count_open_fds(), base_fds);

  // Successful 3-shard open holds 3 descriptors and closes them on exit.
  dir.write_text("model.safetensors.index.json",
                 make_index_json({{"e", "s1.safetensors"},
                                  {"a", "s1.safetensors"},
                                  {"c", "s2.safetensors"},
                                  {"d", "s3.safetensors"},
                                  {"b", "s3.safetensors"}}));
  {
    const TensorFiles files = TensorFiles::open(dir.path);
    EXPECT_EQ(files.file_count(), 3u);
    EXPECT_EQ(count_open_fds(), base_fds + 3);
  }
  EXPECT_EQ(count_open_fds(), base_fds);
}

TEST(TensorFilesFuzz, IndexAndShardMutations) {
  const std::vector<TensorSpec> specs = {
      {"a", StoredDType::F32, {2}, make_bytes(8, 1)},
      {"b", StoredDType::U8, {3}, make_bytes(3, 2)},
  };
  const std::string valid_index =
      make_index_json({{"a", "s1.safetensors"}, {"b", "s2.safetensors"}},
                      "{\"total_size\":11}");
  const std::vector<std::string> index_seeds = {
      valid_index,
      make_index_json({{"a", "s1.safetensors"}, {"b", "s1.safetensors"}}),
      "{\"metadata\":{\"total_size\":0},"
      "\"weight_map\":{\"a\":\"s1.safetensors\"}}",
  };
  const Bytes s1_bytes = build_safetensors({specs[0]});
  const Bytes s2_bytes = build_safetensors({specs[1]});
  const std::vector<std::string> shard_seeds = {
      std::string(reinterpret_cast<const char*>(s1_bytes.data()),
                  s1_bytes.size()),
      std::string(reinterpret_cast<const char*>(s2_bytes.data()),
                  s2_bytes.size()),
  };

  std::mt19937_64 rng(0x5446);
  const std::uint64_t index_iters = forge::testing::fuzz_iterations(10000);
  for (std::uint64_t i = 0; i < index_iters; ++i) {
    const std::string mutated = forge::testing::mutate(index_seeds, rng);
    try {
      const ShardIndex idx = parse_shard_index(mutated);
      for (const auto& [name, shard_id] : idx.tensors) {
        ASSERT_LT(shard_id, idx.shards.size());
        ASSERT_NE(idx.find(name), nullptr);
        EXPECT_EQ(*idx.find(name), shard_id);
      }
    } catch (const ParseError&) {
    }
  }

  const TempDir dir;
  const std::uint64_t disk_iters = forge::testing::fuzz_iterations(1000);
  std::uint64_t accepted = 0;
  for (std::uint64_t i = 0; i < disk_iters; ++i) {
    if (i % 2 == 0) {
      dir.write_text("model.safetensors.index.json",
                     forge::testing::mutate(index_seeds, rng));
      dir.write_bytes("s1.safetensors", s1_bytes);
      dir.write_bytes("s2.safetensors", s2_bytes);
    } else {
      dir.write_text("model.safetensors.index.json", valid_index);
      const std::string m = forge::testing::mutate(shard_seeds, rng);
      Bytes raw(m.size());
      if (!m.empty()) std::memcpy(raw.data(), m.data(), m.size());
      dir.write_bytes("s1.safetensors", raw);
      dir.write_bytes("s2.safetensors", s2_bytes);
    }
    try {
      const TensorFiles files = TensorFiles::open(dir.path);
      ++accepted;
      for (const TensorInfo* t : files.tensors()) {
        ASSERT_NE(t, nullptr);
        EXPECT_EQ(files.find(t->name), t);
        Bytes out(t->byte_size());
        files.read(*t, 0, out);
      }
    } catch (const ParseError&) {
    }
  }
  EXPECT_GT(accepted, 0u);
  std::printf("tensor_files fuzz: %llu index, %llu disk, %llu accepted\n",
              static_cast<unsigned long long>(index_iters),
              static_cast<unsigned long long>(disk_iters),
              static_cast<unsigned long long>(accepted));
}

}  // namespace
