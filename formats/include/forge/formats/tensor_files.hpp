#pragma once

// The weights of a model directory: one Safetensors file, or several with an
// index (ADR 0018 §6). The files are untrusted (ADR 0011).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <forge/formats/safetensors.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace forge::formats {

struct ShardIndex {
  // Names of the shard files, ascending, without repeats.
  std::vector<std::string> shards;
  // Tensor name and index into `shards`, ascending by tensor name.
  std::vector<std::pair<std::string, std::size_t>> tensors;
  // metadata.total_size, the bytes of all tensors, when the file has it.
  std::optional<std::uint64_t> total_size;

  // nullptr when absent.
  const std::size_t* find(std::string_view tensor) const;
};

struct ShardLimits {
  // Qwen2.5-72B's index is 80 KB for 963 tensors in 37 shards.
  std::size_t max_index_bytes = 16u << 20;
  std::size_t max_shards = 1000;
  std::size_t max_tensors = 1'000'000;
};

// Parses model.safetensors.index.json:
//   {"metadata": {"total_size": N, ...}, "weight_map": {TENSOR: FILE, ...}}
// `metadata` may be missing, any other key is an error, and weight_map must
// name at least one tensor. A FILE is 1 .. 255 characters from
// [A-Za-z0-9._-], does not start with '.', and ends in ".safetensors": it
// cannot leave the directory. Two names that differ only in case are an error,
// since a file system may make them one file. Throws ParseError.
ShardIndex parse_shard_index(std::string_view json,
                             const ShardLimits& limits = {});

// Every tensor of a model directory. Move-only.
class TensorFiles {
 public:
  // Opens dir/model.safetensors, or, when that does not exist,
  // dir/model.safetensors.index.json and every shard it names. Both existing
  // is an error: nothing says which one is meant.
  //
  // For shards, all of these are errors (ParseError, naming the shard and the
  // tensor): a shard that is missing, is not a regular file, or fails
  // SafetensorsFile::open; a tensor that the index places in a shard that does
  // not hold it; a tensor in a shard that the index does not name, or places
  // elsewhere (so a tensor in two shards); two shard names that are the same
  // file; a total_size that is not the sum of all tensors' byte sizes. Other
  // files in the directory are ignored. Symbolic links are followed, as for a
  // single file: the Hugging Face cache is made of them.
  static TensorFiles open(const std::filesystem::path& dir,
                          const SafetensorsLimits& limits = {},
                          const ShardLimits& shard_limits = {});

  TensorFiles(TensorFiles&&) noexcept;
  TensorFiles& operator=(TensorFiles&&) noexcept;
  TensorFiles(const TensorFiles&) = delete;
  TensorFiles& operator=(const TensorFiles&) = delete;
  ~TensorFiles();

  // 1 for a single file.
  std::size_t file_count() const;
  // Every tensor of every file, ascending by name. Entries live as long as this
  // object, moves included.
  const std::vector<const TensorInfo*>& tensors() const;
  // nullptr when absent.
  const TensorInfo* find(std::string_view name) const;
  // SafetensorsFile::read for an entry of tensors(). Any other TensorInfo gives
  // std::invalid_argument.
  void read(const TensorInfo& tensor, std::size_t first,
            std::span<std::byte> out) const;

 private:
  struct Impl;
  explicit TensorFiles(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace forge::formats
