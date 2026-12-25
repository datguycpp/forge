#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <forge/formats/printable.hpp>
#include <forge/formats/tensor_files.hpp>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace forge::formats {
namespace {

constexpr std::string_view kSingleFileName = "model.safetensors";
constexpr std::string_view kIndexFileName = "model.safetensors.index.json";
constexpr std::string_view kShardSuffix = ".safetensors";
constexpr std::size_t kMaxShardNameLength = 255;

[[noreturn]] void fail(const std::string& why) {
  throw ParseError("tensor_files: " + why);
}

// Same integer rules as formats/src/safetensors.cpp: rejects "-0", fractions,
// exponents, negatives, and values outside int64_t.
std::uint64_t non_negative(const JsonValue& v, const std::string& what) {
  std::int64_t n = 0;
  try {
    n = v.as_int();
  } catch (const ParseError&) {
    fail(what + " is not an integer");
  }
  if (std::signbit(v.as_double())) fail(what + " is negative");
  return static_cast<std::uint64_t>(n);
}

bool is_valid_shard_name(std::string_view name) {
  if (name.empty() || name.size() > kMaxShardNameLength) return false;
  if (name.front() == '.') return false;
  if (!name.ends_with(kShardSuffix)) return false;
  for (const char ch : name) {
    const auto c = static_cast<unsigned char>(ch);
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                    (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  return out;
}

// Same semantics as file_exists in models/src/loader.cpp: an examination
// error is a ParseError, never "absent", and only the basename is shown.
bool file_exists(const std::filesystem::path& path) {
  std::error_code ec;
  const bool found = std::filesystem::exists(path, ec);
  if (ec) {
    fail("cannot examine '" + printable(path.filename().string()) +
         "': " + ec.message());
  }
  return found;
}

}  // namespace

const std::size_t* ShardIndex::find(std::string_view tensor) const {
  const auto it = std::lower_bound(
      tensors.begin(), tensors.end(), tensor,
      [](const std::pair<std::string, std::size_t>& entry,
         std::string_view name) { return entry.first < name; });
  if (it == tensors.end() || it->first != tensor) return nullptr;
  return &it->second;
}

ShardIndex parse_shard_index(std::string_view json, const ShardLimits& limits) {
  if (json.size() > limits.max_index_bytes) {
    fail("index size " + std::to_string(json.size()) +
         " bytes exceeds the limit of " +
         std::to_string(limits.max_index_bytes));
  }

  JsonLimits json_limits;
  json_limits.max_bytes = limits.max_index_bytes;
  const JsonValue root = parse_json(json, json_limits);

  if (root.kind() != JsonValue::Kind::Object) {
    fail("index is not a JSON object");
  }
  for (const auto& [key, value] : root.as_object()) {
    (void)value;
    if (key != "metadata" && key != "weight_map") {
      fail("unknown top-level key '" + printable(key) + "'");
    }
  }

  ShardIndex result;
  if (const JsonValue* metadata = root.find("metadata")) {
    if (metadata->kind() != JsonValue::Kind::Object) {
      fail("metadata is not an object");
    }
    if (const JsonValue* total_size = metadata->find("total_size")) {
      result.total_size = non_negative(*total_size, "metadata.total_size");
    }
  }

  const JsonValue* weight_map = root.find("weight_map");
  if (weight_map == nullptr) fail("missing required key 'weight_map'");
  if (weight_map->kind() != JsonValue::Kind::Object) {
    fail("weight_map is not an object");
  }
  const auto& entries = weight_map->as_object();
  if (entries.empty()) fail("weight_map must name at least one tensor");
  if (entries.size() > limits.max_tensors) {
    fail("weight_map has " + std::to_string(entries.size()) +
         " tensors, exceeding the limit of " +
         std::to_string(limits.max_tensors));
  }

  std::unordered_map<std::string, std::string> lower_to_shard;
  for (const auto& [tensor_name, val] : entries) {
    if (val.kind() != JsonValue::Kind::String) {
      fail("weight_map entry for tensor '" + printable(tensor_name) +
           "' is not a string");
    }
    const std::string& shard = val.as_string();
    if (!is_valid_shard_name(shard)) {
      fail("invalid shard name '" + printable(shard) + "' for tensor '" +
           printable(tensor_name) + "'");
    }
    std::string low = ascii_lower(shard);
    const auto it = lower_to_shard.find(low);
    if (it != lower_to_shard.end()) {
      if (it->second != shard) {
        fail("shard names '" + printable(it->second) + "' and '" +
             printable(shard) + "' differ only in case");
      }
      continue;
    }
    if (lower_to_shard.size() >= limits.max_shards) {
      fail("shard count exceeds the limit of " +
           std::to_string(limits.max_shards));
    }
    lower_to_shard.emplace(std::move(low), shard);
  }

  result.shards.reserve(lower_to_shard.size());
  for (const auto& [low, shard] : lower_to_shard) {
    (void)low;
    result.shards.push_back(shard);
  }
  std::sort(result.shards.begin(), result.shards.end());

  std::unordered_map<std::string_view, std::size_t> shard_ids;
  shard_ids.reserve(result.shards.size());
  for (std::size_t i = 0; i < result.shards.size(); ++i) {
    shard_ids.emplace(result.shards[i], i);
  }

  result.tensors.reserve(entries.size());
  for (const auto& [tensor_name, val] : entries) {
    result.tensors.emplace_back(tensor_name, shard_ids.at(val.as_string()));
  }
  std::sort(result.tensors.begin(), result.tensors.end(),
            [](const std::pair<std::string, std::size_t>& a,
               const std::pair<std::string, std::size_t>& b) {
              return a.first < b.first;
            });
  return result;
}

struct TensorFiles::Impl {
  std::vector<SafetensorsFile> shards;
  // Ascending by tensor name; entries remain stable across moves.
  std::vector<const TensorInfo*> tensors;
  // Sorted by pointer address for O(log n), allocation-free lookup in read().
  std::vector<std::pair<const TensorInfo*, std::size_t>> by_address;
};

TensorFiles::TensorFiles(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TensorFiles::TensorFiles(TensorFiles&&) noexcept = default;
TensorFiles& TensorFiles::operator=(TensorFiles&&) noexcept = default;
TensorFiles::~TensorFiles() = default;

TensorFiles TensorFiles::open(const std::filesystem::path& dir,
                              const SafetensorsLimits& limits,
                              const ShardLimits& shard_limits) {
  const std::filesystem::path single_path = dir / kSingleFileName;
  const std::filesystem::path index_path = dir / kIndexFileName;
  const bool has_single = file_exists(single_path);
  const bool has_index = file_exists(index_path);

  if (has_single && has_index) {
    fail("both 'model.safetensors' and 'model.safetensors.index.json' exist");
  }
  if (!has_single && !has_index) {
    fail("no model.safetensors or model.safetensors.index.json found");
  }

  auto impl = std::make_unique<Impl>();

  if (has_single) {
    impl->shards.push_back(SafetensorsFile::open(single_path, limits));
    const auto& file_tensors = impl->shards[0].tensors();
    impl->tensors.reserve(file_tensors.size());
    impl->by_address.reserve(file_tensors.size());
    for (const TensorInfo& t : file_tensors) {
      impl->tensors.push_back(&t);
      impl->by_address.emplace_back(&t, std::size_t{0});
    }
    std::sort(impl->tensors.begin(), impl->tensors.end(),
              [](const TensorInfo* a, const TensorInfo* b) {
                return a->name < b->name;
              });
    std::sort(impl->by_address.begin(), impl->by_address.end(),
              [](const std::pair<const TensorInfo*, std::size_t>& a,
                 const std::pair<const TensorInfo*, std::size_t>& b) {
                return std::less<const TensorInfo*>{}(a.first, b.first);
              });
    return TensorFiles(std::move(impl));
  }

  const std::string text =
      read_text_file(index_path, shard_limits.max_index_bytes);
  const ShardIndex index = parse_shard_index(text, shard_limits);

  impl->shards.reserve(index.shards.size());
  std::map<std::pair<dev_t, ino_t>, std::size_t> seen_files;
  for (std::size_t i = 0; i < index.shards.size(); ++i) {
    const std::string& shard_name = index.shards[i];
    const std::filesystem::path shard_path = dir / shard_name;
    SafetensorsFile file = [&] {
      try {
        return SafetensorsFile::open(shard_path, limits);
      } catch (const ParseError& e) {
        fail("shard '" + printable(shard_name) + "': " + e.what());
      }
    }();
    struct stat st{};
    if (::stat(shard_path.c_str(), &st) != 0) {
      const int error = errno;
      fail("shard '" + printable(shard_name) +
           "': cannot stat: " + std::generic_category().message(error));
    }
    const auto [it, inserted] =
        seen_files.emplace(std::pair{st.st_dev, st.st_ino}, i);
    if (!inserted) {
      fail("shards '" + printable(index.shards[it->second]) + "' and '" +
           printable(shard_name) + "' are the same file");
    }
    impl->shards.push_back(std::move(file));
  }

  // Every tensor stored in any shard must be listed in the index at that exact
  // shard; this also catches tensors duplicated across two shards.
  for (std::size_t i = 0; i < impl->shards.size(); ++i) {
    for (const TensorInfo& t : impl->shards[i].tensors()) {
      const std::size_t* expected = index.find(t.name);
      if (expected == nullptr) {
        fail("shard '" + printable(index.shards[i]) + "' contains tensor '" +
             printable(t.name) + "' not listed in index");
      }
      if (*expected != i) {
        fail("shard '" + printable(index.shards[i]) + "' contains tensor '" +
             printable(t.name) + "', expected in shard '" +
             printable(index.shards[*expected]) + "'");
      }
    }
  }

  std::uint64_t actual_total = 0;
  impl->tensors.reserve(index.tensors.size());
  impl->by_address.reserve(index.tensors.size());
  for (const auto& [name, shard_idx] : index.tensors) {
    const TensorInfo* info = impl->shards[shard_idx].find(name);
    if (info == nullptr) {
      fail("tensor '" + printable(name) + "' is missing from shard '" +
           printable(index.shards[shard_idx]) + "'");
    }
    const std::uint64_t bytes = info->byte_size();
    if (bytes > std::numeric_limits<std::uint64_t>::max() - actual_total) {
      fail("total tensor size overflows uint64");
    }
    actual_total += bytes;
    impl->tensors.push_back(info);
    impl->by_address.emplace_back(info, shard_idx);
  }

  if (index.total_size.has_value() && *index.total_size != actual_total) {
    fail("metadata.total_size is " + std::to_string(*index.total_size) +
         ", but tensors total " + std::to_string(actual_total) + " bytes");
  }

  std::sort(impl->by_address.begin(), impl->by_address.end(),
            [](const std::pair<const TensorInfo*, std::size_t>& a,
               const std::pair<const TensorInfo*, std::size_t>& b) {
              return std::less<const TensorInfo*>{}(a.first, b.first);
            });
  return TensorFiles(std::move(impl));
}

std::size_t TensorFiles::file_count() const {
  return impl_ ? impl_->shards.size() : 0;
}

const std::vector<const TensorInfo*>& TensorFiles::tensors() const {
  static const std::vector<const TensorInfo*> kEmpty;
  return impl_ ? impl_->tensors : kEmpty;
}

const TensorInfo* TensorFiles::find(std::string_view name) const {
  if (!impl_) return nullptr;
  const auto it = std::lower_bound(
      impl_->tensors.begin(), impl_->tensors.end(), name,
      [](const TensorInfo* t, std::string_view n) { return t->name < n; });
  if (it == impl_->tensors.end() || (*it)->name != name) return nullptr;
  return *it;
}

void TensorFiles::read(const TensorInfo& tensor, std::size_t first,
                       std::span<std::byte> out) const {
  if (!impl_) {
    throw std::invalid_argument(
        "tensor_files: TensorInfo does not belong to this object");
  }
  const TensorInfo* ptr = &tensor;
  const auto it = std::lower_bound(
      impl_->by_address.begin(), impl_->by_address.end(), ptr,
      [](const std::pair<const TensorInfo*, std::size_t>& entry,
         const TensorInfo* target) {
        return std::less<const TensorInfo*>{}(entry.first, target);
      });
  if (it == impl_->by_address.end() || it->first != ptr) {
    throw std::invalid_argument("tensor_files: TensorInfo '" +
                                printable(tensor.name) +
                                "' does not belong to this object");
  }
  impl_->shards[it->second].read(tensor, first, out);
}

}  // namespace forge::formats
