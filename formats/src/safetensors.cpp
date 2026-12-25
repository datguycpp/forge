#include <sys/mman.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <forge/formats/printable.hpp>
#include <forge/formats/safetensors.hpp>
#include <limits>
#include <numeric>
#include <system_error>
#include <utility>

#include "file.hpp"

namespace forge::formats {

static_assert(std::endian::native == std::endian::little,
              "safetensors data is little-endian; add byte swapping to port");

namespace {

struct DTypeRow {
  const char* name;
  std::size_t size;
};
// Indexed by StoredDType.
constexpr DTypeRow kDTypes[] = {
    {"BOOL", 1}, {"U8", 1},  {"I8", 1},  {"U16", 2}, {"I16", 2},
    {"U32", 4},  {"I32", 4}, {"U64", 8}, {"I64", 8}, {"F16", 2},
    {"BF16", 2}, {"F32", 4}, {"F64", 8}};

[[noreturn]] void fail(const std::string& why) {
  throw ParseError("safetensors: " + why);
}

struct Entry {
  std::size_t tensor;
  std::uint64_t begin;
  std::uint64_t end;
};

std::uint64_t non_negative(const JsonValue& v, const std::string& what) {
  std::int64_t n = 0;
  try {
    n = v.as_int();
  } catch (const ParseError&) {
    fail(what + " is not an integer");
  }
  // "-0" too: the reference implementation reads an unsigned integer.
  if (std::signbit(v.as_double())) fail(what + " is negative");
  return static_cast<std::uint64_t>(n);
}

// Fills `info` (all but the data span) and returns the offsets.
Entry read_entry(const JsonValue& v, const SafetensorsLimits& limits,
                 std::uint64_t data_size, TensorInfo& info) {
  const std::string where = "tensor '" + printable(info.name) + "': ";
  if (v.kind() != JsonValue::Kind::Object) fail(where + "not an object");
  const JsonValue* dtype = v.find("dtype");
  const JsonValue* shape = v.find("shape");
  const JsonValue* offsets = v.find("data_offsets");
  if (dtype == nullptr || shape == nullptr || offsets == nullptr ||
      v.as_object().size() != 3) {
    fail(where + "needs exactly dtype, shape and data_offsets");
  }

  if (dtype->kind() != JsonValue::Kind::String) {
    fail(where + "dtype is not a string");
  }
  const auto row = std::find_if(
      std::begin(kDTypes), std::end(kDTypes),
      [&](const DTypeRow& r) { return dtype->as_string() == r.name; });
  if (row == std::end(kDTypes)) {
    fail(where + "unknown dtype '" + printable(dtype->as_string()) + "'");
  }
  info.dtype = static_cast<StoredDType>(row - std::begin(kDTypes));

  if (shape->kind() != JsonValue::Kind::Array) {
    fail(where + "shape is not an array");
  }
  if (shape->as_array().size() > limits.max_rank) fail(where + "rank too high");
  // The product of the non-zero dims must fit, so that neither the byte size
  // nor any stride of the shape can overflow Dim.
  const std::uint64_t max_elements =
      static_cast<std::uint64_t>(std::numeric_limits<Dim>::max()) / row->size;
  std::uint64_t product = 1;
  bool empty = false;
  for (const JsonValue& d : shape->as_array()) {
    const std::uint64_t dim = non_negative(d, where + "shape entry");
    info.shape.push_back(static_cast<Dim>(dim));
    if (dim == 0) {
      empty = true;
      continue;
    }
    if (dim > max_elements / product) fail(where + "shape overflows");
    product *= dim;
  }
  const std::uint64_t bytes = empty ? 0 : product * row->size;

  if (offsets->kind() != JsonValue::Kind::Array ||
      offsets->as_array().size() != 2) {
    fail(where + "data_offsets is not a pair");
  }
  Entry e{0, 0, 0};
  e.begin = non_negative(offsets->as_array()[0], where + "begin offset");
  e.end = non_negative(offsets->as_array()[1], where + "end offset");
  if (e.begin > e.end) fail(where + "begin offset is after end offset");
  if (e.end > data_size) fail(where + "data is outside the file");
  if (e.end - e.begin != bytes) {
    fail(where + "size of data_offsets does not match shape and dtype");
  }
  return e;
}

}  // namespace

std::size_t stored_dtype_size(StoredDType dtype) {
  return kDTypes[static_cast<std::size_t>(dtype)].size;
}

const char* stored_dtype_name(StoredDType dtype) {
  return kDTypes[static_cast<std::size_t>(dtype)].name;
}

const TensorInfo* SafetensorsIndex::find(std::string_view name) const {
  const auto it = std::lower_bound(by_name.begin(), by_name.end(), name,
                                   [this](std::size_t i, std::string_view n) {
                                     return tensors[i].name < n;
                                   });
  if (it == by_name.end() || tensors[*it].name != name) return nullptr;
  return &tensors[*it];
}

SafetensorsIndex parse_safetensors(std::span<const std::byte> file,
                                   const SafetensorsLimits& limits) {
  if (file.size() < 8) fail("file is shorter than the 8-byte header length");
  std::uint64_t header_size = 0;
  std::memcpy(&header_size, file.data(), 8);  // little-endian host
  if (header_size > limits.max_header_bytes) {
    fail("header length " + std::to_string(header_size) + " exceeds the limit");
  }
  if (header_size > file.size() - 8) fail("header length is beyond the file");

  // A private copy: the parser must not see a mapping that can change.
  const std::string header(reinterpret_cast<const char*>(file.data() + 8),
                           static_cast<std::size_t>(header_size));
  const std::size_t last = header.find_last_not_of(' ');
  if (header.empty() || header.front() != '{') {
    fail("header does not start with '{'");
  }
  if (header[last] != '}') fail("header may only be padded with spaces");

  JsonLimits json_limits;
  json_limits.max_bytes = limits.max_header_bytes;
  const JsonValue root = parse_json(header, json_limits);

  const auto data = file.subspan(8 + static_cast<std::size_t>(header_size));
  SafetensorsIndex index;
  std::vector<Entry> entries;
  for (const auto& [name, value] : root.as_object()) {
    if (name == "__metadata__") {
      if (value.kind() != JsonValue::Kind::Object) {
        fail("__metadata__ is not an object");
      }
      for (const auto& [key, text] : value.as_object()) {
        if (text.kind() != JsonValue::Kind::String) {
          fail("__metadata__ value of '" + printable(key) +
               "' is not a string");
        }
        index.metadata.emplace_back(key, text.as_string());
      }
      continue;
    }
    TensorInfo info;
    info.name = name;
    Entry e = read_entry(value, limits, data.size(), info);
    e.tensor = index.tensors.size();
    info.data = data.subspan(static_cast<std::size_t>(e.begin),
                             static_cast<std::size_t>(e.end - e.begin));
    index.tensors.push_back(std::move(info));
    entries.push_back(e);
  }

  // The data section must be covered exactly once: no overlap, no hole.
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
    return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
  });
  std::uint64_t covered = 0;
  for (const Entry& e : entries) {
    if (e.begin < covered) {
      fail("tensor '" + printable(index.tensors[e.tensor].name) +
           "' overlaps another tensor");
    }
    if (e.begin > covered) {
      fail("hole in the data before tensor '" +
           printable(index.tensors[e.tensor].name) + "'");
    }
    covered = e.end;
  }
  if (covered != data.size()) fail("trailing bytes after the last tensor");

  // Names are unique: the JSON parser rejects duplicate keys.
  index.by_name.resize(index.tensors.size());
  std::iota(index.by_name.begin(), index.by_name.end(), std::size_t{0});
  std::sort(index.by_name.begin(), index.by_name.end(),
            [&index](std::size_t a, std::size_t b) {
              return index.tensors[a].name < index.tensors[b].name;
            });
  return index;
}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path,
                                      const SafetensorsLimits& limits) {
  const detail::RegularFile file(path);
  if (file.size() < 8) {
    fail("'" + printable(path.string(), detail::kPathBytes) +
         "' is shorter than the 8-byte header length");
  }
  SafetensorsFile result;
  void* map =
      ::mmap(nullptr, file.size(), PROT_READ, MAP_PRIVATE, file.fd(), 0);
  if (map == MAP_FAILED) {
    const int error = errno;
    fail("cannot map '" + printable(path.string(), detail::kPathBytes) +
         "': " + std::generic_category().message(error));
  }
  result.map_ = map;  // from here on the destructor unmaps
  result.map_size_ = file.size();
  result.index_ = parse_safetensors(
      {static_cast<const std::byte*>(map), file.size()}, limits);
  return result;
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : map_(std::exchange(other.map_, nullptr)),
      map_size_(std::exchange(other.map_size_, 0)),
      index_(std::exchange(other.index_, {})) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    unmap();
    map_ = std::exchange(other.map_, nullptr);
    map_size_ = std::exchange(other.map_size_, 0);
    index_ = std::exchange(other.index_, {});
  }
  return *this;
}

SafetensorsFile::~SafetensorsFile() { unmap(); }

void SafetensorsFile::unmap() noexcept {
  if (map_ != nullptr) ::munmap(map_, map_size_);
  map_ = nullptr;
}

}  // namespace forge::formats
