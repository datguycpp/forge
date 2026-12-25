#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <forge/formats/printable.hpp>
#include <forge/formats/safetensors.hpp>
#include <limits>
#include <numeric>
#include <stdexcept>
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

std::size_t check_header_length(std::uint64_t header_size,
                                std::size_t file_size,
                                const SafetensorsLimits& limits) {
  if (header_size > limits.max_header_bytes) {
    fail("header length " + std::to_string(header_size) + " exceeds the limit");
  }
  if (header_size > file_size - 8) fail("header length is beyond the file");
  return static_cast<std::size_t>(header_size);
}

void pread_exact(int fd, std::size_t offset, std::span<std::byte> out,
                 const std::string& what) {
  // macOS rejects counts above INT_MAX; keep every call well below it.
  constexpr std::size_t kChunk = std::size_t{1} << 30;
  std::size_t done = 0;
  while (done < out.size()) {
    const std::size_t count = std::min(kChunk, out.size() - done);
    const ssize_t got = ::pread(fd, out.data() + done, count,
                                static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      const int error = errno;
      fail(what + ": " + std::generic_category().message(error));
    }
    if (got == 0) fail(what + ": file is shorter than its header says");
    done += static_cast<std::size_t>(got);
  }
}

SafetensorsIndex parse_header(std::string_view header, std::size_t file_size,
                              const SafetensorsLimits& limits) {
  const std::size_t last = header.find_last_not_of(' ');
  if (header.empty() || header.front() != '{') {
    fail("header does not start with '{'");
  }
  if (header[last] != '}') fail("header may only be padded with spaces");

  JsonLimits json_limits;
  json_limits.max_bytes = limits.max_header_bytes;
  const JsonValue root = parse_json(header, json_limits);

  const std::size_t data_offset = 8 + header.size();
  const std::size_t data_size = file_size - data_offset;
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
    Entry e = read_entry(value, limits, data_size, info);
    e.tensor = index.tensors.size();
    info.offset = data_offset + static_cast<std::size_t>(e.begin);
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
  if (covered != data_size) fail("trailing bytes after the last tensor");

  // Names are unique: the JSON parser rejects duplicate keys.
  index.by_name.resize(index.tensors.size());
  std::iota(index.by_name.begin(), index.by_name.end(), std::size_t{0});
  std::sort(index.by_name.begin(), index.by_name.end(),
            [&index](std::size_t a, std::size_t b) {
              return index.tensors[a].name < index.tensors[b].name;
            });
  return index;
}

}  // namespace

std::size_t stored_dtype_size(StoredDType dtype) {
  return kDTypes[static_cast<std::size_t>(dtype)].size;
}

const char* stored_dtype_name(StoredDType dtype) {
  return kDTypes[static_cast<std::size_t>(dtype)].name;
}

std::size_t TensorInfo::byte_size() const {
  return static_cast<std::size_t>(forge::numel(shape)) *
         stored_dtype_size(dtype);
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
  std::uint64_t raw_header_size = 0;
  std::memcpy(&raw_header_size, file.data(), 8);  // little-endian host
  const std::size_t header_size =
      check_header_length(raw_header_size, file.size(), limits);

  // A private copy: the parser must not see memory that can change.
  const std::string header(reinterpret_cast<const char*>(file.data() + 8),
                           header_size);
  SafetensorsIndex index = parse_header(header, file.size(), limits);
  for (TensorInfo& t : index.tensors) {
    t.data = file.subspan(t.offset, t.byte_size());
  }
  return index;
}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path,
                                      const SafetensorsLimits& limits) {
  detail::RegularFile file(path);
  const std::string label =
      "'" + printable(path.string(), detail::kPathBytes) + "'";
  if (file.size() < 8) {
    fail(label + " is shorter than the 8-byte header length");
  }
  std::byte len_bytes[8];
  pread_exact(file.fd(), 0, len_bytes, label);
  std::uint64_t raw_header_size = 0;
  std::memcpy(&raw_header_size, len_bytes, 8);  // little-endian host
  const std::size_t header_size =
      check_header_length(raw_header_size, file.size(), limits);

  std::string header(header_size, '\0');
  pread_exact(file.fd(), 8,
              {reinterpret_cast<std::byte*>(header.data()), header.size()},
              label);
  SafetensorsFile result;
  result.index_ = parse_header(header, file.size(), limits);
  result.fd_ = file.release();  // ownership moves only after parsing succeeds
  return result;
}

void SafetensorsFile::read(const TensorInfo& tensor, std::size_t first,
                           std::span<std::byte> out) const {
  const std::size_t size = tensor.byte_size();
  if (first > size || out.size() > size - first) {
    throw std::invalid_argument("safetensors: read range outside tensor '" +
                                printable(tensor.name) + "'");
  }
  if (out.empty()) return;
  pread_exact(fd_, tensor.offset + first, out,
              "tensor '" + printable(tensor.name) + "'");
}

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)),
      index_(std::exchange(other.index_, {})) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    close();
    fd_ = std::exchange(other.fd_, -1);
    index_ = std::exchange(other.index_, {});
  }
  return *this;
}

SafetensorsFile::~SafetensorsFile() { close(); }

void SafetensorsFile::close() noexcept {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

}  // namespace forge::formats
