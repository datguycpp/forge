#pragma once

// Reader for the Safetensors format (ADR 0011). Files are untrusted: every
// size and offset is checked before a span into the file is handed out.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <forge/shape.hpp>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace forge::formats {

// Element types a file may declare. These are storage types, not compute
// types (forge::DType). Every other dtype string is rejected.
enum class StoredDType : std::uint8_t {
  BOOL,
  U8,
  I8,
  U16,
  I16,
  U32,
  I32,
  U64,
  I64,
  F16,
  BF16,
  F32,
  F64
};

std::size_t stored_dtype_size(StoredDType dtype);
const char* stored_dtype_name(StoredDType dtype);

struct SafetensorsLimits {
  // Far below the reference implementation's 100,000,000: parsing a header
  // costs tens of bytes of memory per byte. Qwen2.5-0.5B's header is 32 KB
  // for 290 tensors. Raise it for a file that needs more.
  std::size_t max_header_bytes = 4u << 20;
  std::size_t max_rank = 8;
};

struct TensorInfo {
  std::string name;
  StoredDType dtype = StoredDType::F32;
  std::vector<Dim> shape;  // row-major; empty for a scalar
  // Little-endian elements, exactly numel * stored_dtype_size(dtype) bytes.
  // Not necessarily aligned for the element type: convert, or copy with
  // memcpy; never read through a typed pointer.
  std::span<const std::byte> data;
};

struct SafetensorsIndex {
  std::vector<TensorInfo> tensors;  // header order
  std::vector<std::pair<std::string, std::string>> metadata;
  std::vector<std::size_t> by_name;  // indices into tensors, ordered by name

  // nullptr when absent.
  const TensorInfo* find(std::string_view name) const;
};

// Parses a whole Safetensors file held in memory; the returned spans point
// into `file`. Throws ParseError on anything the format does not allow.
SafetensorsIndex parse_safetensors(std::span<const std::byte> file,
                                   const SafetensorsLimits& limits = {});

// A read-only memory mapping of a Safetensors file. Move-only; tensor data is
// never copied. Spans are valid while the object that holds the mapping
// lives (moving it does not move the mapping).
//
// The size is checked once, at open. If another process truncates the file
// while it is mapped, reading a page past the new end raises SIGBUS; a
// process that rewrites it in place changes the weights under the reader.
// Do not modify a model file that is in use.
class SafetensorsFile {
 public:
  // Throws ParseError when the path is not a readable regular file or its
  // contents are invalid.
  static SafetensorsFile open(const std::filesystem::path& path,
                              const SafetensorsLimits& limits = {});

  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  ~SafetensorsFile();

  const std::vector<TensorInfo>& tensors() const { return index_.tensors; }
  const TensorInfo* find(std::string_view name) const {
    return index_.find(name);
  }
  const std::vector<std::pair<std::string, std::string>>& metadata() const {
    return index_.metadata;
  }

 private:
  SafetensorsFile() = default;
  void unmap() noexcept;

  void* map_ = nullptr;
  std::size_t map_size_ = 0;
  SafetensorsIndex index_;
};

}  // namespace forge::formats
