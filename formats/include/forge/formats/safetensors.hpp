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
  // Empty for the entries of a SafetensorsFile.
  std::span<const std::byte> data;
  std::size_t offset = 0;  // of the data, from the start of the file

  std::size_t byte_size() const;  // numel * stored_dtype_size(dtype)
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

// An open Safetensors file whose header has been read and checked. Move-only.
// Tensor data is read on request, never mapped: a file that another process
// shortens gives a ParseError, not a SIGBUS. A process that rewrites the file
// in place still changes the weights under the reader.
class SafetensorsFile {
 public:
  // Reads only the header. Throws ParseError when the path is not a readable
  // regular file or its header does not describe a file of its size.
  static SafetensorsFile open(const std::filesystem::path& path,
                              const SafetensorsLimits& limits = {});

  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  ~SafetensorsFile();

  // In these entries `data` is empty; use byte_size() and read().
  const std::vector<TensorInfo>& tensors() const { return index_.tensors; }
  const TensorInfo* find(std::string_view name) const {
    return index_.find(name);
  }
  const std::vector<std::pair<std::string, std::string>>& metadata() const {
    return index_.metadata;
  }

  // Copies out.size() bytes of the data of `tensor`, an entry of this file,
  // starting at its byte `first`. Any number of threads may read at once.
  // Throws std::invalid_argument when the range is not inside the tensor,
  // ParseError when the file no longer has the bytes or cannot be read; `out`
  // is then unspecified.
  void read(const TensorInfo& tensor, std::size_t first,
            std::span<std::byte> out) const;

 private:
  SafetensorsFile() = default;
  void close() noexcept;

  int fd_ = -1;
  SafetensorsIndex index_;
};

}  // namespace forge::formats
