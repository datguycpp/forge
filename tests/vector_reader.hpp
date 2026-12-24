#pragma once

// ADR 0003 §4 hermetic vector reader, format version 1. Implements the
// normative reader order exactly: (1) magic/format/criterion-revision hard
// errors, (2) bounds checks, (3) checksum, (4) per-tensor span checks, (5)
// view construction. Header-only. Payloads are copied out of the file bytes
// into aligned storage the reader owns: the .frgv format has no payload
// alignment, so typed views over the raw bytes would be misaligned loads.
// Inputs load as read-only views over that storage (never writable);
// references are F64 spans over it. Copies happen only after the checksum and
// span checks have passed.
//
// Single-writer rule: the only writer of these files is tools/gen_vectors.py.
// Hostile-format tests mutate bytes of generator-produced files in memory.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixtures.hpp"

namespace forge::testing {

// §4 encodes all integers and payloads explicitly little-endian; this reader
// memcpy's native-endian, so the host assumption is a compile-time fact.
static_assert(std::endian::native == std::endian::little,
              "vector format v1 is little-endian; add byte-swapping to port");

inline constexpr char kVectorMagic[4] = {'F', 'R', 'G', 'V'};
inline constexpr std::uint32_t kVectorFormatVersion = 1;
inline constexpr std::uint32_t kCriterionRevision = 1;

// FNV-1a 64 (ADR 0003 §4): init 14695981039346656037, prime 1099511628211,
// per byte xor then multiply, mod 2^64. A consistency seal, not a security
// boundary; bit-identical with the Python generator by construction.
inline std::uint64_t fnv1a64(const std::byte* p, std::size_t n,
                             std::uint64_t h) {
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<std::uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

struct TensorBlock {
  std::string name;
  std::uint32_t kind = 0;        // 0 = input, 1 = reference
  std::uint32_t dtype_code = 0;  // 0 = F32, 1 = F64
  std::vector<Dim> sizes;
  std::vector<Dim> strides;
  Dim numel = 0;
  std::uint64_t byte_len = 0;
  std::uint64_t payload_offset = 0;
};

[[noreturn]] inline void vector_error(const std::string& name,
                                      const std::string& why) {
  throw std::runtime_error("vector file '" + name + "': " + why);
}

class VectorFile {
 public:
  static VectorFile load(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
      vector_error(path, "cannot open for reading");
    }
    std::vector<std::byte> bytes;
    std::byte buf[4096];
    std::size_t got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
      bytes.insert(bytes.end(), buf, buf + got);
    }
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) vector_error(path, "read error");
    const std::size_t slash = path.find_last_of('/');
    return parse(slash == std::string::npos ? path : path.substr(slash + 1),
                 bytes);
  }

  // Parses fully (all five reader steps; views are built here). Shape-layer
  // throws (negative dims, span overflow from a hostile header) get the file
  // name prefixed so every failure names its file.
  static VectorFile parse(const std::string& name,
                          const std::vector<std::byte>& bytes) {
    try {
      return parse_inner(name, bytes);
    } catch (const std::exception& e) {
      if (std::string(e.what()).rfind("vector file '", 0) == 0) throw;
      vector_error(name, e.what());
    }
  }

 private:
  static VectorFile parse_inner(const std::string& name,
                                const std::vector<std::byte>& bytes) {
    const std::size_t size = bytes.size();
    const auto* data = bytes.data();

    // (1) magic / format version / criterion revision.
    if (size < 4 || std::memcmp(data, kVectorMagic, 4) != 0) {
      vector_error(name, "bad magic (expected FRGV)");
    }
    Cursor c{data, size, name};
    c.skip(4);
    const std::uint32_t format_version = c.u32();
    if (format_version != kVectorFormatVersion) {
      vector_error(
          name, "unsupported format_version " + std::to_string(format_version));
    }
    const std::uint32_t criterion_revision = c.u32();
    if (criterion_revision != kCriterionRevision) {
      vector_error(name, "unsupported criterion_revision " +
                             std::to_string(criterion_revision));
    }
    const std::uint64_t stored_checksum = c.u64();  // field at bytes [12,20)
    const std::size_t checksum_offset = 12;
    const std::uint64_t seed = c.u64();
    const std::string generator = c.string();
    const std::string numpy_version = c.string();
    const std::string op_name = c.string();
    const std::string row_name = c.string();
    const std::uint32_t row_dtype_code = c.u32();
    const std::uint32_t reduction_class = c.u32();
    if (row_dtype_code != 0) {
      vector_error(name, "row dtype must be F32 (code 0) in M1");
    }
    if (reduction_class > 2) {
      vector_error(name, "unknown reduction class");
    }
    const std::uint32_t n_inputs = c.u32();
    const std::uint32_t n_outputs = c.u32();
    const std::size_t block_count =
        static_cast<std::size_t>(n_inputs) + n_outputs;

    VectorFile vf;
    vf.seed_ = seed;
    vf.generator_ = std::move(generator);
    vf.numpy_version_ = std::move(numpy_version);
    vf.op_name_ = std::move(op_name);
    vf.row_ = &row_by_name(row_name);  // unknown row tuple: hard error
    vf.blocks_.reserve(block_count);

    // (2) header walk with bounds checks; blocks in declared order.
    const std::byte* base = bytes.data();
    for (std::size_t i = 0; i < block_count; ++i) {
      TensorBlock b;
      b.name = c.string();
      b.kind = c.u32();
      b.dtype_code = c.u32();
      // Per-block coherence (ADR 0003 §4 as clarified in review): inputs
      // are F32 (code 0), references are F64 (code 1); kind and dtype must
      // agree, and inputs come before references.
      const std::uint32_t expected_kind = i < n_inputs ? 0u : 1u;
      if (b.kind != expected_kind) {
        vector_error(name, "block " + std::to_string(i) +
                               ": kind does not match declared position");
      }
      if (b.dtype_code != b.kind) {
        vector_error(name, "block " + std::to_string(i) +
                               ": dtype code disagrees with kind");
      }
      const std::uint32_t rank = c.u32();
      if (rank > 64) vector_error(name, "block rank > 64");
      b.sizes.reserve(rank);
      for (std::uint32_t d = 0; d < rank; ++d) {
        const std::uint64_t v = c.u64();
        if (v > static_cast<std::uint64_t>(std::numeric_limits<Dim>::max())) {
          vector_error(name,
                       "block " + std::to_string(i) + ": dim exceeds Dim");
        }
        b.sizes.push_back(static_cast<Dim>(v));
      }
      b.strides.reserve(rank);
      for (std::uint32_t d = 0; d < rank; ++d) {
        const std::uint64_t v = c.u64();
        if (v > static_cast<std::uint64_t>(std::numeric_limits<Dim>::max())) {
          vector_error(name,
                       "block " + std::to_string(i) + ": stride exceeds Dim");
        }
        b.strides.push_back(static_cast<Dim>(v));
      }
      b.numel = numel(b.sizes);
      b.byte_len = c.u64();
      b.payload_offset = c.u64();
      if (b.payload_offset > size || b.byte_len > size - b.payload_offset) {
        vector_error(name, "block " + std::to_string(i) +
                               ": payload range outside file bounds");
      }
      if (b.numel > 0 && b.byte_len != static_cast<std::uint64_t>(b.numel) *
                                           elem_size_for_code(b.dtype_code)) {
        vector_error(name, "block " + std::to_string(i) +
                               ": byte_len does not match numel*dtype_size");
      }
      if (b.numel == 0 && b.byte_len != 0) {
        vector_error(name, "block " + std::to_string(i) +
                               ": zero-element block must have byte_len 0");
      }
      vf.blocks_.push_back(std::move(b));
    }
    const std::size_t header_end = c.pos;

    // (3) checksum: FNV-1a 64 over the entire header with the checksum
    // field zeroed (magic..block table end), then the declared payload
    // ranges concatenated in declared block order — exactly the
    // generator's construction.
    std::uint64_t h = 14695981039346656037ULL;
    h = fnv1a64(base, checksum_offset, h);
    static const std::byte zeros[8] = {};
    h = fnv1a64(zeros, 8, h);  // zeroed checksum field
    h = fnv1a64(base + checksum_offset + 8, header_end - checksum_offset - 8,
                h);
    for (const TensorBlock& b : vf.blocks_) {
      h = fnv1a64(base + b.payload_offset, static_cast<std::size_t>(b.byte_len),
                  h);
    }
    if (h != stored_checksum) {
      vector_error(name, "checksum mismatch");
    }

    // (4) span checks per tensor. numel > 0: reject byte_len < elem_size
    // first (unguarded, a 0-element tensor would be rejected too), then the
    // overflow-safe division form — required * elem itself can overflow Dim
    // on a hostile header. numel == 0: shape/dtype already asserted above;
    // no view over a null buffer is ever built.
    for (const TensorBlock& b : vf.blocks_) {
      if (b.numel == 0) continue;
      const std::size_t elem = elem_size_for_code(b.dtype_code);
      if (b.byte_len < elem) {
        vector_error(name, "block '" + b.name + "': byte_len < elem_size");
      }
      if (static_cast<std::uint64_t>(required_elements(b.sizes, b.strides)) >
          b.byte_len / elem) {
        vector_error(name,
                     "block '" + b.name + "': strided span exceeds byte_len");
      }
    }

    // (5) view construction: each payload is copied into aligned storage of
    // its element type (F32 inputs, F64 references). The copy is a byte copy
    // (memcpy), so the file's unaligned offsets are never read through a typed
    // pointer. Host is little-endian (x86-64, arm64); the bytes are native LE
    // per the format.
    vf.input_views_.assign(block_count, std::nullopt);
    vf.reference_spans_.assign(block_count, {});
    vf.f32_payloads_.assign(block_count, {});
    vf.f64_payloads_.assign(block_count, {});
    for (std::size_t i = 0; i < block_count; ++i) {
      const TensorBlock& b = vf.blocks_[i];
      if (b.numel == 0) continue;  // stays nullopt
      const std::size_t n = static_cast<std::size_t>(b.byte_len);
      if (b.kind == 0) {
        std::vector<float>& store = vf.f32_payloads_[i];
        store.resize(n / sizeof(float));
        std::memcpy(store.data(), base + b.payload_offset, n);
        vf.input_views_[i] =
            Tensor::view(static_cast<const void*>(store.data()), b.sizes,
                         DType::F32, b.strides);
      } else {
        std::vector<double>& store = vf.f64_payloads_[i];
        store.resize(n / sizeof(double));
        std::memcpy(store.data(), base + b.payload_offset, n);
        vf.reference_spans_[i] = std::span<const double>(
            store.data(), static_cast<std::size_t>(b.numel));
      }
    }
    return vf;
  }

 public:
  VectorFile() = default;
  VectorFile(const VectorFile&) = delete;
  VectorFile& operator=(const VectorFile&) = delete;
  VectorFile(VectorFile&&) = default;
  VectorFile& operator=(VectorFile&&) = default;

  const std::string& op_name() const { return op_name_; }
  const ToleranceRow& row() const { return *row_; }
  std::uint64_t seed() const { return seed_; }
  const std::string& generator() const { return generator_; }
  const std::string& numpy_version() const { return numpy_version_; }
  std::size_t block_count() const { return blocks_.size(); }
  const TensorBlock& block(std::size_t i) const { return blocks_[i]; }

  // Read-only view over a loaded input; nullopt when the block is
  // 0-element (no view over a null buffer is ever built — the harness
  // constructs an empty owning tensor from the block metadata instead).
  const std::optional<Tensor>& input_view(std::size_t i) const {
    return input_views_[i];
  }

  // F64 reference values for the i-th REFERENCE block (references live
  // after the inputs in the block order).
  std::span<const double> reference(std::size_t i) const {
    std::size_t seen = 0;
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
      if (blocks_[b].kind != 1) continue;
      if (seen++ == i) return reference_spans_[b];
    }
    vector_error("<reference lookup>", "reference index out of range");
  }

 private:
  // Element size per file dtype code. References are raw F64 spans — not
  // forge::DType values, which are F32-only in M1 (ADR 0002 §3).
  static std::size_t elem_size_for_code(std::uint32_t code) {
    switch (code) {
      case 0:
        return sizeof(float);
      case 1:
        return sizeof(double);
    }
    vector_error("<internal>", "unknown dtype code");
  }

  struct Cursor {
    const std::byte* data;
    std::size_t size;
    const std::string& name;
    std::size_t pos = 0;

    void need(std::size_t n) {
      if (pos > size || n > size - pos) {
        vector_error(name, "truncated header");
      }
    }
    void skip(std::size_t n) {
      need(n);
      pos += n;
    }
    std::uint32_t u32() {
      need(4);
      std::uint32_t v;
      std::memcpy(&v, data + pos, 4);  // little-endian host
      pos += 4;
      return v;
    }
    std::uint64_t u64() {
      need(8);
      std::uint64_t v;
      std::memcpy(&v, data + pos, 8);
      pos += 8;
      return v;
    }
    std::string string() {
      const std::uint32_t len = u32();
      need(len);
      std::string s(reinterpret_cast<const char*>(data + pos), len);
      pos += len;
      return s;
    }
    bool at_end() const { return pos == size; }
  };

  std::vector<TensorBlock> blocks_;
  // Aligned owned payload storage, one slot per block (only the slot of the
  // block's element type is used). Inner buffers never reallocate after
  // parse, so the views stay valid across moves of the VectorFile.
  std::vector<std::vector<float>> f32_payloads_;
  std::vector<std::vector<double>> f64_payloads_;
  std::vector<std::optional<Tensor>> input_views_;
  std::vector<std::span<const double>> reference_spans_;
  const ToleranceRow* row_ = nullptr;
  std::string op_name_;
  std::string generator_;
  std::string numpy_version_;
  std::uint64_t seed_ = 0;
};

}  // namespace forge::testing
