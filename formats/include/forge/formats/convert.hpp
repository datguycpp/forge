#pragma once

// Conversion of stored weights to F32 (ADR 0011). BF16 and F32 only. Every
// function writes into a caller-provided buffer, allocates nothing, reads the
// source at any alignment, and checks its arguments before the first write
// (std::invalid_argument). `src` and `out` must not overlap.

#include <cstddef>
#include <cstdint>
#include <forge/formats/safetensors.hpp>
#include <forge/shape.hpp>
#include <span>

namespace forge::formats {

// All elements in order. src holds exactly out.size() elements. BF16 to F32
// is exact for every bit pattern, NaN payloads included.
void convert_to_f32(StoredDType dtype, std::span<const std::byte> src,
                    std::span<float> out);

// src is a row-major [rows, cols] matrix; out receives its transpose
// [cols, rows]: out[c * rows + r] = src[r * cols + c]. Converts source rows
// [row_begin, row_end) only, so disjoint ranges may run on different threads.
// out.size() is rows * cols whatever the range.
void transpose_to_f32(StoredDType dtype, std::span<const std::byte> src,
                      Dim rows, Dim cols, Dim row_begin, Dim row_end,
                      std::span<float> out);

// Like transpose_to_f32, but `src_rows` holds only source rows
// [row_begin, row_end) in row-major order ((row_end - row_begin) * cols
// elements). out.size() is still rows * cols.
void transpose_rows_to_f32(StoredDType dtype,
                           std::span<const std::byte> src_rows, Dim rows,
                           Dim cols, Dim row_begin, Dim row_end,
                           std::span<float> out);

// Like transpose_rows_to_f32, but writes BF16 bit patterns (16-bit values) to
// out. BF16 input is copied unchanged. F32 input is rounded with
// quant::f32_to_bf16; a finite value that rounds to infinity throws
// std::overflow_error (after which `out` is unspecified).
void transpose_rows_to_bf16(StoredDType dtype,
                            std::span<const std::byte> src_rows, Dim rows,
                            Dim cols, Dim row_begin, Dim row_end,
                            std::span<std::uint16_t> out);

}  // namespace forge::formats
