// The one Split pattern this tokenizer implements, matched by hand (ADR 0012).
#pragma once

#include <cstddef>
#include <string_view>

namespace forge::text::detail {

// The pattern, exactly as tokenizer.json must spell it.
inline constexpr std::string_view kSplitPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// End (in bytes) of the piece that starts at byte pos of the valid UTF-8 s.
// Every character belongs to some alternative, so the result is > pos.
std::size_t split_piece_end(std::string_view s, std::size_t pos);

}  // namespace forge::text::detail
