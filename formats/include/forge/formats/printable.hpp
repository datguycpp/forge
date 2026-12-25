#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace forge::formats {

// Untrusted text (from a model file, or a path) made safe to put in a message
// or print on a terminal. The result is valid UTF-8 on one line:
//   - C0 controls, DEL and bytes that are not part of valid UTF-8: \xNN
//   - C1 controls, line separators and bidirectional controls: \uNNNN
//   - backslash: doubled
// At most max_bytes of the input are shown; a longer text is cut before the
// character that would cross the limit and "..." is appended.
std::string printable(std::string_view text, std::size_t max_bytes = 64);

}  // namespace forge::formats
