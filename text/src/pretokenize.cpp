#include "pretokenize.hpp"

#include "unicode.hpp"

namespace forge::text::detail {
namespace {

struct Char {
  char32_t cp = 0;
  std::size_t end = 0;  // 0 when there is no character
};

Char at(std::string_view s, std::size_t pos) {
  if (pos >= s.size()) return {};
  const Decoded d = decode_utf8(s, pos);
  return {d.cp, pos + d.bytes};
}

bool is_newline(char32_t c) { return c == '\r' || c == '\n'; }
bool is_other(char32_t c) {
  return !is_space(c) && !is_letter(c) && !is_number(c);
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d). Case folding adds one non-ASCII letter to this
// set: U+017F LATIN SMALL LETTER LONG S folds to s.
std::size_t contraction_end(std::string_view s, std::size_t pos) {
  const Char first = at(s, pos + 1);
  if (first.end == 0) return 0;
  if (first.cp == 0x17F) return first.end;
  if (first.cp >= 0x80) return 0;
  const auto lower = [](char32_t c) {
    return c < 0x80 ? static_cast<char32_t>(c | 0x20) : c;
  };
  const char32_t a = lower(first.cp);
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return first.end;
  const Char second = at(s, first.end);
  if (second.end == 0 || second.cp >= 0x80) return 0;
  const char32_t b = lower(second.cp);
  if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
      (a == 'l' && b == 'l'))
    return second.end;
  return 0;
}

}  // namespace

std::size_t split_piece_end(std::string_view s, std::size_t pos) {
  const Char c = at(s, pos);

  // 1. contractions
  if (c.cp == '\'') {
    if (const std::size_t end = contraction_end(s, pos)) return end;
  }

  // 2. [^\r\n\p{L}\p{N}]?\p{L}+
  std::size_t letters = pos;
  if (!is_letter(c.cp) && !is_newline(c.cp) && !is_number(c.cp) &&
      c.end < s.size() && is_letter(at(s, c.end).cp)) {
    letters = c.end;
  }
  if (is_letter(at(s, letters).cp)) {
    Char n = at(s, letters);
    while (n.end < s.size() && is_letter(at(s, n.end).cp)) n = at(s, n.end);
    return n.end;
  }

  // 3. \p{N}: one number at a time
  if (is_number(c.cp)) return c.end;

  // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
  const std::size_t start = c.cp == ' ' ? c.end : pos;
  if (start < s.size() && is_other(at(s, start).cp)) {
    std::size_t end = at(s, start).end;
    while (end < s.size() && is_other(at(s, end).cp)) end = at(s, end).end;
    while (end < s.size() && is_newline(static_cast<unsigned char>(s[end])))
      ++end;
    return end;
  }

  // Only white space is left. Measure the run once for the last three.
  std::size_t run_end = pos, last_start = pos, newline_end = 0;
  while (run_end < s.size()) {
    const Char n = at(s, run_end);
    if (!is_space(n.cp)) break;
    last_start = run_end;
    run_end = n.end;
    if (is_newline(n.cp)) newline_end = run_end;
  }
  // 5. \s*[\r\n]+: the greedy \s* gives back up to the last newline of the run.
  if (newline_end != 0) return newline_end;
  // 6. \s+(?!\S): the whole run at the end of the text; before a non-space it
  // gives back one character, which needs a run of at least two.
  if (run_end == s.size()) return run_end;
  if (last_start != pos) return last_start;
  // 7. \s+
  return run_end;
}

}  // namespace forge::text::detail
