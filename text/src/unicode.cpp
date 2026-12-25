#include "unicode.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

namespace forge::text::detail {
namespace {

struct Range {
  char32_t first, last;
};
struct CccRange {
  char32_t first, last;
  std::uint8_t ccc;
};
struct Decomposition {
  char32_t cp;
  std::uint16_t offset, length;  // into kDecompositionPool, fully decomposed
};
struct Composition {
  char32_t first, second, composed;
};

#include "unicode_tables.inc"

// The last range that starts at or before c, if it reaches c.
template <typename R, std::size_t N>
const R* find_range(const R (&table)[N], char32_t c) {
  const R* it =
      std::upper_bound(std::begin(table), std::end(table), c,
                       [](char32_t v, const R& r) { return v < r.first; });
  if (it == std::begin(table) || c > (it - 1)->last) return nullptr;
  return it - 1;
}

std::uint8_t combining_class(char32_t c) {
  if (c < 0x300) return 0;
  const CccRange* r = find_range(kCcc, c);
  return r != nullptr ? r->ccc : 0;
}

constexpr char32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161,
                   kTBase = 0x11A7;
constexpr char32_t kLCount = 19, kVCount = 21, kTCount = 28;
constexpr char32_t kSCount = kLCount * kVCount * kTCount;

void decompose(char32_t c, std::u32string& out) {
  if (c < 0xC0) {
    out.push_back(c);
    return;
  }
  if (c >= kSBase && c < kSBase + kSCount) {
    const char32_t s = c - kSBase;
    out.push_back(kLBase + s / (kVCount * kTCount));
    out.push_back(kVBase + (s % (kVCount * kTCount)) / kTCount);
    if (s % kTCount != 0) out.push_back(kTBase + s % kTCount);
    return;
  }
  const Decomposition* it = std::lower_bound(
      std::begin(kDecompositions), std::end(kDecompositions), c,
      [](const Decomposition& d, char32_t v) { return d.cp < v; });
  if (it != std::end(kDecompositions) && it->cp == c) {
    out.append(kDecompositionPool + it->offset, it->length);
  } else {
    out.push_back(c);
  }
}

// The primary composite of a pair, or 0.
char32_t compose(char32_t a, char32_t b) {
  if (a >= kLBase && a < kLBase + kLCount && b >= kVBase &&
      b < kVBase + kVCount) {
    return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
  }
  if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 &&
      b > kTBase && b < kTBase + kTCount) {
    return a + (b - kTBase);
  }
  const Composition* it = std::lower_bound(
      std::begin(kCompositions), std::end(kCompositions), Composition{a, b, 0},
      [](const Composition& x, const Composition& y) {
        return x.first != y.first ? x.first < y.first : x.second < y.second;
      });
  if (it != std::end(kCompositions) && it->first == a && it->second == b)
    return it->composed;
  return 0;
}

// True when NFC cannot change s: no code point in it reorders, composes with
// what is before it, or is itself replaced.
bool quick_check(std::string_view s) {
  for (std::size_t i = 0; i < s.size();) {
    if (static_cast<unsigned char>(s[i]) < 0x80) {
      ++i;
      continue;
    }
    const Decoded d = decode_utf8(s, i);
    if (find_range(kNfcUnsafe, d.cp) != nullptr) return false;
    i += d.bytes;
  }
  return true;
}

}  // namespace

Decoded decode_utf8(std::string_view s, std::size_t pos) {
  const auto byte = [&](std::size_t i) {
    return static_cast<unsigned char>(s[i]);
  };
  const unsigned char lead = byte(pos);
  if (lead < 0x80) return {lead, 1, Decoded::Valid};

  std::size_t length = 0;
  unsigned char low = 0x80, high = 0xBF;  // bounds of the second byte
  char32_t cp = 0;
  if (lead >= 0xC2 && lead <= 0xDF) {
    length = 2;
    cp = lead & 0x1F;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    length = 3;
    cp = lead & 0x0F;
    if (lead == 0xE0) low = 0xA0;   // overlong
    if (lead == 0xED) high = 0x9F;  // surrogates
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    length = 4;
    cp = lead & 0x07;
    if (lead == 0xF0) low = 0x90;   // overlong
    if (lead == 0xF4) high = 0x8F;  // above U+10FFFF
  } else {
    return {kReplacement, 1, Decoded::Invalid};
  }
  for (std::size_t i = 1; i < length; ++i) {
    if (pos + i >= s.size()) return {kReplacement, i, Decoded::Incomplete};
    const unsigned char b = byte(pos + i);
    if (b < low || b > high) return {kReplacement, i, Decoded::Invalid};
    cp = (cp << 6) | (b & 0x3F);
    low = 0x80;
    high = 0xBF;
  }
  return {cp, length, Decoded::Valid};
}

void append_utf8(std::string& out, char32_t c) {
  if (c < 0x80) {
    out.push_back(static_cast<char>(c));
  } else if (c < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (c >> 6)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else if (c < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (c >> 12)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (c >> 18)));
    out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
  }
}

std::string to_valid_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    const Decoded d = decode_utf8(s, i);
    if (d.status == Decoded::Valid) {
      out.append(s.substr(i, d.bytes));
    } else {
      append_utf8(out, kReplacement);
    }
    i += d.bytes;
  }
  return out;
}

bool is_letter(char32_t c) {
  if (c < 0x80) return (c | 0x20) >= 'a' && (c | 0x20) <= 'z';
  return find_range(kLetter, c) != nullptr;
}

bool is_number(char32_t c) {
  if (c < 0x80) return c >= '0' && c <= '9';
  return find_range(kNumber, c) != nullptr;
}

bool is_space(char32_t c) {
  if (c < 0x80) return c == ' ' || (c >= '\t' && c <= '\r');
  return find_range(kSpace, c) != nullptr;
}

std::string nfc(std::string_view s) {
  if (quick_check(s)) return std::string(s);

  std::u32string d;
  d.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    const Decoded c = decode_utf8(s, i);
    decompose(c.cp, d);
    i += c.bytes;
  }

  // Canonical ordering: each run of non-starters, stably by combining class.
  std::vector<std::uint8_t> classes(d.size());
  for (std::size_t i = 0; i < d.size(); ++i) classes[i] = combining_class(d[i]);
  std::vector<std::pair<std::uint8_t, char32_t>> run;
  for (std::size_t i = 0; i < d.size();) {
    if (classes[i] == 0) {
      ++i;
      continue;
    }
    std::size_t j = i;
    run.clear();
    for (; j < d.size() && classes[j] != 0; ++j)
      run.emplace_back(classes[j], d[j]);
    std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    for (std::size_t k = 0; k < run.size(); ++k) {
      classes[i + k] = run[k].first;
      d[i + k] = run[k].second;
    }
    i = j;
  }

  // Canonical composition, in place: d[0, n) is the output so far.
  constexpr std::size_t kNone = static_cast<std::size_t>(-1);
  std::size_t n = 0, starter = kNone;
  std::uint8_t last = 0;
  for (std::size_t i = 0; i < d.size(); ++i) {
    const char32_t c = d[i];
    const std::uint8_t cc = classes[i];
    if (starter != kNone && (n == starter + 1 || last < cc)) {
      if (const char32_t composed = compose(d[starter], c)) {
        d[starter] = composed;
        continue;
      }
    }
    if (cc == 0) starter = n;
    last = cc;
    d[n++] = c;
  }

  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < n; ++i) append_utf8(out, d[i]);
  return out;
}

}  // namespace forge::text::detail
