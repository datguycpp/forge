#include <cstdint>
#include <cstdio>
#include <forge/formats/printable.hpp>

namespace forge::formats {
namespace {

// Length of the valid UTF-8 sequence at the start of `s` and its code point,
// or 0.
std::size_t decode(std::string_view s, std::uint32_t& cp) {
  const auto byte = [&s](std::size_t i) {
    return static_cast<std::uint32_t>(static_cast<unsigned char>(s[i]));
  };
  const std::uint32_t lead = byte(0);
  if (lead < 0x80) {
    cp = lead;
    return 1;
  }
  const std::size_t len = lead >= 0xC2 && lead <= 0xDF   ? 2
                          : lead >= 0xE0 && lead <= 0xEF ? 3
                          : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                         : 0;
  if (len == 0 || len > s.size()) return 0;
  cp = lead & (0x7Fu >> len);
  for (std::size_t i = 1; i < len; ++i) {
    if ((byte(i) & 0xC0) != 0x80) return 0;
    cp = (cp << 6) | (byte(i) & 0x3F);
  }
  const bool overlong = (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000);
  if (overlong || (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) return 0;
  return len;
}

void escape(std::string& out, const char* format, std::uint32_t value) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), format, static_cast<unsigned>(value));
  out += buf;
}

}  // namespace

std::string printable(std::string_view text, std::size_t max_bytes) {
  std::string out;
  for (std::size_t i = 0; i < text.size();) {
    std::uint32_t cp = 0;
    const std::size_t len = decode(text.substr(i), cp);
    const std::size_t take = len == 0 ? 1 : len;
    if (take > max_bytes - i) return out + "...";
    if (len == 0) {
      escape(out, "\\x%02x", static_cast<unsigned char>(text[i]));
    } else if (cp < 0x20 || cp == 0x7F) {
      escape(out, "\\x%02x", cp);
    } else if ((cp >= 0x80 && cp <= 0x9F) || cp == 0x061C ||
               (cp >= 0x200E && cp <= 0x200F) ||
               (cp >= 0x2028 && cp <= 0x202E) ||
               (cp >= 0x2066 && cp <= 0x2069)) {
      escape(out, "\\u%04x", cp);
    } else if (cp == '\\') {
      out += "\\\\";
    } else {
      out.append(text.substr(i, take));
    }
    i += take;
  }
  return out;
}

}  // namespace forge::formats
