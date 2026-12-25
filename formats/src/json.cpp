#include <locale.h>
#include <stdlib.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif

#include <algorithm>
#include <charconv>
#include <cmath>
#include <forge/formats/json.hpp>
#include <numeric>
#include <system_error>

namespace forge::formats {

struct JsonValue::Object {
  std::vector<std::pair<std::string, JsonValue>> members;
  std::vector<std::size_t> sorted;  // indices into members, ordered by key
};

namespace {

const char* kind_name(JsonValue::Kind kind) {
  switch (kind) {
    case JsonValue::Kind::Null:
      return "null";
    case JsonValue::Kind::Bool:
      return "boolean";
    case JsonValue::Kind::Number:
      return "number";
    case JsonValue::Kind::String:
      return "string";
    case JsonValue::Kind::Array:
      return "array";
    case JsonValue::Kind::Object:
      return "object";
  }
  return "?";
}

[[noreturn]] void wrong_kind(const char* wanted, JsonValue::Kind got) {
  throw ParseError(std::string("JSON: expected ") + wanted + ", got " +
                   kind_name(got));
}

// strtod in the "C" locale, whatever the process locale is. (Apple's libc++
// has no floating-point std::from_chars.)
double parse_double(const std::string& digits) {
  static const locale_t c_locale = newlocale(LC_ALL_MASK, "C", locale_t{});
  if (c_locale == locale_t{}) {
    throw std::runtime_error("JSON: cannot create the C locale");
  }
  return strtod_l(digits.c_str(), nullptr, c_locale);
}

}  // namespace

JsonValue::Kind JsonValue::kind() const {
  return static_cast<Kind>(data_.index());
}

bool JsonValue::as_bool() const {
  if (const bool* b = std::get_if<bool>(&data_)) return *b;
  wrong_kind("boolean", kind());
}

std::int64_t JsonValue::as_int() const {
  const Number* n = std::get_if<Number>(&data_);
  if (n == nullptr) wrong_kind("integer", kind());
  if (!n->is_integer) {
    throw ParseError("JSON: number is not an integer in the int64 range");
  }
  return n->integer;
}

double JsonValue::as_double() const {
  const Number* n = std::get_if<Number>(&data_);
  if (n == nullptr) wrong_kind("number", kind());
  if (!n->is_finite) throw ParseError("JSON: number is not finite as a double");
  return n->real;
}

const std::string& JsonValue::as_string() const {
  if (const auto* s = std::get_if<std::string>(&data_)) return *s;
  wrong_kind("string", kind());
}

const std::vector<JsonValue>& JsonValue::as_array() const {
  if (const auto* a = std::get_if<std::vector<JsonValue>>(&data_)) return *a;
  wrong_kind("array", kind());
}

const std::vector<std::pair<std::string, JsonValue>>& JsonValue::as_object()
    const {
  if (const auto* o = std::get_if<std::shared_ptr<const Object>>(&data_)) {
    return (*o)->members;
  }
  wrong_kind("object", kind());
}

const JsonValue* JsonValue::find(std::string_view key) const {
  const auto* holder = std::get_if<std::shared_ptr<const Object>>(&data_);
  if (holder == nullptr) wrong_kind("object", kind());
  const Object& o = **holder;
  const auto it = std::lower_bound(o.sorted.begin(), o.sorted.end(), key,
                                   [&o](std::size_t i, std::string_view k) {
                                     return o.members[i].first < k;
                                   });
  if (it == o.sorted.end() || o.members[*it].first != key) return nullptr;
  return &o.members[*it].second;
}

// Recursive descent. The recursion depth is the nesting depth, which is
// checked against max_depth <= kMaxJsonDepth before each level is entered.
class JsonParser {
 public:
  JsonParser(std::string_view text, const JsonLimits& limits)
      : text_(text), limits_(limits) {}

  JsonValue document() {
    skip_space();
    JsonValue v = value(0);
    skip_space();
    if (pos_ != text_.size()) fail("trailing data after the value");
    return v;
  }

 private:
  [[noreturn]] void fail_at(std::size_t offset, const std::string& why) const {
    throw ParseError("JSON: " + why + " at byte " + std::to_string(offset));
  }
  [[noreturn]] void fail(const std::string& why) const { fail_at(pos_, why); }

  // The next byte, or -1 at the end.
  int peek() const {
    return pos_ < text_.size() ? static_cast<unsigned char>(text_[pos_]) : -1;
  }

  bool consume(char c) {
    if (peek() != static_cast<unsigned char>(c)) return false;
    ++pos_;
    return true;
  }

  void skip_space() {
    while (peek() == ' ' || peek() == '\t' || peek() == '\n' ||
           peek() == '\r') {
      ++pos_;
    }
  }

  void literal(std::string_view word) {
    if (text_.substr(pos_, word.size()) != word) fail("invalid literal");
    pos_ += word.size();
  }

  JsonValue value(std::size_t depth) {
    JsonValue v;
    const int c = peek();
    if (c == '{' || c == '[') {
      if (depth >= limits_.max_depth) fail("nesting too deep");
      ++pos_;
      if (c == '{') {
        v.data_ = object(depth + 1);
      } else {
        v.data_ = array(depth + 1);
      }
    } else if (c == '"') {
      v.data_ = string();
    } else if (c == 't') {
      literal("true");
      v.data_ = true;
    } else if (c == 'f') {
      literal("false");
      v.data_ = false;
    } else if (c == 'n') {
      literal("null");
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      v.data_ = number();
    } else {
      fail(c < 0 ? "unexpected end of input" : "unexpected character");
    }
    return v;
  }

  std::vector<JsonValue> array(std::size_t depth) {
    std::vector<JsonValue> items;
    skip_space();
    if (consume(']')) return items;
    for (;;) {
      skip_space();
      items.push_back(value(depth));
      skip_space();
      if (consume(']')) return items;
      if (!consume(',')) fail("expected ',' or ']'");
    }
  }

  std::shared_ptr<const JsonValue::Object> object(std::size_t depth) {
    skip_space();
    if (consume('}')) {
      // Every empty object is this one: "{}" in a hostile file then costs no
      // allocation.
      static const auto empty = std::make_shared<const JsonValue::Object>();
      return empty;
    }
    auto o = std::make_shared<JsonValue::Object>();
    std::vector<std::size_t> key_offsets;
    for (;;) {
      skip_space();
      if (peek() != '"') fail("expected a string key");
      key_offsets.push_back(pos_);
      std::string key = string();
      skip_space();
      if (!consume(':')) fail("expected ':'");
      skip_space();
      JsonValue member = value(depth);
      o->members.emplace_back(std::move(key), std::move(member));
      skip_space();
      if (consume('}')) break;
      if (!consume(',')) fail("expected ',' or '}'");
    }
    // Duplicate detection by sorting: O(n log n), no hashing to flood.
    o->sorted.resize(o->members.size());
    std::iota(o->sorted.begin(), o->sorted.end(), std::size_t{0});
    std::sort(
        o->sorted.begin(), o->sorted.end(), [&o](std::size_t a, std::size_t b) {
          const int order = o->members[a].first.compare(o->members[b].first);
          return order != 0 ? order < 0 : a < b;
        });
    for (std::size_t i = 1; i < o->sorted.size(); ++i) {
      if (o->members[o->sorted[i - 1]].first ==
          o->members[o->sorted[i]].first) {
        fail_at(key_offsets[o->sorted[i]], "duplicate key");
      }
    }
    return o;
  }

  // Appends the UTF-8 sequence starting at pos_ (a byte >= 0x80), rejecting
  // overlong forms, surrogates and code points above U+10FFFF.
  void utf8_sequence(std::string& out) {
    const int lead = peek();
    std::size_t len = 0;
    int low = 0x80;
    int high = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
      len = 2;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      len = 3;
      if (lead == 0xE0) low = 0xA0;
      if (lead == 0xED) high = 0x9F;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      len = 4;
      if (lead == 0xF0) low = 0x90;
      if (lead == 0xF4) high = 0x8F;
    } else {
      fail("invalid UTF-8");
    }
    if (len > text_.size() - pos_) fail("truncated UTF-8");
    for (std::size_t i = 1; i < len; ++i) {
      const int b = static_cast<unsigned char>(text_[pos_ + i]);
      if (b < low || b > high) fail("invalid UTF-8");
      low = 0x80;
      high = 0xBF;
    }
    out.append(text_.substr(pos_, len));
    pos_ += len;
  }

  unsigned hex4() {
    unsigned v = 0;
    for (int i = 0; i < 4; ++i) {
      const int c = peek();
      if (c >= '0' && c <= '9') {
        v = v * 16 + static_cast<unsigned>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v = v * 16 + static_cast<unsigned>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        v = v * 16 + static_cast<unsigned>(c - 'A' + 10);
      } else {
        fail("invalid \\u escape");
      }
      ++pos_;
    }
    return v;
  }

  // pos_ is just past "\u".
  void unicode_escape(std::string& out) {
    const std::size_t start = pos_ - 2;
    std::uint32_t cp = hex4();
    if (cp >= 0xDC00 && cp <= 0xDFFF) fail_at(start, "lone low surrogate");
    if (cp >= 0xD800 && cp <= 0xDBFF) {
      if (!consume('\\') || !consume('u')) {
        fail_at(start, "lone high surrogate");
      }
      const unsigned low = hex4();
      if (low < 0xDC00 || low > 0xDFFF) fail_at(start, "lone high surrogate");
      cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
    }
    const auto put = [&out](std::uint32_t byte) {
      out.push_back(static_cast<char>(byte));
    };
    if (cp < 0x80) {
      put(cp);
    } else if (cp < 0x800) {
      put(0xC0 | (cp >> 6));
      put(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      put(0xE0 | (cp >> 12));
      put(0x80 | ((cp >> 6) & 0x3F));
      put(0x80 | (cp & 0x3F));
    } else {
      put(0xF0 | (cp >> 18));
      put(0x80 | ((cp >> 12) & 0x3F));
      put(0x80 | ((cp >> 6) & 0x3F));
      put(0x80 | (cp & 0x3F));
    }
  }

  // pos_ is at the opening quote.
  std::string string() {
    ++pos_;
    std::string out;
    for (;;) {
      std::size_t run = pos_;
      while (run < text_.size()) {
        const auto b = static_cast<unsigned char>(text_[run]);
        if (b < 0x20 || b >= 0x80 || b == '"' || b == '\\') break;
        ++run;
      }
      out.append(text_.substr(pos_, run - pos_));
      pos_ = run;
      const int c = peek();
      if (c < 0) fail("unterminated string");
      if (c == '"') {
        ++pos_;
        return out;
      }
      if (c < 0x20) fail("unescaped control character in string");
      if (c >= 0x80) {
        utf8_sequence(out);
        continue;
      }
      ++pos_;  // backslash
      const int e = peek();
      ++pos_;
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(static_cast<char>(e));
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u':
          unicode_escape(out);
          break;
        default:
          fail_at(pos_ - 2, "invalid escape");
      }
    }
  }

  void digits() {
    if (peek() < '0' || peek() > '9') fail("expected a digit");
    while (peek() >= '0' && peek() <= '9') ++pos_;
  }

  JsonValue::Number number() {
    const std::size_t start = pos_;
    bool integral = true;
    consume('-');
    if (!consume('0')) digits();
    if (peek() >= '0' && peek() <= '9') fail("leading zero");
    if (consume('.')) {
      integral = false;
      digits();
    }
    if (consume('e') || consume('E')) {
      integral = false;
      if (!consume('+')) consume('-');
      digits();
    }
    const std::string_view token = text_.substr(start, pos_ - start);
    JsonValue::Number n;
    if (integral) {
      const auto result =
          std::from_chars(token.data(), token.data() + token.size(), n.integer);
      n.is_integer = result.ec == std::errc{};
    }
    // "-0" is an integer, but as a double it keeps its sign.
    if (n.is_integer && token != "-0") {
      n.real = static_cast<double>(n.integer);
    } else {
      n.real = parse_double(std::string(token));
      n.is_finite = std::isfinite(n.real);
    }
    return n;
  }

  std::string_view text_;
  JsonLimits limits_;
  std::size_t pos_ = 0;
};

JsonValue parse_json(std::string_view text, const JsonLimits& limits) {
  if (limits.max_depth > kMaxJsonDepth) {
    throw std::invalid_argument("parse_json: max_depth above kMaxJsonDepth");
  }
  if (text.size() > limits.max_bytes) {
    throw ParseError("JSON: " + std::to_string(text.size()) +
                     " bytes exceeds the limit of " +
                     std::to_string(limits.max_bytes));
  }
  return JsonParser(text, limits).document();
}

}  // namespace forge::formats
