#include "unicode.hpp"

#include <gtest/gtest.h>

#include <string>

#include "test_util.hpp"

namespace {

using forge::text::detail::append_utf8;
using forge::text::detail::is_letter;
using forge::text::detail::is_number;
using forge::text::detail::is_space;
using forge::text::detail::nfc;
using forge::text::detail::to_valid_utf8;

std::string utf8(std::u32string_view s) {
  std::string out;
  for (const char32_t c : s) append_utf8(out, c);
  return out;
}

void expect_nfc(std::u32string_view in, std::u32string_view out) {
  EXPECT_EQ(nfc(utf8(in)), utf8(out))
      << "first code point U+" << std::hex << static_cast<std::uint32_t>(in[0]);
}

TEST(Utf8, ReplacesOneUnitPerMaximalSubpart) {
  const std::string r = utf8(U"\uFFFD");
  EXPECT_EQ(to_valid_utf8("a\x80z"), "a" + r + "z");
  EXPECT_EQ(to_valid_utf8("\xC0\xAF"), r + r);          // overlong
  EXPECT_EQ(to_valid_utf8("\xE0\x80\x80"), r + r + r);  // overlong
  EXPECT_EQ(to_valid_utf8("\xED\xA0\x80"), r + r + r);  // surrogate
  EXPECT_EQ(to_valid_utf8("\xF4\x90\x80\x80"),
            r + r + r + r);                     // above U+10FFFF
  EXPECT_EQ(to_valid_utf8("\xF0\x9F\x98"), r);  // cut at the end
  EXPECT_EQ(to_valid_utf8("\xF0\x9F\x98x"), r + "x");
  EXPECT_EQ(to_valid_utf8("\xE4\xB8\xE4\xB8\xAD"), r + utf8(U"\u4E2D"));
  EXPECT_EQ(to_valid_utf8(utf8(U"a\u00E9\u4E2D\U0001F600")),
            utf8(U"a\u00E9\u4E2D\U0001F600"));
}

TEST(Nfc, ComposesAndReorders) {
  expect_nfc(U"e\u0301", U"\u00E9");
  expect_nfc(U"A\u030A", U"\u00C5");
  expect_nfc(U"\u212B", U"\u00C5");                // singleton
  expect_nfc(U"c\u0301\u0327", U"\u1E09");         // reordered, then composed
  expect_nfc(U"a\u0315\u0316", U"a\u0316\u0315");  // reordered only
  expect_nfc(U"a\u0300\u0301", U"\u00E0\u0301");   // the second is blocked
  expect_nfc(U"a\u0334\u0301",
             U"\u00E1\u0334");             // a lower class does not block
  expect_nfc(U"\u0344", U"\u0308\u0301");  // decomposes, never recomposes
  expect_nfc(U"\u0958", U"\u0915\u093C");  // composition exclusion
  expect_nfc(U"\u09C7\u09BE", U"\u09CB");  // starter with starter
  expect_nfc(U"\u09C7a\u09BE", U"\u09C7a\u09BE");
  expect_nfc(U"\u0301e", U"\u0301e");
}

TEST(Nfc, Hangul) {
  expect_nfc(U"\u1100\u1161", U"\uAC00");
  expect_nfc(U"\u1100\u1161\u11A8", U"\uAC01");
  expect_nfc(U"\uAC00\u11A8", U"\uAC01");
  expect_nfc(U"\uAC00\u11A7",
             U"\uAC00\u11A7");  // U+11A7 is not a trailing jamo
  expect_nfc(U"\uAC01\u11A8", U"\uAC01\u11A8");
  expect_nfc(U"\u1100\u0301\u1161", U"\u1100\u0301\u1161");
}

// The reference's NFC data is Unicode 9: later compositions and combining
// classes are unknown to it, and so to this code (ADR 0012).
TEST(Nfc, FollowsTheReferencesUnicodeVersion) {
  expect_nfc(U"\U00011935\U00011930", U"\U00011935\U00011930");  // Unicode 13
  expect_nfc(U"\U000105D2\u0307", U"\U000105D2\u0307");          // Unicode 16
  expect_nfc(U"a\u0315\u0897", U"a\u0315\u0897");  // Unicode 16 mark
}

TEST(Classes, MatchTheReferencesRegexEngine) {
  EXPECT_TRUE(is_letter(U'\u1C89'));       // Unicode 16
  EXPECT_FALSE(is_letter(U'\U000323B0'));  // Unicode 17
  EXPECT_TRUE(is_number(U'\U00010D40'));
  EXPECT_TRUE(is_number(U'\u00BD'));
  EXPECT_TRUE(is_space(U'\u0085'));
  EXPECT_TRUE(is_space(U'\u3000'));
  EXPECT_FALSE(is_space(U'\u001C'));  // white space to Python, not to the regex
  EXPECT_FALSE(is_space(U'\u200B'));
}

std::string nfc_digest(const std::vector<char32_t>& code_points) {
  forge::testing::Digest digest;
  for (const char32_t c : code_points) {
    const std::u32string one(1, c);
    digest.add(nfc(utf8(one)));
    digest.add(nfc(utf8(U"a" + one + U"\u0301")));
    digest.add(nfc(utf8(one + U"\u0316\u0301")));
    digest.add(nfc(utf8(U"\u1100" + one)));
  }
  return digest.hex();
}

// Code points alone and in three contexts, against the reference.
TEST(Nfc, CodePointsMatchTheReference) {
  const auto file = forge::testing::data_json("unicode_digests.json");
  EXPECT_EQ(nfc_digest(forge::testing::sample_code_points()),
            file.find("nfc_sample")->as_string());
  if (!forge::testing::kSanitized) {
    EXPECT_EQ(nfc_digest(forge::testing::all_code_points()),
              file.find("nfc")->as_string());
  }
}

}  // namespace
