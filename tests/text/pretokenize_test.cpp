#include "pretokenize.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "test_util.hpp"
#include "unicode.hpp"

namespace {

using forge::text::detail::split_piece_end;

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> pieces;
  for (std::size_t pos = 0; pos < s.size();) {
    const std::size_t end = split_piece_end(s, pos);
    pieces.push_back(s.substr(pos, end - pos));
    pos = end;
  }
  return pieces;
}

using V = std::vector<std::string>;

TEST(Split, NumbersAreSingle) {
  EXPECT_EQ(split("1234567"), (V{"1", "2", "3", "4", "5", "6", "7"}));
  EXPECT_EQ(split("x=10"), (V{"x", "=", "1", "0"}));
}

TEST(Split, Contractions) {
  EXPECT_EQ(split("I'm you'RE it'S"),
            (V{"I", "'m", " you", "'RE", " it", "'S"}));
  // Long s folds to s. Only a following letter shows it: without the fold the
  // letter alternative takes the whole of it.
  EXPECT_EQ(split("can'\xC5\xBF"), (V{"can", "'\xC5\xBF"}));
  EXPECT_EQ(split("can'\xC5\xBFx"), (V{"can", "'\xC5\xBF", "x"}));
  EXPECT_EQ(split("'r"), (V{"'r"}));
  EXPECT_EQ(split("'st"), (V{"'s", "t"}));
}

TEST(Split, OnePunctuationLeadsAWord) {
  EXPECT_EQ(split(" hello, world"), (V{" hello", ",", " world"}));
  EXPECT_EQ(split("(a)"), (V{"(a", ")"}));
  EXPECT_EQ(split("!!a"), (V{"!!", "a"}));
  EXPECT_EQ(split("\na"), (V{"\n", "a"}));
  EXPECT_EQ(split(" ?\r\n\n x"), (V{" ?\r\n\n", " x"}));
}

TEST(Split, WhiteSpaceBacktracks) {
  EXPECT_EQ(split("a   b"), (V{"a", "  ", " b"}));
  EXPECT_EQ(split("a   "), (V{"a", "   "}));
  EXPECT_EQ(split("a  1"), (V{"a", " ", " ", "1"}));
  EXPECT_EQ(split("a \n  b"), (V{"a", " \n", " ", " b"}));
  EXPECT_EQ(split("\t\n \n \tx"), (V{"\t\n \n", " ", "\tx"}));
  // Only U+0020 is taken along by punctuation (" ?"); any space leads a word.
  EXPECT_EQ(split("\xE3\x80\x80\xE3\x80\x80."),
            (V{"\xE3\x80\x80", "\xE3\x80\x80", "."}));
  EXPECT_EQ(split("\xE3\x80\x80\xE3\x80\x80x"),
            (V{"\xE3\x80\x80", "\xE3\x80\x80x"}));
}

std::string split_digest(const std::vector<char32_t>& code_points) {
  forge::testing::Digest digest;
  std::string lengths;
  for (const char32_t c : code_points) {
    std::string ch;
    forge::text::detail::append_utf8(ch, c);
    for (const std::string& s : {ch, "a" + ch + "b", " " + ch + " ",
                                 "'" + ch + "a", "1" + ch + "!", "  " + ch}) {
      lengths.clear();
      for (std::size_t pos = 0; pos < s.size();) {
        const std::size_t end = split_piece_end(s, pos);
        lengths.push_back(static_cast<char>(end - pos));
        pos = end;
      }
      digest.add(lengths);
    }
  }
  return digest.hex();
}

// Piece lengths around code points, against the reference's Split.
TEST(Split, CodePointsMatchTheReference) {
  const auto file = forge::testing::data_json("unicode_digests.json");
  EXPECT_EQ(split_digest(forge::testing::sample_code_points()),
            file.find("split_sample")->as_string());
  if (!forge::testing::kSanitized) {
    EXPECT_EQ(split_digest(forge::testing::all_code_points()),
              file.find("split")->as_string());
  }
}

}  // namespace
