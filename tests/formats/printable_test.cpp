#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <forge/formats/model_config.hpp>
#include <forge/formats/printable.hpp>
#include <forge/formats/safetensors.hpp>
#include <random>
#include <string>
#include <vector>

namespace {

using forge::formats::parse_json;
using forge::formats::parse_model_config;
using forge::formats::parse_safetensors;
using forge::formats::ParseError;
using forge::formats::printable;

TEST(Printable, EscapesWhatATerminalWouldRead) {
  EXPECT_EQ(printable("model.layers.0.weight"), "model.layers.0.weight");
  EXPECT_EQ(printable(std::string("\x1b[2J\x07\0\n\r\t\x7f", 10)),
            "\\x1b[2J\\x07\\x00\\x0a\\x0d\\x09\\x7f");
  EXPECT_EQ(printable("a\\x1b"), "a\\\\x1b");
  // C1 (U+009B is CSI), bidirectional override, line separator.
  EXPECT_EQ(printable("\xc2\x9b\xe2\x80\xae\xe2\x80\xa8"),
            "\\u009b\\u202e\\u2028");
  EXPECT_EQ(printable("\xc3\xa9\xe2\x82\xac\xf0\x9d\x84\x9e\xc2\xa0"),
            "\xc3\xa9\xe2\x82\xac\xf0\x9d\x84\x9e\xc2\xa0");
}

TEST(Printable, EscapesInvalidUtf8ByteByByte) {
  EXPECT_EQ(printable("\xff\x80"), "\\xff\\x80");
  EXPECT_EQ(printable("\xc0\xaf"), "\\xc0\\xaf");
  EXPECT_EQ(printable("\xe2\x82"), "\\xe2\\x82");
  EXPECT_EQ(printable("\xed\xa0\x80"), "\\xed\\xa0\\x80");
  EXPECT_EQ(printable("\xf4\x90\x80\x80"), "\\xf4\\x90\\x80\\x80");
  EXPECT_EQ(printable("\xc3("), "\\xc3(");
}

TEST(Printable, CutsOnACharacterBoundary) {
  EXPECT_EQ(printable("abcd", 4), "abcd");
  EXPECT_EQ(printable("abcde", 4), "abcd...");
  EXPECT_EQ(printable("abc\xe2\x82\xac", 4), "abc...");
  EXPECT_EQ(printable("abc\xe2\x82\xac", 6), "abc\xe2\x82\xac");
  EXPECT_EQ(printable("a", 0), "...");
  EXPECT_EQ(printable("", 0), "");
  EXPECT_EQ(printable(std::string(1000, 'k')), std::string(64, 'k') + "...");
}

// The output is always valid UTF-8 without control bytes: the JSON parser
// accepts it inside a string once quotes and backslashes are escaped.
TEST(Printable, OutputIsAlwaysSafe) {
  std::mt19937_64 rng(0x9E57);
  for (int i = 0; i < 20000; ++i) {
    std::string in(rng() % 24, '\0');
    for (char& c : in) {
      c = static_cast<char>(rng() % 3 == 0 ? rng() : 0xC0 + rng() % 0x40);
    }
    const std::string out = printable(in, rng() % 24);
    std::string quoted = "\"";
    for (const char c : out) {
      if (c == '"' || c == '\\') quoted += '\\';
      quoted += c;
    }
    ASSERT_NO_THROW(parse_json(quoted + "\"")) << i;
    ASSERT_EQ(out.find('\x7f'), std::string::npos) << i;
  }
}

std::string config_error(const std::string& extra) {
  try {
    parse_model_config("{\"architectures\":[\"Qwen2ForCausalLM\"]," + extra +
                       "}");
  } catch (const ParseError& e) {
    return e.what();
  }
  return "no error";
}

std::string header_error(const std::string& header) {
  std::vector<std::byte> file(8 + header.size());
  const std::uint64_t length = header.size();
  std::memcpy(file.data(), &length, 8);
  std::memcpy(file.data() + 8, header.data(), header.size());
  try {
    parse_safetensors(file);
  } catch (const ParseError& e) {
    return e.what();
  }
  return "no error";
}

// Escapes, BEL and NUL written as JSON escapes, and a very long name.
const std::string kHostile =
    "\\u001b]0;x\\u0007\\u0000" + std::string(5000, 'A');

void expect_safe(const std::string& message) {
  EXPECT_LT(message.size(), 300u) << message.size();
  for (const char c : message) {
    ASSERT_GE(static_cast<unsigned char>(c), 0x20) << message;
  }
  EXPECT_NE(message.find("\\x1b]0;x\\x07\\x00AAA"), std::string::npos)
      << message;
}

TEST(Printable, FileTextInErrorsIsEscaped) {
  expect_safe(config_error("\"model_type\":\"" + kHostile + "\""));
  expect_safe(config_error("\"model_type\":\"qwen2\",\"hidden_act\":[\"" +
                           kHostile + "\"]"));
  expect_safe(header_error("{\"" + kHostile + "\":1}"));
  expect_safe(header_error("{\"__metadata__\":{\"" + kHostile + "\":1}}"));
  expect_safe(header_error("{\"t\":{\"dtype\":\"" + kHostile +
                           "\",\"shape\":[],\"data_offsets\":[0,0]}}"));
  const std::string t = "\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":";
  expect_safe(header_error("{\"" + kHostile + t + "[4,4]}}"));  // outside
}

}  // namespace
