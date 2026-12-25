#include <gtest/gtest.h>
#include <unistd.h>

#include <cfloat>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "mutate.hpp"

namespace {

using forge::formats::JsonLimits;
using forge::formats::JsonValue;
using forge::formats::parse_json;
using forge::formats::ParseError;
using forge::formats::read_text_file;
using Kind = JsonValue::Kind;

std::string nested(std::size_t depth) {
  return std::string(depth, '[') + std::string(depth, ']');
}

// JSONTestSuite naming: y_ must parse, n_ must be rejected, i_ is left open
// by RFC 8259 and the choice made here is pinned.
struct Case {
  const char* name;
  std::string text;
};

TEST(Json, AcceptsValidDocuments) {
  const std::vector<Case> cases = {
      {"y_structure_lonely_null", "null"},
      {"y_structure_lonely_true", "true"},
      {"y_structure_lonely_false", "false"},
      {"y_structure_lonely_int", "42"},
      {"y_structure_lonely_string", "\"asd\""},
      {"y_structure_whitespace", " \t\r\n[] \t\r\n"},
      {"y_array_empty", "[]"},
      {"y_array_nested", "[[],[[]],[1,[2,[3]]]]"},
      {"y_array_heterogeneous", "[null,1,\"1\",{}]"},
      {"y_object_empty", "{}"},
      {"y_object_empty_key", "{\"\":0}"},
      {"y_object_basic", "{\"a\":1,\"b\":[true],\"c\":{\"a\":2}}"},
      {"y_object_nul_keys_differ", "{\"a\\u0000b\":1,\"a\\u0000c\":2}"},
      {"y_number_zero", "0"},
      {"y_number_negative_zero", "-0"},
      {"y_number_negative", "-123"},
      {"y_number_fraction", "1.25"},
      {"y_number_exponent", "1E22"},
      {"y_number_exponent_signs", "[1e+2,1e-2,0e0,-0.0E-0]"},
      {"y_number_leading_zero_in_exponent", "1e005"},
      {"y_string_escapes", "\"\\\" \\\\ \\/ \\b \\f \\n \\r \\t\""},
      {"y_string_unicode_escape", "\"\\u0061\\u30af\\u30EA\""},
      {"y_string_surrogate_pair", "\"\\uD834\\uDd1e\""},
      {"y_string_escaped_control", "\"\\u0012\""},
      {"y_string_utf8_2_3_4", "\"\xc3\xa9\xe2\x82\xac\xf0\x9d\x84\x9e\""},
      {"y_string_del", "\"\x7f\""},
      {"y_string_noncharacter", "\"\\uFFFF\""},
      {"y_string_utf8_boundaries",
       "\"\xc2\x80\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80\xf0\x90\x80\x80"
       "\xf4\x8f\xbf\xbf\""},
  };
  for (const Case& c : cases) {
    EXPECT_NO_THROW(parse_json(c.text)) << c.name;
  }
}

TEST(Json, RejectsInvalidDocuments) {
  const std::vector<Case> cases = {
      {"n_structure_no_data", ""},
      {"n_structure_only_space", "   "},
      {"n_structure_utf8_bom", "\xef\xbb\xbf{}"},
      {"n_structure_trailing_data", "[1] x"},
      {"n_structure_two_values", "1 2"},
      {"n_structure_double_array", "[][]"},
      {"n_structure_close_unopened", "1]"},
      {"n_structure_trailing_nul", std::string("{}\0", 3)},
      {"n_structure_line_comment", "{}//x"},
      {"n_structure_block_comment", "[/*x*/]"},
      {"n_structure_hash_comment", "{\"a\":1}#"},
      {"n_structure_formfeed", "[\f]"},
      {"n_structure_unclosed_array", "[1"},
      {"n_structure_unclosed_object", "{\"a\":1"},
      {"n_array_trailing_comma", "[1,]"},
      {"n_array_leading_comma", "[,1]"},
      {"n_array_double_comma", "[1,,2]"},
      {"n_array_missing_comma", "[1 2]"},
      {"n_array_colon", "[1:2]"},
      {"n_object_trailing_comma", "{\"a\":1,}"},
      {"n_object_missing_colon", "{\"a\" 1}"},
      {"n_object_missing_value", "{\"a\":}"},
      {"n_object_single_quote", "{'a':1}"},
      {"n_object_unquoted_key", "{a:1}"},
      {"n_object_number_key", "{1:1}"},
      {"n_object_duplicate_key", "{\"a\":1,\"a\":2}"},
      {"n_object_duplicate_key_apart", "{\"a\":1,\"b\":2,\"a\":1}"},
      {"n_object_duplicate_after_unescape", "{\"a\":1,\"\\u0061\":2}"},
      {"n_object_duplicate_nested", "{\"x\":[{\"k\":1,\"k\":1}]}"},
      {"n_literal_capital", "True"},
      {"n_literal_short", "nul"},
      {"n_number_nan", "NaN"},
      {"n_number_infinity", "Infinity"},
      {"n_number_negative_infinity", "-Infinity"},
      {"n_number_plus", "+1"},
      {"n_number_leading_zero", "01"},
      {"n_number_negative_leading_zero", "-012"},
      {"n_number_double_zero", "00"},
      {"n_number_dot_first", ".5"},
      {"n_number_dot_last", "1."},
      {"n_number_no_fraction", "1.e3"},
      {"n_number_no_exponent", "1e"},
      {"n_number_no_exponent_sign_only", "1e+"},
      {"n_number_minus_only", "-"},
      {"n_number_minus_space", "- 1"},
      {"n_number_hex", "0x10"},
      {"n_string_unterminated", "\"abc"},
      {"n_string_unterminated_escape", "\"abc\\"},
      {"n_string_raw_newline", "\"a\nb\""},
      {"n_string_raw_tab", "\"\t\""},
      {"n_string_raw_nul", std::string("\"a\0b\"", 5)},
      {"n_string_raw_unit_separator", "\"\x1f\""},
      {"n_string_bad_escape", "\"\\x41\""},
      {"n_string_short_unicode", "\"\\u12\""},
      {"n_string_bad_hex", "\"\\u12G4\""},
      {"n_string_lone_high_surrogate", "\"\\uD800\""},
      {"n_string_lone_low_surrogate", "\"\\uDC00\""},
      {"n_string_high_then_text", "\"\\uD800abc\""},
      {"n_string_high_then_high", "\"\\uD800\\uD800\""},
      {"n_string_high_then_bmp", "\"\\uD800\\u0041\""},
      {"n_string_inverted_pair", "\"\\uDd1e\\uD834\""},
      {"n_utf8_lone_continuation", "\"\x80\""},
      {"n_utf8_overlong_2", "\"\xc0\xaf\""},
      {"n_utf8_overlong_c1", "\"\xc1\xbf\""},
      {"n_utf8_overlong_3", "\"\xe0\x9f\xbf\""},
      {"n_utf8_overlong_4", "\"\xf0\x8f\xbf\xbf\""},
      {"n_utf8_surrogate", "\"\xed\xa0\x80\""},
      {"n_utf8_above_max", "\"\xf4\x90\x80\x80\""},
      {"n_utf8_f5", "\"\xf5\x80\x80\x80\""},
      {"n_utf8_ff", "\"\xff\""},
      {"n_utf8_truncated_2", "\"\xc3\""},
      {"n_utf8_truncated_at_end", "\"\xe2\x82"},
      {"n_utf8_bad_third", "\"\xe2\x82\x41\""},
      {"n_utf8_outside_string", "[\xc3\xa9]"},
  };
  for (const Case& c : cases) {
    EXPECT_THROW(parse_json(c.text), ParseError) << c.name;
  }
}

// Every proper prefix of a document is invalid.
TEST(Json, RejectsEveryTruncation) {
  const std::string doc =
      "{\"a\":[1.5e3,true,null,\"\\ud834\\udd1e\xe2\x82\xac\"],\"b\":{}}";
  ASSERT_NO_THROW(parse_json(doc));
  for (std::size_t n = 0; n < doc.size(); ++n) {
    EXPECT_THROW(parse_json(doc.substr(0, n)), ParseError) << n;
  }
}

TEST(Json, ImplementationDefinedChoices) {
  // i_number_huge_exp: parses; no accessor returns infinity.
  const JsonValue huge = parse_json("[1e400,-1e400,1e-400]");
  EXPECT_EQ(huge.as_array()[0].kind(), Kind::Number);
  EXPECT_THROW(huge.as_array()[0].as_double(), ParseError);
  EXPECT_THROW(huge.as_array()[1].as_double(), ParseError);
  EXPECT_THROW(huge.as_array()[0].as_int(), ParseError);
  EXPECT_EQ(huge.as_array()[2].as_double(), 0.0);  // underflow
  // i_number_too_big_int: a finite double, not an int64.
  const JsonValue big = parse_json("100000000000000000000");
  EXPECT_EQ(big.as_double(), 1e20);
  EXPECT_THROW(big.as_int(), ParseError);
}

TEST(Json, Integers) {
  EXPECT_EQ(parse_json("9223372036854775807").as_int(),
            std::numeric_limits<std::int64_t>::max());
  EXPECT_EQ(parse_json("-9223372036854775808").as_int(),
            std::numeric_limits<std::int64_t>::min());
  EXPECT_EQ(parse_json("-0").as_int(), 0);
  EXPECT_THROW(parse_json("9223372036854775808").as_int(), ParseError);
  EXPECT_THROW(parse_json("-9223372036854775809").as_int(), ParseError);
  EXPECT_THROW(parse_json("1.5").as_int(), ParseError);
  EXPECT_THROW(parse_json("1.0").as_int(), ParseError);
  EXPECT_THROW(parse_json("1e3").as_int(), ParseError);
}

TEST(Json, Doubles) {
  EXPECT_EQ(parse_json("1e-06").as_double(), 1e-06);
  EXPECT_EQ(parse_json("1000000.0").as_double(), 1000000.0);
  EXPECT_EQ(parse_json("0.1").as_double(), 0.1);
  EXPECT_EQ(parse_json("-2.5E+2").as_double(), -250.0);
  EXPECT_EQ(parse_json("1.7976931348623157e308").as_double(), DBL_MAX);
  EXPECT_EQ(parse_json("5e-324").as_double(), 4.9406564584124654e-324);
  EXPECT_TRUE(std::signbit(parse_json("-0").as_double()));
  EXPECT_TRUE(std::signbit(parse_json("-0.0").as_double()));
  EXPECT_EQ(parse_json("9007199254740993").as_double(), 9007199254740992.0);
}

TEST(Json, NumbersIgnoreTheProcessLocale) {
  const std::string before = std::setlocale(LC_ALL, nullptr);
  const char* comma = nullptr;
  for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8"}) {
    if (std::setlocale(LC_ALL, name) != nullptr) {
      comma = name;
      break;
    }
  }
  if (comma == nullptr) GTEST_SKIP() << "no comma-decimal locale installed";
  const double v = parse_json("2.5").as_double();
  std::setlocale(LC_ALL, before.c_str());
  EXPECT_EQ(v, 2.5);
}

TEST(Json, DecodesStrings) {
  const JsonValue v = parse_json(
      "\"a\\\"\\\\\\/\\b\\f\\n\\r\\t\\u0000\\u00e9\\u20AC\\uD834\\uDD1E\"");
  const std::string expected(
      "a\"\\/\b\f\n\r\t\0\xc3\xa9\xe2\x82\xac"
      "\xf0\x9d\x84\x9e",
      19);
  EXPECT_EQ(v.as_string(), expected);
}

TEST(Json, ObjectsKeepFileOrderAndFind) {
  const JsonValue v = parse_json("{\"z\":1,\"a\":2,\"m\":{\"k\":null}}");
  const auto& members = v.as_object();
  ASSERT_EQ(members.size(), 3u);
  EXPECT_EQ(members[0].first, "z");
  EXPECT_EQ(members[1].first, "a");
  EXPECT_EQ(members[2].first, "m");
  ASSERT_NE(v.find("a"), nullptr);
  EXPECT_EQ(v.find("a")->as_int(), 2);
  EXPECT_EQ(v.find("z")->as_int(), 1);
  EXPECT_EQ(v.find("m")->find("k")->kind(), Kind::Null);
  EXPECT_EQ(v.find(""), nullptr);
  EXPECT_EQ(v.find("b"), nullptr);
  EXPECT_EQ(v.find("zz"), nullptr);
  EXPECT_EQ(parse_json("{}").find("a"), nullptr);
}

TEST(Json, WrongKindThrows) {
  const JsonValue v = parse_json("[null,true,1,\"s\",[],{}]");
  const auto& a = v.as_array();
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(static_cast<std::size_t>(a[i].kind()), i);
    if (i != 1) EXPECT_THROW(a[i].as_bool(), ParseError);
    if (i != 2) EXPECT_THROW(a[i].as_int(), ParseError);
    if (i != 2) EXPECT_THROW(a[i].as_double(), ParseError);
    if (i != 3) EXPECT_THROW(a[i].as_string(), ParseError);
    if (i != 4) EXPECT_THROW(a[i].as_array(), ParseError);
    if (i != 5) EXPECT_THROW(a[i].as_object(), ParseError);
    if (i != 5) EXPECT_THROW(a[i].find("x"), ParseError);
  }
}

std::string error_of(const std::string& text) {
  try {
    parse_json(text);
  } catch (const ParseError& e) {
    return e.what();
  }
  return "no error";
}

TEST(Json, ErrorsCarryTheByteOffset) {
  EXPECT_NE(error_of("[1,]").find("at byte 3"), std::string::npos);
  EXPECT_NE(error_of("{\"a\":1,\"a\":2}").find("duplicate key at byte 7"),
            std::string::npos);
  EXPECT_NE(error_of("\"ab\x01\"").find("at byte 3"), std::string::npos);
}

TEST(Json, DepthLimit) {
  EXPECT_NO_THROW(parse_json(nested(64)));
  EXPECT_THROW(parse_json(nested(65)), ParseError);
  JsonLimits limits;
  limits.max_depth = 2;
  EXPECT_NO_THROW(parse_json("{\"a\":[1]}", limits));
  EXPECT_THROW(parse_json("{\"a\":[[1]]}", limits), ParseError);
  limits.max_depth = forge::formats::kMaxJsonDepth;
  EXPECT_NO_THROW(parse_json(nested(forge::formats::kMaxJsonDepth), limits));
  limits.max_depth = forge::formats::kMaxJsonDepth + 1;
  EXPECT_THROW(parse_json("1", limits), std::invalid_argument);
}

TEST(Json, HostileNestingDoesNotOverflowTheStack) {
  EXPECT_THROW(parse_json(std::string(1u << 22, '[')), ParseError);
  std::string objects;
  for (int i = 0; i < 100000; ++i) objects += "{\"a\":";
  EXPECT_THROW(parse_json(objects), ParseError);
}

TEST(Json, SizeLimit) {
  JsonLimits limits;
  limits.max_bytes = 4;
  EXPECT_NO_THROW(parse_json("1234", limits));
  EXPECT_THROW(parse_json("12345", limits), ParseError);
  const std::string at_default = "1" + std::string((16u << 20) - 1, ' ');
  EXPECT_NO_THROW(parse_json(at_default));
  EXPECT_THROW(parse_json(at_default + " "), ParseError);
}

// The vocabulary of a real tokenizer.json is one object of this size. A
// quadratic duplicate check or lookup would not finish in the test timeout.
TEST(Json, LargeObjectIsNotQuadratic) {
  constexpr int kKeys = 200000;
  std::string doc = "{";
  for (int i = 0; i < kKeys; ++i) {
    doc += (i ? ",\"k" : "\"k") + std::to_string(i) + "\":" + std::to_string(i);
  }
  const JsonValue v = parse_json(doc + "}");
  ASSERT_EQ(v.as_object().size(), static_cast<std::size_t>(kKeys));
  for (int i = 0; i < kKeys; ++i) {
    ASSERT_EQ(v.find("k" + std::to_string(i))->as_int(), i);
  }
  EXPECT_THROW(parse_json(doc + ",\"k0\":0}"), ParseError);
}

TEST(Json, CopiesShareObjectsSafely) {
  JsonValue copy;
  {
    const JsonValue v = parse_json("{\"a\":{\"b\":\"c\"}}");
    copy = v;
  }
  EXPECT_EQ(copy.find("a")->find("b")->as_string(), "c");
}

TEST(ReadTextFile, ReadsAndRejects) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() /
                       ("forge_json_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string content("{\"a\":1}\0x", 9);
  std::ofstream(dir / "f", std::ios::binary) << content;
  std::ofstream(dir / "empty", std::ios::binary).flush();
  EXPECT_EQ(read_text_file(dir / "f", 9), content);
  EXPECT_EQ(read_text_file(dir / "empty", 0), "");
  EXPECT_THROW(read_text_file(dir / "f", 8), ParseError);
  EXPECT_THROW(read_text_file(dir / "missing", 100), ParseError);
  EXPECT_THROW(read_text_file(dir, 1u << 20), ParseError);
  EXPECT_THROW(read_text_file("/dev/null", 100), ParseError);
  fs::remove_all(dir);
}

// Every input parses or throws ParseError; anything else fails the test
// (and the sanitizers watch the memory).
TEST(JsonFuzz, MutationsParseOrThrowParseError) {
  const std::vector<std::string> seeds = {
      "{\"a\":[1,2.5,-3e-2,true,false,null],\"b\":{\"c\":\"d\\n\\u00e9\"}}",
      "[\"\\ud834\\udd1e\",\"\xc3\xa9\xe2\x82\xac\xf0\x9d\x84\x9e\",\"\"]",
      "{\"x\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}",
      nested(63),
      "  {\"k0\":0,\"k1\":9223372036854775807,\"k2\":[{},[],\"\"]}  "};
  std::mt19937_64 rng(0x17F0);
  const std::uint64_t iterations = forge::testing::fuzz_iterations(40000);
  std::uint64_t accepted = 0;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    const std::string input = forge::testing::mutate(seeds, rng);
    // An exact-size heap copy, so the address sanitizer sees any over-read.
    const std::vector<char> exact(input.begin(), input.end());
    try {
      parse_json(std::string_view(exact.data(), exact.size()));
      ++accepted;
    } catch (const ParseError&) {
    }
  }
  std::printf("json fuzz: %llu iterations, %llu accepted\n",
              static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(accepted));
}

}  // namespace
