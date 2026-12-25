// Seeded mutation fuzzing of the loader and the encoder. Run under ASan/UBSan;
// FORGE_FUZZ_ITERATIONS raises the counts.
#include <gtest/gtest.h>

#include <random>
#include <string>
#include <vector>

#include "forge/formats/json.hpp"
#include "forge/text/tokenizer.hpp"
#include "formats/mutate.hpp"
#include "test_util.hpp"
#include "unicode.hpp"

namespace {

using forge::formats::ParseError;
using forge::text::TokenId;
using forge::text::Tokenizer;

// The fixture's structure with only the byte tokens and a few merges, so that a
// mutation is likely to hit something that matters and a load is cheap.
std::string tiny_file() {
  std::string vocab;
  int id = 0;
  char32_t extra = 0x100;
  for (int b = 0; b < 256; ++b) {
    const bool printable =
        (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    std::string token;
    forge::text::detail::append_utf8(
        token, printable ? static_cast<char32_t>(b) : extra++);
    if (token == "\"" || token == "\\") token.insert(0, "\\");
    vocab += "\"" + token + "\":" + std::to_string(id++) + ",";
  }
  vocab += R"("ab":256,"abc":257,"<tool_call>":258)";
  return R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[)"
         R"({"id":258,"content":"<tool_call>","single_word":false,"lstrip":false,)"
         R"("rstrip":false,"normalized":false,"special":false},)"
         R"({"id":259,"content":"<|end|>","single_word":false,"lstrip":false,)"
         R"("rstrip":false,"normalized":false,"special":true}],)"
         R"("normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
         R"({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},)"
         R"("behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,)"
         R"("trim_offsets":false,"use_regex":false}]},"post_processor":null,)"
         R"("decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{)" +
         vocab + R"(},"merges":["a b",["ab","c"]]}})";
}

// A loaded tokenizer must work, whatever the file said.
void exercise(const Tokenizer& t, std::mt19937_64& rng) {
  std::string text = "ab abc <tool_call><|end|> 12's\n";
  for (std::size_t i = rng() % 16; i > 0; --i)
    text.push_back(static_cast<char>(rng()));
  for (const bool parse_special : {true, false}) {
    for (const TokenId id : t.encode(text, parse_special)) {
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<std::size_t>(id), t.vocab_size());
      // The injection boundary holds for every file that loads.
      if (!parse_special) {
        ASSERT_FALSE(t.is_special(id)) << text;
      }
    }
  }
  t.decode(t.encode(text), false);
}

TEST(TokenizerFuzz, MutatedFilesLoadOrAreRefused) {
  const std::vector<std::string> seeds{tiny_file()};
  std::mt19937_64 rng(1812);
  ASSERT_NO_THROW(Tokenizer::from_json(seeds[0]));
  std::size_t loaded = 0, refused = 0;
  const std::uint64_t iterations = forge::testing::fuzz_iterations(1500);
  for (std::uint64_t i = 0; i < iterations; ++i) {
    const std::string file = forge::testing::mutate(seeds, rng);
    try {
      const Tokenizer t = Tokenizer::from_json(file);
      ++loaded;
      exercise(t, rng);
    } catch (const ParseError&) {
      ++refused;
    }
    // Anything else escapes and fails the test.
  }
  EXPECT_EQ(loaded + refused, iterations);
  EXPECT_GT(loaded, 0u);
  EXPECT_GT(refused, 0u);
}

TEST(TokenizerFuzz, RandomBytesEncodeLikeTheirReplacement) {
  const Tokenizer t = Tokenizer::from_file(
      std::string(FORGE_TOKENIZER_DATA_DIR) + "/tokenizer.json");
  std::mt19937_64 rng(1813);
  const char* const kPieces[] = {
      "<|im_start|>", "<|im_", "|>",       "'",    " ",        "\r\n",
      "e\xCC\x81",    "\xCC",  "\xED\xA0", "\xF0", "\xE1\x84", "12"};
  const std::uint64_t iterations = forge::testing::fuzz_iterations(3000);
  for (std::uint64_t i = 0; i < iterations; ++i) {
    std::string text;
    for (std::size_t n = rng() % 12; n > 0; --n) {
      if (rng() % 2 == 0) {
        text += kPieces[rng() % std::size(kPieces)];
      } else {
        text.push_back(static_cast<char>(rng()));
      }
    }
    const bool parse_special = rng() % 2 == 0;
    const auto ids = t.encode(text, parse_special);
    ASSERT_EQ(
        ids, t.encode(forge::text::detail::to_valid_utf8(text), parse_special));
    // Encoding normalizes, so one decode is a fixed point of the round trip.
    const std::string once = t.decode(ids, false);
    ASSERT_EQ(t.decode(t.encode(once, parse_special), false), once)
        << "iteration " << i;
  }
}

}  // namespace
