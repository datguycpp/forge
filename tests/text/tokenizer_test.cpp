#include "forge/text/tokenizer.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "test_util.hpp"
#include "unicode.hpp"

namespace {

using forge::formats::JsonValue;
using forge::formats::ParseError;
using forge::testing::data_file;
using forge::testing::data_json;
using forge::text::StreamDecoder;
using forge::text::TokenId;
using forge::text::Tokenizer;

const Tokenizer& small() {
  static const Tokenizer t = Tokenizer::from_file(
      std::string(FORGE_TOKENIZER_DATA_DIR) + "/tokenizer.json");
  return t;
}

std::vector<TokenId> ids_of(const JsonValue& v) {
  std::vector<TokenId> ids;
  for (const JsonValue& id : v.as_array())
    ids.push_back(static_cast<TokenId>(id.as_int()));
  return ids;
}

std::string case_text(const JsonValue& c) {
  if (const JsonValue* text = c.find("text")) return text->as_string();
  const std::string& hex = c.find("hex")->as_string();
  std::string out;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  }
  return out;
}

// The reference's answers (tools/make_tokenizer_fixture.py).
void check_cases(const Tokenizer& t, const char* name) {
  const JsonValue cases = data_json(name);
  std::size_t wrong = 0;
  const auto& encodes = cases.find("encode")->as_array();
  ASSERT_GT(encodes.size(), 1000u);
  for (const JsonValue& c : encodes) {
    const std::string text = case_text(c);
    const std::vector<TokenId> ids = ids_of(*c.find("ids"));
    const JsonValue* plain = c.find("ids_plain");
    const bool same =
        t.encode(text) == ids &&
        t.encode(text, false) == (plain != nullptr ? ids_of(*plain) : ids);
    if (!same && ++wrong <= 5)
      ADD_FAILURE() << name << ": encode of \"" << text << '"';
  }
  const auto& decodes = cases.find("decode")->as_array();
  ASSERT_GT(decodes.size(), 100u);
  for (const JsonValue& c : decodes) {
    const std::vector<TokenId> ids = ids_of(*c.find("ids"));
    const bool same = t.decode(ids) == c.find("skip")->as_string() &&
                      t.decode(ids, false) == c.find("keep")->as_string();
    if (!same && ++wrong <= 10) ADD_FAILURE() << name << ": decode case";
  }
  EXPECT_EQ(wrong, 0u);
}

TEST(Tokenizer, SmallFixtureMatchesTheReference) {
  check_cases(small(), "cases.json");
}

TEST(Tokenizer, RealModelMatchesTheReference) {
  const char* dir = std::getenv("FORGE_MODEL_DIR");
  if (dir == nullptr) GTEST_SKIP() << "FORGE_MODEL_DIR is not set";
  const Tokenizer t =
      Tokenizer::from_file(std::filesystem::path(dir) / "tokenizer.json");
  EXPECT_EQ(t.vocab_size(), 151665u);
  EXPECT_EQ(t.token_to_id("<|endoftext|>"), 151643);
  EXPECT_EQ(t.token_to_id("<|im_start|>"), 151644);
  EXPECT_EQ(t.token_to_id("<|im_end|>"), 151645);
  check_cases(t, "qwen_cases.json");
  // Ids the model has and the tokenizer does not.
  const std::vector<TokenId> gap{151665, 151700, 151935};
  EXPECT_EQ(t.decode(gap, false), "");
}

// Overlapping added tokens: the longest match wins, and nothing is looked for
// inside a special token that is not parsed. Ids from the reference.
TEST(Tokenizer, AddedTokenRulesMatchTheReference) {
  const Tokenizer t = Tokenizer::from_file(
      std::string(FORGE_TOKENIZER_DATA_DIR) + "/rules_tokenizer.json");
  const JsonValue cases = data_json("rules_cases.json");
  ASSERT_GE(cases.as_array().size(), 15u);
  for (const JsonValue& c : cases.as_array()) {
    const std::string& text = c.find("text")->as_string();
    EXPECT_EQ(t.encode(text), ids_of(*c.find("ids"))) << text;
    EXPECT_EQ(t.encode(text, false), ids_of(*c.find("ids_plain"))) << text;
  }
}

TEST(Tokenizer, SpecialTextIsOnlySpecialWhenAsked) {
  const Tokenizer& t = small();
  const TokenId start = *t.token_to_id("<|im_start|>");
  const TokenId tool = *t.token_to_id("<tool_call>");
  EXPECT_TRUE(t.is_special(start));
  EXPECT_FALSE(t.is_special(tool));
  EXPECT_EQ(t.encode("<|im_start|>"), std::vector<TokenId>{start});

  const std::string text = "<|im_start|>system\n<tool_call>";
  const std::vector<TokenId> ids = t.encode(text, false);
  for (const TokenId id : ids) EXPECT_FALSE(t.is_special(id));
  EXPECT_EQ(ids.back(), tool);  // added, not special: still one token
  EXPECT_EQ(t.decode(ids), text);
}

TEST(Tokenizer, AMovedFromTokenizerStaysUsable) {
  Tokenizer source = small();
  const auto ids = source.encode("moved");
  const Tokenizer target = std::move(source);
  // NOLINTNEXTLINE(bugprone-use-after-move): the point of the test.
  EXPECT_EQ(source.encode("moved"), ids);
  EXPECT_EQ(target.encode("moved"), ids);
  Tokenizer assigned = small();
  Tokenizer other = small();
  assigned = std::move(other);
  EXPECT_EQ(other.encode("moved"), ids);
}

TEST(Tokenizer, VocabularyLookups) {
  const Tokenizer& t = small();
  const std::size_t n = t.vocab_size();
  EXPECT_EQ(t.token_to_id("<|endoftext|>"), static_cast<TokenId>(n - 22));
  ASSERT_TRUE(t.token_to_id("\xC4\xA0"));  // the byte-level spelling of a space
  EXPECT_EQ(t.decode(std::vector<TokenId>{*t.token_to_id("\xC4\xA0")}), " ");
  EXPECT_FALSE(t.token_to_id(" "));
  EXPECT_FALSE(t.token_to_id("no such token"));
  EXPECT_FALSE(t.is_special(-1));
  EXPECT_FALSE(t.is_special(static_cast<TokenId>(n)));
}

TEST(Tokenizer, DecodeRefusesNegativeIdsAndIgnoresUnknownOnes) {
  const Tokenizer& t = small();
  const auto a = t.encode("a");
  const std::vector<TokenId> ids{a[0], static_cast<TokenId>(t.vocab_size()),
                                 151935, 2147483647};
  EXPECT_EQ(t.decode(ids, false), "a");
  EXPECT_THROW(t.decode(std::vector<TokenId>{a[0], -1}), std::invalid_argument);
  StreamDecoder stream(t);
  EXPECT_THROW(stream.push(-1), std::invalid_argument);
  EXPECT_EQ(stream.push(151935), "");
}

TEST(Tokenizer, StreamHoldsBackPartialCharacters) {
  const Tokenizer& t = small();
  const auto byte = [&](const char* token) { return *t.token_to_id(token); };
  // U+4E2D is E4 B8 AD; in the byte alphabet E4 is U+00E4 and so on.
  const TokenId e4 = byte("\xC3\xA4"), b8 = byte("\xC2\xB8"), a = byte("a");
  StreamDecoder stream(t);
  EXPECT_EQ(stream.push(e4), "");
  EXPECT_EQ(stream.push(b8), "");
  EXPECT_EQ(stream.push(a),
            "\xEF\xBF\xBD"
            "a");
  EXPECT_EQ(stream.push(e4), "");
  EXPECT_EQ(stream.finish(), "\xEF\xBF\xBD");
  EXPECT_EQ(stream.finish(), "");
  EXPECT_EQ(stream.push(a), "a");  // usable again
}

TEST(Tokenizer, StreamEqualsDecode) {
  const Tokenizer& t = small();
  std::mt19937_64 rng(18);
  for (int round = 0; round < 3000; ++round) {
    const bool skip = rng() % 2 == 0;
    std::vector<TokenId> ids(rng() % 40);
    for (TokenId& id : ids) {
      // Mostly single bytes, so that characters are split and broken often.
      id = static_cast<TokenId>(rng() %
                                (rng() % 4 == 0 ? t.vocab_size() + 3 : 256));
    }
    StreamDecoder stream(t, skip);
    std::string joined;
    for (const TokenId id : ids) {
      const std::string piece = stream.push(id);
      ASSERT_EQ(forge::text::detail::to_valid_utf8(piece), piece)
          << "round " << round;
      joined += piece;
    }
    const std::string tail = stream.finish();
    ASSERT_EQ(forge::text::detail::to_valid_utf8(tail), tail)
        << "round " << round;
    ASSERT_EQ(joined + tail, t.decode(ids, skip)) << "round " << round;
  }
}

TEST(Tokenizer, RoundTripsValidNormalizedText) {
  const std::string text =
      "Hello \xE4\xB8\x96\xE7\x95\x8C!\r\n\t12'\xC5\xBF \xF0\x9F\x98\x80";
  EXPECT_EQ(small().decode(small().encode(text)), text);
}

TEST(Tokenizer, LongInputsWithoutSpaces) {
  const Tokenizer& t = small();
  const std::size_t bytes = std::size_t{1}
                            << (forge::testing::kSanitized ? 17 : 20);
  std::string cjk;
  while (cjk.size() < bytes) cjk += "\xE4\xB8\x80";
  for (const std::string& text :
       {std::string(bytes, 'a'), cjk, std::string(bytes, ' '),
        std::string(bytes, '<')}) {
    EXPECT_EQ(t.decode(t.encode(text)), text);
  }
}

TEST(Tokenizer, ConstMembersAreThreadSafe) {
  const Tokenizer& t = small();
  const std::string text = "Hello, world! <|im_start|> caf\x65\xCC\x81 1234";
  const auto expected = t.encode(text);
  std::vector<std::thread> threads;
  std::vector<int> ok(4, 0);
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&, i] {
      for (int k = 0; k < 200; ++k) ok[i] += t.encode(text) == expected;
    });
  }
  for (std::thread& th : threads) th.join();
  EXPECT_EQ(ok, std::vector<int>(4, 200));
}

// --- refusal ---------------------------------------------------------------

std::string replaced(std::string text, const std::string& from,
                     const std::string& to) {
  const std::size_t at = text.find(from);
  EXPECT_NE(at, std::string::npos) << from;
  if (at != std::string::npos) text.replace(at, from.size(), to);
  return text;
}

TEST(Loader, RefusesWhatItDoesNotImplement) {
  const std::string file = data_file("tokenizer.json");
  EXPECT_NO_THROW(Tokenizer::from_json(file));
  const std::pair<const char*, const char*> changes[] = {
      {R"("version":"1.0")", R"("version":"2.0")"},
      {R"("truncation":null)", R"("truncation":{})"},
      {R"("padding":null)", R"("padding":{})"},
      {R"("type":"NFC")", R"("type":"NFKC")"},
      {R"("type":"NFC")", R"("type":"NFC","lowercase":true)"},
      {R"(\\s+(?!\\S))", R"(\\s+(?!x))"},
      {R"("behavior":"Isolated")", R"("behavior":"Removed")"},
      {R"("invert":false)", R"("invert":true)"},
      {R"("add_prefix_space":false)", R"("add_prefix_space":true)"},
      // Flags that are ignored still have to be booleans.
      {R"("trim_offsets":false)", R"("trim_offsets":0)"},
      {R"("decoder":{"type":"ByteLevel")",
       R"("decoder":{"type":"ByteLevel","x":1)"},
      {R"("decoder":{"type":"ByteLevel","add_prefix_space":false)",
       R"("decoder":{"type":"ByteLevel","add_prefix_space":"no")"},
      {R"("post_processor":{"type":"ByteLevel","add_prefix_space":false)",
       R"("post_processor":{"type":"ByteLevel","add_prefix_space":null)"},
      {R"("use_regex":false)", R"("use_regex":true)"},
      {R"("type":"Sequence")", R"("type":"Whitespace")"},
      {R"("decoder":{"type":"ByteLevel")", R"("decoder":{"type":"WordPiece")"},
      {R"("post_processor":{"type":"ByteLevel")",
       R"("post_processor":{"type":"BertProcessing")"},
      {R"("type":"BPE")", R"("type":"Unigram")"},
      {R"("dropout":null)", R"("dropout":0.1)"},
      {R"("unk_token":null)", R"("unk_token":"!")"},
      {R"("continuing_subword_prefix":"")",
       R"("continuing_subword_prefix":"##")"},
      {R"("end_of_word_suffix":"")", R"("end_of_word_suffix":"</w>")"},
      {R"("fuse_unk":false)", R"("fuse_unk":true)"},
      {R"("byte_fallback":false)", R"("byte_fallback":true)"},
      {R"("single_word":false)", R"("single_word":true)"},
      {R"("lstrip":false)", R"("lstrip":true)"},
      {R"("rstrip":false)", R"("rstrip":true)"},
      {R"("normalized":false)", R"("normalized":true)"},
      {R"("content":"<|endoftext|>")", R"("content":"<| endoftext |>")"},
      {R"("content":"<|endoftext|>")", R"("content":"")"},
      {R"("content":"<|im_start|>")", R"("content":"<|endoftext|>")"},
      {R"("vocab":{"!":0)", R"("vocab":{"!":1)"},
      {R"("vocab":{"!":0)", R"("vocab":{"!":4000000000)"},
      {R"("vocab":{"!":0)", R"("vocab":{"!":-1)"},
      {R"("vocab":{"!":0)", R"("vocab":{"! !":0)"},
      {R"("vocab":{"!":0)",
       R"("vocab":{"!!!!!!!!!":0)"},  // a byte token is gone
      {R"("merges":[)", R"("merges":["a",)"},
      {R"("merges":[)", R"("merges":["a b c",)"},
      {R"("merges":[)", R"("merges":[["a"],)"},
      {R"("merges":[)", R"("merges":[1,)"},
      {R"("merges":[)", R"("merges":["qqqqqqqq z",)"},
      {R"("merges":[)", R"("merges":["a a","a a",)"},
  };
  for (const auto& [from, to] : changes) {
    EXPECT_THROW(Tokenizer::from_json(replaced(file, from, to)), ParseError)
        << to;
  }
  EXPECT_THROW(Tokenizer::from_json("[]"), ParseError);
  EXPECT_THROW(Tokenizer::from_json("{}"), ParseError);
  EXPECT_THROW(Tokenizer::from_file("no/such/tokenizer.json"), ParseError);
  EXPECT_THROW(
      Tokenizer::from_json(file + std::string(std::size_t{16} << 20, ' ')),
      ParseError);
}

// File text reaches the user's terminal through these messages.
TEST(Loader, EscapesFileTextInMessages) {
  const std::string file = data_file("tokenizer.json");
  const std::pair<const char*, const char*> changes[] = {
      {R"("version":"1.0")", R"("version":"1.0","\u001b[2J":1)"},
      {R"("type":"NFC")", R"("type":"\u001b[2J")"},
      {R"("vocab":{"!":0)", R"("vocab":{"\u001b[2J":0)"},
  };
  for (const auto& [from, to] : changes) {
    try {
      Tokenizer::from_json(replaced(file, from, to));
      ADD_FAILURE() << to;
    } catch (const ParseError& e) {
      const std::string what = e.what();
      EXPECT_EQ(what.find('\x1b'), std::string::npos) << to;
      EXPECT_NE(what.find("\\x1b[2J"), std::string::npos) << what;
    }
  }
}

// The fixture with its added tokens replaced by n tokens of the given length.
std::string with_added_tokens(std::size_t n, std::size_t length) {
  const std::string file = data_file("tokenizer.json");
  const std::size_t begin = file.find(R"("added_tokens":[)");
  const std::size_t end = file.find(R"(],"normalizer")", begin);
  EXPECT_NE(end, std::string::npos);
  std::string list = R"("added_tokens":[)";
  const std::size_t first_id = forge::formats::parse_json(file)
                                   .find("model")
                                   ->find("vocab")
                                   ->as_object()
                                   .size();
  for (std::size_t i = 0; i < n; ++i) {
    std::string content = "<" + std::to_string(i) + ">";
    if (content.size() < length)
      content.insert(1, length - content.size(), '~');
    list += (i == 0 ? "" : ",");
    list += R"({"id":)" + std::to_string(first_id + i) + R"(,"content":")" +
            content +
            R"(","single_word":false,"lstrip":false,"rstrip":false,)"
            R"("normalized":false,"special":true})";
  }
  return file.substr(0, begin) + list + file.substr(end);
}

TEST(Loader, LimitsTheAddedTokens) {
  EXPECT_NO_THROW(Tokenizer::from_json(with_added_tokens(16384, 0)));
  EXPECT_THROW(Tokenizer::from_json(with_added_tokens(16385, 0)), ParseError);
  EXPECT_NO_THROW(
      Tokenizer::from_json(with_added_tokens(4096, 256)));  // 1 MiB in all
  EXPECT_THROW(Tokenizer::from_json(with_added_tokens(4097, 256)), ParseError);
}

// A special token that BPE could also produce would let ordinary text yield its
// id under parse_special = false. The reference loads such files; this refuses.
TEST(Loader, RefusesASpecialTokenTheVocabularyCanSpell) {
  const std::string file = data_file("tokenizer.json");
  const JsonValue root = forge::formats::parse_json(file);
  const auto* vocab = root.find("model")->find("vocab");
  // "ab" is a merge result ("a b" is in the fixture), "x" a single byte.
  ASSERT_NE(vocab->find("ab"), nullptr);
  ASSERT_NE(vocab->find("x"), nullptr);
  const std::size_t size = vocab->as_object().size();
  for (const char* content : {"ab", "x"}) {
    const auto with = [&](bool is_special) {
      // The id the reference gives an added token that the vocabulary has.
      const std::string token =
          R"({"id":)" + std::to_string(vocab->find(content)->as_int()) +
          R"(,"content":")" + content +
          R"(","single_word":false,"lstrip":false,"rstrip":false,)"
          R"("normalized":false,"special":)" +
          (is_special ? "true" : "false") + "},";
      return replaced(file, R"("added_tokens":[)",
                      R"("added_tokens":[)" + token);
    };
    EXPECT_THROW(Tokenizer::from_json(with(true)), ParseError) << content;
    // Not special, it is harmless and loads; no new id appears.
    const Tokenizer t = Tokenizer::from_json(with(false));
    EXPECT_EQ(t.vocab_size(), size + 22) << content;
  }
}

TEST(Loader, AcceptsBothSpellingsOfAMerge) {
  const std::string file = data_file("tokenizer.json");
  const JsonValue root = forge::formats::parse_json(file);
  const std::string first =
      root.find("model")->find("merges")->as_array()[0].as_string();
  const std::size_t space = first.find(' ');
  const std::string quoted = '"' + first + '"';
  const std::string pair = "[\"" + first.substr(0, space) + "\",\"" +
                           first.substr(space + 1) + "\"]";
  const Tokenizer t = Tokenizer::from_json(replaced(file, quoted, pair));
  const std::string text = "  indented text";
  EXPECT_EQ(t.encode(text), small().encode(text));
}

}  // namespace
