#include <gtest/gtest.h>

#include <forge/cli/options.hpp>
#include <vector>

namespace {

using namespace forge::cli;

std::optional<std::string> parse(std::vector<const char*> args, Options& out) {
  return parse_options(args, out);
}

TEST(Options, Accepted) {
  Options o;
  ASSERT_FALSE(parse({"--model",
                      "m",
                      "--prompt",
                      "--greedy",
                      "--system",
                      "s",
                      "--max-tokens",
                      "1",
                      "--temperature",
                      "0",
                      "--top-k",
                      "0",
                      "--top-p",
                      "1",
                      "--repetition-penalty",
                      "1.1e0",
                      "--seed",
                      "18446744073709551615",
                      "--threads",
                      "1024",
                      "--stats",
                      "--print-ids",
                      "--no-cache"},
                     o));
  EXPECT_EQ(o.model, "m");
  EXPECT_EQ(o.prompt, "--greedy") << "the value of a flag is not a flag";
  EXPECT_FALSE(o.greedy);
  EXPECT_EQ(o.max_tokens, 1);
  EXPECT_EQ(o.temperature, 0.0f);
  EXPECT_EQ(o.top_k, 0);
  EXPECT_EQ(o.repetition_penalty, 1.1f);
  EXPECT_EQ(o.seed, ~0ull);
  EXPECT_EQ(o.threads, 1024);
  EXPECT_EQ(o.backend, forge::accelerators::BackendChoice::Auto);
  EXPECT_EQ(o.weights, forge::models::WeightType::Auto);
  EXPECT_TRUE(o.stats && o.print_ids && o.no_cache);

  ASSERT_FALSE(parse({"--model", "m", "--backend", "cpu"}, o));
  EXPECT_EQ(o.backend, forge::accelerators::BackendChoice::Cpu);
  ASSERT_FALSE(parse({"--model", "m", "--backend", "metal"}, o));
  EXPECT_EQ(o.backend, forge::accelerators::BackendChoice::Metal);
  ASSERT_FALSE(parse({"--model", "m", "--backend", "auto"}, o));
  EXPECT_EQ(o.backend, forge::accelerators::BackendChoice::Auto);
  ASSERT_FALSE(parse({"--model", "m", "--backend", "auto", "--no-cache"}, o));
  EXPECT_EQ(o.backend, forge::accelerators::BackendChoice::Auto);
  EXPECT_TRUE(o.no_cache);
  EXPECT_NE(usage_text().find("--backend"), std::string_view::npos);

  for (const auto& [name, want] :
       std::vector<std::pair<const char*, forge::models::WeightType>>{
           {"auto", forge::models::WeightType::Auto},
           {"f32", forge::models::WeightType::F32},
           {"bf16", forge::models::WeightType::BF16},
           {"int8", forge::models::WeightType::Int8},
           {"int4", forge::models::WeightType::Int4}}) {
    ASSERT_FALSE(parse({"--model", "m", "--weights", name}, o)) << name;
    EXPECT_EQ(o.weights, want) << name;
  }
  ASSERT_FALSE(parse({"--model", "m", "--weights", "auto", "--no-cache"}, o));
  ASSERT_FALSE(parse({"--model", "m", "--weights", "f32", "--no-cache"}, o));
  EXPECT_NE(usage_text().find("--weights"), std::string_view::npos);
  EXPECT_NE(usage_text().find("auto"), std::string_view::npos);
  EXPECT_NE(usage_text().find("int8"), std::string_view::npos);
  EXPECT_NE(usage_text().find("int4"), std::string_view::npos);

  ASSERT_FALSE(parse({"--help", "--nonsense"}, o));
  EXPECT_TRUE(o.help);
  ASSERT_FALSE(parse({"--version"}, o));
  EXPECT_TRUE(o.version);
}

TEST(Options, AcceptedEdgeNumbers) {
  const std::vector<std::pair<const char*, float>> temp_ok = {
      {"0", 0.0f},  {"0.0", 0.0f}, {"0e5", 0.0f},  {".5", 0.5f},
      {"1.", 1.0f}, {"1e0", 1.0f}, {"+0.7", 0.7f}, {"1.0", 1.0f},
  };
  for (const auto& [text, want] : temp_ok) {
    Options o;
    ASSERT_FALSE(parse({"--model", "m", "--temperature", text}, o)) << text;
    EXPECT_EQ(o.temperature, want) << text;
  }
  const std::vector<std::pair<const char*, float>> positive_ok = {
      {".5", 0.5f}, {"1.", 1.0f}, {"1e0", 1.0f}, {"+0.7", 0.7f}, {"1.0", 1.0f},
  };
  for (const auto& [text, want] : positive_ok) {
    Options o;
    ASSERT_FALSE(parse({"--model", "m", "--top-p", text}, o)) << text;
    EXPECT_EQ(o.top_p, want) << text;
    ASSERT_FALSE(parse({"--model", "m", "--repetition-penalty", text}, o))
        << text;
    EXPECT_EQ(o.repetition_penalty, want) << text;
  }
}

TEST(Options, Refused) {
  const std::vector<std::vector<const char*>> bad = {
      {},
      {"--prompt", "x"},
      {"--model"},
      {"--model", ""},
      {"--model", "m", "--nope"},
      {"--model", "m", "stray"},
      {"--model=m"},
      {"--model", "m", "--model", "m"},
      {"--model", "m", "--greedy", "--greedy"},
      {"--model", "m", "--raw"},
      {"--model", "m", "--prompt", "p", "--raw", "--system", "s"},
      {"--model", "m", "--prompt", "\xff"},
      {"--model", "m", "--prompt", "\xed\xa0\x80"},
      {"--model", "m", "--system", "a\xc3"},
      {"--model", "m", "--backend"},
      {"--model", "m", "--backend", "gpu"},
      {"--model", "m", "--backend", "cpu", "--backend", "cpu"},
      {"--model", "m", "--backend", "metal", "--no-cache"},
      {"--model", "m", "--weights"},
      {"--model", "m", "--weights", "fp16"},
      {"--model", "m", "--weights", "f32", "--weights", "f32"},
      {"--model", "m", "--weights", "bf16", "--no-cache"},
      {"--model", "m", "--weights", "int8", "--no-cache"},
      {"--model", "m", "--weights", "int4", "--no-cache"},
  };
  for (const auto& args : bad) {
    Options o;
    EXPECT_TRUE(parse(args, o)) << (args.empty() ? "" : args.back());
  }
  Options o;
  const auto bad_weights = parse({"--model", "m", "--weights", "fp16"}, o);
  ASSERT_TRUE(bad_weights);
  EXPECT_NE(bad_weights->find("--weights"), std::string::npos) << *bad_weights;
  EXPECT_NE(bad_weights->find("auto, f32, bf16, int8 or int4"),
            std::string::npos)
      << *bad_weights;
  const auto bad_no_cache =
      parse({"--model", "m", "--weights", "int4", "--no-cache"}, o);
  ASSERT_TRUE(bad_no_cache);
  EXPECT_NE(bad_no_cache->find("--no-cache"), std::string::npos)
      << *bad_no_cache;
  EXPECT_NE(bad_no_cache->find("f32"), std::string::npos) << *bad_no_cache;
}

TEST(Options, RefusedNumbers) {
  const std::vector<std::pair<const char*, const char*>> bad = {
      {"--max-tokens", "0"},
      {"--max-tokens", "-1"},
      {"--max-tokens", "1.5"},
      {"--max-tokens", "10x"},
      {"--max-tokens", ""},
      {"--max-tokens", " 1"},
      {"--max-tokens", "99999999999999999999"},
      {"--top-k", "2147483648"},
      {"--top-k", "+1"},
      {"--seed", "18446744073709551616"},
      {"--threads", "0"},
      {"--threads", "1025"},
      {"--temperature", "1e"},
      {"--temperature", "-0.1"},
      {"--temperature", "nan"},
      {"--temperature", "inf"},
      {"--temperature", "1e400"},
      {"--temperature", "1e39"},
      {"--temperature", "0x1"},
      {"--temperature", "1 "},
      {"--temperature", "1.0.0"},
      {"--temperature", "."},
      {"--top-p", "0"},
      {"--top-p", "1.01"},
      {"--top-p", "1e-60"},
      {"--repetition-penalty", "0"},
      {"--repetition-penalty", "-1"},
  };
  for (const auto& [flag, value] : bad) {
    Options o;
    const auto error = parse({"--model", "m", flag, value}, o);
    ASSERT_TRUE(error) << flag << " " << value;
    EXPECT_NE(error->find(flag), std::string::npos) << *error;
  }
}

TEST(Options, RefusedEdgeNumbers) {
  struct Case {
    const char* flag;
    const char* value;
    const char* expected;
  };
  const std::vector<Case> cases = {
      {"--temperature", "-0", "a number of 0 or more"},
      {"--temperature", "-0.0", "a number of 0 or more"},
      {"--temperature", "-1e-50", "a number of 0 or more"},
      {"--temperature", "-1e-400", "a number of 0 or more"},
      {"--temperature", "1e-50", "a number of 0 or more"},
      {"--temperature", "1e-400", "a number of 0 or more"},
      {"--top-p", "1e-50", "a number in (0, 1]"},
      {"--top-p", "1e-400", "a number in (0, 1]"},
      {"--top-p", "1.00000001", "a number in (0, 1]"},
      {"--top-p", "-0", "a number in (0, 1]"},
      {"--top-p", "-0.0", "a number in (0, 1]"},
      {"--repetition-penalty", "1e-50", "a number above 0"},
      {"--repetition-penalty", "1e-400", "a number above 0"},
      {"--repetition-penalty", "-0", "a number above 0"},
      {"--repetition-penalty", "-0.0", "a number above 0"},
  };
  for (const auto& c : cases) {
    Options o;
    const auto error = parse({"--model", "m", c.flag, c.value}, o);
    ASSERT_TRUE(error) << c.flag << " " << c.value;
    EXPECT_NE(error->find(c.flag), std::string::npos) << *error;
    EXPECT_NE(error->find(c.expected), std::string::npos) << *error;
  }
}

TEST(Options, MessagesEscapeWhatTheyQuote) {
  Options o;
  const auto error = parse({"--model", "m", "--\x1b[2J"}, o);
  ASSERT_TRUE(error);
  EXPECT_EQ(error->find('\x1b'), std::string::npos);
  EXPECT_NE(error->find("\\x1b"), std::string::npos);
}

TEST(Text, TerminalSafe) {
  EXPECT_EQ(terminal_safe(std::string("a\n\tb\x1b]0;\x07\r\0\x7f", 12)),
            "a\n\tb\\x1b]0;\\x07\\x0d\\x00\\x7f");
  EXPECT_EQ(terminal_safe("\xc2\x9b \xc2\xa0é🚀"), "\\u009b \xc2\xa0é🚀");
}

}  // namespace
