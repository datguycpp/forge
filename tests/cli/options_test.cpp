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
                      "--print-ids"},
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
  EXPECT_TRUE(o.stats && o.print_ids);

  ASSERT_FALSE(parse({"--help", "--nonsense"}, o));
  EXPECT_TRUE(o.help);
  ASSERT_FALSE(parse({"--version"}, o));
  EXPECT_TRUE(o.version);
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
  };
  for (const auto& args : bad) {
    Options o;
    EXPECT_TRUE(parse(args, o)) << (args.empty() ? "" : args.back());
  }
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

TEST(Options, MessagesEscapeWhatTheyQuote) {
  Options o;
  const auto error = parse({"--model", "m", "--\x1b[2J"}, o);
  ASSERT_TRUE(error);
  EXPECT_EQ(error->find('\x1b'), std::string::npos);
  EXPECT_NE(error->find("\\x1b"), std::string::npos);
}

TEST(Text, Printable) {
  EXPECT_EQ(printable("a\nb\\\x7f\xc2\x9b\xff é"),
            "a\\x0ab\\\\\\x7f\\u009b\\xff é");
  EXPECT_EQ(printable("ab€", 3), "ab...");
}

TEST(Text, TerminalSafe) {
  EXPECT_EQ(terminal_safe(std::string("a\n\tb\x1b]0;\x07\r\0\x7f", 12)),
            "a\n\tb\\x1b]0;\\x07\\x0d\\x00\\x7f");
  EXPECT_EQ(terminal_safe("\xc2\x9b \xc2\xa0é🚀"), "\\u009b \xc2\xa0é🚀");
}

}  // namespace
