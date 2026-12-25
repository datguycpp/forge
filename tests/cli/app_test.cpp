// The whole program over the tiny model: the real executable through pipes, and
// run() with a scripted Io for what a pipe cannot show.
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <deque>
#include <forge/cli/app.hpp>
#include <map>
#include <thread>

#include "cli_test_util.hpp"

namespace {

using namespace forge;
using cli_test::ids_of;
using cli_test::read_file;
using cli_test::TempDir;
using cli_test::write_file;
using cli_test::fs::path;

// --- the executable ----------------------------------------------------------

struct Child {
  pid_t pid = -1;
  int in = -1, out = -1, err = -1;
  std::string out_text, err_text;

  explicit Child(const std::vector<std::string>& args) {
    int i[2], o[2], e[2];
    if (pipe(i) != 0 || pipe(o) != 0 || pipe(e) != 0) {
      throw std::runtime_error("pipe failed");
    }
    std::vector<char*> argv{const_cast<char*>(FORGE_CLI_EXECUTABLE)};
    for (const std::string& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
      dup2(i[0], 0);
      dup2(o[1], 1);
      dup2(e[1], 2);
      for (const int fd : {i[0], i[1], o[0], o[1], e[0], e[1]}) close(fd);
      // An ignored signal stays ignored across exec; the program must do its
      // own ignoring.
      signal(SIGPIPE, SIG_DFL);
      execv(argv[0], argv.data());
      _exit(127);
    }
    close(i[0]);
    close(o[1]);
    close(e[1]);
    in = i[1];
    out = o[0];
    err = e[0];
    signal(SIGPIPE, SIG_IGN);
  }

  void send(const std::string& text) {
    std::size_t done = 0;
    while (done < text.size()) {
      const ssize_t n = write(in, text.data() + done, text.size() - done);
      if (n <= 0) return;  // the child has gone
      done += static_cast<std::size_t>(n);
    }
  }
  void end_input() {
    if (in >= 0) close(in);
    in = -1;
  }

  // Reads both pipes until `done` says so or both end. False after a minute.
  template <class Done>
  bool read_until(Done done) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!done() && (out >= 0 || err >= 0)) {
      if (std::chrono::steady_clock::now() > deadline) return false;
      pollfd fds[2] = {{out, POLLIN, 0}, {err, POLLIN, 0}};
      if (poll(fds, 2, 1000) <= 0) continue;
      for (int k = 0; k < 2; ++k) {
        if (fds[k].revents == 0) continue;
        char chunk[4096];
        const ssize_t n = read(fds[k].fd, chunk, sizeof chunk);
        if (n > 0) {
          (k == 0 ? out_text : err_text).append(chunk, n);
        } else {
          close(fds[k].fd);
          (k == 0 ? out : err) = -1;
        }
      }
    }
    return true;
  }

  // The exit code, or 1000 + the signal.
  int wait() {
    end_input();
    if (!read_until([] { return false; })) kill(pid, SIGKILL);
    int status = 0;
    waitpid(pid, &status, 0);
    pid = -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1000 + WTERMSIG(status);
  }

  ~Child() {
    if (pid > 0) {
      kill(pid, SIGKILL);
      waitpid(pid, nullptr, 0);
    }
    for (const int fd : {in, out, err}) {
      if (fd >= 0) close(fd);
    }
  }
};

struct Result {
  int code;
  std::string out, err;
};

Result forge_cli(const std::vector<std::string>& args,
                 const std::string& input = "") {
  Child child(args);
  child.send(input);
  const int code = child.wait();
  return {code, child.out_text, child.err_text};
}

std::vector<std::int32_t> ids_after(const std::string& log,
                                    const std::string& label,
                                    std::size_t occurrence = 0) {
  std::size_t at = 0;
  for (std::size_t i = 0;; ++i) {
    at = log.find(label, at);
    if (at == std::string::npos) return {-1};
    if (i == occurrence) break;
    ++at;
  }
  at += label.size();
  std::vector<std::int32_t> out;
  const std::string line = log.substr(at, log.find('\n', at) - at);
  for (std::size_t i = 0; i < line.size();) {
    std::size_t used = 0;
    out.push_back(std::stoi(line.substr(i), &used));
    i += used;
  }
  return out;
}

struct Tiny : testing::Test {
  TempDir dir;
  void SetUp() override { cli_test::compose_tiny_model(dir.path); }
  std::vector<std::string> with(std::vector<std::string> more,
                                const path* model = nullptr) const {
    std::vector<std::string> args{"--model",
                                  (model ? *model : dir.path).string()};
    args.insert(args.end(), more.begin(), more.end());
    return args;
  }
};

TEST_F(Tiny, GeneratesTheReferenceIdsAndText) {
  const auto expected = cli_test::expected_runs();
  for (const auto& run : expected.find("runs")->as_array()) {
    const std::string name = run.find("name")->as_string();
    const std::string prompt = run.find("prompt")->as_string();
    const bool raw = run.find("raw")->as_bool();
    for (const bool from_stdin : {false, true}) {
      std::vector<std::string> args = with(
          {"--prompt", from_stdin ? "-" : prompt, "--greedy", "--print-ids",
           "--max-tokens", std::to_string(run.find("max_tokens")->as_int()),
           "--repetition-penalty",
           std::to_string(run.find("penalty")->as_double())});
      if (raw) args.push_back("--raw");
      const auto* system = run.find("system");
      if (system->kind() == formats::JsonValue::Kind::String) {
        args.insert(args.end(), {"--system", system->as_string()});
      }
      const Result r = forge_cli(args, from_stdin ? prompt : "");
      ASSERT_EQ(r.code, 0) << name << ": " << r.err;
      EXPECT_EQ(ids_after(r.err, "prompt ids:"),
                ids_of(*run.find("prompt_ids")))
          << name;
      EXPECT_EQ(ids_after(r.err, "output ids:"),
                ids_of(*run.find("output_ids")))
          << name;
      EXPECT_EQ(r.out, run.find("text")->as_string() + "\n") << name;
    }
  }
}

TEST_F(Tiny, InteractiveSessionThroughAPipe) {
  const auto expected = cli_test::expected_runs();
  const auto& turns = expected.find("session")->as_array();
  std::string input, output;
  for (const auto& turn : turns) {
    input += turn.find("line")->as_string() + "\n";
    output += turn.find("text")->as_string() + "\n";
  }
  // The same conversation again after /reset; an empty line and an unknown
  // command send nothing.
  const std::string first = turns[0].find("line")->as_string();
  input += "\n/nope\n/reset\n" + first + "\n/exit\nnever read\n";
  output += turns[0].find("text")->as_string() + "\n";

  const Result r = forge_cli(with({"--greedy", "--repetition-penalty", "1",
                                   "--max-tokens", "12", "--print-ids"}),
                             input);
  ASSERT_EQ(r.code, 0) << r.err;
  EXPECT_EQ(r.out, output);
  for (std::size_t i = 0; i < turns.size(); ++i) {
    EXPECT_EQ(ids_after(r.err, "prompt ids:", i),
              ids_of(*turns[i].find("prompt_ids")))
        << i;
    EXPECT_EQ(ids_after(r.err, "output ids:", i),
              ids_of(*turns[i].find("output_ids")))
        << i;
  }
  EXPECT_EQ(ids_after(r.err, "prompt ids:", turns.size()),
            ids_of(*turns[0].find("prompt_ids")));
  EXPECT_NE(r.err.find("unknown command '/nope'"), std::string::npos);
  EXPECT_NE(r.err.find("conversation cleared"), std::string::npos);
}

TEST_F(Tiny, InteractiveEndsAtEndOfInput) {
  const Result r =
      forge_cli(with({"--greedy", "--max-tokens", "2"}), "no newline");
  EXPECT_EQ(r.code, 0) << r.err;
  EXPECT_FALSE(r.out.empty());
}

TEST_F(Tiny, HistoryThatNoLongerFitsIsRefusedNotDropped) {
  std::string long_line;
  for (int i = 0; i < 200; ++i) long_line += " the";
  const Result r =
      forge_cli(with({"--greedy", "--max-tokens", "4", "--print-ids"}),
                "Hi\n" + long_line + "\nHi\n");
  ASSERT_EQ(r.code, 0) << r.err;
  EXPECT_NE(r.err.find("no longer fits"), std::string::npos) << r.err;
  EXPECT_NE(r.err.find("/reset"), std::string::npos);
  // The refused line is not in the history; the first turn still is.
  const auto first = ids_after(r.err, "prompt ids:", 0);
  const auto second = ids_after(r.err, "prompt ids:", 1);
  ASSERT_GT(second.size(), first.size());
  EXPECT_LT(second.size(), 128u);
  EXPECT_TRUE(std::equal(first.begin(), first.end(), second.begin()));
}

TEST_F(Tiny, SameSeedSameTextAndThreadCountDoesNotMatter) {
  const auto sample = [&](const char* seed, const char* threads) {
    const Result r = forge_cli(with(
        {"--prompt", "Hello", "--temperature", "1.5", "--top-k", "0", "--top-p",
         "1", "--seed", seed, "--threads", threads, "--max-tokens", "40"}));
    EXPECT_EQ(r.code, 0) << r.err;
    return r.out;
  };
  const std::string a = sample("5", "1");
  EXPECT_EQ(sample("5", "1"), a);
  EXPECT_EQ(sample("5", "4"), a);
  EXPECT_NE(sample("6", "1"), a);
}

TEST_F(Tiny, StatsGoToStandardError) {
  const Result r = forge_cli(with(
      {"--prompt", "Hello", "--max-tokens", "3", "--stats", "--seed", "42"}));
  ASSERT_EQ(r.code, 0) << r.err;
  for (const char* line :
       {"load time", "seed 42", "prompt tokens", "time to first token",
        "tokens/s", "peak memory", "stopped: reached --max-tokens"}) {
    EXPECT_NE(r.err.find(line), std::string::npos) << line;
    EXPECT_EQ(r.out.find(line), std::string::npos) << line;
  }
}

TEST_F(Tiny, HelpAndVersion) {
  Result r = forge_cli({"--help"});
  EXPECT_EQ(r.code, 0);
  EXPECT_NE(r.out.find("--repetition-penalty"), std::string::npos);
  r = forge_cli({"--version"});
  EXPECT_EQ(r.code, 0);
  EXPECT_EQ(r.out.substr(0, 6), "forge ");
}

TEST_F(Tiny, Errors) {
  const auto expect = [](const Result& r, int code, const std::string& what) {
    EXPECT_EQ(r.code, code) << r.err;
    EXPECT_NE(r.err.find(what), std::string::npos) << r.err;
    EXPECT_TRUE(r.out.empty()) << r.out;
  };
  expect(forge_cli(with({"--frobnicate"})), 2, "unknown argument");
  expect(forge_cli(with({"--max-tokens", "1e"})), 2, "--max-tokens");
  expect(forge_cli({}), 2, "--model is required");
  expect(forge_cli(with({"--prompt", "-"}), "\xff"), 2, "not valid UTF-8");

  const path missing = dir.path / "absent";
  expect(forge_cli(with({"--prompt", "x"}, &missing)), 1, "no model directory");

  for (const char* name : {"tokenizer.json", "config.json",
                           "generation_config.json", "model.safetensors"}) {
    TempDir broken;
    cli_test::compose_tiny_model(broken.path);
    write_file(broken.path / name, "{\x1b not a model file");
    const Result r = forge_cli(with({"--prompt", "x"}, &broken.path));
    expect(r, 1, "forge: error: cannot load");
    EXPECT_EQ(r.err.find('\x1b'), std::string::npos) << name;
    cli_test::fs::remove(broken.path / name);
    const Result gone = forge_cli(with({"--prompt", "x"}, &broken.path));
    // Without generation_config.json a model is complete.
    if (std::string(name) != "generation_config.json") {
      expect(gone, 1, "forge: error: cannot load");
    }
  }

  std::string long_prompt;
  for (int i = 0; i < 200; ++i) long_prompt += " the";
  expect(forge_cli(with({"--prompt", long_prompt})), 1, "positions");
  expect(forge_cli(with({"--raw", "--prompt", ""})), 1, "no tokens");

  write_file(dir.path / "tokenizer_config.json",
             "{\"chat_template\": \"{{ messages }}\"}");
  expect(forge_cli(with({"--prompt", "x"})), 1, "not the Qwen2.5 template");
  expect(forge_cli(with({})), 1, "cannot chat");
  const Result raw = forge_cli(
      with({"--prompt", "x", "--raw", "--greedy", "--max-tokens", "2"}));
  EXPECT_EQ(raw.code, 0) << raw.err;
}

TEST_F(Tiny, AClosedOutputEndsQuietly) {
  Child child(with({"--prompt", "Hello", "--greedy", "--max-tokens", "20"}));
  close(child.out);
  child.out = -1;
  EXPECT_EQ(child.wait(), 0) << child.err_text;
  EXPECT_EQ(child.err_text.find("error"), std::string::npos) << child.err_text;
}

TEST_F(Tiny, ControlCAtThePromptExits) {
  Child child(with({"--greedy"}));
  ASSERT_TRUE(child.read_until(
      [&] { return child.err_text.find("> ") != std::string::npos; }));
  kill(child.pid, SIGINT);
  // Standard input stays open: only the signal can end the program.
  ASSERT_TRUE(child.read_until([] { return false; }));
  EXPECT_EQ(child.wait(), 0) << child.err_text;
}

// --- run() with a scripted Io ------------------------------------------------

struct FakeIo : cli::Io {
  std::string out, err;
  std::deque<std::string> lines;
  bool terminal = false;
  int fail_after = -1;  // writes to standard output that succeed
  int error = 0;
  int interrupt_after = -1;  // writes before "Ctrl-C"
  int writes = 0, clears = 0;
  std::atomic<bool> flag{false};

  int write_out(std::string_view text) override {
    if (writes == fail_after) return error;
    ++writes;
    out += text;
    if (writes == interrupt_after) flag = true;
    return 0;
  }
  void write_err(std::string_view text) override { err += text; }
  cli::Read read_all(std::string&, std::size_t) override {
    return cli::Read::Failed;
  }
  cli::Read read_line(std::string& into, std::size_t) override {
    if (lines.empty()) return cli::Read::End;
    into = lines.front();
    lines.pop_front();
    return cli::Read::Ok;
  }
  bool out_is_terminal() const override { return terminal; }
  bool in_is_terminal() const override { return false; }
  const std::atomic<bool>* catch_interrupts() override { return &flag; }
  void clear_interrupt() override {
    ++clears;
    flag = false;
  }
};

cli::Options options_for(const path& dir) {
  cli::Options o;
  o.model = dir.string();
  o.greedy = true;
  o.max_tokens = 12;
  return o;
}

TEST_F(Tiny, ControlCStopsTheAnswerAndTheChatGoesOn) {
  FakeIo io;
  io.lines = {"Hello", "And you?"};
  io.interrupt_after = 2;
  cli::Options o = options_for(dir.path);
  o.print_ids = true;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  EXPECT_NE(io.err.find("forge: interrupted"), std::string::npos) << io.err;
  EXPECT_EQ(ids_after(io.err, "output ids:", 0).size(), 2u);
  EXPECT_EQ(ids_after(io.err, "output ids:", 1).size(), 12u);
}

TEST_F(Tiny, ModelOutputCannotDriveATerminal) {
  // Give the token the "raw" reference run repeats ("ask") the id of the
  // escape byte, so that the same ids decode to ESC.
  std::string tokenizer = read_file(dir.path / "tokenizer.json");
  const auto id_at = [&](const std::string& token) {
    const std::size_t at = tokenizer.find("\"" + token + "\":");
    EXPECT_NE(at, std::string::npos) << token;
    return at + token.size() + 3;
  };
  const auto swap_values = [&](const std::string& a, const std::string& b) {
    std::size_t i = id_at(a), j = id_at(b);
    const auto number = [&](std::size_t at) {
      return tokenizer.substr(
          at, tokenizer.find_first_not_of("0123456789", at) - at);
    };
    const std::string x = number(i), y = number(j);
    if (i < j) {
      tokenizer.replace(j, y.size(), x);
      tokenizer.replace(i, x.size(), y);
    } else {
      tokenizer.replace(i, x.size(), y);
      tokenizer.replace(j, y.size(), x);
    }
  };
  swap_values("ask", "\xc4\x9b");  // U+011B spells byte 0x1B
  write_file(dir.path / "tokenizer.json", tokenizer);

  cli::Options o = options_for(dir.path);
  o.prompt = "def main():\n    return";
  o.raw = true;
  o.max_tokens = 6;
  FakeIo pipe, terminal;
  terminal.terminal = true;
  ASSERT_EQ(cli::run(o, pipe), 0) << pipe.err;
  ASSERT_EQ(cli::run(o, terminal), 0) << terminal.err;
  EXPECT_NE(pipe.out.find('\x1b'), std::string::npos)
      << "a pipe gets the bytes as they are: " << pipe.out;
  EXPECT_EQ(terminal.out.find('\x1b'), std::string::npos) << terminal.out;
  EXPECT_NE(terminal.out.find("\\x1b"), std::string::npos) << terminal.out;
}

TEST_F(Tiny, OutputFailures) {
  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  FakeIo closed;
  closed.fail_after = 1;
  closed.error = EPIPE;
  EXPECT_EQ(cli::run(o, closed), 0);
  EXPECT_EQ(closed.err, "");
  FakeIo full;
  full.fail_after = 1;
  full.error = ENOSPC;
  EXPECT_EQ(cli::run(o, full), 1);
  EXPECT_NE(full.err.find("cannot write standard output"), std::string::npos);
}

TEST_F(Tiny, TheMemoryCapShortensOrRefuses) {
  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  o.max_tokens = 100;
  FakeIo tight;
  EXPECT_EQ(cli::run(o, tight, {.memory_limit = 100}), 1);
  EXPECT_NE(tight.err.find("MiB"), std::string::npos) << tight.err;
  EXPECT_EQ(tight.out, "");
}

}  // namespace
