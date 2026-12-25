// The whole program over the tiny model: the real executable through pipes, and
// run() with a scripted Io for what a pipe cannot show.
#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <deque>
#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/cli/app.hpp>
#include <forge/cli/generate.hpp>
#include <forge/models/loader.hpp>
#include <forge/text/chat.hpp>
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
    std::vector<std::string> args{
        "--model", (model ? *model : dir.path).string(), "--backend", "cpu"};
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

// The second turn starts with the first one's ids, so the cache serves them;
// --no-cache gives the same conversation.
TEST_F(Tiny, ChatReusesTheCacheAndNoCacheGivesTheSameOutput) {
  const std::vector<std::string> args =
      with({"--greedy", "--max-tokens", "6", "--print-ids", "--stats"});
  std::vector<std::string> plain = args;
  plain.push_back("--no-cache");
  const std::string input = "Hello\nagain\n/reset\nHello\n";
  const Result cached = forge_cli(args, input);
  const Result uncached = forge_cli(plain, input);
  ASSERT_EQ(cached.code, 0) << cached.err;
  ASSERT_EQ(uncached.code, 0) << uncached.err;
  EXPECT_EQ(cached.out, uncached.out);
  for (std::size_t turn = 0; turn < 3; ++turn) {
    EXPECT_EQ(ids_after(cached.err, "output ids:", turn),
              ids_after(uncached.err, "output ids:", turn));
  }
  const auto reused = [](const Result& r) {
    std::vector<long> counts;
    const std::string label = "prompt tokens from the cache ";
    for (std::size_t at = r.err.find(label); at != std::string::npos;
         at = r.err.find(label, at + 1)) {
      counts.push_back(std::stol(r.err.substr(at + label.size())));
    }
    return counts;
  };
  const std::vector<long> got = reused(cached);
  ASSERT_EQ(got.size(), 3u) << cached.err;
  EXPECT_EQ(got[0], 0);
  const auto first = ids_after(cached.err, "prompt ids:", 0);
  // At least the whole first prompt.
  EXPECT_GE(got[1], static_cast<long>(first.size()));
  // /reset forgets the messages, not the ids they start with.
  EXPECT_GT(got[2], 0);
  EXPECT_EQ(reused(uncached), (std::vector<long>{0, 0, 0}));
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
       {"stats: weights bf16", "stats: weight memory", "load time", "seed 42",
        "prompt tokens", "time to first token", "tokens/s", "peak memory",
        "stopped: reached --max-tokens"}) {
    EXPECT_NE(r.err.find(line), std::string::npos) << line << "\n" << r.err;
    EXPECT_EQ(r.out.find(line), std::string::npos) << line;
  }
}

TEST_F(Tiny, WeightsFlagControlsStorageAndStats) {
  const auto run_with = [&](const std::string& w) {
    return forge_cli(with({"--prompt", "Hello", "--greedy", "--max-tokens", "8",
                           "--weights", w, "--stats", "--print-ids"}));
  };
  const Result r_auto = run_with("auto");
  const Result r_f32 = run_with("f32");
  const Result r_bf16 = run_with("bf16");
  const Result r_int8 = run_with("int8");
  const Result r_int4 = run_with("int4");
  for (const auto& [name, r] :
       std::vector<std::pair<const char*, const Result*>>{{"bf16", &r_auto},
                                                          {"f32", &r_f32},
                                                          {"bf16", &r_bf16},
                                                          {"int8", &r_int8},
                                                          {"int4", &r_int4}}) {
    ASSERT_EQ(r->code, 0) << name << ": " << r->err;
    EXPECT_NE(r->err.find(std::string("stats: weights ") + name),
              std::string::npos)
        << r->err;
    EXPECT_NE(r->err.find("stats: weight memory "), std::string::npos)
        << r->err;
    EXPECT_FALSE(r->out.empty()) << name;
  }
  EXPECT_EQ(r_auto.out, r_f32.out);
  EXPECT_EQ(r_auto.out, r_bf16.out);
  EXPECT_EQ(ids_after(r_auto.err, "output ids:"),
            ids_after(r_f32.err, "output ids:"));
  EXPECT_EQ(ids_after(r_auto.err, "output ids:"),
            ids_after(r_bf16.err, "output ids:"));

  const Result nc_auto =
      forge_cli(with({"--prompt", "Hello", "--greedy", "--max-tokens", "3",
                      "--weights", "auto", "--no-cache", "--stats"}));
  ASSERT_EQ(nc_auto.code, 0) << nc_auto.err;
  EXPECT_NE(nc_auto.err.find("stats: weights f32"), std::string::npos)
      << nc_auto.err;

  for (const char* w : {"bf16", "int8", "int4"}) {
    const Result bad =
        forge_cli(with({"--prompt", "Hello", "--weights", w, "--no-cache"}));
    EXPECT_EQ(bad.code, 2) << w << ": " << bad.err;
    EXPECT_NE(bad.err.find("--no-cache runs with f32 weights only"),
              std::string::npos)
        << bad.err;
  }
  const Result unknown =
      forge_cli(with({"--prompt", "Hello", "--weights", "fp16"}));
  EXPECT_EQ(unknown.code, 2) << unknown.err;
  EXPECT_NE(unknown.err.find("auto, f32, bf16, int8 or int4"),
            std::string::npos)
      << unknown.err;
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
  std::deque<std::pair<cli::Read, std::string>> reads;
  bool terminal = false;
  int fail_after = -1;  // writes to standard output that succeed
  bool fail_once = false;
  int eintr_on_newline = 0;
  int error = 0;
  int interrupt_after = -1;  // writes before "Ctrl-C"
  bool interrupt_after_read = false;
  int writes = 0, clears = 0;
  std::atomic<bool> flag{false};

  int write_out(std::string_view text) override {
    if (text == "\n" && eintr_on_newline > 0) {
      --eintr_on_newline;
      return EINTR;
    }
    if (writes == fail_after) {
      if (fail_once) fail_after = -1;
      return error;
    }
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
    if (!reads.empty()) {
      const auto [r, line] = reads.front();
      reads.pop_front();
      into = line;
      if (r == cli::Read::Ok && interrupt_after_read) {
        interrupt_after_read = false;
        flag = true;
      }
      return r;
    }
    if (lines.empty()) return cli::Read::End;
    into = lines.front();
    lines.pop_front();
    if (interrupt_after_read) {
      interrupt_after_read = false;
      flag = true;
    }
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
  o.backend = accelerators::BackendChoice::Cpu;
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

  // Allow 45 positions so the 41-token prompt gets 5 new tokens.
  const models::LoadedModel model = models::load_model(dir.path);
  cli::DecoderSource source(
      model,
      accelerators::open_engine(accelerators::BackendChoice::Cpu).engine);
  const std::size_t limit = source.bytes_required(45);
  o.max_tokens = 40;
  o.print_ids = true;
  FakeIo shortened;
  ASSERT_EQ(cli::run(o, shortened, {.memory_limit = limit}), 0)
      << shortened.err;
  EXPECT_NE(shortened.err.find("reached the memory limit"), std::string::npos)
      << shortened.err;
  EXPECT_EQ(ids_after(shortened.err, "output ids:").size(), 5u);
  EXPECT_FALSE(shortened.out.empty());
}

TEST(SamplingDefaults, GenerationConfigAndCliOverrides) {
  cli::Options o;
  auto p = cli::sampling_params(o, std::nullopt);
  EXPECT_FLOAT_EQ(p.temperature, 1.0f);
  EXPECT_EQ(p.top_k, 0);
  EXPECT_FLOAT_EQ(p.top_p, 1.0f);
  EXPECT_FLOAT_EQ(p.repetition_penalty, 1.0f);
  EXPECT_FALSE(p.greedy);

  const formats::GenerationConfig full = formats::parse_generation_config(
      R"({"temperature":0.7,"top_k":40,"top_p":0.9,)"
      R"("repetition_penalty":1.15,"do_sample":true})");
  p = cli::sampling_params(o, full);
  EXPECT_FLOAT_EQ(p.temperature, 0.7f);
  EXPECT_EQ(p.top_k, 40);
  EXPECT_FLOAT_EQ(p.top_p, 0.9f);
  EXPECT_FLOAT_EQ(p.repetition_penalty, 1.15f);
  EXPECT_FALSE(p.greedy);

  const formats::GenerationConfig no_do_sample =
      formats::parse_generation_config(R"({"temperature":0.6})");
  p = cli::sampling_params(o, no_do_sample);
  EXPECT_FLOAT_EQ(p.temperature, 0.6f);
  EXPECT_FALSE(p.greedy);

  // Each CLI flag overrides only its own field.
  {
    cli::Options t;
    t.temperature = 0.25f;
    p = cli::sampling_params(t, full);
    EXPECT_FLOAT_EQ(p.temperature, 0.25f);
    EXPECT_EQ(p.top_k, 40);
    EXPECT_FLOAT_EQ(p.top_p, 0.9f);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.15f);
  }
  {
    cli::Options k;
    k.top_k = 7;
    p = cli::sampling_params(k, full);
    EXPECT_FLOAT_EQ(p.temperature, 0.7f);
    EXPECT_EQ(p.top_k, 7);
    EXPECT_FLOAT_EQ(p.top_p, 0.9f);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.15f);
  }
  {
    cli::Options tp;
    tp.top_p = 0.5f;
    p = cli::sampling_params(tp, full);
    EXPECT_FLOAT_EQ(p.temperature, 0.7f);
    EXPECT_EQ(p.top_k, 40);
    EXPECT_FLOAT_EQ(p.top_p, 0.5f);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.15f);
  }
  {
    cli::Options rp;
    rp.repetition_penalty = 1.4f;
    p = cli::sampling_params(rp, full);
    EXPECT_FLOAT_EQ(p.temperature, 0.7f);
    EXPECT_EQ(p.top_k, 40);
    EXPECT_FLOAT_EQ(p.top_p, 0.9f);
    EXPECT_FLOAT_EQ(p.repetition_penalty, 1.4f);
  }

  // do_sample false means greedy unless a sampling flag is given.
  formats::GenerationConfig greedy_cfg = full;
  greedy_cfg.do_sample = false;
  EXPECT_TRUE(cli::sampling_params(o, greedy_cfg).greedy);

  cli::Options penalty_only;
  penalty_only.repetition_penalty = 1.2f;
  p = cli::sampling_params(penalty_only, greedy_cfg);
  EXPECT_TRUE(p.greedy);
  EXPECT_FLOAT_EQ(p.repetition_penalty, 1.2f);

  cli::Options temp_flag;
  temp_flag.temperature = 0.5f;
  EXPECT_FALSE(cli::sampling_params(temp_flag, greedy_cfg).greedy);

  cli::Options top_k_flag;
  top_k_flag.top_k = 10;
  EXPECT_FALSE(cli::sampling_params(top_k_flag, greedy_cfg).greedy);

  cli::Options top_p_flag;
  top_p_flag.top_p = 0.8f;
  EXPECT_FALSE(cli::sampling_params(top_p_flag, greedy_cfg).greedy);

  temp_flag.greedy = true;
  EXPECT_TRUE(cli::sampling_params(temp_flag, greedy_cfg).greedy);
}

TEST_F(Tiny, RealControlCStopsGenerationInChat) {
  std::string config = read_file(dir.path / "config.json");
  const std::size_t pos_at = config.find("\"max_position_embeddings\": 128");
  ASSERT_NE(pos_at, std::string::npos);
  config.replace(pos_at, std::string("\"max_position_embeddings\": 128").size(),
                 "\"max_position_embeddings\": 800");
  write_file(dir.path / "config.json", config);

  // Replace token 277 ("ar") with a 256-byte non-special added token and drop
  // merges so the file stays valid: 300 tokens exceed the pipe buffer so
  // generation cannot finish before SIGINT, and the history re-encodes 1-for-1.
  std::string tok = read_file(dir.path / "tokenizer.json");
  const std::string z256(256, 'z');
  const std::size_t ar_at = tok.find("\"ar\":277");
  ASSERT_NE(ar_at, std::string::npos);
  tok.replace(ar_at, std::string("\"ar\":277").size(), "\"" + z256 + "\":277");
  const std::size_t merges_at = tok.find("\"merges\":[");
  ASSERT_NE(merges_at, std::string::npos);
  tok.replace(merges_at, tok.size() - merges_at, "\"merges\":[]}}");
  const std::size_t added_at = tok.find("\"added_tokens\":[");
  ASSERT_NE(added_at, std::string::npos);
  const std::string big = R"({"id":277,"content":")" + z256 +
                          R"(","single_word":false,"lstrip":false,)"
                          R"("rstrip":false,"normalized":false,)"
                          R"("special":false},)";
  tok.insert(added_at + std::string("\"added_tokens\":[").size(), big);
  write_file(dir.path / "tokenizer.json", tok);

  Child child(with({"--greedy", "--repetition-penalty", "1", "--max-tokens",
                    "300", "--print-ids"}));
  ASSERT_TRUE(child.read_until(
      [&] { return child.err_text.find("> ") != std::string::npos; }));

  const auto count_prompts = [](const std::string& s) {
    std::size_t count = 0, at = 0;
    while ((at = s.find("> ", at)) != std::string::npos) {
      ++count;
      at += 2;
    }
    return count;
  };
  const auto count_of = [](const std::string& s, const std::string& needle) {
    std::size_t count = 0, at = 0;
    while ((at = s.find(needle, at)) != std::string::npos) {
      ++count;
      at += needle.size();
    }
    return count;
  };
  // Wait until the given turn has started and stdout has unread bytes, leaving
  // stdout unconsumed so the child blocks once the pipe buffer fills.
  const auto wait_for_output = [&](std::size_t turn_count) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(60);
    bool out_ready = false;
    while (count_of(child.err_text, "prompt ids:") < turn_count || !out_ready) {
      if (std::chrono::steady_clock::now() >= deadline) return false;
      pollfd fds[2] = {{child.err, POLLIN, 0}, {child.out, POLLIN, 0}};
      if (poll(fds, 2, 1000) <= 0) continue;
      if (fds[1].revents & POLLIN) out_ready = true;
      if (fds[0].revents != 0) {
        char chunk[4096];
        const ssize_t n = read(child.err, chunk, sizeof chunk);
        if (n <= 0) return false;
        child.err_text.append(chunk, static_cast<std::size_t>(n));
      }
    }
    return true;
  };

  child.send("Hello\n");
  ASSERT_TRUE(wait_for_output(1)) << child.err_text;
  kill(child.pid, SIGINT);

  ASSERT_TRUE(
      child.read_until([&] { return count_prompts(child.err_text) >= 2; }));
  EXPECT_NE(child.err_text.find("forge: interrupted"), std::string::npos)
      << child.err_text;
  const auto first_out = ids_after(child.err_text, "output ids:", 0);
  EXPECT_LT(first_out.size(), 300u);

  // Stop turn 2 once it emits output too, so sanitizer builds stay fast.
  child.send("And you?\n");
  ASSERT_TRUE(wait_for_output(2)) << child.err_text;
  kill(child.pid, SIGINT);
  ASSERT_TRUE(
      child.read_until([&] { return count_prompts(child.err_text) >= 3; }));
  EXPECT_FALSE(ids_after(child.err_text, "output ids:", 1).empty());

  child.send("/exit\n");
  EXPECT_EQ(child.wait(), 0) << child.err_text;
}

TEST_F(Tiny, PartialAnswerStaysInHistory) {
  {
    FakeIo io;
    io.lines = {"Hello", "And you?"};
    io.interrupt_after = 2;
    cli::Options o = options_for(dir.path);
    o.print_ids = true;
    ASSERT_EQ(cli::run(o, io), 0) << io.err;
    EXPECT_NE(io.err.find("forge: interrupted"), std::string::npos) << io.err;
    const auto p0 = ids_after(io.err, "prompt ids:", 0);
    const auto o0 = ids_after(io.err, "output ids:", 0);
    const auto p1 = ids_after(io.err, "prompt ids:", 1);
    ASSERT_EQ(o0.size(), 2u);
    ASSERT_GT(p1.size(), p0.size() + o0.size());
    EXPECT_TRUE(std::equal(p0.begin(), p0.end(), p1.begin()));
    EXPECT_TRUE(
        std::equal(o0.begin(), o0.end(),
                   p1.begin() + static_cast<std::ptrdiff_t>(p0.size())));
  }
  {
    FakeIo io;
    io.lines = {"Hello", "And you?"};
    cli::Options o = options_for(dir.path);
    o.print_ids = true;
    o.max_tokens = 3;
    ASSERT_EQ(cli::run(o, io), 0) << io.err;
    EXPECT_NE(io.err.find("reached --max-tokens"), std::string::npos) << io.err;
    const auto p0 = ids_after(io.err, "prompt ids:", 0);
    const auto o0 = ids_after(io.err, "output ids:", 0);
    const auto p1 = ids_after(io.err, "prompt ids:", 1);
    ASSERT_EQ(o0.size(), 3u);
    ASSERT_GT(p1.size(), p0.size() + o0.size());
    EXPECT_TRUE(std::equal(p0.begin(), p0.end(), p1.begin()));
    EXPECT_TRUE(
        std::equal(o0.begin(), o0.end(),
                   p1.begin() + static_cast<std::ptrdiff_t>(p0.size())));
  }
}

TEST_F(Tiny, ResetKeepsSystemMessage) {
  FakeIo io;
  io.lines = {"Hello", "/reset", "Hello"};
  cli::Options o = options_for(dir.path);
  o.system = "Be brief.";
  o.max_tokens = 2;
  o.print_ids = true;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  const auto p0 = ids_after(io.err, "prompt ids:", 0);
  const auto p1 = ids_after(io.err, "prompt ids:", 1);
  EXPECT_EQ(p0, p1);
  const text::Tokenizer tok =
      text::Tokenizer::from_file(dir.path / "tokenizer.json");
  const text::ChatTemplate chat = text::ChatTemplate::load(tok, dir.path);
  const std::vector<text::ChatMessage> with_sys{{"system", "Be brief."},
                                                {"user", "Hello"}};
  const std::vector<text::ChatMessage> default_sys{{"user", "Hello"}};
  EXPECT_EQ(p1, chat.render_ids(with_sys, true));
  EXPECT_NE(p1, chat.render_ids(default_sys, true));
}

TEST_F(Tiny, RefusesTokenizerLargerThanModelVocab) {
  // Added token ids must be contiguous from 1991, so add 1991..2000.
  std::string tok = read_file(dir.path / "tokenizer.json");
  const std::string marker = R"("id":1990,"content":"<|file_sep|>")";
  const std::size_t at = tok.find(marker);
  ASSERT_NE(at, std::string::npos);
  const std::size_t end = tok.find('}', at);
  ASSERT_NE(end, std::string::npos);
  std::string extra;
  for (int id = 1991; id <= 2000; ++id) {
    extra += R"(,{"id":)" + std::to_string(id) + R"(,"content":"<|extra_)" +
             std::to_string(id) +
             R"(|>","single_word":false,"lstrip":false,)"
             R"("rstrip":false,"normalized":false,"special":false})";
  }
  tok.insert(end + 1, extra);
  write_file(dir.path / "tokenizer.json", tok);

  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  FakeIo io;
  EXPECT_EQ(cli::run(o, io), 1);
  EXPECT_TRUE(io.out.empty());
  EXPECT_NE(io.err.find("has more ids than the model's vocabulary"),
            std::string::npos)
      << io.err;
}

TEST_F(Tiny, PromptReadErrors) {
  {
    FakeIo io;
    io.reads = {{cli::Read::TooLong, ""},
                {cli::Read::Ok, "Hello"},
                {cli::Read::End, ""}};
    cli::Options o = options_for(dir.path);
    o.max_tokens = 2;
    ASSERT_EQ(cli::run(o, io), 0) << io.err;
    EXPECT_NE(io.err.find("larger than 16 MiB; ignored"), std::string::npos)
        << io.err;
    EXPECT_FALSE(io.out.empty());
  }
  {
    FakeIo io;
    io.reads = {{cli::Read::Failed, ""}};
    cli::Options o = options_for(dir.path);
    EXPECT_EQ(cli::run(o, io), 1);
    EXPECT_NE(io.err.find("cannot read standard input"), std::string::npos)
        << io.err;
    EXPECT_TRUE(io.out.empty());
  }
}

TEST_F(Tiny, InterruptBeforeAnswerIsNotDiscarded) {
  FakeIo io;
  io.lines = {"Hello", "/exit"};
  io.interrupt_after_read = true;
  cli::Options o = options_for(dir.path);
  o.print_ids = true;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  EXPECT_NE(io.err.find("forge: interrupted"), std::string::npos) << io.err;
  EXPECT_TRUE(ids_after(io.err, "output ids:", 0).empty());
}

TEST_F(Tiny, WriteErrRetriesAfterInterrupt) {
  // Measure the pipe buffer capacity with a chunk size close to the message.
  int probe[2];
  ASSERT_EQ(pipe(probe), 0);
  ASSERT_EQ(fcntl(probe[1], F_SETFL, O_NONBLOCK), 0);
  int cap = 0;
  const std::string chunk(60, 'x');
  while (true) {
    const ssize_t n = write(probe[1], chunk.data(), chunk.size());
    if (n <= 0) break;
    cap += static_cast<int>(n);
  }
  close(probe[0]);
  close(probe[1]);
  ASSERT_GT(cap, 4096);

  Child child(with({"--greedy", "--max-tokens", "1"}));
  ASSERT_TRUE(child.read_until(
      [&] { return child.err_text.find("> ") != std::string::npos; }));

  std::string input;
  const int lines = 2000;
  for (int i = 0; i < lines; ++i) input += "/nope\n";
  child.send(input);

  // Wait until stderr's pipe buffer is nearly full: the child fills the rest
  // and blocks in write() before the signal reaches it. Not "full": Linux
  // starts a new page when a message does not fit, so up to a message per page
  // stays unused.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  int avail = 0;
  while (avail < cap - 1024) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
    ASSERT_EQ(ioctl(child.err, FIONREAD, &avail), 0);
    sched_yield();
  }
  kill(child.pid, SIGINT);

  EXPECT_EQ(child.wait(), 0);
  const std::string unit =
      "forge: unknown command '/nope' (commands: /reset, /exit)\n> ";
  ASSERT_GE(child.err_text.size(), 3u);
  EXPECT_EQ(child.err_text.substr(0, 2), "> ");
  EXPECT_EQ(child.err_text.back(), '\n');
  // Every status line processed before SIGINT must be complete and intact.
  const std::string_view body(child.err_text.data() + 2,
                              child.err_text.size() - 3);
  ASSERT_FALSE(body.empty());
  ASSERT_EQ(body.size() % unit.size(), 0u) << "truncated stderr message";
  for (std::size_t pos = 0; pos < body.size(); pos += unit.size()) {
    ASSERT_EQ(body.substr(pos, unit.size()), unit) << "offset " << pos;
  }
}

TEST_F(Tiny, NewlineRetriesOnEintr) {
  FakeIo io;
  io.eintr_on_newline = 2;
  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  o.max_tokens = 2;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  ASSERT_FALSE(io.out.empty());
  EXPECT_EQ(io.out.back(), '\n');
  EXPECT_EQ(io.err.find("error"), std::string::npos) << io.err;
  EXPECT_EQ(io.err.find("Interrupted"), std::string::npos) << io.err;
}

TEST_F(Tiny, InterruptedWriteReportsCancelled) {
  for (const bool stats : {false, true}) {
    FakeIo io;
    io.fail_after = 1;
    io.fail_once = true;
    io.error = EINTR;
    cli::Options o = options_for(dir.path);
    o.prompt = "Hello";
    o.max_tokens = 4;
    o.stats = stats;
    ASSERT_EQ(cli::run(o, io), 0) << io.err;
    EXPECT_NE(io.err.find(stats ? "stats: stopped: interrupted"
                                : "forge: interrupted"),
              std::string::npos)
        << io.err;
    EXPECT_EQ(io.err.find("output closed"), std::string::npos) << io.err;
  }
}

TEST_F(Tiny, NonSpecialEosIsNotAddedToHistory) {
  // Token 277 ("ar") is not special and is the tiny model's first greedy token.
  write_file(dir.path / "generation_config.json", R"({"eos_token_id":[277]})");
  FakeIo io;
  io.lines = {"Hello", "And you?"};
  cli::Options o = options_for(dir.path);
  o.print_ids = true;
  o.max_tokens = 12;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  EXPECT_EQ(ids_after(io.err, "output ids:", 0),
            (std::vector<std::int32_t>{277}));
  EXPECT_EQ(io.out, "\n\n");
  const text::Tokenizer tok =
      text::Tokenizer::from_file(dir.path / "tokenizer.json");
  const text::ChatTemplate chat = text::ChatTemplate::load(tok, dir.path);
  const std::vector<text::ChatMessage> expected{
      {"user", "Hello"}, {"assistant", ""}, {"user", "And you?"}};
  EXPECT_EQ(ids_after(io.err, "prompt ids:", 1),
            chat.render_ids(expected, true));
}

TEST_F(Tiny, SlashWithTabIsAMessage) {
  FakeIo io;
  io.lines = {"/foo\tbar", "/foo bar", "/nope"};
  cli::Options o = options_for(dir.path);
  o.max_tokens = 2;
  o.print_ids = true;
  ASSERT_EQ(cli::run(o, io), 0) << io.err;
  EXPECT_EQ(io.err.find("unknown command '/foo"), std::string::npos) << io.err;
  EXPECT_NE(io.err.find("unknown command '/nope'"), std::string::npos)
      << io.err;
  EXPECT_EQ(ids_after(io.err, "output ids:", 0).size(), 2u);
  EXPECT_EQ(ids_after(io.err, "output ids:", 1).size(), 2u);
}

TEST_F(Tiny, BackendFallbackReportsToStderrAndLeavesStdoutClean) {
  cli::Options o = options_for(dir.path);
  o.backend = accelerators::BackendChoice::Auto;
  o.prompt = "Hello";
  o.max_tokens = 2;
  cli::Settings cpu_settings;
  cpu_settings.open_engine = [](accelerators::BackendChoice) {
    return accelerators::open_engine(accelerators::BackendChoice::Cpu);
  };
  cli::Settings fallback_settings;
  fallback_settings.open_engine = [](accelerators::BackendChoice choice) {
    EXPECT_EQ(choice, accelerators::BackendChoice::Auto);
    auto opened = accelerators::open_engine(accelerators::BackendChoice::Cpu);
    opened.fallback_reason = "no test GPU";
    return opened;
  };
  FakeIo cpu_io, fb_io;
  ASSERT_EQ(cli::run(o, cpu_io, cpu_settings), 0) << cpu_io.err;
  ASSERT_EQ(cli::run(o, fb_io, fallback_settings), 0) << fb_io.err;
  EXPECT_EQ(fb_io.out, cpu_io.out);
  EXPECT_NE(
      fb_io.err.find("forge: Metal is not available (no test GPU); using the "
                     "CPU"),
      std::string::npos)
      << fb_io.err;
}

TEST_F(Tiny, ModelTheGpuCannotRun) {
  struct Refusing final : accelerators::Engine {
    accelerators::Backend backend() const override {
      return accelerators::Backend::Metal;
    }
    std::string device_name() const override { return "Small GPU"; }
    Allocator* weight_allocator() override { return nullptr; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig&, const models::DecoderWeights&,
        const models::RunnerOptions&) override {
      throw std::logic_error("a refused engine was used");
    }
    std::size_t runner_bytes(const models::DecoderConfig&,
                             const models::RunnerOptions&) const override {
      throw std::logic_error("a refused engine was used");
    }
    std::string refuses(const models::DecoderConfig&) const override {
      return "heads too wide";
    }
  };
  cli::Settings settings;
  settings.open_engine = [](accelerators::BackendChoice) {
    return accelerators::OpenedEngine{std::make_shared<Refusing>(), {}};
  };
  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  o.max_tokens = 4;
  o.greedy = true;
  FakeIo cpu_io;
  ASSERT_EQ(cli::run(o, cpu_io), 0) << cpu_io.err;

  o.backend = accelerators::BackendChoice::Auto;
  FakeIo auto_io;
  ASSERT_EQ(cli::run(o, auto_io, settings), 0) << auto_io.err;
  EXPECT_EQ(auto_io.out, cpu_io.out);
  EXPECT_NE(auto_io.err.find("forge: Metal cannot run this model (heads too "
                             "wide); using the CPU"),
            std::string::npos)
      << auto_io.err;

  o.backend = accelerators::BackendChoice::Metal;
  FakeIo metal_io;
  EXPECT_EQ(cli::run(o, metal_io, settings), 1);
  EXPECT_TRUE(metal_io.out.empty());
  EXPECT_NE(metal_io.err.find("forge: error: --backend metal: heads too wide"),
            std::string::npos)
      << metal_io.err;
}

TEST_F(Tiny, UnavailableMetalFailsBeforeReadingModelDir) {
  cli::Options o = options_for(dir.path / "does-not-exist");
  o.backend = accelerators::BackendChoice::Metal;
  o.prompt = "Hello";
  cli::Settings settings;
  settings.open_engine =
      [](accelerators::BackendChoice choice) -> accelerators::OpenedEngine {
    EXPECT_EQ(choice, accelerators::BackendChoice::Metal);
    throw metal::Unavailable("no Metal here");
  };
  FakeIo io;
  EXPECT_EQ(cli::run(o, io, settings), 1);
  EXPECT_TRUE(io.out.empty());
  EXPECT_NE(io.err.find("forge: error: --backend metal: no Metal here"),
            std::string::npos)
      << io.err;
  EXPECT_EQ(io.err.find("no model directory"), std::string::npos) << io.err;
}

TEST_F(Tiny, MetalWithNoCacheIsUsageError) {
  cli::Options o = options_for(dir.path);
  o.backend = accelerators::BackendChoice::Metal;
  o.no_cache = true;
  o.prompt = "Hello";
  FakeIo io;
  EXPECT_EQ(cli::run(o, io), 2);
  EXPECT_TRUE(io.out.empty());
  EXPECT_NE(io.err.find("--no-cache"), std::string::npos) << io.err;
}

TEST_F(Tiny, StatsReportBackendAndPerAnswerGpuNumbers) {
  struct FakeMetalRunner final : models::SequenceRunner {
    std::unique_ptr<models::SequenceRunner> inner;
    std::uint64_t cmd_bufs = 0;
    std::uint64_t dispatches = 0;
    double seconds = 0.0;

    explicit FakeMetalRunner(std::unique_ptr<models::SequenceRunner> r)
        : inner(std::move(r)) {}
    const models::DecoderConfig& config() const override {
      return inner->config();
    }
    Dim capacity() const override { return inner->capacity(); }
    Dim max_chunk() const override { return inner->max_chunk(); }
    Dim length() const override { return inner->length(); }
    void truncate(Dim length) override { inner->truncate(length); }
    std::span<const float> append(std::span<const std::int32_t> ids,
                                  const std::atomic<bool>* cancel) override {
      auto res = inner->append(ids, cancel);
      ++cmd_bufs;
      dispatches += 10;
      seconds += 0.125;
      return res;
    }
    models::RunnerStats stats() const override {
      models::RunnerStats s;
      s.state_bytes = 2u << 20;
      s.weight_bytes_shared = 3u << 20;
      s.weight_bytes_copied = 1u << 20;
      s.gpu_command_buffers = cmd_bufs;
      s.gpu_dispatches = dispatches;
      s.gpu_seconds = seconds;
      return s;
    }
  };

  struct FakeMetalEngine final : accelerators::Engine {
    accelerators::Backend backend() const override {
      return accelerators::Backend::Metal;
    }
    std::string device_name() const override { return "Test GPU"; }
    Allocator* weight_allocator() override { return nullptr; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig& config,
        const models::DecoderWeights& weights,
        const models::RunnerOptions& options) override {
      return std::make_unique<FakeMetalRunner>(
          models::make_cpu_runner(config, weights, options));
    }
    std::size_t runner_bytes(
        const models::DecoderConfig& config,
        const models::RunnerOptions& options) const override {
      return models::cpu_runner_bytes(config, options);
    }
  };

  // CPU stats.
  {
    cli::Options o = options_for(dir.path);
    o.prompt = "Hello";
    o.max_tokens = 2;
    o.stats = true;
    FakeIo io;
    ASSERT_EQ(cli::run(o, io), 0) << io.err;
    EXPECT_NE(io.err.find("stats: backend cpu"), std::string::npos) << io.err;
    EXPECT_NE(io.err.find("stats: sequence memory "), std::string::npos)
        << io.err;
    EXPECT_EQ(io.err.find("stats: gpu "), std::string::npos) << io.err;
  }

  // Fake Metal stats across two chat turns: each turn prints its own delta,
  // not the cumulative total (max_tokens = 2 runs 2 steps per turn).
  {
    cli::Options o = options_for(dir.path);
    o.backend = accelerators::BackendChoice::Metal;
    o.max_tokens = 2;
    o.stats = true;
    cli::Settings settings;
    settings.open_engine = [](accelerators::BackendChoice) {
      return accelerators::OpenedEngine{std::make_shared<FakeMetalEngine>(),
                                        {}};
    };
    FakeIo io;
    io.lines = {"Hello", "Again"};
    ASSERT_EQ(cli::run(o, io, settings), 0) << io.err;
    EXPECT_NE(io.err.find("stats: backend metal (Test GPU)"), std::string::npos)
        << io.err;
    EXPECT_NE(io.err.find("stats: sequence memory 2 MiB"), std::string::npos)
        << io.err;
    EXPECT_NE(io.err.find("stats: weights shared with the GPU 3 MiB, copied 1 "
                          "MiB"),
              std::string::npos)
        << io.err;
    const std::string per_turn =
        "stats: gpu 2 command buffers, 20 dispatches, 0.250 s";
    const std::size_t first = io.err.find(per_turn);
    ASSERT_NE(first, std::string::npos) << io.err;
    EXPECT_NE(io.err.find(per_turn, first + per_turn.size()), std::string::npos)
        << io.err;
    EXPECT_EQ(io.err.find("stats: gpu 4 command buffers"), std::string::npos)
        << io.err;
  }
}

TEST_F(Tiny, DeviceErrorMidAnswerExitsOneAfterPartialText) {
  struct FailingRunner final : models::SequenceRunner {
    std::unique_ptr<models::SequenceRunner> inner;
    int calls = 0;
    explicit FailingRunner(std::unique_ptr<models::SequenceRunner> r)
        : inner(std::move(r)) {}
    const models::DecoderConfig& config() const override {
      return inner->config();
    }
    Dim capacity() const override { return inner->capacity(); }
    Dim max_chunk() const override { return inner->max_chunk(); }
    Dim length() const override { return inner->length(); }
    void truncate(Dim length) override { inner->truncate(length); }
    std::span<const float> append(std::span<const std::int32_t> ids,
                                  const std::atomic<bool>* cancel) override {
      if (++calls == 2) throw metal::DeviceError("GPU command failed");
      return inner->append(ids, cancel);
    }
    models::RunnerStats stats() const override { return inner->stats(); }
  };

  struct FailingEngine final : accelerators::Engine {
    accelerators::Backend backend() const override {
      return accelerators::Backend::Metal;
    }
    std::string device_name() const override { return "FailingGPU"; }
    Allocator* weight_allocator() override { return nullptr; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig& config,
        const models::DecoderWeights& weights,
        const models::RunnerOptions& options) override {
      return std::make_unique<FailingRunner>(
          models::make_cpu_runner(config, weights, options));
    }
    std::size_t runner_bytes(
        const models::DecoderConfig& config,
        const models::RunnerOptions& options) const override {
      return models::cpu_runner_bytes(config, options);
    }
  };

  cli::Options o = options_for(dir.path);
  o.backend = accelerators::BackendChoice::Metal;
  o.prompt = "Hello";
  o.max_tokens = 4;
  cli::Settings settings;
  settings.open_engine = [](accelerators::BackendChoice) {
    return accelerators::OpenedEngine{std::make_shared<FailingEngine>(), {}};
  };
  FakeIo io;
  EXPECT_EQ(cli::run(o, io, settings), 1);
  EXPECT_FALSE(io.out.empty());
  EXPECT_EQ(io.out.back(), '\n');
  EXPECT_NE(io.err.find("GPU command failed"), std::string::npos) << io.err;
}

TEST_F(Tiny, EngineOutlivesWeights) {
  struct TrackingAllocator final : Allocator {
    int live = 0;
    int total = 0;
    bool engine_destroyed = false;
    bool freed_after_engine = false;

    void* allocate(std::size_t n, std::size_t alignment) override {
      ++live;
      ++total;
      return default_cpu_allocator().allocate(n, alignment);
    }
    void deallocate(void* p, std::size_t n,
                    std::size_t alignment) noexcept override {
      if (engine_destroyed) freed_after_engine = true;
      --live;
      default_cpu_allocator().deallocate(p, n, alignment);
    }
  };

  struct TrackingEngine final : accelerators::Engine {
    TrackingAllocator& alloc;
    int live_at_destroy = -1;
    explicit TrackingEngine(TrackingAllocator& a) : alloc(a) {}
    ~TrackingEngine() override {
      live_at_destroy = alloc.live;
      alloc.engine_destroyed = true;
    }
    accelerators::Backend backend() const override {
      return accelerators::Backend::Cpu;
    }
    std::string device_name() const override { return ""; }
    Allocator* weight_allocator() override { return &alloc; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig& config,
        const models::DecoderWeights& weights,
        const models::RunnerOptions& options) override {
      return models::make_cpu_runner(config, weights, options);
    }
    std::size_t runner_bytes(
        const models::DecoderConfig& config,
        const models::RunnerOptions& options) const override {
      return models::cpu_runner_bytes(config, options);
    }
  };

  TrackingAllocator alloc;
  std::shared_ptr<TrackingEngine> engine;
  cli::Options o = options_for(dir.path);
  o.prompt = "Hello";
  o.max_tokens = 2;
  cli::Settings settings;
  settings.open_engine = [&](accelerators::BackendChoice) {
    engine = std::make_shared<TrackingEngine>(alloc);
    return accelerators::OpenedEngine{engine, {}};
  };
  FakeIo io;
  ASSERT_EQ(cli::run(o, io, settings), 0) << io.err;
  // Release our handle so run()'s destruction order is checked directly.
  std::weak_ptr<TrackingEngine> weak = engine;
  engine.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_GT(alloc.total, 0);
  EXPECT_EQ(alloc.live, 0);
  EXPECT_FALSE(alloc.freed_after_engine);
}

}  // namespace
