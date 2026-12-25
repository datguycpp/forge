#include <gtest/gtest.h>

#include <algorithm>
#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/cli/generate.hpp>
#include <forge/cli/options.hpp>
#include <map>
#include <sstream>

#include "cli_test_util.hpp"

namespace {

using namespace forge;
using cli::StopReason;

const text::Tokenizer& tokenizer() {
  static const auto t = text::Tokenizer::from_file(
      std::filesystem::path(FORGE_TOKENIZER_DATA_DIR) / "tokenizer.json");
  return t;
}

std::int32_t id_of(std::string_view content) {
  const auto id = tokenizer().token_to_id(content);
  if (!id) throw std::runtime_error("no token " + std::string(content));
  return *id;
}

// The token of one byte, by its spelling in the byte-level alphabet.
std::int32_t byte_token(unsigned char byte) {
  char32_t next = 0x100, c = 0;
  for (int b = 0; b <= byte; ++b) {
    const bool printable =
        (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    c = printable ? static_cast<char32_t>(b) : next++;
  }
  std::string s;
  if (c < 0x80) {
    s += static_cast<char>(c);
  } else {
    s += static_cast<char>(0xC0 | (c >> 6));
    s += static_cast<char>(0x80 | (c & 0x3F));
  }
  return id_of(s);
}

// Logits from a script: step n of a generation gets `steps[n]`, a map from id
// to logit over a background of zero.
struct Scripted : cli::LogitsSource {
  std::vector<std::map<std::int32_t, float>> steps;
  std::int64_t positions = 1000;
  std::size_t prompt = 0;  // length of the first sequence seen
  std::vector<float> logits;
  std::vector<std::size_t> lengths;  // of every sequence run
  std::int64_t reserved = 0;
  int cancel_at = -1;      // return nothing at this step
  std::int32_t extra = 0;  // model ids beyond the tokenizer's

  std::int32_t vocab_size() const override {
    return static_cast<std::int32_t>(tokenizer().vocab_size()) + extra;
  }
  std::int64_t max_positions() const override { return positions; }
  std::size_t bytes_required(std::int64_t n) const override {
    return static_cast<std::size_t>(n * n);
  }
  void reserve(std::int64_t capacity, std::size_t) override {
    reserved = capacity;
  }
  std::span<const float> next(std::span<const std::int32_t> ids,
                              const std::atomic<bool>*) override {
    if (lengths.empty()) prompt = ids.size();
    lengths.push_back(ids.size());
    EXPECT_LE(static_cast<std::int64_t>(ids.size()), reserved);
    const std::size_t step = ids.size() - prompt;
    if (static_cast<int>(step) == cancel_at) return {};
    logits.assign(static_cast<std::size_t>(vocab_size()), 0.0f);
    for (const auto& [id, value] : steps.at(std::min(step, steps.size() - 1))) {
      logits[static_cast<std::size_t>(id)] = value;
    }
    return logits;
  }

  static Scripted sequence(const std::vector<std::int32_t>& ids) {
    Scripted s;
    for (const std::int32_t id : ids) s.steps.push_back({{id, 10.0f}});
    return s;
  }
};

struct Outcome {
  cli::Generation g;
  std::vector<std::string> pieces;
  std::string text() const {
    std::string out;
    for (const std::string& p : pieces) out += p;
    return out;
  }
};

Outcome play(cli::LogitsSource& source, const std::vector<std::int32_t>& prompt,
             cli::GenerateOptions options, float penalty = 1.0f) {
  sampling::Sampler sampler(source.vocab_size(), {1.0f, 0, 1.0f, penalty, true},
                            1);
  Outcome r;
  r.g = cli::generate(source, tokenizer(), prompt, sampler, options,
                      [&](std::string_view piece) {
                        r.pieces.emplace_back(piece);
                        return true;
                      });
  return r;
}

TEST(Generate, StopsAtEveryEosNotOnlyTheFirst) {
  const std::int32_t a = byte_token('a'), b = byte_token('b'),
                     c = byte_token('c'), d = byte_token('d');
  for (const std::int64_t eos : {c, d}) {
    Scripted source =
        Scripted::sequence({a, b, static_cast<std::int32_t>(eos), a});
    cli::GenerateOptions options;
    options.max_new_tokens = 4;
    options.eos = {c, d};
    const Outcome r = play(source, {a}, options);
    EXPECT_EQ(r.g.reason, StopReason::Eos);
    EXPECT_EQ(r.g.ids, (std::vector<std::int32_t>{
                           a, b, static_cast<std::int32_t>(eos)}));
    EXPECT_EQ(r.text(), "ab") << "the EOS token is not printed";
  }
}

TEST(Generate, StopIdsAreThoseOfBothFiles) {
  forge::cli_test::TempDir dir;
  forge::cli_test::compose_tiny_model(dir.path);
  models::LoadedModel model = models::load_model(dir.path);
  model.model_config.eos_token_ids = {7};
  model.generation->eos_token_ids = {9, 7, 8};
  EXPECT_EQ(cli::stop_ids(model), (std::vector<std::int64_t>{7, 8, 9}));
  model.generation.reset();
  EXPECT_EQ(cli::stop_ids(model), (std::vector<std::int64_t>{7}));
}

TEST(Generate, PenaltyHistoryIsThePromptAndTheGeneratedTokens) {
  const std::int32_t a = byte_token('a'), b = byte_token('b'),
                     c = byte_token('c');
  Scripted source;
  source.steps = {{{a, 10.0f}, {b, 9.0f}, {c, 8.0f}}};
  cli::GenerateOptions options;
  options.max_new_tokens = 3;
  // a is in the prompt: 10 / 1.5 < 9, so b. Then b is history: c. Then all
  // three are penalised and a wins again.
  const Outcome r = play(source, {a}, options, 1.5f);
  EXPECT_EQ(r.g.ids, (std::vector<std::int32_t>{b, c, a}));
  EXPECT_EQ(source.lengths, (std::vector<std::size_t>{1, 2, 3}));
}

TEST(Generate, StreamsWholeCharactersAndLosesNone) {
  const std::string want = "é€🚀 ok";
  std::vector<std::int32_t> ids;
  for (const char c : want) ids.push_back(byte_token(c));
  Scripted source = Scripted::sequence(ids);
  cli::GenerateOptions options;
  options.max_new_tokens = static_cast<std::int64_t>(ids.size());
  const Outcome r = play(source, {byte_token('x')}, options);
  EXPECT_EQ(r.g.ids, ids);
  EXPECT_EQ(r.text(), want);
  EXPECT_EQ(r.text(), tokenizer().decode(r.g.ids));
  EXPECT_EQ(r.pieces,
            (std::vector<std::string>{"é", "€", "🚀", " ", "o", "k"}));
  for (const std::string& piece : r.pieces) {
    EXPECT_TRUE(cli::is_valid_utf8(piece));
  }
}

TEST(Generate, AnIncompleteCharacterAtTheEndIsReplacedNotDropped) {
  Scripted source =
      Scripted::sequence({byte_token('a'), byte_token(0xF0), byte_token(0x9F)});
  cli::GenerateOptions options;
  options.max_new_tokens = 3;
  const Outcome r = play(source, {byte_token('x')}, options);
  EXPECT_EQ(r.text(), "a\xEF\xBF\xBD");
  EXPECT_EQ(r.g.reason, StopReason::MaxTokens);
}

TEST(Generate, SpecialTokensAreNotPrinted) {
  Scripted source = Scripted::sequence(
      {byte_token('a'), id_of("<|im_start|>"), byte_token('b')});
  cli::GenerateOptions options;
  options.max_new_tokens = 3;
  EXPECT_EQ(play(source, {byte_token('x')}, options).text(), "ab");
}

// A model may have more rows than the tokenizer has ids.
TEST(Generate, AnIdWithoutATokenPrintsNothing) {
  const std::int32_t a = byte_token('a');
  const auto unknown = static_cast<std::int32_t>(tokenizer().vocab_size()) + 3;
  Scripted source = Scripted::sequence({a, unknown, a});
  source.extra = 8;
  cli::GenerateOptions options;
  options.max_new_tokens = 3;
  const Outcome r = play(source, {a}, options);
  EXPECT_EQ(r.g.ids, (std::vector<std::int32_t>{a, unknown, a}));
  EXPECT_EQ(r.text(), "aa");
  EXPECT_EQ(tokenizer().decode(r.g.ids), "aa");
}

std::shared_ptr<accelerators::Engine> cpu_engine() {
  return accelerators::open_engine(accelerators::BackendChoice::Cpu).engine;
}

// F-19's tiny models come with the continuation its F64 reference gives.
TEST(Generate, ContinuesTheTinyModelsLikeTheirReference) {
  for (const char* name : {"tied", "untied"}) {
    const auto dir = std::filesystem::path(FORGE_TINY_MODEL_DIR) / name;
    std::istringstream file(forge::cli_test::read_file(dir / "greedy.txt"));
    std::vector<std::int32_t> prompt, want, *into = &prompt;
    for (std::string word; file >> word;) {
      if (word == "prompt") continue;
      if (word == "continuation") {
        into = &want;
        continue;
      }
      into->push_back(std::stoi(word));
    }
    ASSERT_FALSE(want.empty()) << name;
    const models::LoadedModel model = models::load_model(dir);
    cli::DecoderSource source(model, cpu_engine());
    cli::UncachedDecoderSource uncached(model);
    cli::GenerateOptions options;  // no EOS: the reference has none
    options.max_new_tokens = static_cast<std::int64_t>(want.size());
    EXPECT_EQ(play(source, prompt, options).g.ids, want) << name;
    EXPECT_EQ(play(uncached, prompt, options).g.ids, want) << name;
  }
}

TEST(Generate, ContextLimit) {
  const std::int32_t a = byte_token('a');
  Scripted source = Scripted::sequence({a});
  source.positions = 6;
  cli::GenerateOptions options;
  options.max_new_tokens = 100;
  const Outcome r = play(source, {a, a, a}, options);
  EXPECT_EQ(r.g.reason, StopReason::ContextLimit);
  EXPECT_EQ(r.g.ids.size(), 3u) << "prompt and new tokens fill 6 positions";
  EXPECT_EQ(source.reserved, 5);

  // One position left is one token; none left is refused before any work.
  Scripted full = Scripted::sequence({a});
  full.positions = 6;
  EXPECT_EQ(play(full, {a, a, a, a, a}, options).g.ids.size(), 1u);
  Scripted over = Scripted::sequence({a});
  over.positions = 6;
  EXPECT_THROW(play(over, {a, a, a, a, a, a}, options), cli::PromptTooLong);
  EXPECT_EQ(over.reserved, 0);
  EXPECT_TRUE(over.lengths.empty());
}

TEST(Generate, MemoryLimit) {
  const std::int32_t a = byte_token('a');
  cli::GenerateOptions options;
  options.max_new_tokens = 100;
  options.memory_limit = 30;  // the fake needs n^2: 5 positions fit
  Scripted source = Scripted::sequence({a});
  const Outcome r = play(source, {a, a}, options);
  EXPECT_EQ(r.g.reason, StopReason::MemoryLimit);
  EXPECT_EQ(source.reserved, 5);
  EXPECT_EQ(r.g.ids.size(), 4u);

  Scripted over = Scripted::sequence({a});
  EXPECT_THROW(play(over, {a, a, a, a, a, a}, options), cli::PromptTooLong);
  EXPECT_TRUE(over.lengths.empty());
}

TEST(Generate, RefusesBadPrompts) {
  Scripted source = Scripted::sequence({byte_token('a')});
  EXPECT_THROW(play(source, {}, {}), cli::PromptTooLong);
  EXPECT_THROW(play(source, {-1}, {}), std::invalid_argument);
  EXPECT_THROW(play(source, {source.vocab_size()}, {}), std::invalid_argument);
  EXPECT_TRUE(source.lengths.empty());
}

TEST(Generate, Cancel) {
  const std::int32_t a = byte_token('a');
  std::atomic<bool> flag{false};
  cli::GenerateOptions options;
  options.max_new_tokens = 10;
  options.cancel = &flag;
  Scripted source = Scripted::sequence({a});
  sampling::Sampler sampler(source.vocab_size(), {1, 0, 1, 1, true}, 1);
  int pieces = 0;
  const std::vector<std::int32_t> prompt{a};
  const auto g = cli::generate(source, tokenizer(), prompt, sampler, options,
                               [&](std::string_view) {
                                 if (++pieces == 2) flag = true;
                                 return true;
                               });
  EXPECT_EQ(g.reason, StopReason::Cancelled);
  EXPECT_EQ(g.ids.size(), 2u);

  // A source that gave up in the middle of a pass.
  flag = false;
  Scripted gives_up = Scripted::sequence({a});
  gives_up.cancel_at = 3;
  const Outcome r = play(gives_up, {a}, options);
  EXPECT_EQ(r.g.reason, StopReason::Cancelled);
  EXPECT_EQ(r.text(), "aaa");
}

TEST(Generate, AClosedSinkStops) {
  const std::int32_t a = byte_token('a');
  Scripted source = Scripted::sequence({a});
  sampling::Sampler sampler(source.vocab_size(), {1, 0, 1, 1, true}, 1);
  const std::vector<std::int32_t> prompt{a};
  const auto g = cli::generate(source, tokenizer(), prompt, sampler, {},
                               [](std::string_view) { return false; });
  EXPECT_EQ(g.reason, StopReason::OutputClosed);
  EXPECT_EQ(g.ids.size(), 1u);
}

TEST(Generate, DecoderSourceStopsForACancelAndRunsWithout) {
  forge::cli_test::TempDir dir;
  forge::cli_test::compose_tiny_model(dir.path);
  const models::LoadedModel model = models::load_model(dir.path);
  cli::DecoderSource cached(model, cpu_engine());
  cli::UncachedDecoderSource uncached(model);
  for (cli::LogitsSource* each :
       std::initializer_list<cli::LogitsSource*>{&cached, &uncached}) {
    cli::LogitsSource& source = *each;
    const std::vector<std::int32_t> ids{1, 2, 3};
    EXPECT_THROW(source.next(ids, nullptr), std::invalid_argument);
    source.reserve(3, static_cast<std::size_t>(-1));
    std::atomic<bool> flag{true};
    EXPECT_TRUE(source.next(ids, &flag).empty());
    flag = false;
    const auto checked = source.next(ids, &flag);
    const std::vector<float> first(checked.begin(), checked.end());
    ASSERT_EQ(first.size(), 2000u);
    const auto plain = source.next(ids, nullptr);
    EXPECT_TRUE(std::equal(first.begin(), first.end(), plain.begin()));
  }
}

// Turns that share a start, diverge, shrink, grow and are cancelled: every
// call gives the uncached bits, and only the common prefix is kept.
TEST(Generate, DecoderSourceKeepsTheCommonPrefixAndGivesTheUncachedBits) {
  forge::cli_test::TempDir dir;
  forge::cli_test::compose_tiny_model(dir.path);
  const models::LoadedModel model = models::load_model(dir.path);
  cli::DecoderSource cached(model, cpu_engine());
  cli::UncachedDecoderSource uncached(model);
  const std::size_t all = static_cast<std::size_t>(-1);
  cached.reserve(8, all);
  uncached.reserve(128, all);
  struct Turn {
    std::vector<std::int32_t> ids;
    std::int64_t reused;
  };
  const Turn turns[] = {{{1, 2, 3}, 0},
                        {{1, 2, 3, 4}, 3},
                        {{1, 2, 3, 4}, 3},
                        {{1, 2, 9, 4, 5}, 2},
                        {{1, 2}, 1},
                        {{7}, 0},
                        {{7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1}};
  for (const Turn& t : turns) {
    // Beyond what was asked for, but within the whole context: no new cache.
    if (t.ids.size() > 8) cached.reserve(10, all);
    const auto got = cached.next(t.ids, nullptr);
    const auto want = uncached.next(t.ids, nullptr);
    ASSERT_EQ(got.size(), want.size());
    EXPECT_TRUE(std::equal(got.begin(), got.end(), want.begin()))
        << t.ids.size();
    EXPECT_EQ(cached.reused_positions(), t.reused) << t.ids.size();
  }
  // A limit below the whole context: the cache has what was asked for, and
  // growing it starts afresh.
  cli::DecoderSource small(model, cpu_engine());
  small.reserve(4, small.bytes_required(4));
  const std::vector<std::int32_t> ids{1, 2, 3, 4, 5};
  EXPECT_THROW(small.next(ids, nullptr), std::invalid_argument);
  small.next(std::span(ids).first(4), nullptr);
  small.reserve(5, small.bytes_required(5));
  const auto got = small.next(ids, nullptr);
  const auto want = uncached.next(ids, nullptr);
  EXPECT_TRUE(std::equal(got.begin(), got.end(), want.begin()));
  EXPECT_EQ(small.reused_positions(), 0);
}

TEST(Generate, DecoderSourceIdsFollowLengthAfterDeviceError) {
  struct RecordingRunner final : models::SequenceRunner {
    models::DecoderConfig cfg;
    Dim cap = 0;
    Dim len = 0;
    int throw_on_call = 0;
    Dim advance_before_throw = 0;
    int calls = 0;
    std::vector<std::int32_t> last_appended;
    std::vector<float> logits;

    RecordingRunner(models::DecoderConfig c, Dim capacity, int fail_at,
                    Dim partial)
        : cfg(c),
          cap(capacity),
          throw_on_call(fail_at),
          advance_before_throw(partial),
          logits(static_cast<std::size_t>(c.vocab), 0.0f) {}

    const models::DecoderConfig& config() const override { return cfg; }
    Dim capacity() const override { return cap; }
    Dim max_chunk() const override { return 1; }
    Dim length() const override { return len; }
    void truncate(Dim length) override { len = length; }
    std::span<const float> append(std::span<const std::int32_t> ids,
                                  const std::atomic<bool>*) override {
      ++calls;
      last_appended.assign(ids.begin(), ids.end());
      if (calls == throw_on_call) {
        len += advance_before_throw;
        throw metal::DeviceError("boom");
      }
      len += static_cast<Dim>(ids.size());
      return logits;
    }
    models::RunnerStats stats() const override { return {}; }
  };

  struct FakeEngine final : accelerators::Engine {
    RecordingRunner* last = nullptr;
    accelerators::Backend backend() const override {
      return accelerators::Backend::Metal;
    }
    std::string device_name() const override { return "FakeGPU"; }
    Allocator* weight_allocator() override { return nullptr; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig& config, const models::DecoderWeights&,
        const models::RunnerOptions& options) override {
      auto r =
          std::make_unique<RecordingRunner>(config, options.capacity, 2, 1);
      last = r.get();
      return r;
    }
    std::size_t runner_bytes(const models::DecoderConfig&,
                             const models::RunnerOptions&) const override {
      return 64;
    }
  };

  forge::cli_test::TempDir dir;
  forge::cli_test::compose_tiny_model(dir.path);
  const models::LoadedModel model = models::load_model(dir.path);
  auto engine = std::make_shared<FakeEngine>();
  cli::DecoderSource source(model, engine);
  source.reserve(16, static_cast<std::size_t>(-1));

  // First call stores {1, 2, 3, 4}.
  source.next(std::vector<std::int32_t>{1, 2, 3, 4}, nullptr);
  EXPECT_EQ(source.reused_positions(), 0);
  // Second call keeps {1, 2}, appends {7, 8, 9}; runner commits 7 then throws.
  EXPECT_THROW(source.next(std::vector<std::int32_t>{1, 2, 7, 8, 9}, nullptr),
               metal::DeviceError);
  EXPECT_EQ(source.reused_positions(), 2);
  // Third call must see {1, 2, 7} as cached and append only {10}.
  source.next(std::vector<std::int32_t>{1, 2, 7, 10}, nullptr);
  EXPECT_EQ(source.reused_positions(), 3);
  EXPECT_EQ(engine->last->last_appended, (std::vector<std::int32_t>{10}));
}

// The GPU holds a whole cache from its first use, the CPU only what is filled.
TEST(Generate, DecoderSourceReservesRoomByBackend) {
  struct Runner final : models::SequenceRunner {
    models::DecoderConfig cfg;
    Dim cap;
    Runner(const models::DecoderConfig& c, Dim capacity)
        : cfg(c), cap(capacity) {}
    const models::DecoderConfig& config() const override { return cfg; }
    Dim capacity() const override { return cap; }
    Dim max_chunk() const override { return 1; }
    Dim length() const override { return 0; }
    void truncate(Dim) override {}
    std::span<const float> append(std::span<const std::int32_t>,
                                  const std::atomic<bool>*) override {
      return {};
    }
    models::RunnerStats stats() const override { return {}; }
  };
  struct Engine final : accelerators::Engine {
    accelerators::Backend kind;
    std::vector<Dim> made;
    explicit Engine(accelerators::Backend k) : kind(k) {}
    accelerators::Backend backend() const override { return kind; }
    std::string device_name() const override { return ""; }
    Allocator* weight_allocator() override { return nullptr; }
    std::unique_ptr<models::SequenceRunner> make_runner(
        const models::DecoderConfig& config, const models::DecoderWeights&,
        const models::RunnerOptions& options) override {
      made.push_back(options.capacity);
      return std::make_unique<Runner>(config, options.capacity);
    }
    std::size_t runner_bytes(
        const models::DecoderConfig&,
        const models::RunnerOptions& options) const override {
      return static_cast<std::size_t>(options.capacity);
    }
  };

  forge::cli_test::TempDir dir;
  forge::cli_test::compose_tiny_model(dir.path);
  models::LoadedModel model = models::load_model(dir.path);
  model.config.max_positions = 20000;
  constexpr auto kNoLimit = static_cast<std::size_t>(-1);
  {
    auto engine = std::make_shared<Engine>(accelerators::Backend::Metal);
    cli::DecoderSource source(model, engine);
    source.reserve(16, kNoLimit);
    source.reserve(4096, kNoLimit);  // fits
    source.reserve(4097, kNoLimit);
    source.reserve(17000, kNoLimit);
    EXPECT_EQ(engine->made, (std::vector<Dim>{4096, 8192, 20000}));
  }
  {
    auto engine = std::make_shared<Engine>(accelerators::Backend::Metal);
    cli::DecoderSource source(model, engine);
    source.reserve(16, 4095);  // no memory for more than asked
    EXPECT_EQ(engine->made, (std::vector<Dim>{16}));
  }
  {
    auto engine = std::make_shared<Engine>(accelerators::Backend::Cpu);
    cli::DecoderSource source(model, engine);
    source.reserve(16, kNoLimit);
    EXPECT_EQ(engine->made, (std::vector<Dim>{20000}));
  }
}

}  // namespace
