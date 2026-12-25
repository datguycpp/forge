#include "forge/cli/app.hpp"

#include <sys/resource.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#endif

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/cli/generate.hpp>
#include <forge/formats/json.hpp>
#include <forge/formats/printable.hpp>
#include <forge/models/generation_defaults.hpp>
#include <forge/models/loader.hpp>
#include <forge/ops.hpp>
#include <forge/text/chat.hpp>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace forge::cli {
namespace {

using formats::printable;

constexpr std::size_t kMaxInputBytes = 16u << 20;
constexpr std::size_t kMaxPathShown = 1024;
constexpr std::int64_t kDefaultMaxTokens = 512;

// Ends the program with an exit code; the message is already printed.
struct Stop {
  int code;
};

void say(Io& io, const std::string& line) { io.write_err(line + "\n"); }

[[noreturn]] void die(Io& io, const std::string& message, int code = 1) {
  say(io, "forge: error: " + message);
  throw Stop{code};
}

// Standard output: stops the program when it cannot be written any more.
void write_out(Io& io, std::string_view text) {
  int error = 0;
  do {
    error = io.write_out(text);
  } while (error == EINTR);
  if (error == 0) return;
  if (error == EPIPE) throw Stop{0};  // the reader has had enough
  die(io,
      "cannot write standard output: " + std::system_category().message(error));
}

std::string shown(const std::filesystem::path& path) {
  return "'" + printable(path.string(), kMaxPathShown) + "'";
}

// An exception's message on one safe line. The readers escape what they quote
// from a file, so escaping such a message again would only double its
// backslashes; anything else in it that is unsafe is escaped here.
std::string message_of(std::string_view text) {
  std::string plain(text);
  std::erase(plain, '\\');
  return printable(plain, 4096) == plain ? std::string(text)
                                         : printable(text, 4096);
}

std::string message_of(const std::exception& e) { return message_of(e.what()); }

// Runs a loading step and turns whatever it throws into one line that names
// what was being read.
template <class F>
auto loading(Io& io, const std::string& what, F&& step) {
  try {
    return step();
  } catch (const std::bad_alloc&) {
    die(io, "out of memory while loading " + what);
  } catch (const std::exception& e) {
    die(io, "cannot load " + what + ": " + message_of(e));
  }
}

std::size_t half_of_memory() {
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page = ::sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page <= 0) return static_cast<std::size_t>(-1);
  return static_cast<std::size_t>(pages) / 2 * static_cast<std::size_t>(page);
}

std::size_t peak_memory_bytes() {
  rusage usage{};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#ifdef __APPLE__
  return static_cast<std::size_t>(usage.ru_maxrss);
#else
  return static_cast<std::size_t>(usage.ru_maxrss) * 1024;
#endif
}

// The most memory the process was charged for, GPU buffers included, which the
// resident set leaves out. 0 where the system does not say.
std::size_t peak_footprint_bytes() {
#ifdef __APPLE__
  rusage_info_v4 info{};
  if (::proc_pid_rusage(::getpid(), RUSAGE_INFO_V4,
                        reinterpret_cast<rusage_info_t*>(&info)) == 0) {
    return static_cast<std::size_t>(info.ri_lifetime_max_phys_footprint);
  }
#endif
  return 0;
}

std::string fixed(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.3f", value);
  return buffer;
}

std::string ids_line(const char* label, const std::vector<std::int32_t>& ids) {
  std::string out = label;
  for (const std::int32_t id : ids) out += ' ' + std::to_string(id);
  return out;
}

const char* describe(StopReason reason) {
  switch (reason) {
    case StopReason::Eos:
      return "end of sequence";
    case StopReason::MaxTokens:
      return "reached --max-tokens";
    case StopReason::ContextLimit:
      return "reached the model's context limit";
    case StopReason::MemoryLimit:
      return "reached the memory limit";
    case StopReason::Cancelled:
      return "interrupted";
    case StopReason::OutputClosed:
      return "output closed";
  }
  return "unknown";
}

// What every answer needs.
struct Session {
  const Options& options;
  Io& io;
  const text::Tokenizer& tokenizer;
  LogitsSource& source;
  accelerators::Backend backend;
  sampling::Sampler& sampler;
  GenerateOptions generate_options;

  Generation answer(const std::vector<std::int32_t>& prompt) {
    // Throws for a prompt that does not fit, before anything is reported.
    plan(source, static_cast<std::int64_t>(prompt.size()),
         generate_options.max_new_tokens, generate_options.memory_limit);
    if (options.print_ids) say(io, ids_line("prompt ids:", prompt));
    const std::optional<SourceStats> before = source.runner_stats();
    const bool terminal = io.out_is_terminal();
    int write_error = 0;
    bool wrote_any = false;
    Generation g;
    try {
      g = generate(source, tokenizer, prompt, sampler, generate_options,
                   [&](std::string_view piece) {
                     write_error = terminal ? io.write_out(terminal_safe(piece))
                                            : io.write_out(piece);
                     if (write_error == 0) wrote_any = true;
                     return write_error == 0;
                   });
    } catch (const metal::DeviceError&) {
      if (wrote_any) static_cast<void>(io.write_out("\n"));
      throw;
    }
    if (write_error == EPIPE) throw Stop{0};
    // An interrupted blocking write is the user's Ctrl-C, not a failure.
    if (write_error == EINTR) {
      g.reason = StopReason::Cancelled;
    } else if (write_error != 0) {
      die(io, "cannot write standard output: " +
                  std::system_category().message(write_error));
    }
    write_out(io, "\n");

    if (options.print_ids) say(io, ids_line("output ids:", g.ids));
    if (options.stats) {
      say(io, "stats: prompt tokens " + std::to_string(prompt.size()));
      say(io, "stats: prompt tokens from the cache " +
                  std::to_string(g.reused_tokens));
      say(io, "stats: new tokens " + std::to_string(g.ids.size()));
      say(io,
          "stats: time to first token " + fixed(g.first_token_seconds) + " s");
      const double rest = g.total_seconds - g.first_token_seconds;
      if (g.ids.size() > 1 && rest > 0) {
        say(io, "stats: tokens/s after the first " +
                    fixed(static_cast<double>(g.ids.size() - 1) / rest));
      }
      say(io, "stats: generation time " + fixed(g.total_seconds) + " s");
      say(io, "stats: peak memory " +
                  std::to_string(peak_memory_bytes() >> 20) + " MiB");
      if (const std::optional<SourceStats> after = source.runner_stats()) {
        say(io, "stats: sequence memory " +
                    std::to_string(after->stats.state_bytes >> 20) + " MiB");
        if (backend == accelerators::Backend::Metal) {
          const bool same = before && before->runner_id == after->runner_id;
          const std::uint64_t cmd_bufs =
              after->stats.gpu_command_buffers -
              (same ? before->stats.gpu_command_buffers : 0);
          const std::uint64_t dispatches =
              after->stats.gpu_dispatches -
              (same ? before->stats.gpu_dispatches : 0);
          const double gpu_secs = after->stats.gpu_seconds -
                                  (same ? before->stats.gpu_seconds : 0.0);
          say(io, "stats: peak memory with GPU buffers " +
                      std::to_string(peak_footprint_bytes() >> 20) + " MiB");
          say(io, "stats: weights shared with the GPU " +
                      std::to_string(after->stats.weight_bytes_shared >> 20) +
                      " MiB, copied " +
                      std::to_string(after->stats.weight_bytes_copied >> 20) +
                      " MiB");
          say(io, "stats: gpu " + std::to_string(cmd_bufs) +
                      " command buffers, " + std::to_string(dispatches) +
                      " dispatches, " + fixed(gpu_secs) + " s");
        }
      }
      say(io, std::string("stats: stopped: ") + describe(g.reason));
    } else if (g.reason != StopReason::Eos) {
      say(io, std::string("forge: ") + describe(g.reason));
    }
    return g;
  }
};

void one_shot(Session& s, const text::ChatTemplate* chat) {
  std::string prompt = *s.options.prompt;
  if (prompt == "-") {
    switch (s.io.read_all(prompt, kMaxInputBytes)) {
      case Read::Ok:
        break;
      case Read::TooLong:
        die(s.io, "the prompt on standard input is larger than 16 MiB");
      default:
        die(s.io, "cannot read standard input");
    }
    if (!is_valid_utf8(prompt)) {
      die(s.io, "the prompt on standard input is not valid UTF-8", 2);
    }
  }
  std::vector<std::int32_t> ids;
  if (chat == nullptr) {
    ids = s.tokenizer.encode(prompt);
  } else {
    std::vector<text::ChatMessage> messages;
    if (s.options.system) {
      messages.push_back({"system", *s.options.system});
    }
    messages.push_back({"user", prompt});
    ids = chat->render_ids(messages, true);
  }
  s.answer(ids);
}

void interactive(Session& s, const text::ChatTemplate& chat) {
  std::vector<text::ChatMessage> start;
  if (s.options.system) start.push_back({"system", *s.options.system});
  std::vector<text::ChatMessage> messages = start;

  s.generate_options.cancel = s.io.catch_interrupts();
  if (s.io.in_is_terminal()) {
    say(s.io, "Chat: /reset, /exit, Ctrl-C stops an answer.");
  }
  for (;;) {
    s.io.write_err("> ");
    std::string line;
    switch (s.io.read_line(line, kMaxInputBytes)) {
      case Read::Ok:
        break;
      case Read::End:
      case Read::Interrupted:
        s.io.write_err("\n");
        return;
      case Read::TooLong:
        say(s.io, "forge: that line is larger than 16 MiB; ignored");
        continue;
      case Read::Failed:
        die(s.io, "cannot read standard input");
    }
    if (line.empty()) continue;
    if (line == "/exit") return;
    if (line == "/reset") {
      messages = start;
      say(s.io, "forge: conversation cleared");
      continue;
    }
    if (line[0] == '/' && line.find_first_of(" \t") == std::string::npos) {
      say(s.io, "forge: unknown command '" + printable(line) +
                    "' (commands: /reset, /exit)");
      continue;
    }
    if (!is_valid_utf8(line)) {
      say(s.io, "forge: that line is not valid UTF-8; ignored");
      continue;
    }

    messages.push_back({"user", std::move(line)});
    const std::vector<std::int32_t> ids = chat.render_ids(messages, true);
    try {
      const Generation g = s.answer(ids);
      std::span<const std::int32_t> shown_ids = g.ids;
      if (g.reason == StopReason::Eos && !shown_ids.empty()) {
        shown_ids = shown_ids.first(shown_ids.size() - 1);
      }
      // What the user saw is what the model is told it said.
      messages.push_back({"assistant", s.tokenizer.decode(shown_ids)});
    } catch (const PromptTooLong& e) {
      messages.pop_back();
      say(s.io, std::string("forge: the conversation no longer fits: ") +
                    e.what() + ". Type /reset to start over.");
    }
    s.io.clear_interrupt();
  }
}

void run_checked(const Options& options, Io& io, const Settings& settings) {
  if (options.no_cache &&
      options.backend == accelerators::BackendChoice::Metal) {
    die(io, "--no-cache runs on the CPU only", 2);
  }
  if (options.no_cache && options.weights != models::WeightType::Auto &&
      options.weights != models::WeightType::F32) {
    die(io, "--no-cache runs with f32 weights only", 2);
  }
  const accelerators::BackendChoice choice =
      options.no_cache ? accelerators::BackendChoice::Cpu : options.backend;
  // Opened before reading any model file so an unusable --backend metal fails
  // at once; declared before `model` so the engine outlives the weights.
  accelerators::OpenedEngine opened;
  try {
    opened = settings.open_engine ? settings.open_engine(choice)
                                  : accelerators::open_engine(choice);
  } catch (const metal::Unavailable& e) {
    die(io, "--backend metal: " + message_of(e));
  } catch (const metal::ShaderError& e) {
    die(io, "--backend metal: " + message_of(e));
  } catch (const std::bad_alloc&) {
    die(io, "out of memory while opening the backend");
  }
  if (!opened.fallback_reason.empty()) {
    say(io, "forge: Metal is not available (" +
                message_of(opened.fallback_reason) + "); using the CPU");
  }

  if (options.threads) ops::set_num_threads(*options.threads);
  const auto load_start = std::chrono::steady_clock::now();
  const std::filesystem::path dir = options.model;
  std::error_code ignored;
  if (!std::filesystem::is_directory(dir, ignored)) {
    die(io, "no model directory at " + shown(dir));
  }
  const std::filesystem::path tokenizer_path = dir / "tokenizer.json";
  const text::Tokenizer tokenizer = loading(io, shown(tokenizer_path), [&] {
    return text::Tokenizer::from_file(tokenizer_path);
  });

  std::optional<text::ChatTemplate> chat;
  if (!options.raw) {
    try {
      chat = text::ChatTemplate::load(tokenizer, dir);
    } catch (const std::exception& e) {
      die(io, "cannot chat with the model in " + shown(dir) + ": " +
                  message_of(e) + " (--raw with --prompt still works)");
    }
  }

  const models::LoadedModel model =
      loading(io, "the model in " + shown(dir), [&] {
        models::LoadOptions load;
        load.threads = options.threads.value_or(0);
        load.allocator = opened.engine->weight_allocator();
        load.weights =
            options.no_cache ? models::WeightType::F32 : options.weights;
        return models::load_model(dir, load);
      });
  if (tokenizer.vocab_size() > static_cast<std::size_t>(model.config.vocab)) {
    die(io, "the tokenizer in " + shown(tokenizer_path) +
                " has more ids than the model's vocabulary");
  }
  if (opened.fallback_reason.empty()) {
    try {
      accelerators::settle_engine(opened, choice, model.config);
    } catch (const metal::Unavailable& e) {
      die(io, "--backend metal: " + message_of(e));
    }
    if (!opened.fallback_reason.empty()) {
      say(io, "forge: Metal cannot run this model (" +
                  message_of(opened.fallback_reason) + "); using the CPU");
    }
  }
  for (const auto* keys :
       {&model.model_config.ignored_keys,
        model.generation ? &model.generation->ignored_keys : nullptr}) {
    if (!options.stats || keys == nullptr) continue;
    for (const std::string& key : *keys) {
      say(io, "stats: ignored configuration key '" + printable(key) + "'");
    }
  }

  std::unique_ptr<LogitsSource> source_ptr;
  if (options.no_cache) {
    source_ptr = std::make_unique<UncachedDecoderSource>(model);
  } else {
    source_ptr = std::make_unique<DecoderSource>(model, opened.engine);
  }
  LogitsSource& source = *source_ptr;
  std::uint64_t seed = 0;
  if (options.seed) {
    seed = *options.seed;
  } else {
    std::random_device random;
    seed = (static_cast<std::uint64_t>(random()) << 32) ^ random();
  }
  std::optional<sampling::Sampler> sampler;
  try {
    sampler.emplace(source.vocab_size(),
                    sampling_params(options, model.generation), seed);
  } catch (const std::invalid_argument& e) {
    die(io, "unusable sampling parameters: " + message_of(e));
  }
  const accelerators::Backend backend = opened.engine->backend();
  if (options.stats) {
    const std::chrono::duration<double> took =
        std::chrono::steady_clock::now() - load_start;
    if (backend == accelerators::Backend::Metal) {
      say(io, "stats: backend metal (" +
                  printable(opened.engine->device_name(), 1024) + ")");
    } else {
      say(io, "stats: backend cpu");
    }
    say(io, std::string("stats: weights ") +
                models::weight_type_name(model.weight_type));
    say(io, "stats: weight memory " +
                std::to_string(models::weight_bytes(model.weights) >> 20) +
                " MiB");
    say(io, "stats: load time " + fixed(took.count()) + " s");
    say(io, "stats: seed " + std::to_string(seed));
  }

  Session session{options, io, tokenizer, source, backend, *sampler, {}};
  session.generate_options.max_new_tokens =
      options.max_tokens.value_or(kDefaultMaxTokens);
  session.generate_options.memory_limit =
      settings.memory_limit ? settings.memory_limit : half_of_memory();
  session.generate_options.eos = stop_ids(model);

  if (options.prompt) {
    one_shot(session, chat ? &*chat : nullptr);
  } else {
    interactive(session, *chat);
  }
}

}  // namespace

sampling::SamplingParams sampling_params(
    const Options& options,
    const std::optional<formats::GenerationConfig>& generation) {
  sampling::SamplingParams p = models::generation_sampling_defaults(generation);
  // The file's do_sample false yields to a sampling flag.
  if (options.temperature || options.top_k || options.top_p) p.greedy = false;
  if (options.temperature) p.temperature = *options.temperature;
  if (options.top_k) p.top_k = *options.top_k;
  if (options.top_p) p.top_p = *options.top_p;
  if (options.repetition_penalty) {
    p.repetition_penalty = *options.repetition_penalty;
  }
  if (options.greedy) p.greedy = true;
  return p;
}

int run(const Options& options, Io& io, const Settings& settings) {
  try {
    if (options.help) {
      write_out(io, usage_text());
    } else if (options.version) {
      write_out(io, "forge " FORGE_VERSION "\n");
    } else {
      run_checked(options, io, settings);
    }
    return 0;
  } catch (const Stop& stop) {
    return stop.code;
  } catch (const PromptTooLong& e) {
    say(io, std::string("forge: error: ") + e.what());
  } catch (const std::bad_alloc&) {
    say(io, "forge: error: out of memory");
  } catch (const std::exception& e) {
    say(io, "forge: error: " + message_of(e));
  }
  return 1;
}

}  // namespace forge::cli
