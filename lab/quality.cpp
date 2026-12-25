// What a weight type costs in quality (F-32, ADR 0018), measured with FORGE's
// own decoders:
//
//   forge_quality --model DIR --weights int8 --backend metal
//       --text FILE [--windows N] [--window 1024]
//       --f64 DIR            reference logits of tools/reference_qwen2.py
//       --ids DIR            only that reference's token ids, for a model
//                            that has no F64 logits
//       --prompts FILE [--tokens N]   one prompt a line, \n written as \\n
//
// --text: consecutive windows of the file's tokens, each from an empty cache;
// KL divergence, agreement and perplexity against the same model with
// --reference-weights (f32) on --reference-backend (that of --backend).
// --f64: the same statistics, except perplexity, against the F64 logits.
// --ids: those statistics against the reference model of --text.
// --prompts: where greedy output first differs from the reference's.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <forge/accelerators/backend.hpp>
#include <forge/models/loader.hpp>
#include <forge/text/chat.hpp>
#include <forge/text/tokenizer.hpp>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "logit_stats.hpp"

namespace {

using forge::Dim;
namespace accelerators = forge::accelerators;
namespace models = forge::models;

struct Model {
  accelerators::OpenedEngine opened;
  models::LoadedModel loaded;

  std::unique_ptr<models::SequenceRunner> runner(Dim capacity) {
    return opened.engine->make_runner(loaded.config, loaded.weights,
                                      {capacity, 0});
  }
};

Model open_model(const std::string& dir, const std::string& backend,
                 const std::string& weights) {
  const auto choice = accelerators::parse_backend(backend);
  const auto type = models::parse_weight_type(weights);
  if (!choice || !type) throw std::invalid_argument("bad backend or weights");
  accelerators::OpenedEngine opened = accelerators::open_engine(*choice);
  models::LoadOptions load;
  load.allocator = opened.engine->weight_allocator();
  load.weights = *type;
  models::LoadedModel loaded = models::load_model(dir, load);
  accelerators::settle_engine(opened, *choice, loaded.config);
  std::printf("%s on %s: %s, weights %.1f MiB\n", weights.c_str(),
              accelerators::backend_name(opened.engine->backend()),
              models::weight_type_name(loaded.weight_type),
              double(models::weight_bytes(loaded.weights)) / (1 << 20));
  return {std::move(opened), std::move(loaded)};
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  return {std::istreambuf_iterator<char>(in), {}};
}

void print(const char* what, const forge::lab::LogitStats& s) {
  std::printf(
      "%s: positions %zu, top-1 %.2f%% (%zu differ), KL mean %.6f median %.6f "
      "p99 %.5f max %.4f, logit rms %.5f max %.4f max relative %.3e",
      what, s.positions, 100.0 * double(s.same_top) / double(s.positions),
      s.positions - s.same_top, s.mean_kl(), s.kl_quantile(0.5),
      s.kl_quantile(0.99), s.kl_quantile(1), s.rms(), s.max_abs,
      s.max_relative);
  if (s.targets != 0) {
    std::printf(", perplexity %.4f (reference %.4f)", s.perplexity_other(),
                s.perplexity_reference());
  }
  std::printf("\n");
  std::fflush(stdout);
}

std::vector<float> all_logits(Model& m, std::span<const std::int32_t> ids) {
  std::vector<float> out(ids.size() *
                         static_cast<std::size_t>(m.loaded.config.vocab));
  m.runner(static_cast<Dim>(ids.size()))->append_all_logits(ids, out);
  return out;
}

// Every part from an empty cache. The last position of each has no next token
// to predict.
void compare_parts(const char* what, Model& reference, Model& other,
                   const std::vector<std::span<const std::int32_t>>& parts) {
  if (parts.empty()) throw std::runtime_error("no positions to compare");
  forge::lab::LogitStats s;
  const auto vocab = static_cast<std::size_t>(other.loaded.config.vocab);
  for (const auto part : parts) {
    const std::vector<float> want = all_logits(reference, part);
    const std::vector<float> got = all_logits(other, part);
    for (std::size_t i = 0; i < part.size(); ++i) {
      forge::lab::add_position<float>(s,
                                      std::span(want).subspan(i * vocab, vocab),
                                      std::span(got).subspan(i * vocab, vocab),
                                      i + 1 < part.size() ? part[i + 1] : -1);
    }
  }
  print(what, s);
}

struct Prompt {
  std::string name;
  std::vector<std::int32_t> ids;
};

// The directory's format is checked by tests/models/loader_reference.hpp; here
// a wrong size is enough to stop.
std::vector<Prompt> read_prompts(const std::filesystem::path& dir) {
  std::ifstream manifest(dir / "manifest.txt");
  std::vector<Prompt> out;
  std::string line;
  while (std::getline(manifest, line)) {
    std::istringstream in(line);
    std::string word;
    Prompt p;
    std::size_t n = 0;
    if (!(in >> word >> p.name >> n) || word != "prompt") continue;
    p.ids.resize(n);
    for (std::int32_t& id : p.ids) in >> id;
    if (!in) throw std::runtime_error("bad reference '" + p.name + "'");
    out.push_back(std::move(p));
  }
  if (out.empty()) throw std::runtime_error("no reference prompts");
  return out;
}

void compare_f64(Model& other, const std::filesystem::path& dir) {
  forge::lab::LogitStats all;
  const auto vocab = static_cast<std::size_t>(other.loaded.config.vocab);
  for (const Prompt& p : read_prompts(dir)) {
    const auto path = dir / (p.name + ".logits");
    if (std::filesystem::file_size(path) != p.ids.size() * vocab * 8) {
      throw std::runtime_error("bad reference '" + p.name + "'");
    }
    std::ifstream rows(path, std::ios::binary);
    std::vector<double> want(vocab);
    const std::vector<float> got = all_logits(other, p.ids);
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
      rows.read(reinterpret_cast<char*>(want.data()),
                static_cast<std::streamsize>(vocab * 8));
      if (!rows) throw std::runtime_error("cannot read '" + p.name + "'");
      forge::lab::add_position<double>(
          all, want, std::span(got).subspan(i * vocab, vocab), -1);
    }
  }
  print("f64", all);
}

std::vector<std::int32_t> greedy(Model& m, std::vector<std::int32_t> ids,
                                 std::size_t count) {
  const auto runner = m.runner(static_cast<Dim>(ids.size() + count));
  std::vector<std::int32_t> out;
  std::span<const float> logits = runner->append(ids);
  while (out.size() < count) {
    out.push_back(static_cast<std::int32_t>(forge::lab::arg_max(logits)));
    if (out.size() < count) logits = runner->append({&out.back(), 1});
  }
  return out;
}

void compare_greedy(Model& reference, Model& other, const std::string& dir,
                    const std::string& prompts, std::size_t count) {
  const auto tokenizer =
      forge::text::Tokenizer::from_file(dir + "/tokenizer.json");
  const auto chat = forge::text::ChatTemplate::load(tokenizer, dir);
  std::istringstream lines(read_file(prompts));
  std::string line;
  std::size_t same = 0, total = 0;
  while (std::getline(lines, line)) {
    if (line.empty()) continue;
    for (std::size_t at = 0; (at = line.find("\\n", at)) != line.npos;) {
      line.replace(at, 2, "\n");
    }
    const std::vector<forge::text::ChatMessage> messages{
        {"system", std::string(forge::text::kDefaultSystemPrompt)},
        {"user", line}};
    const auto ids = chat.render_ids(messages, true);
    const auto want = greedy(reference, ids, count);
    const auto got = greedy(other, ids, count);
    const auto at = static_cast<std::size_t>(
        std::mismatch(want.begin(), want.end(), got.begin()).first -
        want.begin());
    ++total;
    same += at == count ? 1 : 0;
    std::printf("greedy: prompt %zu first difference at %s\n", total,
                at == count ? ("none in " + std::to_string(count)).c_str()
                            : std::to_string(at).c_str());
  }
  std::printf("greedy: %zu of %zu prompts the same for %zu tokens\n", same,
              total, count);
}

int run(int argc, char** argv) {
  std::map<std::string, std::string> o{
      {"--weights", "int8"}, {"--reference-weights", "f32"},
      {"--backend", "auto"}, {"--reference-backend", ""},
      {"--windows", "12"},   {"--window", "1024"},
      {"--tokens", "200"},   {"--model", ""},
      {"--text", ""},        {"--f64", ""},
      {"--ids", ""},         {"--prompts", ""}};
  for (int i = 1; i < argc; i += 2) {
    const auto it = o.find(argv[i]);
    if (it == o.end() || i + 1 >= argc) {
      throw std::invalid_argument(std::string("bad option ") + argv[i]);
    }
    it->second = argv[i + 1];
  }
  const std::string dir = o["--model"];
  if (dir.empty()) throw std::invalid_argument("--model is required");
  const auto number = [&](const char* name) {
    return static_cast<std::size_t>(std::stoul(o[name]));
  };
  Model other = open_model(dir, o["--backend"], o["--weights"]);
  if (!o["--f64"].empty()) compare_f64(other, o["--f64"]);
  if (o["--text"].empty() && o["--ids"].empty() && o["--prompts"].empty()) {
    return 0;
  }
  const std::string backend = o["--reference-backend"].empty()
                                  ? o["--backend"]
                                  : o["--reference-backend"];
  Model reference = open_model(dir, backend, o["--reference-weights"]);
  if (!o["--text"].empty()) {
    const auto tokenizer =
        forge::text::Tokenizer::from_file(dir + "/tokenizer.json");
    const auto ids = tokenizer.encode(read_file(o["--text"]));
    const std::size_t width = number("--window");
    if (width == 0) throw std::invalid_argument("--window must be positive");
    std::vector<std::span<const std::int32_t>> parts;
    for (std::size_t w = 0;
         w < number("--windows") && (w + 1) * width <= ids.size(); ++w) {
      parts.push_back(std::span(ids).subspan(w * width, width));
    }
    std::printf("text: %zu tokens, %zu windows of %zu\n", ids.size(),
                parts.size(), width);
    compare_parts("text", reference, other, parts);
  }
  if (!o["--ids"].empty()) {
    const std::vector<Prompt> prompts = read_prompts(o["--ids"]);
    std::vector<std::span<const std::int32_t>> parts;
    for (const Prompt& p : prompts) parts.push_back(p.ids);
    compare_parts("ids", reference, other, parts);
  }
  if (!o["--prompts"].empty()) {
    compare_greedy(reference, other, dir, o["--prompts"], number("--tokens"));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "forge_quality: %s\n", e.what());
    return 1;
  }
}
