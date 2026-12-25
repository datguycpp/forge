// F-19: loads a model directory and writes FORGE's hidden states and logits
// for a list of prompts in the "forge-reference 1" format
// (tools/reference_qwen2.py), for tools/compare_reference.py.
//
//   forge_model_dump MODEL_DIR                       load only, report the time
//   forge_model_dump MODEL_DIR PROMPTS.json OUT_DIR  and dump every prompt
//
// FORGE_LOAD_THREADS sets the conversion threads (default: the loader's).

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <forge/models/loader.hpp>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using forge::Dim;

struct Prompt {
  std::string name;
  std::vector<std::int32_t> ids;
};

std::vector<Prompt> read_prompts(const fs::path& path) {
  const auto root = forge::formats::parse_json(
      forge::formats::read_text_file(path, 64u << 20));
  std::vector<Prompt> prompts;
  for (const auto& entry : root.as_array()) {
    Prompt p{entry.find("name")->as_string(), {}};
    for (const auto& id : entry.find("ids")->as_array()) {
      p.ids.push_back(static_cast<std::int32_t>(id.as_int()));
    }
    prompts.push_back(std::move(p));
  }
  return prompts;
}

void write_floats(std::ofstream& out, const float* data, Dim n) {
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(n * sizeof(float)));
}

std::ofstream open_output(const fs::path& path) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  return out;
}

int run(int argc, char** argv) {
  forge::models::LoadOptions options;
  if (const char* t = std::getenv("FORGE_LOAD_THREADS")) {
    options.threads = std::atoi(t);
  }
  const auto start = std::chrono::steady_clock::now();
  const forge::models::LoadedModel model =
      forge::models::load_model(argv[1], options);
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  std::printf("loaded in %.3f s\n", took.count());
  if (argc == 2) return 0;

  const auto& c = model.config;
  const std::vector<Prompt> prompts = read_prompts(argv[2]);
  const fs::path dir = argv[3];
  fs::create_directories(dir);
  std::ofstream manifest = open_output(dir / "manifest.txt");
  manifest << "forge-reference 1\ndtype f32\nmodel " << c.vocab << ' '
           << c.d_model << ' ' << c.layers << '\n';
  for (const Prompt& p : prompts) {
    manifest << "prompt " << p.name << ' ' << p.ids.size();
    for (const std::int32_t id : p.ids) manifest << ' ' << id;
    manifest << '\n';
  }

  for (const Prompt& p : prompts) {
    const Dim s = static_cast<Dim>(p.ids.size());
    forge::models::DecoderWorkspace workspace(c, s);
    forge::Tensor logits =
        forge::Tensor::empty({s, c.vocab}, forge::DType::F32);
    std::ofstream hidden = open_output(dir / (p.name + ".hidden"));
    // The observer sees the stages in file order.
    forge::models::decoder_forward(
        c, model.weights, p.ids, workspace, logits,
        [&](forge::models::DecoderStage, Dim, const forge::Tensor& out) {
          write_floats(hidden, static_cast<const float*>(out.data()),
                       out.numel());
        });
    std::ofstream out = open_output(dir / (p.name + ".logits"));
    write_floats(out, static_cast<const float*>(logits.data()), logits.numel());
    std::printf("%s done (%lld positions)\n", p.name.c_str(),
                static_cast<long long>(s));
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR [PROMPTS.json OUT_DIR]\n",
                 argv[0]);
    return 2;
  }
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
