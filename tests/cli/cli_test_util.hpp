#pragma once

#include <gtest/gtest.h>
#include <stdlib.h>

#include <cstdint>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::cli_test {

namespace fs = std::filesystem;

inline std::string read_file(const fs::path& path) {
  return formats::read_text_file(path, 64u << 20);
}

inline void write_file(const fs::path& path, const std::string& content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  if (!out) throw std::runtime_error("cannot write " + path.string());
}

// A fresh directory, removed with the object.
struct TempDir {
  fs::path path;
  TempDir() {
    std::string name =
        (fs::temp_directory_path() / "forge-cli-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) {
      throw std::runtime_error("mkdtemp failed");
    }
    path = name;
  }
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};

// The tiny tied model with the tokenizer fixture and the chat template: a
// complete model directory, as tools/compare_generation.py composes it.
inline void compose_tiny_model(const fs::path& into) {
  const fs::path tiny = fs::path(FORGE_TINY_MODEL_DIR) / "tied";
  for (const char* name :
       {"config.json", "generation_config.json", "model.safetensors"}) {
    fs::copy_file(tiny / name, into / name);
  }
  fs::copy_file(fs::path(FORGE_TOKENIZER_DATA_DIR) / "tokenizer.json",
                into / "tokenizer.json");
  fs::copy_file(fs::path(FORGE_CLI_DATA_DIR) / "tokenizer_config.json",
                into / "tokenizer_config.json");
}

inline std::vector<std::int32_t> ids_of(const formats::JsonValue& array) {
  std::vector<std::int32_t> out;
  for (const auto& v : array.as_array()) {
    out.push_back(static_cast<std::int32_t>(v.as_int()));
  }
  return out;
}

inline formats::JsonValue expected_runs() {
  return formats::parse_json(
      read_file(fs::path(FORGE_CLI_DATA_DIR) / "tiny_expected.json"));
}

}  // namespace forge::cli_test
