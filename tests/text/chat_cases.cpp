// Renders conversations for tools/compare_generation.py.
//
//   forge_chat_cases MODEL_DIR CASES.json
//
// CASES.json is an array of {"messages": [{"role", "content"}], "generation":
// bool}. One line per case: the rendered text in hexadecimal, a tab, the ids.
#include <cstdio>
#include <exception>
#include <forge/formats/json.hpp>
#include <forge/text/chat.hpp>
#include <forge/text/tokenizer.hpp>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  namespace text = forge::text;
  namespace formats = forge::formats;
  if (argc != 3) {
    std::fputs("usage: forge_chat_cases MODEL_DIR CASES.json\n", stderr);
    return 2;
  }
  try {
    const std::filesystem::path dir = argv[1];
    const auto tokenizer = text::Tokenizer::from_file(dir / "tokenizer.json");
    const auto chat = text::ChatTemplate::load(tokenizer, dir);
    const auto cases =
        formats::parse_json(formats::read_text_file(argv[2], 64u << 20));
    for (const auto& c : cases.as_array()) {
      std::vector<text::ChatMessage> messages;
      for (const auto& m : c.find("messages")->as_array()) {
        messages.push_back(
            {m.find("role")->as_string(), m.find("content")->as_string()});
      }
      const bool generation = c.find("generation")->as_bool();
      for (const unsigned char byte : chat.render_text(messages, generation)) {
        std::printf("%02x", byte);
      }
      std::printf("\t");
      for (const text::TokenId id : chat.render_ids(messages, generation)) {
        std::printf("%d ", id);
      }
      std::printf("\n");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
