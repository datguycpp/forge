// The ChatML rendering of Qwen2.5's chat template (F-21, ADR 0015).
//
// FORGE has no Jinja engine. It implements what the one template it knows does
// for system, user and assistant messages, and refuses a model directory whose
// template is any other text. Tools and tool roles are not implemented.
//
// Control tokens are inserted as ids. Roles and contents are encoded with
// parse_special = false, so text in a message cannot open or close a turn.
// transformers parses special tokens in message text: there the ids differ, on
// purpose. Added tokens that are not special (<tool_call> and the like) are
// recognised in message text by both; none of them ends a turn.
#pragma once

#include <filesystem>
#include <forge/text/tokenizer.hpp>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace forge::text {

struct ChatMessage {
  std::string role;  // "system", "user" or "assistant"
  std::string content;
};

// The system message the template puts first when the conversation has none.
inline constexpr std::string_view kDefaultSystemPrompt =
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

// The template this class implements, as tokenizer_config.json spells it.
std::string_view qwen_chat_template();

class ChatTemplate {
 public:
  // Reads tokenizer_config.json and, when the directory has one,
  // chat_template.jinja (which transformers would prefer). Throws
  // forge::formats::ParseError, saying why, when the template is missing or
  // unknown or the tokenizer lacks <|im_start|> or <|im_end|> as special
  // tokens. `tokenizer` is borrowed and must outlive the result.
  static ChatTemplate load(const Tokenizer& tokenizer,
                           const std::filesystem::path& model_dir);

  // The text transformers' apply_chat_template returns. Throws
  // std::invalid_argument on an empty conversation or another role.
  std::string render_text(std::span<const ChatMessage> messages,
                          bool add_generation_prompt) const;

  // The ids of that text, with message text encoded as plain text.
  std::vector<TokenId> render_ids(std::span<const ChatMessage> messages,
                                  bool add_generation_prompt) const;

 private:
  ChatTemplate(const Tokenizer& tokenizer, TokenId im_start, TokenId im_end)
      : tokenizer_(&tokenizer), im_start_(im_start), im_end_(im_end) {}

  const Tokenizer* tokenizer_;
  TokenId im_start_;
  TokenId im_end_;
};

}  // namespace forge::text
