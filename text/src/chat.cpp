#include "forge/text/chat.hpp"

#include <stdexcept>
#include <system_error>

#include "forge/formats/json.hpp"

namespace forge::text {

using formats::JsonValue;
using formats::ParseError;

namespace {

constexpr std::size_t kMaxConfigBytes = 16u << 20;

[[noreturn]] void refuse(const std::string& why) {
  throw ParseError("chat template: " + why);
}

// Calls special(token) for <|im_start|> and <|im_end|> and plain(text) for
// everything between them: the one description of the layout, used for both the
// text and the ids.
template <class Special, class Plain>
void render(std::span<const ChatMessage> messages, bool add_generation_prompt,
            Special&& special, Plain&& plain) {
  if (messages.empty()) {
    throw std::invalid_argument("chat: the conversation has no messages");
  }
  for (const ChatMessage& m : messages) {
    if (m.role != "system" && m.role != "user" && m.role != "assistant") {
      throw std::invalid_argument(
          "chat: only the roles system, user and assistant are supported; "
          "tools and tool messages are not");
    }
  }
  const auto turn = [&](std::string_view role, std::string_view content) {
    special(true);
    std::string body(role);
    body += '\n';
    body += content;
    plain(body);
    special(false);
    plain("\n");
  };
  if (messages.front().role != "system") {
    turn("system", kDefaultSystemPrompt);
  }
  for (const ChatMessage& m : messages) turn(m.role, m.content);
  if (add_generation_prompt) {
    special(true);
    plain("assistant\n");
  }
}

}  // namespace

std::string_view qwen_chat_template() {
  return R"TPL({%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\n' + message.content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
)TPL";
}

ChatTemplate ChatTemplate::load(const Tokenizer& tokenizer,
                                const std::filesystem::path& model_dir) {
  const std::filesystem::path config = model_dir / "tokenizer_config.json";
  std::error_code ignored;
  if (!std::filesystem::exists(config, ignored)) {
    refuse("there is no tokenizer_config.json");
  }
  formats::JsonLimits limits;
  limits.max_bytes = kMaxConfigBytes;
  const JsonValue root = formats::parse_json(
      formats::read_text_file(config, kMaxConfigBytes), limits);
  if (root.kind() != JsonValue::Kind::Object) {
    refuse("tokenizer_config.json is not a JSON object");
  }
  const JsonValue* found = root.find("chat_template");
  if (found == nullptr || found->kind() != JsonValue::Kind::String) {
    refuse("tokenizer_config.json has no chat_template string");
  }
  if (found->as_string() != qwen_chat_template()) {
    refuse(
        "the chat_template in tokenizer_config.json is not the Qwen2.5 "
        "template FORGE implements");
  }
  const std::filesystem::path jinja = model_dir / "chat_template.jinja";
  // Absent means "not found": a file that cannot be examined might differ.
  if (std::filesystem::status(jinja, ignored).type() !=
          std::filesystem::file_type::not_found &&
      formats::read_text_file(jinja, kMaxConfigBytes) != qwen_chat_template()) {
    refuse("chat_template.jinja is not the Qwen2.5 template FORGE implements");
  }

  const auto control = [&](std::string_view content) {
    const std::optional<TokenId> id = tokenizer.token_to_id(content);
    if (!id || !tokenizer.is_special(*id)) {
      refuse("the tokenizer has no special token " + std::string(content));
    }
    return *id;
  };
  const TokenId start = control("<|im_start|>");
  const TokenId end = control("<|im_end|>");
  return ChatTemplate(tokenizer, start, end);
}

std::string ChatTemplate::render_text(std::span<const ChatMessage> messages,
                                      bool add_generation_prompt) const {
  std::string out;
  render(
      messages, add_generation_prompt,
      [&](bool start) { out += start ? "<|im_start|>" : "<|im_end|>"; },
      [&](std::string_view text) { out += text; });
  return out;
}

std::vector<TokenId> ChatTemplate::render_ids(
    std::span<const ChatMessage> messages, bool add_generation_prompt) const {
  std::vector<TokenId> out;
  render(
      messages, add_generation_prompt,
      [&](bool start) { out.push_back(start ? im_start_ : im_end_); },
      [&](std::string_view text) {
        const std::vector<TokenId> ids = tokenizer_->encode(text, false);
        out.insert(out.end(), ids.begin(), ids.end());
      });
  return out;
}

}  // namespace forge::text
