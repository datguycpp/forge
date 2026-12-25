#include "forge/text/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <utility>

#include "bpe.hpp"
#include "forge/formats/json.hpp"
#include "forge/formats/printable.hpp"
#include "pretokenize.hpp"
#include "unicode.hpp"

namespace forge::text {

using formats::JsonValue;
using formats::ParseError;
using formats::printable;

namespace {

// Qwen2.5's file is 7 MB with 22 added tokens; some models have a few thousand.
// Loading costs far more memory than the file's size: the parsed JSON can take
// 47 times the text (ADR 0011) before any check here sees it. The added tokens
// are limited separately because each of their bytes can cost a trie state.
constexpr std::size_t kMaxFileBytes = 16u << 20;
constexpr std::size_t kMaxAddedTokens = 1u << 14;
constexpr std::size_t kMaxAddedTokenBytes = 256;
constexpr std::size_t kMaxAddedTotalBytes = 1u << 20;

[[noreturn]] void fail(const std::string& what) {
  throw ParseError("tokenizer: " + what);
}

[[noreturn]] void unsupported(const std::string& what) {
  fail("unsupported " + what);
}

// An object with no key outside `keys`: an unknown key could change the result.
const JsonValue& object_of(const JsonValue& v,
                           std::initializer_list<std::string_view> keys,
                           const std::string& name) {
  if (v.kind() != JsonValue::Kind::Object) fail(name + " is not an object");
  for (const auto& [key, value] : v.as_object()) {
    if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
      unsupported("key \"" + printable(key) + "\" in " + name);
    }
  }
  return v;
}

const JsonValue& member(const JsonValue& object, std::string_view key,
                        const std::string& name) {
  const JsonValue* v = object.find(key);
  if (v == nullptr) fail(name + " has no \"" + std::string(key) + "\"");
  return *v;
}

bool is_null(const JsonValue* v) {
  return v == nullptr || v->kind() == JsonValue::Kind::Null;
}

void require_type(const JsonValue& v, const std::string& type,
                  const std::string& name) {
  const std::string& found = member(v, "type", name).as_string();
  if (found != type)
    unsupported(name + " type \"" + printable(found) + "\" (expected " + type +
                ")");
}

// The byte-level alphabet: printable Latin-1 bytes stand for themselves, the
// other 68 bytes for U+0100 upwards, in order.
struct ByteAlphabet {
  std::array<char32_t, 256> to_char{};
  std::array<int, 0x144> to_byte{};

  ByteAlphabet() {
    to_byte.fill(-1);
    char32_t next = 0x100;
    for (int b = 0; b < 256; ++b) {
      const bool visible =
          (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
      to_char[b] = visible ? static_cast<char32_t>(b) : next++;
      to_byte[to_char[b]] = b;
    }
  }

  // The bytes a vocabulary entry stands for.
  std::optional<std::string> bytes_of(std::string_view token) const {
    std::string out;
    for (std::size_t i = 0; i < token.size();) {
      const detail::Decoded d = detail::decode_utf8(token, i);
      if (d.status != detail::Decoded::Valid || d.cp >= to_byte.size() ||
          to_byte[d.cp] < 0) {
        return std::nullopt;
      }
      out.push_back(static_cast<char>(to_byte[d.cp]));
      i += d.bytes;
    }
    return out;
  }
};

struct AddedEntry {
  TokenId id;
  bool special;
};

}  // namespace

struct Tokenizer::Impl {
  ByteAlphabet alphabet;
  std::vector<std::string> bytes;  // by id: what the token decodes to
  std::vector<bool> special;       // by id
  // Every lookup keyed on text from the file is by comparison, not by hash: a
  // file can make keys collide.
  std::vector<std::pair<std::string, TokenId>>
      vocab;                             // model vocabulary, sorted by bytes
  std::map<std::string, TokenId> added;  // added tokens, by content
  detail::Merges merges;

  // Trie over the added tokens: state 0 is the root.
  std::map<std::uint64_t, std::uint32_t> edges;
  std::vector<std::optional<AddedEntry>> terminal{std::nullopt};
  std::array<bool, 256> first_byte{};

  static std::uint64_t edge(std::uint32_t state, char byte) {
    return (static_cast<std::uint64_t>(state) << 8) |
           static_cast<unsigned char>(byte);
  }

  std::optional<TokenId> vocab_id(const std::string& b) const {
    const auto it =
        std::lower_bound(vocab.begin(), vocab.end(), b,
                         [](const std::pair<std::string, TokenId>& e,
                            const std::string& v) { return e.first < v; });
    if (it == vocab.end() || it->first != b) return std::nullopt;
    return it->second;
  }

  void load(const JsonValue& root);
  void check_pipeline(const JsonValue& root) const;
  void load_vocab(const JsonValue& model);
  void load_merges(const JsonValue& model);
  void load_added(const JsonValue& tokens);
  void encode_segment(std::string_view text, std::vector<TokenId>& out) const;
};

void Tokenizer::Impl::check_pipeline(const JsonValue& root) const {
  object_of(root,
            {"version", "truncation", "padding", "added_tokens", "normalizer",
             "pre_tokenizer", "post_processor", "decoder", "model"},
            "the file");
  if (member(root, "version", "the file").as_string() != "1.0")
    unsupported("version");
  if (!is_null(root.find("truncation"))) unsupported("truncation");
  if (!is_null(root.find("padding"))) unsupported("padding");

  const JsonValue& normalizer =
      object_of(member(root, "normalizer", "the file"), {"type"}, "normalizer");
  require_type(normalizer, "NFC", "normalizer");

  // The flags of the ByteLevel decoder and post-processor only concern offsets
  // and what a pre-tokenizer would add; neither changes ids or decoded text.
  const auto byte_level = [](const JsonValue& v, const std::string& name) {
    object_of(v, {"type", "add_prefix_space", "trim_offsets", "use_regex"},
              name);
    require_type(v, "ByteLevel", name);
    for (const char* flag : {"add_prefix_space", "trim_offsets", "use_regex"}) {
      // Any value is fine, but it has to be a boolean: as_bool throws
      // otherwise.
      if (const JsonValue* value = v.find(flag))
        static_cast<void>(value->as_bool());
    }
  };
  byte_level(member(root, "decoder", "the file"), "decoder");
  if (const JsonValue* post = root.find("post_processor"); !is_null(post)) {
    byte_level(*post, "post_processor");
  }

  const JsonValue& pre = object_of(member(root, "pre_tokenizer", "the file"),
                                   {"type", "pretokenizers"}, "pre_tokenizer");
  require_type(pre, "Sequence", "pre_tokenizer");
  const auto& steps = member(pre, "pretokenizers", "pre_tokenizer").as_array();
  if (steps.size() != 2)
    unsupported("pre_tokenizer: expected Split then ByteLevel");

  const JsonValue& split =
      object_of(steps[0], {"type", "pattern", "behavior", "invert"}, "Split");
  require_type(split, "Split", "first pre_tokenizer");
  const JsonValue& pattern =
      object_of(member(split, "pattern", "Split"), {"Regex"}, "Split pattern");
  if (member(pattern, "Regex", "Split pattern").as_string() !=
      detail::kSplitPattern) {
    unsupported("Split pattern");
  }
  if (member(split, "behavior", "Split").as_string() != "Isolated")
    unsupported("Split behavior");
  if (member(split, "invert", "Split").as_bool()) unsupported("Split invert");

  byte_level(steps[1], "second pre_tokenizer");
  if (member(steps[1], "add_prefix_space", "ByteLevel").as_bool()) {
    unsupported("add_prefix_space");
  }
  if (member(steps[1], "use_regex", "ByteLevel").as_bool())
    unsupported("use_regex");
}

void Tokenizer::Impl::load_vocab(const JsonValue& model) {
  const JsonValue& entries = member(model, "vocab", "model");
  if (entries.kind() != JsonValue::Kind::Object) fail("vocab is not an object");
  const std::size_t n = entries.as_object().size();
  bytes.resize(n);
  special.resize(n, false);
  vocab.reserve(n);
  for (const auto& [token, value] : entries.as_object()) {
    const std::int64_t id = value.as_int();
    if (id < 0 || static_cast<std::uint64_t>(id) >= n) {
      fail("vocabulary ids must be 0 to size-1");
    }
    std::optional<std::string> b = alphabet.bytes_of(token);
    if (!b || b->empty())
      fail("vocabulary entry outside the byte-level alphabet: " +
           printable(token));
    if (!bytes[id].empty()) fail("duplicate vocabulary id");
    bytes[id] = *b;
    vocab.emplace_back(std::move(*b), static_cast<TokenId>(id));
  }
  std::sort(vocab.begin(), vocab.end());
  if (std::adjacent_find(vocab.begin(), vocab.end(),
                         [](const auto& a, const auto& b) {
                           return a.first == b.first;
                         }) != vocab.end()) {
    fail("duplicate vocabulary entry");
  }
  for (int b = 0; b < 256; ++b) {
    const std::optional<TokenId> id =
        vocab_id(std::string(1, static_cast<char>(b)));
    if (!id) fail("the vocabulary lacks a single-byte token");
    merges.byte_ids[b] = *id;
  }
}

void Tokenizer::Impl::load_merges(const JsonValue& model) {
  const auto& rules = member(model, "merges", "model").as_array();
  std::vector<detail::MergeRule> list;
  list.reserve(rules.size());
  std::uint32_t rank = 0;
  for (const JsonValue& rule : rules) {
    // "left right" (older files) or ["left", "right"].
    std::string_view left, right;
    if (rule.kind() == JsonValue::Kind::String) {
      const std::string_view text = rule.as_string();
      const std::size_t space = text.find(' ');
      if (space == std::string_view::npos) fail("merge without a space");
      left = text.substr(0, space);
      right = text.substr(space + 1);
    } else {
      const auto& pair = rule.as_array();
      if (pair.size() != 2) fail("merge is not a pair");
      left = pair[0].as_string();
      right = pair[1].as_string();
    }
    const auto find = [&](const std::string& b) {
      const std::optional<TokenId> id = vocab_id(b);
      if (!id) fail("merge of a token that is not in the vocabulary");
      return *id;
    };
    const std::optional<std::string> a = alphabet.bytes_of(left),
                                     b = alphabet.bytes_of(right);
    if (!a || !b) fail("merge outside the byte-level alphabet");
    const std::int32_t a_id = find(*a), b_id = find(*b), ab_id = find(*a + *b);
    list.push_back({a_id, b_id, ab_id, rank});
    ++rank;
  }
  if (!merges.build(std::move(list), bytes.size())) fail("duplicate merge");
}

void Tokenizer::Impl::load_added(const JsonValue& tokens) {
  if (tokens.as_array().size() > kMaxAddedTokens)
    unsupported("number of added tokens");
  std::size_t total = 0;
  for (const JsonValue& t : tokens.as_array()) {
    object_of(t,
              {"id", "content", "single_word", "lstrip", "rstrip", "normalized",
               "special"},
              "added token");
    for (const char* flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
      if (member(t, flag, "added token").as_bool()) {
        unsupported("added token option " + std::string(flag));
      }
    }
    const std::string& content =
        member(t, "content", "added token").as_string();
    // Printable ASCII: such text decodes to itself through the byte alphabet.
    if (content.empty() || content.size() > kMaxAddedTokenBytes ||
        !std::all_of(content.begin(), content.end(),
                     [](char c) { return c > ' ' && c <= '~'; })) {
      unsupported("added token content (printable ASCII without spaces only)");
    }
    total += content.size();
    if (total > kMaxAddedTotalBytes)
      unsupported("total size of the added tokens");
    const std::int64_t id = member(t, "id", "added token").as_int();
    const bool is_special = member(t, "special", "added token").as_bool();

    // The reference assigns ids itself: the vocabulary's if the content is in
    // it, the next free one otherwise. A file that says anything else is wrong.
    const std::optional<TokenId> known = vocab_id(content);
    // encode(text, false) must never yield a special id, whatever the file
    // says. BPE only produces vocabulary ids, so a special token outside the
    // vocabulary cannot come out of it. The reference accepts such a file and
    // would then emit the id for ordinary text.
    if (is_special && known) {
      fail("special added token " + content +
           " is also in the base vocabulary");
    }
    const std::int64_t expected =
        known ? *known : static_cast<std::int64_t>(bytes.size());
    if (id != expected)
      fail("added token " + content + " has an unexpected id");
    if (!added.emplace(content, static_cast<TokenId>(id)).second) {
      fail("duplicate added token " + content);
    }
    if (!known) {
      bytes.push_back(content);
      special.push_back(false);
    }
    special[id] = is_special;

    std::uint32_t state = 0;
    for (const char c : content) {
      const auto [it, inserted] = edges.emplace(
          edge(state, c), static_cast<std::uint32_t>(terminal.size()));
      state = it->second;
      if (inserted) terminal.emplace_back();
    }
    terminal[state] = AddedEntry{static_cast<TokenId>(id), is_special};
    first_byte[static_cast<unsigned char>(content[0])] = true;
  }
}

void Tokenizer::Impl::load(const JsonValue& root) {
  check_pipeline(root);
  const JsonValue& model =
      object_of(member(root, "model", "the file"),
                {"type", "dropout", "unk_token", "continuing_subword_prefix",
                 "end_of_word_suffix", "fuse_unk", "byte_fallback",
                 "ignore_merges", "vocab", "merges"},
                "model");
  require_type(model, "BPE", "model");
  for (const char* key : {"dropout", "unk_token"}) {
    if (!is_null(model.find(key)))
      unsupported("model option " + std::string(key));
  }
  for (const char* key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
    if (const JsonValue* v = model.find(key);
        !is_null(v) && !v->as_string().empty()) {
      unsupported("model option " + std::string(key));
    }
  }
  for (const char* key : {"fuse_unk", "byte_fallback", "ignore_merges"}) {
    if (const JsonValue* v = model.find(key); !is_null(v) && v->as_bool()) {
      unsupported("model option " + std::string(key));
    }
  }
  load_vocab(model);
  load_merges(model);
  load_added(member(root, "added_tokens", "the file"));
}

void Tokenizer::Impl::encode_segment(std::string_view text,
                                     std::vector<TokenId>& out) const {
  if (text.empty()) return;
  const std::string normalized = detail::nfc(text);
  const std::string_view s = normalized;
  for (std::size_t pos = 0; pos < s.size();) {
    const std::size_t end = detail::split_piece_end(s, pos);
    detail::bpe_encode(merges, s.substr(pos, end - pos), out);
    pos = end;
  }
}

Tokenizer::Tokenizer(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}

Tokenizer Tokenizer::from_json(std::string_view text) {
  formats::JsonLimits limits;
  limits.max_bytes = kMaxFileBytes;
  auto impl = std::make_shared<Impl>();
  impl->load(formats::parse_json(text, limits));
  return Tokenizer(std::move(impl));
}

Tokenizer Tokenizer::from_file(const std::filesystem::path& tokenizer_json) {
  return from_json(formats::read_text_file(tokenizer_json, kMaxFileBytes));
}

std::vector<TokenId> Tokenizer::encode(std::string_view utf8,
                                       bool parse_special) const {
  const std::string valid = detail::to_valid_utf8(utf8);
  const std::string_view s = valid;
  const Impl& m = *impl_;
  std::vector<TokenId> out;

  // Added tokens first, leftmost then longest, on the text as given. A special
  // token that may not be parsed still covers its characters (nothing can
  // match inside it) and stays part of the surrounding text.
  std::size_t segment = 0;
  for (std::size_t pos = 0; pos < s.size();) {
    std::size_t length = 0;
    AddedEntry found{};
    if (m.first_byte[static_cast<unsigned char>(s[pos])]) {
      std::uint32_t state = 0;
      for (std::size_t i = pos; i < s.size(); ++i) {
        const auto it = m.edges.find(Impl::edge(state, s[i]));
        if (it == m.edges.end()) break;
        state = it->second;
        if (m.terminal[state]) {
          found = *m.terminal[state];
          length = i + 1 - pos;
        }
      }
    }
    if (length == 0) {
      ++pos;
      continue;
    }
    if (parse_special || !found.special) {
      m.encode_segment(s.substr(segment, pos - segment), out);
      out.push_back(found.id);
      segment = pos + length;
    }
    pos += length;
  }
  m.encode_segment(s.substr(segment), out);
  return out;
}

void Tokenizer::append_bytes(std::string& out, TokenId id,
                             bool skip_special) const {
  if (id < 0) throw std::invalid_argument("tokenizer: negative token id");
  const auto i = static_cast<std::size_t>(id);
  if (i >= impl_->bytes.size() || (skip_special && impl_->special[i])) return;
  out += impl_->bytes[i];
}

std::string Tokenizer::decode(std::span<const TokenId> ids,
                              bool skip_special) const {
  std::string out;
  for (const TokenId id : ids) append_bytes(out, id, skip_special);
  return detail::to_valid_utf8(out);
}

std::size_t Tokenizer::vocab_size() const { return impl_->bytes.size(); }

std::optional<TokenId> Tokenizer::token_to_id(std::string_view content) const {
  if (const auto it = impl_->added.find(std::string(content));
      it != impl_->added.end()) {
    return it->second;
  }
  if (const auto bytes = impl_->alphabet.bytes_of(content)) {
    return impl_->vocab_id(*bytes);
  }
  return std::nullopt;
}

bool Tokenizer::is_special(TokenId id) const {
  return id >= 0 && static_cast<std::size_t>(id) < impl_->special.size() &&
         impl_->special[id];
}

StreamDecoder::StreamDecoder(const Tokenizer& t, bool skip_special)
    : tokenizer_(&t), skip_special_(skip_special) {}

std::string StreamDecoder::push(TokenId id) {
  tokenizer_->append_bytes(pending_, id, skip_special_);
  // Everything up to an incomplete sequence at the end is final: later bytes
  // cannot change how it decodes.
  std::size_t done = 0;
  std::string out;
  while (done < pending_.size()) {
    const detail::Decoded d = detail::decode_utf8(pending_, done);
    if (d.status == detail::Decoded::Incomplete) break;
    if (d.status == detail::Decoded::Valid) {
      out.append(pending_, done, d.bytes);
    } else {
      detail::append_utf8(out, detail::kReplacement);
    }
    done += d.bytes;
  }
  pending_.erase(0, done);
  return out;
}

std::string StreamDecoder::finish() {
  std::string out = detail::to_valid_utf8(pending_);
  pending_.clear();
  return out;
}

}  // namespace forge::text
