// Byte-level BPE tokenizer read from a Hugging Face tokenizer.json (F-18).
//
// It implements the one pipeline Qwen2.5 uses (added tokens, NFC, a fixed
// Split pattern, byte-level BPE) and refuses any file that asks for something
// else. ADR 0012 states the behaviour; the reference is the `tokenizers`
// library, id for id.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace forge::text {

using TokenId = std::int32_t;

// Immutable after loading: every const member may be called from several
// threads at once.
class Tokenizer {
 public:
  // Both throw forge::formats::ParseError for a file that is malformed or that
  // asks for something not implemented.
  static Tokenizer from_file(const std::filesystem::path& tokenizer_json);
  static Tokenizer from_json(std::string_view text);

  // Ill-formed UTF-8 is read as U+FFFD, one per maximal subpart. With
  // parse_special false, the text of a special token is ordinary text; added
  // tokens that are not special are recognised either way.
  std::vector<TokenId> encode(std::string_view utf8,
                              bool parse_special = true) const;

  // Valid UTF-8 always. A negative id throws std::invalid_argument; an id with
  // no token (the model's vocabulary is larger than the tokenizer's) adds
  // nothing.
  std::string decode(std::span<const TokenId> ids,
                     bool skip_special = true) const;

  std::size_t vocab_size()
      const;  // highest id + 1 over base vocab and added tokens
  // content as tokenizer.json spells it: an added token's text, or a
  // vocabulary entry in the byte-level alphabet.
  std::optional<TokenId> token_to_id(std::string_view content) const;
  bool is_special(TokenId id) const;  // false for ids with no token

 private:
  friend class StreamDecoder;
  struct Impl;
  explicit Tokenizer(std::shared_ptr<const Impl> impl);
  void append_bytes(std::string& out, TokenId id, bool skip_special) const;

  std::shared_ptr<const Impl> impl_;
};

// Decodes one token at a time and never returns part of a UTF-8 character. The
// pieces of all push() calls plus finish() are exactly decode() of the ids.
class StreamDecoder {
 public:
  // t must outlive the decoder.
  explicit StreamDecoder(const Tokenizer& t, bool skip_special = true);
  // The text that became complete with this token; may be empty.
  std::string push(TokenId id);
  // Flushes what is left (U+FFFD for an incomplete tail). The decoder is then
  // ready for a new sequence.
  std::string finish();

 private:
  const Tokenizer* tokenizer_;
  std::string pending_;  // a valid but incomplete sequence, at most 3 bytes
  bool skip_special_;
};

}  // namespace forge::text
