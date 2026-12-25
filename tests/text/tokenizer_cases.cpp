// Runs a file of tokenizer cases and writes the results, for
// tools/compare_tokenizer.py. All integers are 32-bit little-endian.
//
// case:   u8 operation, u32 length, payload
// result: u32 length, payload
//
// operation  payload                 result
//   0        text (encode)           ids
//   1        text, specials as text  ids
//   2        ids (decode)            text
//   3        ids, keep specials      text
//   4        ids, streamed           text (all pieces joined)
//   5        ids, streamed, keep     text

#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "forge/text/tokenizer.hpp"

static_assert(std::endian::native == std::endian::little);

namespace {

bool read_exact(std::istream& in, void* to, std::size_t n) {
  return static_cast<bool>(
      in.read(static_cast<char*>(to), static_cast<std::streamsize>(n)));
}

void write_record(std::ostream& out, const void* data, std::size_t bytes,
                  std::size_t length) {
  const auto n = static_cast<std::uint32_t>(length);
  out.write(reinterpret_cast<const char*>(&n), sizeof n);
  out.write(static_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: forge_tokenizer_cases TOKENIZER_JSON CASES RESULTS\n";
    return 2;
  }
  try {
    const auto tokenizer = forge::text::Tokenizer::from_file(argv[1]);
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3], std::ios::binary);
    if (!in || !out)
      throw std::runtime_error("cannot open the case or result file");

    std::uint8_t op = 0;
    while (read_exact(in, &op, 1)) {
      std::uint32_t length = 0;
      if (!read_exact(in, &length, sizeof length))
        throw std::runtime_error("truncated case");
      if (op <= 1) {
        std::string text(length, '\0');
        if (!read_exact(in, text.data(), length))
          throw std::runtime_error("truncated case");
        const auto ids = tokenizer.encode(text, op == 0);
        write_record(out, ids.data(), ids.size() * sizeof(ids[0]), ids.size());
        continue;
      }
      std::vector<forge::text::TokenId> ids(length);
      if (!read_exact(in, ids.data(), length * sizeof(ids[0]))) {
        throw std::runtime_error("truncated case");
      }
      const bool skip = op == 2 || op == 4;
      std::string text;
      if (op <= 3) {
        text = tokenizer.decode(ids, skip);
      } else {
        forge::text::StreamDecoder stream(tokenizer, skip);
        for (const auto id : ids) text += stream.push(id);
        text += stream.finish();
      }
      write_record(out, text.data(), text.size(), text.size());
    }
    out.flush();
    if (!out) throw std::runtime_error("cannot write the results");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
