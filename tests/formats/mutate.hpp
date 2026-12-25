#pragma once

// Seeded mutation fuzzing for the parser tests (libFuzzer is not available
// with every supported toolchain). FORGE_FUZZ_ITERATIONS raises the count.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace forge::testing {

inline std::uint64_t fuzz_iterations(std::uint64_t fallback) {
  const char* env = std::getenv("FORGE_FUZZ_ITERATIONS");
  return env == nullptr ? fallback : std::strtoull(env, nullptr, 10);
}

// One mutated copy of a random seed: byte flips, inserts, deletions,
// truncation, splices, number and token replacement.
inline std::string mutate(const std::vector<std::string>& seeds,
                          std::mt19937_64& rng) {
  const auto below = [&rng](std::size_t n) {
    return n == 0 ? std::size_t{0} : static_cast<std::size_t>(rng() % n);
  };
  static const char* const kNumbers[] = {"0",
                                         "-1",
                                         "1.5",
                                         "1e400",
                                         "-0",
                                         "4294967296",
                                         "9223372036854775807",
                                         "9223372036854775808",
                                         "18446744073709551615",
                                         "4611686018427387904"};
  static const char* const kTokens[] = {
      "{",    "}",    "[",     "]",       "\"",       ",",       ":",
      "null", "true", "false", "\\ud800", "\\u0000",  "\xc0",    "\xed\xa0\x80",
      "  ",   "[]",   "{}",    "\"F32\"", "\"BF16\"", "\"\":1,", "[[[[[[[["};
  std::string s = seeds[below(seeds.size())];
  const std::size_t edits = 1 + below(4);
  for (std::size_t e = 0; e < edits; ++e) {
    const std::size_t at = below(s.size() + 1);
    switch (below(8)) {
      case 0:
        if (at < s.size()) s[at] = static_cast<char>(s[at] ^ (1 << below(8)));
        break;
      case 1:
        if (at < s.size()) s[at] = static_cast<char>(rng());
        break;
      case 2:
        s.insert(at, kTokens[below(std::size(kTokens))]);
        break;
      case 3:
        s.erase(at, 1 + below(8));
        break;
      case 4:
        s.resize(at);
        break;
      case 5: {
        const std::string& other = seeds[below(seeds.size())];
        // One draw per statement: argument evaluation order is unspecified,
        // and the sequence should not depend on the compiler.
        const std::size_t from = below(other.size() + 1);
        const std::size_t take = below(64);
        const std::size_t drop = below(32);
        s.replace(at, drop, other.substr(from, take));
        break;
      }
      case 6: {  // replace the next run of digits
        const std::size_t begin = s.find_first_of("0123456789", at);
        if (begin == std::string::npos) break;
        const std::size_t end = s.find_first_not_of("0123456789", begin);
        s.replace(begin, std::min(end, s.size()) - begin,
                  kNumbers[below(std::size(kNumbers))]);
        break;
      }
      default: {  // duplicate a slice
        const std::size_t from = below(s.size() + 1);
        const std::size_t take = below(32);
        s.insert(at, s.substr(from, take));
        break;
      }
    }
  }
  return s;
}

}  // namespace forge::testing
