#pragma once

#include <bit>
#include <cstdint>
#include <forge/sampling.hpp>
#include <istream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Reader for the case files of tools/compare_sampling.py, one record per case:
//   case <vocab> <temperature> <top_k> <top_p> <penalty> <greedy>
//   logits <vocab F32 bit patterns, hex>
//   history <n> <n ids>
//   expect <m> <m pairs: id probability>      (m = 0 in the dump program input)
namespace sampling_test {

struct Case {
  std::int32_t vocab = 0;
  forge::sampling::SamplingParams params;
  std::vector<float> logits;
  std::vector<std::int32_t> history;
  std::vector<std::pair<std::int32_t, double>> expect;  // best token first
};

// False at end of file; throws on anything else that is not a whole record.
inline bool read_case(std::istream& in, Case& c) {
  std::string word;
  if (!(in >> word)) return false;
  const auto keyword = [&](const char* want) {
    if (word != want)
      throw std::runtime_error("case file: expected " + std::string(want));
  };
  keyword("case");
  int greedy = 0;
  in >> c.vocab >> c.params.temperature >> c.params.top_k >> c.params.top_p >>
      c.params.repetition_penalty >> greedy;
  c.params.greedy = greedy != 0;
  in >> word;
  keyword("logits");
  c.logits.resize(static_cast<std::size_t>(c.vocab));
  for (float& x : c.logits) {
    std::uint32_t bits = 0;
    in >> std::hex >> bits >> std::dec;
    x = std::bit_cast<float>(bits);
  }
  in >> word;
  keyword("history");
  std::size_t n = 0;
  in >> n;
  c.history.resize(n);
  for (auto& id : c.history) in >> id;
  in >> word;
  keyword("expect");
  in >> n;
  c.expect.resize(n);
  for (auto& [id, p] : c.expect) in >> id >> p;
  if (!in) throw std::runtime_error("case file: truncated record");
  return true;
}

}  // namespace sampling_test
