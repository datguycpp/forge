// Prints FORGE's filtered distribution for every case of a case file, one line
// per case: <m> <id probability>... For tools/compare_sampling.py.
#include <cstdio>
#include <exception>
#include <fstream>

#include "sampling_cases.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fputs("usage: forge_sampling_dump <case-file>\n", stderr);
    return 2;
  }
  try {
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error("cannot open the case file");
    sampling_test::Case c;
    while (sampling_test::read_case(in, c)) {
      forge::sampling::Sampler sampler(c.vocab, c.params, 0);
      const auto dist = sampler.distribution(c.logits, c.history);
      std::printf("%zu", dist.size());
      for (const auto& [id, p] : dist) std::printf(" %d %.17g", id, p);
      std::printf("\n");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "forge_sampling_dump: %s\n", e.what());
    return 1;
  }
  return 0;
}
