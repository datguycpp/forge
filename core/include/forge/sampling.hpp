#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Token sampling from one vector of logits (F-20). The definition is ADR 0013.
//
// Filters run in this order: repetition penalty, temperature, top-k, top-p,
// softmax, draw. All arithmetic on the logits is F64. Tokens are ranked by one
// total order, "larger penalised logit first, then lower id".
namespace forge::sampling {

struct SamplingParams {
  float temperature = 1.0f;         // finite, >= 0; 0 means greedy
  int top_k = 0;                    // >= 0; 0 is off
  float top_p = 1.0f;               // in (0, 1]; 1 is off
  float repetition_penalty = 1.0f;  // finite, > 0; 1 is off
  bool greedy = false;              // ignores temperature, top_k and top_p
};

// SplitMix64 (Steele, Lea and Flood; reference code by Vigna,
// https://prng.di.unimi.it/splitmix64.c).
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next_u64();
  // The top 53 bits of next_u64() times 2^-53: a value in [0, 1).
  double next_double();

 private:
  std::uint64_t state_;
};

struct Candidate {
  std::int32_t id;
  double probability;
};

// Not thread-safe. Errors are std::invalid_argument; a call that throws leaves
// the sampler as it was.
class Sampler {
 public:
  Sampler(std::int32_t vocab_size, SamplingParams params, std::uint64_t seed);

  // One token. `logits` holds vocab_size values; `history` holds the ids the
  // repetition penalty applies to (prompt and generated tokens), each of them
  // in [0, vocab_size). Does not allocate. A successful non-greedy call takes
  // exactly one number from the RNG; a greedy call takes none.
  std::int32_t sample(std::span<const float> logits,
                      std::span<const std::int32_t> history);

  // The distribution sample() would draw from, best token first: every token
  // that has a non-zero weight after the filters. Greedy gives one entry.
  // For tests and tools: it allocates and does not touch the RNG.
  std::vector<Candidate> distribution(std::span<const float> logits,
                                      std::span<const std::int32_t> history);

 private:
  // Fills kept_ (ascending ids) and weight_, and returns how many are kept.
  std::size_t filter(std::span<const float> logits,
                     std::span<const std::int32_t> history);

  SamplingParams params_;
  Rng rng_;
  std::vector<double> penalised_;      // by id
  std::vector<double> weight_;         // by id; set for kept ids only
  std::vector<std::int32_t> kept_;     // the surviving ids
  std::vector<std::int32_t> scratch_;  // heap for the top-p prefix
};

namespace detail {
// e^x for x <= 0 (-Inf gives 0), using only + - * / so that the result has the
// same bits on every IEEE-754 machine. Exposed for its tests.
double exp_nonpositive(double x);
}  // namespace detail

}  // namespace forge::sampling
