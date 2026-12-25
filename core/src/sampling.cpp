// Sampling (ADR 0013). Built with -ffp-contract=off: the exp polynomial and the
// sums must round the same way with every compiler.
#include <algorithm>
#include <bit>
#include <cmath>
#include <forge/sampling.hpp>
#include <limits>
#include <stdexcept>

namespace forge::sampling {

std::uint64_t Rng::next_u64() {
  std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

double Rng::next_double() {
  return static_cast<double>(next_u64() >> 11) * 0x1p-53;
}

namespace detail {

double exp_nonpositive(double x) {
  // Below this the result rounds to 0 (e^-746 < 2^-1075).
  if (x < -746.0) return 0.0;
  // x = n ln2 + r with |r| <= ln2/2. ln2 is split so that n * kLn2Hi is exact.
  constexpr double kInvLn2 = 0x1.71547652b82fep+0;
  constexpr double kLn2Hi = 0x1.62e42feep-1;
  constexpr double kLn2Lo = 0x1.a39ef35793c76p-33;
  const double n = std::floor(x * kInvLn2 + 0.5);
  const double r = (x - n * kLn2Hi) - n * kLn2Lo;
  // Taylor series to r^13; the first dropped term is below 5e-18.
  double p = 1.0 / 6227020800.0;
  p = p * r + 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  // Multiply by 2^n. A subnormal result takes two steps so that only the last
  // one rounds.
  int e = static_cast<int>(n);
  double tail = 1.0;
  if (e < -1022) {
    e += 1000;
    tail = 0x1p-1000;
  }
  const auto bits = static_cast<std::uint64_t>(1023 + e) << 52;
  return p * std::bit_cast<double>(bits) * tail;
}

}  // namespace detail

Sampler::Sampler(std::int32_t vocab_size, SamplingParams params,
                 std::uint64_t seed)
    : params_(params), rng_(seed) {
  // Written so that NaN fails every check.
  if (vocab_size <= 0)
    throw std::invalid_argument("sampler: vocab_size must be positive");
  if (!(params.temperature >= 0.0f && std::isfinite(params.temperature)))
    throw std::invalid_argument("sampler: temperature must be finite and >= 0");
  if (params.top_k < 0)
    throw std::invalid_argument("sampler: top_k must be >= 0");
  if (!(params.top_p > 0.0f && params.top_p <= 1.0f))
    throw std::invalid_argument("sampler: top_p must be in (0, 1]");
  if (!(params.repetition_penalty > 0.0f &&
        std::isfinite(params.repetition_penalty)))
    throw std::invalid_argument(
        "sampler: repetition_penalty must be finite and > 0");
  if (params_.temperature == 0.0f) params_.greedy = true;

  const auto n = static_cast<std::size_t>(vocab_size);
  penalised_.resize(n);
  weight_.resize(n);
  kept_.resize(n);
  scratch_.resize(n);
}

std::size_t Sampler::filter(std::span<const float> logits,
                            std::span<const std::int32_t> history) {
  const std::size_t n = penalised_.size();
  const auto vocab = static_cast<std::int32_t>(n);
  if (logits.size() != n)
    throw std::invalid_argument("sampler: logits size differs from vocab_size");
  for (const float x : logits)
    if (std::isnan(x)) throw std::invalid_argument("sampler: NaN in logits");
  for (const std::int32_t id : history)
    if (id < 0 || id >= vocab)
      throw std::invalid_argument("sampler: history id outside the vocabulary");

  // Repetition penalty. Each value is computed from the logit, not from the
  // value already there, so a repeated id is penalised once.
  for (std::size_t i = 0; i < n; ++i) penalised_[i] = logits[i];
  const double penalty = params_.repetition_penalty;
  for (const std::int32_t id : history) {
    const double x = logits[static_cast<std::size_t>(id)];
    penalised_[static_cast<std::size_t>(id)] =
        x > 0 ? x / penalty : x * penalty;
  }

  const double* y = penalised_.data();
  // The total order.
  const auto before = [y](std::int32_t a, std::int32_t b) {
    return y[a] > y[b] || (y[a] == y[b] && a < b);
  };
  const auto after = [before](std::int32_t a, std::int32_t b) {
    return before(b, a);
  };

  std::int32_t best = 0;
  for (std::int32_t i = 1; i < vocab; ++i)
    if (before(i, best)) best = i;
  const double top = y[best];
  if (top == -std::numeric_limits<double>::infinity())
    throw std::invalid_argument("sampler: every logit is -Inf");
  if (params_.greedy) {
    kept_[0] = best;
    weight_[static_cast<std::size_t>(best)] = 1.0;
    return 1;
  }

  // Top-k: a heap of the k best so far, the worst of them in front.
  std::size_t count = n;
  const auto k = static_cast<std::size_t>(params_.top_k);
  std::int32_t* kept = kept_.data();
  if (k > 0 && k < n) {
    count = k;
    for (std::size_t i = 0; i < k; ++i) kept[i] = static_cast<std::int32_t>(i);
    std::make_heap(kept, kept + k, before);
    for (auto i = static_cast<std::int32_t>(k); i < vocab; ++i) {
      if (!before(i, kept[0])) continue;
      std::pop_heap(kept, kept + k, before);
      kept[k - 1] = i;
      std::push_heap(kept, kept + k, before);
    }
    std::sort(kept, kept + k);
  } else {
    for (std::size_t i = 0; i < n; ++i) kept[i] = static_cast<std::int32_t>(i);
  }

  // Temperature, as weights relative to the largest logit: no intermediate can
  // overflow, and the weight of the best token is exactly 1. `==` covers +Inf,
  // where the difference would be NaN.
  const double temperature = params_.temperature;
  double total = 0.0;
  for (std::size_t j = 0; j < count; ++j) {
    const auto id = static_cast<std::size_t>(kept[j]);
    const double w = y[id] == top
                         ? 1.0
                         : detail::exp_nonpositive((y[id] - top) / temperature);
    weight_[id] = w;
    total += w;  // ascending id
  }

  // Top-p: take tokens best first until their weight reaches p * total.
  if (params_.top_p < 1.0f) {
    const double target = static_cast<double>(params_.top_p) * total;
    std::int32_t* heap = scratch_.data();
    std::copy(kept, kept + count, heap);
    std::make_heap(heap, heap + count, after);  // best in front
    std::size_t left = count;
    double mass = 0.0;
    std::int32_t last = best;
    while (left > 0 && mass < target) {
      std::pop_heap(heap, heap + left, after);
      last = heap[--left];
      mass += weight_[static_cast<std::size_t>(last)];
    }
    std::size_t m = 0;
    for (std::size_t j = 0; j < count; ++j)
      if (!before(last, kept[j])) kept[m++] = kept[j];
    count = m;
  }

  // A token of weight 0 cannot be drawn.
  std::size_t m = 0;
  for (std::size_t j = 0; j < count; ++j)
    if (weight_[static_cast<std::size_t>(kept[j])] > 0.0) kept[m++] = kept[j];
  return m;
}

std::int32_t Sampler::sample(std::span<const float> logits,
                             std::span<const std::int32_t> history) {
  const std::size_t count = filter(logits, history);
  if (params_.greedy) return kept_[0];

  double total = 0.0;
  for (std::size_t j = 0; j < count; ++j)
    total += weight_[static_cast<std::size_t>(kept_[j])];
  // Inverse CDF over the kept ids in ascending order.
  const double target = rng_.next_double() * total;
  double mass = 0.0;
  for (std::size_t j = 0; j < count; ++j) {
    mass += weight_[static_cast<std::size_t>(kept_[j])];
    if (target < mass) return kept_[j];
  }
  // Unreachable, kept as a guard. u <= 1 - 2^-53 and total >= 1 (the best
  // token weighs 1), so u * total rounds to less than total, and `mass` ends
  // equal to total: the same values added in the same order.
  return kept_[count - 1];
}

std::vector<Candidate> Sampler::distribution(
    std::span<const float> logits, std::span<const std::int32_t> history) {
  const std::size_t count = filter(logits, history);
  double total = 0.0;
  for (std::size_t j = 0; j < count; ++j)
    total += weight_[static_cast<std::size_t>(kept_[j])];
  std::vector<Candidate> out;
  out.reserve(count);
  for (std::size_t j = 0; j < count; ++j) {
    const auto id = static_cast<std::size_t>(kept_[j]);
    out.push_back({kept_[j], weight_[id] / total});
  }
  const double* y = penalised_.data();
  std::sort(out.begin(), out.end(),
            [y](const Candidate& a, const Candidate& b) {
              return y[a.id] > y[b.id] || (y[a.id] == y[b.id] && a.id < b.id);
            });
  return out;
}

}  // namespace forge::sampling
