#pragma once

// How far one model's logits are from another's (ADR 0018 §3).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace forge::lab {

struct LogitStats {
  std::size_t positions = 0;
  std::size_t same_top = 0;
  double sum_squares = 0;    // of the logit differences, mean over the vocab
  double max_abs = 0;        // largest logit difference
  double max_relative = 0;   // the same over the position's largest |ref|
  std::vector<double> kl;    // KL(reference || other) per position, in nats
  std::size_t targets = 0;   // positions whose next token is known
  double nll_reference = 0;  // summed over them
  double nll_other = 0;

  double rms() const { return std::sqrt(sum_squares / double(positions)); }
  double mean_kl() const {
    double sum = 0;
    for (const double x : kl) sum += x;
    return sum / double(kl.size());
  }
  double kl_quantile(double q) const {
    std::vector<double> sorted = kl;
    std::sort(sorted.begin(), sorted.end());
    return sorted[static_cast<std::size_t>(q * double(sorted.size() - 1))];
  }
  double perplexity_reference() const {
    return std::exp(nll_reference / double(targets));
  }
  double perplexity_other() const {
    return std::exp(nll_other / double(targets));
  }
};

inline std::size_t arg_max(auto row) {
  return static_cast<std::size_t>(std::max_element(row.begin(), row.end()) -
                                  row.begin());
}

// log(sum(exp(row))), and the maximum it is taken relative to.
template <class T>
double log_sum_exp(std::span<const T> row, double top) {
  double sum = 0;
  for (const T v : row) sum += std::exp(double(v) - top);
  return top + std::log(sum);
}

// One position. `target` is the id that follows, or -1. T is the reference's
// type; everything is computed in F64.
template <class T>
void add_position(LogitStats& s, std::span<const T> reference,
                  std::span<const float> other, long target) {
  if (reference.size() != other.size() || reference.empty()) {
    throw std::invalid_argument("logit rows differ in size");
  }
  const std::size_t top_r = arg_max(reference);
  const std::size_t top_o = arg_max(other);
  const double z_r = log_sum_exp(reference, double(reference[top_r]));
  const double z_o = log_sum_exp(other, double(other[top_o]));
  double kl = 0, squares = 0, largest = 0, scale = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double r = double(reference[i]);
    const double o = double(other[i]);
    kl += std::exp(r - z_r) * ((r - z_r) - (o - z_o));
    squares += (r - o) * (r - o);
    largest = std::max(largest, std::abs(r - o));
    scale = std::max(scale, std::abs(r));
  }
  ++s.positions;
  s.same_top += top_r == top_o ? 1 : 0;
  s.sum_squares += squares / double(reference.size());
  s.max_abs = std::max(s.max_abs, largest);
  if (scale > 0) s.max_relative = std::max(s.max_relative, largest / scale);
  s.kl.push_back(kl);
  if (target >= 0) {
    const auto t = static_cast<std::size_t>(target);
    ++s.targets;
    s.nll_reference += z_r - double(reference[t]);
    s.nll_other += z_o - double(other[t]);
  }
}

}  // namespace forge::lab
