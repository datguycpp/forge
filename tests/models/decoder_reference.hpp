#pragma once

// F-16 test references for the decoder. Neither calls models::block() or
// models::attention():
//
//  compose_decoder  the F32 pipeline written out op by op, compared BITWISE
//                   with decoder_forward. The rounding of matmul and of the
//                   exp kernel is a parameter, so the arithmetic of a machine
//                   without FMA can be reproduced on one that has it.
//  reference_f64    the whole decoder in F64 from the ids and the F32 weight,
//                   table, alpha and eps bits (ADR 0003 §4). The reference of
//                   the decoder_e2e row.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <forge/models/decoder.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "cpu/vecmath_kernels.hpp"

namespace forge::testing {

struct Arith {
  ops::MatmulRounding rounding;
  const cpu::VecKernel* vec;
};

inline Arith machine_arith() {
  return Arith{ops::matmul_rounding(), &cpu::vec_kernel()};
}

inline Tensor new_f32(std::vector<Dim> sizes) {
  return Tensor::empty(std::move(sizes), DType::F32);
}

inline float* f32(Tensor& t) { return static_cast<float*>(t.data()); }
inline const float* f32(const Tensor& t) {
  return static_cast<const float*>(t.data());
}

inline bool same_bits(const Tensor& a, const Tensor& b) {
  return a.numel() == b.numel() &&
         std::memcmp(a.data(), b.data(),
                     static_cast<std::size_t>(a.numel()) * sizeof(float)) == 0;
}

// cos/sin [S, d_head/2] for positions 0 .. S-1 (ADR 0005 §1.4).
inline std::pair<Tensor, Tensor> rope_tables_for(const models::DecoderConfig& c,
                                                 Dim s) {
  const Dim half = c.d_head / 2;
  Tensor cos = new_f32({s, half});
  Tensor sin = new_f32({s, half});
  for (Dim p = 0; p < s; ++p) {
    for (Dim j = 0; j < half; ++j) {
      const double theta =
          std::pow(c.rope_base, -2.0 * static_cast<double>(j) /
                                    static_cast<double>(c.d_head));
      const double angle = static_cast<double>(p) * theta;
      f32(cos)[p * half + j] = static_cast<float>(std::cos(angle));
      f32(sin)[p * half + j] = static_cast<float>(std::sin(angle));
    }
  }
  return {cos, sin};
}

// --- F32 composition --------------------------------------------------------

inline Tensor mm(const Tensor& a, const Tensor& b, const Arith& ar) {
  Tensor out = new_f32({a.sizes()[0], b.sizes()[1]});
  ops::matmul_naive(a, b, out, ar.rounding);
  return out;
}

inline Tensor norm_rows(const Tensor& x, float eps, const Arith& ar) {
  const Dim s = x.sizes()[0], d = x.sizes()[1];
  Tensor out = new_f32({s, d});
  for (Dim i = 0; i < s; ++i) {
    ar.vec->rmsnorm(f32(x) + i * d, f32(out) + i * d, d, eps);
  }
  return out;
}

// gain (and bias) as whole-matrix ops: the vector repeated for every row.
inline Tensor repeat_rows(const Tensor& v, Dim rows) {
  const Dim width = v.sizes()[0];
  Tensor full = new_f32({rows, width});
  for (Dim i = 0; i < rows; ++i) {
    std::memcpy(f32(full) + i * width, v.data(),
                static_cast<std::size_t>(width) * sizeof(float));
  }
  return full;
}

inline Tensor times_gain(const Tensor& x, const Tensor& gain) {
  Tensor out = new_f32({x.sizes()[0], x.sizes()[1]});
  ops::mul(x, repeat_rows(gain, x.sizes()[0]), out);
  return out;
}

inline Tensor plus(const Tensor& a, const Tensor& b) {
  Tensor out = new_f32({a.sizes()[0], a.sizes()[1]});
  ops::add(a, b, out);
  return out;
}

// Columns [h*dh, (h+1)*dh) of the rows of x: head h as [S, dh].
inline Tensor head_of(const Tensor& x, Dim h, Dim dh) {
  const Dim s = x.sizes()[0], width = x.sizes()[1];
  Tensor out = new_f32({s, dh});
  for (Dim i = 0; i < s; ++i) {
    std::memcpy(f32(out) + i * dh, f32(x) + i * width + h * dh,
                static_cast<std::size_t>(dh) * sizeof(float));
  }
  return out;
}

inline Tensor rotate(const Tensor& x, const Tensor& cos, const Tensor& sin) {
  const Dim s = x.sizes()[0], half = x.sizes()[1] / 2;
  ops::RopeScratch scratch{new_f32({s, half}), new_f32({s, half}),
                           new_f32({s, half}), new_f32({s, half}),
                           new_f32({s, half})};
  Tensor out = new_f32({s, 2 * half});
  ops::rope(x, cos, sin, scratch, out);
  return out;
}

inline Tensor compose_layer(const models::DecoderConfig& c,
                            const models::DecoderLayerWeights& w,
                            const Tensor& x, const Tensor& cos,
                            const Tensor& sin, const Arith& ar) {
  const Dim s = x.sizes()[0], d = c.d_model, dh = c.d_head;
  const Tensor n1 = times_gain(norm_rows(x, c.rms_eps, ar), w.g1);
  Tensor q = mm(n1, w.wq, ar);
  Tensor k = mm(n1, w.wk, ar);
  Tensor v = mm(n1, w.wv, ar);
  if (w.bq) q = plus(q, repeat_rows(*w.bq, s));
  if (w.bk) k = plus(k, repeat_rows(*w.bk, s));
  if (w.bv) v = plus(v, repeat_rows(*w.bv, s));

  const float alpha = 1.0f / std::sqrt(static_cast<float>(dh));
  Tensor merged = new_f32({s, d});
  for (Dim h = 0; h < c.heads; ++h) {
    const Dim kv = h / (c.heads / c.kv_heads);
    const Tensor q_rot = rotate(head_of(q, h, dh), cos, sin);
    const Tensor k_rot = rotate(head_of(k, kv, dh), cos, sin);
    Tensor q_s = new_f32({s, dh});
    ops::scale(q_rot, alpha, q_s);
    Tensor k_t = new_f32({dh, s});
    for (Dim i = 0; i < s; ++i) {
      for (Dim j = 0; j < dh; ++j) f32(k_t)[j * s + i] = f32(k_rot)[i * dh + j];
    }
    Tensor scores = mm(q_s, k_t, ar);
    Tensor probs = new_f32({s, s});
    for (Dim i = 0; i < s; ++i) {
      for (Dim j = i + 1; j < s; ++j) {
        f32(scores)[i * s + j] += -std::numeric_limits<float>::infinity();
      }
      ar.vec->softmax(f32(scores) + i * s, f32(probs) + i * s, s);
    }
    const Tensor out_h = mm(probs, head_of(v, kv, dh), ar);
    for (Dim i = 0; i < s; ++i) {
      std::memcpy(f32(merged) + i * d + h * dh, f32(out_h) + i * dh,
                  static_cast<std::size_t>(dh) * sizeof(float));
    }
  }

  const Tensor resid = plus(x, mm(merged, w.wo, ar));
  const Tensor n2 = times_gain(norm_rows(resid, c.rms_eps, ar), w.g2);
  const Tensor gate = mm(n2, w.w_gate, ar);
  const Tensor up = mm(n2, w.w_up, ar);
  Tensor act = new_f32({s, c.ffn});
  ar.vec->swiglu(f32(gate), f32(up), f32(act), s * c.ffn);
  return plus(resid, mm(act, w.w_down, ar));
}

struct Trace {
  Tensor embedding;
  std::vector<Tensor> layers;
  Tensor final_norm;
  Tensor logits;  // [S, vocab]
};

inline Trace compose_decoder(const models::DecoderConfig& c,
                             const models::DecoderWeights& w,
                             std::span<const std::int32_t> ids,
                             const Arith& ar) {
  const Dim s = static_cast<Dim>(ids.size()), d = c.d_model;
  Tensor x = new_f32({s, d});
  for (Dim i = 0; i < s; ++i) {
    for (Dim j = 0; j < d; ++j) {
      f32(x)[i * d + j] =
          f32(w.embedding)[j * c.vocab + ids[static_cast<std::size_t>(i)]];
    }
  }
  const auto [cos, sin] = rope_tables_for(c, s);
  const Tensor embedding = x;
  std::vector<Tensor> layers;
  for (const models::DecoderLayerWeights& layer : w.layers) {
    x = compose_layer(c, layer, x, cos, sin, ar);
    layers.push_back(x);
  }
  const Tensor final_norm =
      times_gain(norm_rows(x, c.rms_eps, ar), w.final_gain);
  const Tensor logits = mm(final_norm, w.head ? *w.head : w.embedding, ar);
  return Trace{embedding, layers, final_norm, logits};
}

// --- F64 reference ----------------------------------------------------------

struct Mat {
  Dim rows = 0, cols = 0;
  std::vector<double> v;
  Mat(Dim r, Dim c)
      : rows(r), cols(c), v(static_cast<std::size_t>(r * c), 0.0) {}
  double& at(Dim i, Dim j) { return v[static_cast<std::size_t>(i * cols + j)]; }
  double at(Dim i, Dim j) const {
    return v[static_cast<std::size_t>(i * cols + j)];
  }
};

inline Mat promote(const Tensor& t) {
  Mat m(t.sizes()[0], t.sizes()[1]);
  for (std::size_t i = 0; i < m.v.size(); ++i) m.v[i] = f32(t)[i];
  return m;
}

inline Mat mm64(const Mat& a, const Mat& b) {
  Mat out(a.rows, b.cols);
  for (Dim i = 0; i < a.rows; ++i) {
    for (Dim k = 0; k < a.cols; ++k) {
      const double aik = a.at(i, k);
      for (Dim j = 0; j < b.cols; ++j) out.at(i, j) += aik * b.at(k, j);
    }
  }
  return out;
}

inline Mat rmsnorm64(const Mat& x, double eps, const Tensor& gain) {
  Mat out(x.rows, x.cols);
  for (Dim i = 0; i < x.rows; ++i) {
    double sum = 0.0;
    for (Dim j = 0; j < x.cols; ++j) sum += x.at(i, j) * x.at(i, j);
    const double denom = std::sqrt(sum / static_cast<double>(x.cols) + eps);
    for (Dim j = 0; j < x.cols; ++j) {
      out.at(i, j) = static_cast<double>(f32(gain)[j]) * (x.at(i, j) / denom);
    }
  }
  return out;
}

inline std::vector<double> reference_f64(const models::DecoderConfig& c,
                                         const models::DecoderWeights& w,
                                         std::span<const std::int32_t> ids) {
  const Dim s = static_cast<Dim>(ids.size()), d = c.d_model, dh = c.d_head;
  const Dim half = dh / 2;
  const auto [cos, sin] = rope_tables_for(c, s);
  const double alpha =
      static_cast<double>(1.0f / std::sqrt(static_cast<float>(dh)));
  const double eps = static_cast<double>(c.rms_eps);

  Mat x(s, d);
  for (Dim i = 0; i < s; ++i) {
    for (Dim j = 0; j < d; ++j) {
      x.at(i, j) =
          f32(w.embedding)[j * c.vocab + ids[static_cast<std::size_t>(i)]];
    }
  }
  for (const models::DecoderLayerWeights& l : w.layers) {
    const Mat n1 = rmsnorm64(x, eps, l.g1);
    Mat q = mm64(n1, promote(l.wq));
    Mat k = mm64(n1, promote(l.wk));
    Mat v = mm64(n1, promote(l.wv));
    const auto add_bias = [](Mat& m, const std::optional<Tensor>& b) {
      if (!b) return;
      for (Dim i = 0; i < m.rows; ++i) {
        for (Dim j = 0; j < m.cols; ++j) m.at(i, j) += f32(*b)[j];
      }
    };
    add_bias(q, l.bq);
    add_bias(k, l.bk);
    add_bias(v, l.bv);

    Mat merged(s, d);
    for (Dim h = 0; h < c.heads; ++h) {
      const Dim kv = h / (c.heads / c.kv_heads);
      const auto rotated = [&](const Mat& m, Dim head) {
        Mat out(s, dh);
        for (Dim i = 0; i < s; ++i) {
          for (Dim j = 0; j < half; ++j) {
            const double a = m.at(i, head * dh + j);
            const double b = m.at(i, head * dh + half + j);
            const double co = f32(cos)[i * half + j];
            const double si = f32(sin)[i * half + j];
            out.at(i, j) = a * co - b * si;
            out.at(i, half + j) = b * co + a * si;
          }
        }
        return out;
      };
      const Mat q_rot = rotated(q, h);
      const Mat k_rot = rotated(k, kv);
      for (Dim i = 0; i < s; ++i) {
        std::vector<double> p(static_cast<std::size_t>(i + 1), 0.0);
        double top = -std::numeric_limits<double>::infinity();
        for (Dim t = 0; t <= i; ++t) {
          double score = 0.0;
          for (Dim j = 0; j < dh; ++j) {
            score += (q_rot.at(i, j) * alpha) * k_rot.at(t, j);
          }
          p[static_cast<std::size_t>(t)] = score;
          top = std::max(top, score);
        }
        double sum = 0.0;
        for (double& value : p) {
          value = std::exp(value - top);
          sum += value;
        }
        for (Dim t = 0; t <= i; ++t) {
          const double weight = p[static_cast<std::size_t>(t)] / sum;
          for (Dim j = 0; j < dh; ++j) {
            merged.at(i, h * dh + j) += weight * v.at(t, kv * dh + j);
          }
        }
      }
    }

    Mat resid = mm64(merged, promote(l.wo));
    for (std::size_t i = 0; i < resid.v.size(); ++i) resid.v[i] += x.v[i];
    const Mat n2 = rmsnorm64(resid, eps, l.g2);
    Mat gate = mm64(n2, promote(l.w_gate));
    const Mat up = mm64(n2, promote(l.w_up));
    for (std::size_t i = 0; i < gate.v.size(); ++i) {
      gate.v[i] = gate.v[i] / (1.0 + std::exp(-gate.v[i])) * up.v[i];
    }
    x = mm64(gate, promote(l.w_down));
    for (std::size_t i = 0; i < x.v.size(); ++i) x.v[i] += resid.v[i];
  }
  return mm64(rmsnorm64(x, eps, w.final_gain),
              promote(w.head ? *w.head : w.embedding))
      .v;
}

// --- random decoders --------------------------------------------------------

struct Model {
  models::DecoderConfig config;
  models::DecoderWeights weights;
};

// Every tensor is drawn independently: matrices N(0,1)/sqrt(fan_in) (so
// activations stay O(1)), embedding and head N(0,1), gains 1 + N(0,1)/4,
// biases N(0,1)/2.
inline Model make_model(const models::DecoderConfig& c, std::uint64_t seed,
                        bool bias) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const auto draw = [&](std::vector<Dim> sizes, float scale, float shift) {
    Tensor t = new_f32(std::move(sizes));
    for (Dim i = 0; i < t.numel(); ++i) f32(t)[i] = shift + scale * normal(rng);
    return t;
  };
  const auto matrix = [&](Dim in, Dim out) {
    return draw({in, out}, 1.0f / std::sqrt(static_cast<float>(in)), 0.0f);
  };
  const Dim d = c.d_model, kvd = c.kv_heads * c.d_head;
  std::vector<models::DecoderLayerWeights> layers;
  for (Dim l = 0; l < c.layers; ++l) {
    models::DecoderLayerWeights w{
        matrix(d, d),     matrix(d, kvd),         matrix(d, kvd),
        matrix(d, d),     matrix(d, c.ffn),       matrix(d, c.ffn),
        matrix(c.ffn, d), draw({d}, 0.25f, 1.0f), draw({d}, 0.25f, 1.0f)};
    if (bias) {
      w.bq = draw({d}, 0.5f, 0.0f);
      w.bk = draw({kvd}, 0.5f, 0.0f);
      w.bv = draw({kvd}, 0.5f, 0.0f);
    }
    layers.push_back(std::move(w));
  }
  models::DecoderWeights weights{draw({d, c.vocab}, 1.0f, 0.0f),
                                 std::move(layers), draw({d}, 0.25f, 1.0f)};
  if (!c.tied_embeddings) weights.head = draw({d, c.vocab}, 1.0f, 0.0f);
  return Model{c, std::move(weights)};
}

inline std::vector<std::int32_t> make_ids(const models::DecoderConfig& c, Dim s,
                                          std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(s));
  for (auto& id : ids) {
    id = static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(c.vocab));
  }
  return ids;
}

}  // namespace forge::testing
