#pragma once

// Reads a "forge-reference 1" directory (tools/reference_qwen2.py) with F64
// values and checks a loaded model against it, position by position.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <forge/models/loader.hpp>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixtures.hpp"

namespace forge::testing {

struct ReferencePrompt {
  std::string name;
  std::vector<std::int32_t> ids;
};

struct Reference {
  std::filesystem::path dir;
  Dim vocab = 0, d_model = 0, layers = 0;
  std::vector<ReferencePrompt> prompts;
};

// Throws std::runtime_error on anything unexpected: a wrong or incomplete
// directory must fail a test, never skip it.
inline Reference read_reference(const std::filesystem::path& dir) {
  Reference r;
  r.dir = dir;
  std::ifstream in(dir / "manifest.txt");
  const auto bad = [&](const std::string& why) {
    throw std::runtime_error("reference '" + dir.string() + "': " + why);
  };
  std::string line;
  if (!std::getline(in, line) || line != "forge-reference 1") {
    bad("no manifest.txt of format forge-reference 1");
  }
  if (!std::getline(in, line) || line != "dtype f64") bad("dtype is not f64");
  std::string word;
  if (!(in >> word >> r.vocab >> r.d_model >> r.layers) || word != "model") {
    bad("bad model line");
  }
  while (in >> word) {
    ReferencePrompt p;
    std::size_t s = 0;
    if (word != "prompt" || !(in >> p.name >> s) || s == 0) bad("bad prompt");
    p.ids.resize(s);
    for (std::int32_t& id : p.ids) {
      if (!(in >> id)) bad("prompt '" + p.name + "' is cut short");
    }
    r.prompts.push_back(std::move(p));
  }
  if (r.prompts.empty()) bad("no prompts");
  return r;
}

// Sequential F64 rows of one reference file, whose size is checked at open.
class RowFile {
 public:
  RowFile(const std::filesystem::path& path, Dim rows, Dim width)
      : path_(path), row_(static_cast<std::size_t>(width)) {
    const auto want = static_cast<std::uintmax_t>(rows * width) * 8;
    if (!std::filesystem::is_regular_file(path) ||
        std::filesystem::file_size(path) != want) {
      throw std::runtime_error("reference file '" + path.string() +
                               "' is missing or has the wrong size");
    }
    in_.open(path, std::ios::binary);
  }

  const std::vector<double>& next() {
    in_.read(reinterpret_cast<char*>(row_.data()),
             static_cast<std::streamsize>(row_.size() * sizeof(double)));
    if (!in_) throw std::runtime_error("cannot read " + path_.string());
    return row_;
  }

 private:
  std::filesystem::path path_;
  std::ifstream in_;
  std::vector<double> row_;
};

// Channels left out of the second hidden-state check.
inline constexpr std::size_t kTrimmed = 16;

struct CheckResult {
  // Largest atol_scale each row would have needed: (|d| - rtol*|ref|) / scale.
  double hidden = 0, hidden_trimmed = 0, logits = 0;
  std::size_t failed_rows = 0, argmax_differs = 0, positions = 0;
};

namespace detail {

inline void check_row(const std::vector<double>& got,
                      const std::vector<double>& want, const ToleranceRow& row,
                      const std::string& what, double& need,
                      CheckResult& result) {
  const CloseReport report = evaluate_close(what.c_str(), got, want, row);
  if (!report.pass && ++result.failed_rows <= 8) ADD_FAILURE() << report.detail;
  double scale = 0;
  for (const double w : want) scale = std::max(scale, std::abs(w));
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double excess =
        std::abs(got[i] - want[i]) - row.rtol * std::abs(want[i]);
    need = std::max(need, scale > 0    ? excess / scale
                          : excess > 0 ? std::numeric_limits<double>::infinity()
                                       : 0.0);
  }
}

// The channels of want without the kTrimmed largest magnitudes, and got at
// the same channels.
inline void trim(const std::vector<double>& got,
                 const std::vector<double>& want, std::vector<double>& got_out,
                 std::vector<double>& want_out) {
  std::vector<std::size_t> order(want.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::nth_element(order.begin(), order.end() - kTrimmed, order.end(),
                   [&](std::size_t a, std::size_t b) {
                     return std::abs(want[a]) < std::abs(want[b]);
                   });
  got_out.clear();
  want_out.clear();
  for (std::size_t i = 0; i + kTrimmed < order.size(); ++i) {
    got_out.push_back(got[order[i]]);
    want_out.push_back(want[order[i]]);
  }
}

}  // namespace detail

// Runs the model on every prompt and compares the embedding, every layer, the
// final norm and the logits of every position. `embedding_row` names the row
// of the embedding output, which is a plain copy of the weights.
inline CheckResult check_model(const models::LoadedModel& model,
                               const Reference& ref,
                               const ToleranceRow& hidden_row,
                               const ToleranceRow& logits_row) {
  const models::DecoderConfig& c = model.config;
  if (c.vocab != ref.vocab || c.d_model != ref.d_model ||
      c.layers != ref.layers) {
    throw std::runtime_error("the reference is for another model");
  }
  const ToleranceRow& embed_row = row_by_name("embed");
  const Dim stages = c.layers + 2;
  CheckResult result;
  for (const ReferencePrompt& p : ref.prompts) {
    SCOPED_TRACE(p.name);
    const Dim s = static_cast<Dim>(p.ids.size());
    models::DecoderWorkspace workspace(c, s);
    Tensor logits = Tensor::empty({s, c.vocab}, DType::F32);
    RowFile hidden(ref.dir / (p.name + ".hidden"), stages * s, c.d_model);
    Dim stage = 0;
    std::vector<double> got(static_cast<std::size_t>(c.d_model));
    std::vector<double> got_trim, want_trim;
    models::decoder_forward(
        c, model.weights, p.ids, workspace, logits,
        [&](models::DecoderStage, Dim, const Tensor& out) {
          const auto* data = static_cast<const float*>(out.data());
          for (Dim i = 0; i < s; ++i) {
            const std::vector<double>& want = hidden.next();
            std::copy_n(data + i * c.d_model, c.d_model, got.begin());
            const std::string what = p.name + " stage " +
                                     std::to_string(stage) + " position " +
                                     std::to_string(i);
            if (stage == 0) {
              double unused = 0;
              detail::check_row(got, want, embed_row, what, unused, result);
              continue;
            }
            detail::check_row(got, want, hidden_row, what, result.hidden,
                              result);
            if (want.size() > 4 * kTrimmed) {
              detail::trim(got, want, got_trim, want_trim);
              detail::check_row(got_trim, want_trim, hidden_row,
                                what + " trimmed", result.hidden_trimmed,
                                result);
            }
          }
          ++stage;
        });
    EXPECT_EQ(stage, stages);

    RowFile reference_logits(ref.dir / (p.name + ".logits"), s, c.vocab);
    const auto* data = static_cast<const float*>(logits.data());
    std::vector<double> row(static_cast<std::size_t>(c.vocab));
    for (Dim i = 0; i < s; ++i) {
      const std::vector<double>& want = reference_logits.next();
      std::copy_n(data + i * c.vocab, c.vocab, row.begin());
      detail::check_row(row, want, logits_row,
                        p.name + " logits position " + std::to_string(i),
                        result.logits, result);
      const auto got_top = std::max_element(row.begin(), row.end());
      const auto want_top = std::max_element(want.begin(), want.end());
      if (got_top - row.begin() != want_top - want.begin()) {
        ++result.argmax_differs;
        // The gap tells a wrong model from a near tie.
        ADD_FAILURE()
            << p.name << ": argmax differs at position " << i
            << "; the reference puts them "
            << *want_top - want[static_cast<std::size_t>(got_top - row.begin())]
            << " apart";
      }
      ++result.positions;
    }
  }
  EXPECT_EQ(result.failed_rows, 0u);
  return result;
}

}  // namespace forge::testing
