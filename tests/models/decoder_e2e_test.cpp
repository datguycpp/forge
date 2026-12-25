// F-16: the whole decoder against an F64 reference run from the ids (the
// decoder_e2e row, ADR 0003 §2 amendment). The stage-fed vector checks never
// see accumulated error; this one does.
//
// The row's constant is derived from this test's measurement:
//   FORGE_DECODER_E2E_SEEDS=n  seeds per geometry (default 2)
//   FORGE_DECODER_E2E_WIDE=1   adds the large geometries (slow, much memory)
//   FORGE_DECODER_E2E_REPORT=1 prints the worst error and margin per geometry

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <forge/models/decoder.hpp>
#include <limits>
#include <string>
#include <vector>

#include "decoder_reference.hpp"
#include "fixtures.hpp"

namespace forge::testing {
namespace {

struct Geometry {
  const char* name;
  Dim s;
  models::DecoderConfig config;
  bool bias;
  bool wide;
};

// {vocab, d_model, layers, heads, kv_heads, d_head, ffn, max_positions, eps,
//  base, tied}
const Geometry kGeometries[] = {
    {"small-tied",
     7,
     {31, 24, 3, 6, 2, 4, 10, 64, 1e-6f, 1e6, true},
     true,
     false},
    {"small-untied",
     7,
     {23, 12, 2, 2, 2, 6, 14, 16, 1e-2f, 1e4, false},
     false,
     false},
    {"mid",
     24,
     {200, 128, 6, 4, 2, 32, 256, 64, 1e-6f, 1e6, true},
     true,
     false},
    {"deep",
     16,
     {100, 64, 24, 8, 2, 8, 128, 64, 1e-6f, 1e6, true},
     true,
     false},
    {"long",
     256,
     {128, 64, 4, 4, 2, 16, 128, 256, 1e-6f, 1e6, true},
     true,
     true},
    {"qwen-width",
     32,
     {512, 896, 4, 14, 2, 64, 4864, 64, 1e-6f, 1e6, true},
     true,
     true},
    {"qwen-depth",
     16,
     {512, 896, 24, 14, 2, 64, 4864, 64, 1e-6f, 1e6, true},
     true,
     true},
};

long env_long(const char* name, long fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::strtol(v, nullptr, 10) : fallback;
}

struct Worst {
  double error = 0.0;  // max |d| / max |ref|
  double margin = std::numeric_limits<double>::infinity();  // min bound / |d|
  void add(const Tensor& got, const std::vector<double>& want,
           const ToleranceRow& row) {
    double scale = 0.0;
    for (const double w : want) scale = std::max(scale, std::abs(w));
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::abs(static_cast<double>(f32(got)[i]) - want[i]);
      error = std::max(error, d / scale);
      if (d > 0.0) {
        margin = std::min(
            margin,
            (row.atol_scale * scale + row.rtol * std::abs(want[i])) / d);
      }
    }
  }
};

TEST(DecoderEndToEnd, ComposedLogitsMatchTheF64Reference) {
  const ToleranceRow& row = row_by_name("decoder_e2e");
  const long seeds = env_long("FORGE_DECODER_E2E_SEEDS", 2);
  const bool wide = env_long("FORGE_DECODER_E2E_WIDE", 0) != 0;
  const bool report = env_long("FORGE_DECODER_E2E_REPORT", 0) != 0;

  // The arithmetic of a machine without FMA, where this one has such a kernel.
  const cpu::VecKernel* unfused = nullptr;
  for (const cpu::VecKernel& k : cpu::vec_kernels()) {
    if (k.rounding == ops::MatmulRounding::MulThenAdd) unfused = &k;
  }
  ASSERT_NE(unfused, nullptr);

  for (const Geometry& g : kGeometries) {
    if (g.wide && !wide) continue;
    Worst machine, mul_add;
    for (long seed = 1; seed <= seeds; ++seed) {
      SCOPED_TRACE(std::string(g.name) + " seed " + std::to_string(seed));
      const auto u = static_cast<std::uint64_t>(seed);
      const Model m = make_model(g.config, 1000 + u, g.bias);
      const auto ids = make_ids(g.config, g.s, 2000 + u);
      const std::vector<double> want = reference_f64(m.config, m.weights, ids);

      models::DecoderWorkspace ws(m.config, g.s);
      Tensor logits = new_f32({g.s, m.config.vocab});
      models::decoder_forward(m.config, m.weights, ids, ws, logits);
      expect_close("decoder_forward", logits, want, row);
      machine.add(logits, want, row);

      const Tensor other =
          compose_decoder(m.config, m.weights, ids,
                          Arith{ops::MatmulRounding::MulThenAdd, unfused})
              .logits;
      expect_close("decoder multiply-then-add", other, want, row);
      mul_add.add(other, want, row);
    }
    if (report) {
      std::printf(
          "E2E %-13s seeds=%ld machine(%s): error=%.3g margin=%.3g  "
          "mul-then-add(%s): error=%.3g margin=%.3g\n",
          g.name, seeds, cpu::vec_kernel().name, machine.error, machine.margin,
          unfused->name, mul_add.error, mul_add.margin);
      std::fflush(stdout);
    }
  }
}

}  // namespace
}  // namespace forge::testing
