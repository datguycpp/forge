// F-16: structural and exact tests of the assembled decoder (ADR 0010). Value
// checks against F64 references are in decoder_vectors_test.cpp; here every
// comparison is bitwise, against decoder_reference.hpp's independent
// composition or between two runs of the decoder.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <forge/models/decoder.hpp>
#include <forge/ops.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "decoder_reference.hpp"

namespace forge::testing {
namespace {

using models::DecoderConfig;
using models::DecoderStage;
using models::DecoderWorkspace;

// Grouped K/V, biases, tied, target eps and RoPE base. vocab, S, d, heads,
// kv_heads, d_head, ffn, layers and heads/kv_heads are pairwise distinct.
constexpr DecoderConfig kTied{/*vocab=*/31,
                              /*d_model=*/24,
                              /*layers=*/3,
                              /*heads=*/6,
                              /*kv_heads=*/2,
                              /*d_head=*/4,
                              /*ffn=*/10,
                              /*max_positions=*/64,
                              /*rms_eps=*/1e-6f,
                              /*rope_base=*/1e6,
                              /*tied_embeddings=*/true};
// Ungrouped, separate head.
constexpr DecoderConfig kUntied{23, 12, 2,     2,       2,    6,
                                14, 16, 1e-2f, 10000.0, false};

constexpr Dim kS = 7;

Tensor run(const Model& m, std::span<const std::int32_t> ids,
           DecoderWorkspace& ws, Dim n) {
  Tensor logits = new_f32({n, m.config.vocab});
  models::decoder_forward(m.config, m.weights, ids, ws, logits);
  return logits;
}

Tensor run_fresh(const Model& m, std::span<const std::int32_t> ids) {
  DecoderWorkspace ws(m.config, static_cast<Dim>(ids.size()));
  return run(m, ids, ws, static_cast<Dim>(ids.size()));
}

// Hands out storage filled with NaN bytes and counts the calls.
class NanAllocator final : public Allocator {
 public:
  int calls = 0;
  std::size_t bytes = 0;
  int live = 0;
  void* allocate(std::size_t n, std::size_t alignment) override {
    void* p = default_cpu_allocator().allocate(n, alignment);
    std::memset(p, 0xFF, n);
    ++calls;
    ++live;
    bytes = n;
    return p;
  }
  void deallocate(void* p, std::size_t n,
                  std::size_t alignment) noexcept override {
    --live;
    default_cpu_allocator().deallocate(p, n, alignment);
  }
};

struct Seen {
  DecoderStage stage;
  Dim layer;
  Tensor out;  // a copy: the view dies with the callback
  bool read_only;
};

models::DecoderObserver record(std::vector<Seen>& seen) {
  return [&seen](DecoderStage stage, Dim layer, const Tensor& out) {
    Tensor copy = new_f32({out.sizes()[0], out.sizes()[1]});
    std::memcpy(copy.data(), out.data(),
                static_cast<std::size_t>(out.numel()) * sizeof(float));
    seen.push_back(Seen{stage, layer, copy, out.is_read_only()});
  };
}

void expect_matches_composition(const DecoderConfig& c, std::uint64_t seed,
                                bool bias) {
  const Model m = make_model(c, seed, bias);
  const auto ids = make_ids(c, kS, seed + 1);
  const Trace want = compose_decoder(m.config, m.weights, ids, machine_arith());

  DecoderWorkspace ws(c, kS);
  std::vector<Seen> seen;
  Tensor logits = new_f32({kS, c.vocab});
  models::decoder_forward(c, m.weights, ids, ws, logits, record(seen));

  ASSERT_EQ(seen.size(), static_cast<std::size_t>(c.layers) + 2);
  for (const Seen& s : seen) EXPECT_TRUE(s.read_only);
  EXPECT_EQ(seen.front().stage, DecoderStage::Embedding);
  EXPECT_EQ(seen.front().layer, -1);
  EXPECT_TRUE(same_bits(seen.front().out, want.embedding)) << "embedding";
  for (Dim l = 0; l < c.layers; ++l) {
    const Seen& s = seen[static_cast<std::size_t>(l) + 1];
    EXPECT_EQ(s.stage, DecoderStage::Layer);
    EXPECT_EQ(s.layer, l);
    EXPECT_TRUE(same_bits(s.out, want.layers[static_cast<std::size_t>(l)]))
        << "layer " << l;
  }
  EXPECT_EQ(seen.back().stage, DecoderStage::FinalNorm);
  EXPECT_EQ(seen.back().layer, -1);
  EXPECT_TRUE(same_bits(seen.back().out, want.final_norm)) << "final norm";
  EXPECT_TRUE(same_bits(logits, want.logits)) << "logits";

  // Observing changes nothing.
  EXPECT_TRUE(same_bits(run_fresh(m, ids), logits));
}

TEST(Decoder, TiedGroupedMatchesComposedChainBitwise) {
  expect_matches_composition(kTied, 11, true);
}

TEST(Decoder, UntiedUngroupedMatchesComposedChainBitwise) {
  expect_matches_composition(kUntied, 12, false);
}

TEST(Decoder, ComposedChainSeesEveryInput) {
  // Guards the reference itself: each of these changes must change its logits.
  const Model m = make_model(kTied, 13, true);
  const auto ids = make_ids(kTied, kS, 14);
  const Arith ar = machine_arith();
  const Tensor base = compose_decoder(kTied, m.weights, ids, ar).logits;
  Model g = make_model(kTied, 13, true);
  std::swap(g.weights.layers[1].g1, g.weights.layers[1].g2);
  EXPECT_FALSE(
      same_bits(base, compose_decoder(kTied, g.weights, ids, ar).logits));
  Model o = make_model(kTied, 13, true);
  std::swap(o.weights.layers[0], o.weights.layers[1]);
  EXPECT_FALSE(
      same_bits(base, compose_decoder(kTied, o.weights, ids, ar).logits));
}

TEST(Decoder, UntiedWithAnEqualHeadMatchesTiedBitwise) {
  const Model tied = make_model(kTied, 21, true);
  Model untied = make_model(kTied, 21, true);
  untied.config.tied_embeddings = false;
  Tensor copy = new_f32({kTied.d_model, kTied.vocab});
  std::memcpy(copy.data(),
              static_cast<const Tensor&>(untied.weights.embedding).data(),
              static_cast<std::size_t>(copy.numel()) * sizeof(float));
  untied.weights.head = copy;
  const auto ids = make_ids(kTied, kS, 22);
  EXPECT_TRUE(same_bits(run_fresh(tied, ids), run_fresh(untied, ids)));
}

TEST(Decoder, LastRowsAreTheTailOfAllRowsBitwise) {
  const Model m = make_model(kTied, 31, true);
  const auto ids = make_ids(kTied, kS, 32);
  DecoderWorkspace ws(kTied, kS);
  const Tensor all = run(m, ids, ws, kS);
  for (const Dim n : {Dim{1}, Dim{2}, kS - 1, kS}) {
    const Tensor last = run(m, ids, ws, n);
    EXPECT_EQ(std::memcmp(last.data(), f32(all) + (kS - n) * kTied.vocab,
                          static_cast<std::size_t>(n * kTied.vocab) * 4),
              0)
        << "n=" << n;
  }
}

TEST(Decoder, WorkspaceReuseMatchesAFreshOneAsSGoesUpAndDown) {
  const Model m = make_model(kTied, 41, true);
  NanAllocator alloc;
  DecoderWorkspace ws(kTied, 16, &alloc);
  for (const Dim s : {5, 16, 1, 9, 9, 2, 16}) {
    const auto ids = make_ids(kTied, s, 100 + static_cast<std::uint64_t>(s));
    const Tensor got = run(m, ids, ws, s);
    EXPECT_TRUE(same_bits(got, run_fresh(m, ids))) << "S=" << s;
  }
}

TEST(Decoder, OneAllocationOfBytesRequired) {
  NanAllocator alloc;
  const Model m = make_model(kTied, 42, true);
  {
    DecoderWorkspace ws(kTied, 9, &alloc);
    EXPECT_EQ(alloc.calls, 1);
    EXPECT_EQ(alloc.bytes, DecoderWorkspace::bytes_required(kTied, 9));
    run(m, make_ids(kTied, 4, 1), ws, 1);
    run(m, make_ids(kTied, 9, 2), ws, 9);
    EXPECT_EQ(alloc.calls, 1);
    DecoderWorkspace moved = std::move(ws);
    EXPECT_EQ(moved.capacity(), 9);
    run(m, make_ids(kTied, 9, 3), moved, 1);
  }
  EXPECT_EQ(alloc.live, 0);
  EXPECT_LT(DecoderWorkspace::bytes_required(kTied, 8),
            DecoderWorkspace::bytes_required(kTied, 9));
}

TEST(Decoder, AMovedFromWorkspaceThrows) {
  const Model m = make_model(kTied, 43, true);
  const auto ids = make_ids(kTied, kS, 44);
  DecoderWorkspace ws(kTied, kS);
  DecoderWorkspace taken = std::move(ws);
  const auto rejects = [](const auto& call) {
    try {
      call();
      ADD_FAILURE() << "expected a throw";
    } catch (const std::invalid_argument& e) {
      EXPECT_STREQ(e.what(), "decoder: workspace is moved-from");
    }
  };
  // NOLINTBEGIN(bugprone-use-after-move): that use is what is tested.
  rejects([&] { (void)ws.config(); });
  rejects([&] { (void)ws.capacity(); });
  rejects([&] { (void)ws.rope_cos(); });
  rejects([&] { (void)ws.rope_sin(); });
  Tensor logits = new_f32({1, kTied.vocab});
  f32(logits)[0] = 77.5f;
  rejects([&] { models::decoder_forward(kTied, m.weights, ids, ws, logits); });
  EXPECT_EQ(f32(logits)[0], 77.5f);
  // NOLINTEND(bugprone-use-after-move)
  // Assigning to it makes it usable again.
  ws = std::move(taken);
  EXPECT_TRUE(same_bits(run(m, ids, ws, kS), run_fresh(m, ids)));
}

// Each buffer fits by itself; only their sum does not.
TEST(Decoder, BytesRequiredRejectsASumThatDoesNotFit) {
  constexpr Dim kMaxFloats =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
  DecoderConfig c = kTied;
  // The three [4, ffn] buffers take half of the limit each.
  c.ffn = kMaxFloats / 8;
  EXPECT_THROW(DecoderWorkspace::bytes_required(c, 4), std::invalid_argument);
}

// ADR 0010 section 5: every buffer starts on a 64-byte boundary, so the arena
// is the sum of the 30 sizes, each rounded up to 16 floats. For kTied at
// capacity 9 no size is a multiple of 16 before rounding.
TEST(Decoder, EveryBufferIsPaddedTo64Bytes) {
  const DecoderConfig& c = kTied;
  const Dim s = 9, half = c.d_head / 2;
  const std::pair<Dim, Dim> kinds[] = {// {floats, buffers of that size}
                                       {s * c.d_model, 9},
                                       {s * s, 3},
                                       {s * half, 7},
                                       {s * c.d_head, 2},
                                       {c.heads * s * c.d_head, 3},
                                       {c.kv_heads * s * c.d_head, 3},
                                       {s * c.ffn, 3}};
  Dim floats = 0, buffers = 0;
  for (const auto& [n, count] : kinds) {
    EXPECT_NE(n % 16, 0);
    floats += (n + 15) / 16 * 16 * count;
    buffers += count;
  }
  EXPECT_EQ(buffers, 30);
  EXPECT_EQ(DecoderWorkspace::bytes_required(c, s),
            static_cast<std::size_t>(floats) * sizeof(float));

  const auto aligned = [](const Tensor& t) {
    return reinterpret_cast<std::uintptr_t>(t.data()) % kTensorAlignment == 0;
  };
  const Model m = make_model(c, 45, true);
  DecoderWorkspace ws(c, s);
  EXPECT_TRUE(aligned(ws.rope_cos()));
  EXPECT_TRUE(aligned(ws.rope_sin()));
  Tensor logits = new_f32({1, c.vocab});
  models::decoder_forward(
      c, m.weights, make_ids(c, s, 46), ws, logits,
      [&](DecoderStage, Dim, const Tensor& out) { EXPECT_TRUE(aligned(out)); });
}

TEST(Decoder, BytesRequiredRejectsSizesThatDoNotFit) {
  DecoderConfig huge = kTied;
  huge.max_positions = std::numeric_limits<Dim>::max();
  EXPECT_THROW(DecoderWorkspace::bytes_required(huge, Dim{1} << 32),
               std::invalid_argument);
  huge.ffn = std::numeric_limits<Dim>::max() / 2;
  EXPECT_THROW(DecoderWorkspace::bytes_required(huge, 4),
               std::invalid_argument);
  EXPECT_THROW(DecoderWorkspace(kTied, 0), std::invalid_argument);
  EXPECT_THROW(DecoderWorkspace(kTied, kTied.max_positions + 1),
               std::invalid_argument);
}

TEST(Decoder, ThreadCountDoesNotChangeBits) {
  // Large enough that the logits and MLP products are split (ADR 0009 §4).
  constexpr DecoderConfig big{5000, 64, 2, 4, 2, 16, 256, 32, 1e-6f, 1e6, true};
  const Model m = make_model(big, 51, true);
  const auto ids = make_ids(big, 16, 52);
  ops::set_num_threads(1);
  const Tensor serial = run_fresh(m, ids);
  for (const int threads : {2, 4, 9}) {
    ops::set_num_threads(threads);
    EXPECT_TRUE(same_bits(serial, run_fresh(m, ids))) << threads;
  }
  ops::set_num_threads(0);
}

TEST(Decoder, ChangingALaterTokenLeavesEarlierLogitsBitIdentical) {
  const Model m = make_model(kTied, 61, true);
  auto ids = make_ids(kTied, kS, 62);
  const Tensor before = run_fresh(m, ids);
  for (Dim k = 1; k < kS; ++k) {
    auto changed = ids;
    auto& id = changed[static_cast<std::size_t>(k)];
    id = static_cast<std::int32_t>((id + 1) % kTied.vocab);
    const Tensor after = run_fresh(m, changed);
    const auto head_bytes = static_cast<std::size_t>(k * kTied.vocab) * 4;
    EXPECT_EQ(std::memcmp(before.data(), after.data(), head_bytes), 0)
        << "position " << k;
    EXPECT_NE(
        std::memcmp(f32(before) + k * kTied.vocab, f32(after) + k * kTied.vocab,
                    static_cast<std::size_t>(kTied.vocab) * 4),
        0)
        << "position " << k;
  }
}

TEST(Decoder, RopeTablesFollowTheF64Contract) {
  const DecoderWorkspace ws(kTied, 33);
  const auto [cos, sin] = rope_tables_for(kTied, 33);
  EXPECT_TRUE(same_bits(ws.rope_cos(), cos));
  EXPECT_TRUE(same_bits(ws.rope_sin(), sin));
  EXPECT_TRUE(ws.rope_cos().is_read_only());
  EXPECT_EQ(f32(ws.rope_cos())[0], 1.0f);
  EXPECT_EQ(f32(ws.rope_sin())[0], 0.0f);
  // Position 1, pair 1: theta = base^(-2/d_head).
  const double theta = std::pow(1e6, -2.0 / 4.0);
  EXPECT_EQ(f32(ws.rope_cos())[3], static_cast<float>(std::cos(theta)));
}

// Many positions and pairs: an error that starts late in either shows here.
TEST(Decoder, RopeTablesFollowTheF64ContractAtLongContexts) {
  constexpr DecoderConfig c{8, 128, 1, 2, 1, 64, 8, 1024, 1e-6f, 1e6, true};
  const DecoderWorkspace ws(c, c.max_positions);
  const auto [cos, sin] = rope_tables_for(c, c.max_positions);
  EXPECT_TRUE(same_bits(ws.rope_cos(), cos));
  EXPECT_TRUE(same_bits(ws.rope_sin(), sin));
}

// --- out-contract -----------------------------------------------------------

constexpr float kSentinel = 77.5f;

Tensor sentinel_tensor(std::vector<Dim> sizes) {
  Tensor t = new_f32(std::move(sizes));
  for (Dim i = 0; i < t.numel(); ++i) f32(t)[i] = kSentinel;
  return t;
}

void expect_sentinel(const Tensor& t) {
  for (Dim i = 0; i < t.numel(); ++i) ASSERT_EQ(f32(t)[i], kSentinel);
}

// Runs and expects std::invalid_argument whose message contains `what`.
void expect_rejected(const DecoderConfig& c, const models::DecoderWeights& w,
                     std::span<const std::int32_t> ids, DecoderWorkspace& ws,
                     Tensor& logits, const std::string& what) {
  try {
    models::decoder_forward(c, w, ids, ws, logits);
    ADD_FAILURE() << "expected a throw mentioning " << what;
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find(what), std::string::npos) << e.what();
  }
}

struct Contract : ::testing::Test {
  Model m = make_model(kTied, 71, true);
  DecoderWorkspace ws{kTied, 8};
  std::vector<std::int32_t> ids = make_ids(kTied, kS, 72);
  Tensor logits = sentinel_tensor({2, kTied.vocab});

  void rejected(const std::string& what) {
    expect_rejected(m.config, m.weights, ids, ws, logits, what);
    expect_sentinel(logits);
  }
};

TEST_F(Contract, IdsOutsideTheVocabulary) {
  for (const std::int32_t bad :
       {std::int32_t{-1}, static_cast<std::int32_t>(kTied.vocab),
        std::numeric_limits<std::int32_t>::min()}) {
    ids[kS - 1] = bad;
    rejected("ids[6]");
  }
}

TEST_F(Contract, ZeroOrTooManyIds) {
  ids.clear();
  rejected("number of ids");
  ids = make_ids(kTied, 9, 73);
  rejected("number of ids");
}

TEST_F(Contract, WrongLogitsShapes) {
  for (const std::vector<Dim>& shape :
       {std::vector<Dim>{2, kTied.vocab - 1}, std::vector<Dim>{0, kTied.vocab},
        std::vector<Dim>{kS + 1, kTied.vocab}, std::vector<Dim>{kTied.vocab},
        std::vector<Dim>{1, 2, kTied.vocab}}) {
    logits = sentinel_tensor(shape);
    rejected("logits");
  }
}

TEST_F(Contract, ReadOnlyOrStridedLogits) {
  std::vector<float> buf(static_cast<std::size_t>(4 * kTied.vocab), kSentinel);
  Tensor ro = Tensor::view(static_cast<const void*>(buf.data()),
                           {2, kTied.vocab}, DType::F32);
  expect_rejected(m.config, m.weights, ids, ws, ro, "read-only");
  Tensor strided =
      Tensor::view(static_cast<void*>(buf.data()), {2, kTied.vocab}, DType::F32,
                   {2 * kTied.vocab, 1});
  expect_rejected(m.config, m.weights, ids, ws, strided, "contiguous");
  for (const float v : buf) EXPECT_EQ(v, kSentinel);
}

TEST_F(Contract, LogitsOverlappingAWeightOrTheIds) {
  Tensor alias =
      Tensor::view(m.weights.embedding.data(), {1, kTied.vocab}, DType::F32);
  expect_rejected(m.config, m.weights, ids, ws, alias, "weights.embedding");
  Tensor alias2 = Tensor::view(m.weights.layers[2].w_gate.data(),
                               {1, kTied.vocab}, DType::F32);
  expect_rejected(m.config, m.weights, ids, ws, alias2,
                  "weights.layers[2].w_gate");
  std::vector<std::int32_t> shared(static_cast<std::size_t>(kTied.vocab), 1);
  Tensor over_ids = Tensor::view(static_cast<void*>(shared.data()),
                                 {1, kTied.vocab}, DType::F32);
  expect_rejected(m.config, m.weights,
                  std::span<const std::int32_t>(shared.data(), 3), ws, over_ids,
                  "overlaps ids");
}

// Every field differs in at least one case. Each case is a valid model with
// matching weights and logits, so only the config comparison can reject it.
// d_model == heads * d_head, so those three only change in pairs.
TEST_F(Contract, ConfigMustMatchTheWorkspace) {
  using Change = void (*)(DecoderConfig&);
  const std::pair<const char*, Change> changes[] = {
      {"vocab", [](DecoderConfig& c) { c.vocab = 32; }},
      {"d_model, heads",
       [](DecoderConfig& c) {
         c.d_model = 32;
         c.heads = 8;
       }},
      {"d_model, d_head",
       [](DecoderConfig& c) {
         c.d_model = 36;
         c.d_head = 6;
       }},
      {"heads, d_head",
       [](DecoderConfig& c) {
         c.heads = 4;
         c.d_head = 6;
       }},
      {"layers", [](DecoderConfig& c) { c.layers = 2; }},
      {"kv_heads", [](DecoderConfig& c) { c.kv_heads = 3; }},
      {"ffn", [](DecoderConfig& c) { c.ffn = 11; }},
      {"max_positions", [](DecoderConfig& c) { c.max_positions = 63; }},
      {"rms_eps", [](DecoderConfig& c) { c.rms_eps = 1e-5f; }},
      {"rope_base", [](DecoderConfig& c) { c.rope_base = 1e4; }},
      {"tied_embeddings", [](DecoderConfig& c) { c.tied_embeddings = false; }}};
  for (const auto& [name, change] : changes) {
    SCOPED_TRACE(name);
    DecoderConfig other = kTied;
    change(other);
    const Model o = make_model(other, 71, true);
    logits = sentinel_tensor({2, other.vocab});
    expect_rejected(other, o.weights, ids, ws, logits, "workspace");
    expect_sentinel(logits);
  }
}

// Remembers the one allocation, so that a test can alias the arena.
class ArenaAllocator final : public Allocator {
 public:
  float* arena = nullptr;
  void* allocate(std::size_t n, std::size_t alignment) override {
    void* p = default_cpu_allocator().allocate(n, alignment);
    arena = static_cast<float*>(p);
    return p;
  }
  void deallocate(void* p, std::size_t n,
                  std::size_t alignment) noexcept override {
    default_cpu_allocator().deallocate(p, n, alignment);
  }
};

TEST_F(Contract, LogitsOverlappingTheWorkspace) {
  ArenaAllocator alloc;
  DecoderWorkspace exposed(kTied, 8, &alloc);
  Tensor alias = Tensor::view(static_cast<void*>(alloc.arena), {1, kTied.vocab},
                              DType::F32);
  expect_rejected(m.config, m.weights, ids, exposed, alias,
                  "logits overlaps the workspace");
}

TEST_F(Contract, TheWorkspaceOverlappingAnyWeight) {
  ArenaAllocator alloc;
  for (const DecoderConfig& c : {kTied, kUntied}) {
    Model model = make_model(c, 75, true);
    DecoderWorkspace exposed(c, 8, &alloc);
    const auto prompt = make_ids(c, 3, 76);
    Tensor out = sentinel_tensor({1, c.vocab});
    const auto check = [&](Tensor& weight, const std::string& name) {
      const Tensor good = weight;
      const auto sizes = good.sizes();
      weight = Tensor::view(static_cast<void*>(alloc.arena),
                            {sizes.begin(), sizes.end()}, DType::F32);
      expect_rejected(c, model.weights, prompt, exposed, out,
                      "the workspace overlaps weights." + name);
      weight = good;
    };
    check(model.weights.embedding, "embedding");
    check(model.weights.final_gain, "final_gain");
    if (model.weights.head) check(*model.weights.head, "head");
    for (std::size_t l = 0; l < model.weights.layers.size(); ++l) {
      models::DecoderLayerWeights& w = model.weights.layers[l];
      const std::string p = "layers[" + std::to_string(l) + "].";
      check(w.wq, p + "wq");
      check(w.wk, p + "wk");
      check(w.wv, p + "wv");
      check(w.wo, p + "wo");
      check(w.w_gate, p + "w_gate");
      check(w.w_up, p + "w_up");
      check(w.w_down, p + "w_down");
      check(w.g1, p + "g1");
      check(w.g2, p + "g2");
      check(*w.bq, p + "bq");
      check(*w.bk, p + "bk");
      check(*w.bv, p + "bv");
    }
    expect_sentinel(out);
  }
}

TEST_F(Contract, BadWeightsNameTheLayerAndWeight) {
  const Tensor good = m.weights.layers[1].wq;
  m.weights.layers[1].wq = new_f32({kTied.d_model, kTied.d_model + 1});
  rejected("layers[1]: block: weights.wq");
  m.weights.layers[1].wq = good;

  m.weights.layers[2].g2 = new_f32({kTied.d_model - 1});
  rejected("layers[2]: block: weights.g2");
  m.weights.layers[2].g2 = new_f32({kTied.d_model});

  m.weights.layers[0].g1 = new_f32({1, kTied.d_model});
  rejected("layers[0]: block: weights.g1");
  m.weights.layers[0].g1 = new_f32({kTied.d_model});

  m.weights.layers[0].bk = new_f32({kTied.d_model});
  rejected("layers[0]: block: weights.bk");
  m.weights.layers[0].bk.reset();

  const Tensor gain = m.weights.final_gain;
  m.weights.final_gain = new_f32({kTied.d_model + 1});
  rejected("weights.final_gain");
  m.weights.final_gain = gain;

  const Tensor table = m.weights.embedding;
  m.weights.embedding = new_f32({kTied.vocab, kTied.d_model});  // [V, d]
  rejected("weights.embedding");
  m.weights.embedding = table;

  m.weights.head = new_f32({kTied.d_model, kTied.vocab});
  rejected("weights.head");
  m.weights.head.reset();

  m.weights.layers.pop_back();
  rejected("expected 3 layers, got 2");
}

TEST_F(Contract, UntiedNeedsAHeadOfTheRightShape) {
  Model u = make_model(kUntied, 74, false);
  DecoderWorkspace uws(kUntied, 8);
  Tensor out = sentinel_tensor({1, kUntied.vocab});
  u.weights.head = new_f32({kUntied.vocab, kUntied.d_model});
  expect_rejected(kUntied, u.weights, make_ids(kUntied, 3, 1), uws, out,
                  "weights.head");
  u.weights.head.reset();
  expect_rejected(kUntied, u.weights, make_ids(kUntied, 3, 1), uws, out,
                  "weights.head: missing");
  expect_sentinel(out);
}

TEST_F(Contract, ValidateWeightsAcceptsGoodOnes) {
  EXPECT_NO_THROW(models::validate_decoder_weights(m.config, m.weights));
}

TEST_F(Contract, BadConfigs) {
  const auto bad = [](auto change) {
    DecoderConfig c = kTied;
    change(c);
    EXPECT_THROW(models::validate_decoder_config(c), std::invalid_argument);
  };
  bad([](DecoderConfig& c) { c.vocab = 0; });
  bad([](DecoderConfig& c) { c.vocab = Dim{1} << 31; });
  bad([](DecoderConfig& c) { c.layers = 0; });
  bad([](DecoderConfig& c) { c.kv_heads = 4; });
  bad([](DecoderConfig& c) { c.d_model = 25; });
  bad([](DecoderConfig& c) {
    c.heads = 8;
    c.d_head = 3;
  });
  bad([](DecoderConfig& c) { c.rms_eps = 0.0f; });
  bad([](DecoderConfig& c) {
    c.rope_base = std::numeric_limits<double>::infinity();
  });
}

TEST_F(Contract, AThrowingObserverLeavesLogitsUntouched) {
  for (const DecoderStage at : {DecoderStage::Embedding, DecoderStage::Layer,
                                DecoderStage::FinalNorm}) {
    const models::DecoderObserver boom = [at](DecoderStage stage, Dim,
                                              const Tensor&) {
      if (stage == at) throw std::runtime_error("observer");
    };
    EXPECT_THROW(
        models::decoder_forward(m.config, m.weights, ids, ws, logits, boom),
        std::runtime_error);
    expect_sentinel(logits);
  }
  // The workspace is still usable.
  models::decoder_forward(m.config, m.weights, ids, ws, logits);
  EXPECT_TRUE(same_bits(logits, [&] {
    DecoderWorkspace fresh(kTied, 8);
    return run(m, ids, fresh, 2);
  }()));
}

}  // namespace
}  // namespace forge::testing
