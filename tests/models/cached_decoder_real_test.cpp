// Opt-in (FORGE_MODEL_DIR): on the real model the cached decoder gives the
// bits of decoder_forward, at lengths past 1024 positions, chunked. Not set:
// skipped; set but wrong: failed. Takes a few minutes.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/loader.hpp>
#include <random>
#include <span>
#include <vector>

namespace forge::testing {
namespace {

TEST(CachedDecoderRealModel, MatchesTheUncachedDecoder) {
  const char* dir = std::getenv("FORGE_MODEL_DIR");
  if (dir == nullptr) GTEST_SKIP() << "FORGE_MODEL_DIR is not set";
  const models::LoadedModel model = models::load_model(dir);
  const models::DecoderConfig& c = model.config;

  constexpr Dim kLongest = 1100;
  std::mt19937_64 rng(5);
  std::vector<std::int32_t> ids(kLongest);
  for (auto& id : ids) {
    id = static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(c.vocab));
  }

  models::CachedDecoderOptions options;
  options.capacity = kLongest;
  models::CachedDecoder cached(c, model.weights, options);
  models::KvCache cache(c, kLongest);
  models::DecoderWorkspace workspace(c, kLongest);
  Tensor want = Tensor::empty({1, c.vocab}, DType::F32);

  // Pieces ending at these lengths: single ids, under, at and over a chunk and
  // over a block of the cache.
  const std::size_t ends[] = {1,   2,   3,   63,  64,   65,   129,
                              130, 255, 257, 300, 1024, 1025, 1100};
  std::size_t at = 0;
  for (const std::size_t end : ends) {
    const std::span<const float> got =
        end - at == 1
            ? cached.decode(cache, ids[at])
            : cached.prefill(cache, std::span(ids).subspan(at, end - at));
    at = end;
    models::decoder_forward(c, model.weights, std::span(ids).first(end),
                            workspace, want);
    ASSERT_EQ(got.size(), static_cast<std::size_t>(c.vocab));
    ASSERT_EQ(std::memcmp(got.data(), std::as_const(want).data(),
                          got.size() * sizeof(float)),
              0)
        << "length " << end;
  }
}

}  // namespace
}  // namespace forge::testing
