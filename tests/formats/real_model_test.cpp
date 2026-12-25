// Opt-in test against Qwen2.5-0.5B-Instruct. FORGE_MODEL_DIR unset: skipped.
// Set but wrong or incomplete: failed.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <forge/formats/convert.hpp>
#include <forge/formats/model_config.hpp>
#include <forge/formats/safetensors.hpp>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using forge::Dim;
using namespace forge::formats;

std::uint64_t fnv1a64(const std::vector<float>& values) {
  std::vector<unsigned char> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  std::uint64_t h = 14695981039346656037ULL;
  for (const unsigned char b : bytes) {
    h ^= b;
    h *= 1099511628211ULL;
  }
  return h;
}

struct Expected {
  const char* name;
  std::vector<Dim> shape;
  std::uint64_t linear;      // FNV-1a 64 of the F32 bytes, file order
  std::uint64_t transposed;  // same, transposed; 0 for vectors
};

TEST(RealModel, MatchesTheReferenceLoader) {
  const char* env = std::getenv("FORGE_MODEL_DIR");
  if (env == nullptr) GTEST_SKIP() << "FORGE_MODEL_DIR is not set";
  const fs::path dir = env;

  const ModelConfig config = load_model_config(dir / "config.json");
  EXPECT_TRUE(config.ignored_keys.empty());
  EXPECT_EQ(config.parameter_count, 494032768);
  const GenerationConfig generation =
      load_generation_config(dir / "generation_config.json");
  EXPECT_EQ(generation.eos_token_ids,
            std::vector<std::int64_t>({151645, 151643}));

  const SafetensorsFile file = SafetensorsFile::open(dir / "model.safetensors");
  ASSERT_EQ(file.tensors().size(), 290u);
  EXPECT_EQ(file.find("lm_head.weight"), nullptr);  // tied

  std::int64_t parameters = 0;
  const auto expect_tensor = [&](const std::string& name,
                                 std::vector<Dim> shape) {
    const TensorInfo* t = file.find(name);
    ASSERT_NE(t, nullptr) << name;
    EXPECT_EQ(t->dtype, StoredDType::BF16) << name;
    EXPECT_EQ(t->shape, shape) << name;
    parameters += forge::numel(shape);
  };
  const Dim d = 896;
  const Dim kv = 128;
  const Dim ffn = 4864;
  expect_tensor("model.embed_tokens.weight", {151936, d});
  expect_tensor("model.norm.weight", {d});
  for (int i = 0; i < 24; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    expect_tensor(p + "self_attn.q_proj.weight", {d, d});
    expect_tensor(p + "self_attn.q_proj.bias", {d});
    expect_tensor(p + "self_attn.k_proj.weight", {kv, d});
    expect_tensor(p + "self_attn.k_proj.bias", {kv});
    expect_tensor(p + "self_attn.v_proj.weight", {kv, d});
    expect_tensor(p + "self_attn.v_proj.bias", {kv});
    expect_tensor(p + "self_attn.o_proj.weight", {d, d});
    expect_tensor(p + "mlp.gate_proj.weight", {ffn, d});
    expect_tensor(p + "mlp.up_proj.weight", {ffn, d});
    expect_tensor(p + "mlp.down_proj.weight", {d, ffn});
    expect_tensor(p + "input_layernorm.weight", {d});
    expect_tensor(p + "post_attention_layernorm.weight", {d});
  }
  EXPECT_EQ(parameters, config.parameter_count);

  // Printed by lab/safetensors_reference.py (safetensors + torch + numpy).
  const Expected expected[] = {
      // EXPECTED
  };
  for (const Expected& e : expected) {
    const TensorInfo* t = file.find(e.name);
    ASSERT_NE(t, nullptr) << e.name;
    ASSERT_EQ(t->shape, e.shape) << e.name;
    std::vector<float> out(static_cast<std::size_t>(forge::numel(e.shape)));
    convert_to_f32(t->dtype, t->data, out);
    EXPECT_EQ(fnv1a64(out), e.linear) << e.name;
    if (e.shape.size() == 2) {
      transpose_to_f32(t->dtype, t->data, e.shape[0], e.shape[1], 0, e.shape[0],
                       out);
      EXPECT_EQ(fnv1a64(out), e.transposed) << e.name;
    }
  }
}

}  // namespace
