// Opt-in test against Qwen2.5-0.5B-Instruct. FORGE_MODEL_DIR unset: skipped.
// Set but wrong or incomplete: failed.

#include <gtest/gtest.h>

#include <cstdint>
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

  // The parser's largest real input: the vocabulary is one object.
  const JsonValue tokenizer =
      parse_json(read_text_file(dir / "tokenizer.json", 64u << 20));
  ASSERT_NE(tokenizer.find("model"), nullptr);
  const JsonValue* vocab = tokenizer.find("model")->find("vocab");
  ASSERT_NE(vocab, nullptr);
  EXPECT_EQ(vocab->as_object().size(), 151643u);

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
      {"model.norm.weight", {896}, 13820290037487009465ULL, 0ULL},
      {"model.layers.0.self_attn.q_proj.bias",
       {896},
       7592296710189745406ULL,
       0ULL},
      {"model.layers.0.self_attn.k_proj.weight",
       {128, 896},
       6162033104127958575ULL,
       7089722384587429603ULL},
      {"model.layers.11.self_attn.o_proj.weight",
       {896, 896},
       3534089382009850814ULL,
       9744935282094975922ULL},
      {"model.layers.23.mlp.down_proj.weight",
       {896, 4864},
       7581885030389089509ULL,
       424333843383432257ULL},
      {"model.layers.23.mlp.gate_proj.weight",
       {4864, 896},
       1434239999571882953ULL,
       18189487567694241025ULL},
  };
  for (const Expected& e : expected) {
    const TensorInfo* t = file.find(e.name);
    ASSERT_NE(t, nullptr) << e.name;
    ASSERT_EQ(t->shape, e.shape) << e.name;
    std::vector<std::byte> raw(t->byte_size());
    file.read(*t, 0, raw);
    std::vector<float> out(static_cast<std::size_t>(forge::numel(e.shape)));
    convert_to_f32(t->dtype, raw, out);
    EXPECT_EQ(fnv1a64(out), e.linear) << e.name;
    if (e.shape.size() == 2) {
      transpose_to_f32(t->dtype, raw, e.shape[0], e.shape[1], 0, e.shape[0],
                       out);
      EXPECT_EQ(fnv1a64(out), e.transposed) << e.name;
    }
  }
}

}  // namespace
