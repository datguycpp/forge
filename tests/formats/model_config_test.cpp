#include <gtest/gtest.h>

#include <cstdio>
#include <forge/formats/model_config.hpp>
#include <map>
#include <string>
#include <vector>

#include "mutate.hpp"

namespace {

using forge::formats::GenerationConfig;
using forge::formats::ModelConfig;
using forge::formats::parse_generation_config;
using forge::formats::parse_model_config;
using forge::formats::ParseError;

// The keys and values of Qwen2.5-0.5B-Instruct's config.json.
const std::map<std::string, std::string> kQwen = {
    {"architectures", "[\"Qwen2ForCausalLM\"]"},
    {"attention_dropout", "0.0"},
    {"bos_token_id", "151643"},
    {"eos_token_id", "151645"},
    {"hidden_act", "\"silu\""},
    {"hidden_size", "896"},
    {"initializer_range", "0.02"},
    {"intermediate_size", "4864"},
    {"max_position_embeddings", "32768"},
    {"max_window_layers", "21"},
    {"model_type", "\"qwen2\""},
    {"num_attention_heads", "14"},
    {"num_hidden_layers", "24"},
    {"num_key_value_heads", "2"},
    {"rms_norm_eps", "1e-06"},
    {"rope_theta", "1000000.0"},
    {"sliding_window", "32768"},
    {"tie_word_embeddings", "true"},
    {"torch_dtype", "\"bfloat16\""},
    {"transformers_version", "\"4.43.1\""},
    {"use_cache", "true"},
    {"use_sliding_window", "false"},
    {"vocab_size", "151936"}};

// kQwen with keys replaced or added; an empty value removes the key.
std::string config(const std::map<std::string, std::string>& changes = {}) {
  auto keys = kQwen;
  for (const auto& [k, v] : changes) keys[k] = v;
  std::string out = "{";
  for (const auto& [k, v] : keys) {
    if (v.empty()) continue;
    out += (out.size() > 1 ? ",\"" : "\"") + k + "\":" + v;
  }
  return out + "}";
}

TEST(ModelConfig, ReadsQwen) {
  const ModelConfig c = parse_model_config(config());
  EXPECT_EQ(c.vocab_size, 151936);
  EXPECT_EQ(c.hidden_size, 896);
  EXPECT_EQ(c.num_hidden_layers, 24);
  EXPECT_EQ(c.num_attention_heads, 14);
  EXPECT_EQ(c.num_key_value_heads, 2);
  EXPECT_EQ(c.head_dim, 64);
  EXPECT_EQ(c.intermediate_size, 4864);
  EXPECT_EQ(c.max_position_embeddings, 32768);
  EXPECT_EQ(c.rms_norm_eps, 1e-6f);
  EXPECT_EQ(c.rope_theta, 1e6);
  EXPECT_TRUE(c.tie_word_embeddings);
  EXPECT_EQ(c.parameter_count, 494032768);  // the published count
  EXPECT_EQ(c.bos_token_id, 151643);
  EXPECT_EQ(c.eos_token_ids, std::vector<std::int64_t>({151645}));
  EXPECT_TRUE(c.ignored_keys.empty());
}

TEST(ModelConfig, AcceptsOtherSpellings) {
  const ModelConfig c = parse_model_config(config(
      {{"torch_dtype", ""},
       {"dtype", "\"bfloat16\""},
       {"rope_theta", ""},
       {"rope_parameters", "{\"rope_theta\":10000,\"rope_type\":\"default\"}"},
       {"layer_types", "[\"full_attention\",\"full_attention\"]"},
       {"num_hidden_layers", "2"},
       {"head_dim", "64"},
       {"qkv_bias", "true"},
       {"mlp_bias", "false"},
       {"rope_scaling", "null"},
       {"attention_bias", "null"},
       {"eos_token_id", "[1,2]"},
       {"tie_word_embeddings", "false"}}));
  EXPECT_EQ(c.rope_theta, 1e4);
  EXPECT_EQ(c.eos_token_ids, std::vector<std::int64_t>({1, 2}));
  EXPECT_FALSE(c.tie_word_embeddings);
  EXPECT_TRUE(c.ignored_keys.empty());
}

TEST(ModelConfig, AcceptsWhatCannotChangeTheResult) {
  const ModelConfig c =
      parse_model_config(config({{"is_causal", "true"},
                                 {"is_encoder_decoder", "false"},
                                 {"per_layer_config", "null"},
                                 {"transformers_weights", "null"},
                                 {"output_attentions", "false"},
                                 {"output_hidden_states", "true"},
                                 {"return_dict", "true"},
                                 {"chunk_size_feed_forward", "0"},
                                 {"attn_implementation", "\"sdpa\""},
                                 {"id2label", "{}"},
                                 {"name_or_path", "\"x\""}}));
  EXPECT_TRUE(c.ignored_keys.empty());
}

TEST(ModelConfig, ListsUnrecognisedKeys) {
  const ModelConfig c = parse_model_config(
      config({{"zzz_new", "{\"a\":1}"}, {"attention_o_bias", "true"}}));
  EXPECT_EQ(c.ignored_keys,
            std::vector<std::string>({"attention_o_bias", "zzz_new"}));
}

struct Bad {
  std::map<std::string, std::string> changes;
  const char* message;  // every error names the key
};

TEST(ModelConfig, RejectsAndNamesTheKey) {
  std::vector<Bad> cases = {
      {{{"architectures", "[\"LlamaForCausalLM\"]"}},
       "architectures = [\"LlamaForCausalLM\"]"},
      {{{"architectures", "\"Qwen2ForCausalLM\""}}, "architectures"},
      {{{"architectures", "[]"}}, "architectures"},
      {{{"model_type", "\"llama\""}}, "model_type = \"llama\""},
      {{{"hidden_act", "\"gelu\""}}, "hidden_act = \"gelu\""},
      {{{"hidden_size", "0"}}, "hidden_size = 0"},
      {{{"hidden_size", "-896"}}, "hidden_size = -896"},
      {{{"hidden_size", "896.0"}}, "hidden_size = 896"},
      {{{"hidden_size", "\"896\""}}, "hidden_size = \"896\""},
      {{{"hidden_size", "897"}}, "not divisible"},
      {{{"hidden_size", "65537"}}, "hidden_size"},
      {{{"num_attention_heads", "0"}}, "num_attention_heads = 0"},
      {{{"num_key_value_heads", "0"}}, "num_key_value_heads = 0"},
      {{{"num_key_value_heads", "3"}}, "does not divide"},
      {{{"num_key_value_heads", "28"}}, "does not divide"},
      {{{"num_attention_heads", "896"}}, "odd"},
      {{{"head_dim", "128"}}, "head_dim = 128"},
      {{{"num_hidden_layers", "1025"}}, "num_hidden_layers"},
      {{{"vocab_size", "9223372036854775807"}}, "vocab_size"},
      {{{"vocab_size", "1e400"}}, "vocab_size = a number out of range"},
      {{{"intermediate_size", "0"}}, "intermediate_size"},
      {{{"hidden_size", "65536"},
        {"num_attention_heads", "1024"},
        {"num_hidden_layers", "1024"},
        {"intermediate_size", "1048576"}},
       "beyond the supported size"},
      {{{"max_position_embeddings", "0"}}, "max_position_embeddings"},
      {{{"rms_norm_eps", "0"}}, "rms_norm_eps = 0"},
      {{{"rms_norm_eps", "-1e-6"}}, "rms_norm_eps"},
      {{{"rms_norm_eps", "1e-60"}}, "rms_norm_eps"},
      {{{"rms_norm_eps", "1e400"}}, "rms_norm_eps"},
      {{{"rope_theta", "0"}}, "rope_theta = 0"},
      {{{"rope_theta", "true"}}, "rope_theta = true"},
      {{{"tie_word_embeddings", "1"}}, "tie_word_embeddings = 1"},
      {{{"use_sliding_window", "true"}}, "use_sliding_window = true"},
      {{{"rope_scaling", "{\"type\":\"linear\",\"factor\":2}"}},
       "rope_scaling."},
      {{{"rope_scaling", "{\"rope_type\":\"yarn\"}"}},
       "rope_scaling.rope_type = \"yarn\""},
      {{{"rope_scaling", "{\"factor\":2}"}}, "rope_scaling.factor = 2"},
      {{{"rope_scaling", "1"}}, "rope_scaling = 1"},
      {{{"rope_parameters", "{\"rope_theta\":10000}"}}, "conflicting"},
      {{{"rope_parameters",
         "{\"full_attention\":{\"rope_type\":\"default\"}}"}},
       "rope_parameters.full_attention"},
      {{{"layer_types", "[\"full_attention\"]"}}, "layer_types"},
      {{{"num_hidden_layers", "1"}, {"layer_types", "[\"sliding_attention\"]"}},
       "layer_types = [\"sliding_attention\"]"},
      {{{"attention_bias", "true"}}, "attention_bias = true"},
      {{{"attention_bias", "false"}}, "attention_bias = false"},
      {{{"qkv_bias", "false"}}, "qkv_bias = false"},
      {{{"mlp_bias", "true"}}, "mlp_bias = true"},
      {{{"quantization_config", "{}"}}, "quantization_config"},
      {{{"bos_token_id", "151936"}}, "bos_token_id = 151936"},
      {{{"eos_token_id", "-1"}}, "eos_token_id = -1"},
      {{{"eos_token_id", "151936"}}, "eos_token_id = 151936"},
      {{{"eos_token_id", "[151645,151936]"}}, "eos_token_id = 151936"},
      {{{"is_causal", "false"}}, "is_causal = false"},
      {{{"is_causal", "null"}}, "is_causal = null"},
      {{{"is_causal", "0"}}, "is_causal = 0"},
      {{{"is_encoder_decoder", "true"}}, "is_encoder_decoder = true"},
      {{{"per_layer_config", "{\"0\":{\"rms_norm_eps\":1}}"}},
       "per_layer_config"},
      {{{"transformers_weights", "\"other.safetensors\""}},
       "transformers_weights = \"other.safetensors\""},
      {{{"text_config", "{}"}}, "text_config"},
      {{{"decoder", "{}"}}, "decoder"},
      {{{"generator", "{}"}}, "generator"},
      {{{"rope_scaling", "{\"rope_type\":\"default\"}"},
        {"rope_parameters", "{\"rope_theta\":1000000.0}"}},
       "together with rope_parameters"},
      {{{"eos_token_id", "[]"}}, "eos_token_id = []"},
      {{{"eos_token_id", "[1,[2]]"}}, "eos_token_id"},
  };
  for (const char* key :
       {"architectures", "model_type", "hidden_act", "vocab_size",
        "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "intermediate_size", "max_position_embeddings",
        "rms_norm_eps", "rope_theta", "tie_word_embeddings"}) {
    cases.push_back({{{key, ""}}, key});
  }
  for (const Bad& c : cases) {
    const std::string text = config(c.changes);
    try {
      parse_model_config(text);
      ADD_FAILURE() << "accepted: " << text;
    } catch (const ParseError& e) {
      EXPECT_NE(std::string(e.what()).find(c.message), std::string::npos)
          << e.what() << " does not contain " << c.message;
    }
  }
  EXPECT_THROW(parse_model_config("[]"), ParseError);
  EXPECT_THROW(parse_model_config(""), ParseError);
}

const char* const kGeneration =
    "{\"bos_token_id\":151643,\"pad_token_id\":151643,\"do_sample\":true,"
    "\"eos_token_id\":[151645,151643],\"repetition_penalty\":1.1,"
    "\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,"
    "\"transformers_version\":\"4.37.0\"}";

TEST(GenerationConfig, ReadsQwen) {
  const GenerationConfig g = parse_generation_config(kGeneration);
  EXPECT_EQ(g.bos_token_id, 151643);
  EXPECT_EQ(g.pad_token_id, 151643);
  EXPECT_EQ(g.eos_token_ids, std::vector<std::int64_t>({151645, 151643}));
  EXPECT_EQ(g.do_sample, true);
  EXPECT_EQ(g.repetition_penalty, 1.1);
  EXPECT_EQ(g.temperature, 0.7);
  EXPECT_EQ(g.top_p, 0.8);
  EXPECT_EQ(g.top_k, 20);
  EXPECT_TRUE(g.ignored_keys.empty());
}

TEST(GenerationConfig, EverythingIsOptional) {
  const GenerationConfig g = parse_generation_config(
      "{\"eos_token_id\":2,\"top_k\":null,\"min_p\":0.1}");
  EXPECT_EQ(g.eos_token_ids, std::vector<std::int64_t>({2}));
  EXPECT_FALSE(g.top_k || g.top_p || g.temperature || g.do_sample);
  EXPECT_FALSE(g.bos_token_id || g.pad_token_id || g.repetition_penalty);
  EXPECT_EQ(g.ignored_keys, std::vector<std::string>({"min_p"}));
  EXPECT_TRUE(parse_generation_config("{}").eos_token_ids.empty());
  EXPECT_TRUE(parse_generation_config(
                  "{\"_from_model_config\":true,\"output_attentions\":false,"
                  "\"output_hidden_states\":false,\"use_cache\":true}")
                  .ignored_keys.empty());
}

TEST(GenerationConfig, RangeChecks) {
  const std::pair<const char*, const char*> bad[] = {
      {"temperature", "-0.1"},
      {"temperature", "101"},
      {"temperature", "\"1\""},
      {"temperature", "1e400"},
      {"top_p", "0"},
      {"top_p", "1.5"},
      {"top_k", "-1"},
      {"top_k", "1.5"},
      {"top_k", "2147483648"},
      {"repetition_penalty", "0"},
      {"repetition_penalty", "101"},
      {"do_sample", "1"},
      {"eos_token_id", "-1"},
      {"eos_token_id", "[]"},
      {"eos_token_id", "[2147483648]"},
      {"bos_token_id", "[1]"},
      {"pad_token_id", "-1"}};
  for (const auto& [key, value] : bad) {
    const std::string text = std::string("{\"") + key + "\":" + value + "}";
    try {
      parse_generation_config(text);
      ADD_FAILURE() << "accepted: " << text;
    } catch (const ParseError& e) {
      EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
    }
  }
  EXPECT_EQ(parse_generation_config("{\"temperature\":0}").temperature, 0.0);
  EXPECT_EQ(parse_generation_config("{\"top_p\":1}").top_p, 1.0);
}

TEST(GenerationConfig, FloatRangeChecks) {
  const std::pair<const char*, const char*> bad[] = {
      {"temperature", "1e-60"},
      {"temperature", "1e-46"},
      {"top_p", "1e-60"},
      {"top_p", "1e-46"},
      {"repetition_penalty", "1e-60"},
      {"repetition_penalty", "1e-46"}};
  for (const auto& [key, value] : bad) {
    const std::string text = std::string("{\"") + key + "\":" + value + "}";
    try {
      parse_generation_config(text);
      ADD_FAILURE() << "accepted: " << text;
    } catch (const ParseError& e) {
      EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
    }
  }

  const GenerationConfig t0 = parse_generation_config("{\"temperature\":0}");
  ASSERT_TRUE(t0.temperature.has_value());
  EXPECT_EQ(*t0.temperature, 0.0);
  EXPECT_EQ(static_cast<float>(*t0.temperature), 0.0f);

  const GenerationConfig t_min =
      parse_generation_config("{\"temperature\":1e-45}");
  ASSERT_TRUE(t_min.temperature.has_value());
  EXPECT_GT(static_cast<float>(*t_min.temperature), 0.0f);
  EXPECT_EQ(parse_generation_config("{\"temperature\":100}").temperature,
            100.0);

  const GenerationConfig p_min = parse_generation_config("{\"top_p\":1e-45}");
  ASSERT_TRUE(p_min.top_p.has_value());
  EXPECT_GT(static_cast<float>(*p_min.top_p), 0.0f);
  const GenerationConfig p_hi =
      parse_generation_config("{\"top_p\":0.999999999999}");
  ASSERT_TRUE(p_hi.top_p.has_value());
  EXPECT_EQ(static_cast<float>(*p_hi.top_p), 1.0f);
  EXPECT_EQ(parse_generation_config("{\"top_p\":1}").top_p, 1.0);

  const GenerationConfig r_min =
      parse_generation_config("{\"repetition_penalty\":1e-45}");
  ASSERT_TRUE(r_min.repetition_penalty.has_value());
  EXPECT_GT(static_cast<float>(*r_min.repetition_penalty), 0.0f);
  EXPECT_EQ(parse_generation_config("{\"repetition_penalty\":100}")
                .repetition_penalty,
            100.0);
}

TEST(ModelConfigFuzz, MutationsParseOrThrowParseError) {
  const std::vector<std::string> seeds = {
      config(), kGeneration,
      config({{"rope_scaling", "{\"type\":\"default\"}"},
              {"layer_types", "[\"full_attention\"]"},
              {"num_hidden_layers", "1"}})};
  std::mt19937_64 rng(0xC0F1);
  const std::uint64_t iterations = forge::testing::fuzz_iterations(15000);
  std::uint64_t accepted = 0;
  for (std::uint64_t i = 0; i < iterations; ++i) {
    const std::string input = forge::testing::mutate(seeds, rng);
    try {
      const ModelConfig c = parse_model_config(input);
      ++accepted;
      // What the decoder relies on holds for every accepted config.
      ASSERT_EQ(c.head_dim * c.num_attention_heads, c.hidden_size) << input;
      ASSERT_EQ(c.num_attention_heads % c.num_key_value_heads, 0) << input;
      ASSERT_EQ(c.head_dim % 2, 0) << input;
      ASSERT_GT(c.parameter_count, 0) << input;
      ASSERT_GT(c.rms_norm_eps, 0.0f) << input;
    } catch (const ParseError&) {
    }
    try {
      parse_generation_config(input);
    } catch (const ParseError&) {
    }
  }
  std::printf("config fuzz: %llu iterations, %llu accepted\n",
              static_cast<unsigned long long>(iterations),
              static_cast<unsigned long long>(accepted));
}

}  // namespace
