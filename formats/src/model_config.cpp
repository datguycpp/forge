#include <algorithm>
#include <cstdio>
#include <forge/formats/model_config.hpp>
#include <forge/formats/printable.hpp>
#include <limits>

namespace forge::formats {
namespace {

using Kind = JsonValue::Kind;

constexpr std::size_t kMaxConfigBytes = 1u << 20;
constexpr std::int64_t kMaxTokenId = std::numeric_limits<std::int32_t>::max();

// Size bounds. Together they keep the parameter count below 2^50, so its
// arithmetic cannot overflow int64.
constexpr std::int64_t kMaxVocab = 1 << 24;
constexpr std::int64_t kMaxHidden = 1 << 16;
constexpr std::int64_t kMaxLayers = 1 << 10;
constexpr std::int64_t kMaxHeads = 1 << 10;
constexpr std::int64_t kMaxIntermediate = 1 << 20;
constexpr std::int64_t kMaxPositions = 1 << 24;
constexpr std::int64_t kMaxParameters = std::int64_t{1} << 40;

// A short rendering of a value for error messages.
std::string show(const JsonValue& v) {
  switch (v.kind()) {
    case Kind::Null:
      return "null";
    case Kind::Bool:
      return v.as_bool() ? "true" : "false";
    case Kind::Number:
      try {
        return std::to_string(v.as_int());
      } catch (const ParseError&) {
      }
      try {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.9g", v.as_double());
        return buf;
      } catch (const ParseError&) {
        return "a number out of range";
      }
    case Kind::String:
      return "\"" + printable(v.as_string()) + "\"";
    case Kind::Array: {
      const auto& a = v.as_array();
      std::string out = "[";
      for (std::size_t i = 0; i < a.size() && i < 4; ++i) {
        // Not recursive: nesting is only summarised.
        if (i != 0) out += ", ";
        out += a[i].kind() == Kind::Array || a[i].kind() == Kind::Object
                   ? "..."
                   : show(a[i]);
      }
      return out + (a.size() > 4 ? ", ...]" : "]");
    }
    case Kind::Object:
      return "an object";
  }
  return "?";
}

class Reader {
 public:
  Reader(const char* file, const JsonValue& root) : file_(file), root_(root) {
    if (root.kind() != Kind::Object) {
      throw ParseError(std::string(file) + ": not a JSON object");
    }
  }

  [[noreturn]] void reject(std::string_view key, const JsonValue& v,
                           const std::string& why) const {
    // A key can hold a name from the file (rope_scaling.<name>).
    throw ParseError(std::string(file_) + ": " + printable(key) + " = " +
                     show(v) + ": " + why);
  }

  // nullptr when the key is absent or null.
  const JsonValue* optional(std::string_view key) const {
    const JsonValue* v = root_.find(key);
    return v == nullptr || v->kind() == Kind::Null ? nullptr : v;
  }

  const JsonValue& required(std::string_view key) const {
    const JsonValue* v = optional(key);
    if (v == nullptr) {
      throw ParseError(std::string(file_) + ": required key '" +
                       std::string(key) + "' is missing");
    }
    return *v;
  }

  std::int64_t integer(std::string_view key, const JsonValue& v,
                       std::int64_t low, std::int64_t high) const {
    std::int64_t n = 0;
    try {
      n = v.as_int();
    } catch (const ParseError&) {
      reject(key, v, "expected an integer");
    }
    if (n < low || n > high) {
      reject(key, v,
             "expected a value from " + std::to_string(low) + " to " +
                 std::to_string(high));
    }
    return n;
  }

  std::int64_t required_integer(std::string_view key, std::int64_t high) const {
    return integer(key, required(key), 1, high);
  }

  // A finite number in [low, high], or (low, high] when low_is_open.
  double real(std::string_view key, const JsonValue& v, double low, double high,
              bool low_is_open) const {
    double d = 0;
    try {
      d = v.as_double();
    } catch (const ParseError&) {
      reject(key, v, "expected a finite number");
    }
    if (!(low_is_open ? d > low : d >= low) || !(d <= high)) {
      reject(key, v, "out of range");
    }
    return d;
  }

  bool boolean(std::string_view key, const JsonValue& v) const {
    if (v.kind() != Kind::Bool) reject(key, v, "expected true or false");
    return v.as_bool();
  }

  std::vector<std::int64_t> token_ids(std::string_view key, const JsonValue& v,
                                      std::int64_t high) const {
    if (v.kind() != Kind::Array) return {integer(key, v, 0, high)};
    if (v.as_array().empty()) reject(key, v, "empty list");
    std::vector<std::int64_t> ids;
    for (const JsonValue& id : v.as_array()) {
      ids.push_back(integer(key, id, 0, high));
    }
    return ids;
  }

  std::vector<std::string> keys_not_in(
      std::initializer_list<std::string_view> known) const {
    std::vector<std::string> out;
    for (const auto& member : root_.as_object()) {
      if (std::find(known.begin(), known.end(), member.first) == known.end()) {
        out.push_back(member.first);
      }
    }
    return out;
  }

 private:
  const char* file_;
  const JsonValue& root_;
};

// rope_scaling / rope_parameters: only the unscaled rotary embedding is
// implemented. Returns the theta written inside, if any.
std::optional<double> read_rope(const Reader& r, const char* key) {
  const JsonValue* v = r.optional(key);
  if (v == nullptr) return std::nullopt;
  if (v->kind() != Kind::Object) r.reject(key, *v, "expected an object");
  std::optional<double> theta;
  for (const auto& [name, value] : v->as_object()) {
    const std::string path = std::string(key) + "." + name;
    if (name == "rope_type" || name == "type") {
      if (value.kind() != Kind::String || value.as_string() != "default") {
        r.reject(path, value, "only the default rotary embedding is supported");
      }
    } else if (name == "rope_theta") {
      theta = r.real(path, value, 0, 1e12, true);
    } else {
      r.reject(path, value, "unsupported rotary embedding setting");
    }
  }
  return theta;
}

}  // namespace

ModelConfig parse_model_config(std::string_view json) {
  const JsonValue root = parse_json(json, {.max_bytes = kMaxConfigBytes});
  const Reader r("config.json", root);
  ModelConfig c;

  const JsonValue& arch = r.required("architectures");
  if (arch.kind() != Kind::Array || arch.as_array().size() != 1 ||
      arch.as_array()[0].kind() != Kind::String ||
      arch.as_array()[0].as_string() != "Qwen2ForCausalLM") {
    r.reject("architectures", arch, "only Qwen2ForCausalLM is supported");
  }
  const JsonValue& type = r.required("model_type");
  if (type.kind() != Kind::String || type.as_string() != "qwen2") {
    r.reject("model_type", type, "only qwen2 is supported");
  }
  const JsonValue& act = r.required("hidden_act");
  if (act.kind() != Kind::String || act.as_string() != "silu") {
    r.reject("hidden_act", act, "only silu is supported");
  }

  c.vocab_size = r.required_integer("vocab_size", kMaxVocab);
  c.hidden_size = r.required_integer("hidden_size", kMaxHidden);
  c.num_hidden_layers = r.required_integer("num_hidden_layers", kMaxLayers);
  c.num_attention_heads = r.required_integer("num_attention_heads", kMaxHeads);
  c.num_key_value_heads = r.required_integer("num_key_value_heads", kMaxHeads);
  c.intermediate_size =
      r.required_integer("intermediate_size", kMaxIntermediate);
  c.max_position_embeddings =
      r.required_integer("max_position_embeddings", kMaxPositions);

  if (c.hidden_size % c.num_attention_heads != 0) {
    r.reject("hidden_size", r.required("hidden_size"),
             "not divisible by num_attention_heads");
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0) {
    r.reject("num_key_value_heads", r.required("num_key_value_heads"),
             "does not divide num_attention_heads");
  }
  c.head_dim = c.hidden_size / c.num_attention_heads;
  if (const JsonValue* v = r.optional("head_dim")) {
    if (r.integer("head_dim", *v, 1, kMaxHidden) != c.head_dim) {
      r.reject("head_dim", *v,
               "only hidden_size / num_attention_heads is supported");
    }
  }
  if (c.head_dim % 2 != 0) {
    throw ParseError("config.json: head dimension " +
                     std::to_string(c.head_dim) +
                     " is odd; rotary embedding needs pairs");
  }

  const JsonValue& eps = r.required("rms_norm_eps");
  c.rms_norm_eps = static_cast<float>(r.real("rms_norm_eps", eps, 0, 1, true));
  if (!(c.rms_norm_eps > 0)) r.reject("rms_norm_eps", eps, "zero as a float");

  // transformers replaces rope_parameters with a non-empty rope_scaling, so
  // with both present, what is written in rope_parameters is not what runs.
  if (const JsonValue* v = r.optional("rope_scaling")) {
    if (r.optional("rope_parameters") != nullptr) {
      r.reject("rope_scaling", *v, "given together with rope_parameters");
    }
  }
  const std::optional<double> scaling_theta = read_rope(r, "rope_scaling");
  const std::optional<double> parameters_theta =
      read_rope(r, "rope_parameters");
  std::optional<double> theta;
  if (const JsonValue* v = r.optional("rope_theta")) {
    theta = r.real("rope_theta", *v, 0, 1e12, true);
  }
  for (const std::optional<double>& other : {parameters_theta, scaling_theta}) {
    if (!other) continue;
    if (theta && *theta != *other) {
      throw ParseError("config.json: conflicting values of rope_theta");
    }
    theta = other;
  }
  if (!theta) {
    throw ParseError("config.json: required key 'rope_theta' is missing");
  }
  c.rope_theta = *theta;

  c.tie_word_embeddings =
      r.boolean("tie_word_embeddings", r.required("tie_word_embeddings"));

  if (const JsonValue* v = r.optional("use_sliding_window")) {
    if (r.boolean("use_sliding_window", *v)) {
      r.reject("use_sliding_window", *v, "sliding window is not supported");
    }
  }
  if (const JsonValue* v = r.optional("layer_types")) {
    if (v->kind() != Kind::Array ||
        v->as_array().size() != static_cast<std::size_t>(c.num_hidden_layers)) {
      r.reject("layer_types", *v, "expected one entry per layer");
    }
    for (const JsonValue& layer : v->as_array()) {
      if (layer.kind() != Kind::String ||
          layer.as_string() != "full_attention") {
        r.reject("layer_types", *v, "only full_attention is supported");
      }
    }
  }
  if (const JsonValue* v = r.optional("attention_bias")) {
    r.reject("attention_bias", *v,
             "FORGE implements q/k/v biases without an o bias, which this "
             "key would override");
  }
  if (const JsonValue* v = r.optional("qkv_bias")) {
    if (!r.boolean("qkv_bias", *v)) {
      r.reject("qkv_bias", *v, "q/k/v without bias is not supported");
    }
  }
  if (const JsonValue* v = r.optional("mlp_bias")) {
    if (r.boolean("mlp_bias", *v)) {
      r.reject("mlp_bias", *v, "MLP biases are not supported");
    }
  }
  if (const JsonValue* v = r.optional("quantization_config")) {
    r.reject("quantization_config", *v, "quantized weights are not supported");
  }
  // find, not optional: transformers reads an explicit null as false here and
  // switches to a bidirectional mask.
  if (const JsonValue* v = root.find("is_causal")) {
    if (v->kind() != Kind::Bool || !v->as_bool()) {
      r.reject("is_causal", *v, "only causal attention is supported");
    }
  }
  if (const JsonValue* v = r.optional("is_encoder_decoder")) {
    if (r.boolean("is_encoder_decoder", *v)) {
      r.reject("is_encoder_decoder", *v, "only a decoder is supported");
    }
  }
  if (const JsonValue* v = r.optional("per_layer_config")) {
    r.reject("per_layer_config", *v, "per-layer overrides are not supported");
  }
  if (const JsonValue* v = r.optional("transformers_weights")) {
    r.reject("transformers_weights", *v,
             "only model.safetensors is supported as the weights file");
  }
  // Nested text configs that generate() would use in place of this one.
  for (const char* key : {"decoder", "generator", "text_config"}) {
    if (const JsonValue* v = r.optional(key)) {
      r.reject(key, *v, "nested model configs are not supported");
    }
  }

  if (const JsonValue* v = r.optional("bos_token_id")) {
    c.bos_token_id = r.integer("bos_token_id", *v, 0, c.vocab_size - 1);
  }
  if (const JsonValue* v = r.optional("eos_token_id")) {
    c.eos_token_ids = r.token_ids("eos_token_id", *v, c.vocab_size - 1);
  }

  const std::int64_t d = c.hidden_size;
  const std::int64_t kv = c.num_key_value_heads * c.head_dim;
  const std::int64_t per_layer = (d * d + d)          // q and its bias
                                 + 2 * (d * kv + kv)  // k, v and biases
                                 + d * d              // o
                                 + 3 * d * c.intermediate_size  // MLP
                                 + 2 * d;                       // two norms
  c.parameter_count = c.vocab_size * d * (c.tie_word_embeddings ? 1 : 2) +
                      c.num_hidden_layers * per_layer + d;
  if (c.parameter_count > kMaxParameters) {
    throw ParseError("config.json: " + std::to_string(c.parameter_count) +
                     " parameters is beyond the supported size");
  }

  // Known keys: the ones read above, then those that cannot change the
  // result of inference.
  c.ignored_keys = r.keys_not_in(
      {"architectures", "model_type", "hidden_act", "vocab_size", "hidden_size",
       "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
       "head_dim", "intermediate_size", "max_position_embeddings",
       "rms_norm_eps", "rope_theta", "rope_scaling", "rope_parameters",
       "tie_word_embeddings", "use_sliding_window", "layer_types",
       "attention_bias", "qkv_bias", "mlp_bias", "quantization_config",
       "bos_token_id", "eos_token_id", "is_causal", "is_encoder_decoder",
       "per_layer_config", "transformers_weights", "decoder", "generator",
       "text_config",
       // Harmless; ADR 0011 gives the reason for each.
       "pad_token_id", "sliding_window", "max_window_layers",
       "attention_dropout", "initializer_range", "use_cache", "torch_dtype",
       "dtype", "transformers_version", "name_or_path", "_name_or_path",
       "_commit_hash", "output_attentions", "output_hidden_states",
       "return_dict", "tie_last_hidden_states", "chunk_size_feed_forward",
       "attn_implementation", "_attn_implementation", "experts_implementation",
       "_experts_implementation", "id2label", "label2id", "num_labels",
       "problem_type", "mlp_layer_types", "partial_rotary_factor",
       "fusion_config", "distributed_config", "gradient_checkpointing"});
  return c;
}

GenerationConfig parse_generation_config(std::string_view json) {
  const JsonValue root = parse_json(json, {.max_bytes = kMaxConfigBytes});
  const Reader r("generation_config.json", root);
  GenerationConfig g;
  if (const JsonValue* v = r.optional("bos_token_id")) {
    g.bos_token_id = r.integer("bos_token_id", *v, 0, kMaxTokenId);
  }
  if (const JsonValue* v = r.optional("pad_token_id")) {
    g.pad_token_id = r.integer("pad_token_id", *v, 0, kMaxTokenId);
  }
  if (const JsonValue* v = r.optional("eos_token_id")) {
    g.eos_token_ids = r.token_ids("eos_token_id", *v, kMaxTokenId);
  }
  if (const JsonValue* v = r.optional("temperature")) {
    const double d = r.real("temperature", *v, 0, 100, false);
    // Used as a float, where a tiny value would turn into greedy sampling.
    if (d > 0 && static_cast<float>(d) == 0) {
      r.reject("temperature", *v, "zero as a float");
    }
    g.temperature = d;
  }
  if (const JsonValue* v = r.optional("top_p")) {
    const double d = r.real("top_p", *v, 0, 1, true);
    if (static_cast<float>(d) == 0) r.reject("top_p", *v, "zero as a float");
    g.top_p = d;
  }
  if (const JsonValue* v = r.optional("top_k")) {
    g.top_k = r.integer("top_k", *v, 0, kMaxTokenId);
  }
  if (const JsonValue* v = r.optional("repetition_penalty")) {
    const double d = r.real("repetition_penalty", *v, 0, 100, true);
    if (static_cast<float>(d) == 0) {
      r.reject("repetition_penalty", *v, "zero as a float");
    }
    g.repetition_penalty = d;
  }
  if (const JsonValue* v = r.optional("do_sample")) {
    g.do_sample = r.boolean("do_sample", *v);
  }
  g.ignored_keys = r.keys_not_in(
      {"bos_token_id", "pad_token_id", "eos_token_id", "temperature", "top_p",
       "top_k", "repetition_penalty", "do_sample", "transformers_version",
       // Harmless: bookkeeping and what the Python API returns.
       "_from_model_config", "output_attentions", "output_hidden_states",
       "use_cache"});
  return g;
}

ModelConfig load_model_config(const std::filesystem::path& config_json) {
  return parse_model_config(read_text_file(config_json, kMaxConfigBytes));
}

GenerationConfig load_generation_config(
    const std::filesystem::path& generation_config_json) {
  return parse_generation_config(
      read_text_file(generation_config_json, kMaxConfigBytes));
}

}  // namespace forge::formats
