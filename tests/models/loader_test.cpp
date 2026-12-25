// F-19: load_model on the tiny models of tests/data/tiny_model/ (written by
// tools/make_tiny_model.py): the loaded model reproduces the committed F64
// hidden states, logits and greedy continuation, and a directory that is not
// exactly a model is refused.

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <forge/formats/json.hpp>
#include <forge/formats/safetensors.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/loader.hpp>
#include <forge/models/weight_type.hpp>
#include <forge/ops.hpp>
#include <forge/quant.hpp>
#include <fstream>
#include <functional>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader_reference.hpp"

namespace {

std::atomic<long> g_alloc_calls{0};
std::atomic<std::size_t> g_alloc_bytes{0};

void* counted_alloc(std::size_t n, std::size_t align) {
  g_alloc_calls.fetch_add(1, std::memory_order_relaxed);
  g_alloc_bytes.fetch_add(n, std::memory_order_relaxed);
  if (n == 0) n = 1;
  if (align <= alignof(std::max_align_t)) return std::malloc(n);
  void* p = nullptr;
  return posix_memalign(&p, align, n) == 0 ? p : nullptr;
}

void* counted_alloc_or_throw(std::size_t n, std::size_t align) {
  if (void* p = counted_alloc(n, align)) return p;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t n) { return counted_alloc_or_throw(n, 0); }
void* operator new[](std::size_t n) { return counted_alloc_or_throw(n, 0); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  return counted_alloc(n, 0);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return counted_alloc(n, 0);
}
void* operator new(std::size_t n, std::align_val_t a) {
  return counted_alloc_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return counted_alloc_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new(std::size_t n, std::align_val_t a,
                   const std::nothrow_t&) noexcept {
  return counted_alloc(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a,
                     const std::nothrow_t&) noexcept {
  return counted_alloc(n, static_cast<std::size_t>(a));
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(p);
}

namespace forge::models::detail {
extern std::uint64_t physical_memory_override_for_test;
}

namespace forge::testing {
namespace {

namespace fs = std::filesystem;
using formats::ParseError;
using formats::SafetensorsFile;

const fs::path kTiny = FORGE_TINY_MODEL_DIR;
const char* const kModels[] = {"tied", "untied"};

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in) << path;
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

void write_file(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  ASSERT_TRUE(out) << path;
}

// --- the tiny models against the reference ----------------------------------

TEST(LoaderTiny, ReproducesTheF64Reference) {
  // Random weights: the regime of the decoder_e2e row, used here for the
  // hidden states as well as the logits.
  const ToleranceRow& row = row_by_name("decoder_e2e");
  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const models::LoadedModel model = models::load_model(kTiny / name);
    const Reference ref = read_reference(kTiny / name / "reference");
    ASSERT_EQ(ref.prompts.size(), 3u);
    const CheckResult r = check_model(model, ref, row, row);
    EXPECT_EQ(r.positions, 12u);
  }
}

TEST(LoaderTiny, ContinuesGreedilyLikeTheReference) {
  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const models::LoadedModel model = models::load_model(kTiny / name);
    std::istringstream file(read_file(kTiny / name / "greedy.txt"));
    std::vector<std::int32_t> ids, expected;
    std::string line;
    for (std::vector<std::int32_t>* into : {&ids, &expected}) {
      ASSERT_TRUE(std::getline(file, line));
      std::istringstream words(line);
      std::string label;
      words >> label;
      for (std::int32_t id = 0; words >> id;) into->push_back(id);
    }
    ASSERT_EQ(expected.size(), 16u);

    models::DecoderWorkspace workspace(
        model.config, static_cast<Dim>(ids.size() + expected.size()));
    Tensor logits = Tensor::empty({1, model.config.vocab}, DType::F32);
    for (std::size_t step = 0; step < expected.size(); ++step) {
      models::decoder_forward(model.config, model.weights, ids, workspace,
                              logits);
      const auto* row = static_cast<const float*>(logits.data());
      const auto next = static_cast<std::int32_t>(
          std::max_element(row, row + model.config.vocab) - row);
      ASSERT_EQ(next, expected[step]) << "step " << step;
      ids.push_back(next);
    }
  }
}

// --- what is loaded ----------------------------------------------------------

float stored(const SafetensorsFile& file, const formats::TensorInfo& t,
             Dim index) {
  if (t.dtype == formats::StoredDType::BF16) {
    std::byte bytes[2];
    file.read(t, static_cast<std::size_t>(index) * 2, bytes);
    std::uint16_t half = 0;
    std::memcpy(&half, bytes, 2);
    const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
    float value = 0;
    std::memcpy(&value, &bits, 4);
    return value;
  }
  std::byte bytes[4];
  file.read(t, static_cast<std::size_t>(index) * 4, bytes);
  float value = 0;
  std::memcpy(&value, bytes, 4);
  return value;
}

// loaded is [in, out], the file is [out, in]; checked bit for bit.
void expect_transpose(const Tensor& loaded, const SafetensorsFile& file,
                      const std::string& name) {
  SCOPED_TRACE(name);
  const formats::TensorInfo* t = file.find(name);
  ASSERT_NE(t, nullptr);
  ASSERT_EQ(t->shape.size(), 2u);
  const Dim out = t->shape[0], in = t->shape[1];
  ASSERT_EQ(std::vector<Dim>(loaded.sizes().begin(), loaded.sizes().end()),
            (std::vector<Dim>{in, out}));
  const auto* data = static_cast<const float*>(loaded.data());
  for (Dim i = 0; i < in; ++i) {
    for (Dim o = 0; o < out; ++o) {
      const float want = stored(file, *t, o * in + i);
      if (std::memcmp(&data[i * out + o], &want, 4) != 0) {
        FAIL() << "in " << i << " out " << o;
      }
    }
  }
}

void expect_copy(const Tensor& loaded, const SafetensorsFile& file,
                 const std::string& name) {
  SCOPED_TRACE(name);
  const formats::TensorInfo* t = file.find(name);
  ASSERT_NE(t, nullptr);
  ASSERT_EQ(t->shape.size(), 1u);
  ASSERT_EQ(loaded.numel(), t->shape[0]);
  const auto* data = static_cast<const float*>(loaded.data());
  for (Dim i = 0; i < t->shape[0]; ++i) {
    const float want = stored(file, *t, i);
    ASSERT_EQ(std::memcmp(&data[i], &want, 4), 0) << i;
  }
}

TEST(LoaderTiny, EveryTensorIsWhereItBelongs) {
  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const models::LoadedModel model = models::load_model(kTiny / name);
    const SafetensorsFile file =
        SafetensorsFile::open(kTiny / name / "model.safetensors");
    const models::DecoderWeights& w = model.weights;
    expect_transpose(w.embedding, file, "model.embed_tokens.weight");
    expect_copy(w.final_gain, file, "model.norm.weight");
    ASSERT_EQ(w.head.has_value(), !model.config.tied_embeddings);
    if (w.head) expect_transpose(*w.head, file, "lm_head.weight");
    for (std::size_t l = 0; l < w.layers.size(); ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      const models::DecoderLayerWeights& x = w.layers[l];
      expect_transpose(x.wq, file, p + "self_attn.q_proj.weight");
      expect_transpose(x.wk, file, p + "self_attn.k_proj.weight");
      expect_transpose(x.wv, file, p + "self_attn.v_proj.weight");
      expect_transpose(x.wo, file, p + "self_attn.o_proj.weight");
      expect_transpose(x.w_gate, file, p + "mlp.gate_proj.weight");
      expect_transpose(x.w_up, file, p + "mlp.up_proj.weight");
      expect_transpose(x.w_down, file, p + "mlp.down_proj.weight");
      expect_copy(x.g1, file, p + "input_layernorm.weight");
      expect_copy(x.g2, file, p + "post_attention_layernorm.weight");
      ASSERT_TRUE(x.bq && x.bk && x.bv);
      expect_copy(*x.bq, file, p + "self_attn.q_proj.bias");
      expect_copy(*x.bk, file, p + "self_attn.k_proj.bias");
      expect_copy(*x.bv, file, p + "self_attn.v_proj.bias");
    }
  }
}

TEST(LoaderTiny, ConfigAndStopTokens) {
  const models::LoadedModel model = models::load_model(kTiny / "tied");
  const models::DecoderConfig& c = model.config;
  EXPECT_EQ(c.vocab, 2000);
  EXPECT_EQ(c.d_model, 16);
  EXPECT_EQ(c.layers, 3);
  EXPECT_EQ(c.heads, 4);
  EXPECT_EQ(c.kv_heads, 2);
  EXPECT_EQ(c.d_head, 4);
  EXPECT_EQ(c.ffn, 24);
  EXPECT_EQ(c.max_positions, 128);
  EXPECT_EQ(c.rms_eps, 1e-6f);
  EXPECT_EQ(c.rope_base, 10000.0);
  EXPECT_TRUE(c.tied_embeddings);
  EXPECT_EQ(model.eos_token_ids(), (std::vector<std::int64_t>{1971, 1969}));

  const models::LoadedModel untied = models::load_model(kTiny / "untied");
  const models::DecoderConfig& u = untied.config;
  EXPECT_EQ(u.vocab, 257);
  EXPECT_EQ(u.d_model, 12);
  EXPECT_EQ(u.layers, 2);
  EXPECT_EQ(u.heads, 3);
  EXPECT_EQ(u.kv_heads, 3);
  EXPECT_EQ(u.d_head, 4);
  EXPECT_EQ(u.ffn, 20);
  EXPECT_EQ(u.max_positions, 128);
  EXPECT_EQ(u.rms_eps, 1e-2f);
  EXPECT_EQ(u.rope_base, 500.0);
  EXPECT_FALSE(u.tied_embeddings);
  EXPECT_EQ(untied.eos_token_ids(), (std::vector<std::int64_t>{2, 1}));
}

class CountingAllocator : public Allocator {
 public:
  void* allocate(std::size_t bytes, std::size_t alignment) override {
    total += bytes;
    ++live;
    return default_cpu_allocator().allocate(bytes, alignment);
  }
  void deallocate(void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept override {
    --live;
    default_cpu_allocator().deallocate(ptr, bytes, alignment);
  }
  std::size_t total = 0;
  int live = 0;
};

TEST(LoaderTiny, ThreadCountDoesNotChangeABitAndTheAllocatorIsUsed) {
  CountingAllocator allocator;
  {
    const models::LoadedModel one =
        models::load_model(kTiny / "tied", {.threads = 1});
    const models::LoadedModel many = models::load_model(
        kTiny / "tied", {.threads = 16, .allocator = &allocator});
    const auto same = [](const Tensor& a, const Tensor& b) {
      return a.numel() == b.numel() &&
             std::memcmp(a.data(), b.data(),
                         static_cast<std::size_t>(a.numel()) * 4) == 0;
    };
    EXPECT_TRUE(same(one.weights.embedding, many.weights.embedding));
    EXPECT_TRUE(
        same(one.weights.layers[2].w_down, many.weights.layers[2].w_down));
    // Tied: the parameter count of the config, four bytes each.
    EXPECT_GE(allocator.total,
              static_cast<std::size_t>(one.model_config.parameter_count) * 4);
    EXPECT_EQ(allocator.live, 3 * 12 + 2);
  }
  EXPECT_EQ(allocator.live, 0);
}

// --- refusals ----------------------------------------------------------------

struct Entry {
  std::string name, dtype;
  std::vector<Dim> shape;
  std::string bytes;
};

std::vector<Entry> read_entries(const fs::path& path) {
  const SafetensorsFile file = SafetensorsFile::open(path);
  std::vector<Entry> entries;
  for (const formats::TensorInfo& t : file.tensors()) {
    std::string bytes(t.byte_size(), '\0');
    file.read(t, 0, {reinterpret_cast<std::byte*>(bytes.data()), bytes.size()});
    entries.push_back(Entry{t.name, formats::stored_dtype_name(t.dtype),
                            t.shape, std::move(bytes)});
  }
  return entries;
}

void write_entries(const fs::path& path, const std::vector<Entry>& entries) {
  std::string header = "{";
  std::string data;
  for (const Entry& e : entries) {
    if (header.size() > 1) header += ",";
    header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < e.shape.size(); ++i) {
      header += (i ? "," : "") + std::to_string(e.shape[i]);
    }
    header += "],\"data_offsets\":[" + std::to_string(data.size()) + "," +
              std::to_string(data.size() + e.bytes.size()) + "]}";
    data += e.bytes;
  }
  header += "}";
  std::string file;
  for (int i = 0; i < 8; ++i) {
    file += static_cast<char>((header.size() >> (8 * i)) & 0xff);
  }
  write_file(path, file + header + data);
}

// A private copy of one tiny model that a test may damage.
class Directory {
 public:
  explicit Directory(const std::string& model) {
    path = fs::temp_directory_path() /
           ("forge_loader_test_" + std::to_string(::getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(path);
    fs::create_directories(path);
    for (const char* file :
         {"config.json", "generation_config.json", "model.safetensors"}) {
      // Written, not copied: the source may be read-only.
      write_file(path / file, read_file(kTiny / model / file));
    }
  }
  ~Directory() { fs::remove_all(path); }

  void edit_tensors(const std::function<void(std::vector<Entry>&)>& edit) {
    std::vector<Entry> entries = read_entries(path / "model.safetensors");
    edit(entries);
    write_entries(path / "model.safetensors", entries);
  }

  void edit_config(const std::string& from, const std::string& to) {
    std::string text = read_file(path / "config.json");
    const std::size_t at = text.find(from);
    ASSERT_NE(at, std::string::npos) << from;
    write_file(path / "config.json", text.replace(at, from.size(), to));
  }

  fs::path path;
};

Entry& entry(std::vector<Entry>& entries, const std::string& name) {
  for (Entry& e : entries) {
    if (e.name == name) return e;
  }
  throw std::runtime_error("no tensor " + name);
}

void expect_refused(const Directory& dir,
                    const std::vector<std::string>& words) {
  try {
    models::load_model(dir.path);
    FAIL() << "the model loaded";
  } catch (const ParseError& e) {
    for (const std::string& word : words) {
      EXPECT_NE(std::string(e.what()).find(word), std::string::npos)
          << "'" << e.what() << "' does not say '" << word << "'";
    }
  }
}

const std::string kQ = "model.layers.1.self_attn.q_proj.weight";

TEST(LoaderRefuses, AMissingTensor) {
  for (const char* name : {"model.embed_tokens.weight", "model.norm.weight",
                           "model.layers.2.self_attn.k_proj.bias",
                           "model.layers.0.mlp.up_proj.weight"}) {
    Directory dir("tied");
    dir.edit_tensors([&](std::vector<Entry>& t) {
      std::erase_if(t, [&](const Entry& e) { return e.name == name; });
    });
    expect_refused(dir, {name, "missing"});
  }
}

TEST(LoaderRefuses, AMissingHeadWhenUntied) {
  Directory dir("untied");
  dir.edit_tensors([](std::vector<Entry>& t) {
    std::erase_if(t, [](const Entry& e) { return e.name == "lm_head.weight"; });
  });
  expect_refused(dir, {"lm_head.weight", "missing"});
}

TEST(LoaderRefuses, AnUnexpectedTensor) {
  for (const char* name : {"model.layers.0.self_attn.o_proj.bias",
                           "model.layers.3.input_layernorm.weight",
                           "model.layers.0.self_attn.rotary_emb.inv_freq"}) {
    Directory dir("tied");
    dir.edit_tensors([&](std::vector<Entry>& t) {
      t.push_back(Entry{name, "F32", {1}, std::string(4, '\0')});
    });
    expect_refused(dir, {name, "unexpected"});
  }
}

TEST(LoaderRefuses, AWrongShape) {
  Directory dir("tied");
  // The same bytes and element count, another shape.
  dir.edit_tensors([](std::vector<Entry>& t) { entry(t, kQ).shape = {8, 32}; });
  expect_refused(dir, {kQ, "[8, 32]", "[16, 16]"});
}

TEST(LoaderRefuses, AnUntransposedShape) {
  Directory dir("tied");
  dir.edit_tensors([](std::vector<Entry>& t) {
    entry(t, "model.layers.0.mlp.down_proj.weight").shape = {24, 16};
  });
  expect_refused(dir, {"down_proj", "[24, 16]", "[16, 24]"});
}

TEST(LoaderRefuses, AWrongDType) {
  Directory dir("tied");
  dir.edit_tensors([](std::vector<Entry>& t) { entry(t, kQ).dtype = "F16"; });
  expect_refused(dir, {kQ, "F16", "BF16 or F32"});
}

TEST(LoaderRefuses, AConfigThatDoesNotFitTheWeights) {
  Directory dir("tied");
  dir.edit_config("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 4");
  expect_refused(dir, {"model.layers.3.", "missing"});

  Directory fewer("tied");
  fewer.edit_config("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 2");
  expect_refused(fewer, {"model.layers.2.", "unexpected"});
}

TEST(LoaderTiedHead, IsAcceptedOnlyWhenItIsTheEmbedding) {
  const auto add_head = [](std::vector<Entry>& t) {
    Entry head = entry(t, "model.embed_tokens.weight");
    head.name = "lm_head.weight";
    t.push_back(head);
  };
  Directory same("tied");
  same.edit_tensors(add_head);
  const models::LoadedModel model = models::load_model(same.path);
  EXPECT_FALSE(model.weights.head.has_value());

  Directory differs("tied");
  differs.edit_tensors([&](std::vector<Entry>& t) {
    add_head(t);
    t.back().bytes.back() ^= 1;  // one bit of the last element
  });
  expect_refused(differs, {"lm_head.weight", "differs"});

  Directory other_type("tied");
  other_type.edit_tensors([&](std::vector<Entry>& t) {
    add_head(t);
    t.back().dtype = "F16";
  });
  expect_refused(other_type, {"lm_head.weight", "differs"});

  Directory other_shape("tied");
  other_shape.edit_tensors([&](std::vector<Entry>& t) {
    add_head(t);
    std::swap(t.back().shape[0], t.back().shape[1]);
  });
  expect_refused(other_shape, {"lm_head.weight", "differs"});
}

TEST(LoaderShards, OneTwoAndFiveShardsMatchSingleFile) {
  const auto same_tensor = [](const Tensor& a, const Tensor& b) {
    return a.dtype() == b.dtype() && a.sizes().size() == b.sizes().size() &&
           std::equal(a.sizes().begin(), a.sizes().end(), b.sizes().begin()) &&
           a.byte_size() == b.byte_size() &&
           std::memcmp(a.data(), b.data(), a.byte_size()) == 0;
  };
  const auto same_weights = [&](const models::DecoderWeights& a,
                                const models::DecoderWeights& b) {
    if (!same_tensor(a.embedding, b.embedding)) return false;
    if (!same_tensor(a.final_gain, b.final_gain)) return false;
    if (a.head.has_value() != b.head.has_value()) return false;
    if (a.head && !same_tensor(*a.head, *b.head)) return false;
    if (a.layers.size() != b.layers.size()) return false;
    for (std::size_t i = 0; i < a.layers.size(); ++i) {
      const auto& x = a.layers[i];
      const auto& y = b.layers[i];
      if (!same_tensor(x.wq, y.wq) || !same_tensor(x.wk, y.wk) ||
          !same_tensor(x.wv, y.wv) || !same_tensor(x.wo, y.wo) ||
          !same_tensor(x.w_gate, y.w_gate) || !same_tensor(x.w_up, y.w_up) ||
          !same_tensor(x.w_down, y.w_down) || !same_tensor(x.g1, y.g1) ||
          !same_tensor(x.g2, y.g2) || !same_tensor(*x.bq, *y.bq) ||
          !same_tensor(*x.bk, *y.bk) || !same_tensor(*x.bv, *y.bv)) {
        return false;
      }
    }
    return true;
  };

  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const models::LoadedModel single =
        models::load_model(kTiny / name, {.weights = models::WeightType::Auto});
    for (const std::size_t shard_count :
         {std::size_t{1}, std::size_t{2}, std::size_t{5}}) {
      SCOPED_TRACE(shard_count);
      Directory dir(name);
      const std::vector<Entry> entries =
          read_entries(dir.path / "model.safetensors");
      fs::remove(dir.path / "model.safetensors");
      std::vector<std::vector<Entry>> shards(shard_count);
      std::string map;
      std::uint64_t total_size = 0;
      for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::size_t s = i % shard_count;
        shards[s].push_back(entries[i]);
        total_size += entries[i].bytes.size();
        const std::string shard_name = "model-" + std::to_string(s + 1) +
                                       "-of-" + std::to_string(shard_count) +
                                       ".safetensors";
        if (!map.empty()) map += ",";
        map += "\"" + entries[i].name + "\":\"" + shard_name + "\"";
      }
      for (std::size_t s = 0; s < shard_count; ++s) {
        const std::string shard_name = "model-" + std::to_string(s + 1) +
                                       "-of-" + std::to_string(shard_count) +
                                       ".safetensors";
        write_entries(dir.path / shard_name, shards[s]);
      }
      write_file(dir.path / "model.safetensors.index.json",
                 "{\"metadata\":{\"total_size\":" + std::to_string(total_size) +
                     "},\"weight_map\":{" + map + "}}");
      const models::LoadedModel loaded =
          models::load_model(dir.path, {.weights = models::WeightType::Auto});
      EXPECT_EQ(loaded.weight_type, single.weight_type);
      EXPECT_TRUE(same_weights(loaded.weights, single.weights));
    }
  }
}

TEST(LoaderShards, TiedDuplicateHeadInAnotherShard) {
  const auto write_tied_shards = [](Directory& dir, bool corrupt_head) {
    std::vector<Entry> entries = read_entries(dir.path / "model.safetensors");
    fs::remove(dir.path / "model.safetensors");
    Entry head = entry(entries, "model.embed_tokens.weight");
    head.name = "lm_head.weight";
    if (corrupt_head) head.bytes.back() ^= 1;
    std::uint64_t total_size = head.bytes.size();
    std::string map = "\"lm_head.weight\":\"head.safetensors\"";
    for (const Entry& e : entries) {
      total_size += e.bytes.size();
      map += ",\"" + e.name + "\":\"body.safetensors\"";
    }
    write_entries(dir.path / "body.safetensors", entries);
    write_entries(dir.path / "head.safetensors", {head});
    write_file(dir.path / "model.safetensors.index.json",
               "{\"metadata\":{\"total_size\":" + std::to_string(total_size) +
                   "},\"weight_map\":{" + map + "}}");
  };

  Directory same("tied");
  write_tied_shards(same, false);
  const models::LoadedModel model = models::load_model(same.path);
  EXPECT_FALSE(model.weights.head.has_value());

  Directory differs("tied");
  write_tied_shards(differs, true);
  expect_refused(differs, {"lm_head.weight", "differs"});
}

TEST(LoaderShards, MissingTensorMessage) {
  Directory dir("tied");
  std::vector<Entry> entries = read_entries(dir.path / "model.safetensors");
  fs::remove(dir.path / "model.safetensors");
  std::erase_if(entries, [](const Entry& e) {
    return e.name == "model.layers.1.self_attn.v_proj.weight";
  });
  std::vector<Entry> s0, s1;
  std::string map;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const std::string shard = (i % 2 == 0) ? "a.safetensors" : "b.safetensors";
    (i % 2 == 0 ? s0 : s1).push_back(entries[i]);
    if (!map.empty()) map += ",";
    map += "\"" + entries[i].name + "\":\"" + shard + "\"";
  }
  write_entries(dir.path / "a.safetensors", s0);
  write_entries(dir.path / "b.safetensors", s1);
  write_file(dir.path / "model.safetensors.index.json",
             "{\"weight_map\":{" + map + "}}");
  expect_refused(dir, {"model.layers.1.self_attn.v_proj.weight", "missing"});
}

TEST(LoaderRefuses, MissingAndBadFiles) {
  Directory no_weights("tied");
  fs::remove(no_weights.path / "model.safetensors");
  expect_refused(no_weights, {"model.safetensors"});

  Directory no_config("tied");
  fs::remove(no_config.path / "config.json");
  expect_refused(no_config, {"config.json"});

  Directory bad_generation("tied");
  write_file(bad_generation.path / "generation_config.json", "{\"top_p\": 2}");
  expect_refused(bad_generation, {"top_p"});

  Directory cut("tied");
  fs::resize_file(cut.path / "model.safetensors",
                  fs::file_size(cut.path / "model.safetensors") - 1);
  expect_refused(cut, {"safetensors"});

  EXPECT_THROW(models::load_model(kTiny / "no-such-model"), ParseError);
}

TEST(LoaderTiny, SplitsLargeMatrixConversionAcrossTasks) {
  constexpr Dim kVocab = 50003;
  constexpr Dim kWidth = 12;
  constexpr std::size_t kElements =
      static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(kWidth);
  const auto make_bytes = [&](std::uint32_t base) {
    std::string bytes(kElements * 4, '\0');
    for (std::size_t i = 0; i < kElements; ++i) {
      const std::uint32_t bits = base + static_cast<std::uint32_t>(i);
      std::memcpy(bytes.data() + i * 4, &bits, 4);
    }
    return bytes;
  };
  Directory dir("untied");
  dir.edit_config("\"vocab_size\": 257", "\"vocab_size\": 50003");
  dir.edit_tensors([&](std::vector<Entry>& t) {
    Entry& emb = entry(t, "model.embed_tokens.weight");
    emb.shape = {kVocab, kWidth};
    emb.bytes = make_bytes(0x3F800000u);
    Entry& head = entry(t, "lm_head.weight");
    head.shape = {kVocab, kWidth};
    head.bytes = make_bytes(0x40000000u);
  });
  const SafetensorsFile file =
      SafetensorsFile::open(dir.path / "model.safetensors");
  for (int threads : {1, 7}) {
    SCOPED_TRACE(threads);
    const models::LoadedModel model =
        models::load_model(dir.path, {.threads = threads});
    ASSERT_TRUE(model.weights.head.has_value());
    expect_transpose(model.weights.embedding, file,
                     "model.embed_tokens.weight");
    expect_transpose(*model.weights.head, file, "lm_head.weight");
  }

  // A bad value that only the last task sees.
  dir.edit_tensors([](std::vector<Entry>& t) {
    std::string& bytes = entry(t, "lm_head.weight").bytes;
    const std::uint32_t nan = 0x7FC00000u;
    std::memcpy(bytes.data() + bytes.size() - 4, &nan, 4);
  });
  expect_refused(dir, {"lm_head.weight", "non-finite"});
}

TEST(LoaderOptional, GenerationConfigMayBeAbsent) {
  Directory dir("tied");
  fs::remove(dir.path / "generation_config.json");
  dir.edit_config("\"tie_word_embeddings\"",
                  "\"eos_token_id\": 7,\n  \"tie_word_embeddings\"");
  const models::LoadedModel model = models::load_model(dir.path);
  EXPECT_FALSE(model.generation.has_value());
  EXPECT_EQ(model.eos_token_ids(), std::vector<std::int64_t>{7});
}

TEST(LoaderOptional, GenerationConfigEosWinsOverModelConfig) {
  Directory dir("tied");
  dir.edit_config("\"tie_word_embeddings\"",
                  "\"eos_token_id\": 7,\n  \"tie_word_embeddings\"");
  const models::LoadedModel model = models::load_model(dir.path);
  ASSERT_TRUE(model.generation.has_value());
  EXPECT_EQ(model.model_config.eos_token_ids, std::vector<std::int64_t>{7});
  EXPECT_EQ(model.eos_token_ids(), (std::vector<std::int64_t>{1971, 1969}));
}

TEST(LoaderRefuses, UnexaminableOptionalOrWeightFiles) {
  Directory bad_gen("tied");
  const fs::path gen = bad_gen.path / "generation_config.json";
  fs::remove(gen);
  fs::create_symlink("generation_config.json", gen);
  expect_refused(bad_gen, {"generation_config.json"});

  Directory bad_weights("tied");
  const fs::path weights = bad_weights.path / "model.safetensors";
  fs::remove(weights);
  fs::create_symlink("model.safetensors", weights);
  expect_refused(bad_weights, {"model.safetensors"});

  Directory bad_index("tied");
  fs::remove(bad_index.path / "model.safetensors");
  fs::create_symlink("model.safetensors.index.json",
                     bad_index.path / "model.safetensors.index.json");
  expect_refused(bad_index, {"model.safetensors.index.json"});
}

TEST(LoaderRefuses, NonFiniteWeights) {
  const auto put_bf16 = [](std::string& bytes, std::size_t off,
                           std::uint16_t bits) {
    std::memcpy(bytes.data() + off, &bits, sizeof(bits));
  };
  const auto put_f32 = [](std::string& bytes, std::size_t off,
                          std::uint32_t bits) {
    std::memcpy(bytes.data() + off, &bits, sizeof(bits));
  };

  for (const std::uint16_t bad :
       {std::uint16_t{0x7FC0u}, std::uint16_t{0x7F80u},
        std::uint16_t{0xFF80u}}) {
    SCOPED_TRACE(bad);
    Directory first("tied");
    first.edit_tensors(
        [&](std::vector<Entry>& t) { put_bf16(entry(t, kQ).bytes, 0, bad); });
    expect_refused(first, {kQ, "non-finite"});

    Directory last("tied");
    last.edit_tensors([&](std::vector<Entry>& t) {
      std::string& bytes = entry(t, kQ).bytes;
      put_bf16(bytes, bytes.size() - 2, bad);
    });
    expect_refused(last, {kQ, "non-finite"});

    Directory vec("tied");
    vec.edit_tensors([&](std::vector<Entry>& t) {
      put_bf16(entry(t, "model.norm.weight").bytes, 0, bad);
    });
    expect_refused(vec, {"model.norm.weight", "non-finite"});
  }

  for (const std::uint32_t bad : {0x7FC00000u, 0x7F800000u, 0xFF800000u}) {
    SCOPED_TRACE(bad);
    Directory first("untied");
    first.edit_tensors(
        [&](std::vector<Entry>& t) { put_f32(entry(t, kQ).bytes, 0, bad); });
    expect_refused(first, {kQ, "non-finite"});

    Directory last("untied");
    last.edit_tensors([&](std::vector<Entry>& t) {
      std::string& bytes = entry(t, kQ).bytes;
      put_f32(bytes, bytes.size() - 4, bad);
    });
    expect_refused(last, {kQ, "non-finite"});

    Directory vec("untied");
    vec.edit_tensors([&](std::vector<Entry>& t) {
      put_f32(entry(t, "model.norm.weight").bytes, 0, bad);
    });
    expect_refused(vec, {"model.norm.weight", "non-finite"});
  }

  Directory finite_bf16("tied");
  finite_bf16.edit_tensors([&](std::vector<Entry>& t) {
    put_bf16(entry(t, kQ).bytes, 0, 0x7F7Fu);
    put_bf16(entry(t, "model.norm.weight").bytes, 0, 0xFF7Fu);
  });
  EXPECT_NO_THROW(models::load_model(finite_bf16.path));

  Directory finite_f32("untied");
  finite_f32.edit_tensors([&](std::vector<Entry>& t) {
    put_f32(entry(t, kQ).bytes, 0, 0x7F7FFFFFu);
    put_f32(entry(t, "model.norm.weight").bytes, 0, 0xFF7FFFFFu);
  });
  EXPECT_NO_THROW(models::load_model(finite_f32.path));
}

TEST(LoaderRefuses, AModelLargerThanPhysicalMemory) {
  Directory dir("tied");
  // About 4 TB of F32 weights: refused from the config alone.
  dir.edit_config("\"vocab_size\": 2000", "\"vocab_size\": 16000000");
  dir.edit_config("\"hidden_size\": 16", "\"hidden_size\": 65536");
  try {
    models::load_model(dir.path);
    FAIL() << "the model loaded";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("physical memory"), std::string::npos)
        << e.what();
  }
}

TEST(LoaderRefuses, ANegativeThreadCount) {
  EXPECT_THROW(models::load_model(kTiny / "tied", {.threads = -1}),
               std::invalid_argument);
}

TEST(LoaderRefuses, AnAllocationFailurePropagates) {
  class Failing : public Allocator {
   public:
    void* allocate(std::size_t bytes, std::size_t alignment) override {
      if (left-- == 0) throw std::bad_alloc();
      return default_cpu_allocator().allocate(bytes, alignment);
    }
    void deallocate(void* ptr, std::size_t bytes,
                    std::size_t alignment) noexcept override {
      default_cpu_allocator().deallocate(ptr, bytes, alignment);
    }
    int left = 20;
  } allocator;
  EXPECT_THROW(models::load_model(kTiny / "tied", {.allocator = &allocator}),
               std::bad_alloc);
}

TEST(LoaderRefuses, AModelTruncatedDuringLoad) {
  Directory dir("tied");
  class Truncating : public Allocator {
   public:
    explicit Truncating(fs::path weights) : weights_(std::move(weights)) {}
    void* allocate(std::size_t bytes, std::size_t alignment) override {
      if (!truncated_) {
        fs::resize_file(weights_, fs::file_size(weights_) / 2);
        truncated_ = true;
      }
      ++live_;
      return default_cpu_allocator().allocate(bytes, alignment);
    }
    void deallocate(void* ptr, std::size_t bytes,
                    std::size_t alignment) noexcept override {
      --live_;
      default_cpu_allocator().deallocate(ptr, bytes, alignment);
    }
    bool truncated() const { return truncated_; }
    int live() const { return live_; }

   private:
    fs::path weights_;
    bool truncated_ = false;
    int live_ = 0;
  } allocator(dir.path / "model.safetensors");
  try {
    models::load_model(dir.path, {.threads = 4, .allocator = &allocator});
    FAIL() << "the truncated model loaded";
  } catch (const ParseError& e) {
    EXPECT_NE(std::string(e.what()).find("shorter"), std::string::npos)
        << e.what();
  }
  EXPECT_TRUE(allocator.truncated());
  EXPECT_EQ(allocator.live(), 0);
}

// --- multi-dtype weight loading (ADR 0018) -----------------------------------

std::vector<float> transpose_rows_f32_ref(const SafetensorsFile& file,
                                          const std::string& name, Dim& out_dim,
                                          Dim& in_dim) {
  const formats::TensorInfo* t = file.find(name);
  EXPECT_NE(t, nullptr) << name;
  out_dim = t->shape[0];
  in_dim = t->shape[1];
  const std::size_t n =
      static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim);
  std::vector<float> rows(n);
  std::vector<std::byte> bytes(t->byte_size());
  file.read(*t, 0, bytes);
  const std::size_t size = bytes.size() / n;  // 2 or 4: the high half is BF16
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * size, size);
    rows[i] = std::bit_cast<float>(size == 2 ? bits << 16 : bits);
  }
  return rows;
}

void expect_matrix_values(const Tensor& loaded, DType want_dtype,
                          const SafetensorsFile& file,
                          const std::string& name) {
  SCOPED_TRACE(name);
  EXPECT_EQ(loaded.dtype(), want_dtype);
  Dim out = 0, in = 0;
  const std::vector<float> rows = transpose_rows_f32_ref(file, name, out, in);
  ASSERT_EQ(std::vector<Dim>(loaded.sizes().begin(), loaded.sizes().end()),
            (std::vector<Dim>{in, out}));
  if (want_dtype == DType::F32) {
    expect_transpose(loaded, file, name);
  } else if (want_dtype == DType::BF16) {
    const auto* got = static_cast<const std::uint16_t*>(loaded.data());
    const formats::TensorInfo* t = file.find(name);
    ASSERT_NE(t, nullptr);
    for (Dim i = 0; i < in; ++i) {
      for (Dim o = 0; o < out; ++o) {
        std::uint16_t want = 0;
        if (t->dtype == formats::StoredDType::BF16) {
          std::byte b[2];
          file.read(*t, static_cast<std::size_t>(o * in + i) * 2, b);
          std::memcpy(&want, b, 2);
        } else {
          want = quant::f32_to_bf16(rows[static_cast<std::size_t>(o * in + i)]);
        }
        ASSERT_EQ(got[i * out + o], want) << "in " << i << " out " << o;
      }
    }
  } else {
    std::vector<std::byte> expected(quant::matrix_bytes(want_dtype, in, out));
    quant::quantize_outputs(want_dtype, rows, in, out, 0, out, expected.data());
    ASSERT_EQ(loaded.byte_size(), expected.size());
    EXPECT_EQ(std::memcmp(loaded.data(), expected.data(), expected.size()), 0);
  }
}

void expect_vector_f32(const Tensor& loaded, const SafetensorsFile& file,
                       const std::string& name) {
  EXPECT_EQ(loaded.dtype(), DType::F32) << name;
  expect_copy(loaded, file, name);
}

TEST(LoaderWeights, EveryTypeDTypesAndValues) {
  const models::WeightType types[] = {
      models::WeightType::Auto, models::WeightType::F32,
      models::WeightType::BF16, models::WeightType::Int8,
      models::WeightType::Int4,
  };
  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const SafetensorsFile file =
        SafetensorsFile::open(kTiny / name / "model.safetensors");
    const models::WeightType auto_want = std::string(name) == "tied"
                                             ? models::WeightType::BF16
                                             : models::WeightType::F32;
    for (const models::WeightType asked : types) {
      SCOPED_TRACE(models::weight_type_name(asked));
      const models::WeightType want =
          asked == models::WeightType::Auto ? auto_want : asked;
      const models::LoadedModel model =
          models::load_model(kTiny / name, {.weights = asked});
      EXPECT_EQ(model.weight_type, want);
      const models::DecoderWeights& w = model.weights;
      const auto md = [&](models::MatrixRole r) {
        return models::matrix_dtype(want, r);
      };
      expect_matrix_values(w.embedding, md(models::MatrixRole::Token), file,
                           "model.embed_tokens.weight");
      expect_vector_f32(w.final_gain, file, "model.norm.weight");
      if (w.head) {
        expect_matrix_values(*w.head, md(models::MatrixRole::Head), file,
                             "lm_head.weight");
      }
      for (std::size_t l = 0; l < w.layers.size(); ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const auto& x = w.layers[l];
        expect_matrix_values(x.wq, md(models::MatrixRole::Q), file,
                             p + "self_attn.q_proj.weight");
        expect_matrix_values(x.wk, md(models::MatrixRole::K), file,
                             p + "self_attn.k_proj.weight");
        expect_matrix_values(x.wv, md(models::MatrixRole::V), file,
                             p + "self_attn.v_proj.weight");
        expect_matrix_values(x.wo, md(models::MatrixRole::O), file,
                             p + "self_attn.o_proj.weight");
        expect_matrix_values(x.w_gate, md(models::MatrixRole::Gate), file,
                             p + "mlp.gate_proj.weight");
        expect_matrix_values(x.w_up, md(models::MatrixRole::Up), file,
                             p + "mlp.up_proj.weight");
        expect_matrix_values(x.w_down, md(models::MatrixRole::Down), file,
                             p + "mlp.down_proj.weight");
        expect_vector_f32(x.g1, file, p + "input_layernorm.weight");
        expect_vector_f32(x.g2, file, p + "post_attention_layernorm.weight");
        expect_vector_f32(*x.bq, file, p + "self_attn.q_proj.bias");
        expect_vector_f32(*x.bk, file, p + "self_attn.k_proj.bias");
        expect_vector_f32(*x.bv, file, p + "self_attn.v_proj.bias");
      }
    }
  }
}

TEST(LoaderWeights, ThreadCountDoesNotChangeAnyType) {
  const auto same = [](const Tensor& a, const Tensor& b) {
    return a.dtype() == b.dtype() && a.byte_size() == b.byte_size() &&
           std::memcmp(a.data(), b.data(), a.byte_size()) == 0;
  };
  for (const char* name : kModels) {
    for (const models::WeightType wt :
         {models::WeightType::Auto, models::WeightType::F32,
          models::WeightType::BF16, models::WeightType::Int8,
          models::WeightType::Int4}) {
      SCOPED_TRACE(std::string(name) + " " + models::weight_type_name(wt));
      const models::LoadedModel base =
          models::load_model(kTiny / name, {.threads = 1, .weights = wt});
      for (const int threads : {2, 4, 16}) {
        const models::LoadedModel m = models::load_model(
            kTiny / name, {.threads = threads, .weights = wt});
        ASSERT_TRUE(same(base.weights.embedding, m.weights.embedding));
        ASSERT_TRUE(same(base.weights.final_gain, m.weights.final_gain));
        if (base.weights.head) {
          ASSERT_TRUE(same(*base.weights.head, *m.weights.head));
        }
        for (std::size_t l = 0; l < base.weights.layers.size(); ++l) {
          const auto& x = base.weights.layers[l];
          const auto& y = m.weights.layers[l];
          ASSERT_TRUE(same(x.wq, y.wq));
          ASSERT_TRUE(same(x.wk, y.wk));
          ASSERT_TRUE(same(x.wv, y.wv));
          ASSERT_TRUE(same(x.wo, y.wo));
          ASSERT_TRUE(same(x.w_gate, y.w_gate));
          ASSERT_TRUE(same(x.w_up, y.w_up));
          ASSERT_TRUE(same(x.w_down, y.w_down));
          ASSERT_TRUE(same(x.g1, y.g1));
          ASSERT_TRUE(same(x.g2, y.g2));
          ASSERT_TRUE(same(*x.bq, *y.bq));
          ASSERT_TRUE(same(*x.bk, *y.bk));
          ASSERT_TRUE(same(*x.bv, *y.bv));
        }
      }
    }
  }
}

class RawCountingAllocator : public Allocator {
 public:
  void* allocate(std::size_t bytes, std::size_t alignment) override {
    total += bytes;
    ++calls;
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes == 0 ? 1 : bytes) != 0) {
      throw std::bad_alloc();
    }
    return p;
  }
  void deallocate(void* ptr, std::size_t, std::size_t) noexcept override {
    std::free(ptr);
  }
  std::size_t total = 0;
  std::size_t calls = 0;
};

TEST(LoaderWeights, BoundedTemporaryAllocations) {
  constexpr Dim kVocab = 65536;
  // At this width a task of 2^18 values is an odd number of 32-row blocks: it
  // must be cut to whole 64-row panels. One F32 embedding is 18 MiB.
  constexpr Dim kWidth = 72, kKv = 36, kFfn = 64;
  constexpr std::size_t kMatrixElems =
      static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(kWidth);
  constexpr std::size_t kMatrixF32Bytes = kMatrixElems * 4;
  constexpr std::size_t kTaskElems = std::size_t{1} << 18;  // 262144 floats
  constexpr std::size_t kTaskF32Bytes = kTaskElems * 4;     // 1 MiB

  Directory dir("tied");
  dir.edit_config("\"vocab_size\": 2000", "\"vocab_size\": 65536");
  dir.edit_config("\"hidden_size\": 16", "\"hidden_size\": 72");
  dir.edit_config("\"num_hidden_layers\": 3", "\"num_hidden_layers\": 1");
  dir.edit_config("\"num_attention_heads\": 4", "\"num_attention_heads\": 4");
  dir.edit_config("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 2");
  dir.edit_config("\"intermediate_size\": 24", "\"intermediate_size\": 64");

  const auto zeros = [](const char* name, std::vector<Dim> shape) {
    std::size_t n = 4;
    for (const Dim x : shape) n *= static_cast<std::size_t>(x);
    return Entry{name, "F32", std::move(shape), std::string(n, '\0')};
  };
  std::vector<Entry> entries = {
      zeros("model.embed_tokens.weight", {kVocab, kWidth}),
      zeros("model.norm.weight", {kWidth}),
      zeros("model.layers.0.self_attn.q_proj.weight", {kWidth, kWidth}),
      zeros("model.layers.0.self_attn.k_proj.weight", {kKv, kWidth}),
      zeros("model.layers.0.self_attn.v_proj.weight", {kKv, kWidth}),
      zeros("model.layers.0.self_attn.o_proj.weight", {kWidth, kWidth}),
      zeros("model.layers.0.mlp.gate_proj.weight", {kFfn, kWidth}),
      zeros("model.layers.0.mlp.up_proj.weight", {kFfn, kWidth}),
      zeros("model.layers.0.mlp.down_proj.weight", {kWidth, kFfn}),
      zeros("model.layers.0.input_layernorm.weight", {kWidth}),
      zeros("model.layers.0.post_attention_layernorm.weight", {kWidth}),
      zeros("model.layers.0.self_attn.q_proj.bias", {kWidth}),
      zeros("model.layers.0.self_attn.k_proj.bias", {kKv}),
      zeros("model.layers.0.self_attn.v_proj.bias", {kKv}),
  };
  std::mt19937 rng(3);
  for (std::size_t i = 0; i < kMatrixElems; ++i) {
    const float x = static_cast<float>(rng() % 2001) * 0.001f - 1.0f;
    std::memcpy(entries[0].bytes.data() + i * 4, &x, 4);
  }
  write_entries(dir.path / "model.safetensors", entries);
  const SafetensorsFile file =
      SafetensorsFile::open(dir.path / "model.safetensors");

  for (const models::WeightType wt :
       {models::WeightType::BF16, models::WeightType::Int8,
        models::WeightType::Int4}) {
    for (const int threads : {1, 2}) {
      SCOPED_TRACE(std::string(models::weight_type_name(wt)) +
                   " t=" + std::to_string(threads));
      RawCountingAllocator tensor_alloc;
      g_alloc_bytes.store(0);
      const models::LoadedModel model = models::load_model(
          dir.path,
          {.threads = threads, .allocator = &tensor_alloc, .weights = wt});
      const std::size_t heap_bytes = g_alloc_bytes.load();
      EXPECT_EQ(tensor_alloc.total, models::weight_bytes(model.weights));
      const std::size_t per_thread_buf =
          wt == models::WeightType::BF16 ? kTaskF32Bytes : 2 * kTaskF32Bytes;
      const std::size_t bound =
          static_cast<std::size_t>(threads) * per_thread_buf + (1u << 20);
      EXPECT_LE(heap_bytes, bound);
      EXPECT_LT(heap_bytes, kMatrixF32Bytes);
      if (threads == 2) {
        expect_matrix_values(
            model.weights.embedding,
            models::matrix_dtype(wt, models::MatrixRole::Token), file,
            "model.embed_tokens.weight");
      }
    }
  }
}

struct PhysicalMemoryGuard {
  explicit PhysicalMemoryGuard(std::uint64_t bytes) {
    models::detail::physical_memory_override_for_test = bytes;
  }
  ~PhysicalMemoryGuard() {
    models::detail::physical_memory_override_for_test = 0;
  }
};

TEST(LoaderWeights, MemoryCheckAtExactAndOneByteShort) {
  for (const char* name : kModels) {
    for (const models::WeightType wt :
         {models::WeightType::Auto, models::WeightType::F32,
          models::WeightType::BF16, models::WeightType::Int8,
          models::WeightType::Int4}) {
      SCOPED_TRACE(std::string(name) + " " + models::weight_type_name(wt));
      const models::LoadedModel ref =
          models::load_model(kTiny / name, {.weights = wt});
      const std::uint64_t need = models::weight_bytes(ref.weights);
      ASSERT_GT(need, 0u);
      {
        PhysicalMemoryGuard guard(need);
        EXPECT_NO_THROW(models::load_model(kTiny / name, {.weights = wt}));
      }
      {
        PhysicalMemoryGuard guard(need - 1);
        RawCountingAllocator alloc;
        try {
          models::load_model(kTiny / name,
                             {.allocator = &alloc, .weights = wt});
          FAIL() << "expected physical memory refusal";
        } catch (const std::runtime_error& e) {
          const std::string msg = e.what();
          EXPECT_NE(msg.find(models::weight_type_name(ref.weight_type)),
                    std::string::npos)
              << msg;
          EXPECT_NE(msg.find(std::to_string(need)), std::string::npos) << msg;
          EXPECT_NE(msg.find(std::to_string(need - 1)), std::string::npos)
              << msg;
          EXPECT_EQ(alloc.calls, 0u);
        }
      }
    }
  }
}

TEST(LoaderWeights, MixedBF16AndF32MatricesAutoIsF32) {
  Directory mixed("tied");
  mixed.edit_tensors([](std::vector<Entry>& entries) {
    Entry& q = entry(entries, kQ);
    const std::size_t n = q.bytes.size() / 2;
    std::string f32(n * 4, '\0');
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, q.bytes.data() + i * 2, 2);
      const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
      std::memcpy(f32.data() + i * 4, &bits, 4);
    }
    q.dtype = "F32";
    q.bytes = std::move(f32);
  });
  const models::LoadedModel m =
      models::load_model(mixed.path, {.weights = models::WeightType::Auto});
  EXPECT_EQ(m.weight_type, models::WeightType::F32);
  EXPECT_EQ(m.weights.embedding.dtype(), DType::F32);

  // A vector stored as F32 does not prevent Auto from picking BF16.
  Directory vec_f32("tied");
  vec_f32.edit_tensors([](std::vector<Entry>& entries) {
    Entry& g = entry(entries, "model.norm.weight");
    const std::size_t n = g.bytes.size() / 2;
    std::string f32(n * 4, '\0');
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, g.bytes.data() + i * 2, 2);
      const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
      std::memcpy(f32.data() + i * 4, &bits, 4);
    }
    g.dtype = "F32";
    g.bytes = std::move(f32);
  });
  const models::LoadedModel m_bf16 =
      models::load_model(vec_f32.path, {.weights = models::WeightType::Auto});
  EXPECT_EQ(m_bf16.weight_type, models::WeightType::BF16);
  EXPECT_EQ(m_bf16.weights.embedding.dtype(), DType::BF16);
  EXPECT_EQ(m_bf16.weights.final_gain.dtype(), DType::F32);
}

TEST(LoaderWeights, BF16OverflowFromF32IsRefused) {
  for (const std::uint32_t bad : {0x7F7F8000u, 0xFF7F8000u}) {
    SCOPED_TRACE(bad);
    Directory dir("untied");
    dir.edit_tensors([&](std::vector<Entry>& t) {
      std::string& bytes = entry(t, kQ).bytes;
      std::memcpy(bytes.data(), &bad, 4);
    });
    try {
      models::load_model(dir.path, {.weights = models::WeightType::BF16});
      FAIL() << "expected BF16 overflow refusal";
    } catch (const ParseError& e) {
      const std::string msg = e.what();
      EXPECT_NE(msg.find(kQ), std::string::npos) << msg;
      EXPECT_NE(msg.find("overflow"), std::string::npos) << msg;
    }
  }
}

TEST(LoaderRefuses, WeightsTooLargeToQuantize) {
  for (const models::WeightType wt :
       {models::WeightType::Int8, models::WeightType::Int4}) {
    SCOPED_TRACE(models::weight_type_name(wt));
    // The largest finite value of the dtype each model is stored in.
    const auto expect_too_large = [&](const char* model, std::string largest) {
      Directory dir(model);
      dir.edit_tensors([&](std::vector<Entry>& t) {
        entry(t, kQ).bytes.replace(0, largest.size(), largest);
      });
      EXPECT_NO_THROW(models::load_model(dir.path));
      try {
        models::load_model(dir.path, {.weights = wt});
        FAIL() << "expected a refusal";
      } catch (const ParseError& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(kQ), std::string::npos) << msg;
        EXPECT_NE(msg.find("2^127"), std::string::npos) << msg;
      }
    };
    expect_too_large("tied", "\x7F\x7F");
    expect_too_large("untied", "\xFF\xFF\x7F\x7F");
  }
}

TEST(LoaderRefuses, NonFiniteWeightsForEveryType) {
  for (const models::WeightType wt :
       {models::WeightType::F32, models::WeightType::BF16,
        models::WeightType::Int8, models::WeightType::Int4}) {
    SCOPED_TRACE(models::weight_type_name(wt));
    for (const std::uint32_t bad : {0x7FC00000u, 0x7F800000u, 0xFF800000u}) {
      Directory dir("untied");
      dir.edit_tensors([&](std::vector<Entry>& t) {
        std::memcpy(entry(t, kQ).bytes.data(), &bad, 4);
      });
      try {
        models::load_model(dir.path, {.weights = wt});
        FAIL() << "expected non-finite refusal";
      } catch (const ParseError& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(kQ), std::string::npos) << msg;
        EXPECT_NE(msg.find("non-finite"), std::string::npos) << msg;
      }
    }
  }
}

TEST(LoaderDecoder, BF16MatchesF32BitsAndQuantizedIsInvariant) {
  const int saved_threads = ops::num_threads();
  struct RestoreThreads {
    int n;
    ~RestoreThreads() { ops::set_num_threads(n); }
  } restore{saved_threads};

  const auto run_chunked = [](const models::LoadedModel& m,
                              std::span<const std::int32_t> prompt,
                              std::size_t chunk, int threads) {
    ops::set_num_threads(threads);
    models::CachedDecoder dec(m.config, m.weights,
                              {.capacity = static_cast<Dim>(prompt.size()),
                               .max_chunk = static_cast<Dim>(chunk)});
    models::KvCache cache(m.config, static_cast<Dim>(prompt.size()));
    std::span<const float> logits;
    for (std::size_t pos = 0; pos < prompt.size(); pos += chunk) {
      const std::size_t n = std::min(chunk, prompt.size() - pos);
      logits = dec.prefill(cache, prompt.subspan(pos, n));
    }
    std::vector<std::uint32_t> bits(logits.size());
    std::memcpy(bits.data(), logits.data(), bits.size() * 4);
    return bits;
  };

  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  for (const char* name : kModels) {
    SCOPED_TRACE(name);
    const models::LoadedModel f32 =
        models::load_model(kTiny / name, {.weights = models::WeightType::F32});
    const models::LoadedModel bf16 =
        models::load_model(kTiny / name, {.weights = models::WeightType::BF16});
    const models::LoadedModel q8 =
        models::load_model(kTiny / name, {.weights = models::WeightType::Int8});
    const models::LoadedModel q4 =
        models::load_model(kTiny / name, {.weights = models::WeightType::Int4});

    const std::vector<std::uint32_t> ref_f32 =
        run_chunked(f32, prompt, prompt.size(), 1);
    const std::vector<std::uint32_t> ref_bf16 =
        run_chunked(bf16, prompt, prompt.size(), 1);
    const std::vector<std::uint32_t> ref_q8 =
        run_chunked(q8, prompt, prompt.size(), 1);
    const std::vector<std::uint32_t> ref_q4 =
        run_chunked(q4, prompt, prompt.size(), 1);
    if (std::string(name) == "tied") {
      EXPECT_EQ(ref_bf16, ref_f32);
    }

    for (const std::size_t chunk :
         {prompt.size(), std::size_t{3}, std::size_t{1}}) {
      for (const int threads : {1, 4}) {
        SCOPED_TRACE("chunk=" + std::to_string(chunk) +
                     " threads=" + std::to_string(threads));
        EXPECT_EQ(run_chunked(bf16, prompt, chunk, threads), ref_bf16);
        EXPECT_EQ(run_chunked(q8, prompt, chunk, threads), ref_q8);
        EXPECT_EQ(run_chunked(q4, prompt, chunk, threads), ref_q4);
      }
    }
  }
}

}  // namespace
}  // namespace forge::testing
