#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <forge/formats/convert.hpp>
#include <forge/formats/printable.hpp>
#include <forge/formats/tensor_files.hpp>
#include <forge/models/loader.hpp>
#include <forge/quant.hpp>
#include <forge/tensor.hpp>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "parallel_tasks.hpp"

namespace forge::models {

namespace detail {
// Test hook: 0 queries sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE).
std::uint64_t physical_memory_override_for_test = 0;
}  // namespace detail

namespace {

using formats::ParseError;
using formats::StoredDType;
using formats::TensorFiles;
using formats::TensorInfo;

[[noreturn]] void fail(const std::string& why) {
  throw ParseError("model: " + why);
}

std::string show(const std::vector<Dim>& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

// One tensor to convert: the file's entry and the shape it has there.
struct Source {
  const TensorInfo* info;
  std::vector<Dim> shape;  // {out, in} for a matrix, {width} for a vector
};

// Looks tensors up by name and checks them; remembers what was taken.
class Catalog {
 public:
  explicit Catalog(const TensorFiles& file) : file_(file) {}

  Source take(const std::string& name, std::vector<Dim> shape) {
    const TensorInfo* t = file_.find(name);
    if (t == nullptr) fail("tensor '" + name + "' is missing");
    if (t->shape != shape) {
      fail("tensor '" + name + "' has shape " + show(t->shape) + ", expected " +
           show(shape));
    }
    if (t->dtype != StoredDType::BF16 && t->dtype != StoredDType::F32) {
      fail("tensor '" + name + "' has dtype " +
           formats::stored_dtype_name(t->dtype) + ", expected BF16 or F32");
    }
    taken_.insert(t);
    return Source{t, std::move(shape)};
  }

  void require_all_taken() const {
    for (const TensorInfo* t : file_.tensors()) {
      if (!taken_.contains(t)) {
        fail("unexpected tensor '" + formats::printable(t->name) + "'");
      }
    }
  }

  // A tied model may still store its head. It is accepted only when it is the
  // embedding over again, byte for byte.
  void accept_duplicate(const std::string& name, const Source& original) {
    const TensorInfo* t = file_.find(name);
    if (t == nullptr) return;
    const TensorInfo& o = *original.info;
    const std::size_t size = o.byte_size();
    bool same =
        t->dtype == o.dtype && t->shape == o.shape && t->byte_size() == size;
    if (same) {
      constexpr std::size_t kChunk = std::size_t{32} << 10;
      std::vector<std::byte> a(std::min(kChunk, size));
      std::vector<std::byte> b(std::min(kChunk, size));
      for (std::size_t done = 0; done < size;) {
        const std::size_t n = std::min(kChunk, size - done);
        file_.read(*t, done, {a.data(), n});
        file_.read(o, done, {b.data(), n});
        if (std::memcmp(a.data(), b.data(), n) != 0) {
          same = false;
          break;
        }
        done += n;
      }
    }
    if (!same) {
      fail("tensor '" + name + "' differs from '" + o.name +
           "' although tie_word_embeddings is true");
    }
    taken_.insert(t);
  }

 private:
  const TensorFiles& file_;
  std::set<const TensorInfo*> taken_;
};

struct LayerSources {
  Source wq, wk, wv, wo, w_gate, w_up, w_down, g1, g2, bq, bk, bv;
};

struct Sources {
  Source embedding, final_gain;
  std::optional<Source> head;
  std::vector<LayerSources> layers;
};

Sources map_tensors(const TensorFiles& file, const formats::ModelConfig& c) {
  const Dim d = c.hidden_size;
  const Dim q = c.num_attention_heads * c.head_dim;
  const Dim kv = c.num_key_value_heads * c.head_dim;
  const Dim ffn = c.intermediate_size;
  Catalog catalog(file);
  Sources s{catalog.take("model.embed_tokens.weight", {c.vocab_size, d}),
            catalog.take("model.norm.weight", {d}),
            std::nullopt,
            {}};
  if (c.tie_word_embeddings) {
    catalog.accept_duplicate("lm_head.weight", s.embedding);
  } else {
    s.head = catalog.take("lm_head.weight", {c.vocab_size, d});
  }
  for (std::int64_t l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.";
    s.layers.push_back(
        LayerSources{catalog.take(a + "q_proj.weight", {q, d}),
                     catalog.take(a + "k_proj.weight", {kv, d}),
                     catalog.take(a + "v_proj.weight", {kv, d}),
                     catalog.take(a + "o_proj.weight", {d, q}),
                     catalog.take(p + "mlp.gate_proj.weight", {ffn, d}),
                     catalog.take(p + "mlp.up_proj.weight", {ffn, d}),
                     catalog.take(p + "mlp.down_proj.weight", {d, ffn}),
                     catalog.take(p + "input_layernorm.weight", {d}),
                     catalog.take(p + "post_attention_layernorm.weight", {d}),
                     catalog.take(a + "q_proj.bias", {q}),
                     catalog.take(a + "k_proj.bias", {kv}),
                     catalog.take(a + "v_proj.bias", {kv})});
  }
  catalog.require_all_taken();
  return s;
}

void validate_weight_type(WeightType type) {
  switch (type) {
    case WeightType::Auto:
    case WeightType::F32:
    case WeightType::BF16:
    case WeightType::Int8:
    case WeightType::Int4:
      return;
  }
  throw std::invalid_argument("load_model: unknown weight type");
}

WeightType resolve_weight_type(WeightType asked, const Sources& s) {
  if (asked != WeightType::Auto) return asked;
  const auto is_bf16 = [](const Source& src) {
    return src.info->dtype == StoredDType::BF16;
  };
  if (!is_bf16(s.embedding)) return WeightType::F32;
  if (s.head && !is_bf16(*s.head)) return WeightType::F32;
  for (const LayerSources& l : s.layers) {
    for (const Source* m :
         {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down}) {
      if (!is_bf16(*m)) return WeightType::F32;
    }
  }
  return WeightType::BF16;
}

// The bytes of every tensor as it will be held. Nothing overflows:
// parse_model_config stops at 2^40 weights, and padding to whole blocks takes
// at most 2176 bytes for one of them.
std::uint64_t required_weight_bytes(const DecoderConfig& c, WeightType type) {
  const Dim d = c.d_model;
  const Dim q = c.heads * c.d_head;
  const Dim kv = c.kv_heads * c.d_head;
  const auto matrix = [&](MatrixRole role, Dim in, Dim out) {
    return static_cast<std::uint64_t>(
        quant::matrix_bytes(matrix_dtype(type, role), in, out));
  };
  const std::uint64_t vectors =
      static_cast<std::uint64_t>(2 * d + q + 2 * kv) * sizeof(float);
  const std::uint64_t layer =
      matrix(MatrixRole::Q, d, q) + matrix(MatrixRole::K, d, kv) +
      matrix(MatrixRole::V, d, kv) + matrix(MatrixRole::O, q, d) +
      matrix(MatrixRole::Gate, d, c.ffn) + matrix(MatrixRole::Up, d, c.ffn) +
      matrix(MatrixRole::Down, c.ffn, d) + vectors;
  return matrix(MatrixRole::Token, d, c.vocab) +
         (c.tied_embeddings ? 0 : matrix(MatrixRole::Head, d, c.vocab)) +
         static_cast<std::uint64_t>(d) * sizeof(float) +
         static_cast<std::uint64_t>(c.layers) * layer;
}

std::uint64_t physical_memory_bytes() {
  if (detail::physical_memory_override_for_test != 0) {
    return detail::physical_memory_override_for_test;
  }
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page = ::sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page <= 0) return 0;
  return static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page);
}

// Fails early, with a plain message, on a model that cannot fit. A model that
// passes may still not fit: how much memory is free is not looked at.
void require_memory(const DecoderConfig& c, WeightType type) {
  const std::uint64_t have = physical_memory_bytes();
  if (have == 0) return;  // unknown: let allocation decide
  const std::uint64_t need = required_weight_bytes(c, type);
  if (need > have) {
    throw std::runtime_error(
        "model: the " + std::string(weight_type_name(type)) + " weights need " +
        std::to_string(need) + " bytes, more than the physical memory of " +
        std::to_string(have) + " bytes");
  }
}

// --- conversion -------------------------------------------------------------

struct Task {
  const Source* source;
  void* out;
  DType dst_dtype;
  Dim row_begin, row_end;  // source rows; unused for a vector
};

struct Buffer {
  std::vector<std::byte> raw;
  std::vector<float> f32;
};

void require_finite(const TensorInfo& info, std::span<const std::byte> bytes) {
  if (info.dtype == StoredDType::BF16) {
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, bytes.data() + i, sizeof(bits));
      if ((bits & 0x7F80u) == 0x7F80u) {
        fail("tensor '" + formats::printable(info.name) +
             "' has a non-finite value");
      }
    }
    return;
  }
  for (std::size_t i = 0; i < bytes.size(); i += 4) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, bytes.data() + i, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
      fail("tensor '" + formats::printable(info.name) +
           "' has a non-finite value");
    }
  }
}

std::size_t task_elements(const Task& t) {
  const Source& s = *t.source;
  if (s.shape.size() == 1) return static_cast<std::size_t>(s.shape[0]);
  return static_cast<std::size_t>(t.row_end - t.row_begin) *
         static_cast<std::size_t>(s.shape[1]);
}

std::size_t task_buffer_bytes(const Task& t) {
  return task_elements(t) * formats::stored_dtype_size(t.source->info->dtype);
}

std::size_t task_f32_count(const Task& t) {
  return is_block_dtype(t.dst_dtype) ? task_elements(t) : 0;
}

void run_task(const TensorFiles& file, const Task& t, Buffer& buf) {
  const Source& s = *t.source;
  const auto total = static_cast<std::size_t>(forge::numel(s.shape));
  const std::size_t elem = formats::stored_dtype_size(s.info->dtype);
  if (s.shape.size() == 1) {
    const std::span<std::byte> whole(buf.raw.data(), total * elem);
    file.read(*s.info, 0, whole);
    require_finite(*s.info, whole);
    formats::convert_to_f32(s.info->dtype, whole,
                            {static_cast<float*>(t.out), total});
    return;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(s.shape[1]) * elem;
  const std::size_t begin = static_cast<std::size_t>(t.row_begin) * row_bytes;
  const std::size_t count =
      static_cast<std::size_t>(t.row_end - t.row_begin) * row_bytes;
  const std::span<std::byte> slice(buf.raw.data(), count);
  file.read(*s.info, begin, slice);
  require_finite(*s.info, slice);
  if (t.dst_dtype == DType::F32) {
    formats::transpose_rows_to_f32(s.info->dtype, slice, s.shape[0], s.shape[1],
                                   t.row_begin, t.row_end,
                                   {static_cast<float*>(t.out), total});
  } else if (t.dst_dtype == DType::BF16) {
    try {
      formats::transpose_rows_to_bf16(
          s.info->dtype, slice, s.shape[0], s.shape[1], t.row_begin, t.row_end,
          {static_cast<std::uint16_t*>(t.out), total});
    } catch (const std::overflow_error&) {
      fail("tensor '" + formats::printable(s.info->name) +
           "' has a value that overflows BF16");
    }
  } else {
    const std::size_t elems =
        static_cast<std::size_t>(t.row_end - t.row_begin) *
        static_cast<std::size_t>(s.shape[1]);
    const std::span<float> widened(buf.f32.data(), elems);
    formats::convert_to_f32(s.info->dtype, slice, widened);
    try {
      quant::quantize_outputs(t.dst_dtype, widened, s.shape[1], s.shape[0],
                              t.row_begin, t.row_end,
                              static_cast<std::byte*>(t.out));
    } catch (const std::invalid_argument& e) {
      fail("tensor '" + formats::printable(s.info->name) + "': " + e.what());
    }
  }
}

// Allocates the destination of `s` and queues its conversion.
Tensor convert_later(const Source& s, DType dst_dtype, Allocator* allocator,
                     std::vector<Task>& tasks) {
  std::vector<Dim> sizes = s.shape;
  if (sizes.size() == 2) std::swap(sizes[0], sizes[1]);
  Tensor out = Tensor::empty(std::move(sizes), dst_dtype, allocator);
  void* data = out.data();
  if (s.shape.size() == 1) {
    tasks.push_back(Task{&s, data, dst_dtype, 0, 0});
    return out;
  }
  // About 256k elements a task, aligned to transpose blocks (32) or
  // quantization panels (64).
  constexpr Dim kElements = Dim{1} << 18;
  const Dim rows = s.shape[0];
  const Dim align = is_block_dtype(dst_dtype) ? quant::kPanelOut : 32;
  const Dim step = std::max<Dim>(align, kElements / s.shape[1] / align * align);
  for (Dim r = 0; r < rows; r += step) {
    tasks.push_back(Task{&s, data, dst_dtype, r, std::min(rows, r + step)});
  }
  return out;
}

void run_tasks(const TensorFiles& file, const std::vector<Task>& tasks,
               int threads) {
  if (tasks.empty()) return;
  std::size_t max_buf = 0;
  std::size_t max_f32 = 0;
  for (const Task& t : tasks) {
    max_buf = std::max(max_buf, task_buffer_bytes(t));
    max_f32 = std::max(max_f32, task_f32_count(t));
  }
  const std::size_t workers =
      std::min<std::size_t>(static_cast<std::size_t>(threads), tasks.size());
  // Pre-allocate before run_parallel so worker threads never allocate and the
  // total allocation count stays independent of thread scheduling.
  std::vector<Buffer> pool(workers);
  for (Buffer& b : pool) {
    b.raw.resize(max_buf);
    b.f32.resize(max_f32);
  }
  std::mutex pool_mutex;
  struct Lease {
    std::mutex& mutex;
    std::vector<Buffer>& pool;
    Buffer buf;
    Lease(std::mutex& m, std::vector<Buffer>& p) : mutex(m), pool(p) {
      const std::lock_guard lock(mutex);
      buf = std::move(pool.back());
      pool.pop_back();
    }
    ~Lease() {
      const std::lock_guard lock(mutex);
      pool.push_back(std::move(buf));
    }
  };
  detail::run_parallel(tasks.size(), threads, [&](std::size_t i) {
    Lease lease(pool_mutex, pool);
    run_task(file, tasks[i], lease.buf);
  });
}

bool file_exists(const std::filesystem::path& path) {
  std::error_code ec;
  const bool found = std::filesystem::exists(path, ec);
  if (ec) {
    fail("cannot examine '" + formats::printable(path.filename().string()) +
         "': " + ec.message());
  }
  return found;
}

int thread_count(int asked) {
  if (asked > 0) return std::min(asked, 64);
  const unsigned hardware = std::thread::hardware_concurrency();
  return static_cast<int>(std::clamp(hardware, 1u, 8u));
}

DecoderWeights convert_all(const TensorFiles& file, const Sources& s,
                           WeightType type, const LoadOptions& options) {
  Allocator* a = options.allocator;
  std::vector<Task> tasks;
  const auto mat = [&](const Source& source, MatrixRole role) {
    return convert_later(source, matrix_dtype(type, role), a, tasks);
  };
  const auto vec = [&](const Source& source) {
    return convert_later(source, DType::F32, a, tasks);
  };
  Tensor embedding = mat(s.embedding, MatrixRole::Token);
  std::vector<DecoderLayerWeights> layers;
  layers.reserve(s.layers.size());
  for (const LayerSources& l : s.layers) {
    layers.push_back(DecoderLayerWeights{
        mat(l.wq, MatrixRole::Q), mat(l.wk, MatrixRole::K),
        mat(l.wv, MatrixRole::V), mat(l.wo, MatrixRole::O),
        mat(l.w_gate, MatrixRole::Gate), mat(l.w_up, MatrixRole::Up),
        mat(l.w_down, MatrixRole::Down), vec(l.g1), vec(l.g2), vec(l.bq),
        vec(l.bk), vec(l.bv)});
  }
  DecoderWeights weights{std::move(embedding), std::move(layers),
                         vec(s.final_gain)};
  if (s.head) weights.head = mat(*s.head, MatrixRole::Head);
  run_tasks(file, tasks, thread_count(options.threads));
  return weights;
}

}  // namespace

const std::vector<std::int64_t>& LoadedModel::eos_token_ids() const {
  if (generation && !generation->eos_token_ids.empty()) {
    return generation->eos_token_ids;
  }
  return model_config.eos_token_ids;
}

LoadedModel load_model(const std::filesystem::path& dir,
                       const LoadOptions& options) {
  if (options.threads < 0) {
    throw std::invalid_argument("load_model: threads must not be negative");
  }
  validate_weight_type(options.weights);
  formats::ModelConfig c = formats::load_model_config(dir / "config.json");
  std::optional<formats::GenerationConfig> generation;
  const std::filesystem::path generation_path = dir / "generation_config.json";
  if (file_exists(generation_path)) {
    generation = formats::load_generation_config(generation_path);
  }

  const DecoderConfig config{c.vocab_size,          c.hidden_size,
                             c.num_hidden_layers,   c.num_attention_heads,
                             c.num_key_value_heads, c.head_dim,
                             c.intermediate_size,   c.max_position_embeddings,
                             c.rms_norm_eps,        c.rope_theta,
                             c.tie_word_embeddings};
  validate_decoder_config(config);

  // When the type is known up front, refuse before opening the weight files.
  if (options.weights != WeightType::Auto) {
    require_memory(config, options.weights);
  }

  // Every tensor is checked before the first one is allocated. The files stay
  // open only in this block.
  WeightType resolved = options.weights;
  DecoderWeights weights = [&] {
    const TensorFiles file = TensorFiles::open(dir);
    const Sources sources = map_tensors(file, c);
    resolved = resolve_weight_type(options.weights, sources);
    if (options.weights == WeightType::Auto) {
      require_memory(config, resolved);
    }
    return convert_all(file, sources, resolved, options);
  }();
  validate_decoder_weights(config, weights);

  return LoadedModel{config, std::move(weights), std::move(c),
                     std::move(generation), resolved};
}

}  // namespace forge::models
