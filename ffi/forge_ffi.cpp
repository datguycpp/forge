// forge_ffi.cpp — the C ABI translation layer (ADR 0007, ADR 0017).
//
// Every exported function that returns a status runs its body inside guard():
// nothing thrown inside it may unwind into the caller. A call checks everything
// it can refuse before it changes anything, and writes its out parameters only
// when nothing can fail any more.
#include "forge_ffi.h"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <forge/accelerators/backend.hpp>
#include <forge/accelerators/metal.hpp>
#include <forge/formats/json.hpp>
#include <forge/models/generation_defaults.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/loader.hpp>
#include <forge/models/sequence_runner.hpp>
#include <forge/sampling.hpp>
#include <forge/shape.hpp>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The layout both languages rely on; the Rust crate asserts the same numbers.
static_assert(sizeof(forge_view_t) == 40);
static_assert(offsetof(forge_view_t, data) == 0);
static_assert(offsetof(forge_view_t, shape) == 8);
static_assert(offsetof(forge_view_t, strides) == 16);
static_assert(offsetof(forge_view_t, dtype_code) == 24);
static_assert(offsetof(forge_view_t, rank) == 28);
static_assert(offsetof(forge_view_t, byte_len) == 32);
static_assert(sizeof(forge_loan_t) == 16);
static_assert(offsetof(forge_loan_t, session_id) == 0);
static_assert(offsetof(forge_loan_t, generation) == 8);
static_assert(sizeof(forge_sampling_t) == 32);
static_assert(offsetof(forge_sampling_t, temperature) == 0);
static_assert(offsetof(forge_sampling_t, top_k) == 4);
static_assert(offsetof(forge_sampling_t, top_p) == 8);
static_assert(offsetof(forge_sampling_t, repetition_penalty) == 12);
static_assert(offsetof(forge_sampling_t, greedy) == 16);
static_assert(offsetof(forge_sampling_t, reserved) == 20);
static_assert(offsetof(forge_sampling_t, seed) == 24);
static_assert(sizeof(forge_model_info_t) == 96);
static_assert(offsetof(forge_model_info_t, vocab_size) == 0);
static_assert(offsetof(forge_model_info_t, max_positions) == 8);
static_assert(offsetof(forge_model_info_t, weight_bytes) == 16);
static_assert(offsetof(forge_model_info_t, stop_ids) == 24);
static_assert(offsetof(forge_model_info_t, stop_id_count) == 32);
static_assert(offsetof(forge_model_info_t, sampling) == 40);
static_assert(offsetof(forge_model_info_t, backend) == 72);
static_assert(offsetof(forge_model_info_t, weights) == 76);
static_assert(offsetof(forge_model_info_t, device_name) == 80);
static_assert(offsetof(forge_model_info_t, fallback_reason) == 88);
static_assert(sizeof(forge_session_stats_t) == 48);
static_assert(offsetof(forge_session_stats_t, state_bytes) == 0);
static_assert(offsetof(forge_session_stats_t, weight_bytes_shared) == 8);
static_assert(offsetof(forge_session_stats_t, weight_bytes_copied) == 16);
static_assert(offsetof(forge_session_stats_t, gpu_command_buffers) == 24);
static_assert(offsetof(forge_session_stats_t, gpu_dispatches) == 32);
static_assert(offsetof(forge_session_stats_t, gpu_seconds) == 40);
static_assert(sizeof(forge_session_options_t) == 48);
static_assert(offsetof(forge_session_options_t, capacity) == 0);
static_assert(offsetof(forge_session_options_t, max_chunk) == 8);
static_assert(offsetof(forge_session_options_t, sampling) == 16);

namespace {

namespace accelerators = forge::accelerators;
namespace metal = forge::metal;
namespace models = forge::models;
namespace sampling = forge::sampling;

// The last-error slot is a fixed buffer, not a std::string: assigning a string
// can allocate and throw, and the error path must never fail.
constexpr std::size_t kErrorCap = 1024;
thread_local char g_last_error[kErrorCap] = "";

void set_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// A message longer than the buffer is cut before the UTF-8 character that does
// not fit whole.
void set_error(const char* fmt, ...) {
  g_last_error[0] = '\0';
  va_list args;
  va_start(args, fmt);
  const int wanted =
      std::vsnprintf(g_last_error, sizeof(g_last_error), fmt, args);
  va_end(args);
  if (wanted < static_cast<int>(kErrorCap)) return;
  std::size_t lead = kErrorCap - 2;
  while (lead > 0 &&
         (static_cast<unsigned char>(g_last_error[lead]) & 0xC0) == 0x80) {
    --lead;
  }
  const auto byte = static_cast<unsigned char>(g_last_error[lead]);
  const std::size_t length = byte >= 0xF0   ? 4
                             : byte >= 0xE0 ? 3
                             : byte >= 0xC0 ? 2
                                            : 1;
  if (lead + length > kErrorCap - 1) g_last_error[lead] = '\0';
}

// The single boundary guard. Runs `body` and converts whatever it throws into a
// status code and a last_error message; nothing escapes. The handlers format
// into the fixed buffer, so they cannot fail in turn.
template <typename Body>
forge_status guard(const char* where, Body&& body) noexcept {
  const auto report = [where](forge_status status, const char* what) {
    set_error("%s: %s", where, what);
    return status;
  };
  try {
    const forge_status status = body();
    if (status == FORGE_OK) g_last_error[0] = '\0';
    return status;
  } catch (const std::bad_alloc&) {
    return report(FORGE_OOM, "out of memory");
  } catch (const metal::Unavailable& e) {
    return report(FORGE_UNAVAILABLE, e.what());
  } catch (const metal::ShaderError& e) {
    return report(FORGE_UNAVAILABLE, e.what());
  } catch (const metal::DeviceError& e) {
    return report(FORGE_RUNTIME, e.what());
  } catch (const forge::formats::ParseError& e) {
    return report(FORGE_BAD_MODEL, e.what());
  } catch (const models::KvCacheOverflow& e) {
    return report(FORGE_CAPACITY, e.what());
  } catch (const std::invalid_argument& e) {
    return report(FORGE_INVALID_ARG, e.what());
  } catch (const std::overflow_error& e) {
    return report(FORGE_INVALID_ARG, e.what());
  } catch (const std::exception& e) {
    return report(FORGE_RUNTIME, e.what());
  } catch (...) {
    return report(FORGE_RUNTIME, "unknown exception");
  }
}

forge_status refuse(forge_status status, const char* where, const char* why) {
  set_error("%s: %s", where, why);
  return status;
}

forge_status null_argument(const char* where) {
  return refuse(FORGE_INVALID_ARG, where, "null argument");
}

// dtype table: F32 = 1 (ADR 0007 §3). Additive per the surface-growth rule.
constexpr uint32_t kDtypeF32 = 1;
constexpr uint64_t kF32Bytes = 4;
// Largest rank a view may carry (forge_ffi.h: 1 <= rank <= 8).
constexpr uint32_t kMaxRank = 8;

// Validates a view against ADR 0007 §7b: required_elements(shape, strides)
// must fit in byte_len / 4. It allocates the shape/stride vectors (bad_alloc
// maps to FORGE_OOM in guard()) and lets the shape helper's overflow_error
// through (guard() maps it to FORGE_INVALID_ARG).
forge_status check_view(const char* where, const forge_view_t& v) {
  if (v.dtype_code != kDtypeF32) {
    set_error("%s: unsupported dtype_code %u (F32 = 1)", where, v.dtype_code);
    return FORGE_INVALID_ARG;
  }
  if (v.rank == 0 || v.rank > kMaxRank) {
    set_error("%s: rank must be in [1, %u], got %u", where, kMaxRank, v.rank);
    return FORGE_INVALID_ARG;
  }
  if (v.data == nullptr || v.shape == nullptr || v.strides == nullptr) {
    return refuse(FORGE_INVALID_ARG, where, "view pointers must be non-null");
  }
  const std::vector<forge::Dim> sizes(v.shape, v.shape + v.rank);
  const std::vector<forge::Dim> strides(v.strides, v.strides + v.rank);
  for (uint32_t i = 0; i < v.rank; ++i) {
    if (sizes[i] < 0 || strides[i] < 0) {
      set_error("%s: negative shape/stride at dim %u", where, i);
      return FORGE_INVALID_ARG;
    }
  }
  // Overflow-safe span, shared with the vector reader. The element count is the
  // product of the shape in dimension order (shape.hpp numel): an overflow
  // before the first zero dimension rejects the view, and a zero-size view
  // that gets through gives 0 and fits any byte_len.
  const forge::Dim needed = forge::required_elements(sizes, strides);
  // byte_len is unsigned and is compared unsigned: a value above INT64_MAX is
  // a large buffer, not a negative one.
  const uint64_t needed_u = static_cast<uint64_t>(needed);
  const uint64_t max_elems = v.byte_len / kF32Bytes;
  if (needed_u > max_elems) {
    set_error(
        "%s: view requires %llu elements but byte_len %llu holds %llu elements",
        where, static_cast<unsigned long long>(needed_u),
        static_cast<unsigned long long>(v.byte_len),
        static_cast<unsigned long long>(max_elems));
    return FORGE_INVALID_ARG;
  }
  return FORGE_OK;
}

forge_sampling_t to_c(const sampling::SamplingParams& p) {
  return forge_sampling_t{
      p.temperature,      p.top_k, p.top_p, p.repetition_penalty,
      p.greedy ? 1u : 0u, 0,       0};
}

// The sampler checks the ranges; the two integer fields are checked here.
sampling::Sampler make_sampler(forge::Dim vocab, const forge_sampling_t& s) {
  if (s.greedy > 1) throw std::invalid_argument("sampling: greedy must be 0/1");
  if (s.reserved != 0) {
    throw std::invalid_argument("sampling: reserved must be 0");
  }
  // load_model keeps the vocabulary within int32.
  return sampling::Sampler(
      static_cast<std::int32_t>(vocab),
      {s.temperature, s.top_k, s.top_p, s.repetition_penalty, s.greedy == 1},
      s.seed);
}

// Everything of a loaded model; immutable, shared by the handle and sessions.
struct ModelState {
  ModelState(accelerators::OpenedEngine&& opened, models::LoadedModel&& m)
      : engine(std::move(opened.engine)),
        device_name(engine->device_name()),
        fallback_reason(std::move(opened.fallback_reason)),
        loaded(std::move(m)) {
    const forge::Dim vocab = loaded.config.vocab;
    for (const std::int64_t id : models::generation_stop_ids(loaded)) {
      if (id >= 0 && id < vocab) {
        stop_ids.push_back(static_cast<std::int32_t>(id));
      }
    }
  }

  // Declared before loaded so the weights are destroyed before their engine.
  std::shared_ptr<accelerators::Engine> engine;
  std::string device_name;
  std::string fallback_reason;
  models::LoadedModel loaded;
  std::vector<std::int32_t> stop_ids;  // those inside the vocabulary
};

models::RunnerOptions runner_options(const forge_session_options_t& o) {
  if (o.max_chunk < 0) {
    throw std::invalid_argument("options: max_chunk must not be negative");
  }
  models::RunnerOptions out;
  out.capacity = o.capacity;
  out.max_chunk = o.max_chunk;
  return out;
}

std::atomic<std::uint64_t> g_next_session_id{1};

}  // namespace

struct forge_model_t {
  std::shared_ptr<const ModelState> state;
};

struct forge_cancel_t {
  std::atomic<bool> flag{false};
};

struct forge_session_t {
  forge_session_t(std::shared_ptr<const ModelState> m,
                  const forge_session_options_t& o)
      : model(std::move(m)),
        runner(model->engine->make_runner(
            model->loaded.config, model->loaded.weights, runner_options(o))),
        sampler(make_sampler(model->loaded.config.vocab, o.sampling)) {
    ids.reserve(static_cast<std::size_t>(o.capacity));
  }

  // Declared before runner so the runner is destroyed before the weights.
  std::shared_ptr<const ModelState> model;
  std::unique_ptr<models::SequenceRunner> runner;
  sampling::Sampler sampler;
  std::vector<std::int32_t> ids;  // as long as the runner between calls
  const float* logits = nullptr;  // in the runner; nullptr: none
  const std::int64_t shape[1] = {model->loaded.config.vocab};
  const std::int64_t strides[1] = {1};
  const std::uint64_t id = g_next_session_id.fetch_add(1);
  std::uint64_t next_generation = 1;
  std::uint64_t outstanding = 0;  // generation of the live loan; 0: none
  std::uint64_t consumed = 0;     // generation consumed last; 0: none
};

namespace {

forge_status check_loan(const char* where, const forge_session_t& s,
                        forge_loan_t loan) {
  const auto u = [](std::uint64_t x) {
    return static_cast<unsigned long long>(x);
  };
  if (loan.session_id != s.id) {
    set_error(
        "%s: stale loan: generation %llu of session %llu is not from this "
        "session (%llu)",
        where, u(loan.generation), u(loan.session_id), u(s.id));
    return FORGE_STALE_LOAN;
  }
  if (loan.generation != 0 && loan.generation == s.outstanding) return FORGE_OK;
  if (loan.generation != 0 && loan.generation == s.consumed) {
    set_error("%s: stale loan: already consumed (generation %llu)", where,
              u(loan.generation));
  } else {
    set_error(
        "%s: stale loan: generation %llu invalidated (session generation %llu)",
        where, u(loan.generation), u(s.next_generation - 1));
  }
  return FORGE_STALE_LOAN;
}

forge_status append(const char* where, forge_session_t* s,
                    const std::int32_t* ids, std::uint64_t count,
                    const forge_cancel_t* cancel) {
  if (s == nullptr || ids == nullptr) return null_argument(where);
  if (count == 0) return refuse(FORGE_INVALID_ARG, where, "no ids");
  const forge::Dim length = s->runner->length();
  const forge::Dim room = s->runner->capacity() - length;
  if (count > static_cast<std::uint64_t>(room)) {
    set_error("%s: %llu ids do not fit: %lld of %lld positions are used", where,
              static_cast<unsigned long long>(count),
              static_cast<long long>(length),
              static_cast<long long>(s->runner->capacity()));
    return FORGE_CAPACITY;
  }
  const forge::Dim vocab = s->model->loaded.config.vocab;
  for (std::uint64_t i = 0; i < count; ++i) {
    if (ids[i] < 0 || ids[i] >= vocab) {
      set_error("%s: ids[%llu] = %d is outside the vocabulary", where,
                static_cast<unsigned long long>(i), ids[i]);
      return FORGE_INVALID_ARG;
    }
  }

  s->logits = nullptr;
  s->outstanding = 0;
  // However the runner leaves (including exceptions), the ids follow what it
  // kept. They were reserved for the whole capacity, so this cannot fail.
  struct Follow {
    forge_session_t& s;
    const std::int32_t* ids;
    forge::Dim before;
    ~Follow() {
      const forge::Dim after = s.runner->length();
      if (after > before) {
        s.ids.insert(s.ids.end(), ids, ids + (after - before));
      }
    }
  } follow{*s, ids, length};
  const std::span<const float> logits =
      s->runner->append({ids, static_cast<std::size_t>(count)},
                        cancel == nullptr ? nullptr : &cancel->flag);
  if (logits.empty()) return refuse(FORGE_CANCELLED, where, "cancelled");
  s->logits = logits.data();
  return FORGE_OK;
}

}  // namespace

extern "C" {

const char* forge_last_error(void) { return g_last_error; }

forge_status forge_view_check(const forge_view_t* view) {
  const char* const where = "forge_view_check";
  return guard(where, [&] {
    if (view == nullptr) return null_argument(where);
    return check_view(where, *view);
  });
}

forge_status forge_model_load(const char* dir, uint32_t backend,
                              uint32_t weights, forge_model_t** out) {
  const char* const where = "forge_model_load";
  return guard(where, [&] {
    if (dir == nullptr || out == nullptr) return null_argument(where);
    accelerators::BackendChoice choice = accelerators::BackendChoice::Auto;
    switch (backend) {
      case FORGE_BACKEND_AUTO:
        choice = accelerators::BackendChoice::Auto;
        break;
      case FORGE_BACKEND_CPU:
        choice = accelerators::BackendChoice::Cpu;
        break;
      case FORGE_BACKEND_METAL:
        choice = accelerators::BackendChoice::Metal;
        break;
      default:
        set_error("%s: unknown backend %u", where, backend);
        return FORGE_INVALID_ARG;
    }
    models::WeightType weight_type = models::WeightType::Auto;
    switch (weights) {
      case FORGE_WEIGHTS_AUTO:
        weight_type = models::WeightType::Auto;
        break;
      case FORGE_WEIGHTS_F32:
        weight_type = models::WeightType::F32;
        break;
      case FORGE_WEIGHTS_BF16:
        weight_type = models::WeightType::BF16;
        break;
      case FORGE_WEIGHTS_INT8:
        weight_type = models::WeightType::Int8;
        break;
      case FORGE_WEIGHTS_INT4:
        weight_type = models::WeightType::Int4;
        break;
      default:
        set_error("%s: unknown weights %u", where, weights);
        return FORGE_INVALID_ARG;
    }
    // Opened before any file is read so an unusable Metal request fails at
    // once; declared before loaded so it outlives the weights on error too.
    accelerators::OpenedEngine opened = accelerators::open_engine(choice);
    // Stays while `opened` is moved from: the weights need their allocator.
    const std::shared_ptr<accelerators::Engine> weights_owner = opened.engine;
    // An empty path would read the current directory.
    if (*dir == '\0') {
      return refuse(FORGE_BAD_MODEL, where, "no model directory given");
    }
    auto handle = std::make_unique<forge_model_t>();
    try {
      models::LoadOptions load;
      load.allocator = opened.engine->weight_allocator();
      load.weights = weight_type;
      models::LoadedModel loaded =
          models::load_model(std::filesystem::path(dir), load);
      accelerators::settle_engine(opened, choice, loaded.config);
      handle->state = std::make_shared<const ModelState>(std::move(opened),
                                                         std::move(loaded));
    } catch (const std::invalid_argument& e) {
      // A shape the decoder cannot run: the files are at fault.
      return refuse(FORGE_BAD_MODEL, where, e.what());
    }
    *out = handle.release();
    return FORGE_OK;
  });
}

forge_status forge_model_info(const forge_model_t* model,
                              forge_model_info_t* out) {
  const char* const where = "forge_model_info";
  return guard(where, [&] {
    if (model == nullptr || out == nullptr) return null_argument(where);
    const ModelState& m = *model->state;
    static constexpr std::int32_t kNoIds = 0;
    forge_model_info_t info{};
    info.vocab_size = m.loaded.config.vocab;
    info.max_positions = m.loaded.config.max_positions;
    info.weight_bytes =
        static_cast<std::uint64_t>(models::weight_bytes(m.loaded.weights));
    info.stop_ids = m.stop_ids.empty() ? &kNoIds : m.stop_ids.data();
    info.stop_id_count = m.stop_ids.size();
    info.sampling =
        to_c(models::generation_sampling_defaults(m.loaded.generation));
    info.backend = m.engine->backend() == accelerators::Backend::Metal
                       ? FORGE_BACKEND_METAL
                       : FORGE_BACKEND_CPU;
    switch (m.loaded.weight_type) {
      case models::WeightType::F32:
        info.weights = FORGE_WEIGHTS_F32;
        break;
      case models::WeightType::BF16:
        info.weights = FORGE_WEIGHTS_BF16;
        break;
      case models::WeightType::Int8:
        info.weights = FORGE_WEIGHTS_INT8;
        break;
      case models::WeightType::Int4:
        info.weights = FORGE_WEIGHTS_INT4;
        break;
      case models::WeightType::Auto:
        return refuse(FORGE_RUNTIME, where, "unresolved weight type");
    }
    info.device_name = m.device_name.c_str();
    info.fallback_reason = m.fallback_reason.c_str();
    *out = info;
    return FORGE_OK;
  });
}

forge_status forge_model_free(forge_model_t* model) {
  const char* const where = "forge_model_free";
  return guard(where, [&] {
    if (model == nullptr) return null_argument(where);
    delete model;
    return FORGE_OK;
  });
}

forge_status forge_session_bytes(const forge_model_t* model,
                                 const forge_session_options_t* options,
                                 uint64_t* out) {
  const char* const where = "forge_session_bytes";
  return guard(where, [&] {
    if (model == nullptr || options == nullptr || out == nullptr) {
      return null_argument(where);
    }
    *out = static_cast<std::uint64_t>(model->state->engine->runner_bytes(
        model->state->loaded.config, runner_options(*options)));
    return FORGE_OK;
  });
}

forge_status forge_session_create(const forge_model_t* model,
                                  const forge_session_options_t* options,
                                  forge_session_t** out) {
  const char* const where = "forge_session_create";
  return guard(where, [&] {
    if (model == nullptr || options == nullptr || out == nullptr) {
      return null_argument(where);
    }
    *out = new forge_session_t(model->state, *options);
    return FORGE_OK;
  });
}

forge_status forge_session_free(forge_session_t* session) {
  const char* const where = "forge_session_free";
  return guard(where, [&] {
    if (session == nullptr) return null_argument(where);
    delete session;
    return FORGE_OK;
  });
}

forge_status forge_session_stats(const forge_session_t* session,
                                 forge_session_stats_t* out) {
  const char* const where = "forge_session_stats";
  return guard(where, [&] {
    if (session == nullptr || out == nullptr) return null_argument(where);
    const models::RunnerStats st = session->runner->stats();
    *out = forge_session_stats_t{st.state_bytes,         st.weight_bytes_shared,
                                 st.weight_bytes_copied, st.gpu_command_buffers,
                                 st.gpu_dispatches,      st.gpu_seconds};
    return FORGE_OK;
  });
}

forge_status forge_session_length(const forge_session_t* session,
                                  int64_t* out) {
  const char* const where = "forge_session_length";
  return guard(where, [&] {
    if (session == nullptr || out == nullptr) return null_argument(where);
    *out = session->runner->length();
    return FORGE_OK;
  });
}

forge_status forge_session_truncate(forge_session_t* session, int64_t length) {
  const char* const where = "forge_session_truncate";
  return guard(where, [&] {
    if (session == nullptr) return null_argument(where);
    // Throws, changing nothing, for a length it cannot keep.
    session->runner->truncate(length);
    session->ids.resize(static_cast<std::size_t>(length));
    session->logits = nullptr;
    session->outstanding = 0;
    return FORGE_OK;
  });
}

forge_status forge_session_set_sampling(forge_session_t* session,
                                        const forge_sampling_t* params) {
  const char* const where = "forge_session_set_sampling";
  return guard(where, [&] {
    if (session == nullptr || params == nullptr) return null_argument(where);
    session->sampler =
        make_sampler(session->model->loaded.config.vocab, *params);
    return FORGE_OK;
  });
}

forge_status forge_session_prefill(forge_session_t* session, const int32_t* ids,
                                   uint64_t count,
                                   const forge_cancel_t* cancel) {
  const char* const where = "forge_session_prefill";
  return guard(where,
               [&] { return append(where, session, ids, count, cancel); });
}

forge_status forge_session_decode(forge_session_t* session, int32_t id,
                                  const forge_cancel_t* cancel) {
  const char* const where = "forge_session_decode";
  return guard(where, [&] { return append(where, session, &id, 1, cancel); });
}

forge_status forge_session_logits(forge_session_t* session, forge_loan_t* loan,
                                  forge_view_t* view) {
  const char* const where = "forge_session_logits";
  return guard(where, [&] {
    if (session == nullptr || loan == nullptr || view == nullptr) {
      return null_argument(where);
    }
    if (session->logits == nullptr) {
      return refuse(FORGE_INVALID_ARG, where, "the session has no logits");
    }
    const std::uint64_t generation = session->next_generation++;
    session->outstanding = generation;
    *loan = forge_loan_t{session->id, generation};
    *view =
        forge_view_t{session->logits,
                     session->shape,
                     session->strides,
                     kDtypeF32,
                     1,
                     static_cast<std::uint64_t>(session->shape[0]) * kF32Bytes};
    return FORGE_OK;
  });
}

forge_status forge_loan_consume(forge_session_t* session, forge_loan_t loan) {
  const char* const where = "forge_loan_consume";
  return guard(where, [&] {
    if (session == nullptr) return null_argument(where);
    if (const forge_status st = check_loan(where, *session, loan);
        st != FORGE_OK) {
      return st;
    }
    session->consumed = loan.generation;
    session->outstanding = 0;
    return FORGE_OK;
  });
}

forge_status forge_session_sample(forge_session_t* session, forge_loan_t loan,
                                  int32_t* out_id) {
  const char* const where = "forge_session_sample";
  return guard(where, [&] {
    if (session == nullptr || out_id == nullptr) return null_argument(where);
    if (const forge_status st = check_loan(where, *session, loan);
        st != FORGE_OK) {
      return st;
    }
    std::int32_t id = 0;
    try {
      id = session->sampler.sample(
          {session->logits, static_cast<std::size_t>(session->shape[0])},
          session->ids);
    } catch (const std::invalid_argument& e) {
      // Sizes and ids are the session's own: only the logits can be at fault
      // (NaN, or nothing but -Inf), and that is not the caller's doing.
      return refuse(FORGE_RUNTIME, where, e.what());
    }
    session->consumed = loan.generation;
    session->outstanding = 0;
    *out_id = id;
    return FORGE_OK;
  });
}

forge_status forge_cancel_create(forge_cancel_t** out) {
  const char* const where = "forge_cancel_create";
  return guard(where, [&] {
    if (out == nullptr) return null_argument(where);
    *out = new forge_cancel_t;
    return FORGE_OK;
  });
}

forge_status forge_cancel_set(forge_cancel_t* cancel, uint32_t cancelled) {
  const char* const where = "forge_cancel_set";
  return guard(where, [&] {
    if (cancel == nullptr) return null_argument(where);
    cancel->flag.store(cancelled != 0);
    return FORGE_OK;
  });
}

forge_status forge_cancel_free(forge_cancel_t* cancel) {
  const char* const where = "forge_cancel_free";
  return guard(where, [&] {
    if (cancel == nullptr) return null_argument(where);
    delete cancel;
    return FORGE_OK;
  });
}

}  // extern "C"
