// forge_ffi.cpp — the C ABI translation layer (R-2 proof, ADR 0007 §3/§7b).
//
// Every exported function: translate contract violations to status codes,
// never let a C++ exception unwind into Rust, validate before any state
// change. The stub backend holds no inference state — Phase 5 replaces
// ModelImpl/SessionImpl internals; the boundary machinery is the deliverable.
#include "forge_ffi.h"

#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "forge/shape.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

// dtype table: F32 = 1 (ADR 0007 §3). Additive per the surface-growth rule.
constexpr uint32_t kDtypeF32 = 1;

// required_elements-equivalent in FFI units: product of shape entries,
// overflow-checked, must fit byte_len/4 for F32.
bool view_fits(const forge_view_t& v, std::string& why) {
  if (v.dtype_code != kDtypeF32) {
    why =
        "unsupported dtype_code " + std::to_string(v.dtype_code) + " (F32 = 1)";
    return false;
  }
  if (v.rank == 0 || v.rank > 8) {
    why = "rank must be in [1, 8], got " + std::to_string(v.rank);
    return false;
  }
  if (v.data == nullptr || v.shape == nullptr || v.strides == nullptr) {
    why = "view pointers must be non-null";
    return false;
  }
  int64_t required = 1;
  for (uint32_t i = 0; i < v.rank; ++i) {
    if (v.shape[i] < 0 || v.strides[i] < 0) {
      why = "negative shape/stride at dim " + std::to_string(i);
      return false;
    }
    if (v.shape[i] > 0 && required > (int64_t{1} << 62) / v.shape[i]) {
      why = "required element count overflows at dim " + std::to_string(i);
      return false;
    }
    required *= v.shape[i];
  }
  const int64_t elem_bytes = 4;
  const int64_t max_elems = static_cast<int64_t>(v.byte_len / elem_bytes);
  if (required > max_elems) {
    why = "view requires " + std::to_string(required) +
          " elements but byte_len " + std::to_string(v.byte_len) + " holds " +
          std::to_string(max_elems);
    return false;
  }
  return true;
}

struct SessionState;

struct Loan {
  SessionState* session;  // borrowed: valid while the session is alive
  uint64_t generation;
  bool consumed;
};

struct SessionState {
  // Stub: the proof exercises loan generations and view validation only.
  uint64_t generation = 1;
  // Loan objects live for the session's lifetime: a stale handle must stay
  // dereferenceable so consume() can return the stale-loan status instead
  // of reading freed memory (ASan-over-FFI finding, R-5).
  std::vector<std::unique_ptr<Loan>> loans;
};

struct ModelState {
  // Stub: Phase 5 replaces this with the real loader (formats layer).
  int unused = 0;
};

}  // namespace

extern "C" {

const char* forge_last_error(void) { return g_last_error.c_str(); }

forge_status forge_model_open(forge_model_t** out) {
  if (out == nullptr) {
    set_error("out must be non-null");
    return FORGE_INVALID_ARG;
  }
  try {
    *out = reinterpret_cast<forge_model_t*>(new ModelState());
    g_last_error.clear();
    return FORGE_OK;
  } catch (const std::bad_alloc&) {
    set_error("model open: out of memory");
    return FORGE_OOM;
  }
}

forge_status forge_model_free(forge_model_t* model) {
  if (model == nullptr) {
    set_error("forge_model_free: null handle");
    return FORGE_INVALID_ARG;
  }
  delete reinterpret_cast<ModelState*>(model);
  g_last_error.clear();
  return FORGE_OK;
}

forge_status forge_session_create(forge_model_t* model, forge_session_t** out) {
  if (model == nullptr || out == nullptr) {
    set_error("forge_session_create: model and out must be non-null");
    return FORGE_INVALID_ARG;
  }
  try {
    *out = reinterpret_cast<forge_session_t*>(new SessionState());
    g_last_error.clear();
    return FORGE_OK;
  } catch (const std::bad_alloc&) {
    set_error("session create: out of memory");
    return FORGE_OOM;
  }
}

forge_status forge_session_free(forge_session_t* session) {
  if (session == nullptr) {
    set_error("forge_session_free: null handle");
    return FORGE_INVALID_ARG;
  }
  delete reinterpret_cast<SessionState*>(session);
  g_last_error.clear();
  return FORGE_OK;
}

forge_status forge_loan_take(forge_session_t* session, const forge_view_t* view,
                             forge_loan_t** out) {
  if (session == nullptr || view == nullptr || out == nullptr) {
    set_error("forge_loan_take: session, view, out must be non-null");
    return FORGE_INVALID_ARG;
  }
  SessionState* s = reinterpret_cast<SessionState*>(session);
  // Validate BEFORE any state change: an invalid view must leave the
  // previous loan untouched (the boundary analogue of
  // throw-leaves-out-unchanged).
  {
    std::string why;
    if (!view_fits(*view, why)) {
      set_error("forge_loan_take: " + why);
      return FORGE_INVALID_ARG;
    }
  }
  try {
    s->generation += 1;
    s->loans.push_back(std::make_unique<Loan>());
    s->loans.back()->session = s;
    s->loans.back()->generation = s->generation;
    s->loans.back()->consumed = false;
    *out = reinterpret_cast<forge_loan_t*>(s->loans.back().get());
    g_last_error.clear();
    return FORGE_OK;
  } catch (const std::bad_alloc&) {
    set_error("loan take: out of memory");
    return FORGE_OOM;
  }
}

forge_status forge_loan_consume(forge_loan_t* loan) {
  if (loan == nullptr) {
    set_error("forge_loan_consume: null loan");
    return FORGE_INVALID_ARG;
  }
  Loan* l = reinterpret_cast<Loan*>(loan);
  if (l->consumed) {
    std::ostringstream os;
    os << "stale loan: already consumed (generation " << l->generation << ")";
    set_error(os.str());
    return FORGE_STALE_LOAN;
  }
  if (l->generation != l->session->generation) {
    std::ostringstream os;
    os << "stale loan: generation " << l->generation
       << " invalidated (session generation " << l->session->generation << ")";
    set_error(os.str());
    return FORGE_STALE_LOAN;
  }
  l->consumed = true;
  g_last_error.clear();
  return FORGE_OK;
}

forge_status forge_session_step(forge_session_t* session) {
  if (session == nullptr) {
    set_error("forge_session_step: null session");
    return FORGE_INVALID_ARG;
  }
  SessionState* s = reinterpret_cast<SessionState*>(session);
  s->generation += 1;  // any outstanding loan is now invalid (not freed)
  g_last_error.clear();
  return FORGE_OK;
}

}  // extern "C"
