// forge_ffi.cpp — the C ABI translation layer (R-2 proof, ADR 0007 §3/§7b).
//
// Every exported function runs its body inside guard(): nothing thrown inside
// it may unwind into the caller (UB across a C ABI). Validation happens before
// any state change, and state changes are ordered so that nothing after the
// first mutation can fail. The stub backend holds no inference state — Phase 5
// replaces ModelImpl/SessionImpl internals; the boundary machinery is the
// deliverable.
#include "forge_ffi.h"

#include <cstdarg>
#include <cstdio>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "forge/shape.hpp"

namespace {

// The last-error slot is a fixed buffer, not a std::string: assigning a string
// can allocate and throw, and the error path must never fail. Long messages
// are truncated rather than dropped.
constexpr std::size_t kErrorCap = 256;
thread_local char g_last_error[kErrorCap] = "";

void set_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

void set_error(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(g_last_error, sizeof(g_last_error), fmt, args);
  va_end(args);
}

void clear_error() { g_last_error[0] = '\0'; }

// The single boundary guard. Runs `body` and converts whatever it throws into a
// status code and a last_error message; nothing escapes. The handlers format
// into the fixed buffer, so they cannot fail in turn.
template <typename Body>
forge_status guard(const char* where, Body&& body) noexcept {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    set_error("%s: out of memory", where);
    return FORGE_OOM;
  } catch (const std::exception& e) {
    set_error("%s: %s", where, e.what());
    return FORGE_RUNTIME;
  } catch (...) {
    set_error("%s: unknown exception", where);
    return FORGE_RUNTIME;
  }
}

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

const char* forge_last_error(void) { return g_last_error; }

forge_status forge_model_open(forge_model_t** out) {
  return guard("forge_model_open", [&]() -> forge_status {
    if (out == nullptr) {
      set_error("out must be non-null");
      return FORGE_INVALID_ARG;
    }
    // `new` may throw; *out is written only once the object exists.
    *out = reinterpret_cast<forge_model_t*>(new ModelState());
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_model_free(forge_model_t* model) {
  return guard("forge_model_free", [&]() -> forge_status {
    if (model == nullptr) {
      set_error("forge_model_free: null handle");
      return FORGE_INVALID_ARG;
    }
    delete reinterpret_cast<ModelState*>(model);
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_session_create(forge_model_t* model, forge_session_t** out) {
  return guard("forge_session_create", [&]() -> forge_status {
    if (model == nullptr || out == nullptr) {
      set_error("forge_session_create: model and out must be non-null");
      return FORGE_INVALID_ARG;
    }
    *out = reinterpret_cast<forge_session_t*>(new SessionState());
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_session_free(forge_session_t* session) {
  return guard("forge_session_free", [&]() -> forge_status {
    if (session == nullptr) {
      set_error("forge_session_free: null handle");
      return FORGE_INVALID_ARG;
    }
    delete reinterpret_cast<SessionState*>(session);
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_loan_take(forge_session_t* session, const forge_view_t* view,
                             forge_loan_t** out) {
  return guard("forge_loan_take", [&]() -> forge_status {
    if (session == nullptr || view == nullptr || out == nullptr) {
      set_error("forge_loan_take: session, view, out must be non-null");
      return FORGE_INVALID_ARG;
    }
    SessionState* s = reinterpret_cast<SessionState*>(session);
    // Validate BEFORE any state change: an invalid view must leave the
    // previous loan untouched (the boundary analogue of
    // throw-leaves-out-unchanged).
    std::string why;
    if (!view_fits(*view, why)) {
      set_error("forge_loan_take: %s", why.c_str());
      return FORGE_INVALID_ARG;
    }
    // Everything that can allocate runs first. Bumping the generation is the
    // point of no return: it invalidates the previous loan, so nothing after
    // it may throw. Capacity is reserved and the Loan is built beforehand.
    if (s->loans.size() == s->loans.capacity()) {
      s->loans.reserve(s->loans.capacity() == 0 ? 4 : 2 * s->loans.capacity());
    }
    auto loan = std::make_unique<Loan>();

    s->generation += 1;  // invalidates the previous loan
    loan->session = s;
    loan->generation = s->generation;
    loan->consumed = false;
    s->loans.push_back(std::move(loan));  // capacity reserved: no reallocation
    *out = reinterpret_cast<forge_loan_t*>(s->loans.back().get());
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_loan_consume(forge_loan_t* loan) {
  return guard("forge_loan_consume", [&]() -> forge_status {
    if (loan == nullptr) {
      set_error("forge_loan_consume: null loan");
      return FORGE_INVALID_ARG;
    }
    Loan* l = reinterpret_cast<Loan*>(loan);
    if (l->consumed) {
      set_error("stale loan: already consumed (generation %llu)",
                static_cast<unsigned long long>(l->generation));
      return FORGE_STALE_LOAN;
    }
    if (l->generation != l->session->generation) {
      set_error(
          "stale loan: generation %llu invalidated (session generation %llu)",
          static_cast<unsigned long long>(l->generation),
          static_cast<unsigned long long>(l->session->generation));
      return FORGE_STALE_LOAN;
    }
    l->consumed = true;
    clear_error();
    return FORGE_OK;
  });
}

forge_status forge_session_step(forge_session_t* session) {
  return guard("forge_session_step", [&]() -> forge_status {
    if (session == nullptr) {
      set_error("forge_session_step: null session");
      return FORGE_INVALID_ARG;
    }
    // Any outstanding loan is now invalid (not freed).
    reinterpret_cast<SessionState*>(session)->generation += 1;
    clear_error();
    return FORGE_OK;
  });
}

}  // extern "C"
