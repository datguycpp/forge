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
#include <stdexcept>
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
  } catch (const std::invalid_argument& e) {
    // Contract violations raised by the shape helpers (negative dims, rank
    // mismatch) and their arithmetic overflow are the caller's fault.
    set_error("%s: %s", where, e.what());
    return FORGE_INVALID_ARG;
  } catch (const std::overflow_error& e) {
    set_error("%s: %s", where, e.what());
    return FORGE_INVALID_ARG;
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
constexpr uint64_t kF32Bytes = 4;
// Largest rank a view may carry (forge_ffi.h: 1 <= rank <= 8).
constexpr uint32_t kMaxRank = 8;

// Validates a view against ADR 0007 §7b: required_elements(shape, strides)
// must fit in byte_len / 4. Returns FORGE_OK or FORGE_INVALID_ARG with
// last_error set, every message prefixed with `where` (the exported function's
// name, as guard() does). It allocates the shape/stride vectors (bad_alloc maps
// to FORGE_OOM in guard()) and lets the shape helper's overflow_error through
// (guard() maps it to FORGE_INVALID_ARG).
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
    set_error("%s: view pointers must be non-null", where);
    return FORGE_INVALID_ARG;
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
    if (const forge_status st = check_view("forge_loan_take", *view);
        st != FORGE_OK) {
      return st;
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
