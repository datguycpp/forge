// forge_ffi.h — FORGE's C ABI boundary (ADR 0007 §3, R-2 proof).
//
// Contract summary (the load-bearing rules, enforced here):
//   * Exceptions never unwind into Rust: every function returns a
//     forge_status; on non-OK, forge_last_error() returns a thread-local
//     UTF-8 message. The translation layer is try/catch at the boundary.
//   * No C++ types cross. Numeric data crosses as borrowed views
//     (ptr, shape, strides, dtype_code) validated with the same
//     overflow-safe required_elements check the vector reader uses.
//   * The allocating language frees: every handle returned here is freed
//     only by the paired *_free function here; Rust owns the handle and
//     never dereferences it.
//   * Per-step loans (ADR 0007 §7b): at most one outstanding data loan per
//     session; taking a new loan invalidates the previous one; consuming a
//     stale loan returns FORGE_STALE_LOAN, never UB.
//
// This is the R-2 *proof* surface: it exercises the machinery (handles,
// error translation, view validation, loan generations) against a stub
// backend. Phase 5 replaces the backend internals; the contract above is
// what this header pins.
#ifndef FORGE_FFI_H
#define FORGE_FFI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum forge_status {
  FORGE_OK = 0,
  FORGE_INVALID_ARG = 1,
  FORGE_STALE_LOAN = 2,
  FORGE_RUNTIME = 3,
  FORGE_OOM = 4,
} forge_status;

typedef struct forge_model_t forge_model_t;
typedef struct forge_session_t forge_session_t;

// A borrowed numeric view. dtype_code is F32 = 1 (additive per ADR 0007 §3;
// Phase 7 quantized dtypes extend this table). Lifetime: a view is valid
// only for the call it is passed to, unless taken as a loan (below).
typedef struct forge_view_t {
  float* data;            // borrowed; never freed by the caller of _take
  const int64_t* shape;   // borrowed, rank entries
  const int64_t* strides; // borrowed, rank entries (elements, not bytes)
  uint32_t dtype_code;
  uint32_t rank;
  uint64_t byte_len;      // allocation length of data, in bytes
} forge_view_t;

// An outstanding per-step loan. Opaque; validity is checked by the C++
// generation counter, not by the handle itself.
typedef struct forge_loan_t forge_loan_t;

// --- error access ----------------------------------------------------------
// Returns a thread-local UTF-8 message for the most recent non-OK status on
// this thread. Valid until the next forge_* call on this thread.
const char* forge_last_error(void);

// --- model handle (stub backend in R-2) ------------------------------------
forge_status forge_model_open(forge_model_t** out);
forge_status forge_model_free(forge_model_t* model);

// --- session handle --------------------------------------------------------
forge_status forge_session_create(forge_model_t* model, forge_session_t** out);
forge_status forge_session_free(forge_session_t* session);

// --- per-step loan (ADR 0007 §7b) -------------------------------------------
// Takes the session's logits loan over a validated view. Any previously
// outstanding loan on this session is invalidated (generation increments).
// Validates the view (contiguity of shape/strides fit, rank >= 1,
// required_elements(view) fits byte_len) BEFORE any state change; an
// invalid view leaves the previous loan untouched (throw-leaves-out-
// unchanged, raised across the boundary).
forge_status forge_loan_take(forge_session_t* session, const forge_view_t* view,
                             forge_loan_t** out);
// Consumes a loan: returns FORGE_OK once, then the loan is released.
// A stale loan (already consumed, or invalidated by a newer loan/step)
// returns FORGE_STALE_LOAN and names the session generation in last_error.
forge_status forge_loan_consume(forge_loan_t* loan);
// Advances the step: invalidates the session's outstanding loan (if any).
forge_status forge_session_step(forge_session_t* session);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // FORGE_FFI_H
