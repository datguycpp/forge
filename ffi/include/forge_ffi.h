// forge_ffi.h — FORGE's C ABI boundary (ADR 0007 §3, R-2 proof).
//
// Contract summary (the load-bearing rules, enforced here):
//   * Exceptions never unwind into the caller: every function returns a
//     forge_status; on non-OK, forge_last_error() returns a thread-local
//     UTF-8 message. Each entry point is one guard that maps bad_alloc to
//     FORGE_OOM and other failures to FORGE_INVALID_ARG or FORGE_RUNTIME.
//   * No C++ types cross. Numeric data crosses as borrowed views
//     (ptr, shape, strides, dtype_code) validated with the same
//     overflow-safe required_elements check the vector reader uses.
//   * The allocating side frees: every handle returned here is freed only
//     by the paired *_free function here; the caller stores the handle and
//     never dereferences it.
//   * Per-step loans (ADR 0007 §7b): at most one outstanding data loan per
//     session; taking a new loan invalidates the previous one; consuming a
//     stale loan returns FORGE_STALE_LOAN while its session is alive.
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
  float* data;           // borrowed; never freed by the caller of _take
  const int64_t* shape;  // borrowed, rank entries, each >= 0
  // borrowed, rank entries in elements (not bytes), each >= 0
  const int64_t* strides;
  uint32_t dtype_code;  // 1 = F32
  uint32_t rank;        // 1 <= rank <= 8
  uint64_t byte_len;    // allocation length of data, in bytes (unsigned)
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
// Takes the session's logits loan over a validated view. On success, any
// previously outstanding loan on this session is invalidated (the generation
// increments). A rejected take changes nothing: it returns FORGE_INVALID_ARG
// for a bad view, or FORGE_OOM if an allocation fails, and the previous loan
// stays consumable. Rules checked, all before any state change:
//   * dtype_code == 1 (F32); 1 <= rank <= 8;
//   * data, shape and strides are non-null, even when the shape holds a
//     zero-size dimension;
//   * shape and stride entries are >= 0; a stride of 0 is allowed;
//   * the element count (the product of the shape, multiplied in dimension
//     order) must not overflow int64. Dimensions after the first zero cannot
//     overflow it, but dimensions before it can: {INT64_MAX, 2, 0} is rejected
//     even though the view holds no elements, and {INT64_MAX, 0, 2} is
//     accepted;
//   * required_elements(shape, strides) <= byte_len / 4, where the span
//     (largest element offset + 1, or 0 for a zero-size view) is computed
//     without overflow. A zero-size view that passes the element-count check
//     therefore fits any byte_len.
// byte_len is unsigned and is never reinterpreted as signed.
forge_status forge_loan_take(forge_session_t* session, const forge_view_t* view,
                             forge_loan_t** out);
// Consumes a loan. The first consume returns FORGE_OK and marks the loan
// consumed. Any later consume returns FORGE_STALE_LOAN. For an already
// consumed loan, last_error names that loan's generation. For a loan
// invalidated by a newer loan or step, it names the loan's generation and the
// session's current one. consume never frees the loan record: records live
// until the session is freed, so a stale handle is safe to pass while its
// session is alive. Using a handle after its session is freed is a
// use-after-free; the caller must not do it.
forge_status forge_loan_consume(forge_loan_t* loan);
// Advances the step: invalidates the session's outstanding loan (if any).
forge_status forge_session_step(forge_session_t* session);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // FORGE_FFI_H
