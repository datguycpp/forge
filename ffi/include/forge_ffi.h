// forge_ffi.h: FORGE's C ABI boundary (ADR 0007, amended by ADR 0017).
//
// A caller loads a model, creates sessions on it and drives each session:
// prefill the prompt, then sample a token and decode it, until done. Token ids
// and logits cross; text does not.
//
// Rules for every function:
//   * Exceptions never unwind into the caller. Each function (except
//     forge_last_error) returns a forge_status; when it is not FORGE_OK,
//     forge_last_error() holds a message.
//   * A null pointer where one is not explicitly allowed gives
//     FORGE_INVALID_ARG. Unless stated otherwise, a call that does not return
//     FORGE_OK has changed nothing and has written nothing to its out
//     parameters.
//   * The allocating side frees: a handle returned here is freed only by the
//     paired *_free function. Passing a freed handle is a use-after-free; it is
//     not detected.
//
// Threads: a model may be used from any number of threads at once. A session
// takes one call at a time, from any thread; different sessions may run at
// once. forge_cancel_set may be called from any thread at any time while its
// handle lives. forge_last_error() is per thread.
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
  FORGE_CANCELLED = 5,  // the cancel flag stopped prefill or decode
  FORGE_CAPACITY = 6,   // the ids do not fit in the session
  FORGE_BAD_MODEL = 7,  // the model files are missing, malformed or unsupported
  FORGE_UNAVAILABLE = 8,  // the backend asked for cannot be used here
} forge_status;

// Where a model runs (ADR 0004). A uint32_t in every signature.
enum {
  // Metal if it can be used, else the CPU; forge_model_info says which and why.
  FORGE_BACKEND_AUTO = 0,
  FORGE_BACKEND_CPU = 1,
  FORGE_BACKEND_METAL = 2,  // or FORGE_UNAVAILABLE: never the CPU instead
};

// How weight matrices are held (ADR 0018). A uint32_t in every signature.
enum {
  // As in the files, BF16 or F32; forge_model_info says which.
  FORGE_WEIGHTS_AUTO = 0,
  FORGE_WEIGHTS_F32 = 1,
  FORGE_WEIGHTS_BF16 = 2,
  FORGE_WEIGHTS_INT8 = 3,  // changes the model's output slightly
  FORGE_WEIGHTS_INT4 = 4,  // changes the model's output noticeably
};

typedef struct forge_model_t forge_model_t;
typedef struct forge_session_t forge_session_t;
typedef struct forge_cancel_t forge_cancel_t;

// A borrowed numeric view. dtype_code is F32 = 1 (additive, ADR 0007 §3).
typedef struct forge_view_t {
  const float* data;     // borrowed; never freed by the caller
  const int64_t* shape;  // borrowed, rank entries, each >= 0
  // borrowed, rank entries in elements (not bytes), each >= 0
  const int64_t* strides;
  uint32_t dtype_code;  // 1 = F32
  uint32_t rank;        // 1 <= rank <= 8
  uint64_t byte_len;    // allocation length of data, in bytes (unsigned)
} forge_view_t;

// Permission to use a session's current logits once (ADR 0007 §7b). A plain
// value: nothing is allocated for it and nothing has to be freed. Validity is
// decided by the session's own counters, so an old, copied or made-up value is
// refused with FORGE_STALE_LOAN and never dereferenced. {0, 0} is never valid.
typedef struct forge_loan_t {
  uint64_t session_id;  // unique in the process, never reused
  uint64_t generation;
} forge_loan_t;

// The parameters of the sampler (ADR 0013 defines them).
typedef struct forge_sampling_t {
  float temperature;         // finite, >= 0; 0 means greedy
  int32_t top_k;             // >= 0; 0 is off
  float top_p;               // in (0, 1]; 1 is off
  float repetition_penalty;  // finite, > 0; 1 is off
  // 0 or 1; 1 ignores the first three, which must still be in range
  uint32_t greedy;
  uint32_t reserved;  // must be 0
  uint64_t seed;
} forge_sampling_t;

typedef struct forge_model_info_t {
  int64_t vocab_size;
  int64_t max_positions;  // longest sequence the model has positions for
  uint64_t weight_bytes;  // memory the weights take
  // Ids that end a generation: those of generation_config.json and of
  // config.json together, ascending, without repeats and leaving out ids
  // outside the vocabulary. Borrowed: valid until the model is freed. Non-null
  // even when the count is 0.
  const int32_t* stop_ids;
  uint64_t stop_id_count;
  // The defaults of generation_config.json: greedy when it says do_sample is
  // false, neutral values for absent keys. The seed is 0.
  forge_sampling_t sampling;
  uint32_t backend;  // FORGE_BACKEND_CPU or FORGE_BACKEND_METAL
  uint32_t weights;  // a FORGE_WEIGHTS_*, never FORGE_WEIGHTS_AUTO
  // NUL-terminated, never null, borrowed like stop_ids. The GPU's name, "" on
  // the CPU; and why FORGE_BACKEND_AUTO fell back to the CPU, else "".
  const char* device_name;
  const char* fallback_reason;
} forge_model_info_t;

// What a session uses and what the GPU did for it.
typedef struct forge_session_stats_t {
  uint64_t state_bytes;          // KV cache and scratch
  uint64_t weight_bytes_shared;  // weights read where the model holds them
  uint64_t weight_bytes_copied;  // weights the session had to copy
  // From command buffers that Metal reported as completed; 0 on the CPU.
  uint64_t gpu_command_buffers;
  uint64_t gpu_dispatches;
  double gpu_seconds;
} forge_session_stats_t;

typedef struct forge_session_options_t {
  int64_t capacity;   // longest sequence, 1 .. max_positions
  int64_t max_chunk;  // prefill chunk, >= 1; 0 chooses the default
  forge_sampling_t sampling;
} forge_session_options_t;

// --- errors ------------------------------------------------------------------
// The message of the last call on this thread that did not return FORGE_OK, as
// NUL-terminated UTF-8; "" after a call that did. Never null. Valid until the
// next forge_* call on this thread.
const char* forge_last_error(void);

// --- views -------------------------------------------------------------------
// Checks a view before its data is touched:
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
forge_status forge_view_check(const forge_view_t* view);

// --- model -------------------------------------------------------------------
// Loads the model directory `dir` (NUL-terminated path) for a FORGE_BACKEND_*,
// with its weight matrices held as a FORGE_WEIGHTS_*; every session on the
// model runs there. FORGE_INVALID_ARG for an unknown value of either, before
// any file is read. FORGE_BAD_MODEL when its files are at fault.
// FORGE_UNAVAILABLE, also before any file is read, when FORGE_BACKEND_METAL
// cannot be used.
forge_status forge_model_load(const char* dir, uint32_t backend,
                              uint32_t weights, forge_model_t** out);
forge_status forge_model_info(const forge_model_t* model,
                              forge_model_info_t* out);
// Releases the handle. Sessions keep the weights they use: the memory is
// returned when the handle and every session on the model are freed.
forge_status forge_model_free(forge_model_t* model);

// --- session -----------------------------------------------------------------
// The bytes a session with these options takes for its KV cache and its scratch
// memory. Nothing is allocated for them.
forge_status forge_session_bytes(const forge_model_t* model,
                                 const forge_session_options_t* options,
                                 uint64_t* out);
// Allocates everything the session will ever need. Afterwards prefill, decode,
// logits, sample, consume, truncate and length allocate nothing unless they
// fail; on Metal, prefill and decode still make small command objects.
forge_status forge_session_create(const forge_model_t* model,
                                  const forge_session_options_t* options,
                                  forge_session_t** out);
forge_status forge_session_free(forge_session_t* session);
forge_status forge_session_stats(const forge_session_t* session,
                                 forge_session_stats_t* out);
// The number of ids the session holds.
forge_status forge_session_length(const forge_session_t* session, int64_t* out);
// Keeps the first `length` ids (0 .. the current length) and forgets the rest.
// The logits are gone afterwards, also when `length` is the current length. The
// sampler is not touched.
forge_status forge_session_truncate(forge_session_t* session, int64_t length);
// Replaces the sampling parameters and restarts the random numbers from
// `sampling->seed`. The ids, the logits and an outstanding loan are kept.
forge_status forge_session_set_sampling(forge_session_t* session,
                                        const forge_sampling_t* sampling);

// Appends `count` >= 1 ids and computes the logits of the last one.
// `cancel` may be null.
//
// FORGE_INVALID_ARG (no ids, an id outside the vocabulary) and FORGE_CAPACITY
// (length + count > capacity) change nothing: the previous logits and loan stay
// valid. FORGE_CANCELLED may leave a prefix of `ids` appended, in whole chunks;
// forge_session_length tells how many, and continuing with the rest gives the
// same result as an uninterrupted call. After FORGE_CANCELLED and after any
// other failure the session has no logits and earlier loans are stale. A GPU
// failure is FORGE_RUNTIME; the session keeps the chunks finished before it and
// can go on.
forge_status forge_session_prefill(forge_session_t* session, const int32_t* ids,
                                   uint64_t count,
                                   const forge_cancel_t* cancel);
// forge_session_prefill with the one id: a generation's step.
forge_status forge_session_decode(forge_session_t* session, int32_t id,
                                  const forge_cancel_t* cancel);

// --- logits, by loan (ADR 0007 §7b) ------------------------------------------
// Lends the logits of the last prefill or decode: a view of shape {vocab_size}
// and stride {1}, and the loan that lets forge_session_sample use them. At most
// one loan per session is outstanding: a new one makes the previous one stale.
// The view may be read until the next prefill, decode, truncate or free of the
// session, whether or not the loan was consumed. FORGE_INVALID_ARG when the
// session has no logits.
forge_status forge_session_logits(forge_session_t* session, forge_loan_t* loan,
                                  forge_view_t* view);
// Gives a loan back unused. FORGE_STALE_LOAN when the loan was consumed
// already, was replaced by a newer one, was ended by prefill, decode or
// truncate, or is not from this session; the message names the generations.
forge_status forge_loan_consume(forge_session_t* session, forge_loan_t loan);
// Consumes the loan and draws the next token from its logits. The repetition
// penalty sees every id the session holds. The token is not appended: pass it
// to forge_session_decode. FORGE_STALE_LOAN as above. A failed call does not
// consume the loan and does not advance the random numbers.
forge_status forge_session_sample(forge_session_t* session, forge_loan_t loan,
                                  int32_t* out_id);

// --- cancellation ------------------------------------------------------------
// A flag that prefill and decode look at while they run: before every layer on
// the CPU, before and after every chunk of max_chunk ids on the GPU. A
// handle of its own, so that a thread that cancels never touches a session. It
// starts clear and stays as set: a cancellation that arrives just before a call
// stops that call. It must outlive the calls it is passed to and may serve
// several sessions.
forge_status forge_cancel_create(forge_cancel_t** out);
forge_status forge_cancel_set(forge_cancel_t* cancel, uint32_t cancelled);
forge_status forge_cancel_free(forge_cancel_t* cancel);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // FORGE_FFI_H
