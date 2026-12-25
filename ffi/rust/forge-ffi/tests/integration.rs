//! FFI integration tests (ADR 0007 §7b, ADR 0017), on the tiny model.
//!
//! View cases go to `forge_view_check`; loan cases use the session's loans,
//! through `sys` where the safe wrappers make the misuse impossible to write.
//!
//! Run standalone: `FORGE_CORE_LIB_DIR=<the CMake build directory> cargo test`.

use forge_ffi::{last_error, sys, Model, Sampling, Session, SessionOptions};
use std::path::Path;
use std::ptr;

fn model() -> Model {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/data/tiny_model/untied");
    Model::load(&dir).expect("the tiny model loads")
}

fn options() -> SessionOptions {
    SessionOptions {
        capacity: 16,
        max_chunk: 0,
        sampling: Sampling::default(),
    }
}

/// A raw session with logits, for the loan calls the wrappers do not expose.
struct Raw {
    session: *mut sys::forge_session_t,
}

impl Raw {
    fn new() -> Self {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tests/data/tiny_model/untied\0"
        );
        let mut model = ptr::null_mut();
        let mut session = ptr::null_mut();
        let options = sys::forge_session_options_t {
            capacity: 16,
            max_chunk: 0,
            sampling: sys::forge_sampling_t {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.0,
                greedy: 1,
                reserved: 0,
                seed: 0,
            },
        };
        // SAFETY: the path is NUL-terminated, the out pointers are locals, and
        // the model handle is freed once, after the session was made.
        unsafe {
            assert_eq!(
                sys::forge_model_load(
                    dir.as_ptr().cast(),
                    sys::FORGE_BACKEND_CPU,
                    sys::FORGE_WEIGHTS_AUTO,
                    &mut model
                ),
                sys::FORGE_OK,
                "{}",
                last_error()
            );
            assert_eq!(
                sys::forge_session_create(model, &options, &mut session),
                sys::FORGE_OK
            );
            assert_eq!(sys::forge_model_free(model), sys::FORGE_OK);
        }
        let raw = Raw { session };
        raw.decode(1);
        raw
    }

    fn decode(&self, id: i32) {
        // SAFETY: the session is live until drop.
        let status = unsafe { sys::forge_session_decode(self.session, id, ptr::null()) };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
    }

    fn loan(&self) -> sys::forge_loan_t {
        let mut loan = sys::forge_loan_t::default();
        let mut view = std::mem::MaybeUninit::uninit();
        // SAFETY: the session is live, both out pointers have room.
        let status =
            unsafe { sys::forge_session_logits(self.session, &mut loan, view.as_mut_ptr()) };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
        loan
    }

    fn consume(&self, loan: sys::forge_loan_t) -> sys::forge_status {
        // SAFETY: the session is live; a loan is a plain value.
        unsafe { sys::forge_loan_consume(self.session, loan) }
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: the session is live and not used again.
        unsafe { sys::forge_session_free(self.session) };
    }
}

/// A rank-N F32 view. `shape` and `strides` are borrowed: the caller keeps them
/// alive while the view is used.
fn raw_view(data: *const f32, shape: &[i64], strides: &[i64], byte_len: u64) -> sys::forge_view_t {
    assert_eq!(shape.len(), strides.len());
    sys::forge_view_t {
        data,
        shape: shape.as_ptr(),
        strides: strides.as_ptr(),
        dtype_code: 1,
        rank: shape.len() as u32,
        byte_len,
    }
}

fn view_check(v: &sys::forge_view_t) -> sys::forge_status {
    // SAFETY: every caller passes shape and stride arrays that are alive and
    // hold `rank` entries; the data pointer is not read.
    unsafe { sys::forge_view_check(v) }
}

fn assert_accepted(v: &sys::forge_view_t) {
    assert_eq!(view_check(v), sys::FORGE_OK, "{}", last_error());
}

/// Asserts that `v` is rejected as INVALID_ARG and that last_error names
/// `reason`.
fn assert_rejected(v: &sys::forge_view_t, reason: &str) {
    assert_eq!(view_check(v), sys::FORGE_INVALID_ARG);
    let msg = last_error();
    assert!(
        msg.contains(reason),
        "last_error must name {reason:?}, got: {msg}"
    );
}

#[test]
fn handle_lifecycle_create_drop_no_crash() {
    let model = model();
    {
        let _session = Session::new(&model, &options()).unwrap();
    } // session Drop frees; model outlives it
      // model Drop at end of scope
}

#[test]
fn invalid_view_returns_invalid_arg_naming_the_problem() {
    let data = [0f32; 1];
    let shape = [2i64, 3];
    let strides = [3i64, 1];
    assert_rejected(&raw_view(data.as_ptr(), &shape, &strides, 4), "byte_len");
}

#[test]
fn stale_loan_after_step_is_status_not_ub() {
    let raw = Raw::new();
    let loan = raw.loan();
    raw.decode(2); // ends the outstanding loan
    assert_eq!(raw.consume(loan), sys::FORGE_STALE_LOAN);
    assert!(last_error().contains("stale loan"), "{}", last_error());
    // The session is still usable after the refused consume.
    raw.decode(3);
}

#[test]
fn double_consume_is_stale_loan_not_ub() {
    let raw = Raw::new();
    let loan = raw.loan();
    assert_eq!(raw.consume(loan), sys::FORGE_OK);
    assert_eq!(raw.consume(loan), sys::FORGE_STALE_LOAN);
}

#[test]
fn invalid_loan_take_leaves_previous_loan_untouched() {
    let raw = Raw::new();
    let loan = raw.loan();
    let bad = [0f32; 1];
    let shape = [2i64, 3];
    let strides = [3i64, 1];
    assert_rejected(&raw_view(bad.as_ptr(), &shape, &strides, 4), "requires");
    assert_eq!(raw.consume(loan), sys::FORGE_OK);
}

#[test]
fn dtype_code_is_checked_additively() {
    let data = [0f32; 2];
    let shape = [2i64];
    let strides = [1i64];
    let mut bad = raw_view(data.as_ptr(), &shape, &strides, 8);
    bad.dtype_code = 7;
    assert_rejected(&bad, "dtype");
}

// --- bounds: required_elements <= byte_len / 4 (ADR 0007 §7b) ----------------

#[test]
fn strided_view_out_of_bounds_is_rejected_and_previous_loan_survives() {
    let raw = Raw::new();
    let loan = raw.loan();
    let data = [0f32; 4];
    let shape = [2i64, 2];
    let strides = [100i64, 1]; // addresses element 101 of a 4-element buffer
    assert_rejected(&raw_view(data.as_ptr(), &shape, &strides, 16), "requires");
    assert_eq!(raw.consume(loan), sys::FORGE_OK);
}

#[test]
fn strided_view_exact_fit_is_accepted_one_short_is_rejected() {
    let shape = [2i64, 2];
    let strides = [3i64, 1]; // last element at offset 4: needs 5 elements
    let four = [0f32; 4];
    assert_rejected(&raw_view(four.as_ptr(), &shape, &strides, 16), "requires");
    let five = [0f32; 5];
    // One byte short: 19 bytes hold only floor(19 / 4) = 4 whole elements.
    assert_rejected(&raw_view(five.as_ptr(), &shape, &strides, 19), "requires");
    assert_accepted(&raw_view(five.as_ptr(), &shape, &strides, 20));
}

#[test]
fn overflowing_element_count_and_strided_span_are_rejected() {
    let one = [0f32; 1];
    // Element count 2^32 * 2^32 overflows int64.
    let count_shape = [1i64 << 32, 1i64 << 32];
    let unit = [1i64, 1];
    assert_rejected(&raw_view(one.as_ptr(), &count_shape, &unit, 4), "overflows");
    // Element count 2^62 fits, but the strided span does not.
    let span_shape = [1i64 << 31, 1i64 << 31];
    let big_strides = [1i64 << 32, 1i64 << 32];
    assert_rejected(
        &raw_view(one.as_ptr(), &span_shape, &big_strides, 4),
        "overflows",
    );
}

#[test]
fn zero_size_view_with_null_data_is_rejected_and_previous_loan_survives() {
    // Documented rule (forge_ffi.h): data, shape and strides are non-null even
    // when the shape holds a zero dimension.
    let raw = Raw::new();
    let loan = raw.loan();
    let shape = [0i64, 5];
    let strides = [5i64, 1];
    assert_rejected(&raw_view(ptr::null(), &shape, &strides, 0), "non-null");
    assert_eq!(raw.consume(loan), sys::FORGE_OK);
}

#[test]
fn zero_size_view_fits_any_byte_len() {
    let one = [0f32; 1];
    let shape = [0i64, 5];
    let strides = [5i64, 1];
    assert_accepted(&raw_view(one.as_ptr(), &shape, &strides, 0));
}

// Guard, not a regression test: the original C++ already divided byte_len before
// converting it, so this passes there too. It pins the unsigned comparison.
#[test]
fn guard_byte_len_above_int64_max_stays_unsigned() {
    // byte_len = 2^63 + 3 holds floor((2^63 + 3) / 4) = 2^61 elements.
    const BYTE_LEN: u64 = (1u64 << 63) + 3;
    let one = [0f32; 1];
    let strides = [1i64];
    let too_big = [(1i64 << 61) + 1];
    assert_rejected(
        &raw_view(one.as_ptr(), &too_big, &strides, BYTE_LEN),
        "requires",
    );
    let fits = [1i64 << 61];
    assert_accepted(&raw_view(one.as_ptr(), &fits, &strides, BYTE_LEN));
}
