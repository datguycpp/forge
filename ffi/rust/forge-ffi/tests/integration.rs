//! R-2 integration tests (ADR 0007 §7b testable consequences).
//!
//! 1. Handle lifecycle: model/session create + Drop frees, no crash.
//! 2. Error-code translation: an invalid view crossing the boundary
//!    surfaces as FORGE_INVALID_ARG with a last_error naming the problem.
//! 3. The stale-loan test: take a loan, step, consume → must return
//!    FORGE_STALE_LOAN with a message naming the generation — the FFI
//!    analogue of the out-contract class (assert-errors, never UB).
//! 4. View validation happens before any state change: an invalid loan
//!    take must leave the previous loan consumable.
//!
//! Run standalone: `FORGE_CORE_LIB_DIR=<dir with libforge_core.a> cargo test`
//! (the C++ side must be built with FFI sources; see CMake forge_ffi target).

use forge_ffi::{last_error, Loan, Model, Session, Status, ViewT};
use std::panic;
use std::ptr;

fn view(data: &mut [f32], shape: &[i64], strides: &[i64]) -> ViewT {
    ViewT {
        data: data.as_mut_ptr(),
        shape: shape.as_ptr(),
        strides: strides.as_ptr(),
        dtype_code: 1,
        rank: shape.len() as u32,
        byte_len: (data.len() * 4) as u64,
    }
}

#[test]
fn handle_lifecycle_create_drop_no_crash() {
    let model = Model::open();
    {
        let _session = Session::create(&model);
    } // session Drop frees; model outlives it
      // model Drop at end of scope
}

#[test]
fn invalid_view_returns_invalid_arg_naming_the_problem() {
    panic::catch_unwind(|| {
        let model = Model::open();
        let session = Session::create(&model);
        // byte_len too small for the shape: required 6 elements, 4 bytes given
        let mut data = [0f32; 1];
        let bad = ViewT {
            data: data.as_mut_ptr(),
            shape: [2, 3].as_ptr(),
            strides: [3, 1].as_ptr(),
            dtype_code: 1,
            rank: 2,
            byte_len: 4,
        };
        let result = panic::catch_unwind(|| {
            let _ = session.loan_take(&bad);
        });
        assert!(result.is_err(), "invalid view must panic (InvalidArg)");
        let msg = last_error();
        assert!(
            msg.contains("byte_len") || msg.contains("elements"),
            "last_error must name the validation failure, got: {msg}"
        );
    })
    .expect("test must not abort");
}

#[test]
fn stale_loan_after_step_is_status_not_ub() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut data = [0f32; 6];
    let mut loan = session.loan_take(&view(&mut data, &[2, 3], &[3, 1]));
    session.step(); // invalidates the outstanding loan
    let err = loan
        .consume()
        .expect_err("loan invalidated by step must return stale-loan error");
    assert_eq!(err.0, Status::StaleLoan);
    assert!(
        err.1.contains("stale loan"),
        "error must name the stale-loan cause, got: {}",
        err.1
    );
    // Session still alive and usable after the rejected consume:
    session.step();
}

#[test]
fn double_consume_is_stale_loan_not_ub() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut data = [1.0f32; 2];
    let mut loan = session.loan_take(&view(&mut data, &[2], &[1]));
    loan.consume().expect("first consume must succeed");
    let err = loan
        .consume()
        .expect_err("second consume must be a stale-loan error");
    assert_eq!(err.0, Status::StaleLoan);
}

#[test]
fn invalid_loan_take_leaves_previous_loan_untouched() {
    // The boundary analogue of throw-leaves-out-unchanged: a rejected loan
    // take must not consume the previous loan's validity.
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = [0f32; 4];
    let mut loan = session.loan_take(&view(&mut good, &[4], &[1]));
    let mut bad = [0f32; 1];
    let bad_view = ViewT {
        data: bad.as_mut_ptr(),
        shape: [2, 3].as_ptr(),
        strides: [3, 1].as_ptr(),
        dtype_code: 1,
        rank: 2,
        byte_len: 4, // too small for 6 required elements
    };
    let rejected = panic::catch_unwind(|| {
        let _ = session.loan_take(&bad_view);
    });
    assert!(rejected.is_err(), "bad view must be rejected");
    loan.consume()
        .expect("previous loan must remain consumable");
}

#[test]
fn dtype_code_is_checked_additively() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut data = [0f32; 2];
    let mut bad_dtype = view(&mut data, &[2], &[1]);
    bad_dtype.dtype_code = 7; // unknown
    let rejected = panic::catch_unwind(|| {
        let _ = session.loan_take(&bad_dtype);
    });
    assert!(rejected.is_err(), "unknown dtype must be rejected");
    assert!(
        last_error().contains("dtype"),
        "error names dtype: {}",
        last_error()
    );
}

// --- R-2 bounds regressions (ADR 0007 §7b: required_elements <= byte_len / 4)
//
// Every shape and stride array is a named local that outlives the call, so no
// pointer relies on constant promotion. A rejection test first takes a previous
// loan and checks it is still consumable afterwards.

/// A rank-N F32 view. `shape` and `strides` are borrowed: the caller keeps them
/// alive for the duration of the call.
fn raw_view(data: *mut f32, shape: &[i64], strides: &[i64], byte_len: u64) -> ViewT {
    assert_eq!(shape.len(), strides.len());
    ViewT {
        data,
        shape: shape.as_ptr(),
        strides: strides.as_ptr(),
        dtype_code: 1,
        rank: shape.len() as u32,
        byte_len,
    }
}

/// The previous loan every rejection test starts from: a contiguous 2x2 view
/// over 4 floats (16 bytes). The loan does not retain the view's pointers.
fn previous_loan<'a>(session: &'a Session<'_>) -> Loan<'a> {
    let mut data = [0f32; 4];
    let shape = [2i64, 2];
    let strides = [2i64, 1];
    session.loan_take(&raw_view(data.as_mut_ptr(), &shape, &strides, 16))
}

/// Asserts that `v` is rejected as INVALID_ARG and that last_error names `reason`.
fn assert_rejected(session: &Session<'_>, v: &ViewT, reason: &str) {
    let rejected = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        let _ = session.loan_take(v);
    }));
    assert!(
        rejected.is_err(),
        "view must be rejected, but loan_take succeeded"
    );
    let msg = last_error();
    assert!(
        msg.contains(reason),
        "last_error must name {reason:?}, got: {msg}"
    );
}

#[test]
fn strided_view_out_of_bounds_is_rejected_and_previous_loan_survives() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = previous_loan(&session);
    let mut data = [0f32; 4];
    let shape = [2i64, 2];
    let strides = [100i64, 1]; // addresses element 101 of a 4-element buffer
    assert_rejected(
        &session,
        &raw_view(data.as_mut_ptr(), &shape, &strides, 16),
        "requires",
    );
    good.consume()
        .expect("previous loan must remain consumable");
}

#[test]
fn strided_view_exact_fit_is_accepted_one_short_is_rejected() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = previous_loan(&session);
    let shape = [2i64, 2];
    let strides = [3i64, 1]; // last element at offset 4: needs 5 elements
    let mut four = [0f32; 4];
    assert_rejected(
        &session,
        &raw_view(four.as_mut_ptr(), &shape, &strides, 16),
        "requires",
    );
    let mut five = [0f32; 5];
    // One byte short: 19 bytes hold only floor(19 / 4) = 4 whole elements.
    assert_rejected(
        &session,
        &raw_view(five.as_mut_ptr(), &shape, &strides, 19),
        "requires",
    );
    good.consume()
        .expect("previous loan must remain consumable");
    let mut fit = session.loan_take(&raw_view(five.as_mut_ptr(), &shape, &strides, 20));
    fit.consume().expect("exact fit must be accepted");
}

#[test]
fn overflowing_element_count_and_strided_span_are_rejected() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = previous_loan(&session);
    let mut one = [0f32; 1];
    // Element count 2^32 * 2^32 overflows int64.
    let count_shape = [1i64 << 32, 1i64 << 32];
    let unit = [1i64, 1];
    assert_rejected(
        &session,
        &raw_view(one.as_mut_ptr(), &count_shape, &unit, 4),
        "overflows",
    );
    // Element count 2^62 fits, but the strided span does not.
    let span_shape = [1i64 << 31, 1i64 << 31];
    let big_strides = [1i64 << 32, 1i64 << 32];
    assert_rejected(
        &session,
        &raw_view(one.as_mut_ptr(), &span_shape, &big_strides, 4),
        "overflows",
    );
    good.consume()
        .expect("previous loan must remain consumable");
}

#[test]
fn zero_size_view_with_null_data_is_rejected_and_previous_loan_survives() {
    // Documented rule (forge_ffi.h): data, shape and strides are non-null even
    // when the shape holds a zero dimension.
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = previous_loan(&session);
    let shape = [0i64, 5];
    let strides = [5i64, 1];
    assert_rejected(
        &session,
        &raw_view(ptr::null_mut(), &shape, &strides, 0),
        "non-null",
    );
    good.consume()
        .expect("previous loan must remain consumable");
}

#[test]
fn zero_size_view_fits_any_byte_len() {
    let model = Model::open();
    let session = Session::create(&model);
    let mut one = [0f32; 1];
    let shape = [0i64, 5];
    let strides = [5i64, 1];
    let mut loan = session.loan_take(&raw_view(one.as_mut_ptr(), &shape, &strides, 0));
    loan.consume().expect("zero-size view must be accepted");
}

// Guard, not a regression test: the original C++ already divided byte_len before
// converting it, so this passes there too. It pins the unsigned comparison.
#[test]
fn guard_byte_len_above_int64_max_stays_unsigned() {
    // byte_len = 2^63 + 3 holds floor((2^63 + 3) / 4) = 2^61 elements.
    const BYTE_LEN: u64 = (1u64 << 63) + 3;
    let model = Model::open();
    let session = Session::create(&model);
    let mut good = previous_loan(&session);
    let mut one = [0f32; 1];
    let strides = [1i64];
    let too_big = [(1i64 << 61) + 1];
    assert_rejected(
        &session,
        &raw_view(one.as_mut_ptr(), &too_big, &strides, BYTE_LEN),
        "requires",
    );
    good.consume()
        .expect("previous loan must remain consumable");
    let fits = [1i64 << 61];
    let mut loan = session.loan_take(&raw_view(one.as_mut_ptr(), &fits, &strides, BYTE_LEN));
    loan.consume()
        .expect("view of exactly 2^61 elements must be accepted");
}
