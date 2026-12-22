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

use forge_ffi::{last_error, Model, Session, Status, ViewT};
use std::panic;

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
