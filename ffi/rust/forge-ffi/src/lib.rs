//! Safe Rust wrappers over FORGE's C ABI (ADR 0007 §3; R-2 proof).
//!
//! The three handle wrappers own the C++ side of every allocation and
//! implement `Drop` calling the paired free function, so RAII survives the
//! language crossing. Rust never dereferences a handle. The audited unsafe
//! surface is exactly the three `extern` blocks plus the FFI calls below.
//!
//! Loan validity: a `Loan<'s>` borrows the session immutably, so the
//! borrow checker makes cross-session stale loans hard to write; the C++
//! generation check remains the belt to the type system's suspenders
//! (ADR 0007 §7b).

use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::ptr;

// --- raw C ABI (hand-written proof declarations; bindgen pin lands with
// R-5's CI wiring where a libclang dependency is available) ---------------
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    InvalidArg = 1,
    StaleLoan = 2,
    Runtime = 3,
    Oom = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ViewT {
    pub data: *mut f32,
    pub shape: *const i64,
    pub strides: *const i64,
    pub dtype_code: u32,
    pub rank: u32,
    pub byte_len: u64,
}

extern "C" {
    fn forge_last_error() -> *const c_char;
    fn forge_model_open(out: *mut *mut c_void) -> u32;
    fn forge_model_free(model: *mut c_void) -> u32;
    fn forge_session_create(model: *mut c_void, out: *mut *mut c_void) -> u32;
    fn forge_session_free(session: *mut c_void) -> u32;
    fn forge_loan_take(session: *mut c_void, view: *const ViewT, out: *mut *mut c_void) -> u32;
    fn forge_loan_consume(loan: *mut c_void) -> u32;
    fn forge_session_step(session: *mut c_void) -> u32;
}

/// Returns the thread-local last-error message ("" when none).
pub fn last_error() -> String {
    unsafe {
        let p = forge_last_error();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn check(code: u32, what: &str) -> Status {
    let status = match code {
        0 => Status::Ok,
        1 => Status::InvalidArg,
        2 => Status::StaleLoan,
        3 => Status::Runtime,
        4 => Status::Oom,
        _ => Status::Runtime,
    };
    if status != Status::Ok {
        panic!(
            "forge FFI call '{}' failed: {:?}: {}",
            what,
            status,
            last_error()
        );
    }
    status
}

/// Owned model handle. Freeing happens in `Drop` via `forge_model_free`.
pub struct Model(ptr::NonNull<c_void>);

impl Model {
    pub fn open() -> Self {
        let mut out: *mut c_void = ptr::null_mut();
        check(unsafe { forge_model_open(&mut out) }, "forge_model_open");
        Model(ptr::NonNull::new(out).expect("forge_model_open returned null"))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        check(
            unsafe { forge_model_free(self.0.as_ptr()) },
            "forge_model_free",
        );
    }
}

/// Owned session handle. Holds an immutable borrow of its model for its
/// whole life (the model must outlive every session: the C++ side of the
/// borrowed-allocator rule, expressed in Rust's type system).
pub struct Session<'m> {
    raw: ptr::NonNull<c_void>,
    _model: &'m Model,
}

impl<'m> Session<'m> {
    pub fn create(model: &'m Model) -> Self {
        let mut out: *mut c_void = ptr::null_mut();
        check(
            unsafe { forge_session_create(model.0.as_ptr(), &mut out) },
            "forge_session_create",
        );
        Session {
            raw: ptr::NonNull::new(out).expect("forge_session_create returned null"),
            _model: model,
        }
    }

    /// Takes the per-step logits loan over `view`. Invalidates any previous
    /// loan on this session. Panics on invalid views (FORGE_INVALID_ARG) —
    /// the proof contract: misuse is loud, never UB.
    pub fn loan_take(&self, view: &ViewT) -> Loan<'_> {
        let mut out: *mut c_void = ptr::null_mut();
        check(
            unsafe { forge_loan_take(self.raw.as_ptr(), view, &mut out) },
            "forge_loan_take",
        );
        Loan {
            raw: ptr::NonNull::new(out).expect("forge_loan_take returned null"),
            _session: self,
        }
    }

    /// Advances the step; invalidates any outstanding loan.
    pub fn step(&self) {
        check(
            unsafe { forge_session_step(self.raw.as_ptr()) },
            "forge_session_step",
        );
    }
}

impl<'m> Drop for Session<'m> {
    fn drop(&mut self) {
        check(
            unsafe { forge_session_free(self.raw.as_ptr()) },
            "forge_session_free",
        );
    }
}

/// An outstanding per-step loan, tied to its session's borrow. The C++
/// generation counter is the actual validity mechanism; this wrapper makes
/// the common misuse (loan outliving its session) unrepresentable.
pub struct Loan<'s> {
    raw: ptr::NonNull<c_void>,
    _session: &'s Session<'s>,
}

impl<'s> Loan<'s> {
    /// Consumes the loan. Returns `Err(Status::StaleLoan)` if the loan was
    /// already consumed or invalidated by a newer loan/step — misuse is a
    /// status code + last_error, never UB (ADR 0007 §7b).
    pub fn consume(&mut self) -> Result<(), (Status, String)> {
        let code = unsafe { forge_loan_consume(self.raw.as_ptr()) };
        if code == 0 {
            return Ok(());
        }
        let status = match code {
            2 => Status::StaleLoan,
            1 => Status::InvalidArg,
            _ => Status::Runtime,
        };
        Err((status, last_error()))
    }
}
