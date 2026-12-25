//! Safe Rust wrappers over FORGE's C ABI (ADR 0007 §3, ADR 0017).
//!
//! [`sys`] holds the raw declarations. The wrappers own the C++ side of every
//! handle and free it in `Drop`; `&mut self` keeps a session to one call at a
//! time, and [`Logits`] borrows its session, so a stale loan cannot be written.

use std::ffi::{CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

/// The raw C ABI of `forge_ffi.h`, hand-written (ADR 0017).
#[allow(non_camel_case_types)]
pub mod sys {
    use std::mem::{offset_of, size_of};
    use std::os::raw::c_char;

    pub type forge_status = u32;
    pub const FORGE_OK: forge_status = 0;
    pub const FORGE_INVALID_ARG: forge_status = 1;
    pub const FORGE_STALE_LOAN: forge_status = 2;
    pub const FORGE_RUNTIME: forge_status = 3;
    pub const FORGE_OOM: forge_status = 4;
    pub const FORGE_CANCELLED: forge_status = 5;
    pub const FORGE_CAPACITY: forge_status = 6;
    pub const FORGE_BAD_MODEL: forge_status = 7;
    pub const FORGE_UNAVAILABLE: forge_status = 8;

    pub const FORGE_BACKEND_AUTO: u32 = 0;
    pub const FORGE_BACKEND_CPU: u32 = 1;
    pub const FORGE_BACKEND_METAL: u32 = 2;

    pub const FORGE_WEIGHTS_AUTO: u32 = 0;
    pub const FORGE_WEIGHTS_F32: u32 = 1;
    pub const FORGE_WEIGHTS_BF16: u32 = 2;
    pub const FORGE_WEIGHTS_INT8: u32 = 3;
    pub const FORGE_WEIGHTS_INT4: u32 = 4;

    #[repr(C)]
    pub struct forge_model_t {
        _opaque: [u8; 0],
    }
    #[repr(C)]
    pub struct forge_session_t {
        _opaque: [u8; 0],
    }
    #[repr(C)]
    pub struct forge_cancel_t {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct forge_view_t {
        pub data: *const f32,
        pub shape: *const i64,
        pub strides: *const i64,
        pub dtype_code: u32,
        pub rank: u32,
        pub byte_len: u64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct forge_loan_t {
        pub session_id: u64,
        pub generation: u64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct forge_sampling_t {
        pub temperature: f32,
        pub top_k: i32,
        pub top_p: f32,
        pub repetition_penalty: f32,
        pub greedy: u32,
        pub reserved: u32,
        pub seed: u64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct forge_model_info_t {
        pub vocab_size: i64,
        pub max_positions: i64,
        pub weight_bytes: u64,
        pub stop_ids: *const i32,
        pub stop_id_count: u64,
        pub sampling: forge_sampling_t,
        pub backend: u32,
        pub weights: u32,
        pub device_name: *const c_char,
        pub fallback_reason: *const c_char,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct forge_session_stats_t {
        pub state_bytes: u64,
        pub weight_bytes_shared: u64,
        pub weight_bytes_copied: u64,
        pub gpu_command_buffers: u64,
        pub gpu_dispatches: u64,
        pub gpu_seconds: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct forge_session_options_t {
        pub capacity: i64,
        pub max_chunk: i64,
        pub sampling: forge_sampling_t,
    }

    // The same numbers as the static_asserts of ffi/forge_ffi.cpp.
    const _: () = {
        assert!(size_of::<forge_view_t>() == 40);
        assert!(offset_of!(forge_view_t, data) == 0);
        assert!(offset_of!(forge_view_t, shape) == 8);
        assert!(offset_of!(forge_view_t, strides) == 16);
        assert!(offset_of!(forge_view_t, dtype_code) == 24);
        assert!(offset_of!(forge_view_t, rank) == 28);
        assert!(offset_of!(forge_view_t, byte_len) == 32);
        assert!(size_of::<forge_loan_t>() == 16);
        assert!(offset_of!(forge_loan_t, session_id) == 0);
        assert!(offset_of!(forge_loan_t, generation) == 8);
        assert!(size_of::<forge_sampling_t>() == 32);
        assert!(offset_of!(forge_sampling_t, temperature) == 0);
        assert!(offset_of!(forge_sampling_t, top_k) == 4);
        assert!(offset_of!(forge_sampling_t, top_p) == 8);
        assert!(offset_of!(forge_sampling_t, repetition_penalty) == 12);
        assert!(offset_of!(forge_sampling_t, greedy) == 16);
        assert!(offset_of!(forge_sampling_t, reserved) == 20);
        assert!(offset_of!(forge_sampling_t, seed) == 24);
        assert!(size_of::<forge_model_info_t>() == 96);
        assert!(offset_of!(forge_model_info_t, vocab_size) == 0);
        assert!(offset_of!(forge_model_info_t, max_positions) == 8);
        assert!(offset_of!(forge_model_info_t, weight_bytes) == 16);
        assert!(offset_of!(forge_model_info_t, stop_ids) == 24);
        assert!(offset_of!(forge_model_info_t, stop_id_count) == 32);
        assert!(offset_of!(forge_model_info_t, sampling) == 40);
        assert!(offset_of!(forge_model_info_t, backend) == 72);
        assert!(offset_of!(forge_model_info_t, weights) == 76);
        assert!(offset_of!(forge_model_info_t, device_name) == 80);
        assert!(offset_of!(forge_model_info_t, fallback_reason) == 88);
        assert!(size_of::<forge_session_stats_t>() == 48);
        assert!(offset_of!(forge_session_stats_t, state_bytes) == 0);
        assert!(offset_of!(forge_session_stats_t, weight_bytes_shared) == 8);
        assert!(offset_of!(forge_session_stats_t, weight_bytes_copied) == 16);
        assert!(offset_of!(forge_session_stats_t, gpu_command_buffers) == 24);
        assert!(offset_of!(forge_session_stats_t, gpu_dispatches) == 32);
        assert!(offset_of!(forge_session_stats_t, gpu_seconds) == 40);
        assert!(size_of::<forge_session_options_t>() == 48);
        assert!(offset_of!(forge_session_options_t, capacity) == 0);
        assert!(offset_of!(forge_session_options_t, max_chunk) == 8);
        assert!(offset_of!(forge_session_options_t, sampling) == 16);
    };

    extern "C" {
        pub fn forge_last_error() -> *const c_char;
        pub fn forge_view_check(view: *const forge_view_t) -> forge_status;
        pub fn forge_model_load(
            dir: *const c_char,
            backend: u32,
            weights: u32,
            out: *mut *mut forge_model_t,
        ) -> forge_status;
        pub fn forge_model_info(
            model: *const forge_model_t,
            out: *mut forge_model_info_t,
        ) -> forge_status;
        pub fn forge_model_free(model: *mut forge_model_t) -> forge_status;
        pub fn forge_session_bytes(
            model: *const forge_model_t,
            options: *const forge_session_options_t,
            out: *mut u64,
        ) -> forge_status;
        pub fn forge_session_create(
            model: *const forge_model_t,
            options: *const forge_session_options_t,
            out: *mut *mut forge_session_t,
        ) -> forge_status;
        pub fn forge_session_free(session: *mut forge_session_t) -> forge_status;
        pub fn forge_session_stats(
            session: *const forge_session_t,
            out: *mut forge_session_stats_t,
        ) -> forge_status;
        pub fn forge_session_length(session: *const forge_session_t, out: *mut i64)
            -> forge_status;
        pub fn forge_session_truncate(session: *mut forge_session_t, length: i64) -> forge_status;
        pub fn forge_session_set_sampling(
            session: *mut forge_session_t,
            sampling: *const forge_sampling_t,
        ) -> forge_status;
        pub fn forge_session_prefill(
            session: *mut forge_session_t,
            ids: *const i32,
            count: u64,
            cancel: *const forge_cancel_t,
        ) -> forge_status;
        pub fn forge_session_decode(
            session: *mut forge_session_t,
            id: i32,
            cancel: *const forge_cancel_t,
        ) -> forge_status;
        pub fn forge_session_logits(
            session: *mut forge_session_t,
            loan: *mut forge_loan_t,
            view: *mut forge_view_t,
        ) -> forge_status;
        pub fn forge_loan_consume(
            session: *mut forge_session_t,
            loan: forge_loan_t,
        ) -> forge_status;
        pub fn forge_session_sample(
            session: *mut forge_session_t,
            loan: forge_loan_t,
            out_id: *mut i32,
        ) -> forge_status;
        pub fn forge_cancel_create(out: *mut *mut forge_cancel_t) -> forge_status;
        pub fn forge_cancel_set(cancel: *mut forge_cancel_t, cancelled: u32) -> forge_status;
        pub fn forge_cancel_free(cancel: *mut forge_cancel_t) -> forge_status;
    }
}

/// Why a call failed: the status of `forge_ffi.h` without `FORGE_OK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    InvalidArg,
    StaleLoan,
    Runtime,
    Oom,
    Cancelled,
    Capacity,
    BadModel,
    Unavailable,
}

/// Where a model runs (ADR 0004).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Backend {
    Auto,
    #[default]
    Cpu,
    Metal,
}

impl Backend {
    fn raw(self) -> u32 {
        match self {
            Backend::Auto => sys::FORGE_BACKEND_AUTO,
            Backend::Cpu => sys::FORGE_BACKEND_CPU,
            Backend::Metal => sys::FORGE_BACKEND_METAL,
        }
    }
}

/// How weight matrices are held in memory (ADR 0018).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Weights {
    #[default]
    Auto,
    F32,
    Bf16,
    Int8,
    Int4,
}

impl Weights {
    fn raw(self) -> u32 {
        match self {
            Weights::Auto => sys::FORGE_WEIGHTS_AUTO,
            Weights::F32 => sys::FORGE_WEIGHTS_F32,
            Weights::Bf16 => sys::FORGE_WEIGHTS_BF16,
            Weights::Int8 => sys::FORGE_WEIGHTS_INT8,
            Weights::Int4 => sys::FORGE_WEIGHTS_INT4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub status: Status,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.status, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The message of the last failed call on this thread ("" when none).
pub fn last_error() -> String {
    // SAFETY: forge_last_error never returns null; the string is NUL-terminated
    // and is copied before any other call on this thread.
    unsafe { CStr::from_ptr(sys::forge_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Turns the status of the call just made on this thread into a `Result`.
fn check(code: sys::forge_status) -> Result<()> {
    let status = match code {
        sys::FORGE_OK => return Ok(()),
        sys::FORGE_INVALID_ARG => Status::InvalidArg,
        sys::FORGE_STALE_LOAN => Status::StaleLoan,
        sys::FORGE_OOM => Status::Oom,
        sys::FORGE_CANCELLED => Status::Cancelled,
        sys::FORGE_CAPACITY => Status::Capacity,
        sys::FORGE_BAD_MODEL => Status::BadModel,
        sys::FORGE_UNAVAILABLE => Status::Unavailable,
        _ => Status::Runtime,
    };
    Err(Error {
        status,
        message: last_error(),
    })
}

/// For `Drop`: freeing a live handle cannot fail; if it does, say so, but never
/// while already unwinding.
fn freed(code: sys::forge_status) {
    if let Err(e) = check(code) {
        if !std::thread::panicking() {
            panic!("freeing a forge handle failed: {e}");
        }
    }
}

fn non_null<T>(p: *mut T) -> Result<NonNull<T>> {
    NonNull::new(p).ok_or_else(|| Error {
        status: Status::Runtime,
        message: "the library returned a null handle".into(),
    })
}

/// The sampler's parameters (ADR 0013).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub greedy: bool,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            greedy: false,
            seed: 0,
        }
    }
}

impl Sampling {
    fn raw(&self) -> sys::forge_sampling_t {
        sys::forge_sampling_t {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            greedy: u32::from(self.greedy),
            reserved: 0,
            seed: self.seed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionOptions {
    /// Longest sequence, 1 ..= the model's `max_positions`.
    pub capacity: i64,
    /// Prefill chunk; 0 chooses the default.
    pub max_chunk: i64,
    pub sampling: Sampling,
}

impl SessionOptions {
    fn raw(&self) -> sys::forge_session_options_t {
        sys::forge_session_options_t {
            capacity: self.capacity,
            max_chunk: self.max_chunk,
            sampling: self.sampling.raw(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub vocab_size: i64,
    pub max_positions: i64,
    pub weight_bytes: u64,
    /// The ids that end a generation, ascending.
    pub stop_ids: Vec<i32>,
    pub sampling: Sampling,
    pub backend: Backend,
    pub weights: Weights,
    /// The GPU's name, or "" on the CPU.
    pub device_name: String,
    /// Why `Backend::Auto` fell back to the CPU, or "".
    pub fallback_reason: String,
}

/// What a session uses and what the GPU did for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionStats {
    pub state_bytes: u64,
    pub weight_bytes_shared: u64,
    pub weight_bytes_copied: u64,
    pub gpu_command_buffers: u64,
    pub gpu_dispatches: u64,
    pub gpu_seconds: f64,
}

/// A loaded model.
pub struct Model(NonNull<sys::forge_model_t>);

// SAFETY: forge_ffi.h lets any number of threads use a model at once, and it is
// immutable after loading.
unsafe impl Send for Model {}
// SAFETY: as above.
unsafe impl Sync for Model {}

impl Model {
    /// Loads a model on the CPU with [`Weights::Auto`].
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, Backend::Cpu)
    }

    /// Loads a model on the requested backend with [`Weights::Auto`].
    pub fn load_on(dir: &Path, backend: Backend) -> Result<Self> {
        Self::load_with(dir, backend, Weights::Auto)
    }

    /// Loads a model on the requested backend with the requested weight type.
    pub fn load_with(dir: &Path, backend: Backend, weights: Weights) -> Result<Self> {
        #[cfg(unix)]
        let bytes = std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()).to_vec();
        #[cfg(not(unix))]
        let bytes = dir
            .to_str()
            .ok_or_else(|| Error {
                status: Status::InvalidArg,
                message: "the model path is not Unicode".into(),
            })?
            .as_bytes()
            .to_vec();
        let dir = CString::new(bytes).map_err(|_| Error {
            status: Status::InvalidArg,
            message: "the model path holds a NUL byte".into(),
        })?;
        let mut out = ptr::null_mut();
        // SAFETY: `dir` is NUL-terminated and lives through the call; `out` is a
        // valid place for a handle.
        check(unsafe {
            sys::forge_model_load(dir.as_ptr(), backend.raw(), weights.raw(), &mut out)
        })?;
        non_null(out).map(Model)
    }

    pub fn info(&self) -> Result<ModelInfo> {
        let mut out = std::mem::MaybeUninit::<sys::forge_model_info_t>::uninit();
        // SAFETY: the handle is live; `out` has room for the struct.
        check(unsafe { sys::forge_model_info(self.0.as_ptr(), out.as_mut_ptr()) })?;
        // SAFETY: a call that returned FORGE_OK wrote the whole struct.
        let info = unsafe { out.assume_init() };
        // SAFETY: stop_ids is non-null and holds stop_id_count ids while the
        // model lives; they are copied here.
        let stop_ids =
            unsafe { std::slice::from_raw_parts(info.stop_ids, info.stop_id_count as usize) };
        let backend = match info.backend {
            sys::FORGE_BACKEND_CPU => Backend::Cpu,
            sys::FORGE_BACKEND_METAL => Backend::Metal,
            other => {
                return Err(Error {
                    status: Status::Runtime,
                    message: format!("unknown backend code {other}"),
                });
            }
        };
        let weights = match info.weights {
            sys::FORGE_WEIGHTS_F32 => Weights::F32,
            sys::FORGE_WEIGHTS_BF16 => Weights::Bf16,
            sys::FORGE_WEIGHTS_INT8 => Weights::Int8,
            sys::FORGE_WEIGHTS_INT4 => Weights::Int4,
            other => {
                return Err(Error {
                    status: Status::Runtime,
                    message: format!("unknown weights code {other}"),
                });
            }
        };
        // SAFETY: forge_ffi.h guarantees both pointers are non-null
        // NUL-terminated strings that live as long as the model.
        let device_name = unsafe { CStr::from_ptr(info.device_name) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: as above.
        let fallback_reason = unsafe { CStr::from_ptr(info.fallback_reason) }
            .to_string_lossy()
            .into_owned();
        let s = info.sampling;
        Ok(ModelInfo {
            vocab_size: info.vocab_size,
            max_positions: info.max_positions,
            weight_bytes: info.weight_bytes,
            stop_ids: stop_ids.to_vec(),
            sampling: Sampling {
                temperature: s.temperature,
                top_k: s.top_k,
                top_p: s.top_p,
                repetition_penalty: s.repetition_penalty,
                greedy: s.greedy != 0,
                seed: s.seed,
            },
            backend,
            weights,
            device_name,
            fallback_reason,
        })
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: the handle is live and is not used again.
        freed(unsafe { sys::forge_model_free(self.0.as_ptr()) });
    }
}

struct CancelHandle(NonNull<sys::forge_cancel_t>);

// SAFETY: forge_cancel_set may be called from any thread while the handle
// lives, and the sessions only read the flag (an atomic).
unsafe impl Send for CancelHandle {}
// SAFETY: as above.
unsafe impl Sync for CancelHandle {}

impl Drop for CancelHandle {
    fn drop(&mut self) {
        // SAFETY: the last owner is gone, so no call can be using the handle.
        freed(unsafe { sys::forge_cancel_free(self.0.as_ptr()) });
    }
}

/// A flag that stops `prefill` and `decode`. Clones share it. It stays set
/// until [`CancelToken::clear`].
#[derive(Clone)]
pub struct CancelToken(Arc<CancelHandle>);

impl CancelToken {
    pub fn new() -> Result<Self> {
        let mut out = ptr::null_mut();
        // SAFETY: `out` is a valid place for a handle.
        check(unsafe { sys::forge_cancel_create(&mut out) })?;
        non_null(out).map(|raw| CancelToken(Arc::new(CancelHandle(raw))))
    }

    pub fn cancel(&self) -> Result<()> {
        self.set(1)
    }

    pub fn clear(&self) -> Result<()> {
        self.set(0)
    }

    fn set(&self, cancelled: u32) -> Result<()> {
        // SAFETY: the Arc keeps the handle alive.
        check(unsafe { sys::forge_cancel_set((self.0).0.as_ptr(), cancelled) })
    }

    fn raw(token: Option<&CancelToken>) -> *const sys::forge_cancel_t {
        token.map_or(ptr::null(), |t| (t.0).0.as_ptr())
    }
}

/// One sequence on a model: its KV cache, sampler and ids. It keeps the model's
/// weights alive by itself, so it borrows nothing.
pub struct Session(NonNull<sys::forge_session_t>);

// SAFETY: a session may be used from any thread, one call at a time. It is not
// Sync (NonNull), and every call that changes it takes `&mut self`.
unsafe impl Send for Session {}

impl Session {
    /// What a session with these options takes for its cache and scratch.
    pub fn bytes_required(model: &Model, options: &SessionOptions) -> Result<u64> {
        let mut out = 0;
        // SAFETY: the model is live, the other two point to local values.
        check(unsafe { sys::forge_session_bytes(model.0.as_ptr(), &options.raw(), &mut out) })?;
        Ok(out)
    }

    pub fn new(model: &Model, options: &SessionOptions) -> Result<Self> {
        let mut out = ptr::null_mut();
        // SAFETY: the model is live; `options` lives through the call.
        check(unsafe { sys::forge_session_create(model.0.as_ptr(), &options.raw(), &mut out) })?;
        non_null(out).map(Session)
    }

    /// Memory usage and cumulative GPU counters for this session.
    pub fn stats(&self) -> Result<SessionStats> {
        let mut out = std::mem::MaybeUninit::<sys::forge_session_stats_t>::uninit();
        // SAFETY: the handle is live; `out` has room for the struct.
        check(unsafe { sys::forge_session_stats(self.0.as_ptr(), out.as_mut_ptr()) })?;
        // SAFETY: a call that returned FORGE_OK wrote the whole struct.
        let stats = unsafe { out.assume_init() };
        Ok(SessionStats {
            state_bytes: stats.state_bytes,
            weight_bytes_shared: stats.weight_bytes_shared,
            weight_bytes_copied: stats.weight_bytes_copied,
            gpu_command_buffers: stats.gpu_command_buffers,
            gpu_dispatches: stats.gpu_dispatches,
            gpu_seconds: stats.gpu_seconds,
        })
    }

    /// The number of ids held.
    pub fn len(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the handle is live; the session is not Sync, so no other
        // thread is in a call on it.
        check(unsafe { sys::forge_session_length(self.0.as_ptr(), &mut out) })?;
        Ok(out as usize)
    }

    pub fn is_empty(&self) -> Result<bool> {
        self.len().map(|n| n == 0)
    }

    /// Keeps the first `length` ids. The logits are gone.
    pub fn truncate(&mut self, length: usize) -> Result<()> {
        // A length that does not fit i64 is refused by the library as well.
        let length = i64::try_from(length).unwrap_or(i64::MAX);
        // SAFETY: the handle is live and exclusively borrowed.
        check(unsafe { sys::forge_session_truncate(self.0.as_ptr(), length) })
    }

    /// New parameters; the random numbers restart from the seed.
    pub fn set_sampling(&mut self, sampling: &Sampling) -> Result<()> {
        // SAFETY: the handle is live and exclusively borrowed.
        check(unsafe { sys::forge_session_set_sampling(self.0.as_ptr(), &sampling.raw()) })
    }

    pub fn prefill(&mut self, ids: &[i32], cancel: Option<&CancelToken>) -> Result<()> {
        // SAFETY: the handle is live and exclusively borrowed; `ids` holds the
        // count passed; the token outlives the call.
        check(unsafe {
            sys::forge_session_prefill(
                self.0.as_ptr(),
                ids.as_ptr(),
                ids.len() as u64,
                CancelToken::raw(cancel),
            )
        })
    }

    pub fn decode(&mut self, id: i32, cancel: Option<&CancelToken>) -> Result<()> {
        // SAFETY: as in prefill.
        check(unsafe { sys::forge_session_decode(self.0.as_ptr(), id, CancelToken::raw(cancel)) })
    }

    /// Borrows the logits of the last prefill or decode.
    pub fn logits(&mut self) -> Result<Logits<'_>> {
        let mut loan = sys::forge_loan_t::default();
        let mut view = std::mem::MaybeUninit::<sys::forge_view_t>::uninit();
        // SAFETY: the handle is live and exclusively borrowed; both out
        // pointers have room.
        check(unsafe { sys::forge_session_logits(self.0.as_ptr(), &mut loan, view.as_mut_ptr()) })?;
        // SAFETY: a call that returned FORGE_OK wrote the view.
        let view = unsafe { view.assume_init() };
        Ok(Logits {
            session: self,
            loan,
            view,
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the handle is live and is not used again.
        freed(unsafe { sys::forge_session_free(self.0.as_ptr()) });
    }
}

/// The logits of a session's last step, and the loan to sample from them. It
/// holds the session mutably, so nothing can change under the slice.
pub struct Logits<'a> {
    session: &'a mut Session,
    loan: sys::forge_loan_t,
    view: sys::forge_view_t,
}

impl Logits<'_> {
    /// The vocabulary's logits.
    pub fn as_slice(&self) -> Result<&[f32]> {
        // SAFETY: the view and its shape and stride arrays belong to the
        // session, which is borrowed for as long as `self`.
        check(unsafe { sys::forge_view_check(&self.view) })?;
        // SAFETY: the check passed, so rank >= 1 and both arrays have entries.
        let (len, stride) = unsafe { (*self.view.shape, *self.view.strides) };
        if self.view.rank != 1 || stride != 1 {
            return Err(Error {
                status: Status::Runtime,
                message: "the logits view is not contiguous".into(),
            });
        }
        // SAFETY: the check showed data to hold `len` F32 values, and nothing
        // writes them while the session is borrowed.
        Ok(unsafe { std::slice::from_raw_parts(self.view.data, len as usize) })
    }

    /// Consumes the loan and draws the next token. It is not appended.
    pub fn sample(self) -> Result<i32> {
        let mut id = 0;
        // SAFETY: the handle is live and exclusively borrowed.
        check(unsafe { sys::forge_session_sample(self.session.0.as_ptr(), self.loan, &mut id) })?;
        Ok(id)
    }
}
