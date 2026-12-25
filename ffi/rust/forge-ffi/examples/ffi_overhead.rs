//! Measures the C ABI boundary cost relative to a decode step (ADR 0007 §5, ADR 0017).
//!
//! Usage:
//!   ffi_overhead <model dir> [--steps N] [--context N] [--backend auto|cpu|metal]

use forge_ffi::{
    last_error, sys, Backend, CancelToken, Model, Sampling, Session, SessionOptions, Status,
};
use std::env;
use std::ffi::{CString, OsString};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::ptr;
use std::time::{Duration, Instant};

const USAGE: &str =
    "usage: ffi_overhead <model dir> [--steps N] [--context N] [--backend auto|cpu|metal]";
const MIN_BATCH_DURATION: Duration = Duration::from_millis(1);
const BATCHES: usize = 30;

struct Args {
    model_dir: PathBuf,
    steps: usize,
    context: usize,
    backend: Backend,
}

fn next_value(iter: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<String, String> {
    let raw = iter
        .next()
        .ok_or_else(|| format!("missing value for {flag}"))?;
    raw.into_string()
        .map_err(|_| format!("value for {flag} is not valid UTF-8"))
}

fn parse_args(args: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let mut iter = args;
    let mut model_dir: Option<PathBuf> = None;
    let mut steps: Option<usize> = None;
    let mut context: Option<usize> = None;
    let mut backend: Option<Backend> = None;

    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--steps") => {
                if steps.is_some() {
                    return Err("duplicate --steps".into());
                }
                let val = next_value(&mut iter, "--steps")?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --steps: {val}"))?;
                if n == 0 {
                    return Err("--steps must be >= 1".into());
                }
                steps = Some(n);
            }
            Some("--context") => {
                if context.is_some() {
                    return Err("duplicate --context".into());
                }
                let val = next_value(&mut iter, "--context")?;
                let n = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --context: {val}"))?;
                if n == 0 {
                    return Err("--context must be >= 1".into());
                }
                context = Some(n);
            }
            Some("--backend") => {
                if backend.is_some() {
                    return Err("duplicate --backend".into());
                }
                let val = next_value(&mut iter, "--backend")?;
                backend = Some(match val.as_str() {
                    "auto" => Backend::Auto,
                    "cpu" => Backend::Cpu,
                    "metal" => Backend::Metal,
                    _ => return Err(format!("invalid --backend: {val}")),
                });
            }
            Some(flag) if flag.starts_with('-') => {
                return Err(format!("unknown option: {flag}"));
            }
            _ => {
                if model_dir.is_some() {
                    return Err("unexpected extra positional argument".into());
                }
                model_dir = Some(PathBuf::from(arg));
            }
        }
    }

    Ok(Args {
        model_dir: model_dir.ok_or_else(|| "missing <model dir>".to_string())?,
        steps: steps.unwrap_or(30),
        context: context.unwrap_or(16),
        backend: backend.unwrap_or_default(),
    })
}

fn percentile(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(f64::total_cmp);
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn measure_batched(mut f: impl FnMut()) -> (f64, f64, usize) {
    let mut batch = 1024usize;
    loop {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        let elapsed = start.elapsed();
        if elapsed >= MIN_BATCH_DURATION {
            break;
        }
        let ns = elapsed.as_nanos().max(1) as f64;
        let target_ns = MIN_BATCH_DURATION.as_nanos() as f64 * 1.5;
        let scale = (target_ns / ns).ceil().clamp(2.0, 64.0) as usize;
        batch = batch.saturating_mul(scale);
    }

    let mut ns_per_call = Vec::with_capacity(BATCHES);
    for _ in 0..BATCHES {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        let elapsed = start.elapsed();
        ns_per_call.push(elapsed.as_nanos() as f64 / batch as f64);
    }
    let median = percentile(&mut ns_per_call, 0.50);
    let p90 = percentile(&mut ns_per_call, 0.90);
    (median, p90, batch)
}

/// Raw session handle used to time `logits + forge_view_check + loan_consume`
/// directly, because the safe `Logits` wrapper consumes only via `sample`.
struct RawSession {
    model: *mut sys::forge_model_t,
    session: *mut sys::forge_session_t,
}

impl RawSession {
    fn new(dir: &Path, backend: Backend, capacity: i64, context: &[i32]) -> Result<Self, String> {
        #[cfg(unix)]
        let bytes = std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()).to_vec();
        #[cfg(not(unix))]
        let bytes = dir
            .to_str()
            .ok_or_else(|| "model path is not valid UTF-8".to_string())?
            .as_bytes()
            .to_vec();
        let cdir = CString::new(bytes).map_err(|_| "model path contains NUL".to_string())?;
        let raw_backend = match backend {
            Backend::Auto => sys::FORGE_BACKEND_AUTO,
            Backend::Cpu => sys::FORGE_BACKEND_CPU,
            Backend::Metal => sys::FORGE_BACKEND_METAL,
        };
        let mut model = ptr::null_mut();
        // SAFETY: `cdir` is NUL-terminated and `model` is a valid out pointer.
        if unsafe {
            sys::forge_model_load(
                cdir.as_ptr(),
                raw_backend,
                sys::FORGE_WEIGHTS_AUTO,
                &mut model,
            )
        } != sys::FORGE_OK
        {
            return Err(last_error());
        }
        let options = sys::forge_session_options_t {
            capacity,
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
        let mut session = ptr::null_mut();
        // SAFETY: `model` is live; `options` and `session` are valid locals.
        let status = unsafe { sys::forge_session_create(model, &options, &mut session) };
        if status != sys::FORGE_OK {
            let err = last_error();
            // SAFETY: `model` is live and freed here on error.
            unsafe { sys::forge_model_free(model) };
            return Err(err);
        }
        // SAFETY: `session` is live and `context` has `context.len()` elements.
        let status = unsafe {
            sys::forge_session_prefill(session, context.as_ptr(), context.len() as u64, ptr::null())
        };
        if status != sys::FORGE_OK {
            let err = last_error();
            // SAFETY: both handles are live and freed in reverse order.
            unsafe {
                sys::forge_session_free(session);
                sys::forge_model_free(model);
            }
            return Err(err);
        }
        Ok(RawSession { model, session })
    }

    fn loan_roundtrip(&self) -> Result<(), String> {
        let mut loan = sys::forge_loan_t::default();
        let mut view = std::mem::MaybeUninit::uninit();
        // SAFETY: `self.session` is live and both out pointers have room.
        let st = unsafe { sys::forge_session_logits(self.session, &mut loan, view.as_mut_ptr()) };
        if st != sys::FORGE_OK {
            return Err(last_error());
        }
        // SAFETY: `forge_session_logits` returned FORGE_OK and initialized `view`.
        let view = unsafe { view.assume_init() };
        // SAFETY: `view` points into session-owned metadata that is still live.
        let st = unsafe { sys::forge_view_check(&view) };
        if st != sys::FORGE_OK {
            return Err(last_error());
        }
        black_box(view.data);
        black_box(loan);
        // SAFETY: `self.session` is live and `loan` was just issued.
        let st = unsafe { sys::forge_loan_consume(self.session, loan) };
        if st != sys::FORGE_OK {
            return Err(last_error());
        }
        Ok(())
    }
}

impl Drop for RawSession {
    fn drop(&mut self) {
        // SAFETY: both handles are live and freed once in reverse order.
        unsafe {
            sys::forge_session_free(self.session);
            sys::forge_model_free(self.model);
        }
    }
}

fn run(args: &Args) -> Result<ExitCode, String> {
    let model = Model::load_on(&args.model_dir, args.backend).map_err(|e| e.to_string())?;
    let info = model.info().map_err(|e| e.to_string())?;
    let max_pos = usize::try_from(info.max_positions).map_err(|_| "invalid max_positions")?;
    if args.context >= max_pos {
        return Err(format!(
            "--context {} must be less than max_positions {max_pos}",
            args.context
        ));
    }
    let capacity = max_pos as i64;
    let prompt: Vec<i32> = (0..args.context)
        .map(|i| (i as i64 % info.vocab_size.max(1)) as i32)
        .collect();

    let options = SessionOptions {
        capacity,
        max_chunk: 0,
        sampling: Sampling {
            greedy: true,
            ..Sampling::default()
        },
    };
    let mut session = Session::new(&model, &options).map_err(|e| e.to_string())?;
    session.prefill(&prompt, None).map_err(|e| e.to_string())?;

    // Warm up two decode steps before timing T_step.
    for _ in 0..2 {
        if session.len().map_err(|e| e.to_string())? == max_pos {
            session.truncate(args.context).map_err(|e| e.to_string())?;
        }
        session
            .decode(black_box(0), None)
            .map_err(|e| e.to_string())?;
    }

    let mut step_ns = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        if session.len().map_err(|e| e.to_string())? == max_pos {
            session.truncate(args.context).map_err(|e| e.to_string())?;
        }
        let start = Instant::now();
        session
            .decode(black_box(0), None)
            .map_err(|e| e.to_string())?;
        step_ns.push(start.elapsed().as_nanos() as f64);
    }
    let t_step_med = percentile(&mut step_ns, 0.50);
    let t_step_p90 = percentile(&mut step_ns, 0.90);

    // (a) `len`: a call that does nothing else.
    let (len_med, len_p90, len_batch) = measure_batched(|| {
        let n = session.len().expect("len");
        let _ = black_box(n);
    });

    // (b) `logits + forge_view_check + loan_consume`: the complete loan path.
    let raw = RawSession::new(&args.model_dir, args.backend, capacity, &prompt)?;
    let (loan_med, loan_p90, loan_batch) = measure_batched(|| {
        raw.loan_roundtrip().expect("loan roundtrip");
    });

    // (c) `decode` refused at entry because cancel is set.
    let cancel = CancelToken::new().map_err(|e| e.to_string())?;
    cancel.cancel().map_err(|e| e.to_string())?;
    let (cancel_med, cancel_p90, cancel_batch) = measure_batched(|| {
        let res = session.decode(black_box(0), Some(&cancel));
        assert_eq!(
            res.as_ref().err().map(|e| e.status),
            Some(Status::Cancelled)
        );
        let _ = black_box(res);
    });

    let boundary_med = loan_med + cancel_med + len_med;
    let boundary_p90 = loan_p90 + cancel_p90 + len_p90;
    let ratio_pct = (boundary_med / t_step_med) * 100.0;

    println!(
        "{:<34} {:>12} {:>12} {:>10}",
        "Measurement", "Median (ns)", "P90 (ns)", "Batch"
    );
    println!("{:-<72}", "");
    println!(
        "{:<34} {:>12.1} {:>12.1} {:>10}",
        "T_step (decode)", t_step_med, t_step_p90, 1
    );
    println!(
        "{:<34} {:>12.1} {:>12.1} {:>10}",
        "(a) len", len_med, len_p90, len_batch
    );
    println!(
        "{:<34} {:>12.1} {:>12.1} {:>10}",
        "(b) logits+view_check+consume", loan_med, loan_p90, loan_batch
    );
    println!(
        "{:<34} {:>12.1} {:>12.1} {:>10}",
        "(c) cancelled decode", cancel_med, cancel_p90, cancel_batch
    );
    println!("{:-<72}", "");
    println!(
        "{:<34} {:>12.1} {:>12.1} {:>10}",
        "Boundary upper est. (b+c+a)", boundary_med, boundary_p90, "-"
    );
    println!("Ratio to T_step: {ratio_pct:.4}% (budget: < 1.0%)");

    if ratio_pct >= 1.0 {
        Ok(ExitCode::from(1))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn main() -> ExitCode {
    let args = match parse_args(env::args_os().skip(1)) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}
