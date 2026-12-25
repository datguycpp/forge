//! Minimal generation CLI driving FORGE through the safe Rust wrappers.
//!
//! Usage:
//!   generate <model dir> --ids 1,2,3 [--max-new N] [--greedy]
//!            [--penalty X] [--seed N] [--capacity N] [--backend auto|cpu|metal]

use forge_ffi::{Backend, Error, Model, Session, SessionOptions, Status};
use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: generate <model dir> --ids 1,2,3 [--max-new N] [--greedy] [--penalty X] [--seed N] [--capacity N] [--backend auto|cpu|metal]";

struct Args {
    model_dir: PathBuf,
    ids: Vec<i32>,
    max_new: Option<usize>,
    greedy: bool,
    penalty: Option<f32>,
    seed: Option<u64>,
    capacity: Option<i64>,
    backend: Backend,
}

fn next_value(iter: &mut impl Iterator<Item = OsString>, flag: &str) -> Result<String, String> {
    let raw = iter
        .next()
        .ok_or_else(|| format!("missing value for {flag}"))?;
    raw.into_string()
        .map_err(|_| format!("value for {flag} is not valid UTF-8"))
}

fn parse_ids(raw: &str) -> Result<Vec<i32>, String> {
    if raw.is_empty() {
        return Err("--ids must not be empty".into());
    }
    let mut ids = Vec::new();
    for part in raw.split(',') {
        let id = part
            .parse::<i32>()
            .map_err(|_| format!("invalid token id: {part}"))?;
        ids.push(id);
    }
    Ok(ids)
}

fn parse_args(args: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let mut iter = args;
    let mut model_dir: Option<PathBuf> = None;
    let mut ids: Option<Vec<i32>> = None;
    let mut max_new: Option<usize> = None;
    let mut greedy = false;
    let mut penalty: Option<f32> = None;
    let mut seed: Option<u64> = None;
    let mut capacity: Option<i64> = None;
    let mut backend: Option<Backend> = None;

    while let Some(arg) = iter.next() {
        match arg.to_str() {
            Some("--ids") => {
                if ids.is_some() {
                    return Err("duplicate --ids".into());
                }
                let val = next_value(&mut iter, "--ids")?;
                ids = Some(parse_ids(&val)?);
            }
            Some("--max-new") => {
                if max_new.is_some() {
                    return Err("duplicate --max-new".into());
                }
                let val = next_value(&mut iter, "--max-new")?;
                max_new = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid --max-new: {val}"))?,
                );
            }
            Some("--greedy") => {
                if greedy {
                    return Err("duplicate --greedy".into());
                }
                greedy = true;
            }
            Some("--penalty") => {
                if penalty.is_some() {
                    return Err("duplicate --penalty".into());
                }
                let val = next_value(&mut iter, "--penalty")?;
                penalty = Some(
                    val.parse::<f32>()
                        .map_err(|_| format!("invalid --penalty: {val}"))?,
                );
            }
            Some("--seed") => {
                if seed.is_some() {
                    return Err("duplicate --seed".into());
                }
                let val = next_value(&mut iter, "--seed")?;
                seed = Some(
                    val.parse::<u64>()
                        .map_err(|_| format!("invalid --seed: {val}"))?,
                );
            }
            Some("--capacity") => {
                if capacity.is_some() {
                    return Err("duplicate --capacity".into());
                }
                let val = next_value(&mut iter, "--capacity")?;
                capacity = Some(
                    val.parse::<i64>()
                        .map_err(|_| format!("invalid --capacity: {val}"))?,
                );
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

    let model_dir = model_dir.ok_or_else(|| "missing <model dir>".to_string())?;
    let ids = ids.ok_or_else(|| "missing --ids".to_string())?;
    Ok(Args {
        model_dir,
        ids,
        max_new,
        greedy,
        penalty,
        seed,
        capacity,
        backend: backend.unwrap_or_default(),
    })
}

fn run(args: &Args) -> Result<(), Error> {
    let model = Model::load_on(&args.model_dir, args.backend)?;
    let info = model.info()?;

    let mut sampling = info.sampling;
    if args.greedy {
        sampling.greedy = true;
    }
    if let Some(p) = args.penalty {
        sampling.repetition_penalty = p;
    }
    if let Some(s) = args.seed {
        sampling.seed = s;
    }

    let capacity = if let Some(cap) = args.capacity {
        cap
    } else if let Some(max_new) = args.max_new {
        let max_pos = usize::try_from(info.max_positions).unwrap_or(usize::MAX);
        if args.ids.len() > max_pos {
            info.max_positions
        } else {
            args.ids.len().saturating_add(max_new).max(1).min(max_pos) as i64
        }
    } else {
        info.max_positions
    };

    let options = SessionOptions {
        capacity,
        max_chunk: 0,
        sampling,
    };
    let mut session = Session::new(&model, &options)?;

    let t0 = Instant::now();
    session.prefill(&args.ids, None)?;

    let mut generated = Vec::new();
    let mut ttft = None;
    let mut decode_start = None;
    let mut decode_steps = 0usize;
    let stop_reason;

    loop {
        if args.max_new == Some(generated.len()) {
            stop_reason = "max-new";
            break;
        }
        let id = session.logits()?.sample()?;
        if ttft.is_none() {
            let now = Instant::now();
            ttft = Some(now.duration_since(t0));
            decode_start = Some(now);
        }
        if info.stop_ids.binary_search(&id).is_ok() {
            stop_reason = "stop-id";
            break;
        }
        generated.push(id);
        if args.max_new == Some(generated.len()) {
            stop_reason = "max-new";
            break;
        }
        match session.decode(id, None) {
            Ok(()) => decode_steps += 1,
            Err(e) if e.status == Status::Capacity => {
                stop_reason = "capacity";
                break;
            }
            Err(e) => return Err(e),
        }
    }

    let out = generated
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    println!("{out}");

    let ttft_ms = ttft.map_or(0.0, |d| d.as_secs_f64() * 1000.0);
    let decode_tps = match decode_start {
        Some(start) if decode_steps > 0 => {
            let secs = start.elapsed().as_secs_f64();
            if secs > 0.0 {
                decode_steps as f64 / secs
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    eprintln!("stop: {stop_reason}, ttft_ms: {ttft_ms:.3}, decode_tok_s: {decode_tps:.2}");
    match info.backend {
        Backend::Cpu => eprintln!("backend: cpu"),
        Backend::Metal => {
            let stats = session.stats()?;
            eprintln!(
                "backend: metal ({}), gpu: {} command buffers, {} dispatches, {:.3} s",
                info.device_name,
                stats.gpu_command_buffers,
                stats.gpu_dispatches,
                stats.gpu_seconds
            );
        }
        Backend::Auto => unreachable!("resolved backend is cpu or metal"),
    }
    Ok(())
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
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::from(1)
        }
    }
}
