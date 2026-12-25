//! Generation, concurrency, error, cancellation, and stale-loan tests for `forge-ffi`.

use forge_ffi::{
    last_error, sys, Backend, CancelToken, Model, Sampling, Session, SessionOptions, Status,
    Weights,
};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Barrier};
use std::thread;

fn tied_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/data/tiny_model/tied")
}

fn untied_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/data/tiny_model/untied")
}

fn tiny_expected_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/data/cli/tiny_expected.json")
}

fn greedy_sampling(penalty: f32) -> Sampling {
    Sampling {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: penalty,
        greedy: true,
        seed: 0,
    }
}

fn uncached_logits(model: &Model, seq: &[i32]) -> Vec<f32> {
    let options = SessionOptions {
        capacity: seq.len() as i64,
        max_chunk: 0,
        sampling: greedy_sampling(1.0),
    };
    let mut session = Session::new(model, &options).expect("uncached session");
    session.prefill(seq, None).expect("uncached prefill");
    session
        .logits()
        .expect("uncached logits")
        .as_slice()
        .expect("uncached slice")
        .to_vec()
}

fn assert_logits_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: logits length mismatch");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: logit[{i}] mismatch: got {a} (0x{:08x}), want {b} (0x{:08x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn generate_ids(
    model: &Model,
    prompt: &[i32],
    sampling: Sampling,
    max_new: usize,
    stop_ids: &[i32],
) -> Vec<i32> {
    let options = SessionOptions {
        capacity: (prompt.len() + max_new) as i64,
        max_chunk: 0,
        sampling,
    };
    let mut session = Session::new(model, &options).expect("session");
    session.prefill(prompt, None).expect("prefill");
    let mut out = Vec::with_capacity(max_new);
    for step in 0..max_new {
        let id = session.logits().expect("logits").sample().expect("sample");
        if stop_ids.binary_search(&id).is_ok() {
            break;
        }
        out.push(id);
        if step + 1 < max_new {
            session.decode(id, None).expect("decode");
        }
    }
    out
}

// --- minimal std-only JSON parser for tiny_expected.json ---------------------

#[derive(Debug)]
struct ExpectedCase {
    name: String,
    penalty: f32,
    prompt_ids: Vec<i32>,
    output_ids: Vec<i32>,
}

struct Json<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Json<'a> {
    fn new(s: &'a str) -> Self {
        Json {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) {
        self.ws();
        assert_eq!(
            self.bytes.get(self.pos).copied(),
            Some(b),
            "expected {:?} at byte {}",
            b as char,
            self.pos
        );
        self.pos += 1;
    }

    fn string(&mut self) -> String {
        self.expect(b'"');
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return out,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .expect("unicode escape");
                            self.pos += 4;
                            let code = u32::from_str_radix(hex, 16).expect("hex code");
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        other => panic!("unexpected escape: {}", other as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        panic!("unterminated JSON string");
    }

    fn number_raw(&mut self) -> &'a str {
        self.ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).expect("utf8 number")
    }

    fn i32_array(&mut self) -> Vec<i32> {
        let mut out = Vec::new();
        self.expect(b'[');
        if self.peek() == Some(b']') {
            self.pos += 1;
            return out;
        }
        loop {
            let v = self.number_raw().parse::<i32>().expect("i32 element");
            out.push(v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return out;
                }
                other => panic!("unexpected token in array: {other:?}"),
            }
        }
    }

    fn skip(&mut self) {
        match self.peek() {
            Some(b'"') => {
                let _ = self.string();
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return;
                }
                loop {
                    let _ = self.string();
                    self.expect(b':');
                    self.skip();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return;
                        }
                        other => panic!("unexpected token in object: {other:?}"),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return;
                }
                loop {
                    self.skip();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return;
                        }
                        other => panic!("unexpected token in array: {other:?}"),
                    }
                }
            }
            Some(b't') => self.pos += 4,
            Some(b'f') => self.pos += 5,
            Some(b'n') => self.pos += 4,
            Some(_) => {
                let _ = self.number_raw();
            }
            None => panic!("unexpected EOF"),
        }
    }

    fn case_object(&mut self, default_name: &str) -> ExpectedCase {
        let mut name = default_name.to_string();
        let mut penalty = 1.0f32;
        let mut prompt_ids = Vec::new();
        let mut output_ids = Vec::new();
        self.expect(b'{');
        if self.peek() != Some(b'}') {
            loop {
                let key = self.string();
                self.expect(b':');
                match key.as_str() {
                    "name" | "line" => name = self.string(),
                    "penalty" => penalty = self.number_raw().parse::<f32>().expect("penalty"),
                    "prompt_ids" => prompt_ids = self.i32_array(),
                    "output_ids" => output_ids = self.i32_array(),
                    _ => self.skip(),
                }
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    other => panic!("unexpected token in case object: {other:?}"),
                }
            }
        } else {
            self.pos += 1;
        }
        ExpectedCase {
            name,
            penalty,
            prompt_ids,
            output_ids,
        }
    }

    fn parse_cases(&mut self) -> Vec<ExpectedCase> {
        let mut cases = Vec::new();
        self.expect(b'{');
        if self.peek() != Some(b'}') {
            loop {
                let key = self.string();
                self.expect(b':');
                match key.as_str() {
                    "runs" | "session" => {
                        self.expect(b'[');
                        if self.peek() != Some(b']') {
                            let mut idx = 0;
                            loop {
                                let label = format!("{key}[{idx}]");
                                let mut case = self.case_object(&label);
                                if key == "session" {
                                    case.name = format!("session:{}", case.name);
                                }
                                cases.push(case);
                                idx += 1;
                                match self.peek() {
                                    Some(b',') => self.pos += 1,
                                    Some(b']') => {
                                        self.pos += 1;
                                        break;
                                    }
                                    other => panic!("unexpected token in {key}: {other:?}"),
                                }
                            }
                        } else {
                            self.pos += 1;
                        }
                    }
                    _ => self.skip(),
                }
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    other => panic!("unexpected token in root: {other:?}"),
                }
            }
        }
        cases
    }
}

fn load_expected_cases() -> Vec<ExpectedCase> {
    let text = fs::read_to_string(tiny_expected_path()).expect("read tiny_expected.json");
    Json::new(&text).parse_cases()
}

// --- tests -------------------------------------------------------------------

#[test]
fn tied_matches_tiny_expected_json() {
    let model = Model::load(&tied_dir()).expect("load tied model");
    let info = model.info().expect("model info");
    let cases = load_expected_cases();
    assert!(!cases.is_empty(), "tiny_expected.json must have cases");

    let mut checked = 0usize;
    for case in &cases {
        if case.prompt_ids.is_empty() || case.output_ids.is_empty() {
            continue;
        }
        let in_vocab = case
            .prompt_ids
            .iter()
            .all(|&id| id >= 0 && (id as i64) < info.vocab_size);
        let fits = case.prompt_ids.len() + case.output_ids.len() <= info.max_positions as usize;
        if !in_vocab || !fits {
            continue;
        }
        let got = generate_ids(
            &model,
            &case.prompt_ids,
            greedy_sampling(case.penalty),
            case.output_ids.len(),
            &info.stop_ids,
        );
        assert_eq!(got, case.output_ids, "case {} mismatch", case.name);
        checked += 1;
    }
    assert!(checked > 0, "expected at least one applicable case");
}

#[test]
fn untied_greedy_matches_uncached_reference() {
    let model = Model::load(&untied_dir()).expect("load untied model");
    let info = model.info().expect("model info");
    let prompt = [1, 72, 250, 16, 5, 5, 2, 40];
    let steps = 16usize;

    for penalty in [1.0f32, 1.3f32] {
        let options = SessionOptions {
            capacity: (prompt.len() + steps) as i64,
            max_chunk: 0,
            sampling: greedy_sampling(penalty),
        };
        let mut session = Session::new(&model, &options).expect("session");
        session.prefill(&prompt, None).expect("prefill");
        let mut seq = prompt.to_vec();
        for step in 0..steps {
            let logits = session.logits().expect("logits");
            let cached = logits.as_slice().expect("slice").to_vec();
            let want = uncached_logits(&model, &seq);
            assert_logits_bits_eq(
                &cached,
                &want,
                &format!("untied penalty={penalty} step={step}"),
            );

            let id = logits.sample().expect("sample");
            if info.stop_ids.binary_search(&id).is_ok() {
                break;
            }
            seq.push(id);
            if step + 1 < steps {
                session.decode(id, None).expect("decode");
            }
        }
        // Cross-check the penalty=1.0 run against the direct generate helper.
        if (penalty - 1.0).abs() < f32::EPSILON {
            let got = generate_ids(
                &model,
                &prompt,
                greedy_sampling(penalty),
                steps,
                &info.stop_ids,
            );
            assert_eq!(got, &seq[prompt.len()..]);
        }
    }
}

#[test]
fn seeded_sampling_matches_uncached_logits_and_is_deterministic() {
    let prompt_tied = [1970, 72, 258, 1816, 5, 5, 1971, 40];
    let prompt_untied = [1, 72, 250, 16, 5, 5, 2, 40];
    let sampling = Sampling {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        repetition_penalty: 1.1,
        greedy: false,
        seed: 42,
    };
    let steps = 12usize;

    for (name, dir, prompt) in [
        ("tied", tied_dir(), &prompt_tied[..]),
        ("untied", untied_dir(), &prompt_untied[..]),
    ] {
        let model = Model::load(&dir).expect("load model");
        let options = SessionOptions {
            capacity: (prompt.len() + steps) as i64,
            max_chunk: 0,
            sampling,
        };
        let mut session = Session::new(&model, &options).expect("session");
        session.prefill(prompt, None).expect("prefill");

        let mut seq = prompt.to_vec();
        let mut first_run = Vec::with_capacity(steps);
        for step in 0..steps {
            let logits = session.logits().expect("logits");
            let cached = logits.as_slice().expect("slice").to_vec();
            let want = uncached_logits(&model, &seq);
            assert_logits_bits_eq(&cached, &want, &format!("{name} seeded step={step}"));

            let id = logits.sample().expect("sample");
            first_run.push(id);
            seq.push(id);
            if step + 1 < steps {
                session.decode(id, None).expect("decode");
            }
        }

        let second_run = generate_ids(&model, prompt, sampling, steps, &[]);
        assert_eq!(
            first_run, second_run,
            "{name}: same seed must reproduce ids"
        );
    }
}

#[test]
fn prefill_one_call_pieces_and_id_by_id_match_bits() {
    let prompt_tied = [1970, 72, 258, 1816, 5, 5, 1971, 40, 12, 34];
    let prompt_untied = [1, 72, 250, 16, 5, 5, 2, 40, 12, 34];

    for (name, dir, prompt) in [
        ("tied", tied_dir(), &prompt_tied[..]),
        ("untied", untied_dir(), &prompt_untied[..]),
    ] {
        let model = Model::load(&dir).expect("load model");
        let options = SessionOptions {
            capacity: prompt.len() as i64,
            max_chunk: 0,
            sampling: greedy_sampling(1.0),
        };

        let mut whole = Session::new(&model, &options).expect("whole");
        whole.prefill(prompt, None).expect("whole prefill");
        let whole_logits = whole
            .logits()
            .expect("whole logits")
            .as_slice()
            .expect("whole slice")
            .to_vec();

        let mut pieces = Session::new(&model, &options).expect("pieces");
        pieces.prefill(&prompt[..3], None).expect("piece 1");
        pieces.prefill(&prompt[3..8], None).expect("piece 2");
        pieces.prefill(&prompt[8..], None).expect("piece 3");
        let piece_logits = pieces
            .logits()
            .expect("piece logits")
            .as_slice()
            .expect("piece slice")
            .to_vec();

        let mut single = Session::new(&model, &options).expect("single");
        for &id in prompt {
            single.decode(id, None).expect("single decode");
        }
        let single_logits = single
            .logits()
            .expect("single logits")
            .as_slice()
            .expect("single slice")
            .to_vec();

        assert_logits_bits_eq(&piece_logits, &whole_logits, &format!("{name} pieces"));
        assert_logits_bits_eq(&single_logits, &whole_logits, &format!("{name} id-by-id"));
    }
}

#[test]
fn generation_hits_capacity_and_recovers_after_truncate() {
    for (name, dir) in [("tied", tied_dir()), ("untied", untied_dir())] {
        let model = Model::load(&dir).expect("load model");
        let options = SessionOptions {
            capacity: 8,
            max_chunk: 0,
            sampling: greedy_sampling(1.0),
        };
        let mut session = Session::new(&model, &options).expect("session");
        session.prefill(&[1, 2, 3, 4], None).expect("prefill");
        for step in 0..4 {
            let id = session.logits().expect("logits").sample().expect("sample");
            session.decode(id, None).unwrap_or_else(|e| {
                panic!("{name} step {step} failed: {e}");
            });
        }
        assert_eq!(session.len().expect("len"), 8);

        let err = session.decode(1, None).expect_err("must hit capacity");
        assert_eq!(err.status, Status::Capacity, "{name}: {err}");
        assert!(!err.message.is_empty(), "{name}: empty capacity message");
        assert_eq!(session.len().expect("len after failure"), 8);
        // Failed decode leaves previous logits valid.
        let _ = session
            .logits()
            .expect("logits remain valid after capacity error")
            .as_slice()
            .expect("slice");

        session.truncate(5).expect("truncate");
        assert_eq!(session.len().expect("len after truncate"), 5);
        let no_logits = match session.logits() {
            Ok(_) => panic!("{name}: expected no logits after truncate"),
            Err(e) => e,
        };
        assert_eq!(no_logits.status, Status::InvalidArg, "{name}: {no_logits}");

        session.decode(5, None).expect("decode after truncate");
        let _ = session
            .logits()
            .expect("logits after recovery")
            .sample()
            .expect("sample after recovery");
    }
}

#[test]
fn cancel_mid_prefill_resumes_to_uninterrupted_bits() {
    let model = Model::load(&tied_dir()).expect("load tied model");
    let ids: Vec<i32> = (0..128).map(|i| (i * 13 + 7) % 2000).collect();
    let reference = uncached_logits(&model, &ids);

    let options = SessionOptions {
        capacity: ids.len() as i64,
        max_chunk: 1,
        sampling: greedy_sampling(1.0),
    };
    let mut session = Session::new(&model, &options).expect("session");
    let token = CancelToken::new().expect("cancel token");

    let mut low = 0usize;
    let mut high: Option<usize> = None;
    let mut spin = 1_000usize;
    let mut mid_hit = false;

    for _ in 0..200 {
        token.clear().expect("clear");
        session.truncate(0).expect("truncate");

        let barrier = Arc::new(Barrier::new(2));
        let b_worker = Arc::clone(&barrier);
        let t_worker = token.clone();
        let wait_iters = spin;
        let handle = thread::spawn(move || {
            b_worker.wait();
            for _ in 0..wait_iters {
                std::hint::spin_loop();
            }
            t_worker.cancel().expect("cancel");
        });

        barrier.wait();
        let res = session.prefill(&ids, Some(&token));
        handle.join().expect("join canceller");

        match res {
            Err(e) if e.status == Status::Cancelled => {
                assert!(!e.message.is_empty(), "empty cancelled message");
                let done = session.len().expect("len after cancel");
                if done > 0 && done < ids.len() {
                    let no_logits = match session.logits() {
                        Ok(_) => panic!("expected no logits after cancellation"),
                        Err(e) => e,
                    };
                    assert_eq!(no_logits.status, Status::InvalidArg);
                    token.clear().expect("clear to continue");
                    session
                        .prefill(&ids[done..], Some(&token))
                        .expect("continue prefill");
                    assert_eq!(session.len().expect("final len"), ids.len());
                    let got = session
                        .logits()
                        .expect("final logits")
                        .as_slice()
                        .expect("final slice")
                        .to_vec();
                    assert_logits_bits_eq(&got, &reference, "resumed after mid-prefill cancel");
                    mid_hit = true;
                    break;
                }
                // Too early: cancelled before chunk 0 finished.
                low = spin;
                spin = match high {
                    Some(h) if h > low => low + (h - low) / 2,
                    _ => spin.saturating_mul(2).max(1),
                };
            }
            Ok(()) => {
                // Too late: prefill completed before cancel landed.
                high = Some(spin);
                spin = if spin > low {
                    low + (spin - low) / 2
                } else {
                    spin / 2
                };
            }
            Err(e) => panic!("unexpected prefill error: {e}"),
        }
    }

    assert!(
        mid_hit,
        "did not land a mid-prefill cancel within 200 tries"
    );
}

#[test]
fn precancelled_token_stops_call_and_appends_nothing() {
    let model = Model::load(&untied_dir()).expect("load untied model");
    let options = SessionOptions {
        capacity: 16,
        max_chunk: 0,
        sampling: greedy_sampling(1.0),
    };
    let mut session = Session::new(&model, &options).expect("session");
    let token = CancelToken::new().expect("cancel token");

    token.cancel().expect("cancel");
    let err = session
        .prefill(&[1, 2, 3], Some(&token))
        .expect_err("precancelled prefill must fail");
    assert_eq!(err.status, Status::Cancelled);
    assert!(!err.message.is_empty());
    assert_eq!(session.len().expect("len"), 0);

    token.clear().expect("clear");
    session.prefill(&[1, 2], Some(&token)).expect("prefill");
    token.cancel().expect("cancel again");
    let err = session
        .decode(3, Some(&token))
        .expect_err("precancelled decode must fail");
    assert_eq!(err.status, Status::Cancelled);
    assert!(!err.message.is_empty());
    assert_eq!(session.len().expect("len unchanged"), 2);
}

#[test]
fn session_generates_after_model_dropped() {
    let model = Model::load(&untied_dir()).expect("load untied model");
    let prompt = [1, 72, 250, 16];
    let want = generate_ids(&model, &prompt, greedy_sampling(1.0), 8, &[]);

    let options = SessionOptions {
        capacity: 16,
        max_chunk: 0,
        sampling: greedy_sampling(1.0),
    };
    let mut session = Session::new(&model, &options).expect("session");
    drop(model);

    session.prefill(&prompt, None).expect("prefill");
    let mut got = Vec::new();
    for step in 0..8 {
        let id = session.logits().expect("logits").sample().expect("sample");
        got.push(id);
        if step < 7 {
            session.decode(id, None).expect("decode");
        }
    }
    assert_eq!(got, want);
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_sync<T: Sync>() {}
    assert_send::<Model>();
    assert_sync::<Model>();
    assert_send::<CancelToken>();
    assert_sync::<CancelToken>();
    assert_send::<Session>();
};

#[test]
fn four_threads_one_model_match_sequential() {
    let model = Arc::new(Model::load(&tied_dir()).expect("load tied model"));
    let jobs: [(&[i32], Sampling); 4] = [
        (&[1970, 72, 258, 1816], greedy_sampling(1.0)),
        (&[1970, 72, 258, 1816, 5, 5], greedy_sampling(1.3)),
        (
            &[1812, 0, 1999],
            Sampling {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                repetition_penalty: 1.0,
                greedy: false,
                seed: 101,
            },
        ),
        (
            &[1, 2, 3, 4, 5],
            Sampling {
                temperature: 1.2,
                top_k: 50,
                top_p: 0.95,
                repetition_penalty: 1.1,
                greedy: false,
                seed: 202,
            },
        ),
    ];

    let seq_results: Vec<Vec<i32>> = jobs
        .iter()
        .map(|(prompt, sampling)| generate_ids(&model, prompt, *sampling, 12, &[]))
        .collect();

    let par_results: Vec<Vec<i32>> = thread::scope(|s| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(prompt, sampling)| {
                let m = Arc::clone(&model);
                let p = *prompt;
                let smp = *sampling;
                s.spawn(move || generate_ids(&m, p, smp, 12, &[]))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread join"))
            .collect()
    });

    assert_eq!(par_results, seq_results);
}

#[test]
fn all_safe_error_statuses_with_messages() {
    let model = Model::load(&untied_dir()).expect("load untied model");
    let info = model.info().expect("model info");

    // BadModel: missing directory and empty directory.
    let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("does-not-exist-model-dir");
    match Model::load(&missing) {
        Ok(_) => panic!("expected BadModel for missing directory"),
        Err(e) => {
            assert_eq!(e.status, Status::BadModel);
            assert!(!e.message.is_empty());
        }
    }

    let empty_dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("forge_empty_model_{}", std::process::id()));
    fs::create_dir_all(&empty_dir).expect("create empty dir");
    let empty_res = Model::load(&empty_dir);
    let _ = fs::remove_dir(&empty_dir);
    match empty_res {
        Ok(_) => panic!("expected BadModel for empty directory"),
        Err(e) => {
            assert_eq!(e.status, Status::BadModel);
            assert!(!e.message.is_empty());
        }
    }

    // InvalidArg: no logits yet, empty ids, out-of-vocab id, bad sampling values.
    let options = SessionOptions {
        capacity: 4,
        max_chunk: 0,
        sampling: greedy_sampling(1.0),
    };
    let mut session = Session::new(&model, &options).expect("session");

    let no_logits = match session.logits() {
        Ok(_) => panic!("expected InvalidArg when session has no logits"),
        Err(e) => e,
    };
    assert_eq!(no_logits.status, Status::InvalidArg);
    assert!(!no_logits.message.is_empty());

    let empty_ids = session.prefill(&[], None).expect_err("empty ids must fail");
    assert_eq!(empty_ids.status, Status::InvalidArg);
    assert!(!empty_ids.message.is_empty());

    let oov_neg = session.decode(-1, None).expect_err("negative id must fail");
    assert_eq!(oov_neg.status, Status::InvalidArg);
    assert!(!oov_neg.message.is_empty());

    let oov_hi = session
        .decode(info.vocab_size as i32, None)
        .expect_err("id == vocab_size must fail");
    assert_eq!(oov_hi.status, Status::InvalidArg);
    assert!(!oov_hi.message.is_empty());

    let bad_samplings = [
        Sampling {
            temperature: -1.0,
            ..Sampling::default()
        },
        Sampling {
            temperature: f32::NAN,
            ..Sampling::default()
        },
        Sampling {
            top_k: -1,
            ..Sampling::default()
        },
        Sampling {
            top_p: 0.0,
            ..Sampling::default()
        },
        Sampling {
            top_p: 1.5,
            ..Sampling::default()
        },
        Sampling {
            repetition_penalty: 0.0,
            ..Sampling::default()
        },
    ];
    for bad in bad_samplings {
        let err = session
            .set_sampling(&bad)
            .expect_err("bad sampling must fail");
        assert_eq!(err.status, Status::InvalidArg, "sampling {bad:?}: {err}");
        assert!(!err.message.is_empty());
    }

    // Capacity.
    let cap_err = session
        .prefill(&[1, 2, 3, 4, 5], None)
        .expect_err("prefill past capacity must fail");
    assert_eq!(cap_err.status, Status::Capacity);
    assert!(!cap_err.message.is_empty());

    // Cancelled.
    let token = CancelToken::new().expect("cancel token");
    token.cancel().expect("cancel");
    let cancel_err = session
        .decode(1, Some(&token))
        .expect_err("cancelled decode must fail");
    assert_eq!(cancel_err.status, Status::Cancelled);
    assert!(!cancel_err.message.is_empty());
}

struct RawModel(*mut sys::forge_model_t);

impl RawModel {
    fn load(dir: &Path) -> Self {
        let cdir = CString::new(dir.to_str().expect("utf8 path")).expect("cstring");
        let mut model = ptr::null_mut();
        // SAFETY: `cdir` is NUL-terminated and `model` is a valid out pointer.
        let status = unsafe {
            sys::forge_model_load(
                cdir.as_ptr(),
                sys::FORGE_BACKEND_CPU,
                sys::FORGE_WEIGHTS_AUTO,
                &mut model,
            )
        };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
        RawModel(model)
    }

    fn session(&self) -> RawSession {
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
        let mut session = ptr::null_mut();
        // SAFETY: `self.0` is live and `options` and `session` are valid locals.
        let status = unsafe { sys::forge_session_create(self.0, &options, &mut session) };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
        let raw = RawSession(session);
        raw.decode(1);
        raw
    }
}

impl Drop for RawModel {
    fn drop(&mut self) {
        // SAFETY: `self.0` is live and freed once.
        unsafe { sys::forge_model_free(self.0) };
    }
}

struct RawSession(*mut sys::forge_session_t);

impl RawSession {
    fn decode(&self, id: i32) {
        // SAFETY: `self.0` is live until drop.
        let status = unsafe { sys::forge_session_decode(self.0, id, ptr::null()) };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
    }

    fn loan(&self) -> sys::forge_loan_t {
        let mut loan = sys::forge_loan_t::default();
        let mut view = std::mem::MaybeUninit::uninit();
        // SAFETY: `self.0` is live and both out pointers have room.
        let status = unsafe { sys::forge_session_logits(self.0, &mut loan, view.as_mut_ptr()) };
        assert_eq!(status, sys::FORGE_OK, "{}", last_error());
        loan
    }

    fn consume(&self, loan: sys::forge_loan_t) -> sys::forge_status {
        // SAFETY: `self.0` is live; loans are plain values.
        unsafe { sys::forge_loan_consume(self.0, loan) }
    }
}

impl Drop for RawSession {
    fn drop(&mut self) {
        // SAFETY: `self.0` is live and freed once.
        unsafe { sys::forge_session_free(self.0) };
    }
}

#[test]
fn sys_stale_loans_name_generations() {
    let model = RawModel::load(&untied_dir());
    let s1 = model.session();
    let s2 = model.session();

    // Consumed loan.
    let loan_a = s1.loan();
    assert_eq!(s1.consume(loan_a), sys::FORGE_OK, "{}", last_error());
    assert_eq!(s1.consume(loan_a), sys::FORGE_STALE_LOAN);
    let msg = last_error();
    assert!(
        msg.contains("generation") && msg.contains(&loan_a.generation.to_string()),
        "consumed loan message must name generation {}: {msg}",
        loan_a.generation
    );

    // Replaced loan.
    let loan_old = s1.loan();
    let loan_new = s1.loan();
    assert_eq!(s1.consume(loan_old), sys::FORGE_STALE_LOAN);
    let msg = last_error();
    assert!(
        msg.contains(&loan_old.generation.to_string())
            && msg.contains(&loan_new.generation.to_string()),
        "replaced loan message must name generations {} and {}: {msg}",
        loan_old.generation,
        loan_new.generation
    );
    assert_eq!(s1.consume(loan_new), sys::FORGE_OK, "{}", last_error());

    // Made-up loan (same session_id with bogus generation, and {0, 0}).
    let bogus = sys::forge_loan_t {
        session_id: loan_new.session_id,
        generation: loan_new.generation + 999,
    };
    assert_eq!(s1.consume(bogus), sys::FORGE_STALE_LOAN);
    let msg = last_error();
    assert!(
        msg.contains(&bogus.generation.to_string())
            && msg.contains(&loan_new.generation.to_string()),
        "made-up loan message must name generations: {msg}"
    );
    assert_eq!(
        s1.consume(sys::forge_loan_t::default()),
        sys::FORGE_STALE_LOAN
    );
    let msg = last_error();
    assert!(msg.contains("generation"), "zero loan message: {msg}");

    // Another session's loan.
    let foreign = s2.loan();
    assert_eq!(s1.consume(foreign), sys::FORGE_STALE_LOAN);
    let msg = last_error();
    assert!(
        msg.contains(&foreign.generation.to_string())
            && msg.contains(&foreign.session_id.to_string()),
        "foreign loan message must name generation and session: {msg}"
    );
    assert_eq!(s2.consume(foreign), sys::FORGE_OK, "{}", last_error());
}

#[test]
fn stress_sessions_and_decode_steps() {
    let model = Model::load(&untied_dir()).expect("load untied model");
    let options = SessionOptions {
        capacity: 16,
        max_chunk: 0,
        sampling: greedy_sampling(1.0),
    };
    for _ in 0..200 {
        let _s = Session::new(&model, &options).expect("create session");
    }

    let mut session = Session::new(&model, &options).expect("stress session");
    session.prefill(&[1], None).expect("initial prefill");
    for _ in 0..5000 {
        let id = session.logits().expect("logits").sample().expect("sample");
        if session.len().expect("len") == 16 {
            session.truncate(1).expect("truncate");
        }
        session.decode(id, None).expect("decode");
    }
}

#[test]
fn real_model_greedy_matches_uncached_reference() {
    let Some(dir) = std::env::var_os("FORGE_MODEL_DIR") else {
        println!("skipped: FORGE_MODEL_DIR is not set");
        return;
    };
    let model = Model::load(Path::new(&dir)).expect("load FORGE_MODEL_DIR model");
    let info = model.info().expect("model info");
    let prompt: Vec<i32> = if info.vocab_size > 151_645 {
        // "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        vec![151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]
    } else {
        load_expected_cases()
            .into_iter()
            .find(|c| c.name == "chat")
            .expect("chat case in tiny_expected.json")
            .prompt_ids
    };

    let max_new = 32usize;
    let cached_ids = generate_ids(
        &model,
        &prompt,
        greedy_sampling(1.0),
        max_new,
        &info.stop_ids,
    );

    let mut seq = prompt;
    let mut ref_ids = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let logits = uncached_logits(&model, &seq);
        let mut best_id = 0usize;
        let mut best_val = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        let next = best_id as i32;
        if info.stop_ids.binary_search(&next).is_ok() {
            break;
        }
        ref_ids.push(next);
        seq.push(next);
    }

    assert_eq!(cached_ids, ref_ids, "real model greedy ids mismatch");
}

#[test]
fn backend_selection_info_stats_and_errors() {
    assert_eq!(Backend::default(), Backend::Cpu);

    // Invalid backend numbers map to InvalidArg.
    let cdir = CString::new(untied_dir().to_str().expect("utf8 path")).expect("cstring");
    for bad in [3u32, 99, u32::MAX] {
        let mut out = ptr::null_mut();
        // SAFETY: `cdir` is NUL-terminated and `out` is a valid out pointer.
        let status =
            unsafe { sys::forge_model_load(cdir.as_ptr(), bad, sys::FORGE_WEIGHTS_AUTO, &mut out) };
        assert_eq!(status, sys::FORGE_INVALID_ARG);
        assert!(out.is_null());
        assert!(!last_error().is_empty());
    }

    // CPU model info and session stats.
    let cpu = Model::load_on(&untied_dir(), Backend::Cpu).expect("cpu model");
    let info = cpu.info().expect("cpu info");
    assert_eq!(info.backend, Backend::Cpu);
    assert_eq!(info.device_name, "");
    assert_eq!(info.fallback_reason, "");

    let options = SessionOptions {
        capacity: 16,
        max_chunk: 4,
        sampling: greedy_sampling(1.0),
    };
    let expected_bytes = Session::bytes_required(&cpu, &options).expect("bytes");
    let session = Session::new(&cpu, &options).expect("session");
    let stats = session.stats().expect("stats");
    assert_eq!(stats.state_bytes, expected_bytes);
    assert_eq!(stats.weight_bytes_shared, info.weight_bytes);
    assert_eq!(stats.weight_bytes_copied, 0);
    assert_eq!(stats.gpu_command_buffers, 0);
    assert_eq!(stats.gpu_dispatches, 0);
    assert_eq!(stats.gpu_seconds, 0.0);

    // Auto succeeds and sets fallback_reason iff it fell back to CPU.
    let auto = Model::load_on(&untied_dir(), Backend::Auto).expect("auto model");
    let auto_info = auto.info().expect("auto info");
    if auto_info.backend == Backend::Cpu {
        assert!(!auto_info.fallback_reason.is_empty());
        assert_eq!(auto_info.device_name, "");
        // Metal is unavailable here, so explicit Metal must fail before reading files.
        let missing = Path::new("/nonexistent/forge-metal-model");
        match Model::load_on(missing, Backend::Metal) {
            Ok(_) => panic!("expected Unavailable for Metal"),
            Err(e) => {
                assert_eq!(e.status, Status::Unavailable);
                assert!(!e.message.is_empty());
            }
        }
    } else {
        assert_eq!(auto_info.backend, Backend::Metal);
        assert!(auto_info.fallback_reason.is_empty());
        assert!(!auto_info.device_name.is_empty());
    }
}

#[test]
fn weights_selection_info_generation_and_errors() {
    assert_eq!(Weights::default(), Weights::Auto);

    // Invalid weights numbers fail before reading files.
    let missing = CString::new("/nonexistent/forge-weights-model").expect("cstring");
    for bad in [5u32, 99, u32::MAX] {
        let mut out = ptr::null_mut();
        // SAFETY: `missing` is NUL-terminated and `out` is a valid out pointer.
        let status = unsafe {
            sys::forge_model_load(missing.as_ptr(), sys::FORGE_BACKEND_CPU, bad, &mut out)
        };
        assert_eq!(status, sys::FORGE_INVALID_ARG);
        assert!(out.is_null());
        assert!(last_error().contains("unknown weights"), "{}", last_error());
    }

    let matrix_bytes = |dt: u32, r_in: u64, r_out: u64| -> u64 {
        match dt {
            sys::FORGE_WEIGHTS_F32 => r_in * r_out * 4,
            sys::FORGE_WEIGHTS_BF16 => r_in * r_out * 2,
            sys::FORGE_WEIGHTS_INT8 | sys::FORGE_WEIGHTS_INT4 => {
                let blocks = r_in.div_ceil(32);
                let panels = r_out.div_ceil(64);
                let blk = if dt == sys::FORGE_WEIGHTS_INT8 {
                    128 + 8 * 64 * 4
                } else {
                    128 + 8 * 64 * 2
                };
                blocks * panels * blk
            }
            _ => unreachable!(),
        }
    };
    let expected_bytes = |vocab: u64,
                          d: u64,
                          layers: u64,
                          q: u64,
                          kv: u64,
                          ffn: u64,
                          tied: bool,
                          wt: Weights|
     -> u64 {
        let (other, heavy) = match wt {
            Weights::F32 => (sys::FORGE_WEIGHTS_F32, sys::FORGE_WEIGHTS_F32),
            Weights::Bf16 => (sys::FORGE_WEIGHTS_BF16, sys::FORGE_WEIGHTS_BF16),
            Weights::Int8 => (sys::FORGE_WEIGHTS_INT8, sys::FORGE_WEIGHTS_INT8),
            Weights::Int4 => (sys::FORGE_WEIGHTS_INT4, sys::FORGE_WEIGHTS_INT8),
            Weights::Auto => unreachable!(),
        };
        let mut total = matrix_bytes(heavy, d, vocab) + d * 4;
        if !tied {
            total += matrix_bytes(heavy, d, vocab);
        }
        let per_layer = matrix_bytes(other, d, q)
            + matrix_bytes(other, d, kv)
            + matrix_bytes(heavy, d, kv)
            + matrix_bytes(other, q, d)
            + matrix_bytes(other, d, ffn)
            + matrix_bytes(other, d, ffn)
            + matrix_bytes(heavy, ffn, d)
            + (d + d + q + kv + kv) * 4;
        total + layers * per_layer
    };

    for (name, dir, auto_want, dims) in [
        (
            "tied",
            tied_dir(),
            Weights::Bf16,
            (2000, 16, 3, 16, 8, 24, true),
        ),
        (
            "untied",
            untied_dir(),
            Weights::F32,
            (257, 12, 2, 12, 12, 20, false),
        ),
    ] {
        let (vocab, d, layers, q, kv, ffn, tied) = dims;
        let mut f32_ids = Vec::new();
        for (asked, want) in [
            (Weights::F32, Weights::F32),
            (Weights::Auto, auto_want),
            (Weights::Bf16, Weights::Bf16),
            (Weights::Int8, Weights::Int8),
            (Weights::Int4, Weights::Int4),
        ] {
            let model = Model::load_with(&dir, Backend::Cpu, asked).expect("load model");
            let info = model.info().expect("info");
            assert_eq!(info.weights, want, "{name} {asked:?}");
            assert_ne!(info.weights, Weights::Auto);
            assert_eq!(
                info.weight_bytes,
                expected_bytes(vocab, d, layers, q, kv, ffn, tied, want),
                "{name} {asked:?} weight_bytes"
            );

            let ids = generate_ids(&model, &[1, 2, 3, 4], greedy_sampling(1.0), 6, &[]);
            assert_eq!(ids.len(), 6, "{name} {asked:?}");
            if asked == Weights::F32 {
                f32_ids = ids;
            } else if asked == Weights::Auto || (asked == Weights::Bf16 && name == "tied") {
                assert_eq!(ids, f32_ids, "{name} {asked:?} matches f32 greedy");
            }
        }
    }
}
