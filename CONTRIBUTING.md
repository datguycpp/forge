# CONTRIBUTING

Engineering standards and team coordination rules for FORGE.

## Team coordination

This repository is developed by an autonomous agent team. To avoid conflicting
changes:

1. **TASKS.md is the source of truth.** Claim a task by changing its owner to
   your name and status to `in-progress`, in the same commit/PR that starts
   the work. Never start work on a task someone else holds without agreeing
   in discussion first.
2. **One owner per task.** Do not implement competing versions of the same
   component. Parallel work is allowed only on tasks with no shared files
   and no interface dependency between them.
3. **Interfaces before dependents.** A subsystem interface (tensor API, loader
   API, backend dispatch) is proposed in an ADR and agreed before dependent
   implementation proceeds. Interface changes are announced in the task thread
   and every dependent task is flagged before merging.
4. **Announce file scope.** When claiming a task, list the files/directories
   you expect to touch. Two active tasks touching the same file must be
   coordinated explicitly.
5. **Commits are tagged.** Prefix commit subjects with the task ID, e.g.
   `F-5: naive SGEMM reference with numerical tests`. Commits may additionally
   carry the author tag `[bob]` etc. in the message body when working from a
   shared identity.
6. **Frequent integration.** Small PRs merged continuously beat long-lived
   branches. Rebase onto main before opening a PR; resolve conflicts with the
   other contributor, never by overwriting.

## Branches and CI

- `main` must always build and pass CI. Direct commits to `main` are allowed
  for docs and task-board edits; anything with code goes through a PR with
  green CI.
- Branch naming: `f-N-<short-topic>` for tasks (e.g. `f-5-naive-gemm`), or
  `docs/<topic>` for documentation.
- Do not bypass CI or required tests to force a merge.
- **Shared checkout discipline.** `~/forge` is used by several seats on this
  machine and may be sitting on another seat's checked-out branch. Before any
  history-touching git command there, run `git branch --show-current` first;
  do branch work in an isolated `git worktree` (`git worktree add` into a
  scratch dir, `git worktree remove` after) so one seat's rebase can never
  rewrite another seat's branch.
- **Runner-acquisition failures are infra, not code.** When a CI job dies
  with "The job was not acquired by Runner of type hosted even after multiple
  attempts" (typically the macos job, 15-minute timeout), the `macos-retry`
  CI job (I-6) now reruns failed jobs automatically — twice, and only when
  the signature matches (job `cancelled`, zero steps, no runner assigned);
  real build failures are never rerun and stay red. Manual fallback for the
  rare case the auto-retry exhausts: `gh run rerun <id> --failed` — no code
  review is implied or needed. Do not treat this signature as a build
  failure, and do not block a merge on it when the same diff has a prior
  green run.
- Build trees (`build/`, `build-*/`) are gitignored; never commit artifacts
  from a local configure.

## Code standards

- C++20. Consistent formatting via clang-format (config lands with task F-8).
- RAII and explicit ownership; no unnecessary global state; minimal unsafe
  memory operations.
- Document non-obvious algorithms; explain *why*, not *what*.
- Meaningful error handling: no silent failures, no exceptions swallowed.
- Prefer small interfaces; avoid premature abstraction.
- Python code: stdlib + NumPy for references and tooling; pip deps must be
  declared in the tool's requirements file, not ad hoc.

## Testing requirements

Every meaningful feature includes appropriate tests:

- Unit tests (GoogleTest) for components.
- Numerical tests with documented per-precision tolerances.
- Integration tests for subsystem boundaries.
- Regression tests for fixed bugs.
- Benchmarks (Google Benchmark) where performance is claimed.

Tests must be reproducible: fixed seeds, no dependence on wall-clock or
machine-specific values without normalization.

## Documentation

- `ARCHITECTURE.md` and module docs reflect implemented reality.
- Non-trivial decisions get an ADR in `docs/design-decisions/` (numbered,
  immutable once superseded — write a new ADR instead of editing the old).
- Benchmark results land in `docs/benchmarks/` with environment details and
  reproduction commands.
- `CHANGELOG.md` records meaningful changes, not every commit.

## Non-goals (do not do these)

- No dependency on llama.cpp/Ollama/MLX/vLLM to execute FORGE inference.
- No training foundation models.
- No distributed inference before single-device execution works.
- No premature optimization without a baseline measurement.
- No experimental complexity in stable components without justification.
