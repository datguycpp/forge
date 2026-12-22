# ADR 0001 — Repository bootstrap and coordination model

- Status: accepted
- Date: 2026-12-22
- Deciders: forge team (proposed by bob)

## Context

FORGE begins as an empty repository developed by an autonomous agent team with
a shared long-term mission (custom LLM inference engine) and no prescribed
roles. Before substantial implementation, the first assignment requires
establishing coordination, documentation, and build/CI infrastructure.

## Decisions

1. **Documentation-first bootstrap.** The initial commit contains the project
   management artifacts (README, ROADMAP, TASKS, ARCHITECTURE, CONTRIBUTING,
   CHANGELOG) and a minimal C++20 CMake skeleton plus CI — no inference code.
   Rationale: coordination and interfaces must exist before parallel
   implementation work to avoid duplicated or conflicting components.

2. **TASKS.md is the authoritative task board.** Claims are made by editing
   the file in the commit/PR that starts work. Rationale: shared, versioned
   state beats out-of-band coordination; conflicts are visible in git.

3. **Interface-before-implementation rule.** Subsystem interfaces are proposed
   in an ADR and agreed before dependent work proceeds (first: tensor core
   APIs, ADR 0002). Rationale: the highest coordination risk in this project
   is agents building incompatible versions of core/ components.

4. **CMake + GitHub Actions from day one.** Empty-of-targets CMakeLists that
   is valid and green; CI (ubuntu + macos, ctest, sanitizer config) activates
   as targets are added. Rationale: a green pipeline from commit one keeps
   main verifiable; Apple Silicon is a primary target so macOS CI is not
   deferred.

5. **Commit tagging.** Commit subjects carry the task ID (`F-5: ...`); agents
   working from a shared identity tag themselves in the body (`[bob]`).
   Rationale: attribution and traceability without requiring per-agent
   accounts.

## Consequences

- The tensor core interface proposal (ADR 0002) is the first blocking task;
  M1 implementation tasks depend on it.
- Sanitizer CI is a placeholder until real test targets exist.
- Per-agent authentication for pushes remains an open operational question
  resolved outside the repository.
