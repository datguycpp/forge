# Changelog

All meaningful changes to FORGE are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); version 0.x until the first
inference-capable release.

## [0.0.1] — 2026-12-22

### Added
- Project documentation scaffold: README, ROADMAP, TASKS, ARCHITECTURE,
  CONTRIBUTING, this changelog.
- Team coordination rules (TASKS.md as task board, ADR process, commit tagging).
- CMake build skeleton (C++20) and GitHub Actions CI (ubuntu + macos builds,
  ctest, sanitizer job placeholder).
- ADR 0001: repository bootstrap and coordination model.

### Notes
- No inference code yet. Milestone M1 (tensor computation library) is the
  active milestone; see TASKS.md.
