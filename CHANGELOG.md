# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## 0.2.0 - 2027-01-02

- Require Python 3.14 or later. On earlier Python versions, use 0.1.0 if compatible.
- Minimum runtime dependencies are numpy 2.3.2, pandas 2.3.3, scipy 1.16.1, rich 13.0.
- Give records in categories with a zero target exactly zero weight during raking.
- Correct how structured matching checks groups and computes diagnostics.
- Score each field across both record sets in one call.

### Changed

- Adopted the py-canon fleet standard: reusable CI, docs and release
  workflows, ruff-only linting, pyright in place of mypy, and `uv_build`
  as the build backend.
- `__version__` is now read from installed package metadata rather than
  duplicated in the source.

## 0.1.0 - 2026-04-04

### Added

- Initial release: greedy, Hungarian, and structure-aware matchers;
  configurable field scorers; hierarchy specification; soft (optimal
  transport) matching; raking calibration; match diagnostics and plots.
