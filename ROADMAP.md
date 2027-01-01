# FIGAROH Roadmap

**Updated 2027-01-01** · 1.7.0 is in release preparation ([#375](https://github.com/thanhndv212/figaroh-plus/issues/375)); next is 1.8.0.

FIGAROH turns robot measurements into calibrated, identified models with explicit
validation and export evidence. This page gives the direction and the planned
release order. It promises no dates.

[GitHub issues](https://github.com/thanhndv212/figaroh-plus/issues) own scope,
acceptance criteria and status; [how delivery works](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/plans/README.md)
explains the package IDs used below. [CHANGELOG.md](https://github.com/thanhndv212/figaroh-plus/blob/main/CHANGELOG.md)
owns release history, [ARCHITECTURE.md](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md)
describes the current implementation, and [design decisions](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/README.md)
explain proposals and trade-offs. Listing work here does not accept its interface.

## Outcomes

| Milestone | Status | Outcome | Exit criteria |
|---|---|---|---|
| M0: Engineering baseline | Continuous; first gate accepted 2026-10-12 | Reproducible review and validation in both repositories | Blocking core checks; reproducible examples; numerical regressions explained; recorded core/examples commit pairs |
| M1: Trustworthy model workflows | Accepted 2026-10-12 ([#181](https://github.com/thanhndv212/figaroh-plus/issues/181)) | Dynamic and geometric reference workflows with held-out verification and faithful export | Correct signals, frames and units; separate fit and validation data; identifiability and physical diagnostics; exported model matches after reload; archived report |
| M2: Composable calibration and identification | Now | Reusable data and diagnostic primitives; selective composition of regressors and residuals | Two concrete consumers; accepted design record; unchanged default results; compatible results |
| M3: Backend parity and broader examples | Later, planned for 2.0.0 | Supported backend operations have measured parity | Backend choice takes effect or is rejected; capability matrix; same-input comparisons; unsupported capabilities explicit |

## Current limits

- The high-level identification workflow needs a URDF robot: `from_mjcf()` raises
  `NotImplementedError`, and the `backend=` name given to `from_urdf()` does not
  switch the backend. See the [backend boundary](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md#backend-boundary).
- The `log_cholesky` physical fit is opt-in and experimental; `direct` is the default.
- M1 accepted its real-data references at execution scope: held-out error is
  reported, not gated. TIAGo's effort scale is still open, and its exported PAL
  file was not run on hardware.
- A physically plausible TIAGo fit is still open
  ([#237](https://github.com/thanhndv212/figaroh-plus/issues/237),
  [examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182)).

## Release plan

A release ships what has been accepted: its packages are cleared, each with a
closure record and a core/examples commit pair.

| Version | Outcome | Scope | Status |
|---|---|---|---|
| 0.5.0 | Engineering baseline | W1, W2, W4, D1 | Released 2026-10-03 |
| 0.6.0 | Calibration reference workflow | D2, D6, C1–C4, W3, S1 | Released 2026-10-07 |
| 0.7.0 | Dynamic reference workflow | D4, D7 | Released 2026-10-11 |
| 1.0.0 | M1 accepted, public API declared | M1 review | Released 2026-10-12 |
| 1.1.0 | Calibration estimation improvements | Fixes and additions since 1.0.2 | Released 2026-10-29 |
| 1.2.0 | Opt-in log-Cholesky physical fit | LC1 | Released 2026-11-13 |
| 1.3.0 | Correctness and reliability | Q1–Q3 | Released 2026-12-13 |
| 1.4.0 | Calibration from real measurements | F2 (#293–#297) | Released 2026-12-26 |
| 1.5.0 | UR kinematics export; MuJoCo backend fixes | F3 (#298) | Released 2026-12-26 |
| 1.6.0 | Calibration of robots with closed loops | F4 (#299) | Released 2026-12-29 |
| 1.7.0 | One result file and script API | F5 ([#302](https://github.com/thanhndv212/figaroh-plus/issues/302), [#301](https://github.com/thanhndv212/figaroh-plus/issues/301)), Q4.1, Q4.2; [#361](https://github.com/thanhndv212/figaroh-plus/issues/361), [#367](https://github.com/thanhndv212/figaroh-plus/issues/367), [#368](https://github.com/thanhndv212/figaroh-plus/issues/368), [#370](https://github.com/thanhndv212/figaroh-plus/issues/370) | In release preparation ([#375](https://github.com/thanhndv212/figaroh-plus/issues/375)) |
| 1.8.0 | Load identification | F6 ([#303](https://github.com/thanhndv212/figaroh-plus/issues/303), [#304](https://github.com/thanhndv212/figaroh-plus/issues/304)), S4 | Planned |
| 1.9.0 | Diagnostics, experiment design, structure and performance | S2, S3, Q4.3, Q4.4 | Planned |
| 2.0.0 | Removal of deprecated features; backend selection and parity | Q5, B1 | Planned |
| No version | Studies, which hold no release | D8 (#157–#161) | Open |

Patch releases are in the [changelog](https://github.com/thanhndv212/figaroh-plus/blob/main/CHANGELOG.md).
Numbers after 1.7.0 give the planned order.

**Versioning.** Additions are minor releases; removing a deprecated feature is a
major release, after it has warned for at least one minor release. Fixes for wrong
results or crashes can ship as patch releases. Bug severity takes precedence over
milestone order. The release procedure is in [CONTRIBUTING](https://github.com/thanhndv212/figaroh-plus/blob/devel/CONTRIBUTING.md#merge-and-release-gates).

## Longer-term directions

These are not scheduled. They need an accepted scope and measurable exit criteria
before they enter the release plan.

| Direction | Design material |
|---|---|
| Online identification, richer friction models, information-based experiment design | [Linear terms proposal](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/modular-linear-residual-terms-plan.md) |
| Further simulation backends, benchmarks and a command line | [Backend boundary](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md#backend-boundary) |
| Composable calibration: residuals, priors, camera intrinsics | [External tool comparisons](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/external-tool-comparisons.md) |
| Model-based control and sim-to-real use of identified models | None yet |

To propose work, [open an issue](https://github.com/thanhndv212/figaroh-plus/issues/new/choose).
