# FIGAROH Roadmap

**Status refreshed: 2026-12-29** · latest release 1.6.0 (closed loops); next is 1.7.0.
Scope: revision 4 (approved 2026-10-02), with packages Q1–Q5 added 2026-11-12 and
field requests F1–F6 added 2026-12-24. Dated sections below keep their date.

Review the [detailed delivery plan](docs/source/further_reading/plans.md)
before implementation. The user requested calibration improvements in parallel
with dynamic identification, with TIAGo mocap as the first calibration reference
and TALOS contact as the second consumer/regression target. Proposed work is not an accepted API, completed
feature or authorization to implement/merge.

FIGAROH turns robot measurements into calibrated, identified models with
explicit validation and export evidence. The proposed next delivery cycle advances two parallel reference workflows in
`figaroh-examples`: dynamic identification → physical model → held-out effort
verification → inertial export, and geometric calibration → identifiable
corrections → held-out pose/contact verification → geometric export.
Both must archive reproducible evidence and validate reloaded models.

This file owns priorities and milestone exit criteria. [GitHub issues](https://github.com/thanhndv212/figaroh-plus/issues)
own individual work items; [CHANGELOG.md](https://github.com/thanhndv212/figaroh-plus/blob/main/CHANGELOG.md) owns release history;
[ARCHITECTURE.md](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md) describes current implementation; and
[design decisions](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/README.md) explain proposals and trade-offs.
The [contribution workflow](https://github.com/thanhndv212/figaroh-plus/blob/main/CONTRIBUTING.md) defines how work reaches `devel`
and then `main`. The docs site embeds this file directly.

## Current evidence and unresolved gates

- Pinocchio and MuJoCo backend modules exist. The high-level identification
  workflow still requires a URDF-based robot; `from_mjcf()` raises
  `NotImplementedError`. See the [backend boundary](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md#backend-boundary).
- Projection and reconstruction utilities exist. Projection results already
  retain both `raw_parameters` and `projected_parameters`; their config
  dictionaries, including `max_seconds`, are passed through by the parser.
  The old roadmap's claims that raw parameters are overwritten and that this
  field is never forwarded are obsolete.
- General URDF export now writes identified first moments and inertia
  tensors and verifies them by reload ([#60](https://github.com/thanhndv212/figaroh-plus/issues/60),
  PR #138, merged 2026-10-06). D6 cleared on 2026-10-06, so the dynamic side
  of the M1.3 export gate is met; the whole gate closes at review.
- The September identification fixes (#11–#14: CAD inertia lookup, optional
  regressor blocks, filtering configuration, relative QR threshold) shipped in
  0.5.0. See the changelog for their exact scope.
- The local baseline before this workflow change was **499 passed, 20 skipped**
  in `figaroh-dev` (Python 3.12). This is dated evidence, not a permanent test
  count or a claim about hosted CI. Details and skipped coverage are in the
  [audit record](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/development/workflow-audit-2026-09-28.md).

### October findings

- The reproduced final-joint acceleration defect ([core #32](https://github.com/thanhndv212/figaroh-plus/issues/32),
  package D1) is fixed by [PR #69](https://github.com/thanhndv212/figaroh-plus/pull/69),
  merged into `devel` on 2026-10-02. UR10/TIAGo signal-rate assumptions still
  require separate examples audits (D2) before new scientific benchmark claims.
- Log-Cholesky research (D5) is closed (2026-10-10). The feasibility spike
  ([core PR #31](https://github.com/thanhndv212/figaroh-plus/pull/31)) recorded
  **revise** and the budget/scaling revision
  ([#30](https://github.com/thanhndv212/figaroh-plus/issues/30)) **no-go**: 8 of 24
  gated fits still exhausted 2000 evaluations.
  [#155](https://github.com/thanhndv212/figaroh-plus/issues/155) then changed the
  method and recorded **go** (2026-11-03). The production version (LC1) shipped in
  1.2.0 as the opt-in, experimental `log_cholesky` fit.
- [Examples PR #13](https://github.com/thanhndv212/figaroh-examples/pull/13) was merged on
  2026-10-08. The Hey5 geometry failure was fixed by W1 (every robot loads from a clean
  checkout) and the 3.7 TALOS regression ([examples #14](https://github.com/thanhndv212/figaroh-examples/issues/14))
  was explained and fixed by W2. Completion of a dataset runner is not a
  passing physical-model workflow.
- Local supplemental comparisons distinguish exact base-preserving SDP
  reconstruction from per-link projection; exact reconstruction yields no
  accepted model and nonlinear dataset candidates exhaust 200 evaluations.
  D4 then measured the direct constrained (LMI) effort fit and selected it for
  D7; it is the default physical fit.
- Existing calibration redistribution, report/archive and geometric export
  helpers provide a starting point for a parallel calibration reference.
  New data/result types or composition interfaces require an ADR first.

### Delivery progress (2026-10-12)

**Cleared:** W1, W2, W4 (M0 delivery roster); D1, D2, C1 (M1.1 inputs);
C2 (calibration side of M1.2); C3 and D6 (M1.3 export); W3 data/result
contracts and S1 minimum reporting (M1.4 groundwork); **C4 calibration
reference** (M1.4); D4 physical-estimation comparison (M1.2) and **D7
dynamic reference** (M1.4). The calibration workstream is complete through M1.4: one
command (`examples/tiago/reference_run.py`) fits TIAGo mocap, reports
held-out marker RMSE of 3.8–4.2 mm on three unused sessions, and exports a
URDF and PAL file that reload within 2.1e-12 m. The dynamic workstream is
complete through M1.4: one command
(`examples/identification_reference.py --robot ur10|tiago`) selects the direct
LMI effort fit, verifies it on held-out splits and exports a URDF that reloads
within 1e-9. U1 onboarding cleared on 2026-10-11. **M1 was accepted on 2026-10-12**
([review tracker #181](https://github.com/thanhndv212/figaroh-plus/issues/181))
on core `779e830` + examples `b167298`: closure records ratified (R-1: W1, W2,
W4, D1, D2, C1, D4, S1, D7), the #97 duplicate closure accepted as completed
(C-1), and scope accepted (S-1 real-data references at execution scope, with
held-out error reported, not gated; S-2 TIAGo effort scale and arm_1 constant
still open; S-3 lumped TIAGo export; S-4 PAL not run on hardware; S-5 TALOS
contact as a regression consumer). The one code gap, G-1 (a failed calibration
fit could be exported), is fixed before 1.0.0: core #182 by PR
#187 (`9dba6da` on `devel`) and examples #124 by PR #127 (`20b6377` on `main`).
Per-package evidence is in the
[implementation status](docs/source/further_reading/plans.md#implementation-status).

**Since 1.0 (2026-10-29).** C5 calibration studies, which bring every
real-data calibration study in `figaroh-examples` to the TIAGo mocap
standard, were accepted on 2026-10-26
([tracker #167](https://github.com/thanhndv212/figaroh-plus/issues/167));
it added no core features. Its follow-up fixes were released in 1.1.0
(2026-10-29). D8 collects optional identification research
(#157–#161) outside baseline M1.

**Code-quality review (2026-11-12).** A review of `devel` at `21994ed`
reproduced four defects and found a fifth by reading: undecimated
identification fails for a subset of joints, the reference torque uses the
wrong rows for a non-prefix active set, the custom-solver path ignores the
sample mask and stage records, `LinearSolver` crashes or ignores options in
some methods, and wrench-mode extra columns use inconsistent rows (not yet
run). All five are in the `v1.1.0` sources. The review also found fallbacks
that hide failures, library `print`/logging violations, unseeded randomness and
tooling that is listed but not run. This work became packages Q1–Q5
under M0; rosters, evidence and the maintainer's decisions are in the
[delivery plan](docs/source/further_reading/plans.md#code-quality-and-reliability-packages-q1q5).
Q1–Q3 shipped in 1.2.1 and 1.3.0; #237 (Q2.6) stays open until
[examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182). Q4
([tracker #340](https://github.com/thanhndv212/figaroh-plus/issues/340)) and Q5
([tracker #341](https://github.com/thanhndv212/figaroh-plus/issues/341)) are not started.

**Log-Cholesky release first (maintainer decision, 2026-11-12).** The LC1 work
is complete on `devel`: go gate #155, production issues #23–#25, the follow-up
fix #234 and examples #11 are all closed. It was released as
1.2.0 on 2026-11-13 ([tracker #240](https://github.com/thanhndv212/figaroh-plus/issues/240)).
Tracker [#20](https://github.com/thanhndv212/figaroh-plus/issues/20) closed the
same day. The fit stays opt-in and experimental;
`direct` remains the default.

**Core/examples pairing (maintainer instruction, 2026-11-12).** A core
development or fix is paired with work in `figaroh-examples` whenever an
example is affected; if none is, no paired item is needed and the issue records
that. The
[pairing rule](docs/source/further_reading/plans.md#coreexamples-pairing-rule)
applies to all packages from this date.

**Field requests (2026-12-24).** `thanhnguyen-io` opened twelve issues
(#293–#304). By maintainer decision their posting order is their priority
order, as packages F1–F6. F1, the integration API crash (#300), shipped in
1.3.2; F2, calibration from real measurements (#293–#297), in 1.4.0; and F3, the
UR kinematics export (#298), in 1.5.0. F4, closed loops (#299,
[tracker #337](https://github.com/thanhndv212/figaroh-plus/issues/337)), shipped
in 1.6.0. On 2026-12-26 the remaining work got
version numbers (1.5.0 to 2.0.0, see the [release plan](#release-plan)), with
closed loops (#299) in 1.6.0. Decisions, order and the pairing check are in the
[delivery plan](docs/source/further_reading/plans.md#field-request-packages-f1f6).

**M0 gate review (accepted 2026-10-12, [tracker #181](https://github.com/thanhndv212/figaroh-plus/issues/181) §9).**
Existing core gates retained (blocking `Lint`, Core CI and Documentation green);
examples assets and dependencies reproducible (W1); numerical regressions
explained (W2); review/merge rules and cleanup applied (W4); exact tested
commit pairs cited as core `fe7dc51` + examples `b8d9c75` (hosted runs
37134266859 / 37136143367) and core tag `v0.5.0` (`02f705a`). The pair is not
clean for the M0 cycle: examples has no `v0.5.0` tag, because pairing started
at 0.6.0.

These are dated observations; verify heads and status before beginning work.
The [delivery plan](docs/source/further_reading/plans.md) maps
concrete work to existing modules and both repositories. Numerical limitations
must be reproduced and classified rather than waived to obtain a green check.

## Delivery order

Milestone IDs below are stable references for issues. `Now` means the next
integration priority; `Next` means queued behind its dependencies; `Later`
and `Research` are unscheduled. Completion requires the exit criteria and
linked validation evidence, not just the presence of a module.

| Milestone | Priority | Outcome | Exit criteria |
|---|---|---|---|
| M0 — Engineering baseline | Now, continuous | Reproducible review and validation in both repositories | Existing core gates retained; examples assets/dependencies reproducible; numerical regressions explained; review/merge rules and cleanup applied; exact tested commit pairs |
| M1 — Trustworthy model workflows | ✅ Accepted 2026-10-12 (#181) | Dynamic and geometric reference workflows with held-out verification and faithful export | Correct signals/frames/units; explicit fit and validation splits; identifiable/physical parameter diagnostics; selected output stage; exported model reload parity; archived report and provenance |
| M2 — Composable calibration and identification | Now; F2 shipped in 1.4.0 | Reusable data/diagnostic primitives and selective regressor/residual composition | Two concrete consumers; accepted narrow ADR; legacy/default numerical parity; additive result compatibility; no premature broad workflow rewrite |
| M3 — Backend parity and broader examples | Later, planned for 2.0.0 | Supported backend operations have measured parity | Actual backend selection or rejection; capability matrix; same-input accuracy/runtime comparisons; supported export/validation path; unsupported capabilities explicit |

M0's delivery roster for this cycle (W1, W2, W4) has cleared: examples assets
and hosted CI are reproducible on both Pinocchio profiles, the TALOS regression
is explained, legacy lint debt is removed and the full pre-commit suite is
blocking. The M0 gate review was accepted on 2026-10-12. M1 was
accepted the same day; both records are under Delivery progress above. Calibration reliability improvements run alongside
dynamic identification; M2 refers to the broader composition architecture,
not a requirement to postpone all calibration work until dynamics finishes.
Versions follow the [release plan](#release-plan): each minor release ships one
accepted outcome; no release date is promised.

### Delivery milestones beneath roadmap outcomes

M0–M3 describe strategic outcomes. Work packages are the delivery milestones
that achieve them; issues are their implementation units. Their canonical
scope, dependencies and closure policy are in the
[work-package milestone rules](docs/source/further_reading/plans.md#work-package-milestone-rules).

| Roadmap outcome / gate | Required delivery milestones in this draft | Status at 2026-12-29 (✅ = cleared) |
| --- | --- | --- |
| M0 reviewed delivery scope | W1 fixtures, W2 regression diagnosis, W4 engineering process | ✅ **W1, W2, W4 all cleared** |
| M1.1 inputs | D1–D2 dynamic signals; C1 calibration frames/data | ✅ **D1, D2, C1 all cleared** |
| M1.2 estimation | D3–D4 dynamic truth/comparison; C2 calibration truth/holdout | ✅ **C2, D3, D4** all cleared |
| M1.3 export | D6 inertial export; C3 geometric export | ✅ **C3, D6** both cleared |
| M1.4 integrated workflows | W3 minimum contracts, S1 minimum reports, D7 dynamic reference, C4 calibration reference, U1 verified onboarding | ✅ **W3, S1, C4, D7, U1** |
| M0 code quality and reliability (2026-11-12 review) | Q1 correctness fixes, Q2 fail loudly, Q3 tooling; then Q4 structure and performance; Q5 breaking removals | ✅ **Q1–Q3** released in 1.2.1 and 1.3.0 ([tracker #279](https://github.com/thanhndv212/figaroh-plus/issues/279)), except #237, open until examples #182. Not started: Q4.1–Q4.2 in 1.7.0, Q4.3–Q4.4 in 1.9.0, Q5 in 2.0.0 |
| Field requests (2026-12-24) | F1 integration API crash, F2 calibration from real measurements, F3 UR kinematics export, F4 closed loops, F5 script API and result file, F6 load identification | ✅ **F1–F4** released in 1.3.2, 1.4.0, 1.5.0 and 1.6.0; F5 in 1.7.0, F6 in 1.8.0 |
| M2 follow-up | S2 uncertainty, S3 experiment-design improvements, S4 selective composition; W3 is prerequisite groundwork | ✅ W3 groundwork done; S2 partly done (#107), S3 waits on S2 (both 1.9.0); S4 in 1.8.0 |
| M3 backend parity | B1 capabilities and measured parity; broader ports need separately reviewed packages | Planned for 2.0.0; M1 accepted, not started |
| Optional nonlinear research | D5 and linked production #23–#25 when that path is approved; excluded from baseline M1 closure | D5 cleared; LC1 released in 1.2.0 (2026-11-13), tracker #20 closed |
| Calibration studies (after M1) | C5: every calibration study to the TIAGo mocap standard | ✅ **C5** accepted 2026-10-26 (#167) |
| Optional identification research | D8: #157–#161 and examples #115; excluded from baseline M1 | Open, planned ([tracker #345](https://github.com/thanhndv212/figaroh-plus/issues/345)) |

A delivery milestone is cleared only when **all included issues meet their
acceptance criteria**, required changes are reviewed/merged, and milestone-level
integration evidence is accepted. Deferred or administratively closed issues
are not completed work; scope changes require review and preserve the original
roster/history. Each roadmap gate closes only when all required delivery
milestones and its own exit criteria pass. M0's delivery roster is scoped per
cycle; ongoing maintenance does not prevent acceptance of that reviewed cycle.

GitHub milestones and issue rosters are available in the
[delivery register](docs/source/further_reading/plans.md#github-delivery-register).
The optional LC1 tracker reuses Feature 3 #20 and remains outside baseline M1.

Track the chain in both directions: roadmap gate → delivery milestone → owning
issues → reviewed PRs → acceptance report. Issue/project records own current
status and evidence links; this roadmap does not duplicate live checklists.

### M1 review gates

| Gate | Dynamic workstream | Calibration workstream |
| --- | --- | --- |
| M1.1 — Inputs and reproducibility | Correct tangent derivatives; audited rates/conversions; synchronized channels; independent preprocessing | Audited observation frames, units and timestamps; reproducible TIAGo/TALOS baseline; explicit gauge/measurement assumptions |
| M1.2 — Verified estimation protocol | Fresh UR10 truth fixture; distinct base/SDP/projection/nonlinear objectives; frozen comparison and solver status | Synthetic correction truth in identifiable coordinates; genuine held-out postures; solver/gauge/regularization diagnostics |
| M1.3 — Faithful model export | Complete first-moment/tensor semantics; physical verdict and reloaded-model RNEA parity | Redistribution semantics; exported/reloaded FK parity; runtime correction output where relevant |
| M1.4 — Accepted reference workflow | Supported physical baseline → held-out effort report → export/archive; nonlinear integration only after go | Geometric fit → held-out pose/contact report → export/archive; contact-only evidence explicitly labeled |

The calibration and dynamic gates are reviewed independently. M1 closes when
all required delivery milestones above and both reference outcomes pass. A supported physical dynamic baseline can
ship without waiting for log-Cholesky go; the nonlinear method remains opt-in
and conditional. A failed/fallback model cannot silently become an exportable
production result. Future uncertainty and experiment-design work follows stable
reference baselines, with backend expansion queued behind measured parity.

## Release plan

Versions follow roadmap outcomes, not commit counts. A release ships what has
been accepted: its delivery packages are cleared, each with a closure record
and a core/examples revision pair, and those records are its evidence.

| Bump | When |
|---|---|
| **0.MINOR** (before 1.0) | One roadmap outcome or gate side is accepted |
| **0.x.PATCH** | Wrong-result or crash fixes with no behaviour change, from a `main` hotfix branch, then merged back into `devel` |
| **1.0.0** | M1 accepted (both reference workflows), public API declared, deprecated features removed; a release candidate first (waived by the maintainer for 1.0.0 on 2026-10-12, #192) |
| **After 1.0** | M2 additions are minor releases; removing a deprecated feature is a major release |

A deprecated feature warns for at least one minor release before it is removed;
removals were batched into 1.0 and the next batch (Q5) into 2.0. The Q1.1
active-joint row defect gives wrong reference torques without an error, so it
ships as a patch release from `main` (maintainer decision, 2026-11-12); with
1.2.0 released first, that patch is 1.2.1. Optional research (D5/LC1) ships as an opt-in
feature in the minor release after its go decision and never holds a release.

| Version | Outcome | Delivery packages | Status |
|---|---|---|---|
| 0.5.0 | M0 engineering baseline | W1, W2, W4, D1 | Released 2026-10-03 |
| 0.6.0 | Calibration reference workflow (M1.1–M1.4, calibration side) and shared foundations | D2, C1–C4, W3, S1; D6 inertial export and D3 fixture fixes, both accepted | Released 2026-10-07 ([release](https://github.com/thanhndv212/figaroh-plus/releases/tag/v0.6.0), [tracker #146](https://github.com/thanhndv212/figaroh-plus/issues/146)); examples tag `v0.6.0` |
| 0.7.0 | Dynamic reference workflow (M1.2–M1.4, dynamic side) | D4, D7 (D5 no-go; LC1 #155 not included) | Released 2026-10-11 ([release](https://github.com/thanhndv212/figaroh-plus/releases/tag/v0.7.0), [tracker #177](https://github.com/thanhndv212/figaroh-plus/issues/177)); examples tag `v0.7.0` |
| 1.0.0 | M1 accepted | M1 review ✅ (2026-10-12, [#181](https://github.com/thanhndv212/figaroh-plus/issues/181)); public API (#184), deprecation removals (#185, examples #125), G-1 (#182) and RC procedure (#186) done. Released 2026-10-12 without a release candidate (maintainer decision; [release](https://github.com/thanhndv212/figaroh-plus/releases/tag/v1.0.0), [tracker #192](https://github.com/thanhndv212/figaroh-plus/issues/192)); examples tag `v1.0.0` |
| 1.0.1 | Documentation and housekeeping | none (no library code) | Released 2026-10-12; examples `v1.0.0` remains the pair |
| 1.0.2 | Documentation | none (no library code) | Released 2026-10-13; examples `v1.0.0` remains the pair |
| 1.1.0 | Calibration estimation improvements and C5 follow-up fixes | none (fixes and additions since 1.0.2; maintainer decision 2026-10-29) | Released 2026-10-29 ([tracker #228](https://github.com/thanhndv212/figaroh-plus/issues/228)); examples tag `v1.1.0` |
| 1.2.0 | Opt-in log-Cholesky physical fit (optional research path, after its go decision) | LC1: #23–#25, #234, examples #11 | Released 2026-11-13 ([tracker #240](https://github.com/thanhndv212/figaroh-plus/issues/240)); examples tag `v1.2.0`; tracker #20 closed |
| 1.2.1 | Hotfix: active-joint row selection | Q1.1 | Released 2026-11-15 from `main` ([tracker #251](https://github.com/thanhndv212/figaroh-plus/issues/251)) |
| 1.3.0 | Correctness and reliability (M0) | Q1.2–Q1.4, Q2 (including Q2.6 mass plausibility, #237), Q3 | Released 2026-12-13 ([tracker #279](https://github.com/thanhndv212/figaroh-plus/issues/279)); examples tag `v1.3.0` |
| 1.3.1 | Geometric calibration export fixes (M1.3 export follow-up) | #283, #285 (examples #200) | Released 2026-12-20 ([tracker #288](https://github.com/thanhndv212/figaroh-plus/issues/288)); examples tag `v1.3.1` after examples #200, pin `>=1.3,<1.4` unchanged |
| 1.3.2 | Hotfix: identification from CSV files through the integration API | F1 ([#300](https://github.com/thanhndv212/figaroh-plus/issues/300)) | Released 2026-12-25 from `main` ([tracker #307](https://github.com/thanhndv212/figaroh-plus/issues/307)); examples tag `v1.3.2` (README row only), pin `>=1.3,<1.4` unchanged |
| 1.4.0 | Calibration from real measurements: compliance, payloads, sessions, attitude outliers, noise per posture (M2) | F2 (#293–#297) | Released 2026-12-26 ([tracker #317](https://github.com/thanhndv212/figaroh-plus/issues/317)); examples tag `v1.4.0`, pin `>=1.4,<1.5`; [design record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/calibration-measurement-extensions.md) accepted 2026-12-24 |
| 1.5.0 | UR kinematics export; MuJoCo backend fixes | F3 ([#298](https://github.com/thanhndv212/figaroh-plus/issues/298)); bugs [#312](https://github.com/thanhndv212/figaroh-plus/issues/312), [#313](https://github.com/thanhndv212/figaroh-plus/issues/313) and [#327](https://github.com/thanhndv212/figaroh-plus/issues/327); examples follow-ups of 1.3.0: [examples #193](https://github.com/thanhndv212/figaroh-examples/issues/193) (closes core #266) and [examples #194](https://github.com/thanhndv212/figaroh-examples/issues/194) (closes core #267) | Released 2026-12-26 ([tracker #329](https://github.com/thanhndv212/figaroh-plus/issues/329)); examples tag `v1.5.0`, pin `>=1.5,<1.6` |
| 1.6.0 | Calibration of robots with closed loops | F4 ([#299](https://github.com/thanhndv212/figaroh-plus/issues/299)) | Released 2026-12-29 ([tracker #355](https://github.com/thanhndv212/figaroh-plus/issues/355)); examples tag `v1.6.0`, pin `>=1.6,<1.7`; package [tracker #337](https://github.com/thanhndv212/figaroh-plus/issues/337); [design record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/closed-loop-calibration.md) accepted 2026-12-27; production approved 2026-12-27 |
| 1.7.0 | One result file and script API | F5 ([#302](https://github.com/thanhndv212/figaroh-plus/issues/302), then [#301](https://github.com/thanhndv212/figaroh-plus/issues/301)) with Q4.1 and Q4.2 ([examples #217](https://github.com/thanhndv212/figaroh-examples/issues/217)); bug [#361](https://github.com/thanhndv212/figaroh-plus/issues/361) | In progress |
| 1.8.0 | Load identification (M2) | F6 ([#303](https://github.com/thanhndv212/figaroh-plus/issues/303), [#304](https://github.com/thanhndv212/figaroh-plus/issues/304)) with S4 | Planned |
| 1.9.0 | Diagnostics, experiment design, structure and performance (M0, M2) | S2, S3, Q4.3, Q4.4 | Planned; S3 waits on S2 |
| 2.0.0 | Removal of deprecated features; backend selection and parity (M3) | Q5, B1 | Planned; Q5 waits on Q4. The deprecation warnings have been out since 1.3.0 |
| No version | Studies, which hold no release | D8 (#157–#161); [examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182), a plausible TIAGo physical fit (closes core #237) | Open |

Numbers after 1.6.0 give the planned order, not dates.

Each release is tracked by a core release issue. It lists the packages in scope
and what is excluded, freezes `devel`, and records the release-candidate
evidence on one core/examples pair: core tests, hosted CI on both Pinocchio
profiles, examples `validate.py`, package build with `twine check` and a clean
wheel install, and the docs build. The release PR bumps both version strings
and dates the changelog with a scope paragraph, behaviour changes, migration
notes and limitations. The [release sequence](https://github.com/thanhndv212/figaroh-plus/blob/devel/CONTRIBUTING.md#merge-and-release-gates)
then merges `devel` into `main` with a merge commit (branch deletion off); one
build from the `vX.Y.Z` tag goes to PyPI and the GitHub release, with matching
sha256. The examples repository pins `figaroh>=X.Y,<X.(Y+1)` and is tagged
`vX.Y.Z` as the paired revision. Finally `main` is merged back into `devel`.

## Work to split into issues

Create focused issues from these candidates as they enter `Ready`; keep their
acceptance criteria and changing status in the tracker. A core issue that
affects an example has a paired `figaroh-examples` issue under the
[pairing rule](docs/source/further_reading/plans.md#coreexamples-pairing-rule):
use a parent issue in `figaroh-plus` and linked implementation issues/PRs in
`figaroh-examples`, with the tested commit pair recorded. An issue that affects
no example records that instead.

| Candidate | Milestone | Evidence or acceptance gate |
|---|---|---|
| ✅ Legacy lint and formatting cleanup | M0 follow-up | **Done in W4** (#81–#85 via #87–#92); full pre-commit is a blocking gate (#93) |
| ✅ Regressor tests that skip on incompatible mocks | M0 follow-up | **Done in W4** (#58 via #80): obsolete mocks replaced with real-model coverage |
| ✅ Signal-rate/provenance audits and fresh UR10 truth data | M1.1/M1.2 | ✅ Audits **done in D2**; fresh UR10 truth data **done in D3** (examples #89, frozen protocol v1). Original gate: independent analytic truth and validation trajectories |
| ✅ Physical estimator comparison and convergence revision | M1.2 | **Done in D4** (#39; examples #22 report): direct LMI effort fit selected for D7. Original gate: reuse #30; distinguish exact reconstruction, direct constrained effort fitting, per-link projection and log-Cholesky; freeze metrics/extra-column policies before measurement |
| ✅ Calibration held-out reference and export parity | Parallel M1.1–M1.4 | ✅ TALOS #14 diagnosed (W2), held-out reference (C2) and reloaded-model FK parity (C3) **done**; integrated TIAGo reference **done in C4** (examples #29 via examples #88) |
| ✅ General robot/dataset onboarding guide | Parallel M1 / proposed U1 | **Done in U1** (examples #33 via examples PR #123). Original gate: Data/model inventory → method choice → acquisition/processing → fit interpretation → held-out validation/export; reusable experiment brief; worked dynamic and TIAGo mocap cases; missing-data limitations explicit |
| ✅ Narrow data/result contract | M1/M2 | **Done in W3** (core #126/#128/#130, examples #84). Original gate: Inventory current adapters; ADR; two consumers; legacy dictionaries/configs remain compatible; proposed types not presented as existing API |
| ✅ Full inertial URDF export | M1 correctness | **Merged in D6** (#60, PR #138). Original gate: first moments and inertia tensors survive export/reload; mass/CoM conventions and inertia reference frames are tested |
| ✅ End-to-end reference example | M1 | Calibration side ✅ done in C4; dynamic side ✅ **done in D7** (#42). Original gate: connect the existing projection, reconstruction, verification, export and archive APIs; demonstrate improvement on held-out data |
| ✅ Identification and solver correctness fixes (Q1.1–Q1.4) | M0 / Q1 | **Released in 1.2.1 and 1.3.0.** Original gate: regression test that fails before the fix; paired examples change where an example is affected (Q1.1, Q1.4); wrench-mode defect reproduced before it is fixed |
| Failures reported instead of hidden; library logging; seeded randomness; implausible physical fits reported (Q2.1–Q2.6) | M0 / Q2 | **Released in 1.3.0**; #237 (Q2.6) stays open until examples #182. Original gate: no silent fallback on the reference workflows; affected examples updated; TIAGo physical fit within its configured mass bounds |
| ✅ Packaging, test and CI configuration; contributor workflow (Q3.1–Q3.4) | M0 / Q3 | **Released in 1.3.0.** Original gate: clean install; coverage reported on hosted CI; documentation statements match metadata; changelog entries no longer conflict between PRs |
| ✅ MuJoCo backend bugs #312, #313 | M3 correctness, 1.5.0 | **Released in 1.5.0.** Original gate: regression tests on a robot with two or more joints; same poses and Jacobians as Pinocchio in the same frame |
| ✅ Trajectory design from an infeasible first posture, #327 | 1.5.0 | **Released in 1.5.0.** Original gate: an infeasible first draw is replaced; seeds that already worked keep their trajectory |
| Field requests #293–#304 (F1–F6) | M0 (F1), M2 (others) | **F1–F4 released** (#293–#300); #301–#304 open. Acceptance criteria are on each issue; default results numerically unchanged; pairing check repeated before Ready |
| Typed results, class splits, performance (Q4.1–Q4.4) | M0 / Q4, with S4 | ADR for typed contracts; numerical parity on both reference workflows; old keys remain as a deprecated view |
| Backend selection in `RobotIdentificationSystem` | M3 correctness | `from_urdf(backend=...)` currently stores a name while loading the usual Robot; selection must change the executing backend or reject unsupported choices |
| Optional backend/solver coverage | M0/M3 | Record tested dependency versions and skips; CI covers Python 3.10, 3.12 and 3.14; broaden OS coverage |

Bug severity takes precedence over milestone order. A reproducible wrong-result
bug can be fixed immediately without starting the rest of its milestone.

## Existing tracks and design material

The active [delivery plan](docs/source/further_reading/plans.md)
contains work packages, dependency order and proposed workflow amendments.
Milestone/issue setup is authorized and linked from the plan; implementation
proceeds one ready issue at a time after its unresolved decisions are reviewed.
Track letters from the previous roadmap remain useful labels for issues.
Detailed historical tasks are retained in the [archived v2 roadmap](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/plans/archive/roadmap-v2.md);
its old dates and completion claims are not current commitments.

| Track | Retained scope | Delivery home / design reference |
|---|---|---|
| A — Algorithmic core | Physical consistency, reconstruction, CAD constraints, modular pipeline, model visualization; later online ID, friction models and FIM-based experiment design | M1/M2; [linear terms proposal](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/modular-linear-residual-terms-plan.md) |
| B — Backends | Pinocchio/MuJoCo parity, explicit API capabilities, benchmarks and CLI; later Genesis/IsaacSim | M3; [current backend limits](https://github.com/thanhndv212/figaroh-plus/blob/main/ARCHITECTURE.md#backend-boundary) |
| C — Reporting and quality | Verification, reports/archives; remaining optimal-task reporting and report-schema decisions | M0/M1; [comparison and reporting rationale](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/external-tool-comparisons.md) |
| D — Calibration composability | Residuals, staged solving, priors, camera intrinsics, sensor input and camera-YAML export | M2; [calibration design material](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/external-tool-comparisons.md) |
| E — Examples and robot ports | TALOS/TX40 script parity, TIAGo eye-hand work, suspension/backlash examples and export integration | M1/M3; [example audit](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/figaroh-examples-improvement_plan.md), [TIAGo review](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/tiago-calibration-and-port-review.md) |
| F — Deployment and sim-to-real | Data adapters, model-based control, rollout refinement and retargeting | Research; [deployment proposal](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/sim2real-modelbased-deployment.md) |

The SO-101 example added to `figaroh-examples` is useful simulation evidence for
gravity/friction identification. It does not establish complete inertial export
or physical-hardware validation for M1. Existing TIAGo suspension/backlash work
remains a research example; generic core promotion has separate gates in the
[composition proposal](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/decisions/modular-linear-residual-terms-plan.md).

## Review and completion

At milestone review, record the core/examples revisions, environment, commands,
pass/fail/skip counts and domain metrics using the [validation guide](https://github.com/thanhndv212/figaroh-plus/blob/main/docs/development/validation.md).
A numerical improvement needs a comparable dataset and metric; a successful
URDF write needs a reload/round-trip check; a simulated result is labeled as such.

Update this roadmap when a milestone's outcome or priority changes. Update the
issue for task progress, the architecture for changed contracts, and the changelog
for shipped behavior. Research enters the delivery queue only after its scope,
dependencies and measurable exit criteria are accepted.
