# Delivery plans

**Document version: 2026-12-29** · checked against core `devel` `ad35b48` and examples `main` `a91a6e3`

The [roadmap](../../ROADMAP.md) owns priorities and milestone outcomes.
Active plans describe proposed execution order and review gates; task status
belongs in GitHub issues and design contracts in `docs/decisions/`.

| Plan | Version | Status |
| --- | --- | --- |
| [Identification and calibration delivery](identification-calibration-delivery.md) | 2026-12-29 | Active. M1 accepted, 1.5.0 released; closed loops (F4) merged, 1.6.0 in release prep |
| [Calibration studies](calibration-studies-plan.md) | 2026-12-29 | Done; package C5 accepted 2026-10-26 (tracker core #167) |
| [Archived roadmap v2](archive/roadmap-v2.md) | 2026-09-28 | Historical; dates/completion claims are not current commitments |

**Versions.** The date at the top of a plan is its version. When a plan changes,
set that date, name the core and examples commits it was checked against, add a
row to its version table and update the table above. Status refers to what is
merged at those commits, not to open branches.

## How to read delivery issues

FIGAROH work spans two repositories, [figaroh-plus](https://github.com/thanhndv212/figaroh-plus/issues)
(core library) and [figaroh-examples](https://github.com/thanhndv212/figaroh-examples/issues)
(robot examples and datasets). Issue numbers repeat across them, so a reference to
the other repository is written `thanhndv212/figaroh-examples#N` or
`thanhndv212/figaroh-plus#N`; plain `#N` means the same repository. GitHub links
both forms, and `Closes …` only closes issues written this way.

**Roadmap milestones** (M0–M3) are the outcomes in the [roadmap](../../ROADMAP.md):
M0 engineering baseline, M1 trustworthy physical-model workflow, M2 composable
calibration and identification, M3 backend parity. Gates such as M1.3 are steps
within M1 defined in the [delivery plan](identification-calibration-delivery.md).

**Delivery packages** group the work toward a milestone. Each has a stable ID, one
*tracker* issue in figaroh-plus (`type:tracking`) and a GitHub milestone of the same
name in each repository that has work for it.

| Prefix | Area | Example |
| --- | --- | --- |
| W | Workflow foundations: fixtures, regressions, data contracts, process | W3 — data/result contracts |
| D | Dynamic identification | D6 — inertial URDF export |
| C | Geometric calibration | C2 — calibration held-out reference |
| S | Shared reporting, diagnostics, experiment design, composition | S1 — minimum reporting contract |
| U | User onboarding | U1 — general robot/dataset guide |
| B | Backends | B1 — backend capability review |
| LC | Log-Cholesky production (outside baseline M1; released in 1.2.0) | LC1 |
| C5 / D8 | Calibration studies / identification studies (research follow-ups, outside baseline M1) | C5 — calibration studies |
| Q | Code quality and reliability from the 2026-11-12 review (Q1–Q3 released; Q4 and Q5 planned) | Q1 — correctness fixes |
| F | Field requests of 2026-12-24 (F1–F3 released; F4–F6 open) | F4 — closed kinematic loops |

A core issue that affects an example is paired with a figaroh-examples issue; see the
[pairing rule](identification-calibration-delivery.md#coreexamples-pairing-rule).

**Work issues** are the units a PR closes. They are sub-issues of their package
tracker and state Problem, Goal, Acceptance criteria, Out of scope and Dependencies
(the *Feature / work item* template). A tracker closes last, under the
[package closure rules](identification-calibration-delivery.md#work-package-milestone-rules).

**Labels**: `type:bug`, `type:feature`, `type:tracking`; `delivery` marks planned
work; status is one of `status:planned` (scoped, not yet startable),
`status:ready`, `status:blocked` (see the issue's "blocked by"), `status:in-review`
(a PR is open). Unscheduled issues carry no package.
