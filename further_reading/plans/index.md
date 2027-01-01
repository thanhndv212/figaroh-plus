# How delivery works

FIGAROH work is planned in the open through GitHub issues. This page explains how to read them. The [roadmap](https://github.com/thanhndv212/figaroh-plus/blob/devel/ROADMAP.md) gives the direction and the planned release order; issues own scope, acceptance criteria and status.

## How to read delivery issues

FIGAROH work spans two repositories, [figaroh-plus](https://github.com/thanhndv212/figaroh-plus/issues) (core library) and [figaroh-examples](https://github.com/thanhndv212/figaroh-examples/issues) (robot examples and datasets). Issue numbers repeat across them, so a reference to the other repository is written `thanhndv212/figaroh-examples#N` or `thanhndv212/figaroh-plus#N`; plain `#N` means the same repository. GitHub links both forms, and `Closes …` only closes issues written this way.

**Roadmap milestones** (M0–M3) are the outcomes in the roadmap: M0 engineering baseline, M1 trustworthy model workflows, M2 composable calibration and identification, M3 backend parity. Older issues also name the gates of M1: M1.1 inputs, M1.2 verified estimation, M1.3 faithful export, M1.4 accepted reference workflow.

**Delivery packages** group the work toward a milestone. Each has a stable ID, one *tracker* issue in figaroh-plus (`type:tracking`) and usually a GitHub milestone of the same name in each repository that has work for it.

| Prefix | Area                                                                 | Example                            |
| ------ | -------------------------------------------------------------------- | ---------------------------------- |
| W      | Workflow foundations: fixtures, regressions, data contracts, process | W3: data/result contracts          |
| D      | Dynamic identification                                               | D6: inertial URDF export           |
| C      | Geometric calibration                                                | C2: calibration held-out reference |
| S      | Shared reporting, diagnostics, experiment design, composition        | S1: minimum reporting contract     |
| U      | User onboarding                                                      | U1: general robot/dataset guide    |
| B      | Backends                                                             | B1: backend capability review      |
| LC     | Log-Cholesky production, released in 1.2.0                           | LC1                                |
| C5, D8 | Calibration and identification studies, which hold no release        | C5: calibration studies            |
| Q      | Code quality and reliability                                         | Q1: correctness fixes              |
| F      | Field requests                                                       | F4: closed kinematic loops         |

**Work issues** are the units a pull request closes. They are sub-issues of their package tracker and state Problem, Goal, Acceptance criteria, Out of scope and Dependencies (the *Feature / work item* template).

**Labels**: `type:bug`, `type:feature`, `type:tracking`; `delivery` marks planned work; status is one of `status:planned` (scoped, not yet startable), `status:ready`, `status:blocked` (see the issue's "blocked by"), `status:in-review` (a pull request is open). Unscheduled issues carry no package.

## Work-package milestone rules

A tracker closes last. Its package is **Cleared** only when:

1. Its issue roster is complete, including linked core and examples issues. Each issue has one owning package; dependencies elsewhere are linked.
1. Every included issue meets its acceptance criteria, its pull requests are merged and its evidence is linked. Closing an issue as a duplicate, deferred or "not planned" does not count.
1. Package-level acceptance evidence passes on a recorded core/examples commit pair.
1. A maintainer reviews the closure record and confirms the outcome.

The closure record keeps the issue and pull request links, tested revisions, commands, results and limitations. Deferring an issue needs an explicit, reviewed scope change: keep the original issue and reason, and move it to a named package.

## Core/examples pairing rule

A core development or fix is paired with work in `figaroh-examples` whenever an example is affected. If none is affected, no paired item is needed.

1. Before a core issue becomes Ready, check `figaroh-examples` for scripts, configs, expected outputs, docs and tests that use the behaviour being changed, and record the result on the issue: the paired examples issue, or "no example affected" with what was searched.
1. When an example is affected, the core pull request merges first. The examples one follows and records the core commit it was validated against.
1. Both issues record the tested core/examples commit pair and the `validate.py` result. The core issue closes only when its paired item is merged.
1. An unpaired core change is still covered by the release evidence, which runs the examples `validate.py` on the release pair.
