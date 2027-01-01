# Identification and calibration delivery plan

**Document version: 2026-12-29** · checked against core `v1.6.0` and examples `v1.6.0`

| Version | Change |
| --- | --- |
| 2026-12-29 | Status, diagram, path forward, rosters and register brought up to 1.6.0; trackers and milestones added for F4–F6, Q4 and Q5; tracker added for D8; LC1 milestones closed |
| 2026-12-26 | Versions 1.5.0 to 2.0.0 assigned |
| 2026-12-24 | Field-request packages F1–F6 added |
| 2026-11-12 | Code-quality packages Q1–Q5, the core/examples pairing rule and the release order (log-Cholesky first, as 1.2.0) added |
| 2026-10-12 | Status refreshed after the M1 acceptance review |
| 2026-10-02 | Revision 4: tracker setup approved |

**Status:** active. M1 is accepted and 1.6.0 is released;
1.7.0 is next (see [implementation status](#implementation-status) and
[path forward](#path-forward)). The scope is still revision 4 with the additions
above. Sections marked *historical* keep their original text.

Confirmed user preferences: advance calibration alongside dynamic identification;
TIAGo mocap is the first calibration reference, with TALOS contact as the
second consumer/regression target. The user authorized GitHub milestone/issue creation on 2026-10-02 and requested
one-by-one delivery. Tracker setup does not accept unresolved public interfaces,
change solver defaults, or approve automatic implementation/merges. Review issue
readiness before selecting implementation work. Existing approved work and open PRs
retain their own review gates.

## Purpose and scope

Deliver two trustworthy workflows within the existing package structure:

1. Measurements → dynamic identification → physical model → held-out effort
   verification → inertial URDF export/reload → archived report.
2. Measurements → geometric calibration → identifiable corrections → held-out
   pose/contact verification → geometric export/reload → archived report.

The workstreams proceed in parallel through focused PRs, not simultaneous
edits to shared workflow classes. Their shared foundations are provenance,
units/frames, explicit result stages, validation and reproducible artifacts.
Dynamic and geometric solvers remain mathematically distinct.

The [roadmap](../source/further_reading/roadmap.md) owns priority and milestone outcomes.
This document owns the proposed work breakdown, dependencies, alternatives
and review sequence. Once approved, GitHub issues own changing task status
and detailed acceptance criteria. [Architecture](../source/concepts/architecture.md) continues
to describe existing code, not these proposed contracts. Existing design
records remain authoritative for their scope; this plan does not supersede
the modular-terms, Pinocchio-support or log-Cholesky decisions.

## Evidence motivating the plan

*Historical: observations of 2026-10-02. The packages they led to have cleared.*

| Observation at 2026-10-02 | Consequence |
| --- | --- |
| Core #32 reproduces missing final-joint acceleration | Signal correctness precedes new dataset-based numerical claims |
| UR10/TIAGo sampling/filter assumptions disagree | Add explicit timing and derivative provenance before refitting |
| Exact base-preserving SDP returns no accepted model on the three robot datasets | Diagnose constraints/scaling; distinguish reconstruction from direct constrained estimation |
| All dataset log-Cholesky fits exhaust 200 evaluations | Keep #23–#25 conditional; investigate #30 rather than promote finite candidates |
| Per-link projection succeeds on UR10/TX40 but changes the base fit | Report it as a separate method and select exported stages explicitly |
| Inertial URDF first-moment/tensor handlers are stubs | A file-write success cannot close physical-model delivery |
| Examples CI fails on missing Hey5 geometry and TALOS 3.7 held-out regression | Make assets reproducible and retain numerical regression gates |
| Current examples have robot-specific loaders and existing reporting/export helpers | Improve adapters and reuse primitives before proposing a new framework |

Sources: core issues #20/#22–#25/#30/#32, core PR #31, examples issues
#11/#12/#14 and PR #13 (merged 2026-10-08). The examples dynamic report and supplemental
analysis were local additions on the PR branch at that date. Reports include failed
solver statuses and preprocessing limitations; they are not scientific go
approval. Current issue/PR status must be checked when work starts.

## Ownership within the current repositories

| Concern | Existing owner | Change boundary |
| --- | --- | --- |
| Dynamics preprocessing and regression | `identification/{identification_tools,base_identification,parameter}.py` and `tools/regressor.py` | Fix numerical contracts and expose diagnostics through existing workflow |
| Physical checks, projection, reconstruction, physical fit | `identification/{physical_consistency,reconstruction,physical_fit,log_cholesky_fit,inertial_parameterization,selection}.py` | Keep distinct operations; `direct` is the default physical fit and `log_cholesky` is opt-in |
| Geometric preprocessing/solving | `calibration/{base_calibration,calibration_tools,data_loader,config,estimation,payload,sessions}.py` | Fix proven problems; retain frame conventions and existing subclasses |
| Closed kinematic loops | `calibration/closed_loops.py`, `calibration/closed_loop_kinematics.py`, `calibration/_loop_solver.py` (internal) | Every estimation method fits closed loops; `tools/closed_loop_export.py` writes the parameter file; see [F4](#field-request-packages-f1f6) |
| Typed data contract | `data/{trajectory,observations,protocol,source}.py`, `tools/stages.py` | Additive; dictionary interfaces remain |
| Export and export verification | `tools/{urdf_exporter,export_validation,geometric_calibration_export,ur_kinematics_export}.py` | Reuse handlers/checks; complete missing inertial semantics |
| Reports and archives | `tools/{identification_report,report,compare_report,run_archive}.py`, `utils/results_manager.py` | Reuse output machinery; add explicit stage/provenance fields through an approved contract |
| Robot I/O and conversions | `figaroh-examples/examples/<robot>/utils/` | CSV adapters, current-to-effort mapping and robot-specific assumptions stay here |
| Robot models/config/data | `examples/<robot>/{urdf,config,data}` and shared `models/` | Preserve originals; document sources, frames, sample rates and redistribution constraints |
| Research comparisons | Core private `docs/development/spikes/`; examples `benchmarks/` | Explicit source/commit dependency; never present as supported package API |
| Reference user workflows | Existing robot entry points under `examples/<robot>/` | Integrate validated primitives after research acceptance; avoid a competing CLI |

The typed data contract was delivered by W3 ([#54](https://github.com/thanhndv212/figaroh-plus/issues/54), [#55](https://github.com/thanhndv212/figaroh-plus/issues/55), [#131](https://github.com/thanhndv212/figaroh-plus/issues/131)):
`TrajectoryData` holds dynamic samples and `PoseObservations` holds geometric
observations, as separate payloads, and `StageResult` records a result stage.
The [decision record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/data-result-contract.md) owns the
contract. Typed workflow results and configuration are not part of it; they are
Q4.2, planned for 1.7.0 with F5.

## Dependency structure

```mermaid
flowchart TD
    R["Scope and contract review"]
    W1["<b>W1: Fixtures</b> · #33 ✅<br/>✓ ex#15 ex#16 ex#43 ex#59"]
    W2["<b>W2: TALOS regression</b> · #34 ✅<br/>✓ ex#14 ex#48"]
    W3["<b>W3: Data/result contracts</b> · #35 ✅<br/>✓ #54 #55 #125 #131<br/>✓ ex#17"]
    W4["<b>W4: Engineering process</b> · #50 ✅<br/>✓ #56 #57 #58 #73 #81–#85<br/>✓ ex#18 ex#40 ex#45 ex#50<br/>✓ ex#56 ex#60 ex#76"]
    D1["<b>D1: Acceleration correctness</b> · #36 ✅<br/>✓ #32"]
    D2["<b>D2: Signal audit</b> · #37 ✅<br/>✓ ex#19 ex#20 ex#51"]
    D3["<b>D3: UR10 truth fixture</b> · #38 ✅<br/>✓ #142 #143<br/>✓ ex#21"]
    D4["<b>D4: Physical comparison</b> · #39 ✅<br/>✓ #59 ex#12 ex#22"]
    D5["<b>D5: Convergence research</b> · #40 ✅<br/>✓ #22 (revise) #30 (no-go)"]
    D6["<b>D6: Inertial export</b> · #41 ✅<br/>✓ #60 (PR #138)"]
    D7["<b>D7: Dynamic reference</b> · #42 ✅<br/>#61✓ #116✓<br/>ex#23✓ ex#68✓ ex#69✓"]
    C1["<b>C1: Frames/data audit</b> · #43 ✅<br/>✓ ex#24 ex#25"]
    C2["<b>C2: Calibration truth/holdout</b> · #44 ✅<br/>✓ #101 #102 #105 #110 #113<br/>✓ ex#26 ex#27 ex#67"]
    C3["<b>C3: Geometric export</b> · #45 ✅<br/>✓ #62 #111 #114 #123<br/>✓ ex#28"]
    C4["<b>C4: Calibration reference</b> · #46 ✅<br/>✓ #97 #98 #99 #119 #120<br/>✓ ex#29"]
    C5["<b>C5: Calibration studies</b> · #167 ✅<br/>✓ ex#96–ex#101 ex#70 ex#71 ex#172<br/>✓ data ex#104–ex#114<br/>accepted 2026-10-26"]
    D8["<b>D8: Identification studies</b> (research) · #345<br/>open: #157–#161 ex#115<br/>no version"]
    S1["<b>S1: Minimum reporting contract</b> · #47 ✅<br/>✓ #63 #70 #100 #103<br/>✓ ex#30 ex#36"]
    U1["<b>U1: Onboarding acceptance</b> · #51 ✅<br/>✓ #66<br/>✓ ex#33"]
    A["M1 acceptance review ✅"]
    S2["<b>S2: Sensitivity/uncertainty</b> · #48<br/>✓ #107<br/>open: #64 ex#31<br/>1.9.0"]
    S3["<b>S3: Improved experiment design</b> · #49<br/>✓ #90<br/>open: #65 ex#32<br/>1.9.0"]
    S4["<b>S4: Selective composition</b> · #52<br/>open: #67<br/>1.8.0"]
    B1["<b>B1: Backend parity</b> · #53<br/>open: #68 ex#34<br/>2.0.0"]
    LC1["<b>LC1: Log-Cholesky production</b> · #20 ✅<br/>✓ #155 (go) #23 #24 #25 #234<br/>✓ ex#11<br/>released 1.2.0, 2026-11-13"]
    Q1["<b>Q1: Correctness fixes</b> ✅<br/>✓ #245 #247 #249 #253<br/>✓ ex#184 ex#185<br/>released 1.2.1, 1.3.0"]
    Q2["<b>Q2: Fail loudly</b> ✅<br/>✓ #262 #264 #266 #267 #269<br/>✓ ex#190 ex#193 ex#194<br/>open: #237 (waits on ex#182)<br/>released 1.3.0"]
    Q3["<b>Q3: Tooling</b> ✅<br/>✓ #254 #258 #259 #274<br/>✓ ex#186 ex#188<br/>released 1.3.0"]
    Q4["<b>Q4: Structure and performance</b> · #340<br/>Q4.1–Q4.2: 1.7.0<br/>Q4.3–Q4.4: 1.9.0"]
    Q5["<b>Q5: Breaking removals</b> · #341<br/>2.0.0"]
    F1["<b>F1: Integration API crash</b> ✅<br/>✓ #300<br/>released 1.3.2"]
    F2["<b>F2: Calibration from real measurements</b> ✅<br/>✓ #293–#297<br/>released 1.4.0"]
    F3["<b>F3: UR kinematics export</b> ✅<br/>✓ #298 ex#211<br/>released 1.5.0"]
    F4["<b>F4: Closed loops</b> · #337<br/>✓ #299<br/>released 1.6.0"]
    F5["<b>F5: Script API and result file</b> · #338<br/>open: #302, then #301<br/>1.7.0"]
    F6["<b>F6: Load identification</b> · #339<br/>open: #303 #304<br/>1.8.0"]

    R --> W1
    R --> W2
    R --> W3
    R --> W4
    W1 --> D2
    D1 --> D3
    D2 --> D3
    D3 --> D4
    D4 --> D5
    D6 --> D7
    D4 --> D7
    D5 -. optional nonlinear path .-> D7
    D5 --> LC1
    W1 --> C1
    W2 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
    C4 --> C5
    D4 --> D8
    C5 -. more worked studies .-> U1
    W3 --> S1
    S1 --> D7
    S1 --> C4
    D7 --> U1
    C4 --> U1
    D7 --> A
    C4 --> A
    U1 --> A
    A --> S2
    S2 --> S3
    A --> S4
    W3 --> S4
    A --> B1
    LC1 -. "released first (1.2.0)" .-> Q1
    Q1 --> Q4
    Q2 --> Q4
    Q3 --> Q4
    Q4 -. typed contracts designed together .-> S4
    Q2 --> Q5
    Q4 --> Q5
    F1 --> F5
    F2 -. "released first (1.4.0)" .-> Q4
    Q4 -. "Q4.2 designed together" .-> F5
    F2 -.-> F3 -.-> F4 -.-> F5 -.-> F6
    F6 -. possible second consumer .-> S4

    classDef cleared fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px,color:#1b5e20
    classDef active fill:#fff3cd,stroke:#b8860b,stroke-width:3px,stroke-dasharray:6 3,color:#5c4400
    classDef unblocked fill:#fff3cd,stroke:#b8860b,color:#5c4400
    class R,W1,W2,W3,W4,D1,D2,D3,D4,D5,D6,D7,C1,C2,C3,C4,C5,S1,U1,A,LC1,Q1,Q2,Q3,F1,F2,F3,F4 cleared
    class S2,S4,B1,D8,Q4,F5,F6 unblocked
```

Legend (2026-12-29): **green ✅ = done**: the tracker is cleared, or, for
Q1–Q3 and F1–F3, which have release trackers only, the work is released (Q2 keeps
one open follow-up, #237);
**dashed amber = in progress**; **amber = unblocked**, all solid-arrow
prerequisites met, not started or only partly done; uncoloured = blocked on an
upstream package. A version in an unfinished box is the planned release.
Each box lists its tracker number, then its issues (core first, then `ex#` =
figaroh-examples). Issues marked ✓ are closed; those after "open:" are not.
Rosters of Q1–Q5 and F1–F6 are in
[code-quality packages](#code-quality-and-reliability-packages-q1q5) and
[field requests](#field-request-packages-f1f6).

### Implementation status

Status as of 2026-12-29, taken from the GitHub trackers. The trackers stay
authoritative; refresh this table and the document version when a tracker closes.

| Package | Status | Closed | Delivered by / remaining |
| --- | --- | --- | --- |
| **W1** fixtures | ✅ **Cleared** | 2026-10-03 | examples #44, #57, #61, #62: hosted examples CI on both Pinocchio profiles; every robot loads from a clean checkout |
| **W2** TALOS regression | ✅ **Cleared** | 2026-10-03 | examples #46, #54: examples #14 explained; deterministic TALOS fixtures and noise-floor held-out checks |
| **W4** engineering process | ✅ **Cleared** | 2026-10-03 | core #71, #74, #80, #86–#93; examples #37, #40, #47: templates, real-model regressor tests, lint debt removed, full pre-commit blocking |
| **D1** acceleration | ✅ **Cleared** | 2026-10-02 | core #69 (fixes #32) |
| **D2** signal audit | ✅ **Cleared** | 2026-10-03 | examples #19/#20 UR10 and TIAGo audits, examples #35 |
| **C1** frames/data audit | ✅ **Cleared** | 2026-10-03 | examples #24/#25 TIAGo and TALOS audits; its follow-ups #97–#99 were moved to C4 and closed there |
| **C2** calibration truth/holdout | ✅ **Cleared** | 2026-10-05 | accepted on core `a991bf3` + examples `c791ecd`; deferred items moved to #119/#120 (C4) |
| **C3** geometric export | ✅ **Cleared** | 2026-10-06 | accepted on core `efd9f69` + examples `2c75f50` |
| **W3** data/result contracts | ✅ **Cleared** | 2026-10-06 | core #126 (ADR, #54), #128/#130 (contract, #55), #132 (#131), #127 (#125); examples #84 (#17); accepted on core `4ec06d4` + examples `9a9e6d7` |
| **D3** UR10 truth fixture | ✅ **Cleared** | 2026-10-07 | examples #21 by examples #89/#91 (fixture, frozen protocol v1, UR10 example moved onto it); #142 by #144; #143 by #145 + examples #92 (both added 2026-10-07); accepted on core `2260786` + examples `b23b836` (core 846 passed; examples `validate.py` 16/16, pytest 255 passed) |
| **D5** convergence research | ✅ **Cleared** | 2026-10-10 | #22 by PR #31 (revise); #30 by PR #154 (no-go: 8/24 gated fits exhaust 2000 evaluations). The method change #155 moved to LC1 as its go gate |
| **D6** inertial export | ✅ **Cleared** | 2026-10-06 | #60 by PR #138; accepted on core `0e6a78c` + examples `a3381bc` (core 817 passed; examples `validate.py` 16/16, pytest 237 passed); merged-body export left to D7 (#61) |
| **S1** reporting contract | ✅ **Cleared** | 2026-10-06 | core #63 (PR #134), #70, #100, #103 (PR #135); examples #30 (examples PR #85), #36 |
| **C4** calibration reference | ✅ **Cleared** | 2026-10-06 | examples #29 by examples #88 (`reference_run.py`); #119 by #141 (core support; TIAGo protocol keeps one marker); #120 by #140 + examples #87 (`map` replaces the coefficient); #97–#99 by #127, #137, #139 + examples #86; accepted on core `c80b5fc` + examples `88e2fc2`. Held-out marker RMSE 3.8–4.2 mm; export parity ≤ 2.1e-12 m |
| S2 uncertainty (M2) | Partly done; planned for 1.9.0 | — | Core #107, calibration standard errors, fixed in 0.6.0. Open: core #64, examples #31 |
| **U1** onboarding | ✅ **Cleared** | 2026-10-11 | core #66 (guideline); examples #33 by examples PR #123: worked briefs for the UR10 truth and TIAGo identification references, TIAGo mocap calibration and a TX40 no-validation-data case, rerun against the accepted D7/C4 evidence on core `779e830` + examples `b167298` (examples `validate.py` 18/18) |
| **D4** physical comparison | ✅ **Cleared** | 2026-10-09 | #59 by PR #153 (2026-10-08); examples #12 by examples PR #13; examples #22 by examples PRs #94 and #95 |
| **D7** dynamic reference | ✅ **Cleared** | 2026-10-10 | #61 by PRs #165, #172; #116 by #169 + examples #117; examples #69, #68 by examples #118, #23 by examples #119 (`identification_reference.py`). Accepted on core `658fe99` + examples `663d642` (examples `validate.py` 18/18). UR10 truth and TIAGo select `physical_fit`; export parity ≤ 6.1e-10. Follow-ups #163 and #164 fixed by PR #174 (`projected` stays non-selectable) |
| **C5** calibration studies (M2) | ✅ **Cleared** | 2026-10-26 | Phases 0–3 done: studies examples #96–#101, #71, #70 and data #104–#114 (last, #112 by examples PR #171, 2026-10-25). Suspension (#70) has no run record (requirement 6), accepted as a disclosed limit. TALOS motion capture examples #172 (on data #114) done 2026-10-26 by examples PR #173. Closing review accepted on #167 the same day. Follow-ups core #204, #205, #215 and #217 were released in 1.1.0 |
| LC1 log-Cholesky production | ✅ **Cleared** (optional) | 2026-11-13 | Go gate #155 recorded go (closed 2026-11-05); #23, #24, #25 and the follow-up fix #234 are closed and on `devel`; examples #11 is closed. Released as 1.2.0 on 2026-11-13 (#240, examples tag `v1.2.0`). Tracker #20 closed 2026-11-13 |
| S3 experiment design (M2) | Blocked on S2; planned for 1.9.0 | — | Core #90 (`Detmax`) fixed in 1.1.0. Open: core #65, examples #32 |
| S4 composition (M2) | Unblocked; planned for 1.8.0 | — | W3 and the M1 references are accepted. Open: core #67. Contracts are designed with Q4.2 in 1.7.0 |
| B1 backend parity (M3) | Unblocked; planned for 2.0.0 | — | Open: core #68, examples #34. The MuJoCo bugs [#312](https://github.com/thanhndv212/figaroh-plus/issues/312) and [#313](https://github.com/thanhndv212/figaroh-plus/issues/313) were fixed in 1.5.0, outside this package |
| **Q1** correctness | ✅ **Released** in 1.2.1 (Q1.1) and 1.3.0 | 2026-12-13 | [#245](https://github.com/thanhndv212/figaroh-plus/issues/245), [#247](https://github.com/thanhndv212/figaroh-plus/issues/247), [#249](https://github.com/thanhndv212/figaroh-plus/issues/249), [#253](https://github.com/thanhndv212/figaroh-plus/issues/253) closed |
| **Q2** fail loudly | ✅ **Released** in 1.3.0 | 2026-12-13 | [#262](https://github.com/thanhndv212/figaroh-plus/issues/262), [#264](https://github.com/thanhndv212/figaroh-plus/issues/264), [#269](https://github.com/thanhndv212/figaroh-plus/issues/269) closed; [#266](https://github.com/thanhndv212/figaroh-plus/issues/266) and [#267](https://github.com/thanhndv212/figaroh-plus/issues/267) closed 2026-12-26 with [examples #193](https://github.com/thanhndv212/figaroh-examples/issues/193) and [examples #194](https://github.com/thanhndv212/figaroh-examples/issues/194). [#237](https://github.com/thanhndv212/figaroh-plus/issues/237) (Q2.6) stays open until [examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182), a study without a version |
| **Q3** tooling | ✅ **Released** in 1.3.0 | 2026-12-13 | [#254](https://github.com/thanhndv212/figaroh-plus/issues/254), [#258](https://github.com/thanhndv212/figaroh-plus/issues/258), [#259](https://github.com/thanhndv212/figaroh-plus/issues/259), [#274](https://github.com/thanhndv212/figaroh-plus/issues/274) closed |
| Q4 structure/performance ([tracker #340](https://github.com/thanhndv212/figaroh-plus/issues/340)) | Unblocked; Q4.1–Q4.2 in 1.7.0 with F5, Q4.3–Q4.4 in 1.9.0 | — | No issues opened yet. The ADR for Q4.2 is accepted |
| Q5 removals ([tracker #341](https://github.com/thanhndv212/figaroh-plus/issues/341)) | Blocked on Q4; planned for 2.0.0 | — | Its deprecation warnings have been out since 1.3.0 |
| **F1** integration API crash | ✅ **Released** in 1.3.2 ([tracker #307](https://github.com/thanhndv212/figaroh-plus/issues/307)) | 2026-12-25 | [#300](https://github.com/thanhndv212/figaroh-plus/issues/300) by [PR #306](https://github.com/thanhndv212/figaroh-plus/pull/306) |
| **F2** calibration from real measurements | ✅ **Released** in 1.4.0 ([tracker #317](https://github.com/thanhndv212/figaroh-plus/issues/317)) | 2026-12-26 | #293–#297 by PRs #309, #311, #314, #315 and #316 |
| **F3** UR kinematics export | ✅ **Released** in 1.5.0 ([tracker #329](https://github.com/thanhndv212/figaroh-plus/issues/329)) | 2026-12-26 | [#298](https://github.com/thanhndv212/figaroh-plus/issues/298) by [PR #325](https://github.com/thanhndv212/figaroh-plus/pull/325), [examples #211](https://github.com/thanhndv212/figaroh-examples/issues/211) |
| **F4** closed loops ([tracker #337](https://github.com/thanhndv212/figaroh-plus/issues/337)) | ✅ **Released** in 1.6.0 ([tracker #355](https://github.com/thanhndv212/figaroh-plus/issues/355)) | 2026-12-29 | [#299](https://github.com/thanhndv212/figaroh-plus/issues/299): design ([PR #333](https://github.com/thanhndv212/figaroh-plus/pull/333)), prototype and go decision ([PR #334](https://github.com/thanhndv212/figaroh-plus/pull/334)), production steps 1 ([PR #335](https://github.com/thanhndv212/figaroh-plus/pull/335)), 2 ([PR #336](https://github.com/thanhndv212/figaroh-plus/pull/336)), 3 ([PR #347](https://github.com/thanhndv212/figaroh-plus/pull/347)) and 4 ([PR #350](https://github.com/thanhndv212/figaroh-plus/pull/350)), merged 2026-12-28 and 2026-12-29. The tracker stays open for the evidence review |
| F5 script API and result file ([tracker #338](https://github.com/thanhndv212/figaroh-plus/issues/338)) | In progress for 1.7.0 | — | [#302](https://github.com/thanhndv212/figaroh-plus/issues/302), with its examples in [examples #217](https://github.com/thanhndv212/figaroh-examples/issues/217), then [#301](https://github.com/thanhndv212/figaroh-plus/issues/301). Bug [#361](https://github.com/thanhndv212/figaroh-plus/issues/361) (evaluation limit depends on the SciPy version) goes in the same release |
| F6 load identification ([tracker #339](https://github.com/thanhndv212/figaroh-plus/issues/339)) | Unblocked; planned for 1.8.0 | — | [#303](https://github.com/thanhndv212/figaroh-plus/issues/303), [#304](https://github.com/thanhndv212/figaroh-plus/issues/304) |
| D8 identification studies (research, [tracker #345](https://github.com/thanhndv212/figaroh-plus/issues/345)) | Open, no version | — | Core #157–#161, examples #115 |

**Gate summary:** M0's delivery roster (W1, W2, W4) and M1.1 (D1, D2, C1)
are cleared. **The calibration workstream is complete through M1.4** (C2, C3,
C4). **The dynamic workstream is complete through M1.4** (D3, D4, D6, D7),
released in 0.7.0. U1 cleared on 2026-10-11.

**M1 accepted (2026-10-12; review tracker [#181](https://github.com/thanhndv212/figaroh-plus/issues/181)).** Evidence pair:
core `779e830` + examples `b167298`. The maintainer ratified the closure
records (R-1: W1, W2, W4, D1, D2, C1, D4, S1, D7) and accepted the #97
duplicate closure as completed via #125/#127 (C-1). Scope accepted: S-1 real-data
references at execution scope (held-out error reported, not gated); S-2 TIAGo
effort scale and arm_1 constant still open (examples #126); S-3 lumped TIAGo
export; S-4 PAL not run on hardware; S-5 TALOS contact as a regression consumer.
G-1 (a failed calibration fit could be exported) is fixed before the release
candidate: core #182 by PR #187 (`9dba6da` on `devel`) and examples #124 by PR
#127 (`20b6377` on `main`).

**M0 gate review accepted (2026-10-12, #181 §9).** Clauses: existing core gates
retained (blocking `Lint`, Core CI and Documentation green); examples assets and
dependencies reproducible (W1); numerical regressions explained (W2); review and
merge rules applied (W4); exact tested pairs cited as core `fe7dc51` + examples
`b8d9c75` (hosted runs 37134266859 / 37136143367) and core tag `v0.5.0`
(`02f705a`). The pair is not clean for the M0 cycle: examples has no `v0.5.0`
tag, because pairing started at 0.6.0.

Housekeeping (2026-10-12): empty milestones (core C4 and U1, examples U1 and the
W1, D2, C1 and W4 ones) are closed and the stale D1 counter was refreshed (#183, H-2). The
stale `status:blocked` labels on core #61 and tracker #42, and on examples #23,
were resolved when D7 cleared.

### Path forward

Status as of 2026-12-29. The trackers and the
[release plan](../source/further_reading/roadmap.md) stay authoritative.

| Order | Release | Work | State | Next action |
| --- | --- | --- | --- | --- |
| 1 | 1.7.0 | F5 ([#302](https://github.com/thanhndv212/figaroh-plus/issues/302), then [#301](https://github.com/thanhndv212/figaroh-plus/issues/301)) with Q4.1 and Q4.2 | In progress; ADR accepted 2026-12-30 | #302, then #301, following the [ADR for the result file, typed results and script API](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/result-file-and-script-api.md) |
| 2 | 1.8.0 | F6 ([#303](https://github.com/thanhndv212/figaroh-plus/issues/303), [#304](https://github.com/thanhndv212/figaroh-plus/issues/304)) with S4 (core #67) | Unblocked | Shared single-body regressor; pairing check |
| 3 | 1.9.0 | S2 (core #64, examples #31), then S3 (core #65, examples #32); Q4.3, Q4.4 | S2 unblocked, S3 waits on S2 | S2 benchmark on both reference workflows |
| 4 | 2.0.0 | Q5 and B1 (core #68, examples #34) | Q5 waits on Q4 | Backend capability audit |

**Without a version.** D8 (core #157–#161, examples #115); [examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182), a plausible
TIAGo physical fit, which closes core #237; [examples #126](https://github.com/thanhndv212/figaroh-examples/issues/126), the TIAGo effort scale;
[examples #179](https://github.com/thanhndv212/figaroh-examples/issues/179), the TIAGo Pro Detmax selection; [examples #207](https://github.com/thanhndv212/figaroh-examples/issues/207), verification of the TALOS
single-chain exports.

**Completed: critical path to M1 and 1.0.0.** Kept as a record. M1 was accepted
and 1.0.0 released on 2026-10-12.

| Step | Issue | State | What it needs |
| --- | --- | --- | --- |
| 1 | examples #69 — ship the `calibration_slow` and `calibration_weight` runs, default `validation_data_file`, payload scale check | **done** (PR #103) | The original 2021-07 bags and the exporter that reproduces the shipped run byte for byte. Do this first: #68's acceptance bar is held-out RMSE on `calibration_slow` no worse than 1.21 |
| 2 | examples #68 — velocity filter model, torso/wrist/arm_1 effort handling, Hey5 URDF, constants in config | **done** (examples PR #118) | The same bags. Seven checklist items, each ships its derived data and analysis in the repository |
| 3 | core #116 — deterministic base-parameter selection | **done** (PR #169) | Independent of 1–2; can run in parallel. Lets the golden tests drop the basis-dependent masks added in PR #165 |
| 4 | examples #23 — headless reference command (UR10 truth protocol with `physical_fit` and export; TIAGo rejected-stage and `arm_7` merged-body cases) | **done** (examples PR #119) | Needs #61's library side (merged). Acceptance is V3: full `validate.py` |
| 5 | core #61 — close with the V2 run linked | **done** (PRs #165, #172) | Library side done in PR #165; its acceptance criteria are met, its validation level (V2) waits on step 4 |
| 6 | D7 tracker #42 — closing review | **done** (2026-10-10) | Closes last, after steps 1–5 and the maintainer accepts the integration evidence |
| 7 | U1 acceptance (examples #33) | **done** (examples PR #123) | Worked briefs checked against the accepted evidence |
| 8 | M1 acceptance review ([#181](https://github.com/thanhndv212/figaroh-plus/issues/181)) | **done** (2026-10-12) | Accepted on core `779e830` + examples `b167298` |
| 9 | Calibration export refusal (G-1): core #182, examples #124 | **done** (PR #187, examples PR #127) | A failed fit is no longer exported silently |
| 10 | Public API and stability: core #184 | **done** (2026-10-12) | The 1.0 public API is declared |
| 11 | Deprecation removals: core #185 + examples #125 | **done** (2026-10-12) | Deprecated features batched into 1.0 are removed |
| 12 | RC procedure: core #186 | **done** (2026-10-12) | Procedure added; the maintainer waived the release candidate for 1.0.0 (#192) |

**Found along the way (unscheduled, `delivery` label, no package).** These did not
block D7. Both were fixed by PR #174 (merged 2026-10-11) and released in 0.7.0.

| Issue | Defect | Fix |
| --- | --- | --- |
| core #163 | The physical-consistency projection projected the nominal model, not the fit | ✅ Projects the reconstruction; without `reconstruction` it is `skipped` and the `physical` stage is `not_run`. `projected` stays non-selectable |
| core #164 | The SDP reconstruction and LMI projection passed `max_seconds` to picos, which only knows `timelimit` | ✅ Passed as `timelimit` in both |

**Identification study expansion (package D8, research, `status:planned`, outside
baseline M1).** D8 groups core #157–#161 and examples #115 under milestone D8
(tracker core #345).
Each extends the D4 physical comparison and none changes the baseline:

| Issue | Study |
| --- | --- |
| core #157 | Geometric (log-det) regularization for the physical direct fit |
| core #158 | Geometry-derived physical constraints (mass, CoM, bounding ellipsoid) |
| core #159 | Manifold-optimization alternative to log-Cholesky |
| core #160 | Noise-bias estimators (IDIM-IV, DIDIM, TLS) in the physical comparison |
| core #161 | Bayesian physically consistent identification |
| examples #115 | TX40: trace the identification CSVs to the original recording and ship the author's 2021 reference identification (data for #160 and the D4 comparison) |

**Calibration study expansion (package C5, tracker core #167, accepted 2026-10-26).** The
[calibration studies plan](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/plans/calibration-studies-plan.md) (proposed 2026-10-09)
brought every calibration study to the TIAGo motion-capture standard, starting
with Phase 0 because every study uses its tools:

| Phase | Issue | Study |
| --- | --- | --- |
| 0 | examples #96 ✓ | Shared simulation and held-out harness (confirms the identifiable-set fixes #99 and #113 hold) |
| 1 | examples #97 ✓ | TIAGo Pro motion capture |
| 1 | examples #98 ✓ | TALOS table contact |
| 1 | examples #99 ✓ | UR10 hand-eye (k-fold within one session) |
| 2 | examples #100 ✓ | TIAGo motion capture across hardware (audit first) |
| 2 | examples #101 ✓ | TIAGo head camera, chessboard on hand (audit first) |
| 2 | examples #172 ✓ | TALOS motion capture (data #114 ✓) |
| 3 | examples #71 ✓, #70 ✓ | TIAGo backlash surface and suspension base |

C5 is separate from M1: no study depends on D7, and the TIAGo motion-capture
reference numbers are its regression check. Outcomes, disclosed limits and later
work are in the studies plan.

## Work-package milestones and PR boundaries

### Work-package milestone rules

Each work package is a **delivery milestone** beneath a roadmap outcome M0–M3.
M1.1–M1.4 are acceptance gates, not additional issue containers. Package IDs are
stable package identifiers, distinct from GitHub issue numbers. GitHub
milestones use these IDs; existing issues are reused and missing tasks have
explicit owning packages. The package table below defines their roadmap mapping.

A package can be marked **Cleared** only when:

1. Its reviewed issue roster is complete, including linked core and examples
   issues. Assign each issue one owning package; link dependencies elsewhere.
2. **Every included issue is resolved with its acceptance criteria met**, its
   required PRs reviewed/merged, and evidence linked. Closing an issue as a
   duplicate, deferred or “not planned” does not satisfy that obligation.
3. Package-level integration/acceptance evidence also passes on the declared
   revision pair. All issue closures alone are insufficient if the combined
   workflow still fails its gate.
4. A maintainer reviews the closure record and confirms the accepted outcome.

Before Ready, record owner, roadmap gate, issue roster, dependencies, acceptance
criteria and evidence location. At closure, retain issue/PR links, tested
revisions, commands, report and any limitations. Status is Draft → Ready → In
progress → In review → Cleared; blocked work retains its unmet dependencies.
An empty draft roster cannot be treated as a completed milestone.

Deferral requires an explicit reviewed scope change: preserve the original
issue and reason, move it to a named future package, and update the roadmap
mapping if its exit criteria change. Do not silently remove unresolved issues
to clear a package. Cross-repository milestones need one canonical roster
(parent issue/project record) linking both repositories, since their individual
GitHub milestone views do not provide a combined closure record.

D5 is a separate research milestone, cleared on 2026-10-10 with #22 (revise) and
#30 (no-go); it was never required for the supported baseline M1 scope. The
method-change revision #155 moved to LC1 as its go gate, recorded go, and LC1
was released in 1.2.0. Promoting the nonlinear path added #155 and #23–#25 to
that path's reviewed roster; none were silently treated as completed by D7.
Basic acquisition/design guidance is part of U1; S3 is the later algorithmic
improvement milestone.

| ID / canonical tracker | Roadmap outcome / gate | Outcome / justification | Repository and dependencies | Acceptance evidence |
| --- | --- | --- | --- | --- |
| [W1](https://github.com/thanhndv212/figaroh-plus/issues/33) | M0; enables M1.1 | Reproducible examples environment and fixtures | Examples; existing PR #13 plus focused asset follow-up | Clean checkout resolves required geometry; pinned sources/licenses; explicit dependency failures; no reliance on a developer ROS search path |
| [W2](https://github.com/thanhndv212/figaroh-plus/issues/34) | M0; enables calibration M1.1 | Explain TALOS Linux/3.7 regression | Examples #14, core companion only if cause is generic | Capture solver status, seeds, native versions and both chains; reproduce before/after; retain current improvement gate until independently justified |
| [W3](https://github.com/thanhndv212/figaroh-plus/issues/35) | M1 shared contract; M2 prerequisite | Working data/result contracts | Proposed core ADR after inventory of both workflows | Joint/order/frame/unit/timestamp provenance, observed vs reconstructed effort, masks, split IDs and optional fields; documented adapters preserve old users |
| [D1](https://github.com/thanhndv212/figaroh-plus/issues/36) | M1.1 dynamic | Correct every tangent acceleration coordinate | Core #32 | Analytic final-joint regression, constant/variable dt, invalid timestamps and documented `nq != nv` policy; affected examples rechecked |
| [D2](https://github.com/thanhndv212/figaroh-plus/issues/37) | M1.1 dynamic | Audit robot signal processing | Separate examples issues for UR10 and TIAGo | Recorded vs inferred timestamps; explicit filter rates/cutoffs/order; torque/current units/signs; trim/decimation index provenance; immutable raw files |
| [D3](https://github.com/thanhndv212/figaroh-plus/issues/38) | M1.2 dynamic | Fresh UR10 truth fixture and benchmark protocol | Examples; D1/D2 | Save verified true inertias, analytic q/dq/ddq, independent train/validation trajectories and noise seeds; no ground-truth parameter claims from old CSVs |
| [D4](https://github.com/thanhndv212/figaroh-plus/issues/39) | M1.2 dynamic | Fair physical-estimation comparator | Private core spike + linked examples experiment; D3 | Base OLS, exact reconstruction, direct LMI-constrained effort fit, per-link projection and log-Cholesky; common inputs; comparable objectives and extras policy; separate failures |
| [D5](https://github.com/thanhndv212/figaroh-plus/issues/40) | M1.2 optional nonlinear research | Convergence/scaling revision | Core #22 (revise), #30 (no-go); cleared 2026-10-10, #155 moved to LC1 and recorded go | Objective/gradient histories, scaling/bounds/prior ablations, multiple starts and justified budget; preserve earlier protocol; the #30 go gates, carried unchanged into #155, govern go |
| [D6](https://github.com/thanhndv212/figaroh-plus/issues/41) | M1.3 dynamic | Complete inertial export | Core; prior mapping review and known-parameter fixture | Mass/first moments/CoM, origin vs CoM tensor and inertial rotation handled; export/reload matches intended RNEA and physical verdict; unsupported targets fail explicitly |
| [D7](https://github.com/thanhndv212/figaroh-plus/issues/42) | M1.4 dynamic | Accepted dynamic reference workflow | Core integration + examples; D4/D6/S1; D5 only for optional nonlinear path | Explicit selected stage, fit and genuine validation splits, per-joint units, physical/solver verdict, exported model and archive; successful supported baseline can ship without nonlinear go |
| [C1](https://github.com/thanhndv212/figaroh-plus/issues/43) | M1.1 calibration | Audit geometric data/frames and reproduction | Examples with focused core fixes; W1/W2 | Named observation frames, translation/rotation units, timestamps, measurement source and split policy; TIAGo and TALOS current behavior captured |
| [C2](https://github.com/thanhndv212/figaroh-plus/issues/44) | M1.2 calibration | Calibration synthetic truth + real held-out reference | Examples; C1 | Known synthetic corrections recovered in identifiable coordinates; held-out pose/contact errors on unused postures; diagnose gauge, priors and solver failures |
| [C3](https://github.com/thanhndv212/figaroh-plus/issues/45) | M1.3 calibration | Validate redistribution and geometric export | Existing core QR/export helpers + examples; C2 | Calibrated-model FK matches exported/reloaded model; parameter/frame semantics retained; PAL runtime YAML checked where relevant; metrology frames are not silently embedded |
| [C4](https://github.com/thanhndv212/figaroh-plus/issues/46) | M1.4 calibration | One accepted calibration reference workflow | Examples TIAGo mocap selected; C2/C3/S1 | One command, training/held-out report, identifiable vs redistributed corrections, export and archive; contact-only evidence labeled separately from full pose metrology |
| [S1](https://github.com/thanhndv212/figaroh-plus/issues/47) | M1.4 shared reporting prerequisite | Minimum reporting contract | Existing core report/archive modules; W3; enables D7/C4 | Separate solver/data/fit/physical/export verdicts, explicit failed/fallback stages, paired revisions/hashes, old result compatibility |
| [S2](https://github.com/thanhndv212/figaroh-plus/issues/48) | M2 follow-up diagnostics | Sensitivity and uncertainty | Core diagnostics + examples; stable D7/C4 | Noise/initialization trials, singular spectrum and parameter correlations; observable combinations reported; no unjustified full-parameter certainty |
| [S3](https://github.com/thanhndv212/figaroh-plus/issues/49) | M2 follow-up experiment design | Improved experiment design | Existing `optimal/` + examples; S2 | Compare excitation/posture selection with a frozen baseline under declared constraints; improve independent validation evidence rather than only matrix condition |
| [W4](https://github.com/thanhndv212/figaroh-plus/issues/50) | M0 | Engineering process and regression coverage | Both repositories; existing validation/contribution rules | Reviewed workflow changes, focused legacy lint/mock coverage issues, reproducible checks; claimed CI automation verified on hosted runs |
| [U1](https://github.com/thanhndv212/figaroh-plus/issues/51) | M1.4 shared onboarding | General robot/dataset guide and worked briefs | Core docs + examples; draft now, acceptance uses D7/C4 | Fresh dynamic and TIAGo mocap walkthroughs plus missing-data case; supported commands, methods and limitations verified |
| [S4](https://github.com/thanhndv212/figaroh-plus/issues/52) | M2 composition | Selective reusable regressor/residual composition | Core + two examples consumers; W3 and accepted M1 references | Narrow ADR, two consumers, legacy numerical parity and additive compatibility; no broad refactor prerequisite |
| [B1](https://github.com/thanhndv212/figaroh-plus/issues/53) | M3 | Backend capability/parity review | Core `backends/`/`integration/`; accepted reference workflow | Actual backend selection or explicit rejection, supported operations matrix, same model/state comparisons and export/validation parity |

Potential new work must not duplicate #20/#22–#25/#30/#32 or examples
#11/#12/#14. If one package contains independent defects, split them into
individual issues/PRs rather than closing a broad issue with partial evidence.

## Code-quality and reliability packages (Q1–Q5)

**Status (2026-12-29): Q1, Q2 and Q3 are released** (1.2.1 and 1.3.0,
[tracker #279](https://github.com/thanhndv212/figaroh-plus/issues/279)); only Q2.6 has open work, [#237](https://github.com/thanhndv212/figaroh-plus/issues/237). Q4 and Q5 are
planned. Scope, pairing and release order were decided by the maintainer on
2026-11-12 (see [decisions](#maintainer-decisions-2026-11-12)). Q4 and Q5
have trackers ([#340](https://github.com/thanhndv212/figaroh-plus/issues/340), [#341](https://github.com/thanhndv212/figaroh-plus/issues/341)); Q1–Q3 shipped under release
trackers only. Nothing in this section authorizes a merge. The packages come from a codebase review of `devel` at `21994ed` (local baseline
in `figaroh-dev`, Python 3.12: 1155 passed, 6 skipped, 1 environmental failure in
`test_meshes_exist`). That count is dated evidence, not a claim about hosted CI.

### Evidence

*Historical: findings of 2026-11-12, addressed by Q1 (first five rows), Q2 and Q3.*

| Finding | Evidence | Consequence |
| --- | --- | --- |
| `solve(decimate=False)` fails when the active joints are a subset of the model | Reproduced: 6-joint fixture, 4 active joints, `matmul` size mismatch (1600 vs 2400) | Only the decimated path selects active-joint rows |
| `compute_reference_torque` takes the first `n_active * N` rows | Reproduced: correct for a prefix active set, wrong joints otherwise | Silent wrong reference torque for non-prefix active sets |
| `solve_with_custom_solver` skips the sample mask, the `fit` stage record and the run-state reset | Reproduced: 2400 rows against 2100 in `solve` with 50 masked samples | Results differ from `solve` and stale state can reach later stages |
| `LinearSolver(method="robust")` raises `UnboundLocalError` on an exact fit; `bounds` and `regularization` are ignored by some methods; a failed constrained solve returns a result | Reproduced | The caller cannot tell that the requested estimator was not used |
| Wrench-mode friction, actuator-inertia and offset columns use row `j * 6 + sample` | Read in `tools/regressor.py`, **not run** | Needs a wrench-mode reproducer before the fix |
| Fallbacks that hide failures (dropped CAD constraints, correlation reported as 1.0, validation falling back to identification data, a save path that returns nothing) | Read | A failed step can look like a result |
| `print`, `plt.show` and a handler on a global logger in library code; unseeded global `np.random` | Read; conflicts with the logging rule in AGENTS | Not reproducible or embeddable as shipped |
| `cyipopt` and `cvxopt` used but undeclared; `mypy`, `isort`, `pytest-cov` listed but not configured or run; stale `MANIFEST.in` | Read | Tooling claims exceed what CI checks |

The five defects in the first five rows are present in the `v1.1.0` sources and
fixed in 1.2.1 (rows 1 and 2) and 1.3.0 (rows 3 to 5).

### Core/examples pairing rule

Maintainer instruction, 2026-11-12: **a core development or fix is paired with
work in `figaroh-examples` whenever an example is affected.** If no example is
affected, no paired item is needed. This applies to all packages from this
date, not only Q1–Q5.

1. Before a core issue becomes Ready, check `figaroh-examples` for scripts,
   configs, expected outputs, docs and tests that use the behaviour being
   changed, and record the result on the issue: the paired examples issue, or
   "no example affected" with what was searched.
2. When an example is affected, the core PR merges first; the examples PR
   follows and records the core commit it was validated against.
3. Both issues record the tested core/examples commit pair and the
   `validate.py` result. The core issue closes only when its paired item is
   merged.
4. An unpaired core change is still covered by the release evidence, which
   runs examples `validate.py` on the release pair.

### Packages and rosters

Each row is one core issue, with an examples issue where the pairing column names
a change. IDs such as Q1.2 are plan references, not issue numbers. The last
column gives the release and, once opened, the issues (✓ = closed). Q4 and Q5
items are still candidates.

| Item | Core work | Paired `figaroh-examples` work | Release and issues |
| --- | --- | --- | --- |
| **Q1 — Correctness fixes** (M0) | | | |
| Q1.1 | One helper returns the row slices of the active joints; used by the undecimated path, the decimated path and `compute_reference_torque`. Regression test with a non-prefix active set | Subset-joint run with `decimate=False` on the UR10 truth fixture (`examples/ur10/identification_truth.py` already uses `decimate=False`); full-joint reference numbers unchanged | 1.2.1 (hotfix): ✓ #245, ex#184 |
| Q1.2 | `solve_with_custom_solver` shares the preparation, masking, stage record and state reset of `solve` | None: no example calls it | 1.3.0: ✓ #253 |
| Q1.3 | `LinearSolver`: fix the robust exact-fit crash, reject options a method does not support, raise on a failed constrained solve, drop dense diagonal weight matrices | None: no example uses `LinearSolver` directly | 1.3.0: ✓ #247 |
| Q1.4 | Reproduce, then fix, wrench-mode row indexing with a test that includes friction columns and more than six samples | TALOS and TIAGo configs set `include_external_forces: true`; audit which mode they actually run, then add a wrench-mode check or correct the configs | 1.3.0: ✓ #249, ex#185 |
| **Q2 — Fail loudly** (M0) | | | |
| Q2.1 | Remove the silent fallbacks listed above; uncomputable metrics are NaN | rerun both reference workflows; fix any example that relied on a fallback and update its expected outputs | 1.3.0: ✓ #264 |
| Q2.2 | `assert` used as validation becomes explicit exceptions; base exception renamed `FigarohError` with `FigarohExampleError` kept as a deprecated alias | `examples/__init__.py` and `tests/test_error_handling.py` use the old name | 1.3.0: ✓ #262, ex#190 |
| Q2.3 | Library output goes through `figaroh.*` loggers; no handler on a global logger; `solve()` printing and plotting by default is deprecated with a warning | about 20 example files pass `plotting=` and the calibration scripts rely on the printed report; call reports explicitly | 1.3.0: ✓ #267, ex#194 |
| Q2.4 | Random data, waypoint and initial-guess generators accept a seed or `Generator` | example scripts that generate data or trajectories pass a recorded seed | 1.3.0: ✓ #266, ex#193 |
| Q2.5 | Deprecation warnings for everything Q5 removes. Scope (decision 5): `DeprecationWarning` on the `_physical_comparator` module and `run_option_a_reconstruction`; a changelog note for optional dependencies moving to extras | None: no example uses either shim (checked on examples `894107c`) | 1.3.0: ✓ #269 |
| Q2.6 | Expose `physical_fit.mass_ratio_bounds` in the identification config and report per-link mass plausibility against the URDF masses ([#237](https://github.com/thanhndv212/figaroh-plus/issues/237), found in LC1 validation) | TIAGo sets bounds and refits on recorded data ([examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182)) | 1.3.0: core part released; open: #237, ex#182 |
| **Q3 — Tooling** (M0) | | | |
| Q3.1 | Packaging metadata: declare or make optional the solver dependencies, remove `MANIFEST.in` and empty tables, single-source the version | align `environment.yml` and `requirements.txt`; clean-install check | 1.3.0: ✓ #258, ex#186 |
| Q3.2 | pytest `pythonpath` and shared fixtures instead of `sys.path` edits, coverage reported in CI, type checking on new modules, refreshed hook revisions | same hook revisions and coverage report in examples CI | 1.3.0: ✓ #259, ex#188 |
| Q3.3 | Correct documentation drift (Python floor in AGENTS, development-status classifier) | Matching statements in examples AGENTS/CONTRIBUTING, if present | 1.3.0: ✓ #254 |
| Q3.4 | Changelog fragments in `changelog.d/` built by `towncrier` at release; branches synced by rebase only on conflict or CI need, so `devel` carries one merge per PR | none: examples does not read the core changelog or branch procedure | 1.3.0: ✓ #274 |
| **Q4 — Structure and performance** (M0, overlaps M2) | | | |
| Q4.1 | Remove unreferenced private code; move example-only validators, decorators and logging setup out of `utils/error_handling.py` | examples receives those helpers (11 files import the module) | 1.7.0 |
| Q4.2 | Typed result and configuration objects, old dictionary keys kept as a deprecated view. Needs an ADR and is designed with S4, not separately | one identification and one calibration reference migrate as the two consumers | 1.7.0 |
| Q4.3 | Move reporting, plotting and the physical-consistency step out of `BaseIdentification` and `BaseCalibration` with numerical parity | robot subclasses in `examples/<robot>/utils/` keep working; reference numbers unchanged | 1.9.0 |
| Q4.4 | Vectorized decimation, regressor built for active joints only, no explicit normal-equation inverse | None expected: results must be identical | 1.9.0 |
| **Q5 — Breaking removals** | | | |
| Q5.1 | Remove the 1.0 shims, the Q2.5 shims and the exception alias; `solve()` neither prints nor plots by default; optional dependencies move to extras | migration PR and the `figaroh>=2.0,<2.1` pin | 2.0.0 |

### Order and gates

The log-Cholesky work (LC1) is released first, as 1.2.0, before any Q package.
Q1.1 follows as a hotfix from `main` (1.2.1) and is merged back into `devel`.
The other Q1 items are independent of each other except that Q1.2 rebases on
Q1.1 (same file). Q3 can run alongside Q1 and Q2. Q4 starts only after Q1 and Q2 have
merged, because it moves the code they change and relies on their regression
tests; Q3.2's coverage report shows which code is safe to move. Q5 needs one
released minor in which Q2.5's warnings were visible.

Q1–Q3 are validated at V2 (affected examples) and Q4–Q5 at V3 (both reference
workflows and export invariants). Each package clears under the
[package rules](#work-package-milestone-rules) on a declared commit pair.

### Maintainer decisions (2026-11-12)

1. **Pairing.** A paired examples item is required only when an example is
   affected; the rule goes into CONTRIBUTING and AGENTS.
2. **Release order.** The log-Cholesky work (LC1) is released first as 1.2.0.
   Q1.2–Q1.4, Q2 and Q3 follow in 1.3.0, Q4 in 1.4.0 and Q5 in 2.0.0; M2
   packages move to 1.4 and later. *(Q4's place changed on 2026-12-24 and
   2026-12-26; see [F1–F6](#decisions-2026-12-26).)*
3. **Hotfix.** Q1.1 ships as a patch release from `main`. Because 1.2.0 is
   released first, the patch is 1.2.1.
4. **Raising where the code used to fall back** (Q1.3, Q2.1): raise where the
   returned numbers were not what was asked for, warn first elsewhere.

### Maintainer decision (2026-12-12): Q2.5 scope

5. **What 2.0 removes beyond the 1.0 list** ([#269](https://github.com/thanhndv212/figaroh-plus/issues/269#issuecomment-7650067137)).
   The space-separated `self.result` keys are not removed in 2.0. They stay
   the result API until Q4.2's typed results replace them, with the old keys
   kept as a deprecated view. The `_physical_comparator` module and
   `run_option_a_reconstruction` have no example users and are deprecated in
   1.3. The legacy QR/regressor helpers, the `calibration_tools` re-exports
   and `Robot.geom_model` are used by examples and stay; they are revisited
   in Q4.1 and Q4.2. Q2.6 (#237) joins 1.3.0.

## Field-request packages (F1–F6)

**Status (2026-12-29): F1 to F4 are released** (1.3.2, 1.4.0, 1.5.0,
1.6.0); F5 and F6 are planned. `thanhnguyen-io` opened the twelve issues
(#293–#304) on 2026-12-24: one crash and eleven features. The maintainer decided
that the order in which they were posted is the order of need. F4, F5 and
F6 have trackers ([#337](https://github.com/thanhndv212/figaroh-plus/issues/337), [#338](https://github.com/thanhndv212/figaroh-plus/issues/338), [#339](https://github.com/thanhndv212/figaroh-plus/issues/339)); F1–F3 shipped under
release trackers only. Nothing in this section authorizes a merge.

| Order | Package | Issues | Size | Release | Notes |
| --- | --- | --- | --- | --- | --- |
| 1 | **F1 — Integration API crash** (M0) | [#300](https://github.com/thanhndv212/figaroh-plus/issues/300) | S | ✓ 1.3.2, hotfix from `main` | Ahead of its posted place: a bug, and the blocker of #301 |
| 2 | **F2 — Calibration from real measurements** (M2) | [#293](https://github.com/thanhndv212/figaroh-plus/issues/293) compliance with every method (M), [#294](https://github.com/thanhndv212/figaroh-plus/issues/294) payload per posture (M), [#295](https://github.com/thanhndv212/figaroh-plus/issues/295) sessions (L), [#296](https://github.com/thanhndv212/figaroh-plus/issues/296) attitude outliers (S), [#297](https://github.com/thanhndv212/figaroh-plus/issues/297) noise per posture (M–L) | L | ✓ 1.4.0 | Follows the [design record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/calibration-measurement-extensions.md), accepted 2026-12-24 |
| 3 | **F3 — UR kinematics export** (M1.3 follow-up) | [#298](https://github.com/thanhndv212/figaroh-plus/issues/298) | M | ✓ 1.5.0 | Core writer (`tools/ur_kinematics_export.py`), decided 2026-12-26; paired UR10 example ([examples #211](https://github.com/thanhndv212/figaroh-examples/issues/211)) |
| 4 | **F4 — Closed kinematic loops** (M2) | [#299](https://github.com/thanhndv212/figaroh-plus/issues/299) | XL | ✓ 1.6.0 | [Design record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/closed-loop-calibration.md) accepted and production approved following the prototype on 2026-12-27; all four production steps merged ([PR #335](https://github.com/thanhndv212/figaroh-plus/pull/335), [PR #336](https://github.com/thanhndv212/figaroh-plus/pull/336), [PR #347](https://github.com/thanhndv212/figaroh-plus/pull/347), [PR #350](https://github.com/thanhndv212/figaroh-plus/pull/350)) |
| 5 | **F5 — Script API and result file** (M2) | [#302](https://github.com/thanhndv212/figaroh-plus/issues/302), then [#301](https://github.com/thanhndv212/figaroh-plus/issues/301) | L | 1.7.0 | Designed with Q4.2 and S4 ([#52](https://github.com/thanhndv212/figaroh-plus/issues/52)); Q4.1 fits here too |
| 6 | **F6 — Load identification** (M2) | [#303](https://github.com/thanhndv212/figaroh-plus/issues/303) payload, [#304](https://github.com/thanhndv212/figaroh-plus/issues/304) force/torque sensor | L each | 1.8.0 | Share one single-body regressor; possible second consumer for [#67](https://github.com/thanhndv212/figaroh-plus/issues/67) |

Sizes are relative estimates, not dates. Versions were assigned on 2026-12-26
and give the planned order.

### Decisions (2026-12-24)

1. **Order.** Maintainer decision: posting order is priority order.
2. **Departures from it.** #300 goes first, under the roadmap rule that bug
   severity takes precedence. #302 precedes #301, because the API returns the
   result that #302 defines. The rest keep their posted order.
3. **Release plan.** Maintainer decision: 1.4.0 becomes F2. Q4, planned for 1.4.0
   since 2026-11-12, moves behind it: Q4.1 and Q4.2 go with F5, and Q4.3 and
   Q4.4 follow. Q5 (2.0.0) still waits on Q4. F2 mostly changes
   `estimation.py` and `calibration_tools.py`, while Q4.3 moves reporting and
   plotting, so the overlap is limited.
4. **Order inside F2.** #293 before #294: varying the payload is only useful
   once compliance is estimated reliably. #296 depends on nothing and may be
   merged at any point.
5. **Closed loops are research.** F4 starts with a decision record and a
   prototype on a six-leg platform. Production work needs a go decision:
   agreement with the direct leg-length formula, singularities detected, and
   the same result on the oldest and newest supported Pinocchio.

### Decisions (2026-12-26)

These replace the release parts of decisions 3 and 5 above.

1. **Closed loops get a version.** Maintainer decision: F4 is planned for 1.6.0,
   right after F3, which is also its posted place. Its design record and
   prototype start alongside 1.5.0, because nothing blocks them. The go decision
   and its criteria stay. If it is a no-go or late, F5 ships as 1.6.0 and the
   later releases move with it.
2. **Versions for the rest.** 1.5.0 is F3; 1.7.0 is F5 with Q4.1 and Q4.2; 1.8.0
   is F6 with S4; 1.9.0 is S2, S3, Q4.3 and Q4.4; 2.0.0 is Q5 and B1. The
   contracts of S4 are still designed with Q4.2, in 1.7.0.
3. **Backend bugs.** [#312](https://github.com/thanhndv212/figaroh-plus/issues/312)
   and [#313](https://github.com/thanhndv212/figaroh-plus/issues/313) are fixed in 1.5.0, not in
   a patch release: no library workflow or example uses the affected calls.
   [#327](https://github.com/thanhndv212/figaroh-plus/issues/327), trajectory design starting from a posture in
   collision, was found with examples #193 and is also fixed in 1.5.0.
4. **Backends in 2.0.0.** `from_urdf(backend=...)` accepts a name and ignores it.
   Enforcing or rejecting the choice can break callers, so B1 joins the major
   release.
5. **Left over from 1.3.0.** [examples #193](https://github.com/thanhndv212/figaroh-examples/issues/193)
   and [examples #194](https://github.com/thanhndv212/figaroh-examples/issues/194) were small script changes;
   both merged on 2026-12-26, before 2.0.0 turns printing and plotting off by
   default. [examples #182](https://github.com/thanhndv212/figaroh-examples/issues/182) is a study
   and gets no version.

### Pairing check

Searched in `figaroh-examples` `ff617a0`; each issue repeats the check before
it becomes Ready.

| Package | Examples that use the behaviour (at `ff617a0` unless stated) |
| --- | --- |
| F1 | No script or configuration. `skills/figaroh-setup-identification/SKILL.md` describes the CSV layout |
| F2 | TIAGo Pro `diagnostics.py` enables `include_non_geometric` (a `structural` compliance fit) and is the first consumer of #293; every configuration leaves it off. TALOS table contact uses `nuisance_param_names`, `per_sample_attributes` and sessions; UR10 hand-eye uses `noise_rotation`; many configurations set `outlier_threshold`. Default results must not change; rerun these at V2 |
| F3 | The UR10 example is the consumer; [examples #211](https://github.com/thanhndv212/figaroh-examples/issues/211) added it |
| F4 | None (searched again in `a91a6e3`): only gripper `mimic` joints, not on a calibrated chain |
| F5 | Reference runs and their tests read `archive_run` output, including `parameters.csv` |
| F6 | Not examined yet; several TIAGo, TALOS and UR10 files mention wrenches or payloads |

## GitHub delivery register

Milestones and their canonical rosters were created on 2026-10-02; their state
below is that of 2026-12-29. Both LC1 milestones are still open on GitHub although
their issues and tracker are closed. Open each
tracker for its complete issue roster, dependency links and acceptance evidence.
Core trackers combine both repositories; GitHub milestone percentages are local
to a repository and do not supersede the closure review. No due dates or
automatic merging are configured by this setup.

| Package | Core milestone | Examples milestone |
| --- | --- | --- |
| [W1](https://github.com/thanhndv212/figaroh-plus/issues/33) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/1?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/1?closed=1) |
| [W2](https://github.com/thanhndv212/figaroh-plus/issues/34) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/2?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/2?closed=1) |
| [W3](https://github.com/thanhndv212/figaroh-plus/issues/35) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/3?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/3?closed=1) |
| [D1](https://github.com/thanhndv212/figaroh-plus/issues/36) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/4?closed=1) | No examples-owned issues in this roster |
| [D2](https://github.com/thanhndv212/figaroh-plus/issues/37) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/5?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/4?closed=1) |
| [D3](https://github.com/thanhndv212/figaroh-plus/issues/38) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/6?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/5?closed=1) |
| [D4](https://github.com/thanhndv212/figaroh-plus/issues/39) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/7?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/6?closed=1) |
| [D5](https://github.com/thanhndv212/figaroh-plus/issues/40) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/8?closed=1) | No examples-owned issues in this roster |
| [D6](https://github.com/thanhndv212/figaroh-plus/issues/41) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/9?closed=1) | No examples-owned issues in this roster |
| [D7](https://github.com/thanhndv212/figaroh-plus/issues/42) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/10?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/7?closed=1) |
| [C1](https://github.com/thanhndv212/figaroh-plus/issues/43) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/11?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/8?closed=1) |
| [C2](https://github.com/thanhndv212/figaroh-plus/issues/44) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/12?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/9?closed=1) |
| [C3](https://github.com/thanhndv212/figaroh-plus/issues/45) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/13?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/10?closed=1) |
| [C4](https://github.com/thanhndv212/figaroh-plus/issues/46) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/14?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/11?closed=1) |
| [S1](https://github.com/thanhndv212/figaroh-plus/issues/47) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/15?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/12?closed=1) |
| [S2](https://github.com/thanhndv212/figaroh-plus/issues/48) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/16) | [Open milestone](https://github.com/thanhndv212/figaroh-examples/milestone/13) |
| [S3](https://github.com/thanhndv212/figaroh-plus/issues/49) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/17) | [Open milestone](https://github.com/thanhndv212/figaroh-examples/milestone/14) |
| [W4](https://github.com/thanhndv212/figaroh-plus/issues/50) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/18?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/15?closed=1) |
| [U1](https://github.com/thanhndv212/figaroh-plus/issues/51) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/19?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/16?closed=1) |
| [S4](https://github.com/thanhndv212/figaroh-plus/issues/52) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/20) | No examples-owned issues in this roster |
| [B1](https://github.com/thanhndv212/figaroh-plus/issues/53) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/21) | [Open milestone](https://github.com/thanhndv212/figaroh-examples/milestone/17) |
| [C5](https://github.com/thanhndv212/figaroh-plus/issues/167) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/23?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/19?closed=1) |
| [D8](https://github.com/thanhndv212/figaroh-plus/issues/345) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/24) | [Open milestone](https://github.com/thanhndv212/figaroh-examples/milestone/20) |
| [LC1](https://github.com/thanhndv212/figaroh-plus/issues/20) | [Closed milestone](https://github.com/thanhndv212/figaroh-plus/milestone/22?closed=1) | [Closed milestone](https://github.com/thanhndv212/figaroh-examples/milestone/18?closed=1) |
| Q1–Q3 (release trackers only) | Not created; released | Not created; released |
| [Q4](https://github.com/thanhndv212/figaroh-plus/issues/340) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/28) | Created with its first examples issue |
| [Q5](https://github.com/thanhndv212/figaroh-plus/issues/341) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/29) | Created with its first examples issue |
| F1–F3 (release trackers only) | Not created; released | Not created; released |
| [F4](https://github.com/thanhndv212/figaroh-plus/issues/337) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/25) | Created with its first examples issue |
| [F5](https://github.com/thanhndv212/figaroh-plus/issues/338) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/26) | Created with its first examples issue |
| [F6](https://github.com/thanhndv212/figaroh-plus/issues/339) | [Open milestone](https://github.com/thanhndv212/figaroh-plus/milestone/27) | Created with its first examples issue |

**C5** (calibration studies, tracker core #167) and **D8** (identification studies,
tracker core #345, core #157–#161) were added on 2026-10-09 beneath M2 and are outside baseline M1
closure. Their milestones were created on 2026-10-10. Each data transfer is its
own examples issue: C5 examples #104–#114 (sub-issues of their studies), D8
examples #115 (sub-issue of core #160).

**LC1** used core #20 as the canonical conditional-production tracker for core
#23–#25 and examples #11, with research issue #155 (moved from D5 on 2026-10-10)
as its go gate. It cleared on 2026-11-13 with release 1.2.0 and stayed outside
baseline M1 closure.

Current queue (2026-12-29): F5 for 1.7.0, then the order in the
[path forward](#path-forward). Select one issue, validate its focused change,
open its PR, then await review/merge approval.

## Experimental design decisions to review before coding

*Historical for M1: these rules shaped D3–D5 and C2–C4, which have cleared. They still
apply to new comparisons (D8, S2).*

### Dynamic identification

Use two comparison levels. The first holds identical training-estimated extras
fixed to isolate inertial estimation; the second jointly estimates physical
extras where supported. Do not rank a joint solver against a frozen-extra
solver as though only parameterization changed. Define per-joint residual
scaling from training noise/units if whitening is proposed, and first retain
an unweighted compatibility baseline. TIAGo force and torque cannot become
one unlabeled physical RMSE.

Full SDP equality reconstruction preserves an estimated base vector; direct
constrained effort fitting may change it; per-link projection may change both
base fit and effort. Each needs its own objective, success definition and
stage label. Boundary solutions and massless fixed links need explicit policy.
No API is chosen just because one research script already contains a function.

Freeze ranks/tolerances, bounds, noise, initialization, iteration/evaluation
budget, timeout and quality metrics before measuring. Preserve the old
protocol. The existing #30 criteria (carried into #155) are not relaxed by this plan; any revised
criterion requires a reasoned decision before new measurements.

### Calibration

TIAGo mocap is the user-selected first real reference because existing redistribution
and runtime-export support can be reused. TALOS table-contact remains a second
consumer and a regression target, not a substitute for full 6D ground truth.
Use held-out postures/recordings with no fit-stage leakage. Address gauge/frame
ambiguity before interpreting individual geometric corrections or covariance.
Assess translated and rotational residuals separately unless a justified
measurement covariance defines a common whitened residual.

Camera/eye-hand and suspension work was left out of the reference baseline and
studied later in C5; several markers per sample came with C4 (#119). Historical port documents must be re-audited.

## General onboarding pipeline alongside the references

The two reference workflows are demonstrations, not the only supported route
for users. Add a reusable decision pipeline for any new robot/dataset without
creating a new runtime orchestration API in this planning phase:

1. Inventory available models, sensors, timestamps, measured/derived channels
   and independent validation; record missing information.
2. Define the application, observation model, parameter blocks, fixed quantities,
   gauge and limits on what the data can identify.
3. Select supported baseline/candidate methods by objective, constraints and
   noise/prior assumptions; label research paths separately.
4. Design acquisition and final validation together, reviewing excitation,
   observation coverage, feasibility and collection constraints.
5. Preserve raw measurements; audit clocks, units, frames, synchronization,
   derivatives/filter rates and raw-to-processed indices.
6. Fit under a frozen protocol; interpret training fit, observability, physical
   feasibility and solver termination separately.
7. Evaluate unused data, inspect computed/skipped verification checks, validate
   exported-model parity and archive reproducible evidence.

Core `docs/source/example_workflow.md` owns this scientific decision guide.
Existing task tutorials link to it and retain task-specific runnable material.
Examples `docs/new-example-guide.md` owns repository integration and
`docs/experiment-brief-template.md` provides a human-readable record copied into
`examples/<robot>/EXPERIMENT.md`. This is not a new YAML schema or an enforced
runtime contract. Robot README/data notes own actual measurements and commands;
CONTRIBUTING owns contributor/review rules.

**Work-package milestone U1 — general user onboarding** cleared on 2026-10-11.
Its scope was to draft the guide alongside D7/C4 and validate it by walking through one fresh dynamic
example and TIAGo mocap, plus a missing-data case. Acceptance means the brief
leads to an explicit model/method choice, reproducible processing and applicable
validation without relying on undocumented reference assumptions. Check that
supported commands/links match the accepted core/examples revisions; label
unimplemented methods and missing evidence. Do not add an interactive wizard,
new config keys or generated acquisition code without separate review.

Round 2 reviews the brief's questions and evidence requirements alongside the
data/result contracts. Reference delivery PRs provide worked briefs and expose
where the generic guide needs correction. U1 does not wait for backend expansion
or a successful research-only log-Cholesky integration.

## Repository and documentation organization

Preserve existing directories and user entry points. Do not move datasets,
robot helpers or broad packages as a prerequisite to fixing known defects.

- Core `ROADMAP.md`: milestone order, priorities and exit criteria; one canonical
  file embedded by the docs site. Stable M0–M3 IDs remain.
- Core `docs/plans/`: this active execution proposal; `archive/` keeps old plans.
  Add an index with explicit Draft/Accepted/Historical status.
- Core `docs/decisions/`: narrow ADRs for new schemas/interfaces/objectives.
  Link to existing decisions rather than duplicating their reasoning.
- Core `docs/development/`: dated audits and validation evidence; private spikes
  remain marked experimental. Architecture changes only after facts change.
- Examples `benchmarks/`: research protocol, comparisons, curated small result
  records and dated reports. Preserve old protocols and source hashes.
- Examples `examples/<robot>/`: runnable supported recipes and robot data/config
  notes. Large generated runs remain outside source control or in CI artifacts.
- Each repository `CONTRIBUTING.md`: its execution/PR instructions. Core owns the
  shared rules; examples documents exact commands, dependency pairing, fixtures
  and its `main` PR target rather than copying the whole core workflow.

Existing examples `.github/` ignore rules and local-only CI material need a
focused tracked-file audit before adding more automation. A local file or
passing local test is not proof that it is tracked or executed remotely.

## Proposed development workflow improvements

*Historical proposal of 2026-10-02.* The rules in force are in CONTRIBUTING and
AGENTS, which take precedence over this list. Retain the established one-issue/one-PR rule and explicit merge
approval. Suggested additions:

1. **Discussion before implementation.** Agree on scope and acceptance evidence;
   approve public contracts through an ADR. Separate “approve plan,” “implement,”
   and “merge.” A research revise decision cannot be interpreted as API approval.
2. **Issue readiness.** Classify numerical bug, asset/dependency problem, research,
   API feature or maintenance. State core/examples owner, dependencies, current
   reproducer, immutable inputs, proposed tests and out-of-scope work. Avoid
   creating all speculative issues at once.
3. **Focused branches.** Core branches from current `devel`; examples from `main`.
   Keep discussion/report changes out of unrelated numerical PRs. Record tested
   core/examples commit pairs. Prefer isolated worktrees when an open PR is
   already using the main checkout.
4. **Before/after evidence.** Run a reproducer on baseline and changed revisions.
   Report command/exit code and classify data validity, solver convergence,
   physical consistency, held-out quality and export fidelity separately.
5. **Validation tiers.** V0 hooks/docs for documentation; V1 core tests for code;
   V2 affected examples for data/numerics/API; V3 both reference workflows and
   export invariants for milestone/release. Examples retains full `validate.py`
   phase checks and known-failure evidence. A failure cannot be hidden by a skip.
6. **CI organization.** Fast core checks plus Pinocchio 3.7/4.1 profiles; examples
   deterministic fixtures/smokes and dataset jobs with reproducible assets.
   Slow IPOPT/full workflow checks can be separately scheduled/manual, retaining
   their failure/timeout statuses. Collect research artifacts on failure without
   marking a failed regression green. Core CI now runs Pinocchio 3.7 and 4.1
   profiles, Python 3.10 and 3.14, and two MuJoCo profiles.
7. **Review and merge.** Open each completed issue's focused PR. Maintainer reviews;
   merge only after explicit approval and required checks on the current head.
   Material scope changes require renewed review. No automatic merging.
8. **Post-merge cleanup.** Synchronize base branches; remove that PR's merged
   remote/local feature branch and worktree after checking for uncommitted or
   unique commits. Keep main/devel/releases and unrelated ancient branches.
9. **Release evidence.** An accepted method and passing CI are insufficient:
   verify supported examples, exported model reloads, archived reports, version
   metadata and dependency pair. Version/tag/publishing remains separate review.

Recommended issue metadata: type, area, priority, milestone, dependency links,
research/production designation and acceptance evidence. Recommended states:
Draft → Ready → In progress → In review → Done, with Blocked carrying its
actual dependency. Readiness labels and milestone/issue rosters are established by the approved
tracker setup. They are maintained manually; GitHub Project automation and
server-enforced branch rules are not implied.

## Review rounds and bounded implementation batches

*Historical: all three rounds and the later batches are complete (M1 accepted
2026-10-12). Current order: [path forward](#path-forward).*

### Round 1 — this proposal

Review the two parallel outcomes, package ownership, calibration reference,
method comparison boundaries and proposed sequence. Revise roadmap/plan locally.
The subsequent user instruction explicitly authorized tracker creation. No
code changes, commits/pushes or merges follow merely from accepting the plan.

### Round 2 — contracts and frozen protocol

Inventory current data/results and propose the smallest compatible extension.
Review each numerical objective, extras/weighting policy, exports and failure
semantics. Decide what metrics and datasets can actually establish. Update
narrow ADRs and the benchmark protocol before approving implementation.

### Round 3 — first delivery batch

Select only ready work: existing core #32 (delivered by #69); reproducible example asset fixes;
existing examples #14; separate robot sampling audits. Calibration frame audit
can proceed in parallel. **Done (2026-10-03):** this batch cleared as D1, W1, W2,
D2 and C1, together with W4. Open focused issues for the approved missing work.
Each completed issue produces a PR for review; dependent work waits or uses an
explicit tested commit pair. Review evidence before expanding the batch.

### Later batches

Fresh UR10 truth fixture and calibration truth/held-out fixture; physical solver
comparison and #30; independent inertial/geometric export gates; then dynamic
and calibration reference integration. Each batch ends with an evidence review,
not a guessed calendar deadline. Estimates follow a scoped issue audit; no
release date or package version is promised in this draft. Progress at
2026-10-06: the calibration batches (C2, C3, C4) and inertial export (D6)
have cleared; the UR10 truth fixture (D3) cleared on 2026-10-07;
the physical comparison (D4) cleared on 2026-10-09.

## Decisions still open

For the remaining releases:

1. Q4.2 and F5: the schema of the result file and of the typed results, in one
   ADR designed with S4. Settled 2026-12-30: [record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/result-file-and-script-api.md).
2. F6: whether its single-body regressor is the second consumer S4 needs.
3. B1: whether `from_urdf(backend=...)` enforces the choice or rejects it.

The questions of the 2026-10-02 draft, and what the M1 work settled:

1. Friction and actuator parameters in the first physical estimator: D4 compared
   the estimators with fixed extras (`FixedExtras`).
2. Independent real recordings: the M1 review accepted the real-data references
   at execution scope, with held-out error reported and not gated (S-1).
3. Minimum data/result extension: settled by the
   [data and result contract](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/data-result-contract.md) (W3).
4. Boundary policy and export failure: a rejected stage selects `none`, never a
   substitute, and export refuses infeasible sets unless `allow_infeasible=True`.

Defaults of that draft: fixed-extra comparison followed by a separate
joint-estimation comparison; no claims of independent real validation until
recordings exist; additive compatibility adapters; failed/nonphysical stages
cannot silently become the selected exported model.
