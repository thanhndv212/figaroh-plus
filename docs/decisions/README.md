# Design decisions and proposals

These documents preserve rationale, alternatives and experiments. The current
implementation is described in [ARCHITECTURE.md](../../ARCHITECTURE.md); priorities
are in [ROADMAP.md](../../ROADMAP.md), task status in linked issues.
Historical checklists and counts inside older documents are dated evidence.

## Index

| Document | Kind / scope |
|---|---|
| [Scoped acceptance policy](acceptance-policy.md) | Accepted numerical execution versus prediction scope; explicit evidence, limits and incomplete states. |
| [Calibration estimation methods](calibration-estimation-methods.md) | Accepted: users choose how calibration parameters are selected/estimated (`structural` default, `excitation`, `map`, `map_cv`, `cv_subset`); FIGAROH provides tools and guidance. |
| [Calibration measurement extensions](calibration-measurement-extensions.md) | Accepted 2026-12-24, implemented (F2, #293–#297): compliance prior without a default, payload label and session per posture, attitude outlier threshold, and standard deviations per posture; defaults numerically unchanged. |
| [Calibration regularisation](calibration-regularisation.md) | Accepted (#120): `regularization_coefficient` deprecated (default 0) because one weight penalised metres and radians alike; priors of physical size per parameter group come from `estimation.method: map`. |
| [Closed-loop calibration](closed-loop-calibration.md) | Accepted 2026-12-27 (F4, #299); production approved 2026-12-27: passive joints solved at each posture, derivatives through the closed loops, loops described by two frames and their constrained axes; go criteria for the prototype. Based on this [research report](../development/research/closed-loop-calibration/README.md). |
| [Data and result contract](data-result-contract.md) | Accepted (W3, #54; implementation #55): inventory of dynamic/calibration inputs and results; minimal additive `TrajectoryData` / `PoseObservations` / `StageResult` with legacy converters; effort kept in raw units with a per-joint kind/unit, masks instead of removal (applied after filtering), session identity in the data and roles in a versioned protocol manifest. |
| [Result file and script API](result-file-and-script-api.md) | Proposed 2026-12-30 (F5 and Q4.2, #302, #301): one typed result for both tasks, written as strict JSON with units, absolute uncertainty and complete frames; `calibrate()` and `identify()` on data objects; result side of the S4 contract. |
| [Log-Cholesky feasibility](log-cholesky-feasibility.md) | Accepted revise decision from a frozen synthetic spike; production remains gated on convergence/scaling follow-up. Its protocol is superseded by the convergence record. |
| [Log-Cholesky convergence](log-cholesky-convergence.md) | Accepted no-go (#30): budget-limited termination diagnosed; a budget-only revision fails on fresh seeds, so the next revision must change the method. Superseded by the boundary-aware record. |
| [Log-Cholesky boundary-aware fit](log-cholesky-boundary-aware.md) | Accepted go (#155): detect a boundary optimum, pin the regressor null space in the interior and solve the torque SDP on the boundary; all gated fits converge on fresh seeds. Supersedes the convergence record's protocol. Amended 2026-11-06 (#234): optimum computed on the kept rank. |
| [Pinocchio version support](pinocchio-version-support.md) | Accepted dependency range and explicit 3.7/4.1 compatibility profiles; native dependency alignment and validation policy. |
| [External tool comparisons](external-tool-comparisons.md) | Research and mixed implementation history: calibration composition, dynamics refinement and reporting. Reporting code exists; individual remaining proposals need issue-level acceptance criteria. |
| [TIAGo calibration and port review](tiago-calibration-and-port-review.md) | Historical analysis and port proposals; some redistribution/export work shipped. Suspension follow-up below supersedes that portion of the port plan. |
| [TIAGo suspension/backlash examples](tiago-suspension-backlash-examples.md) | Implemented example design and limitations; generic core promotion remains separate. |
| [Modular linear/residual terms](modular-linear-residual-terms-plan.md) | Proposed interface and promotion gates; not a current API contract. |
| [Examples improvement plan](figaroh-examples-improvement_plan.md) | Historical implementation checklist; re-check the examples revision before selecting remaining work. |
| [URDF exporter](urdf_exporter.md) | Accepted design with partial implementation and documented deviations; first-moment/inertia support is still an open correctness gate. |
| [Validation quality report](validation-quality-report.md) | Historical implementation plan; current usage is documented in the reporting guide and implementation history in the changelog. |
| [Sim-to-real deployment](sim2real-modelbased-deployment.md) | Research proposal, not a committed delivery milestone. |

## New records

Use the [template](template.md) for a new public interface, dependency, module
boundary or result-schema decision. Record `Proposed`, `Accepted`, `Rejected`
or `Superseded`, a date, the related issue and the scope of acceptance. **Accepted
means the decision was chosen; it does not mean the implementation is complete.**
Track implementation in issues and completion in the changelog/roadmap gate.

Use stable filenames. If a decision changes, add a superseding record and link
both directions; preserve the old reasoning. Small bug fixes normally need the
issue's cause/reproducer/regression evidence rather than a new design document.
