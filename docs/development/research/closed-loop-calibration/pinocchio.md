# Pinocchio support for closed kinematic loops, assessed for geometric calibration

Literature notes of 2026-12-27, behind the [research report](README.md). They are
evidence, not design: the choices are in the [design record](../../../decisions/closed-loop-calibration.md).

As of 2026-12-27. "Local check" means a small script run for this research, not an upstream statement. The scripts are not published. They were run on Pinocchio 3.7.0, 4.1.0 and 4.2.0 (casadi checks on 3.7.0 and 4.2.0 only, casadi 3.7.2). Source statements for 4.2.0 come from a clone of `devel` at commit 07dd92ff, taken just after the release.

## Q1. What do the constraint models, Jacobians and constrained-dynamics solvers provide, and in which versions?

### Takeaway
Pinocchio's loop support is mostly a constrained-*dynamics* stack: loops are constraints between two frames of a tree model, stable in 3.x as 3D/6D contacts and redesigned in 4.0. The latest release is 4.2.0 (2026-12-23), which adds a constant-distance constraint; no version has an axis-selective (for example planar) loop constraint.

### Cited Findings

**Releases**
- Latest is v4.2.0 (2026-12-23). Earlier: 4.1.0 (2026-07-07), 4.0.0 (2026-04-13), 3.9.0 (2026-01-05), 3.8.0 (2025-09-17), 3.7.0 (2025-05-21), 3.3.0 (2024-11-06), 3.0.0 (2024-05-27). [Releases](https://github.com/stack-of-tasks/pinocchio/releases)
- conda-forge has 4.2.0. [conda-forge](https://anaconda.org/conda-forge/pinocchio) PyPI's newest `pin` is 4.1.0 (2026-07-08). [PyPI](https://pypi.org/project/pin/)
- Licence is BSD-2-Clause. [Repository](https://github.com/stack-of-tasks/pinocchio)

**Version history relevant to loops** (all from the [CHANGELOG](https://github.com/stack-of-tasks/pinocchio/blob/devel/CHANGELOG.md))

| Version | Change |
|---|---|
| 2.5.2 | Kinematic regressors ([PR #1332](https://github.com/stack-of-tasks/pinocchio/pull/1332)) |
| 2.7.0 | MJCF parser |
| 3.0.0 | Constrained dynamics and their derivatives; constrained ABA and PV solvers; PGS and ADMM frictional-contact solvers; contact inverse dynamics; helicoidal and universal joints; SDF support; CasADi/CppAD/CppADCodeGen support |
| 3.1.0 | Fix of the `contactInverseDynamics` Python bindings |
| 3.2.0 | Fixed closed-kinematic-chain example; more CasADi examples |
| 3.3.0 | MJCF `equality/connect` parsed for closed loops ([PR #2413](https://github.com/stack-of-tasks/pinocchio/pull/2413)) |
| 3.5.0 | Mimic joints rewritten ([PR #2441](https://github.com/stack-of-tasks/pinocchio/pull/2441)) |
| 3.6.0 | CasADi bindings for `initConstraintDynamics` / `constraintDynamics` ([PR #2659](https://github.com/stack-of-tasks/pinocchio/pull/2659)) |
| 3.8.0 | `ModelGraph` |
| 3.9.0 | Ellipsoid joint |
| 4.0.0 | `lcaba` (loop-constrained ABA); new constraint classes (below); new ADMM/PGS solver classes and Delassus operators; MJCF/SDF loading into the new classes; `ContactCholeskyDecomposition` renamed `ConstraintCholeskyDecomposition`; older `forwardDynamics`, `impulseDynamics`, `getKKTContactDynamicMatrixInverse` moved to "unsupported"; C++17 minimum |
| 4.1.0 | No loop feature found; URDF 1.2 and Eigen 5 support |
| 4.2.0 | `ConstantLengthConstraintModel` ([PR #2943](https://github.com/stack-of-tasks/pinocchio/pull/2943)); `EllipsoidPointConstraintModel`; spline joint in the default collection; fixes to MJCF `connect` anchors ([#2961](https://github.com/stack-of-tasks/pinocchio/pull/2961)) and `weld` ([#2984](https://github.com/stack-of-tasks/pinocchio/pull/2984)) |

**3.x constraint model**
- `RigidConstraintModel` offers only `CONTACT_3D` and `CONTACT_6D`, between `joint1_id`/`joint1_placement` and `joint2_id`/`joint2_placement`. There is no selection of axes. [contact-info.hpp, v3.7.0](https://github.com/stack-of-tasks/pinocchio/blob/v3.7.0/include/pinocchio/algorithm/contact-info.hpp)
- In 3.7.0 the constraint-Jacobian header carried an "unsupported" notice: "The API will change towards more flexibility". [contact-jacobian.hpp, v3.7.0](https://github.com/stack-of-tasks/pinocchio/blob/v3.7.0/include/pinocchio/algorithm/contact-jacobian.hpp)

**4.x constraint models**
- The 4.2.0 default collection holds point anchor, point contact, constant length, ellipsoid-point, joint friction, joint limit and frame anchor. No planar, universal, 5D or axis-mask loop constraint. [constraint-collection-default.hxx](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/constraints/constraint-collection-default.hxx)
- `ConstantLengthConstraintModel` is a scalar constraint `||x|| - L - offset` between two points, singular if the points coincide; intended for rods, cables and coupler bars. [PR #2943](https://github.com/stack-of-tasks/pinocchio/pull/2943)

**4.x needs `calc()` before the Jacobian**
- The porting guide in 4.2.0 says the constraint data "should be computed by" the model's `calc` before `getConstraintJacobian`. [porting-3-to-4.md, v4.2.0](https://github.com/stack-of-tasks/pinocchio/blob/v4.2.0/doc/_porting/porting-3-to-4.md) It was added by [PR #2927](https://github.com/stack-of-tasks/pinocchio/pull/2927), merged 2026-07-22, after 4.1.0; the line is absent from the 4.0.0 and 4.1.0 copies.
- The 4.0.0 header already stated that the function "assumes that the constrained datas are up-to-date". [utils.hxx, v4.0.0](https://github.com/stack-of-tasks/pinocchio/blob/v4.0.0/include/pinocchio/src/constraints/utils.hxx)
- Aligator's changelog records the same break: "In Pinocchio 4.0, `jacobian()` no longer updates `cdata` internally and requires `calc()` to be called first." [Aligator CHANGELOG](https://github.com/Simple-Robotics/aligator/blob/main/CHANGELOG.md)
- Local check (6D): without `calc()`, 4.1.0 and 4.2.0 raise no error and return a full-rank Jacobian with maximum error 1.57 against finite differences. After `calc()` the errors are 1.5e-10 and 6.6e-10. 3.7.0 has no `calc()` and gives 1.7e-10.

**What the constraint Jacobian actually differentiates** (local check, open-loop random postures)

| Constraint | Jacobian equals | Derivative of its own error term? |
|---|---|---|
| Legacy 3D, `LOCAL` (3.7.0, 4.1.0, 4.2.0) | `R1^T d(p2 - p1)`, up to sign | No: differs from the derivative of `R1^T(p2-p1)` when the loop is open |
| Legacy 3D, `LOCAL_WORLD_ALIGNED` | `d(p2 - p1)` in world axes, up to sign | Not applicable |
| `PointAnchorConstraintModel` (4.x) | `d[R1^T(p2-p1)]` | Yes, to 3e-10 |
| `FrameAnchorConstraintModel` (4.x) | relative velocity | No: its error is `log6`, and the mismatch was 2.4 and 0.78 at open postures |

**Solvers**
- The proximal formulation (Carpentier, Budhiraja, Mansard 2021) uses sparse Cholesky on the KKT matrix and converges in the least-squares sense even at singular constraints. [RSS 2021](https://roboticsproceedings.org/rss17/p017.html)
- LCABA returns accelerations, including Baumgarte correction, per a maintainer. [Discussion #2950](https://github.com/stack-of-tasks/pinocchio/discussions/2950)

### Inferences
- Dynamics solvers solve for accelerations and forces. They do not return a closed posture, so they do not replace the closure solve that calibration needs.
- A frame-anchor (6D) Newton solve that uses Pinocchio's Jacobian directly with a `log6` residual is a quasi-Newton iteration away from closure. The two agree in the limit of a closed loop. If exact derivatives are wanted at non-zero residual, apply the `Jlog6` factor.
- Silent wrong full-rank Jacobians on 4.x mean a rank check cannot catch a missing `calc()`; only a finite-difference or cross-version test does.
- `ConstantLengthConstraintModel` suits rod-type legs (Stewart platform, coupler bar), and avoids the out-of-plane over-constraint of 3D/6D loops. It is unavailable before 4.2.0.

### Gaps
- The proximal, ADMM and contact-inverse-dynamics functions were not run; their description rests on the changelog and paper.
- Whether `contactInverseDynamics` keeps its Python name in 4.x was not established. `computeInverseDynamicsConstraintForces` exists in the 4.2.0 Python namespace but its behaviour was not checked.

## Q2. What closure, IK, mimic, loop-import and regressor support exists, and what is missing?

### Takeaway
Pinocchio has the ingredients (forward kinematics, Jacobians, joint-placement regressors, loop import from SDF and MJCF) but no found library function that solves the passive joints, tracks the assembly branch, or differentiates the closure with respect to geometry.

### Cited Findings

**Closure solve**
- The 4.2.0 four-bar example writes its own Newton loop and warm-starts each crank step so the assembly branch stays the same. [constant-length-constraint-kinematics.py](https://github.com/stack-of-tasks/pinocchio/blob/devel/examples/constant-length-constraint-kinematics.py)
- A request for computing all joint positions from one joint under constraints has been open since 2024-12-23, with no answer seen. [Issue #2527](https://github.com/stack-of-tasks/pinocchio/issues/2527)

**Planar loops**
- A user modelling a four-bar found 3D unstable and 6D locking, and asked for a 5D constraint. The maintainer suggested splitting a link and closing with `CONTACT_6D`, or adding a revolute joint. Open since 2025-07-15. [Issue #2729](https://github.com/stack-of-tasks/pinocchio/issues/2729)
- Universal, planar, spherical, composite, helical, ellipsoid, spline and mimic exist as *tree joints*, not as loop constraints. [Joint collection](https://github.com/stack-of-tasks/pinocchio/tree/devel/include/pinocchio)

**Mimic joints**
- Rewritten in 3.5.0; the URDF `mimic` argument defaults to false. [CHANGELOG](https://github.com/stack-of-tasks/pinocchio/blob/devel/CHANGELOG.md)
- The kinematic regressors assert that mimic joints are unsupported. [regressor.hxx](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/regressor.hxx) The constraint-Jacobian bindings are also marked mimic-unsupported (source reading).

**Loop import**

| Format | 3.7.0 | 4.2.0 |
|---|---|---|
| URDF | No loops | No loops; maintainer says URDF cannot model them and models are usually built in code ([#2950](https://github.com/stack-of-tasks/pinocchio/discussions/2950)) |
| MJCF `connect` | Loaded as `CONTACT_3D` (since 3.3.0) | Loaded as point anchor |
| MJCF `weld` | Ignored | Loaded as frame anchor (also in 4.1.0) |
| MJCF `joint` | Ignored | Ignored |
| SDF multi-parent links | `CONTACT_6D` | Point anchor |

- MJCF rows confirmed by local check. The one-argument `buildModelFromMJCF` returns the model only and drops the loops. The three-argument form (file, root joint, root name) returns constraints, already in 3.7.0. 4.x adds `buildModelAndConstraintsFromMJCF` and `buildModelAndLegacyConstraintsFromMJCF`.
- SDF row is from source only. The 4.2.0 parser has an empty branch for `universal` joints, so such a joint is silently not added. [sdf/model.hxx](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/parsers/sdf/model.hxx)
- The pip 4.1.0 wheel was built without SDF; the conda 3.7.0 and 4.2.0 packages have it (local check).
- Open MJCF importer bugs at the time of writing: unnamed sibling bodies dropped ([#3016](https://github.com/stack-of-tasks/pinocchio/issues/3016)), sites on a fixed root dropped ([#3023](https://github.com/stack-of-tasks/pinocchio/issues/3023)).
- `buildReducedModel` does not update constraint models; it must be done by hand. [Issue #2816](https://github.com/stack-of-tasks/pinocchio/issues/2816)

**Kinematic regressors**
- `computeJointKinematicRegressor` and `computeFrameKinematicRegressor` accumulate the effect of every `jointPlacements` entry between the root and the joint, six columns per joint. [regressor.hxx](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/algorithm/regressor.hxx)
- Local check: the LOCAL frame regressor matches finite differences of right-multiplied placement perturbations to 1.5e-10 (3.7.0), 1.6e-10 (4.1.0) and 2.4e-10 (4.2.0).

### Inferences
- The regressor gives `dr/dx` for joint placements. Combined with `dr/dq` it yields the closure sensitivity by the implicit function theorem: `dq_passive/dx = -(dr/dq_passive)^-1 (dr/dx)`. The library supplies the two factors, not the solve.
- The regressor does not include the placement of the end frame itself. Loop anchor positions therefore need their own block, which is simple: a constant right perturbation of the anchor frame.
- What a calibration library must add:

| Need | Pinocchio | To add |
|---|---|---|
| Tree kinematics, frame Jacobians | Yes | - |
| `dr/dx` for joint placements | Yes, regressor | Assembly into a loop residual |
| `dr/dx` for anchors, rod lengths | Not found | Anchor and length blocks |
| Passive-joint solve | Example script only | Solver, tolerances, failure reporting |
| Assembly branch | Not found | Reference posture, warm start, branch check |
| Mobility and singularity | Not found | Rank and conditioning tests |
| Planar, universal or cylindrical loop | Not available | Selection of residual axes |
| Closure sensitivity to geometry | Not found | Implicit function theorem |
| Identifiability, noise model, measurements | Not found | All |

### Gaps
- "Not found" means not found in source, examples, changelog and issue search; absence cannot be proved.
- An issue and PR search for "calibration" surfaced only the regressor PR and unrelated entries.
- The mimic refusal in the regressors was read in source, not triggered at run time.
- The exact 4.x release in which SDF loops changed from 6D to point anchors was not checked.

## Q3. What ecosystem builds on it for closed loops? Maintenance and licences

### Takeaway
The Gepetto parallel-robot tools are the closest match, but they are small, focus on control and models, and give no geometric-parameter sensitivities. The larger, active projects (Aligator, Crocoddyl, ProxSuite) address optimal control and optimisation.

### Cited Findings

| Project | Licence | Activity | Relevance |
|---|---|---|---|
| [toolbox-parallel-robots](https://github.com/Gepetto/toolbox-parallel-robots) | BSD-3 | 5 stars; v1.2.0 on 2025-10-13; push 2026-12-04, recent commits mainly packaging/bots | Closure, projection, closed-loop frame Jacobian, actuation model |
| [example-parallel-robots](https://github.com/Gepetto/example-parallel-robots) | BSD-3 | 10 stars; push 2026-12-17, mostly bots | Models: Battobot, Cassie, Digit, Disney, Kangaroo, Delta, Talos, WL16, five-bar |
| [sandbox-pinocchio-parallel-robots](https://github.com/Gepetto/sandbox-pinocchio-parallel-robots) | Not checked | Push 2026-12-21, bots | README: "This aims at being included in latter versions of Pinocchio" |
| [Simple](https://github.com/Simple-Robotics/Simple) | BSD-3 | 251 stars; code released 2025-05-26, which is also the latest default-branch commit seen; no releases listed | Differentiable contact simulator |
| [Aligator](https://github.com/Simple-Robotics/aligator) | BSD-2 | Active; v0.19.1 on 2026-07-28 | Trajectory optimisation |
| [ProxSuite](https://github.com/Simple-Robotics/proxsuite) | BSD-2 | Active; v0.8.4 on 2026-11-25 | QP solvers |
| [Crocoddyl](https://github.com/loco-3d/crocoddyl) | BSD-3 | Active; v3.2.1 on 2026-05-10 | Optimal control |

- The toolbox solves partial closure with casadi and IPOPT, offers a proximal projection, and has 3D and 6D residuals only. It requires `pin>=3.7.0`. [toolbox-parallel-robots](https://github.com/Gepetto/toolbox-parallel-robots)
- Its closure code prompts with `input()` when the solver fails and still returns a value (source reading). [Same repository](https://github.com/Gepetto/toolbox-parallel-robots)
- Aligator has constrained forward dynamics over Pinocchio's `RigidConstraintModel`, and added a `TwoFrameEquality` residual for relative pose equality between two frames. [Aligator CHANGELOG](https://github.com/Simple-Robotics/aligator/blob/main/CHANGELOG.md)
- Both Crocoddyl and Aligator list Pinocchio 4 compatibility work. [Crocoddyl CHANGELOG](https://github.com/loco-3d/crocoddyl/blob/devel/CHANGELOG.md), [Aligator CHANGELOG](https://github.com/Simple-Robotics/aligator/blob/main/CHANGELOG.md)

### Inferences
- The toolbox is a reference for tests and a source of example mechanisms, not a dependency to build on: interactive prompt on failure, low activity, no parameter derivatives.
- Its `computeClosedLoopFrameJacobian` calls `getConstraintJacobian` without `calc()`, so on Pinocchio 4 it probably hits the silent stale-data problem from Q1. Read in source, not run.
- example-parallel-robots offers realistic test models under a permissive licence.

### Gaps
- Loop features inside Crocoddyl, ProxSuite and Simple were not studied; a code search of Crocoddyl for `RigidConstraintModel` returned nothing, but GitHub search can be incomplete.
- The licences of individual robot models inside example-parallel-robots were not checked separately.

## Q4. Which papers cover this?

### Takeaway
The literature behind Pinocchio's loops is about constrained dynamics, contact simulation and optimal control. No paper found combines Pinocchio, implicit differentiation and geometric calibration of loops.

### Cited Findings
- Carpentier, Budhiraja, Mansard, "Proximal and Sparse Resolution of Constrained Dynamic Equations", RSS 2021. [RSS](https://roboticsproceedings.org/rss17/p017.html)
- Sathya, Carpentier, "Constrained Articulated Body Dynamics Algorithms", IEEE T-RO, DOI 10.1109/TRO.2024.3502515; the authors' project page is [here](https://simple-robotics.github.io/publications/constrainedABA).
- Sathya, Carpentier, "Constrained Articulated Body Algorithms for Closed-Loop Mechanisms" (LCABA and proxBBO), HAL preprint, January 2025. It extends the previous work to internal loops. [HAL](https://hal.ip-paris.fr/PRAIRIE-IA/hal-04895583v1), [project page](https://simple-robotics.github.io/publications/lcaba)
- de Matteis, Batto, Carpentier, Mansard, "Optimal Control of Walkers with Parallel Actuation", arXiv, 1 April 2025: analytical derivatives of the closure conditions inside optimal control. [arXiv 2504.00642](https://arxiv.org/abs/2504.00642)
- Lutz, de Matteis, Batto, Mansard, "Control of Humanoid Robots with Parallel Mechanisms using Differential Actuation Models", arXiv, v2 8 October 2025: analytical knee and ankle transmissions. [arXiv 2503.22459](https://arxiv.org/abs/2503.22459)
- Batto, de Matteis, Flayols, Vulliez, Mansard, "CLEO: Closed-Loop kinematics Evolutionary Optimization of bipedal structures", 2024: changes geometry for design, by evolutionary search. [Project page](https://ludovicdematteis.github.io/publication/CLEO)
- Le Lidec, Montaut, Carpentier, "From Compliant to Rigid Contact Simulation", RSS 2024. [arXiv 2405.17020](https://arxiv.org/abs/2405.17020)
- Le Lidec, Montaut, de Mont-Marin, Carpentier, "End-to-End and Highly-Efficient Differentiable Simulation for Robotics", arXiv, September 2024, v2 May 2025: implicit differentiation of simulation through dynamics, collision and friction. [arXiv 2409.07107](https://arxiv.org/abs/2409.07107)
- "Modular Kinematic Reduction of Closed-Chain Mechanisms Using Path Assembly and Defect Homotopy", 2026: active-to-passive map by implicit differentiation with a predictor-corrector. Not calibration. [arXiv 2609.11338](https://arxiv.org/abs/2609.11338)

### Inferences
- The closure derivatives in the 2025 optimal-control papers are with respect to state and control. The same implicit-differentiation idea extends to geometry, but that step is not shown there.
- 2609.11338 is the closest method for keeping an assembly branch by continuation.

### Gaps
- Papers were read at abstract or project-page level; the LCABA PDF was not read.
- No journal publication of the LCABA preprint was found; a forum poster called it "T-RO 2025", which likely confuses it with the T-RO paper above.
- The ICRA 2025 venue of 2504.00642 is suggested by an author page but not confirmed.

## Q5. Can casadi or CppAD models differentiate with respect to joint placements?

### Takeaway
Yes for casadi from Python: joint placements, loop anchors and (in 4.2.0) rod length can all be symbolic, and the results match finite differences. CppAD should work the same way through scalar templating, but this was not tested.

### Cited Findings
- Upstream documents full scalar templating for ADOL-C, CasADi and CppAD, and notes that automatic derivatives are "often much slower than the analytical ones". [Automatic differentiation doc](https://github.com/stack-of-tasks/pinocchio/blob/devel/doc/a-features/k-automatic-differentiation.md)
- Local checks on a planar four-bar, same results on 3.7.0 and 4.2.0:

| Check | Result |
|---|---|
| `cmodel.jointPlacements[j] = SE3(P) * exp6(Motion(xi))` with symbolic `xi` | Works, and reaches `data.oMi` |
| Residual Jacobian w.r.t. placements at `xi = 0`, vs finite differences | Finite, 5.9e-11 |
| Passive-joint sensitivity through `casadi.rootfinder` (Newton), vs finite differences | 1.2e-10 |
| `computeFrameKinematicRegressor` plus implicit function theorem, vs casadi | 8.9e-16 |
| Symbolic `RigidConstraintModel.joint1_placement` | Works; the constraint Jacobian depends on it |

- Local check on 4.2.0: `ConstantLengthConstraintModel` built from a casadi model with symbolic length gives an error term that depends on both length and joint placements, with derivative -1 with respect to length.

### Inferences
- casadi is a good independent test oracle for hand-written derivatives, and a possible alternative backend. The regressor route needs no extra dependency and agrees to rounding.
- Known limits:
  - The Python casadi bindings use `SX`, so the graph is expanded and tied to one model topology.
  - The pip 4.1.0 wheel lacks `pinocchio.casadi`; conda 3.7.0 and 4.2.0 have it (local check).
  - Casting a numeric `ConstantLengthConstraintModel` to casadi failed in Python on 4.2.0; building it directly works (local check).
  - `rootfinder` differentiates the branch it converged to. It neither selects nor verifies the assembly branch.

### Gaps
- CppAD, CppADCodeGen and ADOL-C were not tested with symbolic placements.
- Casadi was not tested on 4.1.0.
- No speed comparison was made; behaviour for large models was not tested.

## Q6. Does the design record's account of Pinocchio hold up against upstream?

### Takeaway
Its main technical claims held, and its derivative approach was reproduced independently. One statement in the first draft was wrong (loop import is not "Pinocchio 4 only"). It is corrected in the [record](../../../decisions/closed-loop-calibration.md), which now also covers 4.2.0.

### Cited Findings
Claims of the first draft, which was tested on 3.7.0 and 4.1.0:

| Claim | Verdict | Evidence |
|---|---|---|
| 4.x needs `calc()`, otherwise silently wrong Jacobians | Agree; still true in 4.2.0 | Local check; [porting guide](https://github.com/stack-of-tasks/pinocchio/blob/v4.2.0/doc/_porting/porting-3-to-4.md). It is a documented precondition, not an upstream bug |
| Frame kinematic regressor is stable across versions | Agree; also 4.2.0 | Local check, errors below 3e-10 |
| 3D/6D constraints do not suit planar loops with out-of-plane error | Agree | [Issue #2729](https://github.com/stack-of-tasks/pinocchio/issues/2729) |
| Per-posture Newton solve plus implicit derivatives | Agree | casadi comparison 8.9e-16 |
| Reading loops from MJCF or SDF is "Pinocchio 4 only" | Disagree; since corrected | MJCF `connect` since 3.3.0 and SDF since 3.0.0 ([CHANGELOG](https://github.com/stack-of-tasks/pinocchio/blob/devel/CHANGELOG.md)); 3.7.0 returned one constraint for a `connect` in the local check. New in 4 are the constraint classes and MJCF `weld` |

### Inferences
- Deferring loop import remains reasonable, for other reasons: constraint types differ by version, SDF is absent from the pip wheel, SDF `universal` joints are dropped silently, and the one-argument MJCF call discards loops.
- Building loops from frames rather than constraint classes avoids the `calc()` trap, the 3.x/4.x API break and the differing 3D/6D Jacobian conventions.
- 4.2.0 is out, and its `ConstantLengthConstraintModel` is a useful cross-check for rod-type legs. It is not a basis for the design while 3.7 to 4.1 are supported.

### Gaps
- The record's own numerical results were not rerun; the checks here used separate small models.
