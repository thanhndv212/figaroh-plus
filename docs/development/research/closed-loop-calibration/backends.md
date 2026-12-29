# Alternative software backends for geometric calibration of closed-loop robots

Literature notes of 2026-12-27, behind the [research report](README.md). They are
evidence, not design: the choices are in the [design record](../../../decisions/closed-loop-calibration.md).

## Which rigid-body engines can represent, solve and differentiate closed loops?

### Takeaway
Drake is the strongest existing alternative: it has hard loop constraints, a position-level assembly solver, Python access and AutoDiff, but assembly is local and was not found to return derivatives with respect to geometry. No engine examined was found to document exact closure, assembly-branch control, derivatives of the closed configuration with respect to joint placements, and identifiability analysis together.

### Cited Findings

**Drake** (BSD-3, v1.60.0 of 2026-12-15, C++ and Python, active — [Source](https://github.com/RobotLocomotion/drake))
- `MultibodyPlant` offers coupler, distance, ball, weld and tendon constraints, and documents using constraints to close kinematic loops — [Source](https://drake.mit.edu/doxygen_cxx/classdrake_1_1multibody_1_1_multibody_plant.html)
- `SatisfyMultibodyPlantConstraints()` performs assembly: it finds the feasible joint coordinates nearest (least squares) to a starting configuration — [Source](https://raw.githubusercontent.com/RobotLocomotion/drake/master/multibody/inverse_kinematics/satisfy_multibody_plant_constraints.h)
- The same documentation warns "The search is local. A mechanism with kinematic loops can usually be assembled in more than one way", and that the result "can then depend on the solver" — [Source](https://raw.githubusercontent.com/RobotLocomotion/drake/master/multibody/inverse_kinematics/satisfy_multibody_plant_constraints.h)
- Weld and ball constraints are imposed within 1e-8 m / 1e-8 rad by default. The solvers' own feasibility tolerances are larger and so decide how closely loops close; zero tolerances impose exact equalities — [Source](https://raw.githubusercontent.com/RobotLocomotion/drake/master/multibody/inverse_kinematics/add_multibody_plant_constraints.h)
- `FixedOffsetFrame` keeps its pose as a context parameter, so a joint placement can be varied without rebuilding the plant — [Source](https://drake.mit.edu/doxygen_cxx/classdrake_1_1multibody_1_1_fixed_offset_frame.html)

**MuJoCo, MJX, MuJoCo Warp** (Apache-2.0; both MuJoCo and MuJoCo Warp 4.2.0 of 2026-12-16; active — [Source](https://github.com/google-deepmind/mujoco), [Source](https://github.com/google-deepmind/mujoco_warp))
- Equality constraints include connect (3 rows), weld (6 rows), joint and tendon. Constraints are regularised, i.e. soft, and a nonzero position residual corresponds to a deformation — [Source](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- Replacing tree joints with loop constraints everywhere is "not recommended", as "it leads to both slower and less accurate simulation" — [Source](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- A September 2026 comparison reports that MuJoCo has no assembly routine — [Source](https://arxiv.org/abs/2609.35717)
- `mujoco.sysid` exists. It is box-constrained least squares over simulation rollouts, using Gauss-Newton with finite-difference Jacobians. Documented targets are mass, inertia, friction, damping and gains; arbitrary parameters can be changed by callback — [Source](https://github.com/google-deepmind/mujoco/blob/main/python/mujoco/sysid/README.md)
- Differentiability is "mostly supported" in MJX-JAX and "not currently available in MJX-Warp" — [Source](https://mujoco.readthedocs.io/en/stable/mjx.html)
- Reverse-mode differentiation through the MJX constraint solver fails above one solver iteration (issue #2259) — [Source](https://github.com/google-deepmind/mujoco/issues/2259)

**RBDL** (zlib, v3.4.0 of 2026-10-28 — [Source](https://github.com/rbdl/rbdl))
- `AddLoopConstraint` defines loops. `CalcAssemblyQ` solves position-level assembly with default tolerance 1e-12 and 100 iterations, but is compiled out in the CasADi build, which is the build that would supply automatic derivatives — [Source](https://github.com/rbdl/rbdl/blob/master/include/rbdl/Constraints.h)
- The Python wrapper is described as experimental and must be built — [Source](https://github.com/rbdl/rbdl)

**Exudyn** (v1.15.2 of 2026-12-23, "EXUDYN General License 1.0", Python wheels — [Source](https://github.com/jgerstmayr/EXUDYN))
- `SolveKinematic` computes motion prescribed by constraints at position, velocity and acceleration level. It rejects models with redundant constraints by default, and names the free degree of freedom when a run fails — [Source](https://raw.githubusercontent.com/jgerstmayr/EXUDYN/master/python/exudyn/solver.py)
- It can return transmission ratios (output velocity per unit rate of a drive offset). These are derivatives with respect to drives, not placements — [Source](https://raw.githubusercontent.com/jgerstmayr/EXUDYN/master/python/exudyn/solver.py)

**Project Chrono** (BSD-3, 10.0.0 of 2026-04-07 — [Source](https://github.com/projectchrono/chrono))
- Its assembly analysis satisfies constraints at position level with Newton-Raphson and returns explicit convergence flags — [Source](https://raw.githubusercontent.com/projectchrono/chrono/main/src/chrono/timestepper/ChAssemblyAnalysis.h)

**Newton (NVIDIA Warp based)** (Apache-2.0, v1.9.0 of 2026-12-10 — [Source](https://github.com/newton-physics/newton))
- The Kamino solver handles kinematic loops and includes a forward-kinematics solver, but is labelled BETA, users are "discouraged from depending on it", and it is not differentiable. `SolverMuJoCo` is not differentiable either — [Source](https://newton-physics.github.io/newton/latest/solvers/index.html)

**OpenSim / Simbody** (OpenSim Apache-2.0, 4.6 of 2026-07-09, Python bindings — [Source](https://github.com/opensim-org/opensim-core))
- Simbody's `Assembler` finds coordinates that satisfy position constraints to a tolerance, with weighted goals and tracking — [Source](https://github.com/simbody/simbody/blob/master/Simbody/include/simbody/internal/Assembler.h)

**Simscape Multibody** (commercial, MATLAB)
- `KinematicsSolver` supports closed loops and initial guesses for choosing among solutions. Run-time parameters are evaluated when the object is created and "cannot be modified afterward" — [Source](https://www.mathworks.com/help/sm/ref/simscape.multibody.kinematicssolver.html)

**GRBDA** (MIT, C++, last push 2026-06-18, no release found)
- Uses constraint embedding for dynamics of mechanisms with local loops — [Source](https://github.com/ROAM-Lab-ND/generalized_rbda)

**Not candidates because of maintenance**
- Brax is "no longer being maintained"; MuJoCo Warp is named as the successor — [Source](https://github.com/google/brax)
- Dojo is no longer actively developed; it is written in Julia and its latest release is v0.7.5 of 2024-03-20 — [Source](https://github.com/dojo-sim/Dojo.jl)

**Reference point: Pinocchio**
- Pinocchio 4.2.0 (2026-12-23) adds a constant-length constraint model, exposed to Python with a four-bar kinematics example — [Source](https://github.com/stack-of-tasks/pinocchio/blob/devel/CHANGELOG.md)
- The September 2026 comparison found no library assembly routine in Pinocchio 4.1; the official examples hand-code an inverse-geometry loop — [Source](https://arxiv.org/abs/2609.35717)

**Research code: RoboCompiler** (Apache-2.0)
- Generates closure paths and analytic closure Jacobians from a mechanism graph, with rank-checked continuation; a 6-UPS Stewart platform and the Kangaroo humanoid are among its examples — [Source](https://github.com/Mehdi-Heydari-Shahna/RoboCompiler)
- It is packaged as separate per-robot folders with pinned environments, not one installable library — [Source](https://github.com/Mehdi-Heydari-Shahna/RoboCompiler)

### Inferences

| Engine | Exact loop closure | Position-level solve | Derivative wrt placement | Fit for calibration |
|---|---|---|---|---|
| Drake | Yes, to solver tolerance | Yes, local | AutoDiff of kinematics; closed-configuration derivative is left to the user | Best alternative and cross-check |
| MuJoCo / MJX | No (soft) | None found | Through MJX kinematics if its constraint solver is bypassed | Simulation; kinematics provider at most |
| RBDL | Yes | Yes | None found with assembly | Weak Python path |
| Exudyn | Yes | Yes | None found (drives only) | Independent check |
| Chrono | Yes | Yes | None found | Independent check |
| Simbody / OpenSim | Yes, to tolerance | Yes | None found | Independent check |
| Newton Kamino | Handles loops | Yes, beta | Not differentiable | Too early |
| Simscape | Yes | Yes | None; parameters fixed at creation | Commercial cross-check |

- Even with Drake, a calibration package would still write the implicit derivative, branch checks and identifiability. The engine mainly saves the forward kinematics, which an existing engine already provides.
- Own unpublished check, planar four-bar in Drake 1.60.0 with SNOPT defaults: `InverseKinematics` closed the loop to 1.0e-6 m, and AutoDiff gave the expected gradient for a `FixedOffsetFrame` placement. A Newton polish or tighter tolerance is needed for calibration-grade closure.
- Own unpublished check in MJX 4.2.0: MJX kinematics plus a separate Newton solve closed exactly (to machine precision), and implicit derivatives with respect to `body_pos` matched finite differences within 2.3e-10. MuJoCo can therefore supply kinematics if its constraint solver is not used for closure.
- Pinocchio 4.2's constant-length constraint naturally describes a UPS leg. Pinocchio 3.7 to 4.1 do not have it.

### Gaps
- Genesis (Apache-2.0, v1.7.0 of 2026-12-19): loop and derivative support not researched.
- "None found" in the table means not found in the pages read. It does not prove absence, especially for Chrono, Exudyn and Simbody.
- The full Exudyn licence was not read.
- The Pinocchio 4.2 constant-length model was not tested here; see the [Pinocchio notes](pinocchio.md). RoboCompiler was not run.

## Which optimisation libraries suit passive joints as extra unknowns with loop constraints?

### Takeaway
GTSAM's constrained module and jaxls fit this formulation best, because augmented Lagrangian methods need no hand-chosen loop weight. CasADi and optimistix fit the alternative of eliminating passive joints. All of them need the robot model and calibration logic to be written.

### Cited Findings
- GTSAM (simplified BSD — [Source](https://raw.githubusercontent.com/borglab/gtsam/develop/LICENSE); 4.3.0 of 2026-09-18 — [Source](https://github.com/borglab/gtsam)) has a `constrained` module on its develop branch, with nonlinear equality constraints solved by penalty and augmented Lagrangian methods — [Source](https://github.com/borglab/gtsam/blob/develop/gtsam/constrained/constrained.md)
- GTDynamics (BSD-2, no release) calls itself "bleeding edge, and not 'supported'" — [Source](https://github.com/borglab/GTDynamics)
- A factor-graph formulation covers dynamics of open and closed kinematic chains — [Source](https://arxiv.org/abs/2101.02874)
- jaxls (MIT, no release) solves "sparse, constrained, and/or non-Euclidean least squares" — [Source](https://github.com/brentyi/jaxls)
- The jaxls augmented Lagrangian defaults are an absolute tolerance of 1e-5 and a relative tolerance of 1e-4 — [Source](https://raw.githubusercontent.com/brentyi/jaxls/main/src/jaxls/_augmented_lagrangian.py)
- pyroki (MIT, no release) states "We only support kinematic trees; no closed-loop mechanisms or parallel manipulators" — [Source](https://github.com/chungmin99/pyroki)
- optimistix (Apache-2.0, v0.1.0 of 2026-02-16 — [Source](https://github.com/patrick-kidger/optimistix)) differentiates root finds through the implicit function theorem by default — [Source](https://docs.kidger.site/optimistix/api/adjoints/)
- CasADi (LGPL-3.0, 3.8.2 of 2026-10-27 — [Source](https://github.com/casadi/casadi)) has a differentiable rootfinder: "derivatives can be calculated exactly to arbitrary order" — [Source](https://web.casadi.org/docs/)
- Theseus (MIT) had its last release on 2024-09-11 (0.2.2) and last push on 2025-01-16 — [Source](https://github.com/facebookresearch/theseus)
- SymForce is Apache-2.0, v0.12.0 of 2026-08-19 — [Source](https://github.com/symforce-org/symforce)
- g2o's latest release tag is 20241228, with pushes up to 2026-12-26 — [Source](https://github.com/RainerKuemmerle/g2o)
- Published calibration with Ceres: joint offsets of humanoid lower limbs using contact constraints. The loops come from ground contact between serial legs, not passive linkages — [Source](https://arxiv.org/abs/2609.02306)
- Published calibration with GTSAM: extrinsic calibration of multiple cameras on a legged robot — [Source](https://arxiv.org/abs/1811.01254)
- Factor graphs have also been used for construction-robot deflection — [Source](https://arxiv.org/abs/2501.14280)

### Inferences
- There are two valid formulations. (A) Solve passive joints per posture and differentiate implicitly. (B) Keep passive joints as unknowns with equality constraints. With independent closure equations and only the independent joints measured, both have the same optimum.
- For one Stewart posture, (B) adds 18 unknowns in the current design's count, but the problem is block-sparse by posture, so size alone is not a strong objection.
- (B) becomes attractive when there are redundant encoders, passive-joint sensors, two arms holding one object, or trajectory-length data. (A) is simpler and gives a standard dense Jacobian for existing identifiability tools.
- jaxls's default 1e-5 constraint tolerance (metres, for a position residual) is loose for calibration and would need tightening, along with 64-bit arithmetic.
- Own unpublished check: a CasADi 3.8.2 rootfinder reproduced four-bar parameter derivatives within 1.4e-10 of finite differences. It is a good independent test oracle.
- Copyleft (LGPL) makes CasADi more convenient as an optional or test dependency than as a core one. This is a judgement, not legal advice.

### Gaps
- No published calibration of a Stewart platform or passive-joint linkage using GTSAM, Ceres, SymForce, CasADi, jaxls, Theseus or g2o was found. The search was not exhaustive.
- Whether GTSAM's `constrained` module is in the 4.3.0 release and its Python wrapper was not verified.
- No general equality-constraint support was found in the Ceres pages read (bounds and manifolds only); not confirmed as absent. The same applies to SymForce and g2o.
- The GitHub API listed Ceres 2.2.0 with a November 2026 date, which looks wrong; do not cite it as a new release.

## Do any dedicated calibration tools handle closed loops or parallel robots?

### Takeaway
No maintained, general tool for calibrating closed-loop mechanisms was found. The tools examined target serial chains, cameras or six-axis arms.

### Cited Findings
- `robot_calibration` (Apache-2.0, last push 2026-12-13) models chains from a base link to a tip frame, with free joint offsets and free frames, and error blocks that compare chains — [Source](https://github.com/mikeferguson/robot_calibration)
- ROS-Industrial `industrial_calibration` (Apache-2.0, 1.1.0 of 2025-07-31) covers camera and robot calibration; its documentation, as read, does not mention loops — [Source](https://github.com/ros-industrial/industrial_calibration)
- `robot_cal_tools` (Apache-2.0) had its last release, 0.2.1, on 2024-08-13 — [Source](https://github.com/Jmeyer1292/robot_cal_tools)
- Kalibr calibrates multi-camera, camera-IMU, multi-IMU and rolling-shutter systems, not robot mechanisms — [Source](https://raw.githubusercontent.com/ethz-asl/kalibr/master/README.md)
- RoboDK's calibration page says "With RoboDK you can calibrate 6-axis robot arms" and excludes 5- and 7-axis robots; parallel robots are not mentioned — [Source](https://robodk.com/doc/en/Robot-Calibration-Creaform.html)
- OpenSYMORO (MIT) last released in 2014 and needs Python 2.7; "3.* is not supported" — [Source](https://github.com/symoro/symoro)
- Pybotics is an open-source Python kinematics and calibration toolbox based on modified Denavit-Hartenberg parameters (search-result description only) — [Source](https://github.com/aizmeng/pybotics)
- A MATLAB File Exchange entry offers non-parametric calibration for hexapods (title only; code not inspected) — [Source](https://www.mathworks.com/matlabcentral/fileexchange/63278-non-parametric-calibration-of-a-parallel-manipulator-parallel-mechanismn-hexapod-especially)

### Inferences
- `robot_calibration`'s chain-to-chain error could close a loop whose joints are all measured. It does not address unmeasured passive joints.
- Existing tools are more useful as models for measurement handling and data formats than as closed-loop solvers.

### Gaps
- Commercial metrology packages (for example from Hexagon or hexapod manufacturers) were not examined for parallel-robot support.
- GECARO (Khalil and Lemoine, 1999) is described in search results as a geometric calibration package with QR identifiability; the paper could not be opened, so its loop support and availability are unverified.
- Two small 2021 Stewart-platform calibration repositories appeared in a GitHub search but were not inspected.

## What would building our own layer take, and is it justified?

### Takeaway
Yes, build a small closed-loop kinematics layer, but keep an existing engine for tree kinematics and do not write a full backend. Published work validates the core method, and the risk lies in branches, singularities, noise weighting and redundant measurements rather than basic closure.

### Cited Findings

**Precedents**
- Wampler, Hollerbach and Arai (1995) unify serial and closed-chain calibration. Errors are allocated to joints "such that the loop equations are satisfied exactly, which eliminates the issue of equation scaling" — [Source](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- They eliminate unmeasured joints or, where that is impossible, solve them numerically within the iteration, with convergence depending on good initial guesses. Experiments used a modified Stewart platform — [Source](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Hollerbach and Wampler (1996) state that unsensed joints "must be eliminated through kinematic constraints derived from the loop closure equations", and give a calibration index for deciding whether the measurements suffice — [Source](https://www3.nd.edu/~cwample1/Preprints/IJRR96%20Calibration%20Taxonomy.pdf)
- Dastranj and Mattila (2026) combine closure residuals from transform paths, rank-revealing row selection, defect homotopy, implicit differentiation and predictor-corrector tracking. They report agreement with Simscape below 8.5e-10 rad, and predictor-corrector tracking about 45.8 times faster than homotopy at every sample — [Source](https://arxiv.org/abs/2609.11338)
- The same paper requires full column rank in the passive block, gives no global guarantee through singularities or branch boundaries, and notes the rotation logarithm is not unique at pi — [Source](https://arxiv.org/abs/2609.11338)
- The Kangaroo humanoid work augments the constraint Jacobian with passive-joint measurements for initial calibration of its hybrid legs — [Source](https://arxiv.org/abs/2312.04161)

**Stewart platforms: use inverse kinematics where possible**
- For parallel mechanisms the inverse model decouples by chain and has a unique solution, unlike the forward model — [Source](https://pmc.ncbi.nlm.nih.gov/articles/PMC3230999/)
- A 2025 review calls forward-kinematics-based hexapod calibration "unnecessarily complex" and says inverse kinematics does the task "with much ease" — [Source](https://arxiv.org/abs/2510.21854)
- A constraint-equation method for the Gough platform reports a 99% reduction of initial pose error (search-result abstract only) — [Source](https://hal.archives-ouvertes.fr/hal-00907770)

**Pitfalls**
- Ignoring joint-measurement error can bias parameter estimates; joint and end-effector measurements should be weighted by accuracy — [Source](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Constraint rows can be highly redundant: in one study 18 of 18 rows were kept for a Stewart platform, but 16 of 54 for an excavator and 64 of 80 for Kangaroo — [Source](https://arxiv.org/abs/2609.35717)
- Pose errors from joint clearance are not removed by calibration because of their "low repeatability" — [Source](https://homes.m-tech.aau.dk/shb/papers/JMR_SPM-ErrorModeling.pdf)
- A review attributes 8-10% of end-effector error to joint and link flexibility and 0.5-1% to backlash — [Source](https://pmc.ncbi.nlm.nih.gov/articles/PMC3230999/)

### Inferences

**Minimum components**
1. A frame graph: a tree plus loop cuts, each defined by two frames and constrained axes.
2. A loop residual with position and orientation rows, and a safe rotation error away from pi.
3. Jacobians of the residual with respect to active joints, passive joints and placement parameters.
4. Newton closure with a reference posture, adaptive path following and explicit failure reports.
5. Implicit derivatives: `dq_passive/dx = -(dr/dq_passive)^-1 (dr/dx)`.
6. Rank-revealing row selection, for redundant but consistent constraints.
7. Measurement models with covariance: pose, leg length and passive sensors.
8. Identifiability on the stacked, scaled Jacobian, including loop-frame parameters.
9. Tests: finite differences, closed-form four-bar and Stewart cases, branch cases, noisy synthetic calibration, and an independent engine.

**Arguments for building**
- No option examined provides the whole set of features, so some custom code is unavoidable in every option.
- The missing layer is small. Closure and implicit derivatives need only frame placements and Jacobians.
- A narrow interface (frame placement, joint Jacobian, placement-parameter Jacobian) lets Pinocchio, MuJoCo or Drake supply the kinematics.
- It avoids tying results to engine constraint classes that are still changing.

**Arguments against building**
- It takes on maintenance of difficult numerical cases: branch jumps, near-singular postures and redundant rows.
- It overlaps with Pinocchio 4.x, Drake assembly and RoboCompiler, all of which moved in 2026.
- A single-implementation solver can agree with its own mistakes, so cross-engine tests are necessary.
- For the Stewart platform alone, a leg-length residual avoids forward closure altogether. The other mechanisms justify the general layer.

**Challenges to the first draft of the design record, and their outcome**

| Challenge | Outcome in the [record](../../../decisions/closed-loop-calibration.md) |
|---|---|
| A loop weight that nobody can measure is an argument against penalty methods, not against exact equality constraints | Extra unknowns are now rejected for simplicity, and stay the option to reopen |
| A pose-only residual treats measured joints as exact | Joint noise can be propagated (point 12) |
| Requiring as many constraints as passive velocities excludes redundant encoders | A limit of the first version, not of the file format (point 7) |
| Leg lengths should be more than a test | Optional residual and starting point (point 11) |
| The sign of a determinant can miss two crossings between samples | The smallest singular value is checked along the path (point 9) |
| Pinocchio 4.2's constant-length constraint should be evaluated | Not used: older supported versions lack it |

**Own unpublished simulation on noise weighting** (invented 42-parameter Stewart platform, 60 postures, 1 mm nominal errors, 100 trials; held-out position RMS in micrometres; about 1750-1890 before calibration)

| Pose noise / leg noise | Leg-length residual | Pose residual | Pose residual, leg noise propagated |
|---|---|---|---|
| 50 um, 0.1 mrad / 1 um | 19.57 | 17.01 | 17.01 |
| 50 um, 0.1 mrad / 50 um | 27.48 | 27.14 | 26.47 |
| 5 um, 0.01 mrad / 50 um | 18.90 | 20.15 | 18.89 |

Propagating covariance matched the best result in every case. The largest penalty for ignoring leg noise was about 7% held-out and 13% in parameters: worth doing, but not a reason to discard the design.

**Recommendation by option**

| Option | Verdict |
|---|---|
| Existing engine only | No. Use one for tree kinematics; use Drake as an independent check |
| Optimisation / factor-graph library | Not first. Reconsider for redundant sensors, dual arms or trajectory-scale data |
| Dedicated calibration tool | No suitable tool found |
| Small custom closed-loop layer | **Recommended**, with a narrow engine interface and cross-engine tests |

### Gaps
- No reliable effort estimate was found in published sources.
- The design record covers six-axis loops and first-order noise with invented mechanisms, but no real data.
- The Stewart simulation has no joint clearance, flexibility or outliers, and its numbers should not be generalised.
- The PMC review was read only in part, and the origin of its error percentages was not traced.

## How do hard and soft constraints affect calibration accuracy?

### Takeaway
Use hard closure for nominally rigid linkages. A sufficiently stiff soft constraint can give the same estimate, but default simulator softness can add millimetres of posture-dependent error, far above typical calibration targets.

### Cited Findings
- Satisfying loop equations exactly removes the equation-scaling problem; the standard equation-error approach depends on scaling and on which loop equations are chosen — [Source](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- MuJoCo equality constraints are regularised, so load produces a nonzero residual, with stiffness set by solver parameters — [Source](https://mujoco.readthedocs.io/en/stable/computation/index.html)
- In a dynamics comparison against a hard-constraint reference, MuJoCo 3.14's maximum acceleration discrepancies were about 4e5 times (Stewart) and 5e4 times (excavator) those of a hard-constraint method; the authors note that MuJoCo uses regularised equalities. These are acceleration results, not calibration errors — [Source](https://arxiv.org/abs/2609.35717)
- GTSAM documents both penalty and augmented Lagrangian methods for equality constraints — [Source](https://github.com/borglab/gtsam/blob/develop/gtsam/constrained/constrained.md)
- Clearance errors have low repeatability and need separate treatment from calibratable geometric errors — [Source](https://homes.m-tech.aau.dk/shb/papers/JMR_SPM-ErrorModeling.pdf)

### Inferences
- "Soft" means three different things. A *simulator compliance* shifts the posture with load. An *optimisation penalty* trades closure against measurement fit. A *physical compliance model* represents real play or flexibility. Only the third is a reason to accept an open loop in the final model.
- Own unpublished check, MuJoCo 4.2.0 planar four-bar under gravity: the steady loop gap was 10.0 mm with default settings and 0.0016 mm with stiff settings (`solref` 0.004, `solimp` 0.9999). The gap was the same for 1 kg and 10 kg links. The default is unsuitable for calibration, but the error is tunable.
- Own unpublished check, penalty weight on a four-bar calibration (40 postures, 50 um noise, 60 trials), parameter RMS in micrometres:

| Assumed loop error | Parameter RMS |
|---|---|
| Hard constraint | 742.4 |
| 500 um (too loose) | 777.0 |
| 50 um | 740.9 |
| 5 um | 742.3 |
| 0.5 um and 0.05 um | 742.4 |
| 0.0005 um | 429.6 (discard: probably an early stop from ill-conditioning) |

- A moderately stiff penalty therefore reproduced the hard result; a loose one cost about 5% here. The high RMS overall reflects weakly observable parameters. Hard closure's main advantage is removing a tuning choice, not automatically better accuracy.
- With real clearance, a hard model pushes the misfit into geometric parameters or residuals. Report the residual against the expected noise, and add a measured clearance or flexibility variance only when that check fails.

### Gaps
- No published direct comparison of hard and soft loop closure for geometric calibration was found.
- The experiments simulate no clearance or model mismatch, which is where soft formulations are most likely to help.
- Convergence of the 0.0005 um case was not checked, so its explanation is a hypothesis.
