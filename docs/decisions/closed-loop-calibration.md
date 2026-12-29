# Decision: Geometric calibration of robots with closed kinematic loops

- Status: Accepted (2026-12-27, by maintainer approval of
  [PR #333](https://github.com/thanhndv212/figaroh-plus/pull/333)). The maintainer approved production
  on 2026-12-27 after reviewing the [prototype results](#prototype)
  ([PR #334](https://github.com/thanhndv212/figaroh-plus/pull/334)).
- Date: 2026-12-27
- Issue: [#299](https://github.com/thanhndv212/figaroh-plus/issues/299)
  (package F4 of the
  [delivery plan](../plans/identification-calibration-delivery.md#field-request-packages-f1f6),
  planned for 1.6.0).
- Supersedes / superseded by: None. Extends
  [calibration-estimation-methods.md](calibration-estimation-methods.md) and
  [data-result-contract.md](data-result-contract.md).
- Research: [published methods and software](../development/research/closed-loop-calibration/README.md).

Acceptance settles the design that the prototype tests. It is not
the go decision for production code, which has its own criteria
([below](#go-decision)).

## Context

Calibration handles one open chain from `base_frame` to `tool_frame`, with
every joint angle known. A platform on legs, a four-bar linkage or an arm with
a parallelogram has passive joints that nobody measures, and geometric errors
on several branches.

What the code does today (`devel` `0b65a3b`):

- `calib_config["actJoint_idx"]` has two meanings: the joints read from the
  data file (`load_data`) and the joints whose placement errors are estimated
  (`calc_updated_fkm`). With loops these are different sets.
- `load_data` stores a full configuration per posture in `q_measured`. Joints
  that are not active keep their value from `q0`.
- `configure()` selects parameters from `measurement_jacobian()` at the
  measured postures. The default is a finite difference of the measured pose,
  so it does not assume an open chain.
- `structural` instead calls `calculate_base_kinematics_regressor()`, which
  uses the regressor of one open chain, at random joint configurations when
  asked. Random values do not close a loop.

## Evidence

[`closed_loop_formulation.py`](../development/spikes/closed_loop_formulation.py)
checks the formulation on two invented mechanisms: a platform on six legs and
a planar four-bar. It is separate from the library and is not the prototype.
Results are the same on Pinocchio 3.7.0 and 4.1.0, except where stated.

| Question | Result |
|---|---|
| Can the passive joints be solved at each posture? | Yes. The platform has 18 passive velocities and 18 independent loop equations. |
| Is the derivative through the loops right? | It agrees with finite differences within 5e-10, and took about 0.02 s instead of 0.6 s for 24 postures and 42 parameters. |
| Are the parameters recovered (platform, no noise)? | All 42, within 1e-14 m. The fit agrees with the direct leg-length formula within 1e-12 m. |
| Do free base and marker frames add information? | No: rank 42 of 54, as #299 reports. |
| Does the motion range matter? | At a third of the range the condition number rises from about 640 to 6100. |
| Is a planar loop closed by a 3D point constraint? | Not with real errors: 1 mm along the joint axes makes it impossible to close. With only x and y constrained it closes. |
| Is one Newton solve from a reference posture enough? | No. Over a full crank turn of the four-bar, 31 of 181 postures ended in the other assembly and 41 did not converge in 30 iterations. Following a path of 20 steps, all 181 were right. |
| Can a singular posture be seen? | Yes. For a parallelogram, the ratio of the smallest to the largest singular value falls from 0.35 at 1 rad to 0 when flat. |

One result differs between versions. On 4.1.0, `getConstraintsJacobian()` needs
a call to `RigidConstraintModel.calc()` first, and 3.7.0 has no such method.
Without the call, 4.1.0 returns wrong values (up to 0.83 off) without an error,
and the matrix still has the expected rank of 18. A rank check, like the one in
#299, does not detect this.

### Rigid loops and coupled joints

[`closed_loop_universal_legs.py`](../development/spikes/closed_loop_universal_legs.py)
checks the harder loop type: legs with a universal joint at both ends, driven by
a screw whose rod turns. It needs rigid (6D) loops and a joint whose reading
depends on a passive joint. Everything in it is invented: dimensions, 5 mm lead,
10 mm joint offsets and noise. Results are the same on 3.7.0, 4.1.0 and 4.2.0.

| Question | Result |
|---|---|
| Must the rod's rotation be in the model? | Yes. With it there are 36 loop equations for 36 passive velocities. Without it the platform cannot move at all. |
| Do rigid loops work? | Yes. Derivatives agree with finite differences within 1e-9, and all 42 parameters are recovered without noise. |
| Does the rotation matter? | The rods turn by -37 to 61 degrees, which is 1.4 mm of length. If only the motor is read and this is ignored, 0.20 mm of error remains on held-out postures. Modelled, none does. |
| Can offset joint axes be ignored? | No. Treating 10 mm offsets as zero leaves 0.57 mm, and moves parameters by up to 12 mm. |
| Does noise on the measured joints matter? | Only when the pose is measured about as well. With 0.1 mm and 0.5 mrad of pose noise, propagating 5 µm of leg noise changes nothing, and 50 µm improves held-out error by 1%. With a pose ten times more accurate, the gain is 20%. |
| Can the pose measurement find screw lead errors? | Not well when it is noisy. All 48 parameters (with one gain per leg) are identifiable, but at 0.1 mm and 0.5 mrad a gain is known to 0.04%, or 0.12 mm over 300 mm. |

`pin.Jlog3` returned NaN for one rotation of 2.3e-8 rad, on all three versions.
Newton passes through such angles as a rigid loop closes, so the solver needs
its own series near zero.

### Prototype

[`closed_loop_calibrator.py`](../development/spikes/closed_loop_calibrator.py) is
one `BaseCalibration` subclass, with no library changes.
[`closed_loop_prototype.py`](../development/spikes/closed_loop_prototype.py) runs
it on four invented mechanisms: a six-leg platform with ball joints, one with
offset universal joints and turning rods, a four-bar, and a serial chain with a
loop inside it. A fifth, the universal platform with intersecting axes, is only
for the direct formula. The simulated errors have a standard deviation of 2 mm
and 2 mrad, the pose noise is 0.1 mm and 0.3 mrad, and the joint noise 0.05 mm or
0.05 mrad. There are 40 postures to fit and 30 held out.

| Criterion ([below](#go-decision)) | Result |
|---|---|
| 1. Direct formula | Met. All 42 parameters are recovered on both platforms within 1e-14, by an exact-Jacobian fit and by the library's `solve()`. The direct formula agrees within 6e-15 with ball joints and with intersecting axes. The four-bar has 14 identifiable parameters of 24 candidates and the serial chain 25 of 54, recovered within 1e-13. |
| 2. Reports by row | Met with the thresholds of point 9. On each mechanism, 8 singular, 8 non-closing and 8 other-assembly postures were mixed with 40 regular ones. All were reported and no regular one was, with 2 and with 5 mm errors. With 10 mm errors, one other-assembly posture of the serial chain was missed. |
| 3. Three versions | Met. 3.7.0, 4.1.0 and 4.2.0 differ by at most 8e-14 without noise and 3e-7 with it, and give the same reports. |
| 4. Noise | Met. Results are in the next table. |
| 5. One code path | Met. The calibrator has no code for any one mechanism. |
| 6. Loops during the fit | Met, after revising points 9 and 10. All of 5 simulated robots per mechanism were recovered with errors of 2, 5 and 10 mm. At 20 mm, 4 of 5 were on the serial chain and 5 of 5 elsewhere. |

| Mechanism | Held-out position error, before → after | Std of normalised errors (draws) | Same, joint noise ignored |
|---|---|---|---|
| Ball platform | 9.55 → 0.142 mm | 0.967 (60) | 1.199 |
| Universal platform | 9.47 → 0.142 mm | 0.968 (60) | 1.196 |
| Four-bar | 3.36 → 0.027 mm | 1.030 (200) | 1.020 |
| Serial chain with a loop | 18.91 → 0.073 mm | 1.009 (200) | 1.070 |

The errors after are for one draw of the `structural` fit, against the noise-free
pose. They were lower than before in every draw. `map` and `excitation` give
similar values. On the platforms, ignoring the joint noise makes the reported
uncertainties about 20% too small, so point 12 is needed for the criterion there.

What the prototype taught us:

- **Regular postures must be well away from singular ones.** With some at a tenth
  of the reference singular value, even the noise-free fit of the serial chain
  went to a wrong minimum.
- **Some trial steps cannot close a loop** although the start and the solution
  do. Rejecting the step is enough: up to 16 steps were rejected in fits that
  then recovered the parameters.
- **A free fit can stop in a wrong minimum** (one serial chain at 5 mm). Starting
  it from a fit held near the nominal model avoided this.
- **Some nominal models cannot reach the measured joint values at all** with
  errors of 10 mm or more. Such robots were replaced in the test, and counted.
- **Passive-joint offsets give derivative columns of rounding noise.** The
  selection normalises columns, so it took them for real parameters.

## Decision

The solver knows joints, frames, loops and measurements, never a kind of robot.
A leg, a delta's rods, a parallelogram and an ankle linkage in a humanoid are
all described by the same configuration. Six-leg platforms come first because
they have an independent formula to check against, not because the design is
for them.

1. **Solve the passive joints at each posture.** For given parameters, Newton's
   method moves the passive joints until every loop closes. The measured pose
   then follows from the usual forward kinematics. The estimated parameters stay
   the same kind as for an open chain, and the loop error is never traded against
   measurement error.
2. **Derivatives from the implicit function theorem.** With loop error
   `r(q_p, x) = 0`, the passive joints move by `dq_p/dx = -(dr/dq_p)^-1 dr/dx`.
   This gives `measurement_jacobian()`, used for selection and uncertainty.
3. **Loops are built from frames.** Loop errors and derivatives use frame
   placements, frame Jacobians and `computeFrameKinematicRegressor`. These
   behave the same in every tested version. `RigidConstraintModel` and the
   constraint classes of Pinocchio 4 are not used in the library; the tests
   compare against `RigidConstraintModel`, calling `calc()` where it exists.
4. **A loop is two frames and the axes it constrains.** The robot stays a tree
   (URDF), cut once per loop. The axes are expressed in `frame_a`. The user
   states them, because a planar linkage must not constrain its out-of-plane
   direction.

   ```yaml
   tasks:
     calibration:
       joints:
         active_joints: [crank]        # the measured joints
       kinematics:
         closed_loops:
           reference_posture: {crank: 1.0, coupler: -0.55, rocker: 1.30}
           loops:
             - {name: bar, frame_a: rocker_tip, frame_b: coupler_tip, axes: [x, y]}
   ```

   `axes` accepts `x, y, z` and, for a rigid connection, `rx, ry, rz`. Key names
   can still change in the prototype. Without `closed_loops`, nothing changes.
5. **Measured and estimated joints are separated.** With loops,
   `active_joints` names the measured joints and is required; an unknown name is
   an error. Errors are estimated on every joint of the chain and of the loops,
   except a floating platform joint, which has no fixed geometry. A new
   internal list holds them, so `actJoint_idx` keeps its present meaning for open
   chains.
6. **Loop frames have parameters.** Where a leg meets the platform is not a
   joint placement. Each loop adds position errors, and rotation errors for a
   rigid connection, at both frames: `d_px_loop_a_<loop>`, `d_px_loop_b_<loop>`
   and so on, matched by exact name. The existing `translation` and `rotation`
   prior groups already understand these names.
   `closed_loops.parameters` may list the candidates by name; the default is all
   of them. The 42 parameters of #299 are such a list: they assume ideal
   universal joints. With every joint placement and loop frame as candidates,
   the same platform has 48 identifiable parameters.
7. **Every mechanism must be solvable, not only consistent.** The number of
   constrained axes must equal the number of passive velocities, with full rank
   at the reference posture. Anything else is refused with the two numbers:
   - too few equations: a passive joint can move freely, such as a leg between
     two ball joints spinning about its own axis. The user fixes it in the model.
     A rod between two universal joints is different: its spin is needed and is
     closed by a rigid loop;
   - too many: the measured joints are redundant, or an axis is constrained that
     should not be.

   Refusing redundant sensors is a limit of the first version, not of the file
   format: the measured joints and the constrained axes are listed separately,
   so a later version can accept more equations than unknowns.
8. **The reference posture selects the assembly.** It is required, and must
   nearly close. When data are loaded, each posture is reached from it by
   following a path of the measured joints in small steps. The result is stored
   in `q_measured` and is the start for every later solve. It does not depend on
   the order of the postures, and cross-validation folds slice it like any
   other row.
9. **Problems are reported by data row.** A posture that does not close, a
   change of sign of `det(dr/dq_p)` along the path (another assembly), and a
   nearly singular posture are errors that name the CSV rows. A determinant can
   change sign twice between two steps, so the smallest singular value of the
   Jacobian, scaled for units, is checked along the whole path and the steps
   shorten when it falls. The user removes
   them with `del_list`; they are never dropped silently. The report gives
   the worst loop error, the smallest singular-value ratio and the condition
   number of the estimated parameters.

   *Thresholds, from the prototype.* A posture is nearly singular when the
   smallest singular value on its path is below 0.2 of the reference posture's.
   Regular postures stayed above 0.33 and singular ones below 0.031. A measured
   pose is in another assembly, or wrong, when it is more than 5 times further
   from the model than the expected errors explain. If the median posture is
   itself further than expected, the limit grows with it. Other assemblies were
   at 8 times or more, and regular postures at 1.5 or less with errors of the
   expected size.

   *During the fit*, a trial step that cannot close a loop is rejected and a
   shorter one is tried. The fit fails, naming the rows, only if a loop does not
   close at the start or at the solution. The number of rejected steps is
   reported.
10. **Estimation methods.** `excitation`, `map`, `map_cv` and `cv_subset` work
    through `measurement_jacobian()`. With loops, `structural` means a free fit
    of the parameters that are identifiable at the measured postures, not at
    random ones. It starts from a fit held near the nominal model by the
    priors. With loops, `dependency_tol` defaults to 1e-4 instead of 1e-7, which
    kept a combination on the serial chain that noise leaves uncertain by 0.35 rad,
    and columns below 1e-9 of the largest are treated as zero. Corrections spread over the joints by
    `redistribute_parameters()` and URDF export are refused, since a URDF cannot
    describe the loop. The result is a parameter file.
11. **A distance between two points is an optional residual.** Where a measured
    or known length joins two ball centres, `length = |p_a - p_b| - offset` needs
    no loop solve. It covers platform legs and, with a constant length, delta
    rods. It checks the general solver, can start the fit, and can be chosen as
    the residual when the full pose is measured. It minimises length error rather
    than pose error, so with noise the two fits are not expected to be equal.
    With offset joint axes it is only a starting point.
12. **Noise of the measured joints can be propagated.** Given a standard
    deviation for them, each posture's pose covariance gains `J_m S_m J_m^T`,
    where `J_m` is the closed-loop derivative of the pose by the measured
    joints. The default is no joint noise, as today. This matters when the pose
    is measured about as well as the joints.
13. **A measured joint may have a small transmission model.** All parts are
    optional, and apply to any measured joint:
    - *coupling:* a known signed ratio to another joint,
      `q = reading + k * q_other`, inside the loop solver. A screw whose rod
      turns has `k = lead / 2 pi`. It adds no parameter;
    - *correction:* the user may supply corrected readings, for example from a
      table of lead errors. The library does not fit periodic errors;
    - *gain:* one optional factor per joint, off by default.

    When a joint has a sensor on the motor and one on the output, the output
    sensor is the measured joint and needs no coupling. The other is not a second
    measurement in the fit; the difference between them shows transmission
    errors directly.

**Unsupported, refused with a message:** joint compliance and payloads with
loops, redundant measured joints, and a loop without an external pose
measurement. This leaves out two arms holding one object, which #299 mentions:
all joints are measured, so the loop error is itself the measurement and needs
its own noise model. Eye-hand calibration with loops is refused until tested.

### Maintainer decisions (2026-12-27)

1. **Two arms holding one object** are left out of 1.6.0.
2. **`structural` with loops** is a free fit of the parameters identifiable at
   the measured postures, as in point 10.

## Alternatives and consequences

- *Loop errors and passive joints as extra residuals and unknowns.* Rejected
  for now, for simplicity. The platform would have 18 to 36 more unknowns per
  posture, and the identifiability tools expect one dense Jacobian. A penalty
  would also need a weight that nobody can measure; an exact equality
  constraint would not.
  Cross-validation would also need the passive joints of postures it did not
  fit. It does handle redundant measurements and two arms, so it is the option
  to reopen for those.
- *Pinocchio's constraint classes.* Rejected: the supported versions need
  different calls, and a missing one gives wrong numbers without an error.
- *Reading loops from MJCF or SDF.* Deferred. Pinocchio reads SDF loops since
  3.0.0 and MJCF `connect` since 3.3.0, but the constraint types differ between
  versions and URDF has no loops. It can later fill the same description.
- *Pinocchio 4.2.0's constant-length constraint.* Not used: it suits rods, but
  the older supported versions do not have it.
- *Another engine.* Rejected: Drake, MuJoCo, RBDL and others were compared, and
  none was found to give exact closure, choice of assembly, derivatives of the
  closed posture by geometry, and identifiability together. MuJoCo's loop
  constraints are soft. Drake is useful as an independent check. The solver
  needs only frame placements, joint Jacobians and placement Jacobians, so the
  engine can still be replaced.
- *Always a 3D point or a 6D constraint*, as in #299. Rejected: a planar loop
  cannot then be calibrated once it has out-of-plane errors.
- *Starting each posture from the previous one.* Rejected: the assembly found
  would depend on the order of the rows and on which are left out of a fold.
- *Only the direct leg-length formula.* Rejected: it covers platforms with
  measured legs and nothing else.

**Cost.** Each evaluation solves a small nonlinear system per posture. The
user must give a cut tree, a reference posture and the constrained axes. A
planar loop hides its out-of-plane errors: they are not constrained, and appear
only if they move the measured pose.

## Validation and implementation

### Go decision

The prototype runs on the six-leg platform, with ball joints and with offset
universal joints and turning rods, on the four-bar, and on a serial chain with
a loop inside it, as in a humanoid's leg, through one calibrator subclass and without changes to the library. Production work starts only if all
of these hold, on Pinocchio 3.7.0, 4.1.0 and 4.2.0:

1. **Direct formula:** without noise, the 42 parameters are recovered on both
   platforms, and agree with the direct leg-length formula to solver tolerance
   where joint axes intersect.
2. **Singular and other-assembly postures:** inserted ones are all reported by
   row, and no regular posture is. The prototype proposes the threshold.
3. **Same result on all three versions**, to solver tolerance.
4. **Noise,** on the pose and on the legs: errors on held-out postures are lower after calibration than
   before, and normalised parameter errors over repeated draws have a standard
   deviation between 0.9 and 1.1, as required for #297.
5. **One code path:** the platforms, the four-bar and a serial chain with a loop
   inside it differ only in their model and configuration. No code depends on
   the mechanism.
6. **Loops during the fit:** they keep closing from nominal errors of realistic
   size. If not, the rule in point 9 must be revised before the go decision.

All of these use invented mechanisms, so anyone can repeat them. Private data can
be used to try the calibrator, but no criterion depends on it, and neither the
data nor what it describes goes into this repository.

A no-go, or a prototype that is late, does not hold the next release: 1.7.0's
content then ships as 1.6.0.

### Production

Production proceeds in four separate pull requests.

1. loop solver and derivatives, with tests, unused by calibration;
2. configuration, data loading and row errors;
3. parameters, selection and `structural`;
4. report, parameter file and user documentation.

*Status on 2026-12-29.* All four steps are written. A configuration with
`closed_loops` can be fitted with every estimation method. Step 3 also added the
three parts that need the derivatives by the parameters: the check that a
measured pose belongs to the assembly (point 9), the joint noise (point 12,
`closed_loops.joint_noise_std`) and `closed_loops.parameters` (point 6).
`calc_updated_fkm()`, optimal calibration, `redistribute_parameters()` and
`joint_corrections()` refuse closed loops. The user documentation is
[Robots with closed loops](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/source/concepts/closed_loops.md).

*Choices made in step 3.*

- With loops, `structural` selects on the measured postures, because random ones
  do not close. Load the data before `create_param_list()`; `initialize()` does.
- The unknown frames are fitted once, when the data are loaded. Selection and the
  fit start from them. When only positions are measured and the marker is taken
  to be at the last joint, that joint's rotation has no effect, and the parameter
  was wrongly dropped.
- The standard deviations of the poses stay in the units of `cost_function`, so
  the joint noise goes through its derivative. This needs
  `estimation.noise_std: per_posture`, and is refused if the calibrator sets its
  own `noise_rotation`.
- `cost_function` must return the measurement residuals only. Extra rows are
  refused: use priors.

*Choices made in step 4.*

- The parameter file (`figaroh.tools.closed_loop_export`) holds complete
  placements, not corrections, so loading it twice is safe. Rotations are
  quaternions: roll, pitch and yaw lose precision near a pitch of 90 degrees.
- It lists every joint and frame that carries the marker or a loop, fitted or
  not. The base and tool frames of the measurement setup are kept apart.
- The report gives the values of point 9 at the fitted parameters: the largest
  loop error, the least regular posture and the number of rejected trial steps.
  It warns about a posture that is nearly singular or in another assembly.

*Reference posture.* The limit on singular postures is relative to the reference,
so a reference that is itself nearly singular hides them. Loading the data warns
when a typical posture is more than 5 times (1 / 0.2) as regular as the
reference. The condition number at the reference cannot tell: it is 1/27 on a
healthy platform and 1/14 on a four-bar that is almost flat. On the invented
mechanisms a typical posture is 0.90 to 0.99 times as regular as the reference,
and 7.5 times for that four-bar.

The prototype had to work around the library in three places: the candidates of
`create_param_list()`, the forward kinematics of the validation metrics, and the
Jacobian of `solve()`. Step 3 opened them for closed loops only. Open chains
keep their code: 20 synthetic fits (five methods, two cost functions, with and
without an outlier) are identical to the last bit before and after step 3.

The acceptance criteria are those of #299. Open-chain results must be
numerically unchanged at every step.

**Pairing check:** `figaroh-examples` `a91a6e3` was searched for loops,
parallelograms, four-bars, Stewart platforms, passive joints and constraint
models. Only gripper `mimic` joints were found, and they are not on a calibrated
chain. No example is affected, so no paired issue is needed.

### Not verified yet

- Any real mechanism or data set.
- Delta robots.
- Several markers.
- The gain per measured joint of point 13.
- An installation of FIGAROH with Pinocchio 4.2.0: `ndcurves` had no build for it
  on 2026-12-27, so that version was tested with a placeholder for `ndcurves`.
