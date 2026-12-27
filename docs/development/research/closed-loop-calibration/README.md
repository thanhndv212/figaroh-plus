# Research: calibration of robots with closed loops

- Date: 2026-12-27. Versions and activity are as of that date.
- Issue: [#299](https://github.com/thanhndv212/figaroh-plus/issues/299)
- Used by: the [design record](../../../decisions/closed-loop-calibration.md), which owns the decisions.

This report covers published methods for platforms, delta robots, linkages and
humanoids, and the software that could support them. Detailed notes, with the
source and evidence level of each claim:

- [Calibration of Stewart/Gough platforms](stewart-platforms.md)
- [General methods, deltas and humanoids](general-methods.md)
- [Pinocchio's support for closed loops](pinocchio.md)
- [Other engines, optimisers and tools](backends.md)

## Where to start reading

1. [Wampler, Hollerbach and Arai 1995](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf):
   the general method, for any mechanism with loops.
2. [Besnard and Khalil 2001](https://hal.science/hal-00401752/document): what
   each kind of measurement can identify on a six-leg platform.
3. [Moser, Gordon and Petruska 2021](https://www.mdpi.com/2218-6581/10/4/124):
   passive joints solved at every posture, the closest to the FIGAROH design.
4. [Hollerbach and Wampler 1996](https://www3.nd.edu/~cwample1/Preprints/IJRR96%20Calibration%20Taxonomy.pdf):
   a classification of calibration methods, and the effect of input noise.

## Summary

**Keep Pinocchio for the tree kinematics and build a small closed-loop layer on top of it. Do not switch engines, and do not write a full backend.** No engine examined was found to document all four things calibration needs: exact loop closure, control of the assembly branch, derivatives of the closed posture with respect to geometry, and identifiability analysis. Some custom code is therefore needed in every case. Drake is the strongest alternative and is best used as an independent check. For a six-leg Stewart platform, established practice measures the full platform pose and fits 42 geometric parameters. When legs are screws, errors outside those 42 (lead, rod rotation, heat, load) can then set the accuracy. The same formulation extends to delta robots and humanoid linkages, but published work is thin there: no hardware calibration of a humanoid's ankle, knee or waist linkage was found. The evidence supports the core of the FIGAROH design. The changes it suggested are now in the design record.

**How to read the evidence.** Unmarked claims come from passages read in the paper, documentation or source code. *(abstract)* and *(via review)* mark weaker reading; claims seen only in search snippets are left out. *(research check)* marks numerical tests run for this report on small invented models; their scripts are not published. *(inference)* marks reasoning from the sources.

## For a Stewart platform, the measurement decides what can be identified

The standard model has seven parameters per leg: three for the base joint centre, three for the platform joint centre and one length offset, **42 in total** ([Rauf and Ryu 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)). Models with 132 to 138 parameters exist, but no experiment was found that identifies such a set from measured poses. How many of the 42 can be recovered depends on the instrument ([Besnard and Khalil 2001](https://hal.science/hal-00401752/document)):

| Measurement | Identifiable | Condition number | What is lost |
|---|---|---|---|
| Full pose | 42 | ~350 | Nothing |
| Position of one platform point | 39 | ~2000 | Tool orientation (3) |
| Two inclinometers | 36 in the source; 35 in our check | ~2000 | Base position and heading (4), tool origin (3) |
| Locked joints, or passive-joint angle sensors | 29–30 | ~350–7500 | Base and tool frames (12), sometimes one more |

Research checks on other synthetic platforms reproduced 42, 39 and 30. The inclinometer row is inconsistent in the source: seven lost parameters leave 35, not 36. A check made for this report gives 35 for tilt only and 36 for full orientation. The extra one may be the angle between the inclinometer axes, which the source also models *(inference)*.

**Residual choice.** With a full pose, the literature favours comparing measured and computed leg lengths. This avoids forward kinematics and separates by leg; Zhuang, Yan and Masory confirmed it experimentally *(abstract)* ([1998](https://doi.org/10.1002/(sici)1097-4563(199807)15:7%3C395::aid-rob2%3E3.0.co;2-h)). A recent review calls the forward-kinematics route "unnecessarily complex" ([Karmakar and Turner](https://arxiv.org/abs/2510.21854)). That is an argument about simplicity, not accuracy. Position-only data cannot feed the inverse model, so a forward or pose residual is then required ([Besnard and Khalil 2001](https://hal.science/hal-00401752/document)). FIGAROH's pose residual is thus the more general choice, and leg lengths are the convenient special case.

**Noise matters more than the residual.** Ordinary least squares treats its inputs as exact, and input noise biases the estimate ([Hollerbach and Wampler 1996](https://www3.nd.edu/~cwample1/Preprints/IJRR96%20Calibration%20Taxonomy.pdf)). The reference solution remains the implicit loop method of Wampler, Hollerbach and Arai. It gives every sensor and parameter a variance, closes the loops exactly and tests the fit with a chi-square value ([1995](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)). A research check on an invented platform (60 postures, 100 trials) shows the practical effect as held-out position RMS in micrometres:

| Pose noise / leg noise | Leg-length residual | Pose residual | Pose residual with leg noise propagated |
|---|---|---|---|
| 50 µm, 0.1 mrad / 1 µm | 19.57 | 17.01 | **17.01** |
| 50 µm, 0.1 mrad / 50 µm | 27.48 | 27.14 | **26.47** |
| 5 µm, 0.01 mrad / 50 µm | 18.90 | 20.15 | **18.89** |

Neither plain residual wins everywhere. Propagating the leg noise matched the best result each time, though the gain was at most about 7% on held-out error. The simulation has no clearance or flexibility, so its numbers should not be generalised.

**Postures.** Use postures spread to the edges of the leg-length range. Selecting them there divided the effect of noise by 10 to 15 in simulation *(abstract)* ([Daney 2002](https://hal.science/hal-00990067)). In a research check, shrinking the motion from ±100 mm and ±20° to ±30 mm and ±5° raised the condition number from about 350 to 4200. A reasonable plan is 40–60 selected postures plus 15–20 held out *(inference)*. No controlled hexapod experiment comparing random and optimised postures was read.

**Accuracy to expect.** Reported results depend heavily on instrument, load and validation, so they are not a ranking. One platform with six added measuring legs went from 3.924 mm to 0.073 mm with least squares at no load. The same fit gave 0.385 mm under 40 kg ([Ren et al. 2025](https://www.journals.pan.pl/Content/136210)). A laser-tracker study reports a maximum error of 65 µm after factory calibration *(abstract)* ([Hansen et al. 2019](https://doi.org/10.1115/detc2019-98137)). The review advises an instrument 5 to 10 times more accurate than the target ([Karmakar and Turner](https://arxiv.org/abs/2510.21854)).

### Screw-driven legs add errors that motor encoders cannot see

This applies to legs with ball or lead screws whose position is read at the motor. If a linear scale measures joint-to-joint length, lead and rod-rotation errors largely disappear.

**Lead.** One length gain per leg covers the mean lead error, as in a NASA-funded patent ([US10962166B1](https://patents.google.com/patent/US10962166B1/en)). A 0.01% error over 200 mm of travel is 20 µm. In a research check, the six gains were identifiable from any metric external measurement, giving 48 parameters with almost unchanged conditioning. Periodic lead error is usually corrected separately. The hexapod maker Symetrie uses interferometer tables for each actuator, and says actuator-level calibration can improve accuracy by a factor of five ([Noire et al. 2024](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)).

**Rod rotation.** When both leg ends are universal joints and nothing stops the rod turning in its nut, platform motion turns the screw and **changes the leg length with no motor motion**. The AMiBA telescope corrects this from the kinematic twist angle and the pitch ([Koch et al. 2009](https://arxiv.org/pdf/0902.2335)); a second hexapod team describes the same effect ([Pal et al.](https://arxiv.org/pdf/1601.02396)). With a 5 mm lead it is 14 µm per degree, or 0.28 mm at 20° *(inference)*. Because the lead is known, it is a correction and adds no parameter.

**Heat and load.** A 250 mm stroke leg drifted by up to 7.81 µm. A linear model with one thermocouple per leg reduced this to 1.28 µm ([Robert et al.](https://arxiv.org/pdf/2603.07141)). One spring per leg cut the vertical error from compliance from 13.5 to 2.2 µm RMS on a precision hexapod ([Kalas et al. 2018](https://hal.science/hal-02025724/document)). Backlash must be measured first, because calibration cannot improve on repeatability.

Work since 2018 mostly adds layers to the geometric fit: learned residuals, thermal and stiffness models, and recalibration under load. Those layers belong after a physical 42- or 48-parameter fit has been checked on held-out postures.

## Deltas and humanoids fit the same equations, with less proof

All these mechanisms share one problem: fit the measurements, with parameter priors, while the loops stay closed. Methods differ mainly in how they treat unmeasured passive joints. They can be eliminated by hand, solved at each posture and differentiated, projected out, or kept as unknowns. At a regular posture, with the same noise model, solving, projecting and block elimination give the same first-order step *(inference)*. **The choice is about software structure and robustness, not theory.** The closest hardware precedent for solving at each posture is Moser, Gordon and Petruska. They re-solve the passive joints at every forward-kinematics call and reached **91.1 µm RMS** on a hybrid arm measured with a laser tracker ([2021](https://www.mdpi.com/2218-6581/10/4/124)).

**Delta robots.** The reference models have 54 parameters, or 24 if the parallelograms are assumed ideal *(via review)* ([Actuators 2024](https://www.mdpi.com/2076-0825/13/6/219)). In the same study's simulation of the 54-parameter model, eight parameters per chain remained identifiable, which also makes 24. Start with offsets and base placement, use 24 with position data, and go to 54 only with orientation data *(inference)*. The best-known result, position error divided by 12.3, comes from a measuring machine *(via review)* ([Hayes review](https://carleton.ca/johnhayes/wp-content/uploads/sites/237/Advances-Kin-Cal.pdf)). Model each parallelogram as two separate rods, or the parasitic platform rotation vanishes from the model. By our count, six rods with their spin fixed give 18 passive velocities and 18 point equations, the same as the Stewart case *(inference)*. The design should therefore accept a delta.

**Humanoids.** Here "closed loop" means two different things. Contact loops (both feet on the ground, a hand on a table) close temporarily around a serial model, and these are what published calibrations use. On the AGIBOT A2 and A3, for example, double support is used to estimate leg offsets, with each leg modelled as a serial chain ([Lu et al. 2026](https://arxiv.org/abs/2609.02306)). Linkage loops (rods and cranks in ankles and knees) are permanent. About six targeted searches found **no hardware calibration of humanoid linkage geometry**. That is absence of evidence from a limited search; manufacturers may do it without publishing.

The nearest precedent is a five-axis arm with a parallelogram and a wrist driven by two rod chains, similar to many humanoid ankles. Position error fell from 2.199 to 0.658 mm *(abstract and partial text)* ([Actuators 2025](https://www.mdpi.com/2076-0825/14/12/577)). For a two-motor ankle, motor encoders alone carry no surplus information. Self-calibration needs joint-side encoders or a measured foot orientation, and at least one known length, because angles alone cannot reveal scale *(inference)*.

**Planar loops are the hard modelling case.** Once axis errors leave the plane, four revolute joints generally cannot close in 3D. The options are to constrain only the in-plane equations, to model the real spherical rod ends, or to add compliance. No agreed treatment was found for general robots with tree and loops, so FIGAROH's choice of user-stated axes is reasonable, not established practice.

## Pinocchio supplies the factors; no engine supplies the solution

Closed-loop calibration needs two derivatives of the loop error, one with respect to passive joints and one with respect to geometry, followed by a linear solve. **Pinocchio already gives both main factors** through frame Jacobians and `computeFrameKinematicRegressor`. In research checks, the regressor matched finite differences within 3e-10 on 3.7.0, 4.1.0 and 4.2.0. The resulting passive-joint sensitivity matched a CasADi derivation to 9e-16 on 3.7.0 and 4.2.0. The regressor omits the loop frame's own placement, which needs a small extra block.

The rest was not found in Pinocchio: a passive-joint solver, branch tracking, singularity checks or closure sensitivity to geometry. Its loop features mainly serve dynamics. A request for solving all joints from one under constraints has been open since December 2024 ([issue #2527](https://github.com/stack-of-tasks/pinocchio/issues/2527)). Version 3 offers only 3D and 6D loop constraints, and version 4.2.0 has no axis selection either ([constraint collection](https://github.com/stack-of-tasks/pinocchio/blob/devel/include/pinocchio/src/constraints/constraint-collection-default.hxx)). Version 4.x also needs `calc()` before the constraint Jacobian. A research check confirmed that omitting it still gives silently wrong, full-rank matrices in 4.2.0. The Gepetto [toolbox-parallel-robots](https://github.com/Gepetto/toolbox-parallel-robots) is the closest add-on, but it has no geometric derivatives and prompts for keyboard input when its solver fails. Use its companion [models](https://github.com/Gepetto/example-parallel-robots) as test cases.

| Option | What it offers | What is missing | Verdict |
|---|---|---|---|
| **Pinocchio + own layer** | Tree kinematics, joint and placement derivatives | Solver, branch, identifiability (to be written) | **Recommended** |
| [Drake](https://github.com/RobotLocomotion/drake) | Hard loop constraints, position-level assembly, AutoDiff, Python | [Local search](https://raw.githubusercontent.com/RobotLocomotion/drake/master/multibody/inverse_kinematics/satisfy_multibody_plant_constraints.h); closed-posture derivative left to the user | Independent check |
| [MuJoCo / MJX](https://mujoco.readthedocs.io/en/stable/computation/index.html) | Fast kinematics, loops in MJCF | Loop constraints are soft | Kinematics only; never its loop solver |
| [RBDL](https://github.com/rbdl/rbdl/blob/master/include/rbdl/Constraints.h) | Loop constraints and assembly | Assembly is compiled out of the CasADi build; Python wrapper is experimental | No |
| [Exudyn](https://github.com/jgerstmayr/EXUDYN), [Chrono](https://github.com/projectchrono/chrono), [Simbody](https://github.com/simbody/simbody) | Position-level assembly | No placement derivatives found | Spare checks |
| [Newton](https://newton-physics.github.io/newton/latest/solvers/index.html) (Kamino solver) | Handles loops | Beta, not differentiable | Too early |
| [GTSAM](https://github.com/borglab/gtsam/blob/develop/gtsam/constrained/constrained.md), [jaxls](https://github.com/brentyi/jaxls) | Passive joints as constrained unknowns | Robot model and calibration logic | Later, for redundant sensors |

Soft constraints need a specific warning. In a research check, a MuJoCo four-bar under gravity showed a steady **10 mm loop gap at default settings**, falling to 0.0016 mm when stiffened. MuJoCo remains usable if its constraint solver is bypassed: MJX kinematics with a separate Newton solve closed to machine precision.

No maintained general tool for closed-loop calibration was found either. The open-source [robot_calibration](https://github.com/mikeferguson/robot_calibration) compares chains and could close a loop only when every joint is measured.

**The case against building** is real. The library takes on branch jumps, singular postures and redundant equations, and a solver tested only against itself can repeat its own mistakes. For the Stewart platform alone, a leg-length formula would be enough; the later mechanisms are what justify the general layer. Keep that layer behind a narrow interface (frame placement, joint Jacobian, placement Jacobian) so that another engine could supply the kinematics.

## What the design record adopted

The evidence supports the central choices: solving passive joints at each posture, implicit derivatives, loops built from frames, user-stated axes and a required reference posture. It also suggested changes to the first draft, all now in the [record](../../../decisions/closed-loop-calibration.md):

| Change | Why | Where |
|---|---|---|
| Joint noise can be propagated into the pose covariance | A pose residual treats joint readings as exact | Point 12 |
| Optional transmission model for a measured joint: coupling, correction, gain | A screw whose rod turns changes the leg length without motor motion | Point 13 |
| Distance between two points as a starting point or residual | It needs no choice of assembly and is standard practice with full-pose data | Point 11 |
| Redundant sensors are refused by the first version, not by the file format | Ankles with joint-side encoders need them for self-calibration | Point 7 |
| Smallest singular value checked along the whole path | A determinant sign misses two crossings between samples | Point 9 |
| Pinocchio 4.2.0 tested; Drake named as an independent check | A solver tested only against itself can repeat its own mistakes | Go decision, alternatives |
| Two statements corrected: loop import since Pinocchio 3, and why extra unknowns are rejected | Factual accuracy | Alternatives |

**Two different sets of 48 parameters.** Freeing all joint placements and loop frames of the record's platform gives 48 identifiable parameters. Adding six leg gains to the usual 42 also gives 48. They are not the same set, so the documentation should name each.

**Offset joint axes matter.** Modelling them consistently beat the standard model on a passive hexapod ([Bem et al. 2026](https://doi.org/10.3390/s26030771)). A rod between two universal joints also needs a rigid 6D loop, not a point closure.

## Open questions

- No hardware calibration of a humanoid's ankle, knee or waist linkage was found. A result with joint-side encoders or an external tracker would be new evidence.
- No agreed treatment was found for planar loops whose axis errors leave the plane.
- No published comparison of hard and soft loop closure for calibration was found.
- For any real mechanism, four facts decide the accuracy more than the solver does: where the joint position is sensed, whether motion of the output turns the drive, how repeatable the joints are, and how accurate the external instrument is.

Reopen the choice of solver when a real robot brings redundant sensors, two arms holding one object, or trajectory-length data. Nothing found so far justifies reopening the choice of engine.

**Limits.** The searches were not exhaustive, so "not found" does not mean "does not exist". Several key papers were read only as abstracts or through reviews; the notes mark which.
