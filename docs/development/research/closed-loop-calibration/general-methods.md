# Geometric calibration of general closed-loop robots (tree plus loops, delta, other parallel robots)

Literature notes of 2026-12-27, behind the [research report](README.md). They are
evidence, not design: the choices are in the [design record](../../../decisions/closed-loop-calibration.md).

Scope: Stewart/Gough platforms appear only where a general method was first shown on one. Evidence marks used below:

- **[full text]**: the relevant passages were read in the paper.
- **[abstract]**: checked against the abstract or publisher record only.
- **[secondary]**: figure read in another paper that describes the work.
- **[snippet]**: seen only in a search-result snippet or auto-generated summary. Do not quote as fact without checking.

Work from 2018 to 2026 is labelled **(recent)**.

## What general formulations exist, and how do they treat noise, identifiability and redundant parameters?

### Takeaway
One formulation covers all these mechanisms: a constrained errors-in-variables least-squares problem on implicit loop closures f(x, p) = 0. Methods differ mainly in how they remove the unmeasured passive joints (by hand, null space, implicit differentiation, or extra unknowns) and how they handle weak parameters (deletion, truncation, or priors).

### Cited Findings

**Implicit loop method (foundation)**
- Wampler, Hollerbach and Arai (1995) treat the end-effector measurement as a 6-DOF "joint" that closes a loop. Serial, parallel and self-calibrated robots then share the model f(x, p) = 0. Here x holds the motion variables (joint and end-effector displacements, optionally backlash) and p holds geometry plus sensor gains and offsets. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Noise: the method minimises weighted corrections to all measurements and all parameters, subject to exact closure. Joint and end-effector readings are on an equal footing; ignoring input noise can bias the estimate. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Exact closure makes the result independent of how the equations are scaled and of which independent loop set is chosen. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Passive joints: the paper assumes unmeasured joints have been eliminated from f. If they cannot be, they can be solved numerically inside the iteration, but convergence then depends on good initial guesses. The Jacobian of f with respect to x must have full row rank. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Redundant parameters: a prior covariance on p damps weak directions, so redundant parameters need not be deleted. The posterior covariance shows what was learned, and a chi-square test on the residual detects unmodelled effects. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Hardware 1: a 6-DOF hand controller (three 6R arms) with 9 potentiometers, giving 3 surplus readings per pose, 18 parameters and 12 poses. Without an external fixture, the best-known parameter direction kept 2.3% of its initial uncertainty and the worst kept 82.4%. With a fixture the range was 2% to 20%. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Hardware 2: a platform with 11 measurements per pose, 20 poses and 54 parameters. 50 were observable, 36 affected robot accuracy, and there was practically no information beyond the 40th component. A hand-reduced 50-parameter set fitted worse, and the chi-square test exposed this. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)

**Calibration index and closed-chain methods (foundation)**
- The calibration index of Hollerbach and Wampler (1996) comes from the mobility equation. It counts the surplus of measurements over degrees of freedom per pose, for sensed and unsensed joints and for single or multiple loops. The paper also reviews variable scaling, rank determination, pose selection and input noise. [abstract] — [Hollerbach and Wampler 1996](https://journals.sagepub.com/doi/10.1177/027836499601500604)
- Bennett and Hollerbach (1991) form the manipulator into a mobile closed chain, so that joint readings alone can calibrate it through loop consistency. Examples are a fixed endpoint (0 DOF), a door (1 DOF) and a point contact (3 DOF). [abstract] — [Bennett and Hollerbach 1991](https://doi.org/10.1109/70.97871)
- Besnard and Khalil (2001) use QR decomposition of the observation matrix to find the identifiable parameters and their numerical relations with the unidentifiable ones. The study case is a Gough platform, but the method is stated to apply to any parallel robot. [abstract] — [Besnard and Khalil 2001](https://doi.org/10.1109/robot.2001.933055)
- Khalil and Dombre's book covers geometric calibration including autonomous methods, plus closed-loop constraint equations. [snippet] — [Modeling, Identification and Control of Robots](https://www.sciencedirect.com/book/9781903996669/modeling-identification-and-control-of-robots)
- A 2010 survey groups methods into external, constrained and self-calibration. Self-calibration needs more internal sensors than DOF. Constrained methods (locking passive joints) restrict the workspace, can hide errors of the immobilised joints, and are usually less accurate. [full text, partial] — [Majarena et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3230999/)

**Null-space elimination of passive joints (recent)**
- Moser, Gordon and Petruska (2021) describe serial, parallel and hybrid manipulators with one serial-link parameterisation. Passive joints are re-solved at each forward-kinematics call, then eliminated through the null space of the passive-joint constraint Jacobian. Small singular values are truncated, and the covariance is used to predict how accuracy improves with data-set size. [full text] — [Moser et al. 2021](https://www.mdpi.com/2218-6581/10/4/124)
- Hardware: a parallel-plus-serial hybrid measured with a laser tracker reached 91.1 µm RMS position error. The stated gain is 46.7% over calibrating assembly offsets only, although the baseline quoted in the paper is 118 µm and 182 µrad. Validation gave 90.4 µm and 76.8 µrad. [full text] — [Moser et al. 2021](https://www.mdpi.com/2218-6581/10/4/124)
- Source inconsistency: the paper gives the fitted rotation error as 71.2 µrad in one place and 64.1 µrad in another. Also, 118 to 91.1 µm is about 23%, so the 46.7% does not describe position alone. [full text; percentage is our arithmetic] — [Moser et al. 2021](https://www.mdpi.com/2218-6581/10/4/124)

**Implicit differentiation of the loop closure (recent)**
- Dastranj and Mattila (2026) write closure as the SE(3) logarithm of the mismatch between two paths, select independent constraints by a rank-revealing step, and recover passive coordinates by homotopy. Implicit differentiation then gives the active-to-passive map at regular configurations. On a 7-DOF heavy-duty manipulator model, agreement with Simscape was below 8.5e-10 rad RMS. This is kinematics, not calibration. [abstract] — [arXiv 2609.11338](https://arxiv.org/abs/2609.11338)
- A companion paper bounds how the passive-joint solver tolerance propagates to the task Jacobian. The result holds only on a regular local branch. [abstract; assumptions read in full text] — [arXiv 2611.36155](https://arxiv.org/abs/2611.36155)

**Lie group / product-of-exponentials (POE) models (recent)**
- Chen, Kong et al. (2018) build complete, minimal and continuous POE error models for serial and parallel robots. Redundant components are removed analytically, and one formula gives the maximum number of identifiable parameters. [abstract-level summary] — [MMT 2018](https://doi.org/10.1016/j.mechmachtheory.2017.11.003)
- A 3-PRRU parallel prototype was calibrated with this type of model in 2021 and gained accuracy over the compared models. [abstract-level summary] The count of 60 identifiable parameters is [snippet]. — [RCIM 2021](https://doi.org/10.1016/j.rcim.2021.102158)
- A 2025 study combines local POE with ridge regression for a redundantly actuated parallel mechanism. [snippet] — [Precision Engineering 2025](https://www.sciencedirect.com/science/article/abs/pii/S0141635925003198)

**Factor graphs and joint pose estimation (recent)**
- On the HyQ quadruped, GTSAM jointly optimises camera-to-base extrinsics, with leg kinematics as a measurement. It calibrates sensors, not linkages. [full text] — [Reinke et al. 2018](https://arxiv.org/abs/1811.01254)
- For cable-driven parallel robots, one 2024 method estimates end-effector poses jointly with measurement biases and uses covariance metrics. It was tested numerically and experimentally. [abstract] — [Online CDPR self-calibration 2024](https://doi.org/10.1115/1.4065236)
- A factor-graph cable-robot self-calibration also exists. [snippet] — [ResearchGate record](https://www.researchgate.net/publication/361714702)

**Parallelogram and hybrid arms (mostly recent)**
- A 2019 method cuts the parallelogram loop into a short and a long chain, linearises the loop equations and folds the passive-joint error into the short chain. It reports equal accuracy with better efficiency, tested on a robot. [abstract] — [RCIM 2019](https://doi.org/10.1016/j.rcim.2019.03.008)
- A 2015 multilevel calibration of an ABB IRB2400 reduced errors to about the bidirectional repeatability. [abstract-level summary] — [Precision Engineering 2015](https://doi.org/10.1016/j.precisioneng.2015.01.001)
- A 2025 study calibrates a 5-DOF arm with a parallelogram remote drive and a 2-DOF wrist driven by two RUS chains. The parallelogram must be modelled as a general four-bar, because side-length errors produce an output-angle error. Average position error fell from 2.199 to 0.658 mm, and attitude error from 0.8976 to 0.1767 deg. [abstract and partial full text] — [Actuators 2025](https://www.mdpi.com/2076-0825/14/12/577)

### Inferences

**The unifying problem.** For poses i, with measured variables m_i, unmeasured passive joints and poses q_i, and geometry p:

minimise Σ_i ‖m_i − h(q_i, p)‖² (weighted by Σ_m⁻¹) + ‖p − p₀‖² (weighted by Σ_p⁻¹), subject to c(q_i, p) = 0.

| Method | Passive joints | Closure | Input noise | Weak parameters |
|---|---|---|---|---|
| Implicit loop | Eliminated by hand or solved inside | Exact | Yes, all sensors | Prior |
| Null space | Solved per pose, projected out | Exact after solve | Usually outputs only | SVD truncation |
| Implicit differentiation | dq/dp = −C_q⁺ C_p | Exact after solve | Usually outputs only | Any |
| Bundle adjustment / factor graph | Kept as unknowns | Hard, or a stiff weight | Yes, all sensors | Prior factors |
| Minimal POE | Projected out analytically | Linearised | Usually outputs only | Removed beforehand |

- At a regular configuration, null-space projection, implicit differentiation and block (Schur) elimination of q_i give the same first-order step for the same noise model. The choice is about software structure and robustness, not theory.
- Keeping q_i as unknowns generalises best. It tolerates redundant sensors, missing readings and poor starting points, and the problem is block-sparse by pose.
- The calibration index is a cheap necessary check before any fit. It does not replace a numerical rank check.
- Loop closure from angle sensors alone cannot reveal overall linkage size, because scaling every length leaves all angles unchanged. At least one known length or external position is needed. If only the angular transmission matters, that scale can be fixed at its nominal value.

### Gaps
- No factor-graph geometric calibration of a rigid-link closed-loop robot on hardware was found; the hits were cable robots or sensor extrinsics.
- No published head-to-head comparison of these formulations on one closed-loop robot was found.
- The Besnard and Khalil full text was inaccessible, so its parameter counts are not reported.
- The often-quoted POE bound "4r + 2p + 6" was seen only in a snippet.
- Khalil and Dombre's closed-loop calibration chapter was not read directly.

## How are humanoid and legged serial-parallel mechanisms modelled and calibrated, and what is the gap?

### Takeaway
Published humanoid calibrations treat the robot as a tree and mostly estimate joint offsets, while parallel ankles and knees are handled by nominal transmission maps. No publication was found that calibrates the rod lengths, anchor points or crank offsets of a humanoid parallel ankle, knee or waist on hardware.

### Cited Findings

**How the linkages are modelled**
- Digit has 14 revolute joints per leg, 6 actuated and 8 passive, forming 3 closed chains. With the springs assumed rigid, each chain is treated as a four-bar with 3 constraints. [full text] — [arXiv 2409.00303](https://arxiv.org/abs/2409.00303) (recent)
- A 2026 humanoid uses a 2-RSS+1U ankle with two loops. Ankle pitch and roll are implicit functions of the motor angles, with three position constraints per loop. [full text] — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.2001073/full) (recent)
- A 2026 sim-to-real report notes that URDF cannot represent loops, while MJCF and USD can add a loop constraint. MuJoCo solves that constraint softly, leaving a residual. Most pipelines use virtual serial pitch and roll joints and keep the transmission in the low-level controller. [full text] — [arXiv 2612.03747](https://arxiv.org/abs/2612.03747) (recent)
- The same report zeroes joints against mechanical stops and covers the remaining error with ±0.02 rad randomisation, not linkage calibration. [full text] — [arXiv 2612.03747](https://arxiv.org/abs/2612.03747) (recent)
- Explicit linkage modelling gives state-dependent reflected inertia and reproduces large-amplitude hardware responses better. [abstract] — [arXiv 2612.03166](https://arxiv.org/abs/2612.03166) (recent)

**What published calibrations cover**

| Work | Robot | Estimated | Loop used | Linkage geometry? |
|---|---|---|---|---|
| Yamane, Disney | 31-joint humanoid | Leg joint offsets | Both feet flat | No |
| Lu et al. 2026 | AGIBOT A2, A3 | 12 leg offsets | Double support | No |
| OmniCalib 2026 | AGIBOT A3 Ultra | 14 arm, 12 leg zeros | Cameras, double support | No |
| TALOS plane 2025 | TALOS | Tree geometry | Table contact | No |
| TALOS mocap 2023 | TALOS | Full geometry, elasticity | None (mocap) | No |
| Yang et al. 2022 | Unitree A1 | Calf lengths | Foot contact | No |
| Shared waist 2026 | Wheeled humanoid | Waist, arms, elasticity | Shared waist | No |

- Yamane estimates offsets from encoders and a pelvis IMU with both feet flat. It cannot identify joints outside the constrained loop. [full text] — [Yamane, Disney Research](https://la.disneyresearch.com/wp-content/uploads/Practical-Kinematic-and-Dynamic-Calibration-Methods-for-Force-Controlled-Humanoid-Robots-Paper.pdf)
- Lu et al. model each leg explicitly as a 6-DOF serial chain. Held-out foot-height RMS fell from 4.26 to 2.20 mm (A3) and from 8.03 to 1.43 mm (A2). [full text] — [arXiv 2609.02306](https://arxiv.org/abs/2609.02306) (recent)
- In that work, parallel pitch axes make only the sum of the pitch offsets observable from orientation, so individual pitch offsets depend on a prior. The data-only condition number is 333 (A3) and 4341 (A2). [full text] — [arXiv 2609.02306](https://arxiv.org/abs/2609.02306) (recent)
- OmniCalib recovers injected leg zeros with 0.063 deg RMS from four double-support stances. [abstract] — [arXiv 2609.19582](https://arxiv.org/abs/2609.19582) (recent)
- TALOS with 3-point table contact is modelled as a tree of 32 revolute joints. It uses 31 optimised postures and fixes 50 unidentifiable geometric parameters at zero. Cross-validated vertical error fell from 9.89 to 4.54 mm, with leg flexibility left unmodelled. [full text] — [arXiv 2507.16369](https://arxiv.org/abs/2507.16369) (recent)
- TALOS with motion capture identifies full geometry plus joint and base elasticity in under 10 minutes, with 2.2 mm cross-validated average RMS marker error. [abstract] — [RAS 2023](https://doi.org/10.1016/j.robot.2023.104365) (recent)
- A shared-waist wheeled humanoid went from 11.3-31.1 mm to 0.50-1.11 mm held-out error, using Gaussian priors tuned by evidence maximisation. [abstract] — [arXiv 2611.07560](https://arxiv.org/abs/2611.07560) (recent)
- Yang et al. estimate Unitree A1 calf length online; drift fell by up to an order of magnitude. The effective length varied from 0.19 to 0.22 m, and trotting in place was poorly observable. [full text] — [Yang et al. 2022](https://www.ri.cmu.edu/app/uploads/2022/07/Online_Kinematic_Calibration_for_Legged_Robots.pdf) (recent)

**Self-touch and two hands as closed loops**
- iCub self-calibration by skin self-touch was introduced in 2014. [snippet/abstract] — [Roncone et al. 2014](http://ieeexplore.ieee.org/document/6907178/)
- In iCub simulation, combining self-touch with self-observation was best. 86 DH parameters were calibrated to about 2 mm with 50 poses and 1 mm with 100. [abstract] — [Stepanova et al. 2019](https://arxiv.org/abs/1805.07263) (recent)
- On a real dual-arm industrial robot, self-contact was the best single method and combinations were always better. A laser tracker was the reference and the data set is public. [abstract and full text] — [Stepanova et al. 2022](https://arxiv.org/abs/2012.07548) (recent)
- A cobot was calibrated by holding its end-effector in a ball joint and moving in the null space, in simulation and on hardware. [abstract] — [Petrič and Žlajpah 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10584847/) (recent)

**Closest work on ankle-like linkages**
- The two-RUS wrist in the 2025 hybrid-arm study is geometrically calibrated on hardware (figures in the first section). [abstract and partial full text] — [Actuators 2025](https://www.mdpi.com/2076-0825/14/12/577) (recent)
- A 2-UPS/RRR ankle rehabilitation device was field-calibrated by data fitting. [partial full text] — [PMC7486647](https://pmc.ncbi.nlm.nih.gov/articles/PMC7486647/) (recent)
- The 2026 2-RSS+1U humanoid study identifies dynamic parameters on the real left leg with nominal linkage geometry. It does not report calibrating linkage lengths. [full text] — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.2001073/full) (recent)

### Inferences
- "Closed loop" has two meanings here. Contact loops (feet, hands, table) are temporary loops closed on a serial model. Linkage loops (rods, cranks) are permanent and part of the robot. The humanoid literature covers the first, not the second.
- Contact calibrations take the ankle angles from the nominal transmission map. Rod-length or crank-offset errors would therefore appear as pose-dependent ankle errors that a constant offset can only partly absorb.
- Identifiability of a 2-RSS+1U ankle (2 DOF) depends on the sensors:
  - Motor encoders only: 2 readings for 2 DOF, no surplus, so the linkage cannot be calibrated.
  - Motor plus joint-side pitch and roll encoders: surplus of 2 per pose, so self-calibration is possible, up to scale.
  - Motor encoders plus measured foot orientation (IMU or tracker): same surplus, and the shin orientation must also be known.
- The two-RUS wrist is the best hardware precedent for a humanoid ankle, since the chain topology is very similar.

### Gaps
- **Literature gap:** about six targeted searches found no hardware geometric calibration of the closed linkages of Cassie, Digit, Unitree, Fourier, Atlas or similar robots. This is absence of evidence from a limited search. Vendors may calibrate in the factory without publishing.
- No before/after figure was found for how much linkage-geometry error contributes to foot-pose error on a humanoid.
- No public description of the Fourier or Atlas ankle calibration was found.
- One multi-branched robot self-calibration using only encoders and a board was seen only as a [snippet]: [Measurement 2024](https://doi.org/10.1016/j.measurement.2024.115237).

## Delta robots: which models, how many parameters, what is identifiable, and what accuracy is reported?

### Takeaway
The reference models have 54 parameters (all parts except the spherical joints) or 24 parameters (ideal parallelograms, constant platform orientation). Position-only measurement supports roughly the 24-parameter level; the full model also needs platform orientation, and hardware results range from about 0.1 mm residual error to a reported 12-fold improvement.

### Cited Findings

**Models and identifiability**
- Model 54 covers errors in all parts except the spherical joints. Model 24 assumes perfect spatial parallelograms and so a constant platform orientation. [secondary] — [Actuators 2024](https://www.mdpi.com/2076-0825/13/6/219)
- A 2024 study analyses the 54-parameter model by singular values against noise. In its simulation of 50 random points, 6 components per chain had zero sensitivity and 6 more were separable only as differences. 8 identifiable parameters remained per chain. [full text, partial] — [Actuators 2024](https://www.mdpi.com/2076-0825/13/6/219) (recent)
- In that study, parameter recovery error was up to 0.9% without noise and up to about 10% with noise. The method was validated in simulation and experiment. [full text, partial] — [Actuators 2024](https://www.mdpi.com/2076-0825/13/6/219) (recent)
- A 2006 model identifies the full parallelogram geometry and compensates the tool error caused by parasitic platform rotation. It uses a linear approximation because no closed form exists. [abstract] — [ICRA 2006](https://doi.org/10.1109/robot.2006.1641803)

**Setups and reported accuracy**

| Work | Setup | Parameters | Reported result | Evidence |
|---|---|---|---|---|
| Vischer and Clavel 1998 | Measuring machine, 3 orthogonal probes for orientation, 74 measurements | 24 or 54 | Position error ÷12.3, orientation ÷3.4 | [secondary] |
| Maurine and Dombre 1996 | Low-cost displacement sensor | 3 joint offsets, then base location | Not seen | [abstract] |
| Non-symmetric Delta 2021 (recent) | Laser tracker, positions | Not seen | 1.4 mm to 0.1-0.13 mm | [abstract] |
| Retinal surgery Delta 2022 (recent) | Laser displacement sensors | 12 [snippet] | Below 20 µm RMS, local workspace [snippet] | [abstract] for method |
| H4 (Delta family) 2003 | Vision, about 0.2 mm / 0.03 deg | Not seen | Below 0.5 mm | [abstract] |
| Orthoglide 2007-2009 | Dial-type comparators on leg parallelism | Offsets, leg lengths | RMS 0.32 to 0.15 mm | [full text] |

- Vischer and Clavel used implicit closure equations and a "semiparametric" variant. Their position accuracy was ±10 µm, orientation ±15 arcsec and joint encoders 25 arcsec. All figures in the table row come from this review, not the original paper. [secondary] — [Carleton review](https://carleton.ca/johnhayes/wp-content/uploads/sites/237/Advances-Kin-Cal.pdf); original: [Robotica 1998](https://doi.org/10.1017/S0263574798000538)
- Maurine and Dombre's two-stage procedure for the Delta 4. — [ICRA 1996](https://doi.org/10.1109/robot.1996.506835)
- Laser-tracker calibration of a non-fully-symmetric Delta. — [MMT 2021](https://doi.org/10.1016/j.mechmachtheory.2021.104311)
- The surgical Delta uses a linear geometric model, then Bernstein polynomials on the residuals. — [ISMR 2022](https://doi.org/10.1109/ismr48347.2022.9807517)
- H4 vision calibration by an inverse-kinematic method. — [Renaud et al. 2003](https://doi.org/10.1109/robot.2003.1241754)
- Orthoglide calibration observes only leg parallelism. The maximum deviation fell from 0.62 to 0.24 mm. An implausible noise estimate (about 1 mm against 0.01-0.02 mm repeatability) led the authors to revisit the model assumptions. [full text] — [arXiv 0705.1215](https://arxiv.org/abs/0705.1215), [arXiv 0910.5794](https://arxiv.org/abs/0910.5794)
- A 2005 self-calibration combines redundant sensors with gravity and elastic compensation. [abstract] — [IROS 2005](https://doi.org/10.1109/iros.2005.1545024)

### Inferences
- 8 parameters per chain times 3 chains is 24, matching the size of Model 24. This suggests position data constrain only a 24-dimensional set, though the two parameterisations are not shown to be identical.
- Start with offsets and base placement, move to 24 parameters with 3D position data, and use 54 only with orientation data.
- Each parallelogram should be represented as two separate rods if parasitic rotation matters. Collapsing it to one virtual rod removes that error from the model.

### Gaps
- The Vischer and Clavel original was not accessible, so absolute errors (mm) before and after are not reported here.
- The laser-tracker study of [Bai et al. 2016](https://doi.org/10.1177/0954406215603739) was seen only in snippets with ambiguous figures, so they are omitted.
- No public Delta calibration data set was found.
- No study separating spherical-joint error from link-length error on hardware was found.

## What are the recent advances from 2018 to 2026?

### Takeaway
The clearest recent progress is in unified parameterisation, covariance-aware priors, optimised postures and dynamic identification with loops. Differentiable simulation has matured as a tool, but no hardware use of it for closed-loop geometric calibration was found.

### Cited Findings

**Joint kinematic and sensor calibration**
- Combining self-contact, plane contact and camera observation beats any single source on a real dual-arm robot. In that study, sequential calibration was better than simultaneous. [abstract and full text] — [Stepanova et al. 2022](https://arxiv.org/abs/2012.07548)
- A bi-level method learns noise covariances and kinematic parameters together by differentiating through a moving-horizon estimator. It is shown on STRIDE, Unitree B1 and Unitree G1. [abstract] — [arXiv 2510.11539](https://arxiv.org/abs/2510.11539)

**Dynamic identification with closed loops**
- The 2-RSS+1U humanoid leg study projects loop dynamics to actuator space. Optimised excitation cut the condition number from 150.10 to 48.05. Compared with CAD values, torque RMSE fell from 3.834 to 1.183 Nm at the knee and from 0.347 to 0.107 Nm at the first ankle motor. Tests were fixed-base and contact-free. [full text] — [Frontiers 2026](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2026.2001073/full)
- A 2025 geometric-algebra method finds base inertial parameters automatically for the Puma560, Unitree Go2 and two parallel mechanisms with several loops. [abstract] — [arXiv 2509.02071](https://arxiv.org/abs/2509.02071)
- Finding base parameters numerically is problematic for low-mobility mechanisms (2017, just before this window). [abstract] — [arXiv 1706.09153](https://arxiv.org/abs/1706.09153)

**Differentiable simulation**
- MuJoCo step gradients by implicit differentiation of the constraint solution, 2026. [snippet] — [arXiv 2612.29429](https://arxiv.org/abs/2612.29429)
- Differentiable kinematics for the design of generalised parallel mechanisms, 2026. [snippet] — [MMT 2026](https://sciencedirect.com/science/article/abs/pii/S0094114X26002545)

**Posture selection**
- TALOS plane-contact calibration selects 31 postures by an optimal-design algorithm. [full text] — [arXiv 2507.16369](https://arxiv.org/abs/2507.16369)
- Predicted covariance against data-set size tells the user when more poses stop helping. [full text] — [Moser et al. 2021](https://www.mdpi.com/2218-6581/10/4/124)

**Learned residuals**
- Bernstein polynomials fitted after a geometric model on a surgical Delta. [abstract] — [ISMR 2022](https://doi.org/10.1109/ismr48347.2022.9807517)
- Neural compensation after geometric calibration of a cable robot, 2021. [snippet] — [Mechatronics 2021](https://www.sciencedirect.com/science/article/abs/pii/S0957415821000805)
- Model-free network compensation of a Delta, 2025, with simulation figures only. [snippet] — [Measurement 2025](https://doi.org/10.1016/j.measurement.2025.118828)

**Global optimisation**
- A 2025 self-calibration of a 5PUS-RPUR robot uses global optimisation because conventional methods fall into local optima. [abstract, partial] — [PLoS One 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12404506/)

### Inferences
- Learned residuals are best fitted after the geometric model and tested on held-out poses. They cannot repair an unidentifiable geometry and do not extrapolate safely.
- The gradients needed for closed-loop calibration (closure Jacobians with respect to joints and geometry) are available from ordinary rigid-body libraries plus one linear solve. A differentiable simulator is convenient, not necessary.
- Geometry should be calibrated before dynamics: the actuator-space projection depends on the closure Jacobian, so geometric error enters the identified inertial parameters.

### Gaps
- No hardware study was found that uses a differentiable simulator to calibrate linkage geometry.
- No study was found that jointly identifies linkage geometry and inertial parameters on a humanoid.
- Observability-based posture selection was not found applied to a humanoid's internal linkage.

## Which open problems matter in practice?

### Takeaway
The largest practical risks are planar loops that are overconstrained in 3D, passive joints solved onto the wrong branch, and weak parameter directions hidden by a good fit. Elasticity and backlash set the accuracy floor and break the Gaussian assumption.

### Cited Findings

**Assembly modes and unmeasured passive joints**
- Direct kinematics of parallel robots is generally not unique, and extra passive-joint sensors are needed to make it so. [full text, partial] — [Majarena et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3230999/)
- Solving passive joints inside the iteration depends on good initial guesses. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Recent work separates finding the physical branch (homotopy) from tracking it (predictor-corrector). Tracking was about 45.8 times faster than homotopy at every sample. [abstract] — [arXiv 2609.11338](https://arxiv.org/abs/2609.11338) (recent)

**Singular postures**
- The active-to-passive map exists only where the passive Jacobian block is nonsingular. If it is ill-conditioned, the chosen split into active and passive joints is itself treated as singular. [full text, partial] — [arXiv 2609.11338](https://arxiv.org/abs/2609.11338) (recent)

**Overconstrained loops**
- For an overconstrained translational robot, a 2019 method replaces redundant constraints with generalised forces and adds elastic deflection to the loop equations. With a double ball bar it reports an accuracy improvement on the order of 90%. [abstract] — [RCIM 2019](https://doi.org/10.1016/j.rcim.2018.12.002) (recent)
- In over-constrained parallel robots, geometric and compliance errors cannot simply be added. [abstract] — [Klimchik et al.](https://arxiv.org/abs/1211.5793)

**Elasticity and backlash**
- Backlash can be an unknown in the implicit method, but its distribution is bimodal and depends on the direction of travel, so it is not Gaussian. [full text] — [Wampler et al. 1995](https://academicweb.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Unmodelled leg flexibility is a named limit of the TALOS plane-contact result. [full text] — [arXiv 2507.16369](https://arxiv.org/abs/2507.16369) (recent)

**Weak directions and soft constraints**
- Parallel pitch axes leave only their sum observable from orientation. [full text] — [arXiv 2609.02306](https://arxiv.org/abs/2609.02306) (recent)
- MuJoCo enforces loop constraints softly, so a residual remains. [full text] — [arXiv 2612.03747](https://arxiv.org/abs/2612.03747) (recent)

### Inferences
- **Planar loops in 3D.** An ideal planar four-bar satisfies 3 of the 6 closure equations trivially. If out-of-plane axis errors are freed, four revolute joints cannot generally close in 3D at all. Options:
  1. Use the 3 in-plane equations and fix out-of-plane errors at nominal.
  2. Model the real joints, for example spherical rod ends, which make the loop closable.
  3. Add small compliances and estimate a least-energy closure.
- **Closure tolerance.** Solve closure well below sensor noise. Using a soft simulator constraint as the calibration residual mixes solver error with geometric error.
- **Branch handling.** Store the assembly mode as part of the model, start from the CAD configuration, continue from pose to pose, and reject poses whose passive Jacobian is near singular or whose branch changes.
- **Posture tension.** Postures near a singularity amplify some parameters and look informative, but the linearisation and branch are least reliable there. Put a conditioning limit on posture optimisation.
- **Minimum reporting.** Give the singular-value spectrum, the prior-dominated directions, held-out error and a residual test against known sensor noise.

### Gaps
- No quantitative study was found on how often calibration converges to the wrong assembly mode.
- No agreed treatment was found for planar loops with free 3D axis errors in general tree-plus-loop robots.
- No hardware study was found that separates backlash, rod elasticity and geometric error in a humanoid parallel ankle.
