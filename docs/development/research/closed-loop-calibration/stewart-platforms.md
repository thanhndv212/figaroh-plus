# Calibration of Stewart/Gough platforms

Literature notes of 2026-12-27, behind the [research report](README.md). They are
evidence, not design: the choices are in the [design record](../../../decisions/closed-loop-calibration.md).

Evidence tags: **[FT]** = the cited passage or figure was read in the source text (not necessarily the whole paper); **[ABS]** = abstract only; **[REV]** = figure taken from a secondary review, original not opened; **[SNIP]** = search snippet only, treat as a lead. "Sim." = simulation only. Items dated 2018 or later are marked **(recent)**. Statements under "Inferences" are this note's own reasoning or calculation, not published results.

## What are the main method families, who proposed them, and what are the trade-offs, especially in noise handling?

### Takeaway
If a full 6-DoF pose can be measured, minimise leg-length (inverse-kinematics) residuals: it needs no forward kinematics, separates per leg, and is the only common option that identifies all 42 geometric parameters. Weight by the propagated pose noise, or use an implicit/errors-in-variables form, when the pose sensor is not much better than the leg sensors; self-calibration and locked-joint methods are fallbacks that recover at most 30 parameters.

### Cited Findings

| Family | Residual | Key authors | Main strength | Main weakness |
|---|---|---|---|---|
| External, inverse kinematics (IK) | measured minus computed leg length | Masory, Wang, Zhuang, Yan | closed form, one row per leg | needs full pose |
| External, forward kinematics (FK) | measured minus computed pose, or part of it | Masory/Wang 1993, Besnard and Khalil | accepts partial pose | iterative FK, numerical Jacobian |
| Implicit loop | closure equation, all sensors noisy | Wampler, Hollerbach, Arai | principled noise model, priors | needs noise estimates |
| Redundant passive sensors | measured minus computed passive joint angle | Zhuang, Wampler, Nahvi | no external metrology | extra sensors; no base/tool frame |
| Mechanical constraint / locked joint | constancy of a locked angle, length or attitude | Khalil and Besnard, Daney, Ryu/Rauf, Ren | no or few extra sensors | reduced workspace, constraint forces |

**External, IK residual**
- Zhuang, Yan and Masory (1998) minimise the difference between measured and computed leg lengths. This avoids forward kinematics, gives a well-structured Jacobian, and was confirmed experimentally. [ABS] [J. Robotic Systems 15(7)](https://doi.org/10.1002/(sici)1097-4563(199807)15:7%3C395::aid-rob2%3E3.0.co;2-h)
- With this residual the observation matrix is analytical. All 42 parameters are identifiable, with a condition number of about 350 for random poses and four times as many equations as parameters. [FT] [Besnard and Khalil 2001](https://hal.science/hal-00401752/document)
- (recent) Liu, Chen and Gao (2022) apply the same per-limb decoupling to a 6-PSU robot (fixed-length legs on sliders), solving each limb independently. [ABS] [Chinese J. Mech. Eng.](https://doi.org/10.1186/s10033-022-00688-2)

**External, FK residual**
- Masory, Wang and Zhuang (1993) calibrated reduced and full models in simulation with noise. Pose error fell by at least one order of magnitude, but the algorithm was computationally expensive. [ABS, sim.] [ICRA 1993 part II](https://doi.org/10.1109/robot.1993.292064)
- FK residuals become necessary with position-only data, because three equations cannot feed the inverse model. The Jacobian is then obtained by numerical perturbation. [FT] [Besnard and Khalil 2001](https://hal.science/hal-00401752/document)
- Rauf et al. (2005) measured a partial pose with an LVDT, a biaxial inclinometer and a rotary encoder. They report that a cost function solved in closed form was more efficient than one needing a numerical solution. [FT] [KSPE 2005](https://koreascience.kr/article/CFKO200522219627120.pdf)

**Implicit loop closure**
- Wampler, Hollerbach and Arai (1995) treat every measurement and every parameter as uncertain, each with a prior variance, and solve a maximum-likelihood problem on the loop equations. A chi-square value then tests whether the assumed noise is consistent with the fit. [FT] [IEEE TRA 11(5)](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- Their Stewart-platform experiment used electric motor and ballscrew legs with one leg instrumented by five potentiometers, and 20 poses. It estimated 54 parameters, of which 50 are observable, and only 36 matter for controlling the robot. Beyond about the 40th error direction, almost no information was gained. [FT] [same paper](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- The result was limited by the sensors: estimated uncertainty went from 3.4 mm to 2.3-2.9 mm (base pivots), 3 mm to 1.3-2 mm (platform pivots), and 10 mm to about 4 mm (leg offsets). Potentiometer noise of 2 bits corresponds to about 2 mm. [FT] [same paper](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)

**Noise handling**
- Ordinary least squares accounts for output noise only. Noise on the inputs biases the estimate, and total least squares / orthogonal distance regression is the remedy. In closed-loop methods nearly all the noise is on the input side. [FT] [Hollerbach and Wampler 1996](https://www3.nd.edu/~cwample1/Preprints/IJRR96%20Calibration%20Taxonomy.pdf)
- (recent) Olarra (2019) compared nonlinear least squares with generalised distance regression on a Stewart-type walking machine. The latter handles leg-displacement noise but costs far more computation and converges less well. Plain least squares was good enough because leg noise was negligible beside the other measurements. [FT] [PhD thesis, Nottingham](https://repository.nottingham.ac.uk/bitstreams/c8f14d0b-ee03-4194-a0f9-88837f3b65c9/download)
- The interval method of Daney, Papegay and Neumaier (2004) returns a certified enclosure of parameters compatible with bounded measurement errors. In their simulation (±5 µm position and leg noise, ±0.001 deg), some converged least-squares solutions fell outside the certified set. [FT, sim.] [HAL hal-00990060](https://inria.hal.science/hal-00990060/document)
- Daney and Emiris eliminate unmeasured orientation algebraically, so position-only data can be used without forward kinematics. They report better robustness near the workspace boundary. [ABS] [HAL hal-00907785](https://hal.science/hal-00907785)

**Self-calibration with redundant sensors**
- Zhuang (1997) gives a framework using forward and inverse residuals from redundant sensors. [ABS] [IEEE TRA 13(3)](https://doi.org/10.1109/70.585901)
- Zhuang placed rotary sensors on the U-joints of alternate legs, whereas Wampler put five sensors on one leg. [FT, as related work] [Rauf and Ryu 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)
- Nahvi, Hollerbach and Hayward (1994) introduced autonomous calibration through multiple closed loops on a redundantly actuated 3-DoF parallel robot, not a hexapod. [FT] [ICRA 1994](https://users.cs.utah.edu/~jmh/Papers/Nahvi_ICRA94.pdf)
- Observing the legs with a camera (Renaud, Andreff, Martinet) is the optical version of this. Leg directions replace passive joint sensors. [ABS] [HAL hal-02466815](https://inria.hal.science/hal-02466815/document)

**Mechanical constraints**
- Khalil and Besnard (1999) lock a U or S joint and use only the motorised leg positions. [ABS, sim.] [IEEE TRA 15(6)](https://doi.org/10.1109/70.817674)
- Locking only one joint leaves one extra unidentifiable parameter, because the locked joint centre can slide along the leg. At least two different joints must be locked in turn. [FT] [Besnard and Khalil 2001](https://hal.science/hal-00401752/document)
- Constraint methods need back-drivable actuators, which high-reduction screw drives may not be. [FT] [Rauf and Ryu 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)
- Constraint forces may also distort the structure. [FT] [Karmakar and Turner 2024](https://arxiv.org/pdf/2510.21854)
- Ren, Feng and Su (2008) avoid physical locks by servoing two platform attitude angles to a constant using an inclinometer. Only the inclinometer's repeatability and resolution then matter. [ABS, sim.] [ISIE 2008](https://doi.org/10.1109/isie.2008.4677154)

**Unified comparison**
- Daney (2003) puts three methods in one scheme. The paper reports a 99% reduction of initial pose error on the CMW Hexapode 300 machine and an industrial validation of self-calibration. [ABS] [Robotica, HAL hal-00907770](https://hal.science/hal-00907770)

### Inferences
- The IK residual is cheap but places pose measurement noise inside the regressor. For leg i with unit vector `u` and platform joint vector `r`, the first-order residual variance is `var(q_i) + [u; r x u]^T Cov(pose) [u; r x u]`. Weighting with it, including the correlation between the six legs at one pose, captures most of the benefit of an implicit formulation at little cost.
- Decision rule: full pose available and good, use weighted IK; position-only or tilt-only, use FK residuals or direct point residuals; leg-sensor and pose noise comparable, use implicit ML; no external metrology, use redundant passive sensors before locked joints on a screw-driven machine.
- With several reflectors or fiducials on the platform, fitting measured 3D points directly is preferable to first fitting a pose, since the raw point noise is simpler to model.

### Gaps
- The Zhuang 1997/1998, Masory 1993, Khalil 1999 and Daney 2003 full texts were not read, so their absolute accuracies are not quoted.
- No study was found that runs all five families on the same physical hexapod with the same poses.
- Merlet's book *Parallel Robots* was not accessible; nothing here is cited to it.

## Which parameters are identified, what is identifiable, and what do base/tool frame choices do?

### Takeaway
Use the 42-parameter model (12 joint centres and 6 leg offsets) as the baseline, optionally with 6 leg gains; models with 132-138 parameters exist, but mostly for tolerance analysis. What you measure sets the identifiable count: 42 with full pose, 39 with position only, 36 with two inclinometers, and 30 with autonomous methods.

### Cited Findings

**Model sizes**
- Nominal model: 7 parameters per leg (3 base joint, 3 platform joint, 1 length offset), 42 in total. The Masory/Wang accurate model has 22 per leg, or 132. [FT] [Rauf and Ryu 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)
- Karmakar and Turner (2024) count 138 for a 6-UPS platform from the general formula `C = 3R + P + S + SS + E + 6L + 6(F-1)`. [FT, recent] [J. Mech. Design review](https://arxiv.org/pdf/2510.21854)
- Wang and Masory (1993) introduced the tolerance model covering manufacturing tolerances and joint and link offsets. [ABS, sim.] [ICRA 1993 part I](https://doi.org/10.1109/robot.1993.291970)
- (recent) Olarra's extended model has 66 parameters because it adds cameras. It needed a camera calibration standard, laser-tracker data and prior parameter uncertainties to be identified. [FT] [PhD thesis](https://repository.nottingham.ac.uk/bitstreams/c8f14d0b-ee03-4194-a0f9-88837f3b65c9/download)
- A NASA-funded patent on hexapod calibration counts 36 joint-position errors plus 6 strut length scale factors. It warns that estimating them all together is difficult and proposes per-strut differential moves about a home pose. [FT] [US10962166B1](https://patents.google.com/patent/US10962166B1/en)
- Andreff and Martinet's (2006) leg-observation approach reduces the parameter set and gives a linear calibration. [ABS] [IEEE T-RO 2006](https://inria.hal.science/hal-02468156v1/file/tro06-niko.pdf)

**Identifiable count by measurement** (QR decomposition of the observation matrix; 42-parameter model). All rows [FT] from [Besnard and Khalil 2001](https://hal.science/hal-00401752/document):

| Measurement | Identifiable | Condition no. | What is lost |
|---|---|---|---|
| Full pose, IK residual | 42 | ~350 | nothing |
| Position of one platform point | 39 | ~2000 | tool-frame orientation (3) |
| Two inclinometers | 36 | ~2000 | base position and heading (4), tool origin (3) |
| One U joint locked | 29 | ~2500 | base/tool frames (12) plus 1 |
| One S joint locked | 29 | ~7500 | base/tool frames (12) plus 1 |
| U and S joints locked in turn | 30 | ~700 | base/tool frames (12) |
| Angle sensor on one U joint | 30 | ~1500 | base/tool frames (12) |
| Six angle sensors on three U joints | 30 | ~350 | base/tool frames (12) |

**Frames**
- The 42 splits into 24 intrinsic joint coordinates, 6 leg offsets, 6 parameters for world-to-base and 6 for platform-to-tool. The authors recommend estimating joint centres directly in the world and tool frames so that all unknowns are lengths. Intrinsic geometry and frame transforms are recovered afterwards. [FT] [Besnard and Khalil 2001](https://hal.science/hal-00401752/document)
- The intrinsic frame convention sets A1 as origin, A1-A2 as x axis and A1, A2, A6 as the xy plane; the platform is treated the same way with B1, B2, B6. [FT] [same paper](https://hal.science/hal-00401752/document)
- Unobservable combinations do not have to be removed by hand. With prior variances in the cost, they simply stay at their nominal value. [FT] [Wampler et al. 1995](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- A ball bar measures only relative distance, so a separate global datum is needed. [FT] [Ibaraki et al. 2004](https://mecdes.hiroshima-u.ac.jp/~ibaraki.h0523/pubs/papers/acc04_ibaraki.pdf)

**Joint offsets**
- (recent) Cardan joints with non-intersecting axes break the ideal spherical-joint model. With such joints modelled, a passive hexapod reached mean errors below 0.62 mm and 0.26 deg over 3000 configurations and consistently beat the standard model. [FT] [Bem, Ude and Nemec 2026](https://doi.org/10.3390/s26030771)

### Inferences
- **Own unpublished check** (synthetic generic 6-leg geometry, 80 random poses within ±0.1 m and ±20 deg per axis, SVD rank). It reproduces the published ranks 42, 39 and 30. For inclinometers the source says 36, but seven lost parameters leave 35; we find 35 for tilt only and 36 for full orientation. Adding one length gain per leg (48 parameters) changes them as follows:

| Measurement | 42-param rank | 48-param rank |
|---|---|---|
| Full pose | 42 | 48 |
| Position only | 39 | 45 |
| Orientation only | 36 | 41 |
| Leg directions only | 30 | 35 |

- So six screw-lead gains are identifiable with any metric external measurement. Angle-only methods lose one more parameter, the overall scale, because no length standard is present. Fix one gain or supply one known length in that case.
- In the same check, adding gains barely changed conditioning for full pose (347 to 355). Workspace size mattered far more: shrinking to ±30 mm and ±5 deg raised the condition number to about 4200, and to ±10 mm and ±1 deg to about 59000.
- "Calibrating the homing offset" and "calibrating leg length" are the same parameter unless leg length is separately measured.
- Base and tool frames are only meaningful relative to the metrology targets. If the platform is later re-referenced to a part or datum, keep the 30 intrinsic parameters and re-estimate only the 12 frame parameters.
- For most machines, treat joint-axis offsets as a diagnostic extension. Add them only if residuals correlate with U-joint angles after the 42/48-parameter fit.

### Gaps
- No published hexapod experiment was found that identifies the full 132- or 138-parameter set from measured poses.
- The review's 138 is a parameter count; no source read here gives the corresponding identifiable rank for a real measurement setup.

## Which errors of screw-driven legs matter, and which are modelled in published calibrations?

### Takeaway
Leg offset is always modelled; screw pitch error, screw-rotation coupling, temperature and gravity are modelled in telescope, metrology and machine-tool hexapods, usually as separately calibrated leg-length corrections and not inside the geometric fit. With a motor-side encoder, pitch error and screw rotation are invisible to the controller, so they must be corrected or removed by a direct linear scale.

### Cited Findings

| Error | Published treatment | Reference |
|---|---|---|
| Homing / length offset | one constant per leg in the 42-parameter model | Besnard and Khalil |
| Mean lead error | one scale factor per leg | US10962166B1 |
| Periodic and local pitch error | 10th-order polynomial, or controller table from interferometer data | AMiBA; Symetrie |
| Screw rotation coupling | `dL = (beta_ref - beta) * p / (2*pi)` | AMiBA; Pal et al. |
| Backlash | usually removed by preload; checked, seldom identified | AMiBA; Wampler; Olarra |
| Leg compliance / gravity | one spring per leg, or strut elastic model | Kalas; Nakagawa |
| Thermal growth | expansion model with leg temperature sensors | AMiBA; Robert |

**Pitch and lead**
- The AMiBA telescope hexapod measures only worm-gear rotation, not jack length. Each jack was therefore calibrated against true length and fitted with a 10th-order polynomial. [FT] [Koch et al. 2009, App. B](https://arxiv.org/pdf/0902.2335)
- (recent) Symetrie calibrates each actuator on a bench with three laser interferometers. The uncorrected error is periodic at the ball-screw pitch and is removed by a controller table. They state that actuator-level calibration can improve hexapod accuracy and cross-coupling by a factor of 5. [FT] [Noire et al., SPIE 2024](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)
- (recent) The same source uses an absolute linear encoder that measures the joint-to-joint length directly. The scale is off the actuator axis, so an Abbe error remains and is also absorbed by the table. [FT] [same paper](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)
- A Newport/Micro-Controle patent has the factory measure the joint centres of components on a 3D machine, the actuator length at origin and each actuator's positioning error along its stroke. The result is stored in the controller as compensation data. [FT] [US10830582B2](https://patents.google.com/patent/US10830582B2/en)
- Only errors along the strut axis matter to first order; actuator straightness and angular errors do not. [SNIP] [Soons, hexapod error analysis](https://typeset.io/pdf/error-analysis-of-a-hexapod-machine-tool-2k0w8mm3ru.pdf)

**Parasitic screw rotation**
- In AMiBA, platform motion turns the spindle in its nut. This changes jack length without the worm-gear encoder seeing it. The correction uses the kinematic twist angle and the 20 mm pitch. [FT] [Koch et al. 2009, App. B](https://arxiv.org/pdf/0902.2335)
- Pal et al. describe the same effect for ball-screw legs between two U joints. The leg changes length with no motor turn, and it can be corrected from the platform orientation. [FT] [Fly's Eye hexapod](https://arxiv.org/pdf/1601.02396)

**Backlash**
- Wampler's motor and ballscrew platform resettled within 0.03 mm after disturbance, so backlash was neglected. The authors later noted that visiting poses in random order would have exposed backlash better than a fixed order. [FT] [Wampler et al. 1995](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- (recent) Backlash and temperature effects are not observable from the active joints alone, which motivates direct pose sensing. [ABS] [Schempp and Schulz 2022](https://doi.org/10.3390/s22051995)
- (recent) An inverse-kinematic error model has been published that includes manufacturing, assembly, backlash and sensing errors. [ABS] [Hernandez-Gomez et al. 2018](https://doi.org/10.1155/2018/9592623)

**Compliance and gravity**
- (recent) One spring per leg was enough to predict load deflection of a precision hexapod. RMS prediction error was under 3.1 µm and 8.8 µrad, and RMS Z error from compliance fell from 13.5 to 2.2 µm. [FT] [Kalas et al. 2018](https://hal.science/hal-02025724/document)
- Okuma's hexapod machine tool was compensated for gravity-induced strut deformation. Circularity error fell by up to about 70% at spindle tilts above 20 deg. The authors blamed the remaining error on kinematic calibration error. [FT] [Nakagawa et al. 2003](https://doi.org/10.1299/jsmelem.2003.619)
- AMiBA left jack bending of at most about 160 µm unmodelled and absorbed it in an interpolation table. [FT] [Koch et al. 2009](https://arxiv.org/pdf/0902.2335)
- (recent) Calibrations collected in a 2021 survey were done at no load, leaving behaviour under load open. [FT] [Karmakar, Patel and Turner](https://arxiv.org/pdf/2510.20070)

**Thermal**
- (recent) One leg with a 250 mm stroke drifted by up to 7.81 µm. A linear model in length and temperature reduced this to 1.28 µm, and one thermocouple per leg was enough. The drift model is `dq = 1.99e-3*q0*dT + 1.09e-3*q*dT` (µm, mm, K). [FT] [Robert et al.](https://arxiv.org/pdf/2603.07141)
- AMiBA uses three temperature sensors per jack and an expansion coefficient of 12e-6 per K. [FT] [Koch et al. 2009](https://arxiv.org/pdf/0902.2335)
- (recent) Re-measuring a reference pose before every calibration pose removes leg thermal drift from the measured poses. [FT] [Kalas et al., euspen 2020](https://arxiv.org/pdf/2006.04448)

### Inferences
- **Magnitude of screw rotation**: error is lead times twist divided by 360 deg. A 5 mm lead gives 14 µm per degree; AMiBA's 20 mm pitch gives 56 µm per degree. At 20 deg of twist a 5 mm lead gives 0.28 mm, which would dominate a well-calibrated machine.
- The effect exists only if the rod can rotate relative to the nut with platform motion (typically U joints at both ends, no anti-rotation guide). A guided rod with a 3-rotation joint at one end is free of it. The drawings show which case applies.
- Because lead is known, screw rotation is best applied as a deterministic, sign-checked correction with no new parameter. If it is ignored, it is configuration-dependent and biases joint positions.
- **Magnitude of thermal growth**: 500 mm of steel grows by about 6 µm per K, using the 12e-6 coefficient above.
- **Lead**: a 0.01% gain error over 200 mm of travel is 20 µm, so include the gain when the target is at or below that level.
- Recommended leg model: `L_i = o_i + (1+k_i)*q_i + table_i(q_i) + (beta_ref - beta_i)*p/(2*pi) + alpha*L_i*dT_i + F_i/K_i`. Fit `o_i` and `k_i` with the geometry; calibrate the table on a bench or by interferometer; get the screw term from kinematics, the thermal term from sensors, and `K_i` from a separate load test. The sign of `F_i/K_i` depends on the force convention.
- Do not fit `k_i` and a free polynomial together with geometry from few poses. Constrain the table to zero offset and zero slope.

### Gaps
- No open calibration paper was found that jointly identifies geometry, lead, screw rotation, backlash, compliance and temperature.
- Koch et al. give the screw-rotation formula, but no isolated magnitude was found in the parts read.
- Motor current as a force proxy for compliance correction appeared only in the Okuma simulator identification; its accuracy on other machines is undocumented here.

## Which measurement devices are used, what before/after accuracy is reported, and with how many poses?

### Takeaway
Laser trackers and CMMs with multiple platform targets are the standard for full pose at about 0.1 mm down to micrometres; cameras typically deliver 0.1-1 mm, and ball bars suit machine tools. Published figures are hard to compare, since pose count, validation set and metric are often missing.

### Cited Findings

**Read in the source or its abstract**

| Work | Device | Poses | Before | After | Tag |
|---|---|---|---|---|---|
| [Ren F. et al. 2025](https://www.journals.pan.pl/Content/136210) (recent) | six in-situ measuring legs | not found | 3.924 mm, 0.852 deg | no load: LS 0.073 mm, 0.046 deg; EKF 0.040 mm, 0.012 deg | FT |
| [Hansen et al. 2019](https://doi.org/10.1115/detc2019-98137) (recent) | laser tracker, position only | not in abstract | not in abstract | max 65 µm factory; 146 µm reduced recalibration | ABS |
| [Olarra 2019](https://repository.nottingham.ac.uk/bitstreams/c8f14d0b-ee03-4194-a0f9-88837f3b65c9/download) (recent) | onboard cameras; tracker for validation | about 58 (derived from "about 350" leg lengths) | not stated | below 0.1 mm and 0.02 deg | FT |
| [Rauf et al. 2005](https://koreascience.kr/article/CFKO200522219627120.pdf), 6-DoF HexaSlide | LVDT, inclinometer, encoder | about 100 | RMS 6.31 / 34.84 / 3.75 mm (x/y/z), 0.76 deg | 1.60 / 3.61 / 0.90 mm, 0.42 deg | FT |
| [Ibaraki et al. 2004](https://mecdes.hiroshima-u.ac.jp/~ibaraki.h0523/pubs/papers/acc04_ibaraki.pdf) | double ball bar, 15 circle centres | 15 circles | centre deviation 47.9 mean / 81.9 max µm (conventional local ball-bar method) | 8.6 mean / 17.8 max µm | FT |
| [Renaud et al. 2004](https://inria.hal.science/hal-02466815/document) | camera watching legs, 1024x768 | 15, three images each | 1 mm, 0.12 rad | 0.08 mm, 0.018 rad | FT, sim. |
| [Karmakar and Turner 2024](https://arxiv.org/pdf/2510.25072) (recent) | photogrammetry | 34 taken, 21 used | not stated as pose error | first of three options: position error 9.8% better, orientation 19.9%; image error under 5 px = 0.425 mm | FT |
| [Dual-camera system 2026](https://www.emerald.com/ir/article/53/4/774/1346960) (recent) | two low-cost cameras | not in abstract | not in abstract | RMSE 0.5435 mm, 0.0163 rad | ABS |

- The 2025 result also shows load sensitivity. A least-squares calibration done at no load degraded from 0.073 mm to 0.193 mm at 20 kg and 0.385 mm at 40 kg. [FT] [Ren F. et al. 2025](https://www.journals.pan.pl/Content/136210)
- (recent) Industrial practice at Symetrie: identify the kinematic model after full assembly, from many poses with several platform targets, on a CMM or laser tracker. Where possible this is done in the final orientation with the payload or a dummy load. The cycle is repeated to average noise. [FT] [Noire et al. 2024](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)
- (recent) One custom Symetrie project specified 5 µm over 150 mm at a remote pivot with 500 kg payload. It used a CMM-measured lookup table on top of the kinematic model. [FT] [same paper](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)
- PI states that it measures positioning axes following ISO 230-2 and ASME B5.54, reporting backlash and crosstalk separately. The document covers positioning axes and does not describe hexapod geometric calibration. [FT] [PI white paper](https://www.physikinstrumente.com/fileadmin/user_upload/physik_instrumente/files/WP/PI-WP4032E-Positioning-Accuracy-Repeatability-and-Similar-Measurements.pdf)

**Reported by the 2024 review only** [REV]. All from [Karmakar and Turner 2024](https://arxiv.org/pdf/2510.21854); check the original before relying on a number:

| Original | Device | Reported result |
|---|---|---|
| Song et al. 2022 (recent) | FARO arm | 0.642 mm, 0.184 deg to 0.052 mm, 0.018 deg (decoupled ANN) |
| Ren et al. 2009 | biaxial inclinometer and laser tracker, 80 configurations | 9 mm, 1 deg to 0.1 mm, 0.01 deg |
| Nategh et al. 2009 | camera | 2.67 mm, 4.6 deg to 1.45 mm, 0.27 deg |
| Grossmann et al. 2008 | double ball bar | 0.7 to 0.17 mm |
| Daney et al. 2006 | 1024x768 camera | 1.32 mm, 0.34 deg to 1.10 mm, 0.26 deg |
| Weck and Staimer 2002 | ball bar as seventh leg, with gravity compensation | roundness 3.7x, squareness 7x better |
| Zhuang et al. 2000 | CMM | platform error more than halved |
| Patel et al. 2000 | ball-bar redundant leg | about 90% of observations improved by 50-100%, some got worse |

- The review also advises that the measuring device be 5 to 10 times more accurate than the desired calibration. [FT] [same review](https://arxiv.org/pdf/2510.21854)
- At least two entries in that review are internally inconsistent (table against text, for Liu 2007 and Gao 2003), so they are omitted here. [FT] [same review](https://arxiv.org/pdf/2510.21854)

**Device limits**
- Inclinometers see tilt only, so seven of 42 parameters are lost, and the angle between their axes must be modelled. [FT] [Besnard and Khalil 2001](https://hal.science/hal-00401752/document)
- Zhuang and co-workers also used electronic theodolites. [FT, as related work] [Rauf and Ryu 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)

### Inferences
- Setup by target accuracy:
  - **About 0.5-1 mm**: calibrated camera with fiducials; mainly fixes homing offsets and gross joint errors.
  - **About 0.05-0.1 mm**: laser tracker with at least three, preferably four or more, widely spaced reflectors; 42/48 parameters; screw-rotation correction; repeated reference pose.
  - **About 1-10 µm**: CMM, direct leg scales, per-actuator interferometer tables, compliance and thermal correction, and possibly a residual lookup table.
- Tracker orientation noise is roughly point noise divided by target spacing. Spread the targets at least as wide as the platform joint circle.
- An IMU gives, when static, the same tilt information as two inclinometers. Its heading is not a usable absolute reference, so treat it as tilt-only.
- Always report error on held-out poses. Several published "after" values appear to be fit residuals or do not say.

### Gaps
- No hexapod kinematic calibration based on an IMU alone was found in a readable source.
- Pose counts are missing from most abstracts. The 2025 pose count was not located in the extracted text.
- Manufacturers' before/after geometric-calibration figures are rarely published.

## How are calibration poses chosen?

### Takeaway
Spread poses to the edges of the reachable workspace with large tilts, choose them by maximising an observability index on the scaled Jacobian, and keep a separate validation set. Published simulations show that good selection can cut parameter error by about ten times compared with random poses.

### Cited Findings
- Daney (2002) finds that optimal poses lie on the boundary of the articular (leg-length) workspace. Selecting them divided the effect of noise by 10 to 15. [ABS, sim.] [HAL hal-00990067](https://hal.science/hal-00990067)
- As reported by the review, mean parameter error in that work went from 0.2705 cm to 0.0335 cm with random poses and to 0.0023 cm with selected poses. [REV] [Karmakar and Turner 2024](https://arxiv.org/pdf/2510.21854)
- Daney, Papegay and Madeline (2005) use a constrained selection algorithm with Tabu search. [ABS] [IJRR 24(8)](https://doi.org/10.1177/0278364905053185)
- Common indices are the Borm-Menq product of singular values, the Driels-Pathre condition number and Nahvi's minimum singular value. Hollerbach and Lokhorst found the last two about equally good and proportional to RMS parameter error, with the product less sensitive. [FT] [Hollerbach and Wampler 1996](https://www3.nd.edu/~cwample1/Preprints/IJRR96%20Calibration%20Taxonomy.pdf)
- Nahvi and Hollerbach (1996) propose the noise amplification index, `sigma_min^2 / sigma_max`, as more sensitive to calibration error. They cite a rule that the condition number should be below 100 for reliable results, after scaling. [FT] [ICRA 1996](https://users.cs.utah.edu/~jmh/Papers/Nahvi_ICRA96.pdf)
- Rauf and Ryu (2004) chose 60 poses by minimising the condition number. [FT, sim.] [ICCAS 2004](https://koreascience.kr/article/CFKO200433239342674.pdf)
- Wampler et al. used 20 poses for 50 observable parameters and call this twofold oversampling "a minimally acceptable level". Thirteen poses were near leg-length limits and seven near the angular limits. [FT] [IEEE TRA 1995](https://www3.nd.edu/~cwample1/Preprints/IEEETrans95%20Implicit%20Loop%20Cal.pdf)
- (recent) Kalas et al. (2021) choose poses and forces that minimise the final positioning error over the intended task, not the parameter error. It was tested on hexapod stiffness calibration; its use for geometric calibration is proposed but not yet validated. [FT] [Mech. Mach. Theory 159](https://hal.science/hal-03265995/document)
- (recent) Olarra found that uncertainty propagation ranks setups much like observability indices do, but also gives an uncertainty for each parameter. Predictions were checked against 36 separate calibrations and agreed well, apart from camera radial distortion. [FT] [PhD thesis](https://repository.nottingham.ac.uk/bitstreams/c8f14d0b-ee03-4194-a0f9-88837f3b65c9/download)
- (recent) A two-index modified DETMAX algorithm has been published for robot calibration poses. [ABS] [Jia et al. 2018](https://doi.org/10.1155/2018/4689710)
- (recent) Song et al. (2022) take near-singularity problems into account when acquiring joint corrections. [ABS] [Precision Engineering](https://doi.org/10.1016/j.precisioneng.2022.07.001)

### Inferences
- The "below 100" rule should not be used as a pass/fail test with raw metres and joint-centre coordinates. Besnard and Khalil's full-pose case is fully identifiable at about 350 with random poses. Predicted parameter and pose covariance is a better criterion.
- Practical recipe:
  1. Generate thousands of feasible candidates (stroke, joint limits, collisions, a minimum singular value on the leg Jacobian).
  2. Scale the columns by expected parameter error and the rows by noise.
  3. Select 40-60 poses by D-optimal exchange (DETMAX), then check the smallest singular value and the predicted pose covariance over the task workspace.
  4. Add 15-20 random held-out poses, including the task region.
  5. Randomise the order, and approach some poses from both directions to expose backlash.
  6. Return to a reference pose regularly to track drift.
- With full-pose data, 42 or 48 unknowns need at least 7 or 8 poses. Forty poses give 240 equations, which is five times 48.
- Boundary poses are good for observability but also carry the largest gravity, screw-rotation and compliance errors. Apply those corrections before the fit, or the optimal design will amplify the model error.
- Stay clear of singularities. With FK residuals the Jacobian inverse makes leg noise explode there; IK residuals are safer.

### Gaps
- The large gains from optimal selection come from simulation. No controlled hexapod experiment comparing random and optimal poses was read.
- No source gives a general minimum pose count for the 48-parameter model.

## What is new from about 2018 to 2026?

### Takeaway
The geometric core has not changed; progress is in what is layered on it: neural or lookup-table residual compensation, thermal and stiffness models, in-situ recalibration under load, low-cost vision, and uncertainty propagation. For a new machine these layers should follow a physical 42/48-parameter fit, not replace it.

### Cited Findings
- **Neural residual compensation.** Song et al. (2022) convert pose error into equivalent joint corrections that depend on configuration, learn them with feedforward networks, and apply them online in the controller. They report better static accuracy than earlier methods. [ABS] [Precision Engineering](https://doi.org/10.1016/j.precisioneng.2022.07.001). Figures are in the [REV] table above.
- **Lookup tables.** Symetrie interpolates measured 6-DoF errors between the 64 surrounding reference points. Measurement time and controller memory limit the grid size. [FT] [Noire et al. 2024](https://hal-lirmm.ccsd.cnrs.fr/lirmm-04753894/document)
- **Gaussian processes.** Active learning with Gaussian processes has been published for robot calibration, on a serial robot and not a hexapod. [SNIP] [Das and Burdick, ICRA 2023](https://arxiv.org/pdf/2303.03658)
- **Online identification.** Ren F. et al. (2025) embed six measuring legs and update all 42 parameters with an extended Kalman filter. Averaged over 0, 20 and 40 kg loads, position error was 0.032 mm against 0.217 mm for a fixed least-squares calibration. [FT] [Metrol. Meas. Syst.](https://www.journals.pan.pl/Content/136210)
- **Robust or weighted estimation.** A 2026 dual-camera method uses adaptive weighted least squares. It reports 38.0-41.0% (position) and 29.4-36.6% (orientation) better results than other low-cost methods, at about 5% of the hardware cost. [ABS] [Industrial Robot 53(4)](https://www.emerald.com/ir/article/53/4/774/1346960)
- **Reconfigurable and mobile machines.** These need a full factory calibration and then a quick partial one. Hansen et al. (2019) report 65 µm and 146 µm for the two stages. [ABS] [ASME IDETC 2019](https://doi.org/10.1115/detc2019-98137)
- Russo and Dong (2020) identify geometry from distances between pairs of base and platform points over several poses, demonstrated numerically. [ABS, sim.] [Mech. Mach. Theory 151](https://doi.org/10.1016/j.mechmachtheory.2020.103920)
- **Uncertainty.** Olarra (2019) uses covariance propagation as a design tool for the calibration itself. [FT] [PhD thesis](https://repository.nottingham.ac.uk/bitstreams/c8f14d0b-ee03-4194-a0f9-88837f3b65c9/download)
- **Non-geometric models.** Elastostatic calibration ([Kalas thesis 2020](https://theses.hal.science/tel-03154741v1/file/KALAS_2020_archivage.pdf) [FT]) and leg thermal compensation ([Robert et al.](https://arxiv.org/pdf/2603.07141) [FT]) are both developed with an industrial hexapod manufacturer (Symetrie).
- **Non-ideal joints.** Direct and inverse kinematics with offset Cardan axes are now solved numerically in general form. [FT] [Bem et al. 2026](https://doi.org/10.3390/s26030771)
- **Interval methods** are mostly earlier than this window (Daney and co-workers, 2004-2006). [FT] [HAL hal-00990060](https://inria.hal.science/hal-00990060/document)
- **Reviews.** Two recent entry points are [Karmakar and Turner 2024](https://arxiv.org/pdf/2510.21854) [FT] and [Russo et al. 2024](https://doi.org/10.1016/j.ijmachtools.2024.104118) on parallel machine tools [ABS].

### Inferences
- **Recommended sequence for a screw-driven platform**
  1. Check repeatability and backlash first. Calibration cannot improve on them.
  2. Establish what the leg sensor sees (motor encoder or direct scale), and whether the screw can be back-rotated by platform motion.
  3. Bench-calibrate each actuator for lead and periodic error if possible.
  4. Measure 40-60 optimised poses with a tracker or CMM, with a payload close to service conditions and regular reference-pose checks.
  5. Fit 42 parameters by weighted IK residual with priors, then test whether 6 gains reduce held-out error.
  6. Apply the known screw-rotation correction, then compliance and thermal terms if the residuals call for them.
  7. Only then learn a residual (lookup table, Gaussian process or network) in leg space, and only if held-out residuals are repeatable and clearly above measurement noise.
- Learning the residual in leg space needs six outputs that feed directly into the controller. It should not extrapolate, so blend it to zero outside the measured region.
- Residual learning absorbs payload, temperature and frame errors present on the measurement day. It needs re-validation when any of them changes, whereas the physical parameters mostly transfer.
- A robust loss (Huber or similar) with the covariance weights is a low-risk default for vision and tracker outliers, though hexapod-specific evidence is thin.

### Gaps
- No hexapod-specific Gaussian-process residual calibration was found, and no hexapod calibration paper built explicitly on M-estimators. Absence from this search is not proof of absence.
- The Song et al. 2022 full text could not be retrieved, so training-set size and validation method are unknown.
- Few recent papers compare a learned compensator against a complete physical model that includes lead, screw rotation, temperature and compliance. The added value of learning alone is therefore unclear.
- Long-term stability of any learned hexapod correction is not reported in the sources read.
