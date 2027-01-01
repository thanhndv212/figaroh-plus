# Calibration estimation methods

A geometric calibration estimates joint errors together with the unknown base frame (where the measurement system sees the robot) and tool point (where the marker sits). Two questions decide the result as much as the data does:

1. **Which parameters to estimate.** Some are not identifiable at all from the measurements (they move nothing, or exactly what another parameter or a frame moves). Others are identifiable in principle but barely excited by the recorded postures: estimating them freely fits noise and extrapolates badly.
1. **How to estimate them.** Freely, or with prior knowledge of how large they are expected to be.

This page is the reference for the available methods. For the step-by-step workflow (baseline, choosing, reading the diagnostics, checking on held-out data) see the guide [Calibration: choosing what to estimate](https://thanhndv212.github.io/figaroh-plus/tutorials/calibration_estimation_guide/index.md); for the rationale, the design record [Selectable calibration estimation methods](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/calibration-estimation-methods.md).

FIGAROH offers several methods. None is right for every robot and dataset; this page lists what each one does, what it needs from you, and when it tends to work. The choice is yours, in the configuration.

They also work on robots with closed loops, such as parallelogram arms: see [Robots with closed loops](https://thanhndv212.github.io/figaroh-plus/concepts/closed_loops/index.md).

```
tasks:
  calibration:
    parameters:
      calibration_level: full_params      # or joint_offset
      estimation:
        method: map_cv                    # structural | excitation | map | map_cv | cv_subset
        structural_selection: lapack      # structural: lapack | ordered
        priors:                           # expected error sizes (1 sigma)
          translation: 1.0e-3             # m
          rotation: 2.0e-3                # rad
          joint_offset: 2.0e-2            # rad, revolute joint-angle offset
          prismatic_offset: 2.0e-3        # m
          compliance: 1.0e-5              # rad/(N m) or m/N; no default, see Joint compliance
        measurement_noise: null           # {position: m, orientation: rad}
        noise_std: null                   # residual units; null = estimated;
                                          # or one per component, per_component
                                          # or per_posture
        excitation_k: 1.0                 # excitation only
        cv_folds: 5                       # map_cv, cv_subset
        cv_seed: 0
        cv_multipliers: [0.1, 0.3, 1.0, 3.0, 10.0]   # map_cv
        cv_per_group: false               # map_cv: one factor per group
        cv_sizes: null                    # cv_subset: sizes to try (null = all)
        cv_rule: min                      # cv_subset: min | one_se
```

The base frame and tool point are always estimated freely, with no prior. Parameter groups: `joint_offset` is the rotation about a revolute joint's own axis (`d_phiz` for a z-axis joint at `full_params`, `offsetRZ` at `joint_offset`); `prismatic_offset` the translation along a prismatic joint's axis; `rotation` and `translation` every other placement error; `compliance` the elastic gains, only with [`include_non_geometric`](#joint-compliance).

## The methods

### `structural` (default)

Selects base parameters by a QR decomposition on random configurations, then drops those the estimated frames absorb on the measured postures (figaroh-plus#102). Selected parameters are estimated freely.

- **Needs:** nothing.
- **Pros:** unchanged behaviour; results comparable with earlier versions.
- **Cons:** the structural step does not see the measured marker point, so it can drop parameters the data identifies; ties between equal columns are broken by floating-point details, so the selected set can differ between platforms (figaroh-plus#113); weakly excited parameters are estimated freely.
- **Use when:** you need results comparable with an earlier run.

`structural_selection` chooses among exactly dependent columns. `lapack` (default) takes the largest residual first, so the selected names follow the random draw (`random_seed`): the span is the same, the basis is not. That does not matter for one chain, but it does when chains share parameters by name (the TALOS two-chain fit swapped its shared torso axes between draws and moved the held-out height error by about 1.5 mm, figaroh-plus#204). `ordered` takes the first independent columns in joint order, the same for every draw. The choice of order is still a convention: it fixes which of several equivalent bases is fitted, and the regularisation and the name sharing depend on that basis. Either way, at `full_params` with an unknown base frame, the base frame replaces the six base parameters that span the first joint's placement, whichever columns the selection kept for it.

### `excitation`

Starts from every joint parameter of the calibration level and drops exact dependencies on the measured postures. Then, one at a time, removes the parameter whose predicted standard error is largest relative to its expected size (`priors`), while that ratio exceeds `excitation_k`. Kept parameters are estimated freely.

- **Needs:** expected sizes (defaults above), `excitation_k`, noise (given or estimated).
- **Pros:** a named, reduced parameter set that is easy to read and export; kept parameters are not biased toward nominal; deterministic.
- **Cons:** still a scale assumption (the expected sizes and `k`); a hard cut, so a parameter close to the limit can flip with small data changes; dropped parameters are set exactly to nominal even if the data says something about them.
- **Use when:** you know roughly how large the errors are and want a short, interpretable list of corrections.

### `map`

Estimates every joint parameter with a zero-mean Gaussian prior of the expected sizes. Directions the data excites well are set by the data; weakly excited ones stay near nominal. Nothing is dropped.

- **Needs:** prior sizes per group, noise (given or estimated).
- **Pros:** no hard cut, so results change smoothly with the data and do not depend on the platform; uses all the information; every parameter gets a posterior standard deviation, and comparing it with the prior shows whether the data or the prior set it.
- **Cons:** results depend on the prior sizes. Too small: real errors are shrunk toward nominal (bias). Too large: behaves like a free fit and overfits. The priors are assumptions you must state.
- **Use when:** you know the robot's tolerances (vendor data, previous calibrations of the same model).

### `map_cv`

`map` with the prior sizes multiplied by a factor chosen by k-fold cross-validation over the training postures: each fold is fitted on the others and judged on the postures it left out. With `cv_per_group`, one factor per group is chosen by coordinate search.

- **Needs:** nothing robot-specific; the default sizes only set the shape.
- **Pros:** adapts to the robot and the data; cross-validation also pushes the priors down when a parameter group only fits noise or unmodelled effects; uses the training data only.
- **Cons:** slower (one fit per fold and candidate factor); with few postures the folds are small and the choice is noisy; one more layer to explain.
- **Use when:** you have no reliable information on the robot's tolerances.

### `cv_subset`

Orders the joint parameters by the `excitation` removal order (least excited first) and chooses how many to keep by k-fold cross-validation. With `cv_rule: one_se`, it takes the smallest set within one standard error of the best.

- **Needs:** nothing robot-specific.
- **Pros:** a named, reduced set like `excitation`, sized by prediction on left-out postures rather than by a threshold.
- **Cons:** slowest (one fit per fold and size); the chosen size can change with the fold split when there are few postures; a hard cut.
- **Use when:** you want a named parameter set and have no basis for a threshold.

## Choosing

| Situation                                                                                                              | Methods to consider                                    |
| ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Reproduce or compare with earlier FIGAROH results                                                                      | `structural`                                           |
| Tolerances known, want a short list of corrections                                                                     | `excitation`                                           |
| Tolerances known, want the best prediction                                                                             | `map`                                                  |
| No information on the robot                                                                                            | `map_cv`, `cv_subset`                                  |
| Few postures for many parameters (TIAGo mocap: 111 measurements for 31 free parameters already overfits a known truth) | `map`, `map_cv`, `cv_subset`; avoid free `full_params` |
| Postures designed for this model (`figaroh.optimal`)                                                                   | any; differences shrink                                |

Whatever you choose, judge the result on postures that were not used for fitting, ideally from another session. Cross-validation inside `map_cv`/`cv_subset` uses training postures only and is not a substitute. figaroh-examples has a fixture with a known truth (`docs/development/tiago-calibration-synthetic-truth.md`) and a held-out protocol (`docs/development/tiago-mocap-heldout-protocol.md`) showing how.

### What a known truth shows

figaroh-examples' TIAGo fixture with a known truth (real 37 training postures, 184 held-out postures, 5 seeds; `calibration_truth.py`) gives the held-out prediction error against the truth, in mm, at `full_params` unless noted:

| Truth class / noise     | `joint_offset` level | `structural` | `excitation` | `map`, correct priors | `map`, priors ×0.1 | `map`, priors ×10 | `map_cv` | `cv_subset` |
| ----------------------- | -------------------- | ------------ | ------------ | --------------------- | ------------------ | ----------------- | -------- | ----------- |
| `full_params` / 0.5 mm  | 1.16                 | 1.09         | 0.65         | **0.49**              | 1.21               | 0.78              | 0.56     | 0.69        |
| `full_params` / 2.0 mm  | 1.50                 | 3.23         | 1.50         | **1.21**              | 3.05               | 2.54              | 1.54     | 1.59        |
| `joint_offset` / 0.5 mm | **0.25**             | 1.17         | 0.64         | 0.47                  | 0.71               | 0.79              | 0.42     | 0.33        |
| `joint_offset` / 2.0 mm | **0.98**             | 3.45         | **0.98**     | 1.12                  | 3.44               | 2.55              | 1.32     | 1.27        |

- Every method other than `structural` improves on it, by up to 3×.
- `map` is best when its priors are right; priors wrong by 10× in either direction lose most of that.
- `map_cv` and `cv_subset` need no robot sizes and stay close to `map` with correct priors (25–45 s instead of 1–3 s on this problem).
- A simpler model wins when the truth is simple; the data-driven methods come close to it without being told.

This is one robot, one posture plan and no model mismatch (no backlash or deflection); repeat the comparison on your own setup before relying on it.

## Noise

### Noise in metres and radians

If you know the noise of your measuring device, give it in metres and radians (figaroh-plus#370):

```
estimation:
  measurement_noise: {position: 5.0e-4, orientation: 1.0e-3}
```

- Every method uses it, `structural` included.
- Only the measured kinds are needed: `position` alone for points.
- It cannot be combined with `noise_std`.

A robot class with its own `cost_function()` must say how that function weights the residuals, because FIGAROH cannot know it. Otherwise the key is refused:

```
class MyCalibration(BaseCalibration):
    # errors in m and rad are multiplied by these; (1.0, 1.0) is unweighted
    residual_weights = (1.0, 0.5)
```

A calibrator that measures something else than positions and angles uses `noise_std`, with one value per component.

### Noise in the units of the residuals

`noise_std` is in the units of your cost function's measurement residuals: metres for positions, unless the robot's `cost_function` weights them. When it is `null`, FIGAROH fits the identifiable parameters freely and uses √(RSS / (m − n)). That estimate includes unmodelled effects (backlash, deflection), which is usually what you want: it keeps the data from looking more precise than it is.

That free fit is capped at 2000 evaluations. On a nearly square, weakly determined problem (TALOS table contact: 63 residuals, 52 parameters) it can stop before converging; FIGAROH then logs a warning and the report shows `prelim_converged: false`. Give `noise_std` in that case: `map` and `map_cv` then skip the free fit altogether. `excitation` and `cv_subset` always run it, because they rank parameters with its Jacobian.

### Noise per measurement component

One σ is wrong when the measurement components differ in noise or units: a camera pose is noisier along the depth axis than across the image; a contact measurement mixes a height in metres with angles in radians. `noise_std` then takes one value per component, in the order of the cost function's measurement residuals (for example 6 for a pose, 3 for a position):

```
estimation:
  method: map
  noise_std: [3.0e-4, 3.0e-4, 1.5e-3, 1.7e-3, 1.7e-3, 4.4e-4]
```

FIGAROH divides each component's residual rows by its σ and multiplies them by the smallest σ, before the fit, the prior weights and the covariance. Every method of this page then works unchanged, at that smallest noise level. A scalar, or equal values, leave the problem exactly as before.

`noise_std: per_component` estimates the vector instead: the free fit of the identifiable parameters is weighted once by a first estimate and refitted, and each component gets √(RSS_c / (N − n/c)) over its N residuals (c components share the n parameters' degrees of freedom). Like the scalar estimate, this is **noise plus model error**: unmodelled systematic error inflates σ, which strengthens the prior. The report says so in `noise_source`. Noise levels per posture are never estimated: fitted from the same residuals as the parameters, they would hand the samples that disagree with the model to the prior, which is outlier rejection in disguise. You can give them, see [Noise per posture](#noise-per-posture).

When the noise is fixed in a sensor frame that turns with the posture, a calibrator can set `noise_rotation`, one rotation Rᵢ per sample over the components (shape `(N, c, c)`); sample i's covariance is then Rᵢ diag(σ²) Rᵢᵀ, and `per_component` estimates σ in the sensor frame. The rotations are sliced with the samples by the cross-validation folds. For example, the UR10 cost function's orientation residual is the body-frame angle-axis error, so a rotation noise fixed in the board frame has Rᵢ = R_measᵀ on those three components.

### Noise per posture

Some postures are measured better than others: a marker seen from close by and from far away, or an average over many images and over a few. When you know the noise of each posture, give it (figaroh-plus#297):

```
estimation:
  method: map
  noise_std: per_posture
```

The measurement file then has one more column for each measured column, `std_` plus its name: `std_x1`, `std_y1`, `std_z1`, `std_phix1`, ... Each value is the standard deviation of that component in that posture, **in the units of the cost function's residuals**, like every `noise_std`: metres and radians for a cost function that does not weight them.

- A missing column, or a value that is empty, zero or negative, is an error naming the column and the CSV row. Rows in `del_list` need no value.
- The columns alone change nothing: without `per_posture` they are ignored, with a warning.
- Every method uses the values, `structural` included, which reads no other `noise_std`. With equal values in every posture, the other methods give the same result as one value per component.
- `noise_rotation` turns each posture's own standard deviations.
- Full covariance matrices are not accepted.
- A calibrator that loads its own data sets `sample_noise_std`, shape `(N, c)`, instead of the columns.
- Outlier thresholds stay in metres and radians, so a noisy posture is not protected from exclusion. Validation errors are not weighted either, and neither is the fit of a validation session's frames.

**Relative or absolute.** With `structural` and `cv_subset` only the ratios between the values matter, and the scatter of the residuals sets the scale of the reported uncertainty. `excitation` reports its uncertainty the same way, but the level of the values decides which parameters it keeps. `map` and `map_cv` take the values as absolute, because they weigh the data against the priors: values that are too small give parameters that follow the noise and a reported uncertainty that is too small.

**Check the values you gave.** Whenever a fit uses a stated noise, the reports give the ratio of observed to stated noise, overall and per component, from the residuals and the degrees of freedom the fit leaves them. Near 1, the values are right. Above 1, they are optimistic or the model misses something. A ratio of several hundred usually means wrong units.

## Joint compliance

`include_non_geometric: true` adds one gain per active joint, `k_<axis>_<joint>`: the joint deflects by the gain times its gravity torque, in rad/(N·m) for a revolute joint and m/N for a prismatic one. Every method estimates the gains together with the geometry (figaroh-plus#293).

```
parameters:
  include_non_geometric: true
  estimation:
    method: map_cv
    priors:
      compliance: 1.0e-5    # rad/(N m): 1 mrad of deflection under 100 N m
```

- **`priors.compliance` is required** by every method except `structural`. It has no default because a plausible size depends on the robot: start from the drive's stiffness (its inverse), or from the deflection you expect divided by the gravity torque. `map_cv` then scales it with the other priors.
- One size serves every joint. On a robot with both revolute and prismatic joints the same number is read as rad/(N·m) and m/N.
- A gain the postures cannot determine is handled like any other parameter. A joint without gravity torque (a vertical axis), or with the same torque in every posture (a vertical lift, whose gain is then an offset), is dropped as dependent by `excitation` and `cv_subset`, and stays near its prior with `map`.
- **A gain and the same joint's offset are easily confused**: the offset turns the joint by a constant, the gain by an amount that follows the torque. Record postures that change the gravity torque of each joint as much as possible, and read the correlation in the report.

`calibrator.evaluation_metrics["compliance"]`, `print_quality_report()` and the HTML report give, for each fitted gain, its value, standard deviation, prior, the offset parameter of the same joint, and the correlation of the two. A correlation near ±1 means only their combination is determined.

A URDF has no field for compliance, so `joint_corrections()` raises when gains were fitted; `drop_unsupported=True` exports the geometry alone. That model is the unloaded robot: it does not reproduce the calibrated poses by itself.

### Known payloads per posture

If the robot carried different loads while you recorded, describe them in `measurements.payloads` and name the one of each posture in a CSV column `payload` (figaroh-plus#294):

```
measurements:
  payloads:
    none: {mass: 0}                       # the unloaded robot, also needs a label
    steel_block:
      mass: 3.0                           # kg
      center_of_mass: [0.02, -0.01, 0.08] # m, in `frame`
      frame: tool0                        # frame of the model that carries it
```

```
x1,y1,z1,joint1,joint2,payload
0.512,0.103,0.871,0.10,-0.40,none
0.498,0.110,0.865,0.10,-0.40,steel_block
```

The payload's static gravity torque is added to the robot's before the deflections are computed. The payloads are known inputs; they are not estimated.

- **Why vary the load:** it changes the gravity torque of a joint without moving it. A vertical lift carries the same load in every posture, so its gain can only be told from its offset when the payload changes. A joint with a vertical axis carries no gravity torque with any payload.
- **Labels match exactly**, in the training and in the validation file. An unknown or empty label is an error naming the CSV row, counted from 0 after the header like `del_list`. Quote a label that looks like a number (`"01"`).
- **Gravity follows the model's world frame** (`model.gravity`, along -z by default). For a tilted, wall-mounted or hanging robot, the mounting must be in the URDF, or the torques of the robot and of its payloads are both wrong. The estimated base frame does not correct this.
- `inertia: [ixx, ixy, ixz, iyy, iyz, izz]` is accepted but has no effect on a static deflection.
- The table has no effect without `include_non_geometric`, and a `payload` column without a table is ignored; both log a warning. Only the Pinocchio backend is supported.

### Several measurement sessions

If the sensor, the robot base or the marker on the tool was set up again between recordings, fit the sessions together: the joint parameters are shared, and each session keeps its own frames (figaroh-plus#295). Name the frames that differ, and the session of each posture in a CSV column `session_id`:

```
measurements:
  sessions:
    per_session: [base]      # base, tool, or both; the others are shared
```

```
x1,y1,z1,joint1,joint2,session_id
0.512,0.103,0.871,0.10,-0.40,monday
0.731,0.095,0.902,0.10,-0.40,tuesday
```

- **Parameter names** end with the session: `base_px_monday`, `pEEx_1_tuesday`. These frames are free, without a prior, for every `estimation.method`.
- **Each session must determine its own frames.** Otherwise the calibration stops with an error naming the session: record more postures in it, or postures that differ more. Outlier removal keeps the postures a session needs.
- **Cross-validation** spreads each session over the folds, so that every training set contains every session. A training set that does not determine a session's frames is an error; reduce `cv_folds`.
- **Validation file:** it needs the `session_id` column too. A session of the fit is scored with its fitted frames. A session outside the fit has unknown frames, so it is refused unless you list the CSV rows that estimate them, counted from 0 after the header:

```
measurements:
  sessions:
    per_session: [base]
    validation_frames:
      friday: [0, 1, 2, 3, 4, 5]   # not scored
```

The joint parameters stay at their fitted values, and only the session's other postures are scored.

- **Labels match exactly.** A posture without one is an error naming the CSV row.
- Without `measurements.sessions`, a `session_id` column has no effect.

## Outputs

- `calib_config["estimation_report"]` (also `calibrator.estimation_report`): the method, candidates, nuisance parameters, exactly dependent parameters, the noise and its source (a list per component when whitened, with `noise_std_ref`, the level the problem keeps, and `noise_rotated`; `per_posture` with the range of each component in `noise_std_min` and `noise_std_max`), the priors, whether the free fit converged (`prelim_converged`, `None` when it was skipped) and its evaluation count (`prelim_nfev`), and per method the removal order with ratios, the cross-validation curve and the chosen factor or size.
- `calibrator.evaluation_metrics["noise_ratio"]`: observed over stated noise, `overall` and `per_component`, when the fit used a stated noise.
- `calibrator.std_dev`: for `map`/`map_cv`, posterior standard deviations; a value close to the prior means the data did not inform that parameter.
- `redistribute_parameters()` / `joint_corrections()` (used by the PAL export, and for the URDF via `export_urdf(nominal, calibrator.joint_corrections())`):
- `structural`: a weighted minimum-norm lift of the fitted base parameters onto every joint parameter, with the expected sizes (`priors`) as weights and base-frame and dropped rows held at 0; refined so the lifted model reproduces the fit at the measured postures (figaroh-plus#111). It does not depend on which representative the QR chose.
- other methods: the fitted joint parameters directly (candidates left out of the fit at 0).

`joint_corrections()` raises if the fit has parameters a URDF cannot carry (elastic, contact planes); `drop_unsupported=True` exports the kinematic corrections only.

- `metrology_frames()`: the fitted base frame and tool point. They describe the measurement setup, so they are not written into the URDF; applied outside a reloaded URDF they reproduce the calibrated forward kinematics, for every method and both levels (figaroh-plus#62). A frame that differs between sessions is listed once per session; `evaluation_metrics["session_frames"]` and the reports group them by session. `joint_corrections()` holds the shared joint parameters once.

## Custom measurement models

The non-structural methods do not assume an end-effector pose. A calibrator that measures something else (a distance to a plane, a contact gap) plugs in through three `BaseCalibration` hooks (figaroh-plus#210):

- `nuisance_param_names()`: the parameters fitted freely besides the joints, with no prior and never removed. Default: the unknown base and tool frames. A table-contact calibrator returns its plane and contact-offset parameters. They come after the joint parameters in `param_name` (the base frame, if any, stays first).
- `measurement_jacobian(names, x)`: the derivative of the measured quantity, used to drop exact dependencies. Default: a central difference of `get_pose_from_measure`, so overriding `get_pose_from_measure` is often enough. For an exact derivative, chain the measurement's derivative onto `calibration_tools.chain_jacobian`, the Pinocchio-built Jacobian of the chain placement at the `full_params` level.
- `per_sample_attributes`: names of attributes with one entry per sample (e.g. `("session_ids",)`), sliced with `q_measured` in the cross-validation folds.

The calibrator must keep this contract:

- the first `len(PEE_measured)` entries of `cost_function` are the measurement residuals, DOF-major (every sample of the first measured component, then the next); rows after them are ignored, and regularisation belongs in priors, not appended rows;
- parameters are read by name from `calib_config["param_name"]`;
- all per-sample state is `q_measured`, `PEE_measured` or listed in `per_sample_attributes`, and `NbSample` follows the slice;
- the nuisance parameters are identifiable on the data. Two nuisance parameters with the same effect (a plane height and a probe length) raise "nuisance parameters are not identifiable on this data: fix a gauge"; remove one or fix its value. With `map_cv` and `cv_subset` the check also runs on each fold's training samples, so a session with too few postures for every fold to determine its parameters raises: reduce `cv_folds` or record more postures.

## Limits

- The robot's `cost_function` must read parameters by name, or keep the layout: base frame first, joint parameters, then the other nuisance parameters (tool point by default), as the TIAGo, UR10 and TALOS examples do. See [Custom measurement models](#custom-measurement-models).
- The folds do not know a custom calibrator's own per-session nuisance parameters: a fold that misses a session raises instead of leaving its parameters undetermined.
- Joint parameters cannot differ between sessions.
- `chain_jacobian` covers `full_params`; not `joint_offset` or elasticity.
- `regularization_coefficient` was removed in 1.0 (#120): it weighted metres and radians alike. A non-zero value is a `ConfigurationError`; leave it at 0; `map`/`map_cv` are the unit-consistent replacement.
