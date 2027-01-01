# Decision: One result type, its file, and a script API

- Status: Accepted 2026-12-30 (maintainer, on [PR #359](https://github.com/thanhndv212/figaroh-plus/pull/359))
- Date: 2026-12-30
- Issue: [#302](https://github.com/thanhndv212/figaroh-plus/issues/302) (result file) and
  [#301](https://github.com/thanhndv212/figaroh-plus/issues/301) (script API), package F5
  ([tracker #338](https://github.com/thanhndv212/figaroh-plus/issues/338)); plan item Q4.2
  ([tracker #340](https://github.com/thanhndv212/figaroh-plus/issues/340)). Planned for 1.7.0.
- Supersedes / superseded by: None. Extends
  [data-result-contract.md](data-result-contract.md). Sets the result side of the
  composition contract ([#67](https://github.com/thanhndv212/figaroh-plus/issues/67),
  [proposal](modular-linear-residual-terms-plan.md)).

This record settles the contracts below. The [validation section](#validation-and-implementation)
says which parts are implemented. The [confirmed points](#confirmed-points) are
the choices where another answer was reasonable.

## Context

A program that wants the outcome of a run has no single place to read it.

| Need | Today |
|---|---|
| Values | `parameters.csv` has a name and a value: no unit, meaning or uncertainty |
| Uncertainty, calibration | `std_dev` on the calibrator; the covariance is private (`_C_param`) |
| Uncertainty, identification | `relative_stdev()` computes the covariance and discards it. `result["std dev of estimated param"]` is a percentage rounded to two decimals, not a standard deviation. With `wls=True` it still uses the unweighted formula; the weighted percentages are in `wls_std_deviations` |
| Base and tool frames | `metrology_frames()` returns six numbers per frame, without the names of the two frames. `base_*` normally places the robot base in the measurement frame. With `base_to_ref_frame` it places the camera in `ref_frame` |
| Validity | A rejected estimate leaves `parameters.csv` empty, but a calibration whose fit failed still writes its values there |
| Running from a script | Subclass a base class and point a YAML file at a CSV file. `load_param()` accepts only a path, although `create_task_config()` accepts a dictionary |

The existing pieces stay in use: `TrajectoryData`, `PoseObservations` and
`StageResult` from the data contract, the estimate chosen by `select_stage`,
and the provenance record.

## Decision

### 1. One result type for both tasks

A new module `figaroh.results` holds frozen dataclasses. `EstimationResult` is
the outcome of one run, whatever the task:

| Field | Content |
|---|---|
| `schema_version` | integer, starts at 1 |
| `task` | `calibration` or `identification` |
| `status`, `status_reason` | `ok`, `failed` (the solver did not converge) or `rejected` (the requested estimate did not meet its conditions) |
| `method` | estimator name, selected stage, and the settings that change its meaning, such as `wls` or the prior noise |
| `model` | name, SHA-256 of the URDF file, or `null` with a reason for a model built in memory |
| `parameters` | list of `ParameterEstimate`, section 3 |
| `covariance` | matrix, the parameter names in its order, and its kind, or `null` with a reason, section 4 |
| `frames` | list of `FrameEstimate`, section 5 |
| `redundancy` | what a value stands for when parameters are dependent, section 6 |
| `quality` | metrics as name, value and unit |
| `stages` | the existing stage records |
| `run` | run id, times, FIGAROH version, data hashes |
| `user_metadata` | a mapping of the caller, copied unchanged |

It holds one estimate: the one that `select_stage` selected. The raw fit behind
a selected physical estimate stays in the run archive.

The name avoids `IdentificationResult`, which the experimental
`figaroh.integration` already uses. That class is unchanged in 1.7.0.

Both base classes get a method `estimation_result(user_metadata=None)`, available after
`solve()`. The file, the script API and the base classes therefore all go
through one builder.

### 2. The file is strict JSON

`write_result(result, path)` and `read_result(path)` convert between the object
and `result.json`. `archive_run()` writes this file next to the existing ones.
`parameters.csv` and the other archive files do not change.

- Standard JSON only: a missing number is `null`, never `NaN`. Python writes
  the shortest decimal that restores the same double, so values survive a round
  trip exactly.
- `user_metadata` accepts JSON types only. Anything else is an error when the
  result is built, because it could not be copied unchanged.
- The host name and absolute paths are left out, so that the file can be sent
  to someone else. They stay in `provenance.json`.

**An invalid result has no values.** With status `failed` or `rejected`, every
`estimate` and `std` that the run would have determined, the covariance and the
fitted frames are `null` with a reason.
A reader that ignores `status`, in any language, then finds nothing to use.
`read_result()` raises on such a file unless called with `allow_invalid=True`,
which returns the object for its reasons and metrics. The diagnostic numbers
stay on the solver object and in the run archive.

**Versions.** An optional key may be added without a new version, and readers
ignore keys they do not know. Removing a key, or changing a meaning or a unit,
increases `schema_version`. A reader refuses a version newer than its own. The
number is separate from `SCHEMA_VERSION` of `stages.json` and `verdict.json`.

The JSON Schema ships with the package and is published with the docs. CI
validates written files against it. `jsonschema` is a development dependency;
users do not need it.

### 3. Parameters

| Field | Content |
|---|---|
| `name` | the existing parameter name |
| `kind` | a fixed vocabulary, for example `joint_placement`, `joint_offset`, `compliance`, `loop_frame`, `mass`, `first_moment`, `inertia`, `viscous_friction`, `base_parameter` |
| `description` | one sentence with the axis and the frame in which the value is expressed |
| `joint`, `body` | the model element, or `null` |
| `unit` | always present; `1` for a dimensionless value |
| `nominal` | value before the run, or `null` with a reason |
| `estimate` | complete value after the run, not a correction to add to `nominal` |
| `std` | absolute standard deviation in `unit`, or `null` with a reason |
| `state` | `estimated` or `fixed` |

Geometric errors have a nominal value of 0, so their estimate is the error
itself. The description says how it is applied.

Units follow the joint type:

| Parameter | Revolute | Prismatic |
|---|---|---|
| joint offset | rad | m |
| compliance | rad/(N·m) | m/N |
| `Ia` | kg·m² | kg |
| `fv` | N·m·s/rad | N·s/m |
| `fs`, `off` | N·m | N |

Mass, first moments and link inertia are in kg, kg·m and kg·m². A base
parameter is a sum, and its unit is that of its terms.

A custom parameter has no unit that FIGAROH can derive. Its definition gets an
optional `unit` key. A run with a custom parameter still solves without it, but
building the result is an error that names the parameter and the key.

Units are never guessed from a name alone. A parameter that the
builder does not recognise is an error.

### 4. Uncertainty

The covariance is in absolute units and belongs to the estimator that produced
the values:

| Estimator | Covariance | `kind` |
|---|---|---|
| Calibration, least squares | as `calc_stddev()` | `least_squares` |
| Calibration, `map` or `map_cv` | as `calc_stddev()`, includes the priors | `posterior` |
| Identification, ordinary least squares | the matrix that `relative_stdev()` discards | `least_squares` |
| Identification, `wls: true` | inverse of the weighted normal matrix | `weighted_least_squares` |
| Identification, reconstruction or physical fit | `null`: no uncertainty is propagated through these today | — |

Each `std` is the square root of the matching diagonal entry, unrounded. With
no residual degrees of freedom, both are `null` with that reason. The
existing percentage keys keep their values.

A fixed parameter has `std: null` with the reason that it was not estimated,
because 0 would claim certainty.

### 5. Frames

A frame is a complete transform:

| Field | Content |
|---|---|
| `role` | `base`, `tool` or `camera` |
| `parent`, `child` | names of the two frames |
| `xyz`, `quaternion_xyzw` | pose of `child` in `parent`: a point in `child` maps to `parent` by this transform. Metres and a unit quaternion, as in the closed-loop parameter file |
| `state` | `estimated`, `partly_estimated` or `fixed` |
| `parameters` | names of the fitted parameters behind it |
| `marker`, `session` | for a tool point, and for a frame that differs per session |

Frames that were given as known are listed as `fixed`, with the transform that
the solver used. A `partly_estimated` frame names the components that were
held. The six numbers of each fitted frame remain in `parameters`, where their
uncertainty is.

### 6. Dependent parameters

Neither task determines every physical parameter, and the file must say so.

- **Identification.** For a base parameter, `redundancy` gives its terms as
  standard parameter names and coefficients. A reader does not have to parse
  `Izz_j1 + 0.5*mx_j2`. The nominal value is the same sum over the model.
- **Calibration.** `redundancy` lists the parameters that were held because the
  data cannot separate them, and those absorbed by the base frame. The values
  of the kept parameters include the effect of the others.
- **Closed loops.** The parameter file of 1.6.0 remains the complete
  description of the calibrated robot. The result file reports the same fitted
  values and does not replace it.

### 7. Script API

```python
from figaroh.calibration import calibrate
from figaroh.identification import identify

result = calibrate(robot, observations, settings, validation=None)
result = identify(robot, trajectory, settings, validation=None)
```

- `observations` is a `PoseObservations` and `trajectory` a `TrajectoryData`.
  `validation` has the same type.
- `settings` is a dictionary with the keys of the YAML file. It goes through
  the same variable expansion, task inheritance, validation and conversion,
  from the point where the file has been read. A wrong key gives the same
  error. `extends` needs a file, so it is refused in a dictionary with a
  message to use `parse_configuration(path)`, whose return value is accepted.
- Data come only from the arguments. Data paths in `settings` are not opened,
  and may be absent. This lets one settings file serve both routes. The result
  records that the data came from memory.
- The functions do not print, plot or write. Warnings go to the module loggers.
- They work on a copy of the robot's model and of the settings, so calls cannot affect
  each other or the caller's objects.
- The warning about the default cost function is not raised when `noise_std` is
  set, because the measurements are then already weighted.
- They run the same `BaseCalibration` and `BaseIdentification` code through a
  small internal subclass. The numbers are identical to those of the file route.
- A fit that fails returns a result with status `failed`. Wrong input raises.

`calibrated_model(robot, result)` returns a new model with the geometric
corrections applied. This connects the two calls: calibrate, then identify on
the calibrated model. It refuses an invalid result, a result for another model,
compliance, which a rigid model cannot hold, and closed loops, for which it
names `load_closed_loop_parameters()`.

The base classes stay the way to add robot-specific processing, plots and
reports. `figaroh.integration` stays experimental; whether it should wrap
`identify()` is a separate question.

### 8. Old keys and settings objects (Q4.2)

- `self.result` and `results_data` stay plain dictionaries with every key and
  value they have now. In 1.7.0 the docs name `EstimationResult` as the
  replacement, without a runtime warning.
- A `DeprecationWarning` on the old keys starts once FIGAROH's own reports,
  archive and the examples read the typed result. The keys are not removed in
  2.0, as decided on 2026-12-12.
- 1.7.0 adds no typed settings class. Settings stay a dictionary checked by the
  existing validation. The internal configuration dictionaries are changed by
  the solvers while they run, so freezing them belongs with the class splits of
  Q4.3 in 1.9.0.

### 9. Boundary with composition (S4)

Composition in 1.8.0 will combine linear regressor terms and nonlinear residual
terms. This record fixes only what it must report:

- each term adds its parameters to the same `parameters` list, with a unit and
  a kind;
- the covariance covers all of them in one stated order;
- a list `terms`, with the name, weight and parameters of each term, is an
  optional key that S4 may add without a new schema version.

Term interfaces, weighting rules and how terms are registered remain with #67.

### Stability

`figaroh.results`, `calibrate`, `identify` and `calibrated_model` are
experimental in 1.7.0. They become public once both reference workflows use
them. The meaning of a `schema_version` holds from the first release, because
files outlive the code that wrote them.

## Alternatives and consequences

- **Two result types, one per task.** Closer to today's classes, but a program
  that reads results would need two readers for the same questions. The
  task-specific part is small: `redundancy` and the vocabulary of `kind`.
- **YAML, or both formats.** YAML is easier to edit, but nobody should edit
  this file. It has several number notations for the same value, and a second
  format doubles the round-trip tests.
- **Extend `parameters.csv`.** It has readers that expect two columns, and a
  table cannot hold a covariance or frames.
- **Write the numbers of a failed fit with a status flag.** This helps
  diagnosis, but relies on each reader to check the flag. The archive already
  serves diagnosis.
- **Make `self.result` a typed object now.** This would break every example at
  once and mix a data change with an API change.
- **Make the script API a new solver path.** It could drop old structure, but
  two paths would have to be kept numerically equal.

Costs: the builder must know the meaning and unit of each parameter
family, so a new family needs an entry there. For a large calibration the
covariance dominates the file size. Until the old keys are deprecated, two
views of a result exist, and tests must keep them equal.

## Validation and implementation

Three core pull requests, in order. Each has its examples work.

1. **#302: type and file.** `figaroh.results`, the builder for both tasks, the
   schema and the archive.
2. **#301: script API.** `calibrate`, `identify`, `calibrated_model`, and
   configuration from a dictionary.
3. **Q4.2: consumers.** One calibration and one identification reference in
   figaroh-examples read the typed result. Its issue is opened when this record
   is accepted.

Acceptance, besides the criteria on the issues:

- Default results are numerically unchanged, and `parameters.csv` is
  byte-identical on both references.
- Write, read and compare gives an equal object for: calibration with sessions,
  several markers, a camera anchor, a known frame, MAP and closed loops;
  identification with ordinary and weighted least squares, and with an accepted
  and a rejected physical fit.
- Frame directions are tested with a transform that is not its own inverse, by
  predicting a measurement from the file alone.
- The absolute standard deviations reproduce the existing percentages after
  rounding, for ordinary and for weighted least squares.
- A failed fit and a rejected estimate have no estimated number in the
  file, and `read_result()` raises on them.
- The script and file routes give identical arrays. Repeated calls give the
  same result and leave the robot's model and the settings unchanged.
- One script calibrates and then identifies a simulated arm without a subclass
  or a file.

Parts 1 and 3 are implemented with #302. Part 2 is implemented with #301, except
for its examples work. The statements about current behaviour come from reading
the code at `4727d44`, not from new experiments.

Q4.1, the cleanup of `utils/error_handling.py`, does not depend on this record.

## Confirmed points

The maintainer accepted all six proposals on 2026-12-30.

| # | Question | Decision |
|---|---|---|
| 1 | One result type, or one per task? | One, `EstimationResult` |
| 2 | JSON only, or also YAML? | JSON only |
| 3 | Does the file of a failed or rejected run contain the numbers? | No, only reasons and metrics |
| 4 | Data paths in `settings` when the data are passed as arguments | Ignored and recorded, not an error |
| 5 | Typed settings classes, which the plan lists under Q4.2 | Move to Q4.3 (1.9.0) |
| 6 | When do the old result keys start to warn? | After core and the examples have moved, not in 1.7.0 |
