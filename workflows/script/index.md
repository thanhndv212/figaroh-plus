# Use FIGAROH from a script

`calibrate()` and `identify()` take your data as arrays and your settings as a dictionary. You need no subclass, configuration file or data file. Both return the same [result type](https://thanhndv212.github.io/figaroh-plus/api/results/index.md), and print, plot and write nothing.

These functions are [experimental](https://thanhndv212.github.io/figaroh-plus/api/stability/#experimental-areas). The numbers are those of `BaseCalibration` and `BaseIdentification` with the same data and settings.

## Both tasks in one script

Describe both tasks once. The keys are those of a [configuration file](https://thanhndv212.github.io/figaroh-plus/concepts/config_parameters/index.md).

```
settings = {
    "tasks": {
        "common": {"joints": {"active_joints": joint_names}},
        "calibration": {
            "inherits_from": "common",
            "kinematics": {"base_frame": "universe", "tool_frame": tool_frame},
            "parameters": {"calibration_level": "joint_offset"},
            "measurements": {
                "markers": [
                    {
                        "reference_joint": joint_names[-1],
                        # x, y, z, and three angles
                        "measurable_dof": [True, True, True, False, False, False],
                    }
                ]
            },
        },
        "identification": {
            "inherits_from": "common",
            "signal_processing": {"sampling_frequency": 100.0, "cutoff_frequency": 10.0},
        },
    }
}
```

Calibrate the geometry from one measured point (`points` has one row of x, y, z in metres per posture):

```
import numpy as np

from figaroh.calibration import calibrate, calibrated_model
from figaroh.data import PoseObservations

values = np.full((len(q), 1, 6), np.nan)
values[:, 0, :3] = points
observations = PoseObservations(
    joint_names=joint_names,
    q=q,
    values=values,
    point_names=("1",),
    measurability=[[1, 1, 1, 0, 0, 0]],
)
calibration = calibrate(robot, observations, settings)
for p in calibration.parameters:
    print(p.name, p.estimate, p.std, p.unit)
```

Then identify the dynamics on the corrected geometry:

```
from figaroh.data import TrajectoryData
from figaroh.identification import identify

trajectory = TrajectoryData(
    t=t,
    joint_names=joint_names,
    q=motion,
    effort=torque,
    effort_kind="joint_torque",
    effort_unit="N·m",
)
corrected = calibrated_model(robot, calibration)
identification = identify(corrected, trajectory, settings)
print(identification.status, identification.quality)
```

To keep a result, write it with `figaroh.results.write_result(result, path)`.

## How the two tasks compare

|               | `calibrate()`                                   | `identify()`                                        |
| ------------- | ----------------------------------------------- | --------------------------------------------------- |
| Data          | `PoseObservations`: postures and measured poses | `TrajectoryData`: positions and efforts over time   |
| Held-out data | `validation=` another `PoseObservations`        | `validation=` another `TrajectoryData`              |
| Joints        | `joints.active_joints`                          | The same; without it, every joint of the trajectory |
| Result        | Joint errors, and base and tool frames          | Base parameters                                     |
| Failed fit    | Status `failed`, no values                      | Status `failed` or `rejected`, no values            |

Wrong input raises an exception. A fit that does not work returns a result, so check `result.valid`.

## Settings

- **From a file:** pass `parse_configuration("config.yaml")` from `figaroh.utils.config_parser`. Use it for a file with `extends`, which a dictionary cannot have.

- **Data paths** in the settings are not opened. The result says that the data came from memory.

- **Sampling rate:** `signal_processing.sampling_frequency` sets the filter. A warning tells you when it does not match `t`.

- **Velocities and accelerations:** give `dq` and `ddq` in `TrajectoryData` when you can, for example from `np.gradient`. Derived ones are least accurate in the first and last samples of a recording.

- **Measurement noise:** give it in metres and radians, under `parameters.estimation`:

  ```
  estimation:
    measurement_noise: {position: 0.0005, orientation: 0.001}
  ```

  It weights the measurements with every method. Without it, positions and angles are weighted as if their noise were 0.001 m and 0.01 rad. A warning tells you when the residuals are more than ten times larger or smaller than the noise you gave.

`noise_std` and `std_*` are not in metres

The older key `noise_std`, and `noise_std` in `PoseObservations`, apply to residuals already divided by 0.001 m and 0.01 rad: a noise of 0.5 mm is `0.5`. Use `measurement_noise` unless you need one noise per posture.

## The calibrated model

`calibrated_model()` returns a copy of the robot with the joint offsets or joint placements applied. The base and tool frames are not part of the robot model; read them from `calibration.frames`.

It refuses a failed calibration, the result of another model, joint compliance, and robots with [closed loops](https://thanhndv212.github.io/figaroh-plus/concepts/closed_loops/index.md).

## When to subclass instead

Use `BaseCalibration` or `BaseIdentification` when you need your own cost function, your own parameters, or a robot with continuous joints in identification. The [calibration](https://thanhndv212.github.io/figaroh-plus/workflows/calibration/index.md) and [identification](https://thanhndv212.github.io/figaroh-plus/workflows/identification/index.md) guides show how.

## Reference

Calibrate from a script, without a subclass or files (#301).

## `calibrate(robot, observations, settings, validation=None)`

Calibrate the geometry of a robot from measured poses.

Experimental (#301). It runs :class:`BaseCalibration` with its default residuals, and prints, plots and writes nothing. The arguments are not changed. Warnings go to the `figaroh` loggers.

Parameters:

| Name           | Type               | Description                                                                                                                                                            | Default    |
| -------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `robot`        |                    | a :class:~figaroh.tools.robot.Robot, or any object with a Pinocchio model and a reference posture q0.                                                                  | *required* |
| `observations` | `PoseObservations` | the measured poses. Masked postures are not used.                                                                                                                      | *required* |
| `settings`     | `dict`             | the content of a configuration file, or the return value of :func:~figaroh.utils.config_parser.parse_configuration. Data paths in it are not opened and may be absent. | *required* |
| `validation`   | `PoseObservations` | held-out poses, used only for the validation metrics.                                                                                                                  | `None`     |

Returns:

| Name               | Type               | Description                               |
| ------------------ | ------------------ | ----------------------------------------- |
| `EstimationResult` | `EstimationResult` | with status failed and no values when the |
|                    | `EstimationResult` | solver did not converge.                  |

Raises:

| Type               | Description                                 |
| ------------------ | ------------------------------------------- |
| `TypeError`        | an argument has the wrong type.             |
| `ValueError`       | the observations do not match the settings. |
| `CalibrationError` | the settings or the data cannot be used.    |

Source code in `src/figaroh/calibration/script.py`

```
def calibrate(robot, observations, settings, validation=None) -> EstimationResult:
    """Calibrate the geometry of a robot from measured poses.

    Experimental (#301). It runs :class:`BaseCalibration` with its default
    residuals, and prints, plots and writes nothing. The arguments are not
    changed. Warnings go to the ``figaroh`` loggers.

    Args:
        robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
            Pinocchio ``model`` and a reference posture ``q0``.
        observations (PoseObservations): the measured poses. Masked postures
            are not used.
        settings (dict): the content of a configuration file, or the return
            value of :func:`~figaroh.utils.config_parser.parse_configuration`.
            Data paths in it are not opened and may be absent.
        validation (PoseObservations): held-out poses, used only for the
            validation metrics.

    Returns:
        EstimationResult: with status ``failed`` and no values when the
        solver did not converge.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the observations do not match the settings.
        CalibrationError: the settings or the data cannot be used.
    """
    check_type("observations", observations, PoseObservations)
    if validation is not None:
        check_type("validation", validation, PoseObservations)
    check_settings(settings)
    calib = _ScriptCalibration(robot, observations, settings, validation)
    calib.initialize()
    _note_weights(calib)
    try:
        calib.solve(enable_logging=False, report=False)
    except np.linalg.LinAlgError as e:
        logger.warning("the calibration failed: %s", e)
        return calib.estimation_result()
    result = calib.estimation_result()
    if result.valid:
        _check_noise_units(calib)
    return result
```

## `calibrated_model(robot, result)`

A copy of `robot` whose model has the calibrated joint geometry.

Experimental (#301). Pass it to :func:`figaroh.identification.identify`. Only joint offsets and joint placements are applied. The base, camera and tool frames say where the measuring device and the markers are; they stay in `result.frames`.

The copy has no URDF file (`robot_urdf` is None), because no file describes its model.

Parameters:

| Name     | Type               | Description                                  | Default    |
| -------- | ------------------ | -------------------------------------------- | ---------- |
| `robot`  |                    | the robot that was given to :func:calibrate. | *required* |
| `result` | `EstimationResult` | its result, or one read from a file.         | *required* |

Raises:

| Type                 | Description                                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------------ |
| `InvalidResultError` | the calibration failed.                                                                                      |
| `ResultError`        | the result is not a calibration of this model, or has corrections that a rigid open-chain model cannot hold. |

Source code in `src/figaroh/calibration/script.py`

```
def calibrated_model(robot, result: EstimationResult):
    """A copy of ``robot`` whose model has the calibrated joint geometry.

    Experimental (#301). Pass it to
    :func:`figaroh.identification.identify`. Only joint offsets and joint
    placements are applied. The base, camera and tool frames say where the
    measuring device and the markers are; they stay in ``result.frames``.

    The copy has no URDF file (``robot_urdf`` is None), because no file
    describes its model.

    Args:
        robot: the robot that was given to :func:`calibrate`.
        result (EstimationResult): its result, or one read from a file.

    Raises:
        InvalidResultError: the calibration failed.
        ResultError: the result is not a calibration of this model, or has
            corrections that a rigid open-chain model cannot hold.
    """
    check_type("result", result, EstimationResult)
    if result.task != "calibration":
        raise ResultError(f"the result is of an {result.task}, not of a calibration")
    if not result.valid:
        raise InvalidResultError(
            f"the calibration is {result.status}: {result.status_reason}"
        )
    new = copy_robot(robot)
    model = new.model
    _check_same_model(robot, model, result)
    if result.method.settings.get("closed_loops"):
        raise ResultError(
            "the model of a robot with closed loops cannot hold the corrections "
            "of its loops; use figaroh.tools.closed_loop_export."
            "load_closed_loop_parameters()"
        )
    fitted = [p for p in result.parameters if p.state == "estimated"]
    compliant = [p.name for p in fitted if p.kind == "compliance"]
    if compliant:
        raise ResultError(f"a rigid model cannot hold the compliance {compliant}")
    joint_errors = [p for p in fitted if p.joint is not None]
    if not joint_errors:
        logger.warning("the calibration estimated no joint parameter to apply")
    corrections: dict = {}
    for p in joint_errors:
        template = {"joint_offset": JOINT_OFFSETTPL, "joint_placement": FULL_PARAMTPL}
        names = [f"{t}_{p.joint}" for t in template.get(p.kind, ())]
        if p.name not in names or not model.existJointName(p.joint):
            raise ResultError(f"cannot apply '{p.name}' ({p.kind}) to the model")
        key = (p.kind, model.getJointId(p.joint))
        corrections.setdefault(key, np.zeros(6))[names.index(p.name)] = p.estimate
    for (kind, joint), value in corrections.items():
        if kind == "joint_offset":
            for axis in np.flatnonzero(value):
                value[axis] *= _axis_sign(model, joint, axis)
            apply_joint_offset(model, joint, value)
        else:
            update_joint_placement(model, joint, value)
    new.data = model.createData()
    if hasattr(new, "robot_urdf"):
        new.robot_urdf = None
    return new
```

Identify from a script, without a subclass or files (#301).

## `identify(robot, trajectory, settings, validation=None)`

Identify the dynamic parameters of a robot from a recorded motion.

Experimental (#301). It runs :class:`BaseIdentification`, and prints, plots and writes nothing. The arguments are not changed. Warnings go to the `figaroh` loggers. As in `solve()`, the fit uses every tenth sample of the filtered signals.

Parameters:

| Name         | Type             | Description                                                                                                                                                                                                        | Default    |
| ------------ | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| `robot`      |                  | a :class:~figaroh.tools.robot.Robot, or any object with a Pinocchio model and a reference posture q0, such as the return value of :func:figaroh.calibration.calibrated_model.                                      | *required* |
| `trajectory` | `TrajectoryData` | positions and joint efforts. Missing velocities and accelerations are derived. Its joints must be joints.active_joints, in that order; without that setting, all its joints are active.                            | *required* |
| `settings`   | `dict`           | the content of a configuration file, or the return value of :func:~figaroh.utils.config_parser.parse_configuration. Data paths in it are not opened and may be absent. problem.wls selects weighted least squares. | *required* |
| `validation` | `TrajectoryData` | a held-out motion, used only for the validation metrics.                                                                                                                                                           | `None`     |

Returns:

| Name               | Type               | Description                                            |
| ------------------ | ------------------ | ------------------------------------------------------ |
| `EstimationResult` | `EstimationResult` | without values when its status is failed (the          |
|                    | `EstimationResult` | fit broke down) or rejected (select_stage asked for an |
|                    | `EstimationResult` | estimate that did not meet its conditions).            |

Raises:

| Type         | Description                                      |
| ------------ | ------------------------------------------------ |
| `TypeError`  | an argument has the wrong type.                  |
| `ValueError` | the settings are wrong or do not match the data. |

Source code in `src/figaroh/identification/script.py`

```
def identify(robot, trajectory, settings, validation=None) -> EstimationResult:
    """Identify the dynamic parameters of a robot from a recorded motion.

    Experimental (#301). It runs :class:`BaseIdentification`, and prints,
    plots and writes nothing. The arguments are not changed. Warnings go to
    the ``figaroh`` loggers. As in ``solve()``, the fit uses every tenth
    sample of the filtered signals.

    Args:
        robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
            Pinocchio ``model`` and a reference posture ``q0``, such as the
            return value of :func:`figaroh.calibration.calibrated_model`.
        trajectory (TrajectoryData): positions and joint efforts. Missing
            velocities and accelerations are derived. Its joints must be
            ``joints.active_joints``, in that order; without that setting,
            all its joints are active.
        settings (dict): the content of a configuration file, or the return
            value of :func:`~figaroh.utils.config_parser.parse_configuration`.
            Data paths in it are not opened and may be absent.
            ``problem.wls`` selects weighted least squares.
        validation (TrajectoryData): a held-out motion, used only for the
            validation metrics.

    Returns:
        EstimationResult: without values when its status is ``failed`` (the
        fit broke down) or ``rejected`` (``select_stage`` asked for an
        estimate that did not meet its conditions).

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the settings are wrong or do not match the data.
    """
    check_type("trajectory", trajectory, TrajectoryData)
    if validation is not None:
        check_type("validation", validation, TrajectoryData)
    check_settings(settings)
    ident = _ScriptIdentification(robot, trajectory, settings, validation)
    ident.initialize()
    try:
        ident.solve(
            plotting=False,
            report=False,
            wls=bool(ident.identif_config.get("wls", False)),
        )
    except np.linalg.LinAlgError as e:
        if not any(s.stage == "fit" and s.status == "failed" for s in ident.stages):
            raise
        logger.warning("the identification failed: %s", e)
    return ident.estimation_result()
```
