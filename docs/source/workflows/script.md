# Use FIGAROH from a script

`calibrate()` and `identify()` take your data as arrays and your settings as a
dictionary. You need no subclass, configuration file or data file. Both return
the same [result type](../api/results.md), and print, plot and write nothing.

These functions are [experimental](../api/stability.md#experimental-areas).
The numbers are those of `BaseCalibration` and `BaseIdentification` with the
same data and settings.

## Both tasks in one script

Describe both tasks once. The keys are those of a
[configuration file](../concepts/config_parameters.md).

```python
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

Calibrate the geometry from one measured point (`points` has one row of x, y, z
in metres per posture):

```python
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

```python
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

| | `calibrate()` | `identify()` |
|---|---|---|
| Data | `PoseObservations`: postures and measured poses | `TrajectoryData`: positions and efforts over time |
| Held-out data | `validation=` another `PoseObservations` | `validation=` another `TrajectoryData` |
| Joints | `joints.active_joints` | The same; without it, every joint of the trajectory |
| Result | Joint errors, and base and tool frames | Base parameters |
| Failed fit | Status `failed`, no values | Status `failed` or `rejected`, no values |

Wrong input raises an exception. A fit that does not work returns a result, so
check `result.valid`.

## Settings

- **From a file:** pass `parse_configuration("config.yaml")` from
  `figaroh.utils.config_parser`. Use it for a file with `extends`, which a
  dictionary cannot have.
- **Data paths** in the settings are not opened. The result says that the data
  came from memory.
- **Sampling rate:** `signal_processing.sampling_frequency` sets the filter. A
  warning tells you when it does not match `t`.
- **Velocities and accelerations:** give `dq` and `ddq` in `TrajectoryData` when
  you can, for example from `np.gradient`. Derived ones are least accurate in
  the first and last samples of a recording.

- **Measurement noise:** give it in metres and radians, under
  `parameters.estimation`:

    ```yaml
    estimation:
      measurement_noise: {position: 0.0005, orientation: 0.001}
    ```

    It weights the measurements with every method. Without it, positions and
    angles are weighted as if their noise were 0.001 m and 0.01 rad. A warning
    tells you when the residuals are more than ten times larger or smaller than
    the noise you gave.

!!! warning "`noise_std` and `std_*` are not in metres"
    The older key `noise_std`, and `noise_std` in `PoseObservations`, apply to
    residuals already divided by 0.001 m and 0.01 rad: a noise of 0.5 mm is
    `0.5`. Use `measurement_noise` unless you need one noise per posture.

## The calibrated model

`calibrated_model()` returns a copy of the robot with the joint offsets or joint
placements applied. The base and tool frames are not part of the robot model;
read them from `calibration.frames`.

It refuses a failed calibration, the result of another model, joint compliance,
and robots with [closed loops](../concepts/closed_loops.md).

## When to subclass instead

Use `BaseCalibration` or `BaseIdentification` when you need your own cost
function, your own parameters, or a robot with continuous joints in
identification. The [calibration](calibration.md) and
[identification](identification.md) guides show how.

## Reference

::: figaroh.calibration.script
    options:
      show_root_heading: false
      members: [calibrate, calibrated_model]

::: figaroh.identification.script
    options:
      show_root_heading: false
      members: [identify]
