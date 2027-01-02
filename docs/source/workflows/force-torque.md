# Calibrate a force/torque sensor

A six-axis force/torque sensor reads the weight and inertia of everything mounted
on it, plus a constant bias. `identify_sensor_load()` estimates both from a
recording without contact. `compensate_wrench()` then removes them, so that only
the contact wrench remains.

These functions are [experimental](../api/stability.md#experimental-areas). They
print, plot and write nothing.

```python
from figaroh.identification import (
    SensorMotion, compensate_wrench, identify_sensor_load,
)

motion = SensorMotion.from_joints(robot, "wrist_ft_link", joint_names, q, dq, ddq)
result = identify_sensor_load(motion, wrench, direction="load_on_sensor")
for p in result.parameters:
    print(p.name, p.estimate, p.std, p.unit, p.estimate_reason or "")

contact = compensate_wrench(result, other_motion, other_wrench)
print(contact.mean, contact.mean_std)
```

`wrench` has one row per sample: three forces in N, then three moments in N·m.

## Describe the sensor

| What | Convention |
|---|---|
| Frame | Forces and moments are in the axes of the sensor frame |
| Reference point | Moments are about the origin of that frame |
| `direction="load_on_sensor"` | The sensor reads what the load applies to it. At rest, after removing the bias, the force points **down** |
| `direction="sensor_on_load"` | The opposite. The force points **up** |

The data sheet often does not state the direction. Try both: the wrong one leaves
a much larger residual (`fit.residual_rms_fx` and the others) and usually sets
`physical.limit_active` to 1.

## Give the motion

| You have | Use |
|---|---|
| Joint positions and a robot model | `SensorMotion.from_joints(robot, frame, joint_names, q, dq, ddq)` |
| Measured poses of the sensor, no robot model | `SensorMotion.from_poses(t, position, rotation)` |
| Postures at rest | Either one with `static=True` |

Filter the signals first, and the wrench with the same filter. `from_poses()`
derives the poses twice, which amplifies noise.

With poses, `gravity` is in the fixed frame of the poses. The default is for a
fixed frame whose z axis points up.

## Choose the recording

- **Postures at rest:** at least three clearly different orientations give the
  mass, the centre of mass and the bias. The inertia has no value.
- **Motion:** all ten parameters and the bias. The inertia of a small load is
  hard to see; check its `std`.
- **Tilt the sensor about two axes.** Turning it about the vertical does not
  separate the weight from the bias. Below 0.05 rad (RMS, about 3°) about an axis,
  the affected values have no estimate and say why. Larger tilts give better
  values: see `fit.tilt_first` and `fit.tilt_second`.

## Read the result

| Names | Meaning |
|---|---|
| `m_load`, `mx_load` … `mz_load` | Mass, and mass times centre of mass |
| `Ixx_load` … `Izz_load` | Inertia about the origin of the sensor frame |
| `cx_load` … `cz_load` | Centre of mass in the sensor frame |
| `Icxx_load` … `Iczz_load` | Inertia about the centre of mass |
| `bias_fx` … `bias_tz` | What the sensor reads without any load |

The load includes the part of the sensor itself beyond its measuring element. To
get the mass of an object alone, subtract the result of a recording without it.

`std` assumes noise that is independent from one sample to the next. Filtered
signals break this: pass a `mask` that keeps about one sample per filter period.
Give `wrench_std`, the noise of each channel, when you know it.

## Read the contact wrench

`compensate_wrench()` returns the wrench that **the environment applies to the
load**, whatever the `direction` of the sensor. A table that carries the load
gives a force that points up.

Use `at=` for another frame fixed to the load, such as the tip of a tool. It is
the pose of that frame in the sensor frame (`pinocchio.SE3`). The moment is then
about its origin, in its axes.

`std` is the uncertainty of one sample. `mean_std` is that of the mean: errors of
the load and the bias are common to all samples and do not average out.

If the recording moves and the inertia is unknown, the function refuses. For slow
motions, a `SensorMotion` with `static=True` neglects the inertial forces.

## Limits

Cross-talk between channels, temperature drift and moving loads are not modelled.
The bias of many sensors drifts: identify it again in each session.

The reasons behind these choices are in the
[decision record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/force-torque-sensor-load.md).

## Reference

::: figaroh.identification.force_torque
    options:
      show_root_heading: false
      members: [SensorMotion, identify_sensor_load, compensate_wrench, ContactWrench]
