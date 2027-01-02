# Identify a payload

`identify_payload()` estimates the mass, centre of mass and inertia of what a
robot carries, from joint torques. The parameters of the robot stay fixed, so
you need no long exciting motion for the whole arm.

The function is [experimental](../api/stability.md#experimental-areas). It
returns the same [result type](../api/results.md) as `identify()`, and prints,
plots and writes nothing.

```python
from figaroh.data import TrajectoryData
from figaroh.identification import identify_payload

def recording(t, q, dq, ddq, torque):
    return TrajectoryData(
        t=t, joint_names=joint_names, q=q, dq=dq, ddq=ddq,
        effort=torque, effort_kind="joint_torque", effort_unit="N·m",
    )

result = identify_payload(
    robot,
    recording(*with_payload),
    frame="tool0",
    unloaded=recording(*without_payload),
)
for p in result.parameters:
    print(p.name, p.estimate, p.std, p.unit, p.estimate_reason or "")
```

The model of `robot` must not contain the payload. Filter the signals first:
the function uses them as they are.

## Choose the recordings

| You record | You get | Use it when |
|---|---|---|
| The same motion without and with the payload (`unloaded=`) | All ten parameters | You can. Robot model and friction errors common to both cancel |
| One motion with the payload | All ten parameters, with the errors of the robot model in them | The robot model is good |
| Postures at rest (`static=True`), one or two recordings | Mass and centre of mass | You cannot move fast, or need no inertia |

For two recordings, repeat the same motion as closely as you can. The samples
need not match one to one. The more the motions differ, the less cancels.

In 12 simulations of a 6-joint arm with a payload of 2 kg, 5 % random error on
each link mass and 0.02 N·m of noise, the RMS error of the payload mass was 40 g
with one recording, 5 g with two different motions, and below 0.1 g with the
same motion twice.

## Read the result

| Names | Meaning |
|---|---|
| `m_payload` | Mass |
| `mx_payload` … `mz_payload` | Mass times centre of mass, in `frame` |
| `Ixx_payload` … `Izz_payload` | Inertia about the origin of `frame` |
| `cx_payload` … `cz_payload` | Centre of mass, in `frame` |
| `Icxx_payload` … `Iczz_payload` | Inertia about the centre of mass, with the axes of `frame` |

Most robot controllers ask for the mass, `c*` and sometimes `Ic*`. Check the
frame and the axes your controller expects.

- **A parameter the data does not determine has no value.** `estimate` is
  `None`, `estimate_reason` says why, and `redundancy.held` lists them all.
- **The values are those of a possible body.** When noise alone would give a
  negative mass or an invalid inertia, the fit is repeated within the physical
  limits. The metric `physical.limit_active` is then 1, and `std` is that of the
  fit without limits.
- **The status is `failed`** when no value could be computed.

## Uncertainty

`std` covers the noise of the efforts. It does not know about errors of the
robot model unless you give their size:

```python
result = identify_payload(robot, loaded, "tool0", link_mass_std=0.05)
```

`link_mass_std=0.05` says that the link masses are known to about 5 %, each one
independently. The metrics `fit.mass_std_from_noise` and
`fit.mass_std_from_robot_model` show both parts.

With two recordings of the same motion, `std` is larger than the real error: the
residual still contains the model error that cancels in the payload.

!!! warning "Filtered signals make `std` too small"
    The noise is assumed independent from one sample to the next. Filtering and
    a high sampling rate break this. Keep about one sample per filter period, for
    example with the `mask` of `TrajectoryData`.

Give `effort_std`, one value per joint, when the joints have different noise.
Small wrist joints then count as they should.

## Friction and choice of joints

- `friction=("viscous", "coulomb", "offset")` fits these terms for each joint.
  With one recording it removes a large error. With two recordings it helps when
  the motions differ.
- `joints=[...]` uses the efforts of some joints only, for example when others
  have no usable torque signal.

## Limits

If the robot has a force/torque sensor at the wrist, use
[that sensor](force-torque.md) instead: joint friction does not disturb it.

Moving loads, liquids and online estimation are not supported. Payload
deflection of the joints is part of [calibration](calibration.md).

## Reference

The reasons for this design are in the
[decision record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/payload-identification.md).

::: figaroh.identification.payload
    options:
      show_root_heading: false
      members: [identify_payload]
