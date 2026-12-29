# Robots with closed loops

Some robots have loops in their mechanism: a four-bar linkage, a parallelogram arm, a knee driven through a rod, a platform on six legs. Part of their joints are passive, and no sensor measures them. FIGAROH can calibrate such a robot from the measured poses of a marker, as it does for an open chain.

You describe the loops in the configuration. At every posture FIGAROH solves the passive joints from the measured ones, then fits the errors of the joints and of the frames where the loops close.

## Prepare the model

A URDF describes a tree, so cut each loop once. Leave out one connection of the loop, and add a frame on each side of the cut, at the point where the two parts meet. In a URDF, a link attached with a fixed joint gives such a frame.

For a four-bar, the tree has the crank and coupler on one branch and the rocker on the other. `tip_a` is the end of the rocker and `tip_b` is the point of the coupler that it's pinned to:

```
ground ── crank ── coupler ── tip_b
   │                  └────── marker
   └───── rocker ──────────── tip_a      tip_a and tip_b coincide on the robot
```

## Describe the loops

```
tasks:
  calibration:
    joints:
      active_joints: [crank]          # the measured joints, all the others are passive
    kinematics:
      tool_frame: marker
      closed_loops:
        reference_posture: {crank: 1.0, coupler: -1.0, rocker: 1.0}
        loops:
          - name: bar
            frame_a: tip_a
            frame_b: tip_b
            axes: [x, y]
```

The data file has one column per joint of `active_joints`, and no column for the passive joints. A measured joint must be `revolute` or `prismatic` in the URDF, not `continuous`. Passive joints can be of any type.

| Key of `closed_loops` | Meaning                                                                                                                                                                                       |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `reference_posture`   | Required. A posture where the loops nearly close, as `{joint: position}`, in rad or m. Joints you leave out are at their neutral position. A floating joint takes `[x, y, z, qx, qy, qz, qw]` |
| `loops`               | Required. One entry per cut, with `name`, `frame_a`, `frame_b` and `axes`                                                                                                                     |
| `axes`                | What the connection blocks, among `x`, `y`, `z`, `rx`, `ry`, `rz`, in the axes of `frame_a`                                                                                                   |
| `couplings`           | Optional. For a sensor that reads the sum of two joints: `{measured: {joint: other, ratio: r}}` means `measured = reading + r * other`                                                        |
| `parameters`          | Optional. The names of the errors to consider. The default is all of them                                                                                                                     |
| `joint_noise_std`     | Optional. Standard deviation of the measured joints, in rad or m: one number, a list in the order of `active_joints`, or `{joint: value}`. It needs `estimation.noise_std: per_posture`       |

**Choosing `axes`.** Together, the loops must block exactly as many independent motions as there are passive joints to solve:

| Connection                          | `axes`                  |
| ----------------------------------- | ----------------------- |
| Pin about `z` in a planar mechanism | `[x, y]`                |
| Ball joint                          | `[x, y, z]`             |
| Rigid connection                    | `[x, y, z, rx, ry, rz]` |

In a planar mechanism, don't add the out-of-plane axis. All joints turn about parallel axes, so nothing can correct an error along it.

## Choose the reference posture

A mechanism can often be assembled in two ways: with the same crank angle, the rocker of a four-bar can be on either side. The reference posture tells FIGAROH which one your robot is in. Each posture is reached from it by moving the measured joints step by step, without crossing a singular posture.

- **Take it on the robot.** Read or estimate the passive joints at one posture. The loops need to close only roughly there: FIGAROH corrects each passive joint by up to 0.1 rad or m.
- **Take it in the middle of the workspace.** Postures are judged against it, and one that is less than 0.2 times as regular counts as singular. A reference that is itself almost singular hides the bad postures. FIGAROH warns when the data are much more regular than the reference.
- **Stay away from folded postures**, where parts line up or a small motion of the measured joint moves the others a lot.

## What is estimated

The names follow those of an open chain, with `px`, `py`, `pz` in metres and `phix`, `phiy`, `phiz` in radians:

- `d_px_<joint>`: the placement of each joint that carries the marker or a loop;
- `d_px_loop_a_<loop>` and `d_px_loop_b_<loop>`: the two frames where a loop closes. They have rotations only if the loop blocks one;
- the base and tool frames, as for any robot.

Many of them have the same effect on the marker, so FIGAROH keeps an identifiable subset. This depends on your postures, so the data must be loaded first, and `initialize()` does so. All [estimation methods](https://thanhndv212.github.io/figaroh-plus/concepts/calibration_estimation/index.md) work. With `structural`, one value can stand for the errors of several parts. Judge the fit by its prediction, not by single values.

## Read the errors

A row that can't be used stops the loading. The message names the file and every CSV row, counted from 0 after the header:

| Message                                                                                     | Meaning                                                                                     | What to do                                                                                                                                      |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `loops do not close beyond 60% of the path`                                                 | The mechanism can't reach these readings                                                    | Check the sign, unit and zero of the measured joints, then the lengths in the model                                                             |
| `path stops at a singular posture`, `path approaches a singular posture`                    | A small error there would move the passive joints a lot, or the robot could change assembly | Leave the row out. If there are many, choose a more central reference                                                                           |
| `the measured pose is 40 times further from the nominal model than expected errors explain` | The robot was assembled the other way, or the measurement is wrong                          | Check the measurement. If all rows are concerned, check the reference posture. If your robot really has large errors, raise `estimation.priors` |

To leave rows out, give their numbers in the `del_list` argument of the calibrator. In the validation file, delete them.

If **no** posture can be used, the cause is the reference posture or the units, signs and zeros of the measured joints, not the data.

Errors about the description itself come first:

| Message                                                  | What to do                                                                              |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `the loops do not nearly close at the reference posture` | Correct the passive joints of the reference, or the frames of the cut                   |
| `rank 1 of 2 at the reference posture`                   | A passive joint can still move: measure it or add an axis. Or the reference is singular |

During the fit, some trial geometries may not close. They're rejected and a shorter step is tried. The report counts them.

## Read the report

The terminal and HTML reports are those of an open chain, with one more line:

```
Closed loops: 1 closed at every posture; largest error 1.7e-16 m (bar y, row 15); least regular posture 0.34 of the reference (row 11); 0 trial steps rejected
```

- **Largest error** should be near zero. It checks the solution, not your robot.
- **Least regular posture** below 0.2 means a posture is nearly singular with the fitted geometry. The report then warns, and names the row.
- **Trial steps rejected**: a few are harmless. Many mean that the start is far from the solution, or that a posture is at the edge of the workspace.

As for any robot, judge the result on postures that were not fitted. Set `data.validation_data_file` to get the position and attitude errors before and after calibration.

## Use the result

A URDF can't hold the frames where the loops close, so `export_urdf` and the vendor exports are refused. Write a parameter file instead:

```
from figaroh.tools.closed_loop_export import (
    export_closed_loop_parameters,
    load_closed_loop_parameters,
)

export_closed_loop_parameters(calib, "calibrated.yaml")

model = load_closed_loop_parameters("calibrated.yaml", robot.model)
data = model.createData()
```

The file holds the complete calibrated placement of each joint and frame that matters, in metres and as unit quaternions. They replace those of the nominal model. The fitted values with their standard deviations, the loops and the quality of the fit are there too. The base and tool frames of the measurement setup are listed apart, under `measurement_frames`, because they aren't part of the robot.

`load_closed_loop_parameters` returns a corrected copy of the model. To compute a pose, your software still has to solve the passive joints.

## Not supported

These options raise an error with closed loops: `calibration_level: joint_offset`, joint compliance, payloads, sessions, several markers, eye-hand calibration, a `base_frame` other than `universe`, and `free_flying_base`. Choosing the postures to measure (`BaseOptimalCalibration`) isn't available either.

If you write your own `cost_function`, return only the residuals of the measurements. To add prior knowledge, use `estimation.method: map`.

The method and its tests are in the [design record](https://github.com/thanhndv212/figaroh-plus/blob/devel/docs/decisions/closed-loop-calibration.md).
