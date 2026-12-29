# Tools

## Reporting & Verification

The [reporting & verification suite](../reporting_and_verification.md)'s
HTML report generators and the static two-run compare page.

### report

::: figaroh.tools.report
    options:
      show_root_heading: false

### identification_report

::: figaroh.tools.identification_report
    options:
      show_root_heading: false

### compare_report

::: figaroh.tools.compare_report
    options:
      show_root_heading: false

### stages

`StageResult` records: which step (data, fit, validation, physical, export)
ran, failed, fell back or did not run (#55).

::: figaroh.tools.stages
    options:
      show_root_heading: false

### _report_common

Shared HTML/CSS primitives and the `VerificationVerdict`/`ThresholdCheck`
dataclasses used by both report generators.

::: figaroh.tools._report_common
    options:
      show_root_heading: false

### provenance

Run provenance metadata — git commit, config hash, timestamps, robot/asset
identity — attached to every calibration/identification run.

::: figaroh.tools.provenance
    options:
      show_root_heading: false

### run_archive

Writes each run to a timestamped `results/runs/<robot>/<task>/<timestamp>/`
directory (config snapshot, provenance JSON, report) instead of overwriting
a single `results/` path.

::: figaroh.tools.run_archive
    options:
      show_root_heading: false

## Linear Solver

::: figaroh.tools.solver
    options:
      show_root_heading: false

The linear solver provides comprehensive solving methods for robot
parameter identification:

- **Basic methods**: lstsq, QR decomposition, SVD
- **Regularized methods**: Ridge (L2), Lasso (L1), Elastic Net, Tikhonov
- **Advanced methods**: Constrained optimization, robust regression,
  weighted least squares
- **Constraint support**: Box constraints, linear equality/inequality
  constraints
- **Quality metrics**: RMSE, R², condition number, residual analysis

## Robot Management

::: figaroh.tools.robot
    options:
      show_root_heading: false

## Regressor Builder

::: figaroh.tools.regressor
    options:
      show_root_heading: false

## Robot Visualization

::: figaroh.tools.robotvisualization
    options:
      show_root_heading: false

## Robot Collisions

::: figaroh.tools.robotcollisions
    options:
      show_root_heading: false

## QR Decomposition

::: figaroh.tools.qrdecomposition
    options:
      show_root_heading: false

## Robot IPOPT

::: figaroh.tools.robotipopt
    options:
      show_root_heading: false

## Random Data Generation

::: figaroh.tools.randomdata
    options:
      show_root_heading: false

## URDF Export

Applies calibrated joint parameters back onto a URDF file.

::: figaroh.tools.urdf_exporter
    options:
      show_root_heading: false

## Geometric Calibration Export

Produces the PAL Robotics `robot_state_publisher.geometric_calibration`
runtime-correction YAML (e.g. `/etc/calibration/master_calibration.yaml`)
from a solved calibrator's redistributed parameters — a different deploy
target from URDF Export above (a small runtime overlay applied on top of
the original URDF, not a modified URDF file).

::: figaroh.tools.geometric_calibration_export
    options:
      show_root_heading: false

## Closed-Loop Parameter File

Writes the calibrated placements of a robot with closed loops, which a URDF can't
describe, and loads them into a model. See
[Robots with closed loops](../concepts/closed_loops.md#use-the-result).

::: figaroh.tools.closed_loop_export
    options:
      show_root_heading: false

## UR Kinematics Export

Writes a calibrated Universal Robots arm as the kinematics YAML file that the
UR ROS 2 description and driver load (`kinematics_params_file`).

```python
from figaroh.tools.ur_kinematics_export import export_ur_kinematics_yaml

export_ur_kinematics_yaml(
    calib,
    "calibrated_kinematics.yaml",
    nominal_kinematics="my_robot_calibration.yaml",
)
print(calib.metrology_frames())  # base and tool frames, not in the file
```

- **Input file.** `nominal_kinematics` is the file the calibrated URDF was
  generated from: the one `ur_calibration` extracts from your robot, or the
  description's `config/<type>/default_kinematics.yaml`. A file that differs
  from the calibrated model by more than 1e-9 m or rad is refused, because the
  corrections would then apply to another arm.
- **Values.** Each corrected group is the joint's complete origin, not a
  difference. The other groups are copied.
- **Hash.** The driver compares only `hash` with the connected robot. It is
  copied from the input, so the driver can't tell that the file holds a further
  calibration. The file's header comment says so. Start from the file extracted
  from your robot: a default file carries another hash, and the driver warns.
- **What it can't hold.** Joint compliance and corrections on joints outside the
  arm raise an error. `drop_unsupported=True` leaves them out, and the file then
  doesn't reproduce the fit.
- **Controller.** The robot's controller keeps its own calibration. Motions it
  computes itself, such as Cartesian moves, don't use this file.

::: figaroh.tools.ur_kinematics_export
    options:
      show_root_heading: false

## Export Validation

Use `URDFComparison` to visualize how much a model changed. To check whether
saved files reproduce a solved geometric calibration, compare each with the
fit at the same postures.

```python
from figaroh.tools.export_validation import verify_calibration_export

result = verify_calibration_export(
    calib,
    exported_urdf="calibrated.urdf",
    nominal_urdf="nominal.urdf",
    pal_yaml="master_calibration.yaml",  # PAL robots
    # ur_kinematics="calibrated_kinematics.yaml",  # Universal Robots
    configurations=q_held_out,
)
if not result.passed:
    print(result.urdf, result.pal, result.ur)
```

Pass at least one output. The PAL check applies the saved origin deltas
to the nominal XML in memory, and the UR check writes the file's origins into
it. All checks retain fitted metrology frames
and compare full marker poses, including orientation for position-only fits.
The default thresholds are 1e-9 m and 1e-9 rad. A deliberately filtered YAML
can differ from the full fit. Use the unfiltered file for a round trip.

Omit `configurations` for seeded samples. The sampler leaves joints with
multiple configuration coordinates at neutral. Supply valid postures for
those joints. Verification replaces the calibration's export stage record.
Passing establishes agreement with the fit on the sampled poses. Hardware
accuracy requires independent measurements.

::: figaroh.tools.export_validation
    options:
      show_root_heading: false
