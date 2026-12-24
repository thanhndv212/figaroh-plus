# Integration API

`figaroh.integration` wraps the [backend abstraction](https://thanhndv212.github.io/figaroh-plus/concepts/backends/index.md) and the `BaseIdentification` workflow class into a one-line, script-friendly API — for when you want a quick identification run without writing a robot-specific `BaseIdentification` subclass (see the [tutorials](https://thanhndv212.github.io/figaroh-plus/tutorials/index.md) and [Examples Gallery](https://thanhndv212.github.io/figaroh-plus/examples/index.md) for the subclassing pattern the full examples use instead).

```
from figaroh.integration import RobotIdentificationSystem

# Create from URDF, defaulting to the Pinocchio backend
system = RobotIdentificationSystem.from_urdf("robot.urdf")

# Or pick a backend explicitly
system = RobotIdentificationSystem.from_urdf("robot.urdf", backend="mujoco")

# Run identification against CSV trajectory data
results = system.identify_parameters(
    config="config/robot_config.yaml",
    data_dir="data/",
)

print(f"Identified {len(results.phi_base)} base parameters")
print(f"RMS error: {results.rms_error}")
```

## Data files and configuration

`data_dir` holds four CSV files without a header, one row per sample:

| File                | Content                                             | Columns                    |
| ------------------- | --------------------------------------------------- | -------------------------- |
| `q.csv`             | positions, rad (revolute) or m (prismatic)          | one per joint of the model |
| `dq.csv`, `ddq.csv` | velocities and accelerations                        | one per joint of the model |
| `tau.csv`           | torques in N·m, or forces in N for prismatic joints | one per joint of the model |

Columns follow the **model's joint order** (`list(system.robot.model.names)[1:]`) and include every joint, whatever `active_joints` selects. A file with another number of columns is refused. Joints that are not active are held at zero in the regressor, so record them at zero; a warning names those that are not. Continuous and free-flyer joints are not supported by the CSV files.

The files hold no time. Samples are spaced by `sampling_frequency`, which must be the rate of the recording (it defaults to 5000 Hz when left out). A minimal configuration:

```
robot:
  name: my_robot
tasks:
  identification:
    type: identification
    joints:
      active_joints: [joint1, joint2]
    problem:
      use_joint_torques: true
      include_external_forces: false
      model_components:
        friction: false
        actuator_inertia: false
        joint_offset: false
    signal_processing:
      sampling_frequency: 100.0   # Hz, the rate of the recording
      cutoff_frequency: 20.0      # Hz, low-pass filter
    # data_dir: data/             # used when data_dir= is not passed
    # data_files: {q: a/q.csv, dq: a/dq.csv, ddq: a/ddq.csv, tau: a/tau.csv}
    # data:
    #   validation_data_file: held_out/   # directory with the same file names
```

## `RobotIdentificationSystem`

- `from_urdf(urdf_path, backend="pinocchio", package_dirs=None, free_flyer=False, **kwargs)` — construct from a URDF, loading it through `figaroh.tools.load_robot`.
- `from_mjcf(mjcf_path, ...)` — reserved for MJCF-native workflows; not yet implemented (`BaseIdentification` currently requires a URDF-based `Robot` object; raises `NotImplementedError` until that's refactored).
- `identify_parameters(config, data_dir=None, decimate=True, decimation_factor=10, zero_tolerance=0.001, plotting=False, save_results=False, **kwargs)` — loads the [CSV files](#data-files-and-configuration) from `data_dir` (or from `data_dir`/`data_files` in the config), builds the regressor, solves for base parameters, and returns an `IdentificationResult`.

## `IdentificationResult`

A plain dataclass: `phi_base`, `params_base` (the name of each value), `phi_standard` (when `reconstruction` is enabled and succeeds, in the order of `raw["reconstruction"]["params_r"]`), `rms_error`, `correlation`, `backend`, `model_path`, `config`, and `raw` (the full result dict from `BaseIdentification`, for anything not surfaced on the dataclass directly).

## When to use this vs. a full example

`RobotIdentificationSystem` is the fast path: one call, the four CSV files (`q.csv`, `dq.csv`, `ddq.csv`, `tau.csv`) in, a result object out. The [Examples Gallery](https://thanhndv212.github.io/figaroh-plus/examples/index.md) robots (UR10, TIAGo, TALOS, Staubli TX40) instead subclass `BaseCalibration` / `BaseIdentification` directly — reach for that pattern once you need robot-specific cost functions, custom data loaders, or the full reporting/ verification suite wired into a CLI script.

See [API Reference → Integration](https://thanhndv212.github.io/figaroh-plus/api/integration/index.md) for the complete signatures.
