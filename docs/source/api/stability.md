# Public API and stability

This page is the contract for 1.0. It states which names you can build on,
which are experimental, which are internal, and how a public name is retired.
The `__all__` lists in the source match it; a unit test
(`tests/unit/test_public_api.py`) fails if they drift apart.

## What "public" means

A name is public when it appears in the `__all__` of its package or of a
module this page lists. Anything else is not covered, even when it is
importable and even when [the API reference](index.md) renders it:

- a name that starts with an underscore;
- a module that starts with an underscore;
- a module or name that is not listed here, such as
  `figaroh.calibration.config` or `figaroh.identification.selection`.

Public names follow [semantic versioning](https://semver.org/): a breaking
change to a supported name needs a new major version. Experimental names may
change in any minor release.

## Top-level packages

`import figaroh` imports every package below eagerly, so
`figaroh.tools.robot` and friends work after a bare import. The status column
is the status of the package as a whole; the sections below give the detail.

| Package | Status |
|---|---|
| `figaroh.tools` | Supported (`robotvisualization` is experimental) |
| `figaroh.calibration` | Supported |
| `figaroh.identification` | Supported |
| `figaroh.measurements` | Experimental |
| `figaroh.utils` | Supported |
| `figaroh.visualisation` | Experimental |
| `figaroh.optimal` | Supported |
| `figaroh.data` | Supported |
| `figaroh.backends` | Supported (Pinocchio); MuJoCo is experimental |
| `figaroh.integration` | Experimental |
| `figaroh.results` | Experimental |

## Supported entry points

Each line names a package or module and the complete list of its public
names. For a package, a name that is itself a module (such as `calibration_tools`)
means that module is public too and is listed on its own line.

- `figaroh.calibration`: `BaseCalibration`, `calibration_tools`, `data_loader`, `parameter`, `calibrate` (experimental), `calibrated_model` (experimental)
- `figaroh.calibration.calibration_tools`: `unified_to_legacy_config`, `get_sup_joints`, `get_joint_offset`, `get_fullparam_offset`, `add_base_name`, `add_pee_name`, `add_eemarker_frame`, `read_config_data`, `load_data`, `get_idxq_from_jname`, `cartesian_to_SE3`, `xyzquat_to_SE3`, `get_rel_transform`, `get_rel_kinreg`, `get_rel_jac`, `initialize_variables`, `calc_updated_fkm`, `update_joint_placement`, `apply_joint_offset`, `random_joint_configuration`, `estimate_frames_closed_form`, `measurement_jacobian`, `select_identifiable_parameters`, `drop_calibration_parameters`, `calculate_kinematics_model`, `calculate_identifiable_kinematics_model`, `calculate_base_kinematics_regressor`
- `figaroh.calibration.parameter`: `get_joint_offset`, `get_fullparam_offset`, `add_base_name`, `add_pee_name`, `add_eemarker_frame`, `FULL_PARAMTPL`, `JOINT_OFFSETTPL`, `ELAS_TPL`, `EE_TPL`, `BASE_TPL`
- `figaroh.calibration.data_loader`: `read_config_data`, `load_data`, `get_idxq_from_jname`

- `figaroh.identification`: `identification_tools`, `parameter`, `physical_fit`, `BaseIdentification`, `BaseResult`, `ReconstructionResult`, `prior_vector_from_dict`, `reconstruct_from_base`, `reconstruct_full_parameters`, `reconstruct_theta_r`, `run_reconstruction`, `run_option_a_reconstruction` (deprecated), `ProjectionReport`, `RobotProjectionReport`, `check_p10_feasibility`, `is_feasible_link`, `p10_by_joint_from_param_dict`, `param_dict_with_p10_by_joint`, `project_link`, `project_p10_lmi`, `project_robot_p10_lmi`, `pseudo_inertia_matrix_from_p10`, `CADConstraints`, `add_mass_bounds`, `add_com_bounds`, `add_symmetry_constraints`, `bounds_from_urdf`, `build_cad_constraints_from_config`, `identify` (experimental), `identify_payload` (experimental), `SensorMotion` (experimental), `identify_sensor_load` (experimental), `compensate_wrench` (experimental), `ContactWrench` (experimental)
- `figaroh.identification.identification_tools`: `base_param_from_standard`, `relative_stdev`, `index_in_base_params`, `weigthed_least_squares`, `calculate_first_second_order_differentiation`, `low_pass_filter_data`
- `figaroh.identification.parameter`: `reorder_inertial_parameters`, `add_standard_additional_parameters`, `add_custom_parameters`, `get_standard_parameters`, `get_parameter_info`
- `figaroh.identification.physical_fit`: `FixedExtras`, `PhysicalPolicy`, `ComparatorProblem`, `SolveRecord`, `build_problem`, `solve_exact_reconstruction`, `solve_direct_effort_fit`, `solve_per_link_projection`, `diagnose_exact`

- `figaroh.optimal`: `BaseOptimalCalibration`, `BaseOptimalTrajectory`, `BaseTrajectoryIPOPTProblem`

- `figaroh.data`: `DataSource`, `Session`, `file_sha256`, `Protocol`, `ProtocolSession`, `TrajectoryData`, `PoseObservations`, `JOINT_TORQUE`, `JOINT_FORCE`, `MOTOR_CURRENT`, `MOTOR_TORQUE`, `LOAD_FRACTION`, `DRIVE_KINDS`

- `figaroh.backends`: `DynamicsBackend`, `get_backend`, `list_backends`, `get_backend_info`
- `figaroh.backends.pinocchio`: `PinocchioBackend`

- `figaroh.tools`: `robot`, `randomdata`, `regressor`, `qrdecomposition`, `robotvisualization`, `robotcollisions`, `robotipopt`, `urdf_exporter`, `geometric_calibration_export`, `closed_loop_export`, `ur_kinematics_export`, `export_validation`, `report`, `identification_report`, `compare_report`, `run_archive`, `stages`, `solver`
- `figaroh.tools.robot`: `Robot`, `create_robot`, `load_robot`, `get_available_loaders`, `list_available_robots`
- `figaroh.tools.regressor`: `RegressorConfig`, `RegressorBuilder`, `build_regressor_basic`, `eliminate_non_dynaffect`, `get_index_eliminate`, `build_regressor_reduced`, `build_total_regressor_current`, `build_total_regressor_wrench`
- `figaroh.tools.qrdecomposition`: `QRDecomposer`, `QRResult`, `QR_pivoting`, `double_QR`, `get_baseParams`, `get_baseIndex`, `build_baseRegressor`, `cond_num`, `redistribute_min_norm`, `propagate_covariance_min_norm`
- `figaroh.tools.solver`: `LinearSolver`, `solve_linear_system`
- `figaroh.tools.urdf_exporter`: `export_urdf`, `frame_settings_doc`
- `figaroh.tools.geometric_calibration_export`: `build_geometric_calibration`, `export_geometric_calibration_yaml`
- `figaroh.tools.closed_loop_export`: `build_closed_loop_parameters`, `export_closed_loop_parameters`, `load_closed_loop_parameters`
- `figaroh.tools.ur_kinematics_export`: `build_ur_kinematics`, `export_ur_kinematics_yaml`
- `figaroh.tools.export_validation`: `PoseDelta`, `FkConsistencyResult`, `PoseError`, `URDFComparison`, `CalibrationExportResult`, `verify_calibration_export`
- `figaroh.tools.run_archive`: `compute_run_dir`, `archive_run`
- `figaroh.tools.stages`: `StageResult`, `record_stage`, `stages_as_dicts`
- `figaroh.tools.report`: `generate_calibration_report`
- `figaroh.tools.identification_report`: `generate_identification_report`
- `figaroh.tools.compare_report`: `generate_compare_page`
- `figaroh.tools.randomdata`: `generate_waypoints`, `generate_waypoints_fext`, `get_torque_rand`
- `figaroh.tools.robotcollisions`: `add_non_adjacent_pairs`, `CollisionManager`, `CollisionWrapper`
- `figaroh.tools.robotipopt`: `IPOPTConfig`, `BaseOptimizationProblem`, `RobotIPOPTSolver`, `TrajectoryOptimizationProblem`, `create_trajectory_solver`

- `figaroh.utils`: `config_parser`, `error_handling`, `ResultsManager`, `FigarohError`, `FigarohExampleError`, `CalibrationError`, `IdentificationError`, `handle_calibration_errors`, `handle_identification_errors`, `validate_input_data`, `setup_example_logging`
- `figaroh.utils.config_parser`: `UnifiedConfigParser`, `create_task_config`, `parse_configuration`, `get_param_from_yaml`, `is_unified_config`, `ConfigurationError`
- `figaroh.utils.error_handling`: `FigarohError`, `FigarohExampleError`, `RobotInitializationError`, `ConfigurationError`, `DataProcessingError`, `CalibrationError`, `IdentificationError`, `ValidationError`, `validate_robot_config`, `validate_trajectory_data`, `validate_numeric_range`, `validate_robot_initialization`, `validate_input_data`, `handle_calibration_errors`, `handle_identification_errors`, `safe_execute`, `setup_example_logging`, `ErrorContext`

Notes on judgement calls:

- `figaroh.calibration.calibration_tools` is public because the examples
  build their calibration pipelines on it. The legacy flat-format
  `get_param_from_yaml` it used to re-export was removed in 1.0 (see below);
  `figaroh.utils.config_parser.get_param_from_yaml` is the parser.
- `figaroh.identification.physical_fit` is the module behind
  `select_stage: physical_fit`. Its functions are public; its private
  helpers are not.
- The `figaroh.tools` modules `randomdata`, `robotcollisions` and
  `robotipopt` are public helpers kept for the optimal-design classes.

## Experimental areas

These are importable and tested, but they may change or move in a minor
release, and a call can raise `NotImplementedError`.

- **MuJoCo backend and `from_mjcf`.** `MuJoCoBackend` needs the optional
  `mujoco` package. `RobotIdentificationSystem.from_mjcf` raises
  `NotImplementedError`: MJCF loading is not supported yet. Genesis and
  Isaac Sim backends are not shipped; `get_backend` only names them.
- **`figaroh.integration`.** The one-line `RobotIdentificationSystem`
  workflow.
- **`figaroh.results`.** The typed result of both tasks and its file (#302).
  The Python names may change until both reference workflows use them. The
  meaning of a `schema_version` of the file does not change.
- **`calibrate()`, `calibrated_model()` and `identify()`.** The script
  [functions](../workflows/script.md) (#301). Their arguments may change.
- **`identify_payload()`.** The [payload](../workflows/payload.md) of a robot
  whose own model is known (#303). Its arguments and the names of its
  parameters may change.
- **`identify_sensor_load()`, `compensate_wrench()`, `SensorMotion` and
  `ContactWrench`.** The load and bias of a
  [force/torque sensor](../workflows/force-torque.md) (#304). Their arguments
  and the names of the parameters may change.
- **`figaroh.visualisation` and `figaroh.tools.robotvisualization`.**
  Meshcat and plotting helpers.
- **`figaroh.measurements`.** A measurement container that no shipped
  workflow uses.
- **Log-Cholesky coordinates (LC1).**
  `figaroh.identification.inertial_parameterization` maps a link's inertial
  parameters to and from log-Cholesky coordinates (#23). It is not
  re-exported from `figaroh.identification`; import the module.
  `figaroh.identification.log_cholesky_fit` is the opt-in fit built on it
  (#24): it detects whether the unconstrained optimum is feasible, fits
  log-Cholesky coordinates when it is, and otherwise solves the direct-fit
  SDP. `BaseIdentification` reaches it through
  `physical_fit.method: log_cholesky` (#25). Its result record, statuses and
  the `physical_fit.log_cholesky` keys may still change.

Names in these modules, as they stand today:

- `figaroh.integration`: `RobotIdentificationSystem`, `IdentificationResult`
- `figaroh.results`: `SCHEMA_VERSION`, `Covariance`, `EstimationResult`, `FrameEstimate`, `HeldParameter`, `InvalidResultError`, `Method`, `Metric`, `ModelIdentity`, `ParameterCombination`, `ParameterEstimate`, `Redundancy`, `ResultError`, `RunIdentity`, `read_result`, `result_schema`, `write_result`
- `figaroh.visualisation`: `colors`, `MeshcatVisualizer`
- `figaroh.visualisation.colors`: `rgb2int`, `material`, `red`, `blue`, `green`, `yellow`, `magenta`, `cyan`, `white`, `black`, `grey`, `colormap`
- `figaroh.backends.mujoco`: `MuJoCoBackend`
- `figaroh.identification.inertial_parameterization`: `P10_ORDER`, `LOG_CHOLESKY_ORDER`, `MAX_LOG_SCALE`, `PD_RTOL`, `RepairReport`, `pseudo_inertia_from_p10`, `p10_from_pseudo_inertia`, `log_cholesky_from_pseudo_inertia`, `pseudo_inertia_from_log_cholesky`, `log_cholesky_from_p10`, `p10_from_log_cholesky`, `p10_jacobian_from_log_cholesky`, `repair_p10`, `log_cholesky_by_joint_from_param_dict`, `param_dict_with_log_cholesky_by_joint`
- `figaroh.identification.log_cholesky_fit`: `LogCholeskyOptions`, `solve_log_cholesky_fit`
- `figaroh.tools.robotvisualization`: `VisualizationConfig`, `RobotVisualizer`, `place`, `display_COM`, `display_axes`, `rotation_matrix_from_vectors`, `display_force`, `display_bounding_boxes`, `display_joints`
- `figaroh.measurements`: `Measurement`

## Internal modules

These support the public API. Do not import them from outside figaroh; they
may change or disappear in any release.

- Any module or name that starts with an underscore, for example
  `figaroh.identification._physical_comparator` and
  `figaroh.tools._report_common`.
- `figaroh.tools.load_robot` (use `figaroh.tools.robot`, which re-exports
  `load_robot`), `figaroh.tools.provenance`.
- `figaroh.calibration.config`, `figaroh.calibration.estimation` and
  `figaroh.identification.config`, `figaroh.identification.selection`,
  `figaroh.identification.physical_consistency`,
  `figaroh.identification.cad_constraints`,
  `figaroh.identification.reconstruction` and the other modules not listed
  above. Their main names are re-exported by the packages that list them.
- `figaroh.optimal.config`, `figaroh.optimal.base_parameter`,
  `figaroh.optimal.contraints`.
- `figaroh.utils.cubic_spline`, `figaroh.utils.config_migration` (run it as
  `python -m figaroh.utils.config_migration`; its functions are internal).
- `figaroh.data.protocol`, `figaroh.data.source`,
  `figaroh.data.observations` and `figaroh.data.trajectory`: import their
  names from `figaroh.data`.

## Deprecated

These names still work but emit a `DeprecationWarning`. Each is deprecated
in 1.0 unless noted and scheduled for removal in 2.0.

- `figaroh.tools.qrdecomposition.QR_pivoting` and `double_QR`: use
  `QRDecomposer.decompose_with_pivoting` and
  `QRDecomposer.double_decomposition`;
- `figaroh.tools.robotcollisions.CollisionWrapper` (warns on construction):
  use `CollisionManager`;
- the module-level wrappers in `figaroh.tools.robotvisualization` (`place`,
  `display_COM`, `display_axes`, `rotation_matrix_from_vectors`,
  `display_force`, `display_bounding_boxes`, `display_joints`): use the
  `RobotVisualizer` methods;
- the convenience wrappers `plot_calibration_results`,
  `plot_identification_results` and `save_results` in
  `figaroh.utils.results_manager`: use the `ResultsManager` methods of the
  same names;
- the flat `physical_consistency_enabled` identification config key: use
  `physical_consistency.enabled`;
- `FigarohExampleError` in `figaroh.utils` and
  `figaroh.utils.error_handling` (deprecated in 1.3, warns when the name is
  looked up): use `FigarohError`, which is the same class;
- `figaroh.identification.run_option_a_reconstruction` (deprecated in 1.3,
  warns on call): use `run_reconstruction`, which takes the same arguments;
- the internal module `figaroh.identification._physical_comparator`
  (deprecated in 1.3, warns on first import): import
  `figaroh.identification.physical_fit`, which it aliases;
- the helpers `validate_robot_config`, `validate_trajectory_data`,
  `validate_numeric_range`, `validate_robot_initialization`,
  `validate_input_data`, `safe_execute`, `setup_example_logging` and
  `ErrorContext` in `figaroh.utils.error_handling` (deprecated in 1.7, warn on
  call): use plain `try`/`except`, NumPy checks and the `logging` module. The
  exception classes, `handle_calibration_errors` and
  `handle_identification_errors` stay.

## Removed in 1.0

These warned for at least one minor release and were removed in 1.0 (issue
185). Each has a migration note in the
[CHANGELOG](../further_reading/changelog.md).

- the legacy flat configuration format (deprecated since 0.4.6): loading it
  raises an error naming `python -m figaroh.utils.config_migration`, which
  still reads legacy files to convert them. This removes
  `figaroh.calibration.config.get_param_from_yaml`,
  `figaroh.identification.config.get_param_from_yaml`, their
  `get_param_from_yaml_legacy` wrappers and the `get_param_from_yaml`
  re-exports of `calibration_tools` and `identification_tools`;
- `get_param_from_yaml_with_warning` in the calibration and identification
  config modules (since 0.2.0);
- `figaroh.utils.config_parser.get_calibration_param_from_yaml` and
  `get_identification_param_from_yaml` (since 0.2.0): use
  `get_param_from_yaml` with `task_type`;
- a non-zero `regularization_coefficient` / `coeff_regularize` (since 0.6.0):
  now a `ConfigurationError`; zero or absent is still accepted.

## Deprecation policy

- A public name is deprecated by emitting a `DeprecationWarning` that names
  the replacement. It keeps working for at least one minor release before
  removal.
- After 1.0, a public name is removed only in a major release.
- Every deprecation and removal has a migration note in the
  [CHANGELOG](../further_reading/changelog.md).
- Experimental names and internal modules are outside this policy.

## Python versions

`requires-python` is `>=3.10`, following Pinocchio's own support window.
CI tests Python 3.10 (lowest), 3.12 (main) and 3.14 (highest).
