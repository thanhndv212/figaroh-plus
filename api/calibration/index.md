# Calibration

The calibration module provides tools for geometric calibration of robots, including the [reporting & verification suite](https://thanhndv212.github.io/figaroh-plus/reporting_and_verification/index.md) (`print_quality_report()`, `export_html_report()`, `verify()`, `export_verification_report()`) attached directly to `BaseCalibration`.

To run it from a script without a subclass, see `calibrate()` and `calibrated_model()` in [Use FIGAROH from a script](https://thanhndv212.github.io/figaroh-plus/workflows/script/index.md).

## base_calibration

Base calibration class for FIGAROH examples.

This module provides the BaseCalibration abstract class extracted from the FIGAROH library for use in the examples. It implements a comprehensive framework for robot kinematic calibration.

## `BaseCalibration(robot, config_file, del_list=None)`

Bases: `ABC`

Abstract base class for robot kinematic calibration.

This class provides a comprehensive framework for calibrating robot kinematic parameters using measurement data. It implements the Template Method pattern, providing common functionality while allowing robot-specific implementations of the cost function.

The calibration process follows these main steps:

1. Parameter initialization from configuration files
1. Data loading and validation
1. Parameter identification using base regressor analysis
1. Robust optimization with outlier detection and removal
1. Solution evaluation and validation
1. Results visualization and export

Key Features:

- Automatic parameter identification using QR decomposition
- Robust optimization with iterative outlier removal
- Unit-aware measurement weighting for position/orientation data
- Comprehensive solution evaluation and quality metrics
- Extensible framework for different robot types

Attributes:

| Name                 | Type      | Description                                                   |
| -------------------- | --------- | ------------------------------------------------------------- |
| `STATUS`             | `str`     | Current calibration status ("NOT CALIBRATED" or "CALIBRATED") |
| `LM_result`          |           | Optimization result from scipy.optimize.least_squares         |
| `var_`               | `ndarray` | Calibrated parameter values                                   |
| `evaluation_metrics` | `dict`    | Solution quality metrics                                      |
| `std_dev`            | `list`    | Standard deviations of calibrated parameters                  |
| `std_pctg`           | `list`    | Standard deviations in percent of the values                  |
| `PEE_measured`       | `ndarray` | Measured end-effector poses/positions                         |
| `q_measured`         | `ndarray` | Measured joint configurations                                 |
| `calib_config`       | `dict`    | Calibration parameters and configuration                      |
| `model`              |           | Robot kinematic model (Pinocchio)                             |
| `data`               |           | Robot data structure (Pinocchio)                              |

Example

> > > ### Create robot-specific calibration
> > >
> > > class MyRobotCalibration(BaseCalibration): ... def cost_function(self, var): ... PEEe = calc_updated_fkm(self.model, self.data, var, ... self.q_measured, self.calib_config) ... # Use body-frame position (or position_frame="world" for world frame) ... residuals = self.\_compute_logmap_residuals( ... self.PEE_measured, PEEe, position_frame="body") ... return self.apply_measurement_weighting(residuals) ...
> > >
> > > ### Run calibration
> > >
> > > calibrator = MyRobotCalibration(robot, "config.yaml") calibrator.initialize() calibrator.solve() print(f"RMSE: {calibrator.evaluation_metrics\['rmse'\]:.6f}")

Notes

- Derived classes should implement robot-specific cost_function()
- Default cost_function is provided but issues performance warning
- Configuration files must follow FIGAROH parameter structure
- Supports both "full_params" and "joint_offset" calibration models

See Also

- TiagoCalibration: TIAGo robot implementation
- UR10Calibration: Universal Robots UR10 implementation
- calc_updated_fkm: Forward kinematics computation function
- apply_measurement_weighting: Unit-aware weighting utility

Initialize robot calibration framework.

Sets up the calibration environment by loading robot model, configuration parameters, and preparing internal data structures for optimization.

Parameters:

| Name          | Type   | Description                                                                                                                             | Default    |
| ------------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `robot`       |        | Robot object containing kinematic model and data structures. Must have 'model' and 'data' attributes compatible with Pinocchio library. | *required* |
| `config_file` | `str`  | Path to YAML configuration file containing calibration parameters, data paths, and settings.                                            | *required* |
| `del_list`    | `list` | Indices of bad/outlier samples to exclude from calibration data. Defaults to [].                                                        | `None`     |

Raises:

| Type                | Description                                       |
| ------------------- | ------------------------------------------------- |
| `FileNotFoundError` | If config_file does not exist                     |
| `KeyError`          | If required parameters missing from configuration |
| `ValueError`        | If configuration parameters are invalid           |
| `CalibrationError`  | If robot or configuration is invalid              |

Side Effects

- Loads and validates configuration parameters
- Sets initial calibration status to "NOT CALIBRATED"
- Calculates number of calibration variables
- Resolves absolute path to measurement data file

Example

> > > robot = load_robot_model("tiago.urdf") calibrator = TiagoCalibration(robot, "tiago_config.yaml", ... del_list=[5, 12, 18])

Source code in `src/figaroh/calibration/base_calibration.py`

```
@handle_calibration_errors
def __init__(self, robot, config_file: str, del_list: List[int] = None):
    """Initialize robot calibration framework.

    Sets up the calibration environment by loading robot model,
    configuration parameters, and preparing internal data structures
    for optimization.

    Args:
        robot: Robot object containing kinematic model and data structures.
              Must have 'model' and 'data' attributes compatible with
              Pinocchio library.
        config_file (str): Path to YAML configuration file containing
                         calibration parameters, data paths, and settings.
        del_list (list, optional): Indices of bad/outlier samples to
                                 exclude from calibration data.
                                 Defaults to [].

    Raises:
        FileNotFoundError: If config_file does not exist
        KeyError: If required parameters missing from configuration
        ValueError: If configuration parameters are invalid
        CalibrationError: If robot or configuration is invalid

    Side Effects:
        - Loads and validates configuration parameters
        - Sets initial calibration status to "NOT CALIBRATED"
        - Calculates number of calibration variables
        - Resolves absolute path to measurement data file

    Example:
        >>> robot = load_robot_model("tiago.urdf")
        >>> calibrator = TiagoCalibration(robot, "tiago_config.yaml",
        ...                              del_list=[5, 12, 18])
    """
    if del_list is None:
        del_list = []

    # Validate inputs
    if not hasattr(robot, "model") or not hasattr(robot, "data"):
        raise CalibrationError("Robot must have 'model' and 'data' attributes")

    self.robot = robot
    self.model = self.robot.model
    self.data = self.robot.data
    self.del_list_ = del_list
    self.calib_config = None
    self.load_param(config_file)
    self.nvars = len(self.calib_config["param_name"])
    data_file = self.calib_config["data_file"]
    # None: a dictionary of settings may have no data file (#301)
    self._data_path = None if data_file is None else abspath(data_file)
    self.STATUS = "NOT CALIBRATED"
    self._val_available = False
    # Data contract (#55): the observations read, and stage records
    self.observations = None
    self.stages = []
```

### `initialize()`

Initialize calibration data and parameters.

Performs the initialization phase of calibration by:

1. Loading measurement data from files
1. Creating parameter list through base regressor analysis
1. Identifying calibratable parameters using QR decomposition

This method must be called before solve() to prepare the calibration problem. It handles data validation, parameter identification, and sets up the optimization problem structure.

Raises:

| Type                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `FileNotFoundError` | If measurement data file not found                         |
| `ValueError`        | If data format is invalid or incompatible                  |
| `CalibrationError`  | If initialization fails (e.g. data dimensions don't match) |
| `CalibrationError`  | If initialization fails                                    |

Side Effects

- Populates self.PEE_measured with measurement data
- Populates self.q_measured with joint configuration data
- Updates self.calib_config["param_name"] with identified parameters
- Validates data consistency and dimensions

Example

> > > calibrator = TiagoCalibration(robot, "config.yaml") calibrator.initialize() print(f"Loaded {calibrator.calib_config['NbSample']} samples") print(f"Calibrating {len(calibrator.calib_config['param_name'])} " ... f"parameters")

Source code in `src/figaroh/calibration/base_calibration.py`

```
def initialize(self):
    """Initialize calibration data and parameters.

    Performs the initialization phase of calibration by:
    1. Loading measurement data from files
    2. Creating parameter list through base regressor analysis
    3. Identifying calibratable parameters using QR decomposition

    This method must be called before solve() to prepare the calibration
    problem. It handles data validation, parameter identification, and
    sets up the optimization problem structure.

    Raises:
        FileNotFoundError: If measurement data file not found
        ValueError: If data format is invalid or incompatible
        CalibrationError: If initialization fails (e.g. data dimensions don't match)
        CalibrationError: If initialization fails

    Side Effects:
        - Populates self.PEE_measured with measurement data
        - Populates self.q_measured with joint configuration data
        - Updates self.calib_config["param_name"] with identified
          parameters
        - Validates data consistency and dimensions

    Example:
        >>> calibrator = TiagoCalibration(robot, "config.yaml")
        >>> calibrator.initialize()
        >>> print(f"Loaded {calibrator.calib_config['NbSample']} samples")
        >>> print(f"Calibrating {len(calibrator.calib_config['param_name'])} "
        ...       f"parameters")
    """
    try:
        self.load_data_set()
        self.create_param_list()
    except Exception as e:
        raise CalibrationError(f"Initialization failed: {e}")
```

### `solve(method='lm', max_iterations=3, outlier_threshold=None, enable_logging=None, plotting=False, save_results=False, html_report=False, report=None)`

Execute the complete calibration process.

This is the main entry point for calibration that:

1. Runs the optimization algorithm via solve_optimisation()
1. Optionally generates visualization plots if enabled
1. Optionally saves results to files if enabled

The method serves as a high-level orchestrator for the calibration workflow, delegating the actual optimization to solve_optimisation() and handling visualization based on user preferences.

Parameters:

| Name                | Type | Description                                                                                                                                                                                                           | Default |
| ------------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `max_iterations`    |      | Maximum number of fits; between fits, samples whose position error exceeds outlier_threshold, or whose attitude error exceeds the config's parameters.outlier_threshold_rotation, are excluded and the rest refitted. | `3`     |
| `outlier_threshold` |      | Position error [m] above which a sample is excluded; None (default) uses the config's parameters.outlier_threshold (outlier_eps).                                                                                     | `None`  |
| `enable_logging`    |      | If True, attach a console handler to this module's logger and log the run (see :meth:\_setup_logging). Unset (None) means True with a FutureWarning: from 2.0 the default is False.                                   | `None`  |
| `html_report`       |      | If True, also export an HTML diagnostic report (see :meth:export_html_report).                                                                                                                                        | `False` |
| `report`            |      | If True, print the terminal quality report (:meth:print_quality_report). Unset (None) means True with a FutureWarning: from 2.0 the default is False.                                                                 | `None`  |

Side Effects

- Updates calibration parameters through optimization
- Sets self.STATUS to "CALIBRATED" when the solver converged and to "FAILED" when it did not (the fit stage is then `failed` and the export paths refuse, see :meth:`require_exportable`)
- May display plots if self.calib_config["PLOT"] is True

See Also

solve_optimisation: Core optimization implementation plot: Visualization and analysis plotting export_html_report: Visual counterpart of the terminal report

Source code in `src/figaroh/calibration/base_calibration.py`

```
def solve(
    self,
    method="lm",
    max_iterations=3,
    outlier_threshold=None,
    enable_logging=None,
    plotting=False,
    save_results=False,
    html_report=False,
    report=None,
):
    """Execute the complete calibration process.

    This is the main entry point for calibration that:
    1. Runs the optimization algorithm via solve_optimisation()
    2. Optionally generates visualization plots if enabled
    3. Optionally saves results to files if enabled

    The method serves as a high-level orchestrator for the calibration
    workflow, delegating the actual optimization to solve_optimisation()
    and handling visualization based on user preferences.

    Args:
        max_iterations: Maximum number of fits; between fits, samples
            whose position error exceeds ``outlier_threshold``, or whose
            attitude error exceeds the config's
            ``parameters.outlier_threshold_rotation``, are excluded and
            the rest refitted.
        outlier_threshold: Position error [m] above which a sample is
            excluded; ``None`` (default) uses the config's
            ``parameters.outlier_threshold`` (``outlier_eps``).
        enable_logging: If True, attach a console handler to this
            module's logger and log the run (see :meth:`_setup_logging`).
            Unset (``None``) means True with a ``FutureWarning``: from
            2.0 the default is False.
        html_report: If True, also export an HTML diagnostic report
            (see :meth:`export_html_report`).
        report: If True, print the terminal quality report
            (:meth:`print_quality_report`). Unset (``None``) means True
            with a ``FutureWarning``: from 2.0 the default is False.

    Side Effects:
        - Updates calibration parameters through optimization
        - Sets self.STATUS to "CALIBRATED" when the solver converged
          and to "FAILED" when it did not (the fit stage is then
          ``failed`` and the export paths refuse, see
          :meth:`require_exportable`)
        - May display plots if self.calib_config["PLOT"] is True

    See Also:
        solve_optimisation: Core optimization implementation
        plot: Visualization and analysis plotting
        export_html_report: Visual counterpart of the terminal report
    """
    from figaroh.tools._deprecation import resolve_changing_defaults
    from figaroh.tools.stages import record_stage

    flags = resolve_changing_defaults(
        f"{type(self).__name__}.solve",
        {"enable_logging": enable_logging, "report": report},
    )
    enable_logging, report = flags["enable_logging"], flags["report"]

    self._run_started_at = datetime.now(timezone.utc).isoformat()
    try:
        result, outlier_indices = self.solve_optimisation(
            method=method,
            max_iterations=max_iterations,
            outlier_threshold=outlier_threshold,
            enable_logging=enable_logging,
        )
    except Exception as e:
        record_stage(self, "fit", "failed", f"{type(e).__name__}: {e}")
        raise

    # Evaluate solution
    evaluation = self._evaluate_solution(result, outlier_indices)
    record_stage(
        self,
        "fit",
        "ok" if getattr(result, "success", True) else "failed",
        str(getattr(result, "message", "")),
        {
            **_fit_rmse_metrics(evaluation, self.calib_config),
            "parameters": len(result.x),
            "excluded_outliers": len(outlier_indices),
            **(
                {"rejected_loop_steps": self.rejected_loop_steps}
                if self._loop_solver is not None
                else {}
            ),
        },
    )
    self._run_finished_at = datetime.now(timezone.utc).isoformat()

    # Log final results
    if enable_logging:
        logger.info("=" * 30)
        logger.info("FINAL CALIBRATION RESULTS")
        logger.info("=" * 30)
        self._log_iteration_results("FINAL", result, evaluation)

        if len(outlier_indices) > 0:
            logger.info(f"Samples excluded as outliers: {outlier_indices}")
        logger.info("Calibration completed successfully!")

    # Store results
    self._store_optimization_results(result, evaluation, outlier_indices)

    if report:
        self.print_quality_report()

    # Generate plots if required
    if plotting:
        self.plot_results()
    if save_results:
        self.save_results()
    if html_report:
        self.export_html_report()
    return result
```

### `plot_results()`

Generate comprehensive visualization plots for calibration results.

Creates multiple visualization plots to analyze calibration quality:

1. Error distribution plots showing residual patterns
1. 3D pose visualizations comparing measured vs predicted poses
1. Joint configuration analysis (currently commented)

This method provides essential visual feedback for calibration assessment, helping users understand solution quality and identify potential issues with the calibration process.

Prerequisites

- Calibration must be completed (solve() called)
- Measurement data must be loaded
- Matplotlib backend must be configured

Side Effects

- Displays plots using plt.show()
- May block execution until plots are closed

See Also

plot_errors_distribution: Individual error analysis plots plot_3d_poses: 3D pose comparison visualization

Source code in `src/figaroh/calibration/base_calibration.py`

```
def plot_results(self):
    """Generate comprehensive visualization plots for calibration results.

    Creates multiple visualization plots to analyze calibration quality:
    1. Error distribution plots showing residual patterns
    2. 3D pose visualizations comparing measured vs predicted poses
    3. Joint configuration analysis (currently commented)

    This method provides essential visual feedback for calibration
    assessment, helping users understand solution quality and identify
    potential issues with the calibration process.

    Prerequisites:
        - Calibration must be completed (solve() called)
        - Measurement data must be loaded
        - Matplotlib backend must be configured

    Side Effects:
        - Displays plots using plt.show()
        - May block execution until plots are closed

    See Also:
        plot_errors_distribution: Individual error analysis plots
        plot_3d_poses: 3D pose comparison visualization
    """

    def _basic_plots():
        try:
            self.plot_errors_distribution()
            self.plot_3d_poses()
            # self.plot_joint_configurations()
            plt.show()
        except Exception as e:
            logger.warning(f"Plotting failed: {e}")

    # Use pre-initialized results manager if available, else go straight
    # to the basic-plotting fallback.
    if hasattr(self, "results_manager") and self.results_manager is not None:
        plot_with_fallback(
            lambda: self.results_manager.plot_calibration_results(),
            _basic_plots,
            logger,
            "calibration",
        )
    else:
        _basic_plots()
```

### `load_param(config_file, setting_type='calibration')`

Load calibration parameters from YAML configuration file.

A dictionary with the content of the file is accepted too (#301).

Only the unified configuration format is supported; a legacy flat config raises an error naming `figaroh.utils.config_migration`.

Parameters:

| Name           | Type  | Description                          | Default         |
| -------------- | ----- | ------------------------------------ | --------------- |
| `config_file`  | `str` | Path to a unified configuration file | *required*      |
| `setting_type` | `str` | Configuration section to load        | `'calibration'` |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def load_param(self, config_file: str, setting_type: str = "calibration"):
    """Load calibration parameters from YAML configuration file.

    A dictionary with the content of the file is accepted too (#301).

    Only the unified configuration format is supported; a legacy flat
    config raises an error naming ``figaroh.utils.config_migration``.

    Args:
        config_file (str): Path to a unified configuration file
        setting_type (str): Configuration section to load
    """
    given = isinstance(config_file, dict)
    self._config_file_path = None if given else config_file
    try:
        logger.info(
            "Loading config from %s", SETTINGS_LABEL if given else config_file
        )
        unified_config = load_configuration(config_file)
        unified_calib_config = create_task_config(
            self.robot, unified_config, setting_type
        )
        # Convert unified format to the calib_config dict
        self.calib_config = unified_to_legacy_config(
            self.robot, unified_calib_config
        )
        closed_loops = self.calib_config["closed_loops"]
        self._loop_solver = (
            build_solver(self.model, closed_loops) if closed_loops else None
        )
        if closed_loops:
            self._loop_kinematics = loop_kinematics.ClosedLoopKinematics(
                self._loop_solver,
                closed_loops["parameters"],
                self.calib_config["IDX_TOOL"],
            )
            # a calibrator that knows a frame sets these to True
            self.calib_config.setdefault("known_baseframe", False)
            self.calib_config.setdefault("known_tipframe", False)

    except FileNotFoundError:
        raise CalibrationError(f"Configuration file not found: {config_file}")
    except Exception as e:
        raise CalibrationError(f"Failed to load configuration: {e}")
```

### `create_param_list(q=None)`

Initialize calibration parameter structure and validate setup.

This method sets up the fundamental parameter structure for calibration by computing kinematic regressors and ensuring proper frame naming conventions. It serves as a critical initialization step that must be called before optimization begins.

The method performs several key operations:

1. Computes base kinematic regressors for parameter identification
1. Adds default names for unknown base and tip frames
1. Validates the parameter structure for calibration readiness

Parameters:

| Name | Type         | Description                                                                                                | Default |
| ---- | ------------ | ---------------------------------------------------------------------------------------------------------- | ------- |
| `q`  | `array_like` | Joint configuration for regressor computation. If None, uses empty list which may limit regressor accuracy | `None`  |

Returns:

| Name   | Type | Description                                           |
| ------ | ---- | ----------------------------------------------------- |
| `bool` |      | Always returns True to indicate successful completion |

Side Effects

- Updates self.calib_config with frame names if not known
- Computes and caches kinematic regressors
- May modify parameter structure for calibration compatibility

Raises:

| Type               | Description                                    |
| ------------------ | ---------------------------------------------- |
| `ValueError`       | If robot model is not properly initialized     |
| `AttributeError`   | If required calibration parameters are missing |
| `CalibrationError` | If parameter creation fails                    |

Example

> > > calibrator = BaseCalibration(robot) calibrator.load_param("config.yaml") calibrator.create_param_list() # Basic setup
> > >
> > > #### Or with specific joint configuration
> > >
> > > q_nominal = np.zeros(robot.nq) calibrator.create_param_list(q_nominal)

See Also

calculate_base_kinematics_regressor: Core regressor computation add_base_name: Base frame naming utilities add_pee_name: End-effector frame naming utilities

Source code in `src/figaroh/calibration/base_calibration.py`

```
def create_param_list(self, q: Optional[np.ndarray] = None):
    """Initialize calibration parameter structure and validate setup.

    This method sets up the fundamental parameter structure for calibration
    by computing kinematic regressors and ensuring proper frame naming
    conventions. It serves as a critical initialization step that must be
    called before optimization begins.

    The method performs several key operations:
    1. Computes base kinematic regressors for parameter identification
    2. Adds default names for unknown base and tip frames
    3. Validates the parameter structure for calibration readiness

    Args:
        q (array_like, optional): Joint configuration for regressor
                                computation. If None, uses empty list
                                which may limit regressor accuracy

    Returns:
        bool: Always returns True to indicate successful completion

    Side Effects:
        - Updates self.calib_config with frame names if not known
        - Computes and caches kinematic regressors
        - May modify parameter structure for calibration compatibility

    Raises:
        ValueError: If robot model is not properly initialized
        AttributeError: If required calibration parameters are missing
        CalibrationError: If parameter creation fails

    Example:
        >>> calibrator = BaseCalibration(robot)
        >>> calibrator.load_param("config.yaml")
        >>> calibrator.create_param_list()  # Basic setup
        >>> # Or with specific joint configuration
        >>> q_nominal = np.zeros(robot.nq)
        >>> calibrator.create_param_list(q_nominal)

    See Also:
        calculate_base_kinematics_regressor: Core regressor computation
        add_base_name: Base frame naming utilities
        add_pee_name: End-effector frame naming utilities
    """
    if q is None:
        q_ = []
    else:
        q_ = q

    self._check_sessions()
    if estimation.settings(self.calib_config)["method"] != "structural":
        try:
            estimation.configure(self)
            return True
        except Exception as e:
            raise CalibrationError(f"Parameter list creation failed: {e}")

    try:
        if self._loop_solver is not None:
            estimation.configure_structural_loops(self)
            return True
        (
            Rrand_b,
            R_b,
            R_e,
            paramsrand_base,
            paramsrand_e,
        ) = calculate_base_kinematics_regressor(
            q_, self.model, self.data, self.calib_config, tol_qr=1e-6
        )

        if self.calib_config["known_baseframe"] is False:
            add_base_name(self.calib_config)
        if self.calib_config["known_tipframe"] is False:
            add_pee_name(self.calib_config)
        self._record_full_mapping()

        if hasattr(self, "q_measured") and hasattr(self, "PEE_measured"):
            self.eliminate_absorbed_parameters()

        return True

    except Exception as e:
        raise CalibrationError(f"Parameter list creation failed: {e}")
```

### `nuisance_param_names()`

Parameters the estimation methods fit freely, besides the joints.

Used by `estimation.method` other than `structural` (figaroh-plus#210): they get no prior and are never removed. The default is the unknown base frame (`BASE_TPL`) and tool frames (`EE_TPL` per marker and measured component), one set per session for a session frame (#295). A calibrator with its own measurement model returns its own (e.g. a table pose); they must be identifiable on the data.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def nuisance_param_names(self) -> List[str]:
    """Parameters the estimation methods fit freely, besides the joints.

    Used by ``estimation.method`` other than ``structural``
    (figaroh-plus#210): they get no prior and are never removed. The
    default is the unknown base frame (``BASE_TPL``) and tool frames
    (``EE_TPL`` per marker and measured component), one set per session
    for a session frame (#295). A calibrator with
    its own measurement model returns its own (e.g. a table pose); they
    must be identifiable on the data.
    """
    return self._unknown_frame_names(self.calib_config)
```

### `measurement_jacobian(names, x, step=1e-06)`

Jacobian of the measured quantity w.r.t. parameters `names` at `x`.

Rows follow `PEE_measured` (DOF-major), columns `names`. The default is a central difference of :meth:`get_pose_from_measure` with `param_name` set to `names`. Override it with an exact derivative when one is available, e.g. chaining the measurement's derivative onto :func:`chain_jacobian` (figaroh-plus#210).

With closed loops it is exact, and in the axes of :meth:`_compute_logmap_residuals` (figaroh-plus#299).

Source code in `src/figaroh/calibration/base_calibration.py`

```
def measurement_jacobian(
    self, names: List[str], x: np.ndarray, step: float = 1e-6
) -> np.ndarray:
    """Jacobian of the measured quantity w.r.t. parameters ``names`` at ``x``.

    Rows follow ``PEE_measured`` (DOF-major), columns ``names``. The
    default is a central difference of :meth:`get_pose_from_measure`
    with ``param_name`` set to ``names``. Override it with an exact
    derivative when one is available, e.g. chaining the measurement's
    derivative onto :func:`chain_jacobian` (figaroh-plus#210).

    With closed loops it is exact, and in the axes of
    :meth:`_compute_logmap_residuals` (figaroh-plus#299).
    """
    if self._loop_solver is not None:
        return loop_kinematics.measurement_jacobian(self, list(names), x)
    cfg = self.calib_config
    saved = cfg["param_name"]
    cfg["param_name"] = list(names)
    x = np.asarray(x, dtype=float)
    try:
        cols = []
        for j in range(len(x)):
            dx = np.zeros_like(x)
            dx[j] = step
            hi = self.get_pose_from_measure(x + dx)
            lo = self.get_pose_from_measure(x - dx)
            cols.append((hi - lo) / (2 * step))
    finally:
        cfg["param_name"] = saved
    return np.column_stack(cols)
```

### `initial_frame_guess()`

Closed-form guess for the unknown base and tip frames.

See :func:`estimate_frames_closed_form`. Empty when the frames are known or the measurement does not determine them (partial position measurability, several markers, camera anchor).

With closed loops, the frames fitted when the data were loaded: a partial pose too then selects its parameters at the real marker offset.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def initial_frame_guess(self) -> Dict[str, float]:
    """Closed-form guess for the unknown base and tip frames.

    See :func:`estimate_frames_closed_form`. Empty when the frames are
    known or the measurement does not determine them (partial position
    measurability, several markers, camera anchor).

    With closed loops, the frames fitted when the data were loaded: a
    partial pose too then selects its parameters at the real marker offset.
    """
    if self._loop_frames is not None:
        return dict(self._loop_frames)
    return estimate_frames_closed_form(
        self.model,
        self.data,
        self.q_measured,
        self.PEE_measured,
        self.calib_config,
    )
```

### `eliminate_absorbed_parameters(tol=0.0001)`

Drop joint parameters that the base/tip frames absorb on this data.

The structural selection in :func:`calculate_base_kinematics_regressor` uses the joint regressor alone. When the base and tip frames are also estimated, some retained joint parameters are combinations of frame parameters (e.g. a vertical prismatic or revolute first joint against the base's z translation and yaw), so the problem is rank deficient. This builds the full measurement Jacobian at the measured configurations, with the configured measurability, evaluated at the closed-form frame guess, and drops every joint parameter whose unit-normalised column is a combination of the frame columns and the joint columns kept before it (:func:`select_identifiable_parameters`). Frame parameters are always kept.

Set `calib_config["eliminate_absorbed_parameters"] = False` to skip.

Returns:

| Name   | Type        | Description                                     |
| ------ | ----------- | ----------------------------------------------- |
| `list` | `List[str]` | Names of the dropped parameters (also stored in |
|        | `List[str]` | calib_config["absorbed_param_name"]).           |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def eliminate_absorbed_parameters(self, tol: float = 1e-4) -> List[str]:
    """Drop joint parameters that the base/tip frames absorb on this data.

    The structural selection in :func:`calculate_base_kinematics_regressor`
    uses the joint regressor alone. When the base and tip frames are also
    estimated, some retained joint parameters are combinations of frame
    parameters (e.g. a vertical prismatic or revolute first joint against
    the base's z translation and yaw), so the problem is rank deficient.
    This builds the full measurement Jacobian at the measured
    configurations, with the configured measurability, evaluated at the
    closed-form frame guess, and drops every joint parameter whose
    unit-normalised column is a combination of the frame columns and the
    joint columns kept before it (:func:`select_identifiable_parameters`).
    Frame parameters are always kept.

    Set ``calib_config["eliminate_absorbed_parameters"] = False`` to skip.

    Returns:
        list: Names of the dropped parameters (also stored in
        ``calib_config["absorbed_param_name"]``).
    """
    cfg = self.calib_config
    cfg["absorbed_param_name"] = []
    if not cfg.get("eliminate_absorbed_parameters", True):
        return []
    names = list(cfg["param_name"])
    frames = self._frame_param_names()
    guess = self.initial_frame_guess()
    var0 = np.array([guess.get(n, 0.0) for n in names])
    J = measurement_jacobian(self.model, self.data, var0, self.q_measured, cfg)
    _, dropped = select_identifiable_parameters(J, names, frames, tol=tol)
    if dropped:
        drop_calibration_parameters(cfg, dropped)
        logger.info(
            "Dropped %d parameter(s) absorbed by the base/tip frames: %s",
            len(dropped),
            dropped,
        )
    cfg["absorbed_param_name"] = dropped
    return dropped
```

### `load_data_set()`

Load experimental measurement data for calibration.

Reads measurement data from the specified data path and processes it for calibration use. This includes both pose measurements and corresponding joint configurations, with optional data filtering based on the deletion list.

The method handles data preprocessing, validation, and formatting to ensure compatibility with the calibration algorithms. It serves as the primary data ingestion point for the calibration process.

Side Effects

- Sets self.PEE_measured with processed pose measurements
- Sets self.q_measured with corresponding joint configurations
- Applies data filtering if self.del_list\_ is specified
- With `kinematics.closed_loops`, solves the passive joints of `self.q_measured`; an unusable posture is an error that names its CSV row

Prerequisites

- self.\_data_path must be set to valid measurement data location
- Robot model must be initialized
- Calibration parameters must be loaded

Raises:

| Type                | Description                                 |
| ------------------- | ------------------------------------------- |
| `FileNotFoundError` | If data files are not found at \_data_path  |
| `ValueError`        | If data format is incompatible or corrupted |
| `AttributeError`    | If required attributes are not initialized  |
| `CalibrationError`  | If data loading fails                       |

See Also

load_data: Core data loading and processing function

Source code in `src/figaroh/calibration/base_calibration.py`

```
def load_data_set(self):
    """Load experimental measurement data for calibration.

    Reads measurement data from the specified data path and processes it
    for calibration use. This includes both pose measurements and
    corresponding joint configurations, with optional data filtering
    based on the deletion list.

    The method handles data preprocessing, validation, and formatting
    to ensure compatibility with the calibration algorithms. It serves
    as the primary data ingestion point for the calibration process.

    Side Effects:
        - Sets self.PEE_measured with processed pose measurements
        - Sets self.q_measured with corresponding joint configurations
        - Applies data filtering if self.del_list_ is specified
        - With ``kinematics.closed_loops``, solves the passive joints of
          ``self.q_measured``; an unusable posture is an error that names
          its CSV row

    Prerequisites:
        - self._data_path must be set to valid measurement data location
        - Robot model must be initialized
        - Calibration parameters must be loaded

    Raises:
        FileNotFoundError: If data files are not found at _data_path
        ValueError: If data format is incompatible or corrupted
        AttributeError: If required attributes are not initialized
        CalibrationError: If data loading fails

    See Also:
        load_data: Core data loading and processing function
    """
    from figaroh.tools.stages import record_stage

    try:
        self.observations = self._read_observations()
        self.PEE_measured, self.q_measured = self.observations.to_legacy(
            self.model, self.calib_config
        )
        payload = posture_payloads(
            self.observations, self.calib_config.get("payloads"), self._data_path
        )
        sessions = observed_sessions(
            self.observations, self.calib_config, self._data_path
        )
        weighted = estimation.reads_posture_noise(self.calib_config)
        if weighted:
            self.sample_noise_std = estimation.posture_noise(
                self.observations, self._data_path
            )
        regularity = None
        if self._loop_solver is not None:
            self.loop_rows = self.observations.sample_index[self.observations.mask]
            where = (
                self.loop_rows,
                self._data_path,
                "exclude them with del_list",
            )
            self.q_measured, regularity = close_postures(
                self._loop_solver, self.q_measured, *where
            )
            self.calib_config["NbSample"] = len(self.q_measured)
            self._loop_frames = None  # fit the frames again
            self._loop_frames = loop_kinematics.check_poses(
                self, self.q_measured, self.PEE_measured, *where
            )
            loop_kinematics.propagate_joint_noise(self, self._loop_frames)
    except Exception as e:
        record_stage(self, "data", "failed", f"{type(e).__name__}: {e}")
        raise CalibrationError(f"Data loading failed: {e}")
    self.calib_config["NbSample"] = len(self.q_measured)
    self.calib_config["sample_payload"] = payload
    set_sample_sessions(self.calib_config, sessions)
    detail = f"PoseObservations from {self._data_origin}"
    if payload is not None:
        labels, counts = np.unique(payload.astype(str), return_counts=True)
        detail += "; postures per payload: " + ", ".join(
            f"{label} {count}" for label, count in zip(labels, counts)
        )
    elif self.observations.payload is not None:
        logger.warning(
            "%s has a 'payload' column but measurements.payloads is not "
            "set: the payloads are ignored",
            self._data_path,
        )
    if weighted:
        detail += "; measurement noise per posture"
    elif self.observations.noise_std is not None:
        logger.warning(
            "%s has measurement noise columns (std_*) but "
            "estimation.noise_std is not 'per_posture': they are ignored",
            self._data_path,
        )
    if sessions is not None:
        detail += "; postures per session: " + ", ".join(
            f"{s} {np.sum(sessions == s)}"
            for s in self.calib_config["session_labels"]
        )
    metrics = {
        "samples": len(self.q_measured),
        "masked_samples": int((~self.observations.mask).sum()),
    }
    if regularity is not None and len(regularity):
        detail += "; loops closed at every posture"
        metrics["smallest_loop_regularity"] = float(regularity.min())
    record_stage(self, "data", "ok", detail, metrics)

    # If validation data path is specified in config, load it
    val_data_path = self._validation_source()
    if val_data_path:
        try:
            self._load_validation_data(val_data_path)
        except (PayloadError, SessionError, LoopError):
            # wrong labels or postures are a mistake, not missing data (#294)
            raise
        except Exception as e:
            if self._validation_required:
                raise
            # Don't fail calibration if validation data is unavailable
            logger.warning("Validation data %s not loaded: %s", val_data_path, e)
    elif (self.calib_config.get("sessions") or {}).get("validation_frames"):
        logger.warning(
            "measurements.sessions.validation_frames has no effect without "
            "a validation data file"
        )
```

### `get_pose_from_measure(res_)`

Calculate forward kinematics with calibrated parameters.

Computes robot end-effector poses using the updated kinematic model with calibrated parameters. This method applies the calibration results to predict poses for the measured joint configurations.

Parameters:

| Name   | Type      | Description                                                                                                               | Default    |
| ------ | --------- | ------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `res_` | `ndarray` | Calibrated parameter vector containing kinematic corrections (geometric parameters, base transform, tool transform, etc.) | *required* |

Returns:

| Name      | Type      | Description                                                                                                                                                  |
| --------- | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ndarray` | `ndarray` | Predicted end-effector poses corresponding to the measured joint configurations. Shape depends on the number of measurements and pose representation format. |

Prerequisites

- Joint configurations must be loaded (q_measured available)
- Calibration parameters must be initialized
- Robot model must be properly configured

Example

> > > #### After calibration
> > >
> > > calibrated_params = calibrator.LM_result.x predicted_poses = calibrator.get_pose_from_measure( ... calibrated_params)
> > >
> > > #### Compare with measured poses
> > >
> > > errors = predicted_poses - calibrator.PEE_measured

See Also

calc_updated_fkm: Core forward kinematics computation function

Source code in `src/figaroh/calibration/base_calibration.py`

```
def get_pose_from_measure(self, res_: np.ndarray) -> np.ndarray:
    """Calculate forward kinematics with calibrated parameters.

    Computes robot end-effector poses using the updated kinematic model
    with calibrated parameters. This method applies the calibration
    results to predict poses for the measured joint configurations.

    Args:
        res_ (ndarray): Calibrated parameter vector containing kinematic
                      corrections (geometric parameters, base transform,
                      tool transform, etc.)

    Returns:
        ndarray: Predicted end-effector poses corresponding to the
                measured joint configurations. Shape depends on the
                number of measurements and pose representation format.

    Prerequisites:
        - Joint configurations must be loaded (q_measured available)
        - Calibration parameters must be initialized
        - Robot model must be properly configured

    Example:
        >>> # After calibration
        >>> calibrated_params = calibrator.LM_result.x
        >>> predicted_poses = calibrator.get_pose_from_measure(
        ...     calibrated_params)
        >>> # Compare with measured poses
        >>> errors = predicted_poses - calibrator.PEE_measured

    See Also:
        calc_updated_fkm: Core forward kinematics computation function
    """
    if self._loop_solver is not None:
        return self._closed_loop_poses(res_, self.q_measured, self.loop_rows)
    return calc_updated_fkm(
        self.model, self.data, res_, self.q_measured, self.calib_config
    )
```

### `cost_function(var)`

Calculate cost function for optimization.

This method provides a default implementation but should be overridden by derived classes to define robot-specific cost computation with appropriate weighting. Regularise with priors (`estimation.method: map`, #120), not rows appended here.

Parameters:

| Name  | Type      | Description                  | Default    |
| ----- | --------- | ---------------------------- | ---------- |
| `var` | `ndarray` | Parameter vector to evaluate | *required* |

Returns:

| Name      | Type      | Description     |
| --------- | --------- | --------------- |
| `ndarray` | `ndarray` | Residual vector |

Warning

Using default cost function. Consider implementing robot-specific cost function for optimal performance.

Example implementations:

```
Body-frame position (default, geometrically correct):
    >>> raw_residuals = self._compute_logmap_residuals(
    ...     self.PEE_measured, PEEe, position_frame="body")

World-frame position (more interpretable):
    >>> raw_residuals = self._compute_logmap_residuals(
    ...     self.PEE_measured, PEEe, position_frame="world")

Then apply weighting:
    >>> weighted_residuals = self.apply_measurement_weighting(
    ...     raw_residuals, pos_weight=1000.0, orient_weight=100.0)
```

Source code in `src/figaroh/calibration/base_calibration.py`

```
def cost_function(self, var: np.ndarray) -> np.ndarray:
    """Calculate cost function for optimization.

    This method provides a default implementation but should be overridden
    by derived classes to define robot-specific cost computation with
    appropriate weighting. Regularise with priors
    (``estimation.method: map``, #120), not rows appended here.

    Args:
        var (ndarray): Parameter vector to evaluate

    Returns:
        ndarray: Residual vector

    Warning:
        Using default cost function. Consider implementing robot-specific
        cost function for optimal performance.

    Example implementations:

        Body-frame position (default, geometrically correct):
            >>> raw_residuals = self._compute_logmap_residuals(
            ...     self.PEE_measured, PEEe, position_frame="body")

        World-frame position (more interpretable):
            >>> raw_residuals = self._compute_logmap_residuals(
            ...     self.PEE_measured, PEEe, position_frame="world")

        Then apply weighting:
            >>> weighted_residuals = self.apply_measurement_weighting(
            ...     raw_residuals, pos_weight=1000.0, orient_weight=100.0)
    """
    import warnings

    # Issue warning about using default implementation
    warnings.warn(
        f"Using default cost function for {self.__class__.__name__}. "
        "Consider implementing a robot-specific cost function with "
        "appropriate measurement weighting.",
        UserWarning,
        stacklevel=2,
    )

    return self._default_cost(var)
```

### `apply_measurement_weighting(residuals, pos_weight=None, orient_weight=None)`

Apply measurement weighting to handle position/orientation units.

This utility method can be used by derived classes to properly weight position (meter) and orientation (radian) measurements for equivalent influence in the cost function.

Parameters:

| Name            | Type      | Description                                                       | Default    |
| --------------- | --------- | ----------------------------------------------------------------- | ---------- |
| `residuals`     | `ndarray` | Raw residual vector                                               | *required* |
| `pos_weight`    | `float`   | Weight for position residuals. If None, uses 1/position_std       | `None`     |
| `orient_weight` | `float`   | Weight for orientation residuals. If None, uses 1/orientation_std | `None`     |

Returns:

| Name      | Type      | Description              |
| --------- | --------- | ------------------------ |
| `ndarray` | `ndarray` | Weighted residual vector |

Example

> > > #### In derived class cost_function:
> > >
> > > raw_residuals = self.\_compute_logmap_residuals( ... self.PEE_measured, PEEe, ... position_frame="body") # or "world" for world-frame position weighted_residuals = self.apply_measurement_weighting( ... raw_residuals, pos_weight=1000.0, orient_weight=100.0)

Source code in `src/figaroh/calibration/base_calibration.py`

```
def apply_measurement_weighting(
    self,
    residuals: np.ndarray,
    pos_weight: Optional[float] = None,
    orient_weight: Optional[float] = None,
) -> np.ndarray:
    """Apply measurement weighting to handle position/orientation units.

    This utility method can be used by derived classes to properly weight
    position (meter) and orientation (radian) measurements for equivalent
    influence in the cost function.

    Args:
        residuals (ndarray): Raw residual vector
        pos_weight (float, optional): Weight for position residuals.
                                    If None, uses 1/position_std
        orient_weight (float, optional): Weight for orientation residuals.
                                       If None, uses 1/orientation_std

    Returns:
        ndarray: Weighted residual vector

    Example:
        >>> # In derived class cost_function:
        >>> raw_residuals = self._compute_logmap_residuals(
        ...     self.PEE_measured, PEEe,
        ...     position_frame="body")  # or "world" for world-frame position
        >>> weighted_residuals = self.apply_measurement_weighting(
        ...     raw_residuals, pos_weight=1000.0, orient_weight=100.0)
    """
    # Get weights from parameters or use provided values
    default_pos, default_orient = self._default_weights()
    if pos_weight is None:
        pos_weight = default_pos
    if orient_weight is None:
        orient_weight = default_orient

    weighted_residuals = []
    residual_idx = 0

    # Process each sample for each marker
    for marker in range(self.calib_config["NbMarkers"]):
        for dof, is_measured in enumerate(self.calib_config["measurability"]):
            if is_measured:
                for sample in range(self.calib_config["NbSample"]):
                    res = residuals[residual_idx]
                    if dof < 3:  # Position components (x,y,z)
                        weighted_residuals.append(res * pos_weight)
                    else:  # Orientation components (rx,ry,rz)
                        weighted_residuals.append(res * orient_weight)
                        # print(f"Residual index: {residual_idx}")
                    residual_idx += 1
    return np.array(weighted_residuals)
```

### `solve_optimisation(var_init=None, method='lm', max_iterations=3, outlier_threshold=None, enable_logging=False)`

Solve calibration optimization with robust outlier handling.

This method implements a comprehensive optimization strategy:

1. Sets up logging for progress tracking
1. Excludes samples above the outlier threshold and refits
1. Evaluates solution quality with detailed metrics
1. Stores results for further analysis

Parameters:

| Name                | Type      | Description                                                                                | Default |
| ------------------- | --------- | ------------------------------------------------------------------------------------------ | ------- |
| `var_init`          | `ndarray` | Initial parameter guess. If None, uses zero initialization.                                | `None`  |
| `max_iterations`    | `int`     | Maximum number of fits                                                                     | `3`     |
| `outlier_threshold` | `float`   | Position error [m] above which a sample is excluded; None uses calib_config["outlier_eps"] | `None`  |
| `enable_logging`    | `bool`    | Whether to enable terminal logging                                                         | `False` |

Raises:

| Type               | Description                      |
| ------------------ | -------------------------------- |
| `ValueError`       | If optimization fails completely |
| `CalibrationError` | If required data is not loaded   |
| `CalibrationError` | If optimization fails            |

Side Effects

- Updates self.LM_result with optimization results
- Updates self.STATUS to "CALIBRATED" on success
- Creates self.evaluation_metrics with quality metrics
- Sets up logging if enabled

Source code in `src/figaroh/calibration/base_calibration.py`

```
def solve_optimisation(
    self,
    var_init: Optional[np.ndarray] = None,
    method: str = "lm",
    max_iterations: int = 3,
    outlier_threshold: Optional[float] = None,
    enable_logging: bool = False,
):
    """Solve calibration optimization with robust outlier handling.

    This method implements a comprehensive optimization strategy:
    1. Sets up logging for progress tracking
    2. Excludes samples above the outlier threshold and refits
    3. Evaluates solution quality with detailed metrics
    4. Stores results for further analysis

    Args:
        var_init (ndarray, optional): Initial parameter guess. If None,
                                    uses zero initialization.
        max_iterations (int): Maximum number of fits
        outlier_threshold (float, optional): Position error [m] above
            which a sample is excluded; ``None`` uses
            ``calib_config["outlier_eps"]``
        enable_logging (bool): Whether to enable terminal logging

    Raises:
        ValueError: If optimization fails completely
        CalibrationError: If required data is not loaded
        CalibrationError: If optimization fails

    Side Effects:
        - Updates self.LM_result with optimization results
        - Updates self.STATUS to "CALIBRATED" on success
        - Creates self.evaluation_metrics with quality metrics
        - Sets up logging if enabled
    """
    # Verify prerequisites
    if not hasattr(self, "PEE_measured"):
        raise CalibrationError("Call load_data_set() first")
    if not hasattr(self, "q_measured"):
        raise CalibrationError("Call load_data_set() first")

    # Setup logging
    if enable_logging:
        self._setup_logging()
        logger.info("Starting calibration optimization")
        logger.info(f"Parameters: {len(self.calib_config['param_name'])}")
        logger.info(f"Parameter names: {self.calib_config['param_name']}")
        logger.info(f"Markers: {self.calib_config['NbMarkers']}")
        logger.info(f"Samples: {self.calib_config['NbSample']}")
        logger.info(f"DOFs: {self.calib_config['calibration_index']}")

    # Initialize parameters: zero, except the base/tip frames, which start
    # at their closed-form estimate when it is available
    if var_init is None:
        var_init, _ = initialize_variables(self.calib_config, mode=0)
        guess = self.initial_frame_guess()
        for i, name in enumerate(self.calib_config["param_name"]):
            if name in guess:
                var_init[i] = guess[name]

    try:
        estimation.weight_structural(self)
        self.rejected_loop_steps = 0
        # Run optimization with outlier removal
        result, outlier_indices, final_residuals = (
            self._optimize_with_outlier_removal(
                var_init, method, max_iterations, outlier_threshold
            )
        )

        return result, outlier_indices

    except Exception as e:
        if enable_logging:
            logger.error(f"Calibration failed: {str(e)}")
        raise CalibrationError(f"Optimization failed: {str(e)}")
```

### `calc_stddev(result)`

Calculate parameter uncertainty statistics from optimization results.

Computes standard deviation and percentage uncertainty for each calibrated parameter using the covariance matrix derived from the Jacobian at the optimal solution. This provides confidence intervals and parameter reliability metrics.

The calculation uses the linearized uncertainty propagation: σ²(θ) = σ²(residuals) * (J^T J)^-1

Where J is the Jacobian matrix and σ²(residuals) is the residual variance estimate.

Prerequisites

- Calibration optimization must be completed
- Jacobian matrix must be available from optimization

Side Effects

- Sets self.std_dev with parameter standard deviations
- Sets self.std_pctg with 100 * std_dev / |value|, NaN where the value is 0

Raises:

| Type               | Description                                       |
| ------------------ | ------------------------------------------------- |
| `CalibrationError` | If calibration has not been performed             |
| `LinAlgError`      | If Jacobian matrix is singular or ill-conditioned |

Example

> > > calibrator.solve() calibrator.calc_stddev() print(f"Parameter uncertainties: {calibrator.std_dev}") print(f"Percentage errors: {calibrator.std_pctg}")

Source code in `src/figaroh/calibration/base_calibration.py`

```
def calc_stddev(self, result):
    """Calculate parameter uncertainty statistics from optimization results.

    Computes standard deviation and percentage uncertainty for each
    calibrated parameter using the covariance matrix derived from the
    Jacobian at the optimal solution. This provides confidence intervals
    and parameter reliability metrics.

    The calculation uses the linearized uncertainty propagation:
    σ²(θ) = σ²(residuals) * (J^T J)^-1

    Where J is the Jacobian matrix and σ²(residuals) is the residual
    variance estimate.

    Prerequisites:
        - Calibration optimization must be completed
        - Jacobian matrix must be available from optimization

    Side Effects:
        - Sets self.std_dev with parameter standard deviations
        - Sets self.std_pctg with 100 * std_dev / |value|, NaN where the
          value is 0

    Raises:
        CalibrationError: If calibration has not been performed
        np.linalg.LinAlgError: If Jacobian matrix is singular or ill-conditioned

    Example:
        >>> calibrator.solve()
        >>> calibrator.calc_stddev()
        >>> print(f"Parameter uncertainties: {calibrator.std_dev}")
        >>> print(f"Percentage errors: {calibrator.std_pctg}")
    """
    try:
        # self.nvars is set once in __init__, from calib_config["param_name"]
        # *before* initialize()/create_param_list() finishes populating it
        # (e.g. add_base_name/add_pee_name append entries afterward), so it
        # can under-count the actual calibrated parameters. result.x is the
        # solved parameter vector itself — always the true count.
        nvars = len(result.x)
        self.nvars = nvars
        # Residual variance from the measurement residuals only: a
        # subclass cost_function may append regularisation rows after
        # them. (least_squares' result.cost is 0.5 * sum(fun**2), so it
        # must not be squared, #107.)
        n_meas = len(self.PEE_measured)
        r_meas = np.asarray(result.fun)[:n_meas]
        # rows of samples excluded as outliers are zero, not observations
        excluded = getattr(self, "_excluded_rows", None)
        if excluded is not None:
            n_meas -= len(excluded)
        prior_noise = self.calib_config.get("prior_noise")
        self.residual_dof = n_meas - nvars
        if prior_noise is not None:
            # MAP: the prior rows in result.jac make this the posterior
            # covariance, with the noise the priors were scaled by
            sigma_ro_sq = prior_noise**2
        elif self.residual_dof <= 0:
            # as many parameters as observations: the residual
            # variance, hence the uncertainty, is not estimable (#100)
            logger.warning(
                f"{n_meas} observations for {nvars} parameters: "
                f"{self.residual_dof} residual degrees of freedom, "
                "parameter uncertainty not estimable"
            )
            self._C_param = None
            self.std_dev = [float("nan")] * nvars
            self.std_pctg = [float("nan")] * nvars
            return
        else:
            sigma_ro_sq = np.sum(r_meas**2) / self.residual_dof
        # Covariance from the full Jacobian, so regularisation rows act
        # as prior information on the parameters they constrain.
        J = result.jac
        C_param = sigma_ro_sq * np.linalg.pinv(np.dot(J.T, J))
        self._C_param = C_param
        std_dev = []
        std_pctg = []
        for i_ in range(nvars):
            std_dev.append(np.sqrt(C_param[i_, i_]))
            if result.x[i_] != 0:
                std_pctg.append(100.0 * std_dev[i_] / abs(result.x[i_]))
            else:
                std_pctg.append(float("nan"))
        self.std_dev = std_dev
        self.std_pctg = std_pctg
    except Exception as e:
        raise CalibrationError(f"Standard deviation calculation failed: {e}")
```

### `result_parameters()`

Meaning of parameters that only this subclass has.

:meth:`estimation_result` knows FIGAROH's own parameters. A subclass that adds others describes them here, or building the result is an error.

Returns:

| Type                        | Description                                                  |
| --------------------------- | ------------------------------------------------------------ |
| `Dict[str, Dict[str, str]]` | {name: {"unit": ..., "kind": ..., "description": ...}}; only |
| `Dict[str, Dict[str, str]]` | unit is required ("1" if dimensionless).                     |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def result_parameters(self) -> Dict[str, Dict[str, str]]:
    """Meaning of parameters that only this subclass has.

    :meth:`estimation_result` knows FIGAROH's own parameters. A subclass
    that adds others describes them here, or building the result is an
    error.

    Returns:
        ``{name: {"unit": ..., "kind": ..., "description": ...}}``; only
        ``unit`` is required (``"1"`` if dimensionless).
    """
    return {}
```

### `estimation_result(user_metadata=None)`

The outcome of :meth:`solve` as a typed, unit-labelled result.

Experimental (#302). Write it with :func:`figaroh.results.write_result`.

Parameters:

| Name            | Type             | Description                                       | Default |
| --------------- | ---------------- | ------------------------------------------------- | ------- |
| `user_metadata` | `Optional[dict]` | your own data, stored unchanged; JSON types only. | `None`  |

Returns:

| Name               | Type | Description               |
| ------------------ | ---- | ------------------------- |
| `EstimationResult` |      | of a failed run too, then |
|                    |      | without values.           |

Raises:

| Type          | Description                                                                              |
| ------------- | ---------------------------------------------------------------------------------------- |
| `ResultError` | :meth:solve has not run, or a parameter has no known unit (see :meth:result_parameters). |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def estimation_result(self, user_metadata: Optional[dict] = None):
    """The outcome of :meth:`solve` as a typed, unit-labelled result.

    Experimental (#302). Write it with
    :func:`figaroh.results.write_result`.

    Args:
        user_metadata: your own data, stored unchanged; JSON types only.

    Returns:
        EstimationResult: of a failed run too, then
        without values.

    Raises:
        ResultError: :meth:`solve` has not run, or a parameter has no
            known unit (see :meth:`result_parameters`).
    """
    from figaroh.results._calibration import calibration_result

    return calibration_result(self, user_metadata)
```

### `redistribute_parameters()`

Joint corrections with standard deviations, for export.

- `structural` method: the fitted base parameters are lifted onto every joint parameter by a weighted minimum-norm lift (:func:`figaroh.calibration.estimation.lift_structural`, figaroh-plus#111): among all joint corrections that reproduce the fit, the most plausible under the expected error sizes (`calib_config["estimation"]["priors"]`, defaults in `estimation.DEFAULT_PRIORS`). Rows the base frame carries and rows the fit dropped are held at 0, so the lifted model predicts what the fit predicts, and the result does not depend on which representative the QR chose. `std_dev` is conditional on that choice of lift: it propagates the fitted uncertainty and is 0 in directions the data does not see.
- other methods (figaroh-plus#113): the fitted joint parameters directly; candidates left out of the fit are 0.

Tool-point and base-frame parameters are not included.

Returns:

| Name   | Type   | Description                                          |
| ------ | ------ | ---------------------------------------------------- |
| `dict` | `dict` | {name: {"value": float, "std_dev": float}} for every |
|        | `dict` | joint parameter of the calibration level.            |

Raises:

| Type               | Description                                                                                                                       |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `CalibrationError` | If solve() hasn't run yet (no _C_param/ self.var_), or create_param_list() didn't populate the base-mapping keys in calib_config. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def redistribute_parameters(self) -> dict:
    """Joint corrections with standard deviations, for export.

    - ``structural`` method: the fitted base parameters are lifted onto
      every joint parameter by a weighted minimum-norm lift
      (:func:`figaroh.calibration.estimation.lift_structural`,
      figaroh-plus#111): among all joint corrections that reproduce the
      fit, the most plausible under the expected error sizes
      (``calib_config["estimation"]["priors"]``, defaults in
      ``estimation.DEFAULT_PRIORS``). Rows the base frame carries and
      rows the fit dropped are held at 0, so the lifted model predicts
      what the fit predicts, and the result does not depend on which
      representative the QR chose. ``std_dev`` is conditional on that
      choice of lift: it propagates the fitted uncertainty and is 0 in
      directions the data does not see.
    - other methods (figaroh-plus#113): the fitted joint parameters
      directly; candidates left out of the fit are 0.

    Tool-point and base-frame parameters are not included.

    Returns:
        dict: ``{name: {"value": float, "std_dev": float}}`` for every
        joint parameter of the calibration level.

    Raises:
        CalibrationError: If `solve()` hasn't run yet (no `_C_param`/
            `self.var_`), or `create_param_list()` didn't populate the
            base-mapping keys in `calib_config`.
    """
    require_open_chain(
        self.calib_config, "redistribute_parameters()", PARAMETER_FILE
    )
    C_param = getattr(self, "_C_param", None)
    var_ = getattr(self, "var_", None)
    if C_param is None or var_ is None:
        raise CalibrationError(
            "redistribute_parameters requires solve() to have run first"
        )
    report = self.calib_config.get("estimation_report")
    if report is not None:
        # non-structural methods (#113) estimate the full joint
        # parameters directly: nothing to redistribute. Candidates
        # left out of the fit are at nominal (0, std 0).
        names = list(self.calib_config["param_name"])
        std = np.sqrt(np.abs(np.diag(C_param)))
        fitted = {n: (float(v), float(s)) for n, v, s in zip(names, var_, std)}
        return {
            n: {
                "value": fitted.get(n, (0.0, 0.0))[0],
                "std_dev": fitted.get(n, (0.0, 0.0))[1],
            }
            for n in report["candidates"]
        }
    if self.calib_config.get("base_mapping_matrix") is None or (
        self.calib_config.get("base_mapping_param_names") is None
    ):
        raise CalibrationError(
            "base mapping matrix not available in calib_config -- "
            "was create_param_list() run?"
        )
    names, theta, cov = estimation.lift_structural(self)
    std = np.sqrt(np.abs(np.diag(cov)))
    return {
        name: {"value": float(theta[i]), "std_dev": float(std[i])}
        for i, name in enumerate(names)
    }
```

### `require_exportable(allow_failed_fit=False)`

Refuse to export a calibration whose `fit` stage `failed`.

The gateway of every calibration export (:meth:`joint_corrections`, hence the URDF export, and `export_geometric_calibration_yaml`). A failed fit records stage `export` as failed and raises :class:`CalibrationError`. `allow_failed_fit=True` is the explicit override for a diagnostic export: it logs a warning, records stage `export` as `fallback` and notes the override in the run provenance. A successful fit is unaffected.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def require_exportable(self, allow_failed_fit: bool = False) -> None:
    """Refuse to export a calibration whose ``fit`` stage ``failed``.

    The gateway of every calibration export (:meth:`joint_corrections`,
    hence the URDF export, and ``export_geometric_calibration_yaml``).
    A failed fit records stage ``export`` as failed and raises
    :class:`CalibrationError`. ``allow_failed_fit=True`` is the explicit
    override for a diagnostic export: it logs a warning, records stage
    ``export`` as ``fallback`` and notes the override in the run
    provenance. A successful fit is unaffected.
    """
    from figaroh.tools.stages import record_stage

    fit = next(
        (s for s in getattr(self, "stages", None) or [] if s.stage == "fit"), None
    )
    if fit is None or fit.status != "failed":
        return
    reason = f"the fit failed ({fit.reason or 'solver did not converge'})"
    if allow_failed_fit:
        logger.warning(
            "Exporting from a failed fit (allow_failed_fit=True): %s", reason
        )
        record_stage(
            self,
            "export",
            "fallback",
            f"exported from a failed fit, diagnostic only: {reason}",
        )
        prov = getattr(self, "_run_provenance", None)
        if isinstance(prov, dict):
            prov["export_override"] = {
                "allow_failed_fit": True,
                "fit_reason": fit.reason,
            }
        return
    record_stage(self, "export", "failed", reason)
    raise CalibrationError(
        f"export failed: {reason}; nothing to export. Pass "
        f"allow_failed_fit=True for a diagnostic export only."
    )
```

### `joint_corrections(lift=True, drop_unsupported=False, allow_failed_fit=False)`

Joint parameter values to write into a URDF (`export_urdf`).

`lift=True`: :meth:`redistribute_parameters` (the weighted lift for `structural`; the fitted values otherwise), so the URDF and the PAL export carry the same corrections. `lift=False`: the fitted joint parameters as estimated (for `structural`, one representative per dependent group and the rest at 0). Either way the reloaded URDF, with :meth:`metrology_frames` applied outside it, reproduces the calibrated forward kinematics (figaroh-plus#62).

Frame parameters are never included; see :meth:`metrology_frames`.

Parameters:

| Name               | Type   | Description                                                                                                                                                                       | Default |
| ------------------ | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `lift`             | `bool` | see above.                                                                                                                                                                        | `True`  |
| `drop_unsupported` | `bool` | leave out fitted parameters a URDF cannot carry (elastic k\_\*, contact planes, ...). By default they raise, because the reloaded model would then not reproduce the calibration. | `False` |
| `allow_failed_fit` | `bool` | export although the solver failed, for diagnosis only; see :meth:require_exportable.                                                                                              | `False` |

Raises:

| Type               | Description                                                                                                                                                                        |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CalibrationError` | if the fit stage failed (stage export is recorded as failed), or if the fit has parameters that are neither frames nor kinematic joint corrections, and drop_unsupported is False. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def joint_corrections(
    self,
    lift: bool = True,
    drop_unsupported: bool = False,
    allow_failed_fit: bool = False,
) -> Dict[str, float]:
    """Joint parameter values to write into a URDF (``export_urdf``).

    ``lift=True``: :meth:`redistribute_parameters` (the weighted lift
    for ``structural``; the fitted values otherwise), so the URDF and
    the PAL export carry the same corrections. ``lift=False``: the
    fitted joint parameters as estimated (for ``structural``, one
    representative per dependent group and the rest at 0). Either way
    the reloaded URDF, with :meth:`metrology_frames` applied outside
    it, reproduces the calibrated forward kinematics (figaroh-plus#62).

    Frame parameters are never included; see :meth:`metrology_frames`.

    Args:
        lift: see above.
        drop_unsupported: leave out fitted parameters a URDF cannot
            carry (elastic ``k_*``, contact planes, ...). By default
            they raise, because the reloaded model would then not
            reproduce the calibration.
        allow_failed_fit: export although the solver failed, for
            diagnosis only; see :meth:`require_exportable`.

    Raises:
        CalibrationError: if the ``fit`` stage ``failed`` (stage
            ``export`` is recorded as failed), or if the fit has parameters that are neither
            frames nor kinematic joint corrections, and
            ``drop_unsupported`` is False.
    """
    from figaroh.tools.urdf_exporter import is_kinematic_correction

    # a URDF cannot describe the loop, so its reload could not reproduce the fit
    require_open_chain(self.calib_config, "URDF export", PARAMETER_FILE)
    self.require_exportable(allow_failed_fit)
    if lift:
        values = {n: v["value"] for n, v in self.redistribute_parameters().items()}
    else:
        frames = set(self._frame_param_names())
        values = {
            n: float(v)
            for n, v in zip(self.calib_config["param_name"], self.var_)
            if n not in frames
        }
    # a candidate the selection left out is 0: nothing is lost (#293)
    unsupported = [
        n for n, v in values.items() if v != 0.0 and not is_kinematic_correction(n)
    ]
    values = {n: v for n, v in values.items() if is_kinematic_correction(n)}
    if unsupported and not drop_unsupported:
        from figaroh.tools.stages import record_stage

        record_stage(
            self,
            "export",
            "failed",
            f"not representable in a URDF: {unsupported[:6]}",
        )
        raise CalibrationError(
            f"{len(unsupported)} fitted parameter(s) cannot be written to "
            f"a URDF, so the exported model would not reproduce this "
            f"calibration: {unsupported[:6]}"
            f"{' ...' if len(unsupported) > 6 else ''}. Pass "
            f"drop_unsupported=True to export the kinematic corrections "
            f"only, and keep the others from calibrator.var_."
        )
    return values
```

### `metrology_frames()`

Fitted base frame and tool point: the measurement setup.

`base_*` places the robot base in the measurement frame (mocap world, camera); `pEE*`/`phiEE*` place the measured point on the tool. A frame that differs between sessions is returned once per session, with the session at the end of the name (`base_px_<session>`, `pEEx_1_<session>`, #295). They describe this setup, not the robot, so they are never in :meth:`joint_corrections` and `export_urdf` does not write them. To reproduce the calibrated measurements from an exported URDF, apply them outside it, e.g. `calc_updated_fkm(reloaded_model, ..., values, q, dict(calib_config, param_name=list(frames)))`. Frames given as known (`known_baseframe`/`known_tipframe`) are not fitted and not returned.

Raises:

| Type               | Description                |
| ------------------ | -------------------------- |
| `CalibrationError` | If solve() hasn't run yet. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def metrology_frames(self) -> Dict[str, float]:
    """Fitted base frame and tool point: the measurement setup.

    ``base_*`` places the robot base in the measurement frame (mocap
    world, camera); ``pEE*``/``phiEE*`` place the measured point on the
    tool. A frame that differs between sessions is returned once per
    session, with the session at the end of the name
    (``base_px_<session>``, ``pEEx_1_<session>``, #295).
    They describe this setup, not the robot, so they are never in
    :meth:`joint_corrections` and ``export_urdf`` does not write them.
    To reproduce the calibrated measurements from an exported URDF,
    apply them outside it, e.g. ``calc_updated_fkm(reloaded_model, ...,
    values, q, dict(calib_config, param_name=list(frames)))``.
    Frames given as known (``known_baseframe``/``known_tipframe``) are
    not fitted and not returned.

    Raises:
        CalibrationError: If `solve()` hasn't run yet.
    """
    if getattr(self, "var_", None) is None:
        raise CalibrationError("metrology_frames requires solve() to have run")
    frames = set(self._frame_param_names())
    return {
        n: float(v)
        for n, v in zip(self.calib_config["param_name"], self.var_)
        if n in frames
    }
```

### `plot_errors_distribution()`

Plot error distribution analysis for calibration assessment.

Creates bar plots showing pose error magnitudes across all samples and markers. This visualization helps identify problematic measurements, assess calibration quality, and detect outliers in the dataset.

The plots display error magnitudes (in meters) for each sample, with separate subplots for each marker when multiple markers are used.

Prerequisites

- Calibration must have run (STATUS "CALIBRATED", or "FAILED" to inspect a fit that did not converge)
- Error analysis must be computed (self.\_PEE_dist available)

Side Effects

- Creates matplotlib figure with error distribution plots
- Figure remains open until explicitly closed or plt.show() called

Raises:

| Type               | Description                             |
| ------------------ | --------------------------------------- |
| `CalibrationError` | If calibration has not been performed   |
| `AttributeError`   | If error analysis data is not available |

See Also

plot_3d_poses: 3D visualization of pose comparisons calc_stddev: Error statistics computation

Source code in `src/figaroh/calibration/base_calibration.py`

```
def plot_errors_distribution(self):
    """Plot error distribution analysis for calibration assessment.

    Creates bar plots showing pose error magnitudes across all samples
    and markers. This visualization helps identify problematic
    measurements, assess calibration quality, and detect outliers in
    the dataset.

    The plots display error magnitudes (in meters) for each sample,
    with separate subplots for each marker when multiple markers are used.

    Prerequisites:
        - Calibration must have run (STATUS "CALIBRATED", or "FAILED" to
          inspect a fit that did not converge)
        - Error analysis must be computed (self._PEE_dist available)

    Side Effects:
        - Creates matplotlib figure with error distribution plots
        - Figure remains open until explicitly closed or plt.show() called

    Raises:
        CalibrationError: If calibration has not been performed
        AttributeError: If error analysis data is not available

    See Also:
        plot_3d_poses: 3D visualization of pose comparisons
        calc_stddev: Error statistics computation
    """
    if self.STATUS == "NOT CALIBRATED":
        raise CalibrationError("Calibration not performed yet")

    fig1, ax1 = plt.subplots(self.calib_config["NbMarkers"], 1)
    colors = ["blue", "red", "yellow", "purple"]

    if self.calib_config["NbMarkers"] == 1:
        ax1.bar(np.arange(self.calib_config["NbSample"]), self._PEE_dist[0, :])
        ax1.set_xlabel("Sample", fontsize=25)
        ax1.set_ylabel("Error (meter)", fontsize=30)
        ax1.tick_params(axis="both", labelsize=30)
        ax1.grid()
    else:
        for i in range(self.calib_config["NbMarkers"]):
            ax1[i].bar(
                np.arange(self.calib_config["NbSample"]),
                self._PEE_dist[i, :],
                color=colors[i],
            )
            ax1[i].set_xlabel("Sample", fontsize=25)
            ax1[i].set_ylabel("Error of marker %s (meter)" % (i + 1), fontsize=25)
            ax1[i].tick_params(axis="both", labelsize=30)
            ax1[i].grid()
```

### `plot_3d_poses(INCLUDE_UNCALIB=False)`

Plot 3D poses comparing measured vs estimated poses.

Parameters:

| Name              | Type   | Description                           | Default |
| ----------------- | ------ | ------------------------------------- | ------- |
| `INCLUDE_UNCALIB` | `bool` | Whether to include uncalibrated poses | `False` |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def plot_3d_poses(self, INCLUDE_UNCALIB: bool = False):
    """Plot 3D poses comparing measured vs estimated poses.

    Args:
        INCLUDE_UNCALIB (bool): Whether to include uncalibrated poses
    """
    if self.STATUS == "NOT CALIBRATED":
        raise CalibrationError("Calibration not performed yet")

    fig2 = plt.figure()
    fig2.suptitle("Visualization of estimated poses and measured pose in Cartesian")
    ax2 = fig2.add_subplot(111, projection="3d")
    PEEm_LM2d = self.PEE_measured.reshape(
        (
            self.calib_config["NbMarkers"] * self.calib_config["calibration_index"],
            self.calib_config["NbSample"],
        )
    )
    PEEe_sol = self.get_pose_from_measure(self.LM_result.x)
    PEEe_sol2d = PEEe_sol.reshape(
        (
            self.calib_config["NbMarkers"] * self.calib_config["calibration_index"],
            self.calib_config["NbSample"],
        )
    )
    PEEe_uncalib = self.get_pose_from_measure(self.uncalib_values)
    PEEe_uncalib2d = PEEe_uncalib.reshape(
        (
            self.calib_config["NbMarkers"] * self.calib_config["calibration_index"],
            self.calib_config["NbSample"],
        )
    )
    for i in range(self.calib_config["NbMarkers"]):
        ax2.scatter3D(
            PEEm_LM2d[i * 3, :],
            PEEm_LM2d[i * 3 + 1, :],
            PEEm_LM2d[i * 3 + 2, :],
            marker="^",
            color="blue",
            label="Measured",
        )
        ax2.scatter3D(
            PEEe_sol2d[i * 3, :],
            PEEe_sol2d[i * 3 + 1, :],
            PEEe_sol2d[i * 3 + 2, :],
            marker="o",
            color="red",
            label="Estimated",
        )
        if INCLUDE_UNCALIB:
            ax2.scatter3D(
                PEEe_uncalib2d[i * 3, :],
                PEEe_uncalib2d[i * 3 + 1, :],
                PEEe_uncalib2d[i * 3 + 2, :],
                marker="x",
                color="green",
                label="Uncalibrated",
            )
        for j in range(self.calib_config["NbSample"]):
            ax2.plot3D(
                [PEEm_LM2d[i * 3, j], PEEe_sol2d[i * 3, j]],
                [PEEm_LM2d[i * 3 + 1, j], PEEe_sol2d[i * 3 + 1, j]],
                [PEEm_LM2d[i * 3 + 2, j], PEEe_sol2d[i * 3 + 2, j]],
                color="red",
            )
            if INCLUDE_UNCALIB:
                ax2.plot3D(
                    [PEEm_LM2d[i * 3, j], PEEe_uncalib2d[i * 3, j]],
                    [
                        PEEm_LM2d[i * 3 + 1, j],
                        PEEe_uncalib2d[i * 3 + 1, j],
                    ],
                    [
                        PEEm_LM2d[i * 3 + 2, j],
                        PEEe_uncalib2d[i * 3 + 2, j],
                    ],
                    color="green",
                )
    ax2.set_xlabel("X - front (meter)")
    ax2.set_ylabel("Y - side (meter)")
    ax2.set_zlabel("Z - height (meter)")
    ax2.grid()
    ax2.legend()
```

### `plot_joint_configurations()`

Plot joint configurations within range bounds.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def plot_joint_configurations(self):
    """Plot joint configurations within range bounds."""
    fig4 = plt.figure()
    fig4.suptitle("Joint configurations with joint bounds")
    ax4 = fig4.add_subplot(111, projection="3d")
    lb = ub = []
    for j in self.calib_config["config_idx"]:
        lb = np.append(lb, self.model.lowerPositionLimit[j])
        ub = np.append(ub, self.model.upperPositionLimit[j])
    q_actJoint = self.q_measured[:, self.calib_config["config_idx"]]
    sample_range = np.arange(self.calib_config["NbSample"])
    for i in range(len(self.calib_config["actJoint_idx"])):
        ax4.scatter3D(q_actJoint[:, i], sample_range, i)
    for i in range(len(self.calib_config["actJoint_idx"])):
        ax4.plot([lb[i], ub[i]], [sample_range[0], sample_range[0]], [i, i])
        ax4.set_xlabel("Angle (rad)")
        ax4.set_ylabel("Sample")
        ax4.set_zlabel("Joint")
        ax4.grid()
```

### `save_results(output_dir='results')`

Save calibration results using unified results manager.

Returns:

| Name   | Type | Description                                          |
| ------ | ---- | ---------------------------------------------------- |
| `dict` |      | format -> path written; None when there is no result |
|        |      | yet.                                                 |

Raises:

| Type           | Description                                                                  |
| -------------- | ---------------------------------------------------------------------------- |
| `RuntimeError` | If no results manager was set up by solve().                                 |
| `Exception`    | Whatever the writer raised. A failed save is not reported as a return value. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def save_results(self, output_dir="results"):
    """Save calibration results using unified results manager.

    Returns:
        dict: format -> path written; ``None`` when there is no result
        yet.

    Raises:
        RuntimeError: If no results manager was set up by ``solve()``.
        Exception: Whatever the writer raised. A failed save is not
            reported as a return value.
    """
    if getattr(self, "results_data", None) is None:
        logger.warning("No calibration results to save. Run solve() first.")
        return

    # Use pre-initialized results manager if available
    if getattr(self, "results_manager", None) is None:
        raise RuntimeError(
            "No results manager available; calibration results were not saved."
        )

    # The manager holds self.results_data
    saved_files = self.results_manager.save_results(
        output_dir=output_dir, save_formats=["yaml", "csv", "npz"]
    )

    logger.info("Calibration results saved using ResultsManager")
    for fmt, path in saved_files.items():
        logger.info(f"  {fmt}: {path}")

    return saved_files
```

### `export_html_report(output_path=None, output_dir='results')`

Export the calibration quality report as a self-contained HTML file — the visual counterpart of :meth:`print_quality_report`.

Renders the same metrics (convergence, per-DOF residuals, parameter uncertainty, correlation, validation) already computed during :meth:`solve`, plus an auto-generated "insights" section flagging ill-conditioning, poorly identified parameters, and strongly correlated pairs.

Parameters:

| Name          | Type  | Description                                                                                      | Default     |
| ------------- | ----- | ------------------------------------------------------------------------------------------------ | ----------- |
| `output_path` | `str` | Explicit file path for the report. If omitted, defaults to {output_dir}/calibration_report.html. | `None`      |
| `output_dir`  | `str` | Directory used when output_path is omitted.                                                      | `'results'` |

Returns:

| Name  | Type  | Description                         |
| ----- | ----- | ----------------------------------- |
| `str` | `str` | The path the report was written to. |

Raises:

| Type             | Description                   |
| ---------------- | ----------------------------- |
| `AttributeError` | If called before :meth:solve. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def export_html_report(
    self, output_path: str = None, output_dir: str = "results"
) -> str:
    """Export the calibration quality report as a self-contained HTML
    file — the visual counterpart of :meth:`print_quality_report`.

    Renders the same metrics (convergence, per-DOF residuals,
    parameter uncertainty, correlation, validation) already computed
    during :meth:`solve`, plus an auto-generated "insights" section
    flagging ill-conditioning, poorly identified parameters, and
    strongly correlated pairs.

    Args:
        output_path: Explicit file path for the report. If omitted,
            defaults to ``{output_dir}/calibration_report.html``.
        output_dir: Directory used when ``output_path`` is omitted.

    Returns:
        str: The path the report was written to.

    Raises:
        AttributeError: If called before :meth:`solve`.
    """
    if not hasattr(self, "evaluation_metrics"):
        raise AttributeError("No calibration results available. Run solve() first.")

    from os import makedirs
    from os.path import join
    from figaroh.tools.report import generate_calibration_report

    if output_path is None:
        makedirs(output_dir, exist_ok=True)
        output_path = join(output_dir, "calibration_report.html")

    generate_calibration_report(self, output_path=output_path)
    logger.info(f"HTML quality report written to {output_path}")
    return output_path
```

### `verify(thresholds=None, scope='prediction')`

Return scoped acceptance evidence with explicit incomplete states.

`scope="execution"` checks finite numerical fit outputs; it does not certify prediction, physical parameters or export. `scope="prediction"` (default) additionally requires independent validation and explicit application error limits. No universal improvement, correlation, conditioning or prediction-error gate is imposed.

`thresholds` maps metric names to `threshold`, `comparison` (min/max), and optional `required` (default True). Missing required evidence produces not_evaluated, not PASS. Nonfinite evidence fails. `passed` is True only when all required checks in scope pass.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def verify(
    self,
    thresholds: Optional[Dict[str, Dict[str, Any]]] = None,
    scope: str = "prediction",
):
    """Return scoped acceptance evidence with explicit incomplete states.

    ``scope="execution"`` checks finite numerical fit outputs;
    it does not certify prediction, physical parameters or export.
    ``scope="prediction"`` (default) additionally requires independent validation
    and explicit application error limits. No universal improvement,
    correlation, conditioning or prediction-error gate is imposed.

    ``thresholds`` maps metric names to ``threshold``, ``comparison``
    (min/max), and optional ``required`` (default True). Missing required
    evidence produces not_evaluated, not PASS. Nonfinite evidence fails.
    ``passed`` is True only when all required checks in scope pass.
    """
    if not hasattr(self, "evaluation_metrics"):
        raise AttributeError("No calibration results available. Run solve() first.")

    from figaroh.tools._report_common import (
        CALIBRATION_DEFAULT_THRESHOLDS,
        scoped_verification,
    )
    from figaroh.tools.report import _build_insights
    from figaroh.tools.provenance import collect_run_provenance

    thresholds = (
        thresholds if thresholds is not None else CALIBRATION_DEFAULT_THRESHOLDS
    )

    eval_ = self.evaluation_metrics
    n_samples = self.calib_config.get("NbSample", 0)
    param_names = self.calib_config.get("param_name", [])
    results_data = getattr(self, "results_data", None) or {}
    validation = results_data.get("validation_metrics")

    metrics: Dict[str, float] = {
        "condition_number": eval_.get("condition_number", float("nan")),
        "rmse": eval_.get("rmse", float("nan")),
        "outlier_percentage": eval_.get("outlier_percentage", float("nan")),
    }
    independent = (
        bool(getattr(self, "_val_available", False)) and validation is not None
    )
    # Position/orientation metrics only for the kinds actually
    # measured, not inferred from the component count (#100)
    comps = _measured_components(self.calib_config)
    prediction_keys = []
    if comps["pos_rows"]:
        prediction_keys.append("position_rmse_mm")
    if comps["orient_rows"]:
        prediction_keys.append("orientation_rmse_deg")
    if validation is not None:
        # Training-data fallback stays labelled as training evidence, so
        # it can never satisfy a validation_* prediction limit.
        prefix = "" if independent else "training_"
        if comps["pos_rows"]:
            metrics[f"{prefix}position_rmse_mm"] = validation.get(
                "pos_rmse_calibrated_mm", float("nan")
            )
        if comps["orient_rows"]:
            metrics[f"{prefix}orientation_rmse_deg"] = validation.get(
                "orient_rmse_calibrated_deg", float("nan")
            )
    verdict = scoped_verification(
        metrics,
        thresholds,
        scope,
        {
            "finite_fit_rmse": eval_.get("rmse"),
            "finite_parameters": results_data.get("calibrated parameters values"),
            "finite_residuals": results_data.get("residuals"),
        },
        independent,
        prediction_keys,
        solver_success=eval_.get("optimization_success"),
        facts={
            "requested_validation_loaded": (
                not self.calib_config.get("validation_data_file")
                or bool(getattr(self, "_val_available", False))
            )
        },
    )
    verdict.insights = [
        i["text"]
        for i in _build_insights(eval_, n_samples, param_names, validation)
    ]
    verdict.metadata = getattr(
        self, "_run_provenance", None
    ) or collect_run_provenance(self, "calibration")

    dof_names = comps["names"]
    if validation is not None and "error_nominal_per_dof" in validation:
        # one entry per point of each sample (marker-major, #119)
        n_val = validation.get("n_val_samples", 0) * validation.get("n_markers", 1)
        dof_names = validation.get("dof_names", dof_names)
        verdict.series = {
            "time": list(range(n_val)),
            "dof_names": dof_names,
            "nominal": validation["error_nominal_per_dof"],
            "fitted": validation["error_fitted_per_dof"],
            "measured": {name: [0.0] * n_val for name in dof_names},
        }
    verdict.compat = {
        "dof_names": dof_names,
        "sample_count": n_samples,
        "config_sha256": verdict.metadata.get("config", {}).get("sha256"),
    }
    from figaroh.tools.stages import apply_to_verdict

    # the reported parameters come from the fit (phi_base / var_)
    apply_to_verdict(verdict, self, selected_stage="fit")
    return verdict
```

### `export_verification_report(output_path=None, output_dir='results', thresholds=None, scope='prediction')`

Write this calibration's :meth:`verify` verdict as JSON.

Parameters:

| Name          | Type                                  | Description                                                                             | Default        |
| ------------- | ------------------------------------- | --------------------------------------------------------------------------------------- | -------------- |
| `output_path` | `str`                                 | Explicit file path. If omitted, defaults to {output_dir}/calibration_verification.json. | `None`         |
| `output_dir`  | `str`                                 | Directory used when output_path is omitted.                                             | `'results'`    |
| `thresholds`  | `Optional[Dict[str, Dict[str, Any]]]` | Forwarded to :meth:verify.                                                              | `None`         |
| `scope`       | `str`                                 | Forwarded to :meth:verify; default prediction acceptance.                               | `'prediction'` |

Returns:

| Name  | Type  | Description                               |
| ----- | ----- | ----------------------------------------- |
| `str` | `str` | The path the JSON verdict was written to. |

Source code in `src/figaroh/calibration/base_calibration.py`

```
def export_verification_report(
    self,
    output_path: str = None,
    output_dir: str = "results",
    thresholds: Optional[Dict[str, Dict[str, Any]]] = None,
    scope: str = "prediction",
) -> str:
    """Write this calibration's :meth:`verify` verdict as JSON.

    Args:
        output_path: Explicit file path. If omitted, defaults to
            ``{output_dir}/calibration_verification.json``.
        output_dir: Directory used when ``output_path`` is omitted.
        thresholds: Forwarded to :meth:`verify`.
        scope: Forwarded to :meth:`verify`; default prediction acceptance.

    Returns:
        str: The path the JSON verdict was written to.
    """
    import dataclasses
    import json
    from os import makedirs
    from os.path import join

    verdict = self.verify(thresholds=thresholds, scope=scope)
    verdict_dict = dataclasses.asdict(verdict)

    results_manager = getattr(self, "results_manager", None)
    if results_manager is not None:
        verdict_dict = results_manager._convert_for_serialization(verdict_dict)

    if output_path is None:
        makedirs(output_dir, exist_ok=True)
        output_path = join(output_dir, "calibration_verification.json")

    from figaroh.tools._report_common import verification_json_data
    from figaroh.tools.stages import with_schema as _with_schema

    with open(output_path, "w") as f:
        json.dump(
            verification_json_data(_with_schema(self, verdict_dict)),
            f,
            indent=2,
            allow_nan=False,
        )

    logger.info(f"Verification report written to {output_path}")
    return output_path
```

### `print_quality_report()`

Print a formatted calibration quality report to the terminal.

Reports convergence, per-DOF residual statistics, validation metrics (if available), parameter uncertainty, and correlations.

Source code in `src/figaroh/calibration/base_calibration.py`

```
def print_quality_report(self):
    """Print a formatted calibration quality report to the terminal.

    Reports convergence, per-DOF residual statistics, validation
    metrics (if available), parameter uncertainty, and correlations.
    """
    eval_ = self.evaluation_metrics
    val = (
        self._compute_validation_metrics()
        if hasattr(self, "_compute_validation_metrics")
        else None
    )

    print()
    print("=" * 70)
    print("  CALIBRATION QUALITY REPORT")
    print("=" * 70)
    from figaroh.tools._report_common import (
        closed_loops_text,
        excluded_samples,
        noise_ratio_text,
    )
    from figaroh.tools.stages import stages_line

    print(f"  Stages:       {stages_line(self)}")

    # ── Convergence ──
    status = (
        "\u2713 converged" if eval_["optimization_success"] else "\u2717 failed"
    )
    print(
        f"  Convergence:  {status}    "
        f"Iterations: {eval_['n_iterations']}    "
        f"Cost: {eval_['cost']:.6f}"
    )
    threshold = eval_.get("outlier_threshold")
    max_angle = eval_.get("outlier_threshold_rotation")
    limits = "position error > " + (
        f"{threshold * 1e3:.1f} mm" if threshold is not None else "no threshold"
    )
    if max_angle is not None:
        angle = f"attitude error > {np.degrees(max_angle):.2f} deg"
        has_position = any(self.calib_config["measurability"][:3])
        limits = f"{limits}, {angle}" if has_position else angle
    print(
        f"  Excluded:     {eval_['n_outliers']} "
        f"/ {self.calib_config['NbSample']} samples "
        f"({eval_['outlier_percentage']:.1f}%), {limits}"
    )
    samples = excluded_samples(eval_)
    if samples and max_angle is None:
        print(
            "                "
            + ", ".join(f"#{s['sample']} ({s['position']})" for s in samples)
        )
    elif samples:
        for s in samples:
            print(
                f"                #{s['sample']}: {s['reason']} "
                f"({s['position']}, {s['attitude']})"
            )

    cond_label = eval_.get("condition_label", "unavailable")
    cond_num = eval_.get("condition_number", float("nan"))
    if not np.isnan(cond_num):
        print(f"  Condition:    {cond_num:.1f} ({cond_label})")
    else:
        print(f"  Condition:    {cond_label}")
    noise = noise_ratio_text(eval_)
    if noise:
        print(f"  Noise:        {noise}")
    loops = closed_loops_text(eval_)
    if loops:
        print(f"  Closed loops: {loops}")

    # ── Per-DOF residuals ──
    per_dof = eval_.get("per_dof_stats", {})
    if per_dof and per_dof.get("dof_names"):
        print("-" * 70)
        n = self.calib_config["NbSample"]
        print(f"  Per-DOF Residuals (training set, n={n})")
        names = per_dof["dof_names"]
        means = per_dof.get("mean", [])
        stds = per_dof.get("std", [])
        rmses = per_dof.get("rmse", [])
        maxes = per_dof.get("max_abs", [])
        r2s = per_dof.get("r_squared", [])
        print(
            f"  {'DOF':<12s} {'Mean':>10s} {'Std':>10s} "
            f"{'RMSE':>10s} {'Max':>10s} {'R²':>10s}"
        )
        print(f"  {'-'*12} {'-'*10} {'-'*10} " f"{'-'*10} {'-'*10} {'-'*10}")
        for i in range(len(names)):
            m = f"{means[i]:10.4f}" if i < len(means) else "         -"
            s = f"{stds[i]:10.4f}" if i < len(stds) else "         -"
            r = f"{rmses[i]:10.4f}" if i < len(rmses) else "         -"
            x = f"{maxes[i]:10.4f}" if i < len(maxes) else "         -"
            q = f"{r2s[i]:10.4f}" if i < len(r2s) else "         -"
            print(f"  {names[i]:<12s} {m} {s} {r} {x} {q}")

    # ── Overall ──
    overall = per_dof.get("overall", {}) if per_dof else {}
    if overall:
        print("-" * 70)
        print("  Overall (measured components of each kind)")

        def _fmt(value, spec, unit):
            if value is None or np.isnan(value):
                return "not measured"
            return f"{value:{spec}} {unit}"

        for stat, key in (("RMSE", "rmse"), ("MAE", "mae"), ("max", "max")):
            if f"pos_{key}_mm" not in overall:
                continue
            pos = _fmt(overall[f"pos_{key}_mm"], ".2f", "mm")
            orient = _fmt(overall[f"orient_{key}_deg"], ".4f", "deg")
            print(
                f"    {'Position ' + stat + ':':<18s}{pos}    "
                f"{'Orientation ' + stat + ':':<19s}{orient}"
            )

    # ── Validation ──
    print("-" * 70)
    if val is not None:
        if val.get("validation_source") == "calibration_data_fallback":
            # a held-out set evaluated outside BaseCalibration is not
            # seen here (#100)
            print(
                "  ⚠ WARNING: no validation_data_file loaded by this "
                "calibration — falling back to calibration data. "
                "These are NOT an independent generalization test; "
                "a held-out evaluation done elsewhere is not shown."
            )
            print(f"  Validation (calibration set, n={val['n_val_samples']})")
        else:
            print(f"  Validation (separate set, n={val['n_val_samples']})")
        print(
            f"  {'Metric':<20s} {'Nominal':>10s} "
            f"{'Calibrated':>12s} {'Improvement':>14s}"
        )
        print(f"  {'-'*20} {'-'*10} {'-'*12} {'-'*14}")
        for label, kind, unit, digits in (
            ("Position RMSE", "pos_rmse", "mm", 2),
            ("Orientation RMSE", "orient_rmse", "deg", 4),
            ("Position max", "pos_max", "mm", 2),
            ("Orientation max", "orient_max", "deg", 4),
        ):
            nominal = val[f"{kind}_nominal_{unit}"]
            if np.isnan(nominal):
                continue  # no component of this kind measured (#100)
            calibrated = val[f"{kind}_calibrated_{unit}"]
            gain = val[f"{kind.split('_')[0]}_improvement_pct"]
            arrow = "\u2193" if gain > 0 else "\u2191"
            print(
                f"  {label:<20s} "
                f"{nominal:10.{digits}f} {unit}"
                f"{calibrated:12.{digits}f} {unit}"
                f"{gain:13.1f}%  {arrow}"
            )
        for k, (nominal, calibrated) in enumerate(_per_point_rows(val)):
            gain = (
                (nominal - calibrated) / nominal * 100 if nominal else float("nan")
            )
            arrow = "\u2193" if gain > 0 else "\u2191"
            print(
                f"  {f'  point {k + 1} RMSE':<20s} "
                f"{nominal:10.2f} mm{calibrated:12.2f} mm"
                f"{gain:13.1f}%  {arrow}"
            )
    else:
        # None also when a subclass evaluates its held-out set
        # itself, so do not claim there is none (#100)
        print("  Validation: not computed by this calibration.")
        print(
            "    Set validation_data_file, or report the held-out "
            "evaluation done outside BaseCalibration."
        )

    # ── Parameter uncertainty (top 5) ──
    std_pctg = eval_.get("param_stddev_percentage", [])
    std_dev = eval_.get("param_stdev", [])
    param_names = self.calib_config.get("param_name", [])
    residual_dof = eval_.get("residual_dof")
    if (
        residual_dof is not None
        and residual_dof <= 0
        and self.calib_config.get("prior_noise") is None
    ):
        print("-" * 70)
        print(
            f"  Parameter Uncertainty: {residual_dof} residual degrees "
            "of freedom — uncertainty not estimable"
        )
    elif std_pctg and param_names:
        print("-" * 70)
        ranked = sorted(
            zip(param_names, std_dev, std_pctg),
            key=lambda x: -1.0 if np.isnan(x[2]) else x[2],
            reverse=True,
        )[:5]
        n_show = min(5, len(ranked))
        print(f"  Parameter Uncertainty (top {n_show} most uncertain)")
        print(
            f"  {'Parameter':<30s} {'Value':>12s} " f"{'±σ':>12s} {'σ/|val|':>10s}"
        )
        print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*10}")
        for name, sd, sp in ranked:
            print(f"  {name:<30s} {'':>12s} " f"{sd:12.6f} {sp:9.1f}%")

    # ── Correlated pairs ──
    corr_pairs = eval_.get("correlated_pairs", [])
    print("-" * 70)
    if corr_pairs:
        print("  Correlated pairs (|\u03c1| > 0.8):")
        for cp in corr_pairs:
            print(
                f"    {cp['param_i']:<30s} \u2194 "
                f"{cp['param_j']:<30s} "
                f"\u03c1 = {cp['correlation']:+.3f}"
            )
    else:
        print("  Parameter correlations: none exceed |\u03c1| > 0.8")

    # ── Compliance gains against their joint's offset (#293) ──
    compliance = eval_.get("compliance")
    if compliance:
        print("-" * 70)
        print("  Compliance gains, and correlation with the joint's offset:")
        for c in compliance:
            sd, rho = c["std_dev"], c["correlation"]
            print(
                f"    {c['name']:<30s} {c['value']:+.3e} \u00b1 "
                f"{'n/a' if sd is None else format(sd, '.1e')}  \u03c1 = "
                f"{'n/a' if rho is None else format(rho, '+.3f')}"
            )

    # ── Frames of each session (#295) ──
    session_frames = eval_.get("session_frames")
    if session_frames:
        print("-" * 70)
        print("  Frames per session (m, rad):")
        for name in next(iter(session_frames.values())):
            values = "  ".join(
                f"{s}: {frames[name]:+.6f}" for s, frames in session_frames.items()
            )
            print(f"    {name:<12s} {values}")

    print("=" * 70)
    print()
```

## calibration_tools

Calibration tools and algorithms for robot kinematic calibration.

This module contains the implementation of calibration algorithms including:

- Forward kinematics update functions
- Levenberg-Marquardt optimization
- Base regressor calculation
- Data loading and processing utilities

## `unified_to_legacy_config(robot, unified_calib_config)`

Convert unified configuration format to legacy calib_config format.

Maps the unified configuration structure to the `calib_config` dict the calibration classes consume.

Parameters:

| Name                   | Type           | Description                              | Default    |
| ---------------------- | -------------- | ---------------------------------------- | ---------- |
| `robot`                | `RobotWrapper` | Robot instance containing model and data | *required* |
| `unified_calib_config` | `dict`         | Configuration from create_task_config    | *required* |

Returns:

| Name   | Type   | Description                                   |
| ------ | ------ | --------------------------------------------- |
| `dict` | `dict` | Calibration configuration dict (calib_config) |

Raises:

| Type         | Description                                        |
| ------------ | -------------------------------------------------- |
| `KeyError`   | If required fields are missing from unified config |
| `ValueError` | If frame validation fails                          |

Example

> > > unified_config = create_task_config(robot, parsed_config, ... "calibration") legacy_config = unified_to_legacy_config(robot, unified_config)

Source code in `src/figaroh/calibration/config.py`

```
def unified_to_legacy_config(robot, unified_calib_config) -> dict:
    """Convert unified configuration format to legacy calib_config format.

    Maps the unified configuration structure to the ``calib_config`` dict the
    calibration classes consume.

    Args:
        robot (pin.RobotWrapper): Robot instance containing model and data
        unified_calib_config (dict): Configuration from create_task_config

    Returns:
        dict: Calibration configuration dict (``calib_config``)

    Raises:
        KeyError: If required fields are missing from unified config
        ValueError: If frame validation fails

    Example:
        >>> unified_config = create_task_config(robot, parsed_config,
        ...                                    "calibration")
        >>> legacy_config = unified_to_legacy_config(robot, unified_config)
    """
    # Initialize output configuration
    calib_config = {}

    # Extract unified config sections
    joints = unified_calib_config.get("joints", {})
    kinematics = unified_calib_config.get("kinematics", {})
    parameters = unified_calib_config.get("parameters", {})
    measurements = unified_calib_config.get("measurements", {})
    data = unified_calib_config.get("data", {})

    # 1. Extract basic robot information
    calib_config["robot_name"] = robot.model.name
    calib_config["q0"] = robot.q0
    calib_config["instance"] = unified_calib_config.get("instance", {})

    # 2. Extract and validate markers/measurements
    _extract_marker_info(calib_config, measurements)

    # 3. Extract and validate kinematic frames
    _extract_frame_info(calib_config, robot, kinematics)

    # 3a. Closed loops (#299), before anything assumes an open chain
    calib_config["closed_loops"] = parse_closed_loops(unified_calib_config, robot.model)

    # 4. Extract tool frame information
    _extract_tool_info(calib_config, robot, calib_config["end_frame"])

    # 5. Determine active joints
    _determine_active_joints(
        calib_config,
        robot,
        joints,
        calib_config["start_frame"],
        calib_config["end_frame"],
    )

    # 6. Extract poses
    _extract_poses(calib_config, measurements)

    # 7. Extract calibration parameters
    _extract_calibration_params(calib_config, robot, parameters)

    # 7a. Known payloads that differ between postures (#294)
    calib_config["payloads"] = parse_payload_table(
        measurements.get("payloads"), robot.model, calib_config["actJoint_idx"]
    )
    if calib_config["payloads"] and not calib_config["non_geom"]:
        logger.warning(
            "measurements.payloads has no effect without "
            "parameters.include_non_geometric"
        )
    # and frames that differ between measurement sessions (#295)
    calib_config["sessions"] = parse_sessions(measurements.get("sessions"))

    # 7b. Extract eye-hand (camera) calibration frames, if enabled
    _extract_eye_hand_params(calib_config, unified_calib_config)

    # 8. Extract data configuration
    calib_config["NbSample"] = data.get("number_of_samples", 500)
    calib_config["data_file"] = data.get("source_file")
    # held-out measurements in the same format; "" means none
    calib_config["validation_data_file"] = data.get("validation_data_file") or None
    calib_config["sample_configs_file"] = data.get("sample_configurations_file")

    return calib_config
```

## `get_sup_joints(model, start_frame, end_frame)`

Get list of supporting joints between two frames in kinematic chain.

Finds all joints that contribute to relative motion between start_frame and end_frame by analyzing their support branches in the kinematic tree.

Parameters:

| Name          | Type    | Description            | Default    |
| ------------- | ------- | ---------------------- | ---------- |
| `model`       | `Model` | Robot model            | *required* |
| `start_frame` | `str`   | Name of starting frame | *required* |
| `end_frame`   | `str`   | Name of ending frame   | *required* |

Returns:

| Type | Description                                                                                                                                                                                   |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|      | list\[int\]: Joint IDs ordered from start to end frame, handling cases: 1. Branch entirely contained in another branch 2. Disjoint branches with fixed root 3. Partially overlapping branches |

Raises:

| Type         | Description                                      |
| ------------ | ------------------------------------------------ |
| `ValueError` | If end frame appears before start frame in chain |

Note

Excludes "universe" joints from returned list since they don't contribute to relative motion.

Source code in `src/figaroh/calibration/config.py`

```
def get_sup_joints(model, start_frame, end_frame):
    """Get list of supporting joints between two frames in kinematic chain.

    Finds all joints that contribute to relative motion between start_frame and
    end_frame by analyzing their support branches in the kinematic tree.

    Args:
        model (pin.Model): Robot model
        start_frame (str): Name of starting frame
        end_frame (str): Name of ending frame

    Returns:
        list[int]: Joint IDs ordered from start to end frame, handling cases:
            1. Branch entirely contained in another branch
            2. Disjoint branches with fixed root
            3. Partially overlapping branches

    Raises:
        ValueError: If end frame appears before start frame in chain

    Note:
        Excludes "universe" joints from returned list since they don't
        contribute to relative motion.
    """
    start_frameId = model.getFrameId(start_frame)
    end_frameId = model.getFrameId(end_frame)
    start_par = model.frames[start_frameId].parentJoint
    end_par = model.frames[end_frameId].parentJoint
    branch_s = model.supports[start_par].tolist()
    branch_e = model.supports[end_par].tolist()
    # remove 'universe' joint from branches
    if model.names[branch_s[0]] == "universe":
        branch_s.remove(branch_s[0])
    if model.names[branch_e[0]] == "universe":
        branch_e.remove(branch_e[0])

    # find over-lapping joints in two branches
    shared_joints = list(set(branch_s) & set(branch_e))
    # create a list of supporting joints between two frames
    list_1 = [x for x in branch_s if x not in branch_e]
    list_1.reverse()
    list_2 = [y for y in branch_e if y not in branch_s]
    # case 2: root_joint is fixed; branch_s and branch_e are separate
    if shared_joints == []:
        sup_joints = list_1 + list_2
    else:
        # case 1: branch_s is part of branch_e
        if shared_joints == branch_s:
            sup_joints = [branch_s[-1]] + list_2
        else:
            if shared_joints == branch_e:
                raise ValueError("End frame should be before start frame.")
            # case 3: there are overlapping joints between two branches
            sup_joints = list_1 + [shared_joints[-1]] + list_2
    return sup_joints
```

## `get_joint_offset(model, joint_names)`

Get dictionary of joint offset parameters.

Maps joint names to their offset parameters, handling special cases for different joint types and multiple DOF joints.

Parameters:

| Name          | Type | Description                          | Default    |
| ------------- | ---- | ------------------------------------ | ---------- |
| `model`       |      | Pinocchio robot model                | *required* |
| `joint_names` |      | List of joint names from model.names | *required* |

Returns:

| Name   | Type | Description                                                                                                     |
| ------ | ---- | --------------------------------------------------------------------------------------------------------------- |
| `dict` |      | Mapping of joint offset parameter names to initial zero values. Keys have format: "{offset_type}\_{joint_name}" |

Example

> > > offsets = get_joint_offset(robot.model, robot.model.names[1:]) print(offsets["offsetRZ_joint1"]) 0.0

Source code in `src/figaroh/calibration/parameter.py`

```
def get_joint_offset(model, joint_names):
    """Get dictionary of joint offset parameters.

    Maps joint names to their offset parameters, handling special cases for
    different joint types and multiple DOF joints.

    Args:
        model: Pinocchio robot model
        joint_names: List of joint names from model.names

    Returns:
        dict: Mapping of joint offset parameter names to initial zero values.
            Keys have format: "{offset_type}_{joint_name}"

    Example:
        >>> offsets = get_joint_offset(robot.model, robot.model.names[1:])
        >>> print(offsets["offsetRZ_joint1"])
        0.0
    """
    joint_off = []
    joint_names = list(model.names[1:])
    joints = list(model.joints[1:])
    if len(joint_names) != len(joints):
        raise ValueError(
            "Number of joint names does not match number of joints; "
            "check the imported model."
        )
    for id, joint in enumerate(joints):
        name = joint_names[id]
        shortname = joint.shortname()
        # an unaligned joint about a coordinate axis (up to sign) is named
        # after that axis; calc_updated_fkm applies the offset with the axis
        # sign, so it is q + offset (#205). A tilted axis keeps its name and
        # is refused there if it is calibrated.
        if shortname.endswith("Unaligned"):
            try:
                shortname = "JointModel" + _determine_axis_motion(joint)
            except ValueError:
                pass
        for i in range(joint.nv):
            if i > 0:
                offset_param = (
                    shortname.replace("JointModel", "offset")
                    + "{}".format(i + 1)
                    + "_"
                    + name
                )
            else:
                offset_param = shortname.replace("JointModel", "offset") + "_" + name
            joint_off.append(offset_param)

    phi_jo = [0] * len(joint_off)  # default zero values
    joint_off = dict(zip(joint_off, phi_jo))
    return joint_off
```

## `get_fullparam_offset(joint_names)`

Get dictionary of geometric parameter variations.

Creates mapping of geometric offset parameters for each joint's position and orientation.

Parameters:

| Name          | Type | Description                          | Default    |
| ------------- | ---- | ------------------------------------ | ---------- |
| `joint_names` |      | List of joint names from robot model | *required* |

Returns:

| Name   | Type | Description                                                                                                                                                                                      |
| ------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `dict` |      | Mapping of geometric parameter names to initial zero values. Keys have format: "d\_{param}\_{joint_name}" where param is: - px, py, pz: Position offsets - phix, phiy, phiz: Orientation offsets |

Example

> > > geo_params = get_fullparam_offset(robot.model.names[1:]) print(geo_params["d_px_joint1"]) 0.0

Source code in `src/figaroh/calibration/parameter.py`

```
def get_fullparam_offset(joint_names):
    """Get dictionary of geometric parameter variations.

    Creates mapping of geometric offset parameters for each joint's
    position and orientation.

    Args:
        joint_names: List of joint names from robot model

    Returns:
        dict: Mapping of geometric parameter names to initial zero values.
            Keys have format: "d_{param}_{joint_name}" where param is:
            - px, py, pz: Position offsets
            - phix, phiy, phiz: Orientation offsets

    Example:
        >>> geo_params = get_fullparam_offset(robot.model.names[1:])
        >>> print(geo_params["d_px_joint1"])
        0.0
    """
    geo_params = []

    for i in range(len(joint_names)):
        for j in FULL_PARAMTPL:
            # geo_params.append(j + ("_%d" % i))
            geo_params.append(j + "_" + joint_names[i])

    phi_gp = [0] * len(geo_params)  # default zero values
    geo_params = dict(zip(geo_params, phi_gp))
    return geo_params
```

## `add_base_name(calib_config)`

Add base frame parameters to parameter list.

Updates calib_config["param_name"] with base frame parameters depending on calibration model type.

Parameters:

| Name           | Type | Description                                                                                                                     | Default    |
| -------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `calib_config` |      | Parameter dictionary containing: - calib_model: "full_params" or "joint_offset" - param_name: List of parameter names to update | *required* |

Side Effects

Modifies calib_config["param_name"] in place by:

- For full_params: Renames the base parameters the base frame replaces (`base_frame_absorbed_rows`, from `calculate_base_kinematics_regressor`) to the base frame parameters, and records them in `base_frame_row_names`. Without that key (a hand-built config), the first 6 structural base parameters (from `base_mapping_slice`, after any elastic `k_*` names) are renamed.
- For joint_offset: Prepends base parameters to list With one base frame per session (#295), the first session's names take these places at full_params and the others are appended: moving every base together is what replaces the first joint's placement.

Raises:

| Type         | Description                                                                                                               |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `ValueError` | At full_params, if the base frame does not replace exactly six base parameters (some of its directions are not observed). |

Source code in `src/figaroh/calibration/parameter.py`

```
def add_base_name(calib_config):
    """Add base frame parameters to parameter list.

    Updates calib_config["param_name"] with base frame parameters depending on
    calibration model type.

    Args:
        calib_config: Parameter dictionary containing:
            - calib_model: "full_params" or "joint_offset"
            - param_name: List of parameter names to update

    Side Effects:
        Modifies calib_config["param_name"] in place by:
        - For full_params: Renames the base parameters the base frame
          replaces (``base_frame_absorbed_rows``, from
          ``calculate_base_kinematics_regressor``) to the base frame
          parameters, and records them in ``base_frame_row_names``. Without
          that key (a hand-built config), the first 6 structural base
          parameters (from ``base_mapping_slice``, after any elastic
          ``k_*`` names) are renamed.
        - For joint_offset: Prepends base parameters to list
        With one base frame per session (#295), the first session's names
        take these places at full_params and the others are appended: moving
        every base together is what replaces the first joint's placement.

    Raises:
        ValueError: At full_params, if the base frame does not replace
            exactly six base parameters (some of its directions are not
            observed).
    """
    base_names = base_frame_names(calib_config)
    first, others = base_names[: len(BASE_TPL)], base_names[len(BASE_TPL) :]
    if calib_config["calib_model"] == "full_params":
        # the structural parameters start after any non-geometric names
        # (elastic k_*, #206); without them the slice starts at 0
        start, end = calib_config.get("base_mapping_slice", (0, 0))
        absorbed = calib_config.get("base_frame_absorbed_rows")
        if absorbed is None:
            calib_config["param_name"][start : start + len(BASE_TPL)] = first
            calib_config["param_name"].extend(others)
            return
        # renaming the first six by position dropped an independent
        # parameter when the selection grouped one of the first joint's
        # placement parameters with a later joint (#204)
        if len(absorbed) != len(BASE_TPL):
            raise ValueError(
                f"the base frame replaces {len(absorbed)} base parameters "
                f"({absorbed}), not {len(BASE_TPL)}: the measurements do not "
                "observe every base frame direction. Set known_baseframe."
            )
        names = calib_config["param_name"]
        for row, base_name in zip(absorbed, first):
            names[names.index(row, start, end)] = base_name
        names.extend(others)
        calib_config["base_frame_row_names"] = list(absorbed)
    elif calib_config["calib_model"] == "joint_offset":
        calib_config["param_name"] = base_names + calib_config["param_name"]
        # base_mapping_slice is positional: prepending shifts it
        if "base_mapping_slice" in calib_config:
            start, end = calib_config["base_mapping_slice"]
            calib_config["base_mapping_slice"] = (
                start + len(base_names),
                end + len(base_names),
            )
```

## `add_pee_name(calib_config)`

Add end-effector marker parameters to parameter list.

Adds parameters for each active measurement DOF of each marker.

Parameters:

| Name           | Type | Description                                                                                                                                                       | Default    |
| -------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `calib_config` |      | Parameter dictionary containing: - NbMarkers: Number of markers - measurability: List of booleans for active DOFs - param_name: List of parameter names to update | *required* |

Side Effects

Modifies calib_config["param_name"] in place by appending marker parameters in format: "{param_type}*{marker_num}", followed by "*" with one tool frame per session (#295)

Source code in `src/figaroh/calibration/parameter.py`

```
def add_pee_name(calib_config):
    """Add end-effector marker parameters to parameter list.

    Adds parameters for each active measurement DOF of each marker.

    Args:
        calib_config: Parameter dictionary containing:
            - NbMarkers: Number of markers
            - measurability: List of booleans for active DOFs
            - param_name: List of parameter names to update

    Side Effects:
        Modifies calib_config["param_name"] in place by appending marker
        parameters in format: "{param_type}_{marker_num}", followed by
        "_{session}" with one tool frame per session (#295)
    """
    calib_config["param_name"] = calib_config["param_name"] + [
        n
        for s in frame_labels(calib_config, "tool")
        for n in _tool_names(calib_config, s)
    ]
```

## `add_eemarker_frame(frame_name, p, rpy, model, data)`

Add a new frame attached to the end-effector.

Creates and adds a fixed frame to the robot model at the end-effector location, typically used for marker or tool frames.

Parameters:

| Name         | Type      | Description                                 | Default    |
| ------------ | --------- | ------------------------------------------- | ---------- |
| `frame_name` | `str`     | Name for the new frame                      | *required* |
| `p`          | `ndarray` | 3D position offset from parent frame        | *required* |
| `rpy`        | `ndarray` | Roll-pitch-yaw angles for frame orientation | *required* |
| `model`      | `Model`   | Robot model to add frame to                 | *required* |
| `data`       | `Data`    | Robot data structure                        | *required* |

Returns:

| Name  | Type | Description               |
| ----- | ---- | ------------------------- |
| `int` |      | ID of newly created frame |

Note

Currently hardcoded to attach to "arm_7_joint". This should be made configurable in future versions.

Source code in `src/figaroh/calibration/parameter.py`

```
def add_eemarker_frame(frame_name, p, rpy, model, data):
    """Add a new frame attached to the end-effector.

    Creates and adds a fixed frame to the robot model at the end-effector
    location, typically used for marker or tool frames.

    Args:
        frame_name (str): Name for the new frame
        p (ndarray): 3D position offset from parent frame
        rpy (ndarray): Roll-pitch-yaw angles for frame orientation
        model (pin.Model): Robot model to add frame to
        data (pin.Data): Robot data structure

    Returns:
        int: ID of newly created frame

    Note:
        Currently hardcoded to attach to "arm_7_joint". This should be made
        configurable in future versions.
    """
    p = np.array([0.1, 0.1, 0.1])
    R = pin.rpy.rpyToMatrix(rpy)
    frame_placement = pin.SE3(R, p)

    parent_jointId = model.getJointId("arm_7_joint")
    prev_frameId = model.getFrameId("arm_7_joint")
    ee_frame_id = model.addFrame(
        pin.Frame(
            frame_name,
            parent_jointId,
            prev_frameId,
            frame_placement,
            pin.FrameType(0),
            pin.Inertia.Zero(),
        ),
        False,
    )
    return ee_frame_id
```

## `read_config_data(model, path_to_file)`

Read joint configurations from CSV file.

Parameters:

| Name           | Type    | Description                                      | Default    |
| -------------- | ------- | ------------------------------------------------ | ---------- |
| `model`        | `Model` | Robot model containing joint information         | *required* |
| `path_to_file` | `str`   | Path to CSV file containing joint configurations | *required* |

Returns:

| Name      | Type | Description                                                        |
| --------- | ---- | ------------------------------------------------------------------ |
| `ndarray` |      | Matrix of shape (n_samples, n_joints-1) containing joint positions |

Source code in `src/figaroh/calibration/data_loader.py`

```
def read_config_data(model, path_to_file):
    """Read joint configurations from CSV file.

    Args:
        model (pin.Model): Robot model containing joint information
        path_to_file (str): Path to CSV file containing joint configurations

    Returns:
        ndarray: Matrix of shape (n_samples, n_joints-1) containing joint
            positions
    """
    df = pd.read_csv(path_to_file)
    q = np.zeros([len(df), model.njoints - 1])
    for i in range(len(df)):
        for j, name in enumerate(model.names[1:].tolist()):
            jointidx = get_idxq_from_jname(model, name)
            q[i, jointidx] = df[name][i]
    return q
```

## `load_data(path_to_file, model, calib_config, del_list=[])`

Load joint configuration and marker data from CSV file.

Reads marker positions/orientations and joint configurations from a CSV file. Handles data validation, bad sample removal, and conversion to numpy arrays.

Parameters:

| Name           | Type    | Description                                                                                                                                                                                                                                                 | Default    |
| -------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `path_to_file` | `str`   | Path to CSV file containing recorded data                                                                                                                                                                                                                   | *required* |
| `model`        | `Model` | Robot model containing joint information                                                                                                                                                                                                                    | *required* |
| `calib_config` | `dict`  | Parameter dictionary containing: - NbMarkers: Number of markers to load - measurability: List indicating which DOFs are measured - actJoint_idx: List of active joint indices - config_idx: Configuration vector indices - q0: Default configuration vector | *required* |
| `del_list`     | `list`  | Indices of bad samples to remove. Defaults to [].                                                                                                                                                                                                           | `[]`       |

Returns:

| Name    | Type | Description                                                                                                                                      |
| ------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `tuple` |      | PEEm_exp (ndarray): Flattened marker measurements of shape (n_active_dofs,) q_exp (ndarray): Joint configurations of shape (n_samples, n_joints) |

Note

CSV file must contain columns:

- For each marker i: [xi, yi, zi, phixi, phiyi, phizi]
- Joint names matching model.names for active joints

Raises:

| Type       | Description                              |
| ---------- | ---------------------------------------- |
| `KeyError` | If required columns are missing from CSV |

Side Effects

- Prints joint headers
- Updates calib_config["NbSample"] with number of valid samples

Source code in `src/figaroh/calibration/data_loader.py`

```
def load_data(path_to_file, model, calib_config, del_list=[]):
    """Load joint configuration and marker data from CSV file.

    Reads marker positions/orientations and joint configurations from a CSV
    file. Handles data validation, bad sample removal, and conversion to
    numpy arrays.

    Args:
        path_to_file (str): Path to CSV file containing recorded data
        model (pin.Model): Robot model containing joint information
        calib_config (dict): Parameter dictionary containing:
            - NbMarkers: Number of markers to load
            - measurability: List indicating which DOFs are measured
            - actJoint_idx: List of active joint indices
            - config_idx: Configuration vector indices
            - q0: Default configuration vector
        del_list (list, optional): Indices of bad samples to remove.
            Defaults to [].

    Returns:
        tuple:
            - PEEm_exp (ndarray): Flattened marker measurements of shape
                (n_active_dofs,)
            - q_exp (ndarray): Joint configurations of shape
                (n_samples, n_joints)

    Note:
        CSV file must contain columns:
        - For each marker i: [xi, yi, zi, phixi, phiyi, phizi]
        - Joint names matching model.names for active joints

    Raises:
        KeyError: If required columns are missing from CSV

    Side Effects:
        - Prints joint headers
        - Updates calib_config["NbSample"] with number of valid samples
    """
    # read_csv
    df = pd.read_csv(path_to_file)

    # create headers for marker position
    PEE_headers = []
    pee_tpl = ["x", "y", "z", "phix", "phiy", "phiz"]
    for i in range(calib_config["NbMarkers"]):
        for j, state in enumerate(calib_config["measurability"]):
            if state:
                PEE_headers.extend(["{}{}".format(pee_tpl[j], i + 1)])

    # create headers for joint configurations
    joint_headers = [model.names[i] for i in calib_config["actJoint_idx"]]

    # check if all created headers present in csv file
    csv_headers = list(df.columns)
    for header in PEE_headers + joint_headers:
        if header not in csv_headers:
            logger.warning("%s does not exist in the file.", header)
            break

    # Extract marker position/location
    pose_ee = df[PEE_headers].to_numpy()

    # Extract joint configurations
    q_act = df[joint_headers].to_numpy()

    # remove bad data
    if del_list:
        pose_ee = np.delete(pose_ee, del_list, axis=0)
        q_act = np.delete(q_act, del_list, axis=0)

    # a missing (occluded) point would make every residual NaN: name the rows
    bad = ~np.isfinite(pose_ee).all(axis=1)
    if bad.any():
        rows = np.delete(np.arange(len(df)), del_list or [])[bad]
        raise ValueError(
            f"{path_to_file}: non-finite marker measurements in CSV rows "
            f"{rows.tolist()} (e.g. an occluded point); exclude them with "
            "del_list or clean the file"
        )

    # update number of data points
    calib_config["NbSample"] = q_act.shape[0]

    PEEm_exp = pose_ee.T
    PEEm_exp = PEEm_exp.flatten("C")

    q_exp = np.empty((calib_config["NbSample"], calib_config["q0"].shape[0]))
    for i in range(calib_config["NbSample"]):
        # a copy: q0 is robot.q0, which must not end up as the last sample (#125)
        config = calib_config["q0"].copy()
        config[calib_config["config_idx"]] = q_act[i, :]
        q_exp[i, :] = config

    return PEEm_exp, q_exp
```

## `get_idxq_from_jname(model, joint_name)`

Get index of joint in configuration vector.

Parameters:

| Name         | Type    | Description                     | Default    |
| ------------ | ------- | ------------------------------- | ---------- |
| `model`      | `Model` | Robot model                     | *required* |
| `joint_name` | `str`   | Name of joint to find index for | *required* |

Returns:

| Name  | Type | Description                              |
| ----- | ---- | ---------------------------------------- |
| `int` |      | Index of joint in configuration vector q |

Raises:

| Type         | Description                           |
| ------------ | ------------------------------------- |
| `ValueError` | If joint name does not exist in model |

Source code in `src/figaroh/calibration/data_loader.py`

```
def get_idxq_from_jname(model, joint_name):
    """Get index of joint in configuration vector.

    Args:
        model (pin.Model): Robot model
        joint_name (str): Name of joint to find index for

    Returns:
        int: Index of joint in configuration vector q

    Raises:
        ValueError: If joint name does not exist in model
    """
    if joint_name not in model.names:
        raise ValueError(f"Given joint name does not exist: {joint_name!r}")
    jointId = model.getJointId(joint_name)
    joint_idx = model.joints[jointId].idx_q
    return joint_idx
```

## `cartesian_to_SE3(X)`

Convert cartesian coordinates to SE3 transformation.

Parameters:

| Name | Type      | Description                                  | Default    |
| ---- | --------- | -------------------------------------------- | ---------- |
| `X`  | `ndarray` | (6,) array with [x,y,z,rx,ry,rz] coordinates | *required* |

Returns:

| Type | Description                                                                                          |
| ---- | ---------------------------------------------------------------------------------------------------- |
|      | pin.SE3: SE3 transformation with: - translation from X[0:3] - rotation matrix from RPY angles X[3:6] |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def cartesian_to_SE3(X):
    """Convert cartesian coordinates to SE3 transformation.

    Args:
        X (ndarray): (6,) array with [x,y,z,rx,ry,rz] coordinates

    Returns:
        pin.SE3: SE3 transformation with:
            - translation from X[0:3]
            - rotation matrix from RPY angles X[3:6]
    """
    X = np.array(X)
    X = X.flatten("C")
    translation = X[0:3]
    rot_matrix = pin.rpy.rpyToMatrix(X[3:6])
    placement = pin.SE3(rot_matrix, translation)
    return placement
```

## `xyzquat_to_SE3(xyzquat)`

Convert XYZ position and quaternion orientation to SE3 transformation.

Takes a 7D vector containing XYZ position and WXYZ quaternion and creates an SE3 transformation matrix.

Parameters:

| Name      | Type      | Description                                                                                                     | Default    |
| --------- | --------- | --------------------------------------------------------------------------------------------------------------- | ---------- |
| `xyzquat` | `ndarray` | (7,) array containing: - xyzquat\[0:3\]: XYZ position coordinates - xyzquat\[3:7\]: WXYZ quaternion orientation | *required* |

Returns:

| Type | Description                                                                                                           |
| ---- | --------------------------------------------------------------------------------------------------------------------- |
|      | pin.SE3: Rigid body transformation with: - Translation from XYZ position - Rotation matrix from normalized quaternion |

Example

> > > pos_quat = np.array([0.1, 0.2, 0.3, 1.0, 0, 0, 0]) transform = xyzquat_to_SE3(pos_quat)

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def xyzquat_to_SE3(xyzquat):
    """Convert XYZ position and quaternion orientation to SE3 transformation.

    Takes a 7D vector containing XYZ position and WXYZ quaternion and creates
    an SE3 transformation matrix.

    Args:
        xyzquat (ndarray): (7,) array containing:
            - xyzquat[0:3]: XYZ position coordinates
            - xyzquat[3:7]: WXYZ quaternion orientation

    Returns:
        pin.SE3: Rigid body transformation with:
            - Translation from XYZ position
            - Rotation matrix from normalized quaternion

    Example:
        >>> pos_quat = np.array([0.1, 0.2, 0.3, 1.0, 0, 0, 0])
        >>> transform = xyzquat_to_SE3(pos_quat)
    """
    xyzquat = np.array(xyzquat)
    xyzquat = xyzquat.flatten("C")
    translation = xyzquat[0:3]
    rot_matrix = pin.Quaternion(xyzquat[3:7]).normalize().toRotationMatrix()
    placement = pin.SE3(rot_matrix, translation)
    return placement
```

## `get_rel_transform(model, data, start_frame, end_frame)`

Get relative transformation between two frames.

Calculates the transform from start_frame to end_frame in the kinematic chain. Assumes forward kinematics has been updated.

Parameters:

| Name          | Type    | Description         | Default    |
| ------------- | ------- | ------------------- | ---------- |
| `model`       | `Model` | Robot model         | *required* |
| `data`        | `Data`  | Robot data          | *required* |
| `start_frame` | `str`   | Starting frame name | *required* |
| `end_frame`   | `str`   | Target frame name   | *required* |

Returns:

| Type | Description                                                     |
| ---- | --------------------------------------------------------------- |
|      | pin.SE3: Relative transformation sMt from start to target frame |

Raises:

| Type         | Description                         |
| ------------ | ----------------------------------- |
| `ValueError` | If frame names don't exist in model |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def get_rel_transform(model, data, start_frame, end_frame):
    """Get relative transformation between two frames.

    Calculates the transform from start_frame to end_frame in the kinematic chain.
    Assumes forward kinematics has been updated.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name

    Returns:
        pin.SE3: Relative transformation sMt from start to target frame

    Raises:
        ValueError: If frame names don't exist in model
    """
    frames = [f.name for f in model.frames]
    for frame in (start_frame, end_frame):
        if frame not in frames:
            raise ValueError("{} does not exist.".format(frame))
    start_frameId = model.getFrameId(start_frame)
    oMsf = data.oMf[start_frameId]
    end_frameId = model.getFrameId(end_frame)
    oMef = data.oMf[end_frameId]
    sMef = oMsf.actInv(oMef)
    return sMef
```

## `get_rel_kinreg(model, data, start_frame, end_frame, q, backend=None)`

Calculate relative kinematic regressor between frames.

Computes frame Jacobian-based regressor matrix mapping small joint displacements to spatial velocities.

Parameters:

| Name          | Type              | Description                                                                                                      | Default    |
| ------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------- | ---------- |
| `model`       | `Model`           | Robot model                                                                                                      | *required* |
| `data`        | `Data`            | Robot data                                                                                                       | *required* |
| `start_frame` | `str`             | Starting frame name                                                                                              | *required* |
| `end_frame`   | `str`             | Target frame name                                                                                                | *required* |
| `q`           | `ndarray`         | Joint configuration vector                                                                                       | *required* |
| `backend`     | `DynamicsBackend` | Accepted for a uniform signature and without effect: the regressor is built from the placements of model (#313). | `None`     |

Returns:

| Name      | Type | Description                           |
| --------- | ---- | ------------------------------------- |
| `ndarray` |      | (6, 6n) regressor matrix for n joints |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def get_rel_kinreg(model, data, start_frame, end_frame, q, backend=None):
    """Calculate relative kinematic regressor between frames.

    Computes frame Jacobian-based regressor matrix mapping small joint displacements
    to spatial velocities.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name
        q (ndarray): Joint configuration vector
        backend (DynamicsBackend, optional): Accepted for a uniform signature
            and without effect: the regressor is built from the placements
            of ``model`` (#313).

    Returns:
        ndarray: (6, 6n) regressor matrix for n joints
    """
    sup_joints = get_sup_joints(model, start_frame, end_frame)
    pin.framesForwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    kinreg = np.zeros((6, 6 * (model.njoints - 1)))
    frame = model.frames[model.getFrameId(end_frame)]
    oMf = data.oMi[frame.parentJoint] * frame.placement
    for p in sup_joints:
        oMp = data.oMi[model.parents[p]] * model.jointPlacements[p]
        fMp = oMf.actInv(oMp)
        fXp = fMp.toActionMatrix()
        kinreg[:, 6 * (p - 1) : 6 * p] = fXp
    return kinreg
```

## `get_rel_jac(model, data, start_frame, end_frame, q, backend=None)`

Calculate relative Jacobian matrix between two frames.

Computes the difference between Jacobians of end_frame and start_frame, giving the differential mapping from joint velocities to relative spatial velocity.

Parameters:

| Name          | Type              | Description                                                    | Default    |
| ------------- | ----------------- | -------------------------------------------------------------- | ---------- |
| `model`       | `Model`           | Robot model                                                    | *required* |
| `data`        | `Data`            | Robot data                                                     | *required* |
| `start_frame` | `str`             | Starting frame name                                            | *required* |
| `end_frame`   | `str`             | Target frame name                                              | *required* |
| `q`           | `ndarray`         | Joint configuration vector                                     | *required* |
| `backend`     | `DynamicsBackend` | If provided, computes the Jacobians; it must know both frames. | `None`     |

Returns:

| Name      | Type | Description                                                                                                                                                 |
| --------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ndarray` |      | (6, n) relative Jacobian matrix where: - Rows represent [dx,dy,dz,wx,wy,wz] spatial velocities - Columns represent joint velocities - n is number of joints |

Note

Updates forward kinematics before computing Jacobians

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def get_rel_jac(model, data, start_frame, end_frame, q, backend=None):
    """Calculate relative Jacobian matrix between two frames.

    Computes the difference between Jacobians of end_frame and start_frame,
    giving the differential mapping from joint velocities to relative spatial velocity.

    Args:
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        start_frame (str): Starting frame name
        end_frame (str): Target frame name
        q (ndarray): Joint configuration vector
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobians; it must know both frames.

    Returns:
        ndarray: (6, n) relative Jacobian matrix where:
            - Rows represent [dx,dy,dz,wx,wy,wz] spatial velocities
            - Columns represent joint velocities
            - n is number of joints

    Note:
        Updates forward kinematics before computing Jacobians
    """
    if backend is not None:
        # compute_jacobian updates FK internally
        J_start = backend.compute_jacobian(q, start_frame)
        J_end = backend.compute_jacobian(q, end_frame)
    else:
        start_frameId = model.getFrameId(start_frame)
        end_frameId = model.getFrameId(end_frame)

        # update frameForwardKinematics and updateFramePlacements
        pin.framesForwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)

        # relative Jacobian
        J_start = pin.computeFrameJacobian(model, data, q, start_frameId, pin.LOCAL)
        J_end = pin.computeFrameJacobian(model, data, q, end_frameId, pin.LOCAL)
    J_rel = J_end - J_start
    return J_rel
```

## `initialize_variables(calib_config, mode=0, seed=0, rng=None)`

Initialize variables for Levenberg-Marquardt optimization.

Creates initial parameter vector either as zeros or random values within bounds.

Parameters:

| Name           | Type       | Description                                                                                                                     | Default    |
| -------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `calib_config` | `dict`     | Parameter dictionary containing: - param_name: List of parameter names to initialize                                            | *required* |
| `mode`         | `int`      | Initialization mode: - 0: Zero initialization - 1: Random uniform initialization. Defaults to 0.                                | `0`        |
| `seed`         | `float`    | Half-width of the range [-seed, seed] for random init (not a random seed). Defaults to 0.                                       | `0`        |
| `rng`          | `optional` | Random source for mode=1: None (NumPy's global state, as before), a seed or an np.random.Generator; see :mod:figaroh.tools.rng. | `None`     |

Returns:

| Name    | Type | Description                                                              |
| ------- | ---- | ------------------------------------------------------------------------ |
| `tuple` |      | var (ndarray): Initial parameter vector nvar (int): Number of parameters |

Example

> > > var, n = initialize_variables(params, mode=1, seed=0.1) print(var.shape) (42,)

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def initialize_variables(calib_config, mode=0, seed=0, rng=None):
    """Initialize variables for Levenberg-Marquardt optimization.

    Creates initial parameter vector either as zeros or random values within bounds.

    Args:
        calib_config (dict): Parameter dictionary containing:
            - param_name: List of parameter names to initialize
        mode (int, optional): Initialization mode:
            - 0: Zero initialization
            - 1: Random uniform initialization. Defaults to 0.
        seed (float, optional): Half-width of the range [-seed, seed] for
            random init (not a random seed). Defaults to 0.
        rng (optional): Random source for ``mode=1``: ``None`` (NumPy's
            global state, as before), a seed or an ``np.random.Generator``;
            see :mod:`figaroh.tools.rng`.

    Returns:
        tuple:
            - var (ndarray): Initial parameter vector
            - nvar (int): Number of parameters

    Example:
        >>> var, n = initialize_variables(params, mode=1, seed=0.1)
        >>> print(var.shape)
        (42,)
    """
    # initialize all variables at zeros
    nvar = len(calib_config["param_name"])
    if mode == 0:
        var = np.zeros(nvar)
    elif mode == 1:
        var = resolve_rng(rng).uniform(-seed, seed, nvar)
    return var, nvar
```

## `calc_updated_fkm(model, data, var, q, calib_config, verbose=0, backend=None)`

Update forward kinematics with world frame transformations.

Single, unified FK-update function for calibration: composes the full chain of transformations::

```
wMf = wMo * oMee * eeMf
```

where

- `wMo`: world (measurement) frame to the kinematic chain's start frame. Estimated directly when `BASE_TPL` params are present in `param_name` (unknown base frame, e.g. `known_baseframe=False`), estimated via a known camera/ref-frame anchor when `calib_config["base_to_ref_frame"]`/`"ref_frame"` are set (e.g. eye-hand calibration), or identity otherwise. The anchor chain from `start_frame` to `base_to_ref_frame` is evaluated at each sample, so it may move (e.g. a head camera).
- `oMee`: start frame to end frame, through the updated kinematic chain (`full_params`/`joint_offset` geometric error parameters), optionally including joint elasticity when `calib_config["non_geom"]` is set — a per-joint compliance parameter (`ELAS_TPL`) that adds a gravity-torque-proportional deflection about that joint's own motion axis, then reverts it, on every sample.
- `eeMf`: end frame to the measured marker frame (`EE_TPL` params), or identity if not estimated. With several markers (`NbMarkers` > 1, e.g. the points of one rigid body), each marker `k` has its own `eeMf_k` (`pEEx_k` ... `phiEEz_k`) on the same tool frame, and its rows follow marker `k - 1`'s (figaroh-plus#119).

With `calib_config["sessions"]` (#295), `wMo` and/or `eeMf` are those of the sample's session, whose parameters are named `base_px_<session>` ... and `pEEx_<marker>_<session>` ...

Parameters:

| Name           | Type              | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Default    |
| -------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| `model`        | `Model`           | Robot model to update                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | *required* |
| `data`         | `Data`            | Robot data                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | *required* |
| `var`          | `ndarray`         | Parameter vector matching calib_config["param_name"]                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | *required* |
| `q`            | `ndarray`         | Joint configurations matrix (n_samples, n_joints)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | *required* |
| `calib_config` | `dict`            | Calibration parameters containing: - calib_model: "full_params" or "joint_offset" - start_frame, end_frame: Frame names - base_to_ref_frame, ref_frame: Optional camera-style known chain anchor (eye-hand calibration); None to disable - non_geom: Whether to apply joint elasticity - actJoint_idx: Active joint indices - measurability: Active DOFs - NbMarkers: Number of markers on the tool frame - payloads, sample_payload: Optional payload table and the label of each sample; their gravity torque is added to the robot's (joint elasticity only, #294) - sessions, session_labels, sample_session: Optional frames per session, the sessions with parameters, and the session of each sample (#295) | *required* |
| `verbose`      | `int`             | Print update info. Defaults to 0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `0`        |
| `backend`      | `DynamicsBackend` | Accepted for a uniform signature and without effect: the calibration parameters are applied to model, which a backend does not see, so poses and gravity torques are computed from model (#313).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | `None`     |

Returns:

| Name      | Type | Description                                                 |
| --------- | ---- | ----------------------------------------------------------- |
| `ndarray` |      | Flattened marker measurements in world frame, ordered       |
|           |      | marker, then measured component, then sample (as load_data) |

Notes

- Requires base or end-effector parameters in param_name to estimate wMo / eeMf; otherwise they default to identity.
- Validates all parameters in param_name are consumed exactly once.

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def calc_updated_fkm(model, data, var, q, calib_config, verbose=0, backend=None):
    """Update forward kinematics with world frame transformations.

    Single, unified FK-update function for calibration: composes the full
    chain of transformations::

        wMf = wMo * oMee * eeMf

    where:
        - ``wMo``: world (measurement) frame to the kinematic chain's start
          frame. Estimated directly when ``BASE_TPL`` params are present in
          ``param_name`` (unknown base frame, e.g. ``known_baseframe=False``),
          estimated via a known camera/ref-frame anchor when
          ``calib_config["base_to_ref_frame"]``/``"ref_frame"`` are set (e.g.
          eye-hand calibration), or identity otherwise. The anchor chain
          from ``start_frame`` to ``base_to_ref_frame`` is evaluated at each
          sample, so it may move (e.g. a head camera).
        - ``oMee``: start frame to end frame, through the updated kinematic
          chain (``full_params``/``joint_offset`` geometric error
          parameters), optionally including joint elasticity when
          ``calib_config["non_geom"]`` is set — a per-joint compliance
          parameter (``ELAS_TPL``) that adds a gravity-torque-proportional
          deflection about that joint's own motion axis, then reverts it,
          on every sample.
        - ``eeMf``: end frame to the measured marker frame (``EE_TPL``
          params), or identity if not estimated. With several markers
          (``NbMarkers`` > 1, e.g. the points of one rigid body), each
          marker ``k`` has its own ``eeMf_k`` (``pEEx_k`` ... ``phiEEz_k``)
          on the same tool frame, and its rows follow marker ``k - 1``'s
          (figaroh-plus#119).

    With ``calib_config["sessions"]`` (#295), ``wMo`` and/or ``eeMf`` are
    those of the sample's session, whose parameters are named
    ``base_px_<session>`` ... and ``pEEx_<marker>_<session>`` ...

    Args:
        model (pin.Model): Robot model to update
        data (pin.Data): Robot data
        var (ndarray): Parameter vector matching calib_config["param_name"]
        q (ndarray): Joint configurations matrix (n_samples, n_joints)
        calib_config (dict): Calibration parameters containing:
            - calib_model: "full_params" or "joint_offset"
            - start_frame, end_frame: Frame names
            - base_to_ref_frame, ref_frame: Optional camera-style known
              chain anchor (eye-hand calibration); None to disable
            - non_geom: Whether to apply joint elasticity
            - actJoint_idx: Active joint indices
            - measurability: Active DOFs
            - NbMarkers: Number of markers on the tool frame
            - payloads, sample_payload: Optional payload table and the label
              of each sample; their gravity torque is added to the robot's
              (joint elasticity only, #294)
            - sessions, session_labels, sample_session: Optional frames per
              session, the sessions with parameters, and the session of each
              sample (#295)
        verbose (int, optional): Print update info. Defaults to 0.
        backend (DynamicsBackend, optional): Accepted for a uniform signature
            and without effect: the calibration parameters are applied to
            ``model``, which a backend does not see, so poses and gravity
            torques are computed from ``model`` (#313).

    Returns:
        ndarray: Flattened marker measurements in world frame, ordered
        marker, then measured component, then sample (as ``load_data``)

    Notes:
        - Requires base or end-effector parameters in param_name to
          estimate wMo / eeMf; otherwise they default to identity.
        - Validates all parameters in param_name are consumed exactly once.
    """
    require_open_chain(calib_config, "calc_updated_fkm()")

    # name reference of calibration parameters
    if calib_config["calib_model"] == "full_params":
        axis_tpl = FULL_PARAMTPL

    elif calib_config["calib_model"] == "joint_offset":
        axis_tpl = JOINT_OFFSETTPL

    # order of joint in variables are arranged as in calib_config['actJoint_idx']
    if len(var) != len(calib_config["param_name"]):
        raise ValueError(
            "Length of variables != length of params "
            f"({len(var)} != {len(calib_config['param_name'])})"
        )
    param_dict = dict(zip(calib_config["param_name"], var))
    # payload of each sample (#294); checked before the model is modified
    payloads = posture_payload_entries(calib_config)
    # session of each sample (#295); None when the frames are shared
    sessions = posture_sessions(calib_config, calib_config["NbSample"])

    # store parameter updated to the model
    updated_params = []

    def frame_from(names):
        """SE3 of six parameters matched by exact name, absent ones being 0."""
        found = [n for n in names if n in param_dict]
        updated_params.extend(found)
        if verbose == 1 and found:
            logger.debug("Updating frame with {}".format(found))
        if not found:
            # known frame, or nominal FK without parameters (#129)
            return pin.SE3.Identity()
        return cartesian_to_SE3([param_dict.get(n, 0.0) for n in names])

    # kinematic chain
    start_f = calib_config["start_frame"]
    end_f = calib_config["end_frame"]

    # 1/ calc transformation from the world frame to start frame: wMo,
    # one per session or a single one under the label None
    base_frames = {
        s: frame_from([session_name(n, s) for n in BASE_TPL])
        for s in frame_labels(calib_config, "base")
    }
    base_per_session = None not in base_frames
    base_to_ref_frame = calib_config.get("base_to_ref_frame")
    if base_to_ref_frame is not None:
        # known chain anchor + unknown camera/ref pose (e.g. eye-hand calib);
        # wMo = b_to_cam * cam_to_ref is formed per sample below, since the
        # chain to the camera can move between samples (head camera, #217)
        start_f = calib_config["ref_frame"]
        cams_to_ref = {
            s: ref_to_cam.actInv(pin.SE3.Identity())
            for s, ref_to_cam in base_frames.items()
        }

    # 2/ calculate transformation from the end frame to each marker frame,
    # if not known: eeMf (one per marker, identity when not estimated)
    n_markers = calib_config["NbMarkers"]
    tool_frames = {
        s: [
            frame_from([session_name(f"{e}_{k + 1}", s) for e in EE_TPL])
            for k in range(n_markers)
        ]
        for s in frame_labels(calib_config, "tool")
    }
    tool_per_session = None not in tool_frames

    # 3/ calculate transformation from start frame to end frame of kinematic chain using updated model: oMee

    # placements are restored from this copy once the samples are evaluated
    saved_placements = {
        j_id: model.jointPlacements[j_id].copy()
        for j_id in calib_config["actJoint_idx"]
    }

    # update model.jointPlacements with kinematic error parameter
    for j_id in calib_config["actJoint_idx"]:
        xyz_rpy = np.zeros(6)
        j_name = model.names[j_id]

        # update xyz_rpy with kinematic errors based on identifiable axis;
        # names are "<template>_<joint>", matched exactly (a substring match
        # gives joint_1 the parameters of joint_10, #206)
        for axis_id, axis in enumerate(axis_tpl):
            key = f"{axis}_{j_name}"
            if key in param_dict:
                if verbose == 1:
                    logger.debug(
                        "Updating [{}] joint placement at axis {} with [{}]".format(
                            j_name, axis, key
                        )
                    )
                value = param_dict[key]
                if calib_config["calib_model"] == "joint_offset":
                    # an unaligned joint about -z moves by -q about z (#205)
                    value *= _axis_sign(model, j_id, axis_id)
                xyz_rpy[axis_id] += value
                updated_params.append(key)
        # get_joint_offset keeps the shortname of an unaligned joint whose
        # axis is tilted: no frame axis to offset it about
        shortname = model.joints[j_id].shortname()
        if (
            calib_config["calib_model"] == "joint_offset"
            and shortname.endswith("Unaligned")
            and f"{shortname.replace('JointModel', 'offset')}_{j_name}" in param_dict
        ):
            raise ValueError(
                f"joint_offset: {j_name} is a {shortname} whose axis is not "
                "a coordinate axis; its offset is not supported (#205)"
            )

        # update joint placement: full_params perturb the placement in the
        # parent frame; joint offsets act about the joint's own axes (q + offset)
        if calib_config["calib_model"] == "joint_offset":
            model = apply_joint_offset(model, j_id, xyz_rpy)
        else:
            model = update_joint_placement(model, j_id, xyz_rpy)

    # joint elasticity: one compliance parameter per active joint (ELAS_TPL,
    # see _build_elastic_param_names), matched once here since the mapping
    # joint -> param is static; the deflection itself is gravity-torque
    # dependent and recomputed per sample below.
    # Names are matched exactly: a substring match would give joint_1 the
    # gain of joint_10 (#206).
    elastic_map = {}
    if calib_config.get("non_geom"):
        for j_id in calib_config["actJoint_idx"]:
            j_name = model.names[j_id]
            for elas_id, elas in enumerate(ELAS_TPL):
                key = f"{elas}_{j_name}"
                if key in param_dict:
                    if verbose == 1:
                        logger.debug(
                            "Joint [{}] elastic gain [{}] on axis {}".format(
                                j_name, key, elas
                            )
                        )
                    elastic_map[j_id] = (key, elas_id, _axis_sign(model, j_id, elas_id))
                    updated_params.append(key)

    # check if all parameters are updated to the model
    if len(updated_params) != len(param_dict):
        raise RuntimeError(
            "Not all parameters are updated {} and {}".format(
                updated_params, list(param_dict.keys())
            )
        )

    # pose vector of the markers: rows are marker-major, then component
    n_dofs = calib_config["calibration_index"]
    PEE = np.zeros((n_markers * n_dofs, calib_config["NbSample"]))

    q_ = np.copy(q)
    for i in range(calib_config["NbSample"]):

        pin.framesForwardKinematics(model, data, q_[i, :])
        pin.updateFramePlacements(model, data)

        if elastic_map:
            tau = pin.computeGeneralizedGravity(model, data, q_[i, :])
            if payloads:
                tau = tau + payload_gravity_torque(model, data, q_[i, :], payloads[i])

            geometric_placements = {
                j_id: model.jointPlacements[j_id].copy() for j_id in elastic_map
            }
            for j_id, (key, elas_id, sign) in elastic_map.items():
                xyz_rpy = np.zeros(6)
                # the joint's velocity index, not j_id - 1: they differ after
                # a free-flyer or any multi-DOF joint (#206). The deflection
                # k * tau is along the joint axis, i.e. q -> q + k * tau, so
                # k is the physical compliance; sign maps it to the joint
                # frame axis apply_joint_offset acts on.
                tau_j = tau[model.joints[j_id].idx_v]
                xyz_rpy[elas_id] = sign * param_dict[key] * tau_j
                model = apply_joint_offset(model, j_id, xyz_rpy)

            # jointPlacements changed: data.oMf is stale until FK is redone
            pin.framesForwardKinematics(model, data, q_[i, :])
            pin.updateFramePlacements(model, data)

            oMee = get_rel_transform(model, data, start_f, end_f)

            # revert model back to origin from the added joint elastic error
            for j_id, placement in geometric_placements.items():
                model.jointPlacements[j_id] = placement
        else:
            oMee = get_rel_transform(model, data, start_f, end_f)

        # camera anchor from this sample's kinematics, the same data.oMf
        # as oMee (#217)
        base_session = sessions[i] if base_per_session else None
        if base_to_ref_frame is not None:
            b_to_cam = get_rel_transform(
                model, data, calib_config["start_frame"], base_to_ref_frame
            )
            wMo = b_to_cam * cams_to_ref[base_session]
        else:
            wMo = base_frames[base_session]

        # calculate transformation from world frame to each marker frame
        wMee = wMo * oMee
        eeMf = tool_frames[sessions[i] if tool_per_session else None]
        for k, eeMf_k in enumerate(eeMf):
            wMf = wMee * eeMf_k
            trans = wMf.translation.tolist()
            orient = pin.rpy.matrixToRpy(wMf.rotation).tolist()
            loc = trans + orient
            measure = [
                loc[mea_id]
                for mea_id, mea in enumerate(calib_config["measurability"])
                if mea
            ]
            PEE[k * n_dofs : (k + 1) * n_dofs, i] = np.array(measure)

    # final result of updated fkm
    PEE = PEE.flatten("C")

    # revert model back to original
    for j_id, placement in saved_placements.items():
        model.jointPlacements[j_id] = placement

    return PEE
```

## `update_joint_placement(model, joint_idx, xyz_rpy)`

Apply a `full_params` placement error in the joint frame.

`M <- M * SE3(exp3(xyz_rpy[3:6]), xyz_rpy[0:3])`: the translation is expressed in the joint frame and the rotation is a rotation vector. This is the convention of Pinocchio's kinematic regressor (`computeFrameKinematicRegressor(..., LOCAL)`), from which the base parameters and the base-mapping matrix are derived, so the fitted model has exactly the dependencies that selection assumed (figaroh-plus#110). Earlier versions added the translation in the parent frame and the rotation to the placement's RPY angles, which disagrees with the regressor wherever the nominal placement is rotated.

Parameters:

| Name        | Type      | Description                                                                                     | Default    |
| ----------- | --------- | ----------------------------------------------------------------------------------------------- | ---------- |
| `model`     | `Model`   | Robot model to modify                                                                           | *required* |
| `joint_idx` | `int`     | Index of joint to update                                                                        | *required* |
| `xyz_rpy`   | `ndarray` | (6,) d_px, d_py, d_pz (m) and d_phix, d_phiy, d_phiz (rad, rotation vector), in the joint frame | *required* |

Returns:

| Type | Description                    |
| ---- | ------------------------------ |
|      | pin.Model: Updated robot model |

Side Effects

Modifies model.jointPlacements[joint_idx] in place

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def update_joint_placement(model, joint_idx, xyz_rpy):
    """Apply a ``full_params`` placement error in the joint frame.

    ``M <- M * SE3(exp3(xyz_rpy[3:6]), xyz_rpy[0:3])``: the translation is
    expressed in the joint frame and the rotation is a rotation vector. This
    is the convention of Pinocchio's kinematic regressor
    (``computeFrameKinematicRegressor(..., LOCAL)``), from which the base
    parameters and the base-mapping matrix are derived, so the fitted model
    has exactly the dependencies that selection assumed (figaroh-plus#110).
    Earlier versions added the translation in the parent frame and the
    rotation to the placement's RPY angles, which disagrees with the
    regressor wherever the nominal placement is rotated.

    Args:
        model (pin.Model): Robot model to modify
        joint_idx (int): Index of joint to update
        xyz_rpy (ndarray): (6,) ``d_px, d_py, d_pz`` (m) and ``d_phix,
            d_phiy, d_phiz`` (rad, rotation vector), in the joint frame

    Returns:
        pin.Model: Updated robot model

    Side Effects:
        Modifies model.jointPlacements[joint_idx] in place
    """
    xyz_rpy = np.asarray(xyz_rpy, dtype=float)
    delta = pin.SE3(pin.exp3(xyz_rpy[3:6]), xyz_rpy[0:3])
    model.jointPlacements[joint_idx] = model.jointPlacements[joint_idx] * delta
    return model
```

## `apply_joint_offset(model, joint_idx, offset)`

Offset a joint about its own axes (joint-angle / joint-position offset).

Composes the offset on the child side of the joint placement, `M <- M * SE3(R(offset[3:6]), offset[0:3])`, so that it is expressed in the joint frame. For a revolute joint about z, `offset[5] = d` is then exactly the configuration `q + d`; for a prismatic joint along x, `offset[0] = d` is `q + d`. This is the meaning of the `offset{PX,PY,PZ,RX,RY,RZ}_<joint>` parameters (`JOINT_OFFSETTPL`, axis taken from the joint's `shortname()`) and of the elastic deflections (`ELAS_TPL`).

:func:`update_joint_placement` composes on the same side for the `full_params` (`d_p*`, `d_phi*`) placement errors, with all three rotation components as one rotation vector.

Parameters:

| Name        | Type      | Description                                                                                      | Default    |
| ----------- | --------- | ------------------------------------------------------------------------------------------------ | ---------- |
| `model`     | `Model`   | Robot model to modify                                                                            | *required* |
| `joint_idx` | `int`     | Index of joint to update                                                                         | *required* |
| `offset`    | `ndarray` | (6,) translation (x, y, z) and rotation (roll, pitch, yaw) offsets, expressed in the joint frame | *required* |

Returns:

| Type | Description                    |
| ---- | ------------------------------ |
|      | pin.Model: Updated robot model |

Side Effects

Modifies model.jointPlacements[joint_idx] in place

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def apply_joint_offset(model, joint_idx, offset):
    """Offset a joint about its own axes (joint-angle / joint-position offset).

    Composes the offset on the child side of the joint placement,
    ``M <- M * SE3(R(offset[3:6]), offset[0:3])``, so that it is expressed in
    the joint frame. For a revolute joint about z, ``offset[5] = d`` is then
    exactly the configuration ``q + d``; for a prismatic joint along x,
    ``offset[0] = d`` is ``q + d``. This is the meaning of the
    ``offset{PX,PY,PZ,RX,RY,RZ}_<joint>`` parameters (``JOINT_OFFSETTPL``,
    axis taken from the joint's ``shortname()``) and of the elastic
    deflections (``ELAS_TPL``).

    :func:`update_joint_placement` composes on the same side for the
    ``full_params`` (``d_p*``, ``d_phi*``) placement errors, with all three
    rotation components as one rotation vector.

    Args:
        model (pin.Model): Robot model to modify
        joint_idx (int): Index of joint to update
        offset (ndarray): (6,) translation (x, y, z) and rotation (roll,
            pitch, yaw) offsets, expressed in the joint frame

    Returns:
        pin.Model: Updated robot model

    Side Effects:
        Modifies model.jointPlacements[joint_idx] in place
    """
    offset = np.asarray(offset, dtype=float)
    delta = pin.SE3(pin.rpy.rpyToMatrix(offset[3:6]), offset[0:3])
    model.jointPlacements[joint_idx] = model.jointPlacements[joint_idx] * delta
    return model
```

## `calculate_kinematics_model(q_i, model, data, calib_config, backend=None)`

Calculate Jacobian and kinematic regressor for single configuration.

Computes frame Jacobian and kinematic regressor matrices for tool frame at given joint configuration.

Parameters:

| Name           | Type              | Description                                                                                                    | Default    |
| -------------- | ----------------- | -------------------------------------------------------------------------------------------------------------- | ---------- |
| `q_i`          | `ndarray`         | Joint configuration vector                                                                                     | *required* |
| `model`        | `Model`           | Robot model                                                                                                    | *required* |
| `data`         | `Data`            | Robot data                                                                                                     | *required* |
| `calib_config` | `dict`            | Parameters containing "IDX_TOOL" frame index                                                                   | *required* |
| `backend`      | `DynamicsBackend` | If provided, computes the Jacobian; it must know the tool frame. The regressor always comes from model (#313). | `None`     |

Returns:

| Name    | Type | Description                                                                                                                                            |
| ------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `tuple` |      | model (pin.Model): Updated model data (pin.Data): Updated data R (ndarray): (6,6n) Kinematic regressor matrix J (ndarray): (6,n) Frame Jacobian matrix |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def calculate_kinematics_model(q_i, model, data, calib_config, backend=None):
    """Calculate Jacobian and kinematic regressor for single configuration.

    Computes frame Jacobian and kinematic regressor matrices for tool frame
    at given joint configuration.

    Args:
        q_i (ndarray): Joint configuration vector
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Parameters containing "IDX_TOOL" frame index
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobian; it must know the tool frame. The regressor always comes
            from ``model`` (#313).

    Returns:
        tuple:
            - model (pin.Model): Updated model
            - data (pin.Data): Updated data
            - R (ndarray): (6,6n) Kinematic regressor matrix
            - J (ndarray): (6,n) Frame Jacobian matrix
    """
    # also with a backend: the regressor below reads the placements in data
    pin.forwardKinematics(model, data, q_i)
    pin.updateFramePlacements(model, data)
    if backend is not None:
        # Convert frame ID to name for backend Jacobian
        frame_name = model.frames[calib_config["IDX_TOOL"]].name
        J = backend.compute_jacobian(q_i, frame_name)
    else:
        J = pin.computeFrameJacobian(
            model, data, q_i, calib_config["IDX_TOOL"], pin.LOCAL
        )

    # computeFrameKinematicRegressor has no backend equivalent
    R = pin.computeFrameKinematicRegressor(
        model, data, calib_config["IDX_TOOL"], pin.LOCAL
    )
    return model, data, R, J
```

## `calculate_identifiable_kinematics_model(q, model, data, calib_config, backend=None)`

Calculate identifiable Jacobian and regressor matrices.

Builds aggregated Jacobian and regressor matrices from either:

1. Given set of configurations, or
1. Random configurations if none provided

Parameters:

| Name           | Type              | Description                                                                                                                                                            | Default    |
| -------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `q`            | `ndarray`         | Joint configurations matrix. If empty, uses random configs.                                                                                                            | *required* |
| `model`        | `Model`           | Robot model                                                                                                                                                            | *required* |
| `data`         | `Data`            | Robot data                                                                                                                                                             | *required* |
| `calib_config` | `dict`            | Parameters containing: - NbSample: Number of configurations - calibration_index: Number of active DOFs - start_frame, end_frame: Frame names - calib_model: Model type | *required* |
| `backend`      | `DynamicsBackend` | If provided, computes the Jacobians.                                                                                                                                   | `None`     |

Returns:

| Name      | Type | Description                                                                                       |
| --------- | ---- | ------------------------------------------------------------------------------------------------- |
| `ndarray` |      | Either: - Joint offset case: Frame Jacobian matrix - Full params case: Kinematic regressor matrix |

Note

Removes rows corresponding to inactive DOFs and zero elements

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def calculate_identifiable_kinematics_model(q, model, data, calib_config, backend=None):
    """Calculate identifiable Jacobian and regressor matrices.

    Builds aggregated Jacobian and regressor matrices from either:
    1. Given set of configurations, or
    2. Random configurations if none provided

    Args:
        q (ndarray, optional): Joint configurations matrix. If empty, uses random configs.
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Parameters containing:
            - NbSample: Number of configurations
            - calibration_index: Number of active DOFs
            - start_frame, end_frame: Frame names
            - calib_model: Model type
        backend (DynamicsBackend, optional): If provided, computes the
            Jacobians.

    Returns:
        ndarray: Either:
            - Joint offset case: Frame Jacobian matrix
            - Full params case: Kinematic regressor matrix

    Note:
        Removes rows corresponding to inactive DOFs and zero elements
    """
    q_temp = np.copy(q)
    # Note if no q id given then use random generation of q to determine the
    # minimal kinematics model
    if np.any(q):
        MIN_MODEL = 0
    else:
        MIN_MODEL = 1

    # obtain aggreated Jacobian matrix J and kinematic regressor R
    R = np.zeros([6 * calib_config["NbSample"], 6 * (model.njoints - 1)])
    J = np.zeros([6 * calib_config["NbSample"], model.njoints - 1])
    # seeded, so the selected parameter set does not depend on global RNG
    # state (figaroh-plus#99)
    rng = np.random.default_rng(calib_config.get("random_seed", 0))
    for i in range(calib_config["NbSample"]):
        if MIN_MODEL == 1:
            q_rand = random_joint_configuration(model, rng)
            # a copy: q0 is robot.q0 and must not be overwritten (#125)
            q_i = calib_config["q0"].copy()
            q_i[calib_config["config_idx"]] = q_rand[calib_config["config_idx"]]
        else:
            q_i = q_temp[i, :]
        if calib_config["start_frame"] == "universe":
            model, data, Ri, Ji = calculate_kinematics_model(
                q_i, model, data, calib_config, backend=backend
            )
        else:
            Ri = get_rel_kinreg(
                model,
                data,
                calib_config["start_frame"],
                calib_config["end_frame"],
                q_i,
                backend=backend,
            )
            # Ji = np.zeros([6, model.njoints-1]) ## TODO: get_rel_jac
            Ji = get_rel_jac(
                model,
                data,
                calib_config["start_frame"],
                calib_config["end_frame"],
                q_i,
                backend=backend,
            )
        for j, state in enumerate(calib_config["measurability"]):
            if state:
                R[calib_config["NbSample"] * j + i, :] = Ri[j, :]
                J[calib_config["NbSample"] * j + i, :] = Ji[j, :]
    # remove zero rows
    zero_rows = []
    for r_idx in range(R.shape[0]):
        if np.linalg.norm(R[r_idx, :]) < 1e-6:
            zero_rows.append(r_idx)
    R = np.delete(R, zero_rows, axis=0)
    zero_rows = []
    for r_idx in range(J.shape[0]):
        if np.linalg.norm(J[r_idx, :]) < 1e-6:
            zero_rows.append(r_idx)
    J = np.delete(J, zero_rows, axis=0)

    # select regressor matrix based on calibration model
    if calib_config["calib_model"] == "joint_offset":
        return J
    elif calib_config["calib_model"] == "full_params":
        return R
```

## `calculate_base_kinematics_regressor(q, model, data, calib_config, tol_qr=TOL_QR, backend=None)`

Calculate base regressor matrix for calibration parameters.

Identifies base (identifiable) parameters by:

1. Computing regressors with random/given configurations
1. Eliminating unidentifiable parameters
1. Finding independent regressor columns

Parameters:

| Name           | Type              | Description                                                                                                                 | Default    |
| -------------- | ----------------- | --------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `q`            | `ndarray`         | Joint configurations matrix                                                                                                 | *required* |
| `model`        | `Model`           | Robot model                                                                                                                 | *required* |
| `data`         | `Data`            | Robot data                                                                                                                  | *required* |
| `calib_config` | `dict`            | Contains calibration settings: - free_flyer: Whether base is floating - calib_model: Either "joint_offset" or "full_params" | *required* |
| `tol_qr`       | `float`           | QR decomposition tolerance. Defaults to TOL_QR.                                                                             | `TOL_QR`   |
| `backend`      | `DynamicsBackend` | If provided, forwards backend to called functions for backend-aware computation.                                            | `None`     |

Returns:

| Name    | Type | Description                                                                                                                                                                                                                                                                                             |
| ------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tuple` |      | Rrand_b (ndarray): Base regressor from random configs R_b (ndarray): Base regressor from given configs R_e (ndarray): Full regressor after eliminating unidentifiable params paramsrand_base (list): Names of base parameters from random configs paramsrand_e (list): Names of identifiable parameters |

Side Effects

- Updates calib_config["param_name"] with identified base parameters
- Prints regressor matrix shapes

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def calculate_base_kinematics_regressor(
    q, model, data, calib_config, tol_qr=TOL_QR, backend=None
):
    """Calculate base regressor matrix for calibration parameters.

    Identifies base (identifiable) parameters by:
    1. Computing regressors with random/given configurations
    2. Eliminating unidentifiable parameters
    3. Finding independent regressor columns

    Args:
        q (ndarray): Joint configurations matrix
        model (pin.Model): Robot model
        data (pin.Data): Robot data
        calib_config (dict): Contains calibration settings:
            - free_flyer: Whether base is floating
            - calib_model: Either "joint_offset" or "full_params"
        tol_qr (float, optional): QR decomposition tolerance. Defaults to TOL_QR.
        backend (DynamicsBackend, optional): If provided, forwards backend to
            called functions for backend-aware computation.

    Returns:
        tuple:
            - Rrand_b (ndarray): Base regressor from random configs
            - R_b (ndarray): Base regressor from given configs
            - R_e (ndarray): Full regressor after eliminating unidentifiable params
            - paramsrand_base (list): Names of base parameters from random configs
            - paramsrand_e (list): Names of identifiable parameters

    Side Effects:
        - Updates calib_config["param_name"] with identified base parameters
        - Prints regressor matrix shapes
    """
    # obtain joint names
    joint_names = [name for i, name in enumerate(model.names[1:])]
    geo_params = get_fullparam_offset(joint_names)
    joint_offsets = get_joint_offset(model, joint_names)

    # Several markers of one body (figaroh-plus#119) observe the tool
    # frame's orientation, even when each marker's position alone is
    # measured: the structural regressor then uses every component.
    # Dependencies the actual points leave are removed at the data level.
    reg_config = calib_config
    if calib_config.get("NbMarkers", 1) > 1:
        reg_config = dict(calib_config, measurability=[True] * 6, calibration_index=6)

    # calculate kinematic regressor with random configs
    if not calib_config["free_flyer"]:
        Rrand = calculate_identifiable_kinematics_model(
            [], model, data, reg_config, backend=backend
        )
    else:
        Rrand = calculate_identifiable_kinematics_model(
            q, model, data, reg_config, backend=backend
        )
    # calculate kinematic regressor with input configs
    if np.any(np.array(q)):
        R = calculate_identifiable_kinematics_model(
            q, model, data, reg_config, backend=backend
        )
    else:
        R = Rrand

    # only joint offset parameters
    if calib_config["calib_model"] == "joint_offset":
        geo_params_sel = joint_offsets

        # select columns corresponding to joint_idx
        Rrand_sel = Rrand

        # select columns corresponding to joint_idx
        R_sel = R

    # full 6 parameters
    elif calib_config["calib_model"] == "full_params":
        geo_params_sel = geo_params
        Rrand_sel = Rrand
        R_sel = R

    # remove non affect columns from random data => reduced regressor
    Rrand_e, paramsrand_e = eliminate_non_dynaffect(
        Rrand_sel, geo_params_sel, tol_e=1e-6
    )

    # indices of independent columns (base param) w.r.t the reduced
    # regressor, and the base-mapping matrix M s.t. phi_base = M @ theta_r
    # (theta_r ordered as paramsrand_e) -- one QR pass on the structural
    # (random-config) regressor covers both, since the base/dependent
    # column split is a property of the kinematic chain, not of any
    # particular dataset.
    # LAPACK pivoting by default: calibration selection is made deterministic
    # in #113, not here, so calibration results stay as they were.
    # ``estimation.structural_selection: ordered`` takes the first
    # independent columns in joint order instead, so the selected names do
    # not depend on the random draw (#204).
    selection = (calib_config.get("estimation") or {}).get(
        "structural_selection", "lapack"
    )
    if selection not in ("lapack", "ordered"):
        raise ValueError(
            f"estimation.structural_selection '{selection}' not in lapack, ordered"
        )
    decomposer = QRDecomposer(
        tolerance=tol_qr, deterministic=False, ordered=selection == "ordered"
    )
    M, paramsrand_base, idx_base, _ = decomposer.get_base_mapping_matrix_double(
        Rrand_e, paramsrand_e
    )

    # get base regressor from random data
    Rrand_b = build_baseRegressor(Rrand_e, idx_base)

    # remove non affect columns from GIVEN data
    R_e, _ = eliminate_non_dynaffect(R_sel, geo_params_sel, tol_e=1e-6)

    # get base regressor from GIVEN data
    R_b = build_baseRegressor(R_e, idx_base)

    # update calibrating calib_config['param_name']/calibrating parameters
    # -- record the slice these base entries land at (param_name may
    # already carry earlier entries, e.g. elastic-gain params) so callers
    # can locate the corresponding values in a solved variable vector
    # (which is built one-to-one, in order, from param_name) regardless of
    # any later in-place renaming (add_base_name) or appending (add_pee_name).
    _base_slice_start = len(calib_config["param_name"])
    for j in idx_base:
        calib_config["param_name"].append(paramsrand_e[j])
    _base_slice_end = len(calib_config["param_name"])

    # Structural base-mapping, stashed for optional downstream
    # redistribution (see figaroh.tools.qrdecomposition.redistribute_min_norm
    # and BaseCalibration.redistribute_parameters). base_mapping_row_names
    # is a snapshot of the base-parameter name order *before*
    # add_base_name/add_pee_name may rename/prepend entries in
    # calib_config["param_name"], so callers should locate fitted values by
    # base_mapping_slice (positional), not by re-looking-up these names.
    calib_config["base_mapping_matrix"] = M
    calib_config["base_mapping_param_names"] = list(paramsrand_e)
    calib_config["base_mapping_row_names"] = [paramsrand_e[j] for j in idx_base]
    calib_config["base_mapping_slice"] = (_base_slice_start, _base_slice_end)
    if calib_config["calib_model"] == "full_params":
        calib_config["base_frame_absorbed_rows"] = rows_absorbed_by_base_frame(
            Rrand_sel,
            list(geo_params_sel),
            Rrand_b,
            calib_config["base_mapping_row_names"],
            paramsrand_e,
            tol=tol_qr,
        )

    return Rrand_b, R_b, R_e, paramsrand_base, paramsrand_e
```

## `rows_absorbed_by_base_frame(R, names, R_b, base_rows, params_e, tol=TOL_QR)`

Base parameters that an unknown base frame replaces at full_params.

The base frame moves the placement of the chain's first joint, so its six directions are that joint's six placement columns. Put first, ahead of the base columns, they make as many base columns dependent: those are the parameters the base frame replaces. They are the first joint's own parameters when the selection kept them, or columns equal to them (on TIAGo the prismatic torso's `d_px` is `arm_1`'s). Picking the first six base parameters instead dropped an independent one when the selection grouped a first-joint parameter with a later joint (#204).

Parameters:

| Name        | Type      | Description                                                                                          | Default    |
| ----------- | --------- | ---------------------------------------------------------------------------------------------------- | ---------- |
| `R`         | `ndarray` | Structural regressor, one column per name in names.                                                  | *required* |
| `names`     | `list`    | Parameter names of the columns of R.                                                                 | *required* |
| `R_b`       | `ndarray` | Base regressor, one column per base_rows entry.                                                      | *required* |
| `base_rows` | `list`    | Base parameter names.                                                                                | *required* |
| `params_e`  | `list`    | Parameters left after elimination, in joint order; the first one's joint is the chain's first joint. | *required* |
| `tol`       | `float`   | Absolute rank threshold.                                                                             | `TOL_QR`   |

Returns:

| Name   | Type | Description                                                  |
| ------ | ---- | ------------------------------------------------------------ |
| `list` |      | Base parameter names the base frame replaces, in base order. |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def rows_absorbed_by_base_frame(R, names, R_b, base_rows, params_e, tol=TOL_QR):
    """Base parameters that an unknown base frame replaces at full_params.

    The base frame moves the placement of the chain's first joint, so its
    six directions are that joint's six placement columns. Put first, ahead
    of the base columns, they make as many base columns dependent: those
    are the parameters the base frame replaces. They are the first joint's
    own parameters when the selection kept them, or columns equal to them
    (on TIAGo the prismatic torso's ``d_px`` is ``arm_1``'s). Picking the
    first six base parameters instead dropped an independent one when the
    selection grouped a first-joint parameter with a later joint (#204).

    Args:
        R (ndarray): Structural regressor, one column per name in ``names``.
        names (list): Parameter names of the columns of ``R``.
        R_b (ndarray): Base regressor, one column per ``base_rows`` entry.
        base_rows (list): Base parameter names.
        params_e (list): Parameters left after elimination, in joint order;
            the first one's joint is the chain's first joint.
        tol (float): Absolute rank threshold.

    Returns:
        list: Base parameter names the base frame replaces, in base order.
    """
    first = None
    for name in params_e:
        tpl = next((t for t in FULL_PARAMTPL if name.startswith(t + "_")), None)
        if tpl is not None:
            first = name[len(tpl) + 1 :]
            break
    if first is None:
        return []
    own = [names.index(f"{tpl}_{first}") for tpl in FULL_PARAMTPL]
    P, rank = ordered_column_basis(np.hstack([R[:, own], R_b]), tol=tol)
    kept = set(P[:rank].tolist())
    return [row for k, row in enumerate(base_rows) if len(own) + k not in kept]
```

## `random_joint_configuration(model, rng)`

Draw a configuration uniformly within joint limits from `rng`.

One-DoF joints are drawn within their position limits, or within [-pi, pi] when the limits are missing or wider than a turn; other joints stay at the neutral configuration. Unlike `pin.randomConfiguration`, the draw depends only on `rng`, not on Pinocchio's global generator.

Parameters:

| Name    | Type        | Description      | Default    |
| ------- | ----------- | ---------------- | ---------- |
| `model` | `Model`     | Robot model      | *required* |
| `rng`   | `Generator` | Random generator | *required* |

Returns:

| Name      | Type | Description         |
| --------- | ---- | ------------------- |
| `ndarray` |      | (nq,) configuration |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def random_joint_configuration(model, rng):
    """Draw a configuration uniformly within joint limits from ``rng``.

    One-DoF joints are drawn within their position limits, or within
    [-pi, pi] when the limits are missing or wider than a turn; other joints
    stay at the neutral configuration. Unlike ``pin.randomConfiguration``,
    the draw depends only on ``rng``, not on Pinocchio's global generator.

    Args:
        model (pin.Model): Robot model
        rng (np.random.Generator): Random generator

    Returns:
        ndarray: (nq,) configuration
    """
    q = pin.neutral(model)
    for joint in model.joints[1:]:
        if joint.nq != 1:
            continue
        lo = model.lowerPositionLimit[joint.idx_q]
        hi = model.upperPositionLimit[joint.idx_q]
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo > 2 * np.pi:
            lo, hi = -np.pi, np.pi
        q[joint.idx_q] = rng.uniform(lo, hi)
    return q
```

## `estimate_frames_closed_form(model, data, q, PEE, calib_config, n_iter=50)`

Closed-form initial guess for the unknown base and tip frames.

With nominal joint parameters, the measured marker satisfies `P_i = R_b (p_i + R_i t_tip) + t_b` (and `R_meas_i = R_b R_i R_tip` when orientation is measured), where `(R_i, p_i)` is the nominal start-to-end frame transform. Rotations are estimated by Kabsch (positions) or chordal averaging (orientations), alternated with a linear least-squares solve for `t_b` and `t_tip`. When both rotations are unknown, the alternation is run from two starts (#368): no tip rotation, and the base frame fitted to the positions alone. The better fit is kept.

With several markers (`NbMarkers` > 1, points of one rigid body, figaroh-plus#119), each has its own `t_tip_k` and the base frame is fitted to all of them; orientations, if measured, are not used then and tip rotations are guessed as zero.

With frames per session (#295), each base (tip) frame is fitted to its own session's samples, and a shared one to all of them.

Only applies to markers whose position is fully measured, with the base frame estimated directly (`base_*` parameters, no camera `base_to_ref_frame` anchor). Otherwise returns an empty dict.

Parameters:

| Name           | Type      | Description                                         | Default    |
| -------------- | --------- | --------------------------------------------------- | ---------- |
| `model`        | `Model`   | Robot model (nominal joint placements)              | *required* |
| `data`         | `Data`    | Robot data                                          | *required* |
| `q`            | `ndarray` | (NbSample, nq) joint configurations                 | *required* |
| `PEE`          | `ndarray` | Flattened DOF-major measurements, as from load_data | *required* |
| `calib_config` | `dict`    | Calibration configuration                           | *required* |
| `n_iter`       | `int`     | Alternation iterations                              | `50`       |

Returns:

| Name   | Type | Description                                         |
| ------ | ---- | --------------------------------------------------- |
| `dict` |      | Initial values keyed by the base\_\*, pEE\*/phiEE\* |
|        |      | names present in calib_config["param_name"].        |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def estimate_frames_closed_form(model, data, q, PEE, calib_config, n_iter=50):
    """Closed-form initial guess for the unknown base and tip frames.

    With nominal joint parameters, the measured marker satisfies
    ``P_i = R_b (p_i + R_i t_tip) + t_b`` (and ``R_meas_i = R_b R_i R_tip``
    when orientation is measured), where ``(R_i, p_i)`` is the nominal
    start-to-end frame transform. Rotations are estimated by Kabsch
    (positions) or chordal averaging (orientations), alternated with a linear
    least-squares solve for ``t_b`` and ``t_tip``. When both rotations are
    unknown, the alternation is run from two starts (#368): no tip rotation,
    and the base frame fitted to the positions alone. The better fit is kept.

    With several markers (``NbMarkers`` > 1, points of one rigid body,
    figaroh-plus#119), each has its own ``t_tip_k`` and the base frame is
    fitted to all of them; orientations, if measured, are not used then and
    tip rotations are guessed as zero.

    With frames per session (#295), each base (tip) frame is fitted to its
    own session's samples, and a shared one to all of them.

    Only applies to markers whose position is fully measured, with the
    base frame estimated directly (``base_*`` parameters, no camera
    ``base_to_ref_frame`` anchor). Otherwise returns an empty dict.

    Args:
        model (pin.Model): Robot model (nominal joint placements)
        data (pin.Data): Robot data
        q (ndarray): (NbSample, nq) joint configurations
        PEE (ndarray): Flattened DOF-major measurements, as from ``load_data``
        calib_config (dict): Calibration configuration
        n_iter (int): Alternation iterations

    Returns:
        dict: Initial values keyed by the ``base_*``, ``pEE*``/``phiEE*``
        names present in ``calib_config["param_name"]``.
    """
    names = list(calib_config["param_name"])
    meas = list(calib_config["measurability"])
    n_markers = calib_config.get("NbMarkers", 1)
    if (
        not any(n in names for n in base_frame_names(calib_config))
        or calib_config.get("base_to_ref_frame") is not None
        or not all(meas[:3])
    ):
        return {}
    n = len(q)
    # one group of samples per base frame and per tip frame
    bases = session_groups(calib_config, "base", n)
    tools = session_groups(calib_config, "tool", n)
    M = np.asarray(PEE, dtype=float).reshape(n_markers, sum(meas), n)
    P = np.transpose(M[:, :3], (0, 2, 1))  # (n_markers, n, 3)
    orient = n_markers == 1 and len(meas) == 6 and all(meas[3:6])
    if orient:
        R_meas = np.array([pin.rpy.rpyToMatrix(M[0, 3:6, i]) for i in range(n)])

    R, p = np.empty((n, 3, 3)), np.empty((n, 3))
    for i in range(n):
        pin.framesForwardKinematics(model, data, q[i])
        T = get_rel_transform(
            model, data, calib_config["start_frame"], calib_config["end_frame"]
        )
        R[i], p[i] = T.rotation, T.translation

    def tip_name(e, k, h):
        return session_name(f"{e}_{k + 1}", tools[h][0])

    tip_rot = orient and any(tip_name(e, 0, 0) in names for e in EE_TPL[3:])
    free = [
        (h, k)
        for h in range(len(tools))
        for k in range(n_markers)
        if any(tip_name(e, k, h) in names for e in EE_TPL[:3])
    ]
    tool_of = np.zeros(n, dtype=int)
    for h, (_, idx) in enumerate(tools):
        tool_of[idx] = h

    def rotate_by_base(R_b):
        """Nominal chain placements expressed in the measurement frame."""
        bR, bp = np.empty((n, 3, 3)), np.empty((n, 3))
        for g, (_, idx) in enumerate(bases):
            bR[idx], bp[idx] = R_b[g] @ R[idx], p[idx] @ R_b[g].T
        return bR, bp

    def fit_tip_rotations(bR):
        return np.array(
            [
                _chordal_mean(np.transpose(bR[idx], (0, 2, 1)) @ R_meas[idx])
                for _, idx in tools
            ]
        )

    def alternate(R_tip, use_orientation):
        """Frames after ``n_iter`` iterations: (R_b, t_b, R_tip, t_tip)."""
        # per base group g, and per tip group h and marker k
        R_b = np.empty((len(bases), 3, 3))
        t_tip = np.zeros((len(tools), n_markers, 3))
        for _ in range(n_iter):
            for g, (_, idx) in enumerate(bases):
                if use_orientation:
                    RT = R[idx] @ R_tip[tool_of[idx]]
                    R_b[g] = _chordal_mean(R_meas[idx] @ np.transpose(RT, (0, 2, 1)))
                else:
                    source = [
                        p[idx] + (R[idx] @ t_tip[tool_of[idx], k, :, None])[..., 0]
                        for k in range(n_markers)
                    ]
                    R_b[g] = _kabsch(np.concatenate(source), P[:, idx].reshape(-1, 3))
            bR, bp = rotate_by_base(R_b)
            if tip_rot and use_orientation:
                R_tip = fit_tip_rotations(bR)
            # P_k,i - R_b p_i = R_b R_i t_tip_k + t_b, linear in (t_tip_k, t_b);
            # tips not estimated stay at 0
            rhs = (P - bp[None]).reshape(-1)
            A = np.zeros((n_markers, n, 3, 3 * (len(free) + len(bases))))
            for col, (h, k) in enumerate(free):
                idx = tools[h][1]
                A[k, idx, :, 3 * col : 3 * col + 3] = bR[idx]
            for g, (_, idx) in enumerate(bases):
                col = 3 * (len(free) + g)
                A[:, idx, :, col : col + 3] = np.eye(3)
            sol = np.linalg.lstsq(A.reshape(-1, A.shape[-1]), rhs, rcond=None)[0]
            sol = sol.reshape(-1, 3)
            for col, (h, k) in enumerate(free):
                t_tip[h, k] = sol[col]
            t_b = sol[len(free) :]
        return R_b, t_b, R_tip, t_tip

    def misfit(frames):
        """Squared pose error, each part relative to its own scale."""
        R_b, t_b, R_tip, t_tip = frames
        bR, bp = rotate_by_base(R_b)
        position = P[0] - bp - (bR @ t_tip[tool_of, 0, :, None])[..., 0]
        for g, (_, idx) in enumerate(bases):
            position[idx] -= t_b[g]
        rotation = bR @ R_tip[tool_of] - R_meas
        spread = np.sum((P[0] - P[0].mean(0)) ** 2)
        return np.sum(position**2) / max(spread, 1e-12) + np.sum(rotation**2) / n

    identity = np.tile(np.eye(3), (len(tools), 1, 1))
    frames = alternate(identity, orient)
    if tip_rot:
        # Alternating two unknown rotations can settle on wrong ones when the
        # tip is turned far from the identity start. Positions do not depend
        # on the tip rotation: also start from the base frame they give, and
        # keep that result when it fits better.
        by_position = alternate(identity, False)
        R_tip = fit_tip_rotations(rotate_by_base(by_position[0])[0])
        other = alternate(R_tip, True)
        if misfit(other) < 0.999 * misfit(frames) - 1e-12:
            frames = other
    R_b, t_b, R_tip, t_tip = frames

    guess = {}
    for g, (s, _) in enumerate(bases):
        values = np.concatenate([t_b[g], pin.rpy.matrixToRpy(R_b[g])])
        guess.update({session_name(e, s): v for e, v in zip(BASE_TPL, values)})
    for h in range(len(tools)):
        for k in range(n_markers):
            tip = np.concatenate([t_tip[h, k], pin.rpy.matrixToRpy(R_tip[h])])
            guess.update({tip_name(e, k, h): v for e, v in zip(EE_TPL, tip)})
    return {name: v for name, v in guess.items() if name in names}
```

## `measurement_jacobian(model, data, var, q, calib_config, step=1e-06)`

Central-difference Jacobian of `calc_updated_fkm` w.r.t. `var`.

Rows follow the flattened, DOF-major measurement vector; columns follow `calib_config["param_name"]`.

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def measurement_jacobian(model, data, var, q, calib_config, step=1e-6):
    """Central-difference Jacobian of ``calc_updated_fkm`` w.r.t. ``var``.

    Rows follow the flattened, DOF-major measurement vector; columns follow
    ``calib_config["param_name"]``.
    """
    var = np.asarray(var, dtype=float)
    cfg = dict(calib_config, NbSample=len(q))
    cols = []
    for j in range(len(var)):
        dv = np.zeros_like(var)
        dv[j] = step
        hi = calc_updated_fkm(model, data, var + dv, q, cfg)
        lo = calc_updated_fkm(model, data, var - dv, q, cfg)
        cols.append((hi - lo) / (2 * step))
    return np.column_stack(cols)
```

## `chain_jacobian(model, data, var, q, calib_config)`

Exact Jacobian of the chain placement w.r.t. `full_params` parameters.

The chain placement is `oMee`, the `start_frame` -> `end_frame` transform of :func:`calc_updated_fkm` with the joint corrections in `var` applied (base and tool frames excluded). Its variation is the twist in the end frame (Pinocchio `LOCAL`): `oMee(x + dx) ~= oMee(x) * exp6(J dx)`, rows linear then angular. Built on `pin.computeFrameKinematicRegressor(..., LOCAL)` and, per joint, the derivative of `SE3(exp3(phi), p)` (:func:`update_joint_placement`): `exp3(phi)^T` for the translation and `Jexp3(phi)` for the rotation vector (figaroh-plus#210). A calibrator measuring something composed on `oMee` chains its own derivative onto this one.

Parameters:

| Name           | Type      | Description                          | Default    |
| -------------- | --------- | ------------------------------------ | ---------- |
| `model`        | `Model`   | Robot model (restored on return)     | *required* |
| `data`         | `Data`    | Robot data                           | *required* |
| `var`          | `ndarray` | Values of calib_config["param_name"] | *required* |
| `q`            | `ndarray` | (n_samples, nq) joint configurations | *required* |
| `calib_config` | `dict`    | calib_model must be full_params      | *required* |

Returns:

| Name      | Type | Description                                                 |
| --------- | ---- | ----------------------------------------------------------- |
| `ndarray` |      | (n_samples, 6, len(var)). Columns of names that are not     |
|           |      | joint parameters of an active joint (e.g. base, tool or the |
|           |      | calibrator's own parameters) are zero.                      |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def chain_jacobian(model, data, var, q, calib_config):
    """Exact Jacobian of the chain placement w.r.t. ``full_params`` parameters.

    The chain placement is ``oMee``, the ``start_frame`` -> ``end_frame``
    transform of :func:`calc_updated_fkm` with the joint corrections in
    ``var`` applied (base and tool frames excluded). Its variation is the
    twist in the end frame (Pinocchio ``LOCAL``): ``oMee(x + dx) ~= oMee(x) *
    exp6(J dx)``, rows linear then angular. Built on
    ``pin.computeFrameKinematicRegressor(..., LOCAL)`` and, per joint, the
    derivative of ``SE3(exp3(phi), p)`` (:func:`update_joint_placement`):
    ``exp3(phi)^T`` for the translation and ``Jexp3(phi)`` for the rotation
    vector (figaroh-plus#210). A calibrator measuring something composed on
    ``oMee`` chains its own derivative onto this one.

    Args:
        model (pin.Model): Robot model (restored on return)
        data (pin.Data): Robot data
        var (ndarray): Values of ``calib_config["param_name"]``
        q (ndarray): (n_samples, nq) joint configurations
        calib_config (dict): ``calib_model`` must be ``full_params``

    Returns:
        ndarray: (n_samples, 6, len(var)). Columns of names that are not
        joint parameters of an active joint (e.g. base, tool or the
        calibrator's own parameters) are zero.
    """
    if calib_config["calib_model"] != "full_params":
        raise ValueError("chain_jacobian supports calib_model 'full_params' only")
    if calib_config.get("non_geom"):
        raise ValueError("chain_jacobian does not support joint elasticity")
    names = list(calib_config["param_name"])
    var = np.asarray(var, dtype=float)
    if len(var) != len(names):
        raise ValueError(
            f"Length of variables != length of params ({len(var)} != {len(names)})"
        )
    index = {n: i for i, n in enumerate(names)}
    q = np.atleast_2d(q)

    saved = {j: model.jointPlacements[j].copy() for j in calib_config["actJoint_idx"]}
    blocks = []  # (joint id, axis ids, column ids, 6x6 local derivative)
    try:
        for j_id in calib_config["actJoint_idx"]:
            j_name = model.names[j_id]
            xyz_rpy = np.zeros(6)
            axes, cols = [], []
            for axis_id, axis in enumerate(FULL_PARAMTPL):
                key = f"{axis}_{j_name}"
                if key in index:
                    xyz_rpy[axis_id] = var[index[key]]
                    axes.append(axis_id)
                    cols.append(index[key])
            update_joint_placement(model, j_id, xyz_rpy)
            if cols:
                d = np.zeros((6, 6))
                d[:3, :3] = pin.exp3(xyz_rpy[3:6]).T
                d[3:, 3:] = pin.Jexp3(xyz_rpy[3:6])
                blocks.append((j_id, axes, cols, d))

        start_id = model.getFrameId(calib_config["start_frame"])
        end_id = model.getFrameId(calib_config["end_frame"])
        J = np.zeros((len(q), 6, len(var)))
        for i, qi in enumerate(q):
            pin.forwardKinematics(model, data, qi)
            pin.updateFramePlacements(model, data)
            reg_e = pin.computeFrameKinematicRegressor(model, data, end_id, pin.LOCAL)
            if start_id == 0:  # universe: does not move, and Pinocchio rejects it
                reg_s = np.zeros_like(reg_e)
            else:
                reg_s = pin.computeFrameKinematicRegressor(
                    model, data, start_id, pin.LOCAL
                )
            # oMee = oMs^-1 oMe: its local twist is d_e - Ad(eMs) d_s
            eMs = data.oMf[end_id].actInv(data.oMf[start_id])
            reg = reg_e - eMs.action @ reg_s
            for j_id, axes, cols, d in blocks:
                J[i][:, cols] = reg[:, 6 * (j_id - 1) : 6 * j_id] @ d[:, axes]
    finally:
        for j_id, placement in saved.items():
            model.jointPlacements[j_id] = placement
    return J
```

## `select_identifiable_parameters(jacobian, names, always_keep=(), tol=0.0001)`

Split parameters into identifiable and absorbed ones, deterministically.

Columns are normalised to unit length (so units do not matter) and taken in order: first `always_keep` (e.g. base and tip frames), then the rest of `names` in order. A column is kept when its component orthogonal to the columns already kept exceeds `tol`; otherwise it is a combination of them and is reported as absorbed. `always_keep` columns are never dropped.

Parameters:

| Name          | Type       | Description                                                                                                                                                                                                                                                      | Default    |
| ------------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `jacobian`    | `ndarray`  | (n_meas, n_params) measurement Jacobian                                                                                                                                                                                                                          | *required* |
| `names`       | `list`     | Parameter names, one per column                                                                                                                                                                                                                                  | *required* |
| `always_keep` | `iterable` | Names kept unconditionally and tested first                                                                                                                                                                                                                      | `()`       |
| `tol`         | `float`    | Threshold on the orthogonal residual of a unit column. Exact dependencies give ~1e-10 (finite-difference noise); the default 1e-4 also drops near-dependencies whose column alone would have a condition number above 1e4 (a direction the data barely excites). | `0.0001`   |

Returns:

| Name    | Type | Description                                                      |
| ------- | ---- | ---------------------------------------------------------------- |
| `tuple` |      | (kept names in original order, absorbed names in original order) |

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def select_identifiable_parameters(jacobian, names, always_keep=(), tol=1e-4):
    """Split parameters into identifiable and absorbed ones, deterministically.

    Columns are normalised to unit length (so units do not matter) and taken
    in order: first ``always_keep`` (e.g. base and tip frames), then the rest
    of ``names`` in order. A column is kept when its component orthogonal to
    the columns already kept exceeds ``tol``; otherwise it is a combination of
    them and is reported as absorbed. ``always_keep`` columns are never
    dropped.

    Args:
        jacobian (ndarray): (n_meas, n_params) measurement Jacobian
        names (list): Parameter names, one per column
        always_keep (iterable): Names kept unconditionally and tested first
        tol (float): Threshold on the orthogonal residual of a unit column.
            Exact dependencies give ~1e-10 (finite-difference noise); the
            default 1e-4 also drops near-dependencies whose column alone
            would have a condition number above 1e4 (a direction the data
            barely excites).

    Returns:
        tuple: (kept names in original order, absorbed names in original order)
    """
    names = list(names)
    always_keep = [n for n in names if n in set(always_keep)]
    order = always_keep + [n for n in names if n not in set(always_keep)]
    basis = np.zeros((jacobian.shape[0], 0))
    kept = set()
    for name in order:
        col = jacobian[:, names.index(name)]
        norm = np.linalg.norm(col)
        if norm > 0:
            r = col / norm
            for _ in range(2):  # re-orthogonalise for numerical stability
                r = r - basis @ (basis.T @ r)
            res = np.linalg.norm(r)
        else:
            res = 0.0
        if name in always_keep or res > tol:
            kept.add(name)
            if res > tol:
                basis = np.column_stack([basis, r / res])
    return [n for n in names if n in kept], [n for n in names if n not in kept]
```

## `drop_calibration_parameters(calib_config, dropped)`

Remove parameters from `param_name`, keeping the base mapping aligned.

A dropped name inside `base_mapping_slice` also loses its row of `base_mapping_matrix` / `base_mapping_row_names`; names before the slice shift it left.

Source code in `src/figaroh/calibration/calibration_tools.py`

```
def drop_calibration_parameters(calib_config, dropped):
    """Remove parameters from ``param_name``, keeping the base mapping aligned.

    A dropped name inside ``base_mapping_slice`` also loses its row of
    ``base_mapping_matrix`` / ``base_mapping_row_names``; names before the
    slice shift it left.
    """
    names = list(calib_config["param_name"])
    for idx in sorted((names.index(n) for n in dropped), reverse=True):
        if "base_mapping_slice" in calib_config:
            start, end = calib_config["base_mapping_slice"]
            if start <= idx < end:
                row = idx - start
                calib_config["base_mapping_matrix"] = np.delete(
                    calib_config["base_mapping_matrix"], row, axis=0
                )
                rows = list(calib_config["base_mapping_row_names"])
                del rows[row]
                calib_config["base_mapping_row_names"] = rows
                calib_config["base_mapping_slice"] = (start, end - 1)
            elif idx < start:
                calib_config["base_mapping_slice"] = (start - 1, end - 1)
        del names[idx]
    calib_config["param_name"] = names
```

## estimation

Parameter selection and estimation methods; see [Calibration estimation methods](https://thanhndv212.github.io/figaroh-plus/concepts/calibration_estimation/index.md).

Choosing which calibration parameters to estimate, and how (#113).

`calib_config["estimation"]["method"]` selects one of:

`structural` (default) The structural base parameters from random configurations, then the data-level elimination of frame-absorbed parameters (#102). Unchanged behaviour. `structural_selection` picks how the independent columns are chosen among exactly dependent ones: `lapack` (default) takes the largest residual first, so the selected names follow the random draw (`random_seed`); `ordered` takes the first independent columns in joint order, which is the same for every draw (#204). `excitation` Start from every joint parameter of the calibration level, drop exact dependencies on the measured postures, then remove, one at a time, the parameter whose predicted standard error is largest relative to its expected size, while that ratio exceeds `excitation_k`. Kept parameters are estimated freely. `map` Estimate every joint parameter with a zero-mean Gaussian prior of the given expected sizes (`priors`). Weakly excited directions stay near nominal; nothing is dropped. `map_cv` `map` with the prior sizes scaled by a factor chosen by k-fold cross-validation over the training postures (optionally one factor per parameter group). Needs no robot-specific sizes. `cv_subset` Nested parameter sets in the `excitation` removal order; the set size is chosen by k-fold cross-validation over the training postures.

With `include_non_geometric` every method also estimates one compliance gain `k_<axis>_<joint>` per active joint (#293). Outside `structural` the gains are candidates like the joint parameters, and their expected size `priors.compliance` must be given: it has no default, because a plausible value depends on the robot.

Nuisance parameters are always estimated freely (no prior): by default the base and tool frames, or what the calibrator's :meth:`~BaseCalibration.nuisance_param_names` returns (#210). Noise is `noise_std` in the units of the cost function's measurement residuals (metres for position unless the robot's cost function weights them), or, when `None`, estimated from a free fit of the identifiable parameters. `noise_std` may also be one value per measurement component, given or estimated (`per_component`); the measurement residuals are then whitened before the fit, the prior weighting and the covariance (#215). `per_posture` takes one value per posture and component from the data (CSV columns `std_x1`, ...); it also weights the `structural` fit, which reads no other `noise_std` (#297). `measurement_noise` gives the noise in m and rad instead, and weights every method (#370). That fit also gives `excitation` and `cv_subset` their Jacobian; it is skipped for `map` and `map_cv` when `noise_std` is given, and a fit that stops unconverged is logged and reported as `prelim_converged` (#211). Selection runs once, in :meth:`BaseCalibration.create_param_list`; the choices and diagnostics are stored in `calib_config["estimation_report"]`. See the guide `docs/source/concepts/calibration_estimation.md`.

## `EstimationError`

Bases: `ValueError`

Invalid estimation settings or data for the chosen method.

## `settings(calib_config)`

`calib_config["estimation"]` merged over :data:`DEFAULTS`.

Source code in `src/figaroh/calibration/estimation.py`

```
def settings(calib_config: dict) -> dict:
    """``calib_config["estimation"]`` merged over :data:`DEFAULTS`."""
    user = dict(calib_config.get("estimation") or {})
    out = dict(DEFAULTS)
    if calib_config.get("closed_loops"):
        out["dependency_tol"] = _CLOSED_LOOP_DEPENDENCY_TOL
    out.update(user)
    out["priors"] = dict(DEFAULT_PRIORS, **(user.get("priors") or {}))
    if out["method"] not in METHODS:
        raise EstimationError(
            f"estimation.method '{out['method']}' not in {', '.join(METHODS)}"
        )
    unknown = set(out["priors"]) - set(GROUPS)
    if unknown:
        raise EstimationError(f"unknown prior groups {sorted(unknown)}")
    out["priors"] = {g: _prior_size(g, v) for g, v in out["priors"].items()}
    if out["structural_selection"] not in STRUCTURAL_SELECTIONS:
        raise EstimationError(
            "estimation.structural_selection must be one of "
            f"{', '.join(STRUCTURAL_SELECTIONS)}"
        )
    if out["cv_rule"] not in ("min", "one_se"):
        raise EstimationError("estimation.cv_rule must be 'min' or 'one_se'")
    _check_noise_setting(out["noise_std"])
    if out["measurement_noise"] is not None:
        if out["noise_std"] is not None:
            raise EstimationError(
                "give estimation.measurement_noise (m and rad) or "
                "estimation.noise_std (units of the residuals), not both"
            )
        out["measurement_noise"] = _physical_setting(out["measurement_noise"])
    return out
```

## `n_components(calib)`

Measurement components per sample: `len(PEE_measured) / NbSample`.

Source code in `src/figaroh/calibration/estimation.py`

```
def n_components(calib) -> int:
    """Measurement components per sample: ``len(PEE_measured) / NbSample``."""
    n = calib.calib_config["NbSample"]
    m = len(calib.PEE_measured)
    if n <= 0 or m % n:
        raise EstimationError(
            f"{m} measurements are not a whole number of components for " f"{n} samples"
        )
    return m // n
```

## `whiten(calib, rows, sigma=None, ref=None)`

Measurement rows of `rows` (residuals or Jacobian) whitened.

Off (`rows` returned as is) unless unequal noise is set (`calib_config["measurement_noise_std"]`): one value per component, or `per_posture` for those of `calib.sample_noise_std` (#297). The first `len(PEE_measured)` rows, DOF-major, are scaled by `ref / sigma` of their component, with `ref` the smallest sigma (`measurement_noise_ref`): the problem keeps one noise level `ref` for the priors and the covariance. With per-sample rotations (`calib.noise_rotation`, R_i) the sensor-frame covariance Sigma = diag(sigma\*\*2) becomes R_i Sigma R_i^T, and sample i's rows are multiplied by ref * R_i diag(1/sigma) R_i^T. Later rows are unchanged. `sigma` and `ref` override the configured values.

Source code in `src/figaroh/calibration/estimation.py`

```
def whiten(calib, rows, sigma=None, ref=None):
    """Measurement rows of ``rows`` (residuals or Jacobian) whitened.

    Off (``rows`` returned as is) unless unequal noise is set
    (``calib_config["measurement_noise_std"]``): one value per component, or
    ``per_posture`` for those of ``calib.sample_noise_std`` (#297). The
    first ``len(PEE_measured)`` rows, DOF-major, are scaled by
    ``ref / sigma`` of their component, with ``ref`` the smallest sigma
    (``measurement_noise_ref``): the problem keeps one noise level ``ref``
    for the priors and the covariance. With per-sample rotations
    (``calib.noise_rotation``, R_i) the sensor-frame covariance
    Sigma = diag(sigma**2) becomes R_i Sigma R_i^T, and sample i's rows are
    multiplied by ref * R_i diag(1/sigma) R_i^T. Later rows are unchanged.
    ``sigma`` and ``ref`` override the configured values.
    """
    cfg = calib.calib_config
    if sigma is None:
        sigma = cfg.get("measurement_noise_std")
        ref = cfg.get("measurement_noise_ref")
    if sigma is None:
        return rows
    if isinstance(sigma, str):  # PER_POSTURE
        sigma = calib.sample_noise_std
    # (components, 1 or samples)
    sigma = np.atleast_2d(np.asarray(sigma, dtype=float)).T
    rows = np.array(rows, dtype=float)
    n, c = cfg["NbSample"], len(sigma)
    head = rows[: n * c].reshape((c, n) + rows.shape[1:])
    scale = (ref / sigma).reshape(sigma.shape + (1,) * (head.ndim - 2))
    R = _noise_rotation(calib)
    if R is None:
        head = head * scale
    else:
        sensor = np.einsum("ikc,ki...->ci...", R, head)
        head = np.einsum("ikc,ci...->ki...", R, sensor * scale)
    rows[: n * c] = head.reshape((n * c,) + rows.shape[1:])
    return rows
```

## `component_noise(calib, residuals, n_params)`

Noise per measurement component from free-fit residuals.

Each component's rows share the `n_params` degrees of freedom equally, so `sigma_c = sqrt(sum r_c**2 / (NbSample - n_params / n_components))`. With `calib.noise_rotation` the residuals are first expressed in the sensor frame. The residuals hold the unmodelled systematic error too: the estimate is noise plus model error.

Source code in `src/figaroh/calibration/estimation.py`

```
def component_noise(calib, residuals, n_params) -> np.ndarray:
    """Noise per measurement component from free-fit residuals.

    Each component's rows share the ``n_params`` degrees of freedom equally,
    so ``sigma_c = sqrt(sum r_c**2 / (NbSample - n_params / n_components))``.
    With ``calib.noise_rotation`` the residuals are first expressed in the
    sensor frame. The residuals hold the unmodelled systematic error too: the
    estimate is noise plus model error.
    """
    n, c = calib.calib_config["NbSample"], n_components(calib)
    r = np.asarray(residuals, dtype=float)[: n * c].reshape(c, n)
    R = _noise_rotation(calib)
    if R is not None:
        r = np.einsum("ikc,ki->ci", R, r)
    dof = n - n_params / c
    if dof <= 0:
        raise EstimationError(
            "too few samples to estimate the noise per component; set "
            "estimation.noise_std"
        )
    return np.sqrt(np.sum(r**2, axis=1) / dof)
```

## `physical_noise(calib)`

`estimation.measurement_noise` in the units of the residuals (#370).

One value per measurement component: the noise in m or rad times the weight the cost function gives that component (:attr:`BaseCalibration.residual_weights`). `None` when it is not set.

Source code in `src/figaroh/calibration/estimation.py`

```
def physical_noise(calib) -> Optional[np.ndarray]:
    """``estimation.measurement_noise`` in the units of the residuals (#370).

    One value per measurement component: the noise in m or rad times the
    weight the cost function gives that component
    (:attr:`BaseCalibration.residual_weights`). ``None`` when it is not set.
    """
    noise = settings(calib.calib_config)["measurement_noise"]
    if noise is None:
        return None
    where = "estimation.measurement_noise"
    cfg = calib.calib_config
    measured = np.flatnonzero(cfg["measurability"])
    n_comp = n_components(calib)
    if n_comp != len(measured) * cfg["NbMarkers"]:
        raise EstimationError(
            f"{where} needs measured positions and angles; this calibrator has "
            f"{n_comp} components of its own. Give estimation.noise_std, one "
            "value per component"
        )
    kinds = [NOISE_KINDS[int(dof >= 3)] for dof in measured]
    absent = sorted(set(kinds) - set(noise))
    if absent:
        raise EstimationError(f"{where} has no {absent[0]}, which is measured")
    weights = dict(zip(NOISE_KINDS, calib._declared_residual_weights()))
    sigma = [noise[kind] * weights[kind] for kind in kinds]
    return np.tile(sigma, cfg["NbMarkers"])
```

## `reads_posture_noise(calib_config)`

Whether `estimation.noise_std` is `per_posture` (#297).

Source code in `src/figaroh/calibration/estimation.py`

```
def reads_posture_noise(calib_config) -> bool:
    """Whether ``estimation.noise_std`` is ``per_posture`` (#297)."""
    noise = (calib_config.get("estimation") or {}).get("noise_std")
    return isinstance(noise, str) and noise == PER_POSTURE
```

## `posture_noise(observations, path)`

Noise of each valid posture, (postures, components), from the data.

Raises:

| Type              | Description                                                                                                            |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `EstimationError` | a column is missing, or a value is not a positive number. CSV rows are counted from 0 after the header, like del_list. |

Source code in `src/figaroh/calibration/estimation.py`

```
def posture_noise(observations, path) -> np.ndarray:
    """Noise of each valid posture, (postures, components), from the data.

    Raises:
        EstimationError: a column is missing, or a value is not a positive
            number. CSV rows are counted from 0 after the header, like
            ``del_list``.
    """
    columns = [
        (i, d, f"std_{DOF[d]}{point}")
        for i, point in enumerate(observations.point_names)
        for d in range(6)
        if observations.measurability[i, d]
    ]
    std = observations.noise_std
    if std is None:
        std = np.full(observations.values.shape, np.nan)
    absent = [name for i, d, name in columns if np.all(np.isnan(std[:, i, d]))]
    if absent:
        raise EstimationError(
            f"{path}: estimation.noise_std is '{PER_POSTURE}' but the columns "
            f"{absent} are missing or empty"
        )
    keep = observations.mask
    values = np.column_stack([std[keep, i, d] for i, d, _ in columns])
    bad = [
        f"row {observations.sample_index[keep][s]}: {columns[c][2]} = {values[s, c]:g}"
        for s, c in np.argwhere(~(np.isfinite(values) & (values > 0)))
    ]
    if bad:
        more = f" and {len(bad) - 10} more" if len(bad) > 10 else ""
        raise EstimationError(
            f"{path}: the measurement noise must be a positive number in CSV "
            f"{', '.join(bad[:10])}{more} (rows counted from 0 after the header)"
        )
    return values
```

## `weight_structural(calib)`

Weight the `structural` fit by the noise stated for it.

That is `measurement_noise` (#370) or the noise per posture (#297). Nothing changes for any other `noise_std`, which this method does not read. The other methods set their noise in :func:`configure`.

Source code in `src/figaroh/calibration/estimation.py`

```
def weight_structural(calib) -> None:
    """Weight the ``structural`` fit by the noise stated for it.

    That is ``measurement_noise`` (#370) or the noise per posture (#297).
    Nothing changes for any other ``noise_std``, which this method does not
    read. The other methods set their noise in :func:`configure`.
    """
    cfg = calib.calib_config
    if settings(cfg)["method"] != "structural":
        return
    for key in _NOISE_KEYS:
        cfg.pop(key, None)
    if reads_posture_noise(cfg):
        _noise_rotation(calib, n_components(calib))
        cfg["measurement_noise_stated"] = _set_posture_noise(calib)
        return
    sigma = physical_noise(calib)
    if sigma is not None:
        _noise_rotation(calib, n_components(calib))
        cfg["measurement_noise_stated"] = _set_component_noise(cfg, sigma)
```

## `noise_ratio(calib, result)`

Observed over stated measurement noise after a fit (#297).

`None` when the fit used no stated noise. The squared residuals, in units of the stated noise, are divided by the degrees of freedom the fit leaves them, `sum(1 - h)` with `h` the leverage of each row: the number of rows minus that of parameters in a free fit, more with priors. The expected ratio is 1; unmodelled errors raise it.

Returns:

| Type             | Description                                                    |
| ---------------- | -------------------------------------------------------------- |
| `Optional[dict]` | {"overall": ratio, "per_component": [ratio, ...]}, nan without |
| `Optional[dict]` | degrees of freedom.                                            |

Source code in `src/figaroh/calibration/estimation.py`

```
def noise_ratio(calib, result) -> Optional[dict]:
    """Observed over stated measurement noise after a fit (#297).

    ``None`` when the fit used no stated noise. The squared residuals, in
    units of the stated noise, are divided by the degrees of freedom the fit
    leaves them, ``sum(1 - h)`` with ``h`` the leverage of each row: the number
    of rows minus that of parameters in a free fit, more with priors. The
    expected ratio is 1; unmodelled errors raise it.

    Returns:
        ``{"overall": ratio, "per_component": [ratio, ...]}``, ``nan`` without
        degrees of freedom.
    """
    stated = calib.calib_config.get("measurement_noise_stated")
    if stated is None:
        return None
    m, c = len(calib.PEE_measured), n_components(calib)
    J = np.asarray(result.jac)
    kept = np.ones(m, dtype=bool)
    excluded = getattr(calib, "_excluded_rows", None)
    if excluded is not None:
        kept[excluded] = False
    # columns scaled first: metres, radians and compliance gains differ widely
    size = np.linalg.norm(J, axis=0)
    U, s, _ = np.linalg.svd(J / np.where(size > 0, size, 1.0), full_matrices=False)
    U = U[:m, s > s[0] * max(J.shape) * np.finfo(float).eps]
    leverage = np.sum(U**2, axis=1)
    free = np.where(kept, 1.0 - leverage, 0.0).reshape(c, -1).sum(axis=1)
    square = np.where(kept, np.asarray(result.fun)[:m] / stated, 0.0) ** 2
    square = square.reshape(c, -1).sum(axis=1)

    def ratio(total, dof):
        return float(np.sqrt(total / dof)) if dof > 1e-6 else float("nan")

    return {
        "overall": ratio(square.sum(), free.sum()),
        "per_component": [ratio(s, f) for s, f in zip(square, free)],
    }
```

## `joint_candidates(model, calib_config)`

Every joint parameter of the calibration level, in joint order.

With closed loops, those of the passive joints and loop frames too.

Source code in `src/figaroh/calibration/estimation.py`

```
def joint_candidates(model, calib_config: dict) -> List[str]:
    """Every joint parameter of the calibration level, in joint order.

    With closed loops, those of the passive joints and loop frames too.
    """
    if calib_config.get("closed_loops"):
        return list(calib_config["closed_loops"]["parameters"])
    act = [model.names[j] for j in calib_config["actJoint_idx"]]
    if calib_config["calib_model"] == "full_params":
        return list(get_fullparam_offset(act))
    names = list(get_joint_offset(model, act))  # covers every model joint
    by_joint = {n.split("_", 1)[1]: n for n in names}
    return [by_joint[j] for j in act if j in by_joint]
```

## `compliance_candidates(calib)`

One compliance gain per active joint, or none without `non_geom`.

Source code in `src/figaroh/calibration/estimation.py`

```
def compliance_candidates(calib) -> List[str]:
    """One compliance gain per active joint, or none without ``non_geom``."""
    if not calib.calib_config.get("non_geom"):
        return []
    return _build_elastic_param_names(calib, calib.calib_config["actJoint_idx"])
```

## `prior_group(name, model)`

Prior group of a parameter name; `None` for frame parameters.

Raises:

| Type              | Description                                                                                  |
| ----------------- | -------------------------------------------------------------------------------------------- |
| `EstimationError` | The name is neither a frame, a joint nor a compliance parameter, so it has no expected size. |

Source code in `src/figaroh/calibration/estimation.py`

```
def prior_group(name: str, model) -> Optional[str]:
    """Prior group of a parameter name; ``None`` for frame parameters.

    Raises:
        EstimationError: The name is neither a frame, a joint nor a
            compliance parameter, so it has no expected size.
    """
    if _is_compliance(name):
        return COMPLIANCE
    if name.startswith("d_"):  # before the frames: a joint may be named KNEE
        _, kind, joint = name.split("_", 2)
        axis = _joint_axis(model, joint)
        if axis == ("R", kind[-1]) and kind.startswith("phi"):
            return "joint_offset"
        if axis == ("P", kind[-1]) and kind.startswith("p"):
            return "prismatic_offset"
        return "rotation" if kind.startswith("phi") else "translation"
    if name.startswith("offsetP"):
        return "prismatic_offset"
    if name.startswith("offset"):
        return "joint_offset"
    if name.startswith("base_") or "EE" in name:
        return None
    raise EstimationError(f"parameter '{name}' belongs to no prior group")
```

## `prior_std(names, model, priors, nuisance=())`

Expected size per parameter; `inf` for frame and nuisance parameters.

Source code in `src/figaroh/calibration/estimation.py`

```
def prior_std(
    names: Sequence[str], model, priors: Dict[str, float], nuisance=()
) -> np.ndarray:
    """Expected size per parameter; ``inf`` for frame and nuisance parameters."""
    nuisance = set(nuisance)
    out = []
    for n in names:
        group = None if n in nuisance else prior_group(n, model)
        out.append(np.inf if group is None else float(priors[group]))
    return np.array(out)
```

## `least_squares_numeric(fun, x0, method, max_nfev)`

`scipy.optimize.least_squares` with a finite-difference Jacobian.

Gives `lm` the behaviour of SciPy >= 1.16 with every version (#361). Older ones count the calls that estimate the Jacobian in `max_nfev`, do not scale the parameters, and use steps relative to the parameter, which are lost in rounding for parameters near zero.

Source code in `src/figaroh/calibration/estimation.py`

```
def least_squares_numeric(fun, x0, method: str, max_nfev: int):
    """``scipy.optimize.least_squares`` with a finite-difference Jacobian.

    Gives ``lm`` the behaviour of SciPy >= 1.16 with every version (#361).
    Older ones count the calls that estimate the Jacobian in ``max_nfev``,
    do not scale the parameters, and use steps relative to the parameter,
    which are lost in rounding for parameters near zero.
    """
    options = {}
    if method == "lm" and _OLD_LM:
        options = {"jac": lambda x: _forward_jacobian(fun, x), "x_scale": "jac"}
    return least_squares(fun, x0, method=method, max_nfev=max_nfev, **options)
```

## `check_nuisance(J, names, nuisance, tol, where='on this data')`

Raise when the nuisance columns of `J` are dependent among themselves.

Nuisance parameters get no prior, so a direction they share would drift freely instead of being fixed by the data.

Source code in `src/figaroh/calibration/estimation.py`

```
def check_nuisance(J, names, nuisance, tol, where="on this data") -> None:
    """Raise when the nuisance columns of ``J`` are dependent among themselves.

    Nuisance parameters get no prior, so a direction they share would drift
    freely instead of being fixed by the data.
    """
    if not nuisance:
        return
    cols = [names.index(n) for n in nuisance]
    _, dependent = select_identifiable_parameters(J[:, cols], nuisance, tol=tol)
    if dependent:
        raise EstimationError(
            f"nuisance parameters are not identifiable {where}: fix a gauge "
            f"(dependent on the others: {dependent})"
        )
```

## `check_sessions(J, names, calib_config, samples=None, tol=0.0001, where='')`

Raise when a session's own postures do not determine its frames (#295).

A session needs more measured values than it has frame parameters of its own, or it says nothing about the joints and its fit cannot be checked.

Parameters:

| Name      | Type | Description                                                     | Default    |
| --------- | ---- | --------------------------------------------------------------- | ---------- |
| `J`       |      | measurement Jacobian over names, DOF-major rows of every sample | *required* |
| `samples` |      | the samples to use; all by default                              | `None`     |

Source code in `src/figaroh/calibration/estimation.py`

```
def check_sessions(J, names, calib_config, samples=None, tol=1e-4, where="") -> None:
    """Raise when a session's own postures do not determine its frames (#295).

    A session needs more measured values than it has frame parameters of its
    own, or it says nothing about the joints and its fit cannot be checked.

    Args:
        J: measurement Jacobian over ``names``, DOF-major rows of every sample
        samples: the samples to use; all by default
    """
    if not per_session_frames(calib_config):
        return
    n = calib_config["NbSample"]
    labels = posture_sessions(calib_config, n)
    samples = np.arange(n) if samples is None else np.asarray(samples)
    for s in calib_config["session_labels"]:
        own = [p for p in session_frame_names(calib_config, s) if p in names]
        idx = samples[labels[samples] == s]
        rows = _sample_rows(n, J.shape[0] // n, idx)
        dependent = []
        if len(rows) > len(own):
            Js = J[np.ix_(rows, [names.index(p) for p in own])]
            _, dependent = select_identifiable_parameters(Js, own, tol=tol)
        if own and (dependent or len(rows) <= len(own)):
            why = f"; not determined: {dependent}" if dependent else ""
            raise SessionError(
                f"session '{s}' has too few or too similar postures{where}: "
                f"{len(idx)} posture(s), {len(rows)} measured values, for the "
                f"{len(own)} parameters of its own frames "
                f"({', '.join(per_session_frames(calib_config))}){why}. Add "
                "postures or leave the session out"
            )
```

## `identifiable(calib, names, nuisance, tol)`

Drop exact dependencies on the measured postures (nuisance kept).

Returns the kept names and the measurement Jacobian over `names` (:meth:`BaseCalibration.measurement_jacobian`). Raises when the nuisance parameters are dependent among themselves (:func:`check_nuisance`).

Source code in `src/figaroh/calibration/estimation.py`

```
def identifiable(calib, names, nuisance, tol):
    """Drop exact dependencies on the measured postures (nuisance kept).

    Returns the kept names and the measurement Jacobian over ``names``
    (:meth:`BaseCalibration.measurement_jacobian`). Raises when the nuisance
    parameters are dependent among themselves (:func:`check_nuisance`).
    """
    x0 = _start(calib, names)
    J = calib.measurement_jacobian(names, x0)
    for i, name in enumerate(names):
        # normalised, a column of rounding noise would look independent
        if (
            name not in nuisance
            and _is_compliance(name)
            and np.linalg.norm(J[:, i]) < _ZERO_COMPLIANCE_COLUMN
        ):
            J[:, i] = 0.0
    check_nuisance(J, names, nuisance, tol)
    kept, _ = select_identifiable_parameters(J, names, nuisance, tol=tol)
    return kept, J
```

## `excitation_order(J, names, frames, prior, noise, k=None)`

Backward elimination by predicted standard error / expected size.

`frames` are the nuisance parameters, never removed. Returns (kept, removed in order, ratio at removal). With `k` None the elimination runs until only `frames` remain.

Source code in `src/figaroh/calibration/estimation.py`

```
def excitation_order(J, names, frames, prior, noise, k=None):
    """Backward elimination by predicted standard error / expected size.

    ``frames`` are the nuisance parameters, never removed. Returns (kept,
    removed in order, ratio at removal). With ``k`` None the elimination runs
    until only ``frames`` remain.
    """
    active = list(names)
    removed, ratios = [], []
    while True:
        cols = [names.index(n) for n in active]
        Ja = J[:, cols]
        cov = noise**2 * np.linalg.inv(Ja.T @ Ja)
        ratio = np.sqrt(np.abs(np.diag(cov))) / prior[cols]
        joint = [i for i, n in enumerate(active) if n not in frames]
        if not joint:
            break
        worst = max(joint, key=lambda i: (ratio[i], -i))
        if k is not None and ratio[worst] <= k:
            break
        removed.append(active[worst])
        ratios.append(float(ratio[worst]))
        active.pop(worst)
    return active, removed, ratios
```

## `configure_structural_loops(calib)`

Set `param_name` for `structural` with closed loops (#299).

The parameters identifiable at the measured postures, not at random ones: a random posture of the joints does not close the loops.

Source code in `src/figaroh/calibration/estimation.py`

```
def configure_structural_loops(calib) -> None:
    """Set ``param_name`` for ``structural`` with closed loops (#299).

    The parameters identifiable at the measured postures, not at random ones:
    a random posture of the joints does not close the loops.
    """
    cfg = calib.calib_config
    if not (hasattr(calib, "q_measured") and hasattr(calib, "PEE_measured")):
        raise EstimationError(
            "with closed loops the parameters are selected on the measured "
            "postures: load the data before create_param_list()"
        )
    nuisance = list(calib.nuisance_param_names())
    names = _all_names(calib, joint_candidates(calib.model, cfg), nuisance)
    for key in _BASE_MAPPING_KEYS + _NOISE_KEYS:
        cfg.pop(key, None)
    cfg["prior_weights"] = cfg["prior_noise"] = None
    kept, _ = identifiable(calib, names, nuisance, settings(cfg)["dependency_tol"])
    cfg["param_name"] = kept
    cfg["absorbed_param_name"] = [n for n in names if n not in kept]
    logger.info(
        "closed loops: %d of %d parameters are identifiable", len(kept), len(names)
    )
```

## `configure(calib)`

Set `param_name` and prior weights for a non-structural method.

The candidates are every joint parameter of the calibration level, the compliance gains with `include_non_geometric` (#293), and the calibrator's nuisance parameters (:meth:`BaseCalibration.nuisance_param_names`, by default the unknown base and tool frames), which get no prior. A calibrator with its own measurement model (not an end-effector pose) works here when it keeps this contract (#210):

- the first `len(PEE_measured)` entries of `cost_function` are the measurement residuals, laid out DOF-major (all samples of the first measured component, then the next), with no regularisation rows appended (use priors, #120); later rows are ignored;
- parameters are read by name from `calib_config["param_name"]`, which this function changes;
- :meth:`BaseCalibration.measurement_jacobian` is the derivative of the quantity measured (by default a finite difference of :meth:`BaseCalibration.get_pose_from_measure`);
- all per-sample state is `q_measured`, `PEE_measured` or an attribute named in `per_sample_attributes`, so that the cross-validation folds can slice it; `NbSample` follows the slice;
- the nuisance parameters are identifiable on the data, and on every fold's training samples for `map_cv` and `cv_subset`; otherwise :class:`EstimationError` asks for a gauge.

Source code in `src/figaroh/calibration/estimation.py`

```
def configure(calib) -> dict:
    """Set ``param_name`` and prior weights for a non-structural method.

    The candidates are every joint parameter of the calibration level, the
    compliance gains with ``include_non_geometric`` (#293), and the
    calibrator's nuisance parameters
    (:meth:`BaseCalibration.nuisance_param_names`, by default the unknown
    base and tool frames), which get no prior. A calibrator with its own
    measurement model (not an end-effector pose) works here when it keeps
    this contract (#210):

    - the first ``len(PEE_measured)`` entries of ``cost_function`` are the
      measurement residuals, laid out DOF-major (all samples of the first
      measured component, then the next), with no regularisation rows
      appended (use priors, #120); later rows are ignored;
    - parameters are read by name from ``calib_config["param_name"]``, which
      this function changes;
    - :meth:`BaseCalibration.measurement_jacobian` is the derivative of the
      quantity measured (by default a finite difference of
      :meth:`BaseCalibration.get_pose_from_measure`);
    - all per-sample state is ``q_measured``, ``PEE_measured`` or an
      attribute named in ``per_sample_attributes``, so that the
      cross-validation folds can slice it; ``NbSample`` follows the slice;
    - the nuisance parameters are identifiable on the data, and on every
      fold's training samples for ``map_cv`` and ``cv_subset``; otherwise
      :class:`EstimationError` asks for a gauge.
    """
    cfg = calib.calib_config
    est = settings(cfg)
    if cfg.get("non_geom") and COMPLIANCE not in est["priors"]:
        raise EstimationError(
            f"estimation.method '{est['method']}' with include_non_geometric "
            f"needs estimation.priors.{COMPLIANCE}: the expected size of a "
            "joint compliance, in rad/(N m) for a revolute joint and m/N for a "
            "prismatic one. It has no default because it depends on the robot"
        )
    if not (hasattr(calib, "q_measured") and hasattr(calib, "PEE_measured")):
        raise EstimationError(
            f"estimation.method '{est['method']}' selects on the measured "
            "postures: load the data before create_param_list()"
        )
    model = calib.model
    candidates = joint_candidates(model, cfg) + compliance_candidates(calib)
    nuisance = list(calib.nuisance_param_names())
    all_names = _all_names(calib, candidates, nuisance)
    cfg["param_name"] = list(all_names)
    for key in _BASE_MAPPING_KEYS + _NOISE_KEYS:
        cfg.pop(key, None)
    prior = prior_std(all_names, model, est["priors"], nuisance)
    prior_of = dict(zip(all_names, prior))

    ident, J_all = identifiable(calib, all_names, nuisance, est["dependency_tol"])
    method = est["method"]
    n_meas = len(calib.PEE_measured)
    n_comp = n_components(calib)
    rotation = _noise_rotation(calib, n_comp)
    noise, noise_source = est["noise_std"], "given"
    if est["measurement_noise"] is not None:
        noise, noise_source = physical_noise(calib), "given in m and rad"
    per_component = isinstance(noise, str) and noise == PER_COMPONENT
    per_posture = isinstance(noise, str) and noise == PER_POSTURE
    sigma = None  # one noise per component, when not one scalar
    if per_posture:
        noise = _set_posture_noise(calib)
        noise_source = "given per posture"
        sigma = np.asarray(calib.sample_noise_std, dtype=float)
        # equal postures are one noise per component
        per_posture = cfg.get("measurement_noise_std") == PER_POSTURE
        sigma = sigma if per_posture else sigma[0]
    elif not per_component and np.ndim(noise) == 1:
        sigma = np.asarray(noise, dtype=float)
        if len(sigma) != n_comp:
            raise EstimationError(
                f"estimation.noise_std has {len(sigma)} values; the "
                f"measurements have {n_comp} components per sample"
            )
        noise = _set_component_noise(cfg, sigma)
    if not (noise is None or per_component):
        cfg["measurement_noise_stated"] = noise
    dof = n_meas - len(ident)
    if (noise is None or per_component) and dof <= 0:
        raise EstimationError(
            "too few measurements to estimate the noise; set estimation.noise_std"
        )
    # the free fit feeds only the noise estimate and the excitation
    # Jacobian; skip it when neither is needed (#211)
    prelim = None
    # per-component row weights of the free fit, hence of its Jacobian
    prelim_weight = _row_weight(cfg, n_comp)
    if noise is None or per_component or method in ("excitation", "cv_subset"):
        prelim = _fit(calib, ident, max_nfev=PRELIM_MAX_NFEV)
        if not prelim.success:
            logger.warning(
                "estimation '%s': the free fit of the %d identifiable "
                "parameters did not converge (%s, %d evaluations); its noise "
                "estimate and excitation Jacobian are unreliable. Set "
                "estimation.noise_std to skip it for map and map_cv.",
                method,
                len(ident),
                prelim.message,
                prelim.nfev,
            )
    if per_component:
        # the unweighted fit lets the noisiest component pull the others'
        # residuals: estimate again after one fit weighted by the first
        # estimate (further rounds change it by well under 1%)
        sigma = component_noise(calib, prelim.fun, len(ident))
        _set_component_noise(cfg, sigma)
        if cfg.get("measurement_noise_std") is not None:
            prelim = _fit(calib, ident, max_nfev=PRELIM_MAX_NFEV)
            with _params(calib, ident):
                raw = calib.cost_function(prelim.x)
            prelim_weight = _row_weight(cfg, n_comp)
            sigma = component_noise(calib, raw, len(ident))
            for key in _NOISE_KEYS:
                cfg.pop(key, None)
        noise = _set_component_noise(cfg, sigma)
        noise_source = (
            "estimated per component (free fit of the identifiable "
            "parameters): noise plus model error"
        )
    elif noise is None:
        noise = float(np.sqrt(np.sum(prelim.fun[:n_meas] ** 2) / dof))
        noise_source = "estimated (free fit of the identifiable parameters)"
    whitened = cfg.get("measurement_noise_std") is not None
    report = {
        "method": est["method"],
        "candidates": candidates,
        "nuisance": nuisance,
        "dependent": [n for n in all_names if n not in ident],
        # one value, or one per measurement component (then whitened
        # to the smallest, ``noise_std_ref``); the range over the postures
        # is in ``noise_std_min`` and ``noise_std_max``
        "noise_std": (
            PER_POSTURE
            if per_posture
            else [float(v) for v in sigma] if whitened else noise
        ),
        "noise_source": noise_source,
        "measurement_noise": est["measurement_noise"],
        "priors": est["priors"],
        # None: the free fit did not run
        "prelim_converged": None if prelim is None else bool(prelim.success),
        "prelim_nfev": 0 if prelim is None else int(prelim.nfev),
    }
    if whitened:
        report["noise_std_ref"] = noise
        report["noise_rotated"] = rotation is not None
    if per_posture:
        report["noise_std_min"] = sigma.min(axis=0).tolist()
        report["noise_std_max"] = sigma.max(axis=0).tolist()

    def weights(names, scale=None):
        scale = scale or {}
        s = np.array(
            [
                (
                    np.inf
                    if n in nuisance
                    else prior_of[n] * scale.get(prior_group(n, model), 1.0)
                )
                for n in names
            ]
        )
        return np.where(np.isfinite(s), noise / s, 0.0)

    if method in ("map_cv", "cv_subset"):
        n = cfg["NbSample"]
        folds = _calib_folds(calib, est)
        _check_folds(J_all, all_names, nuisance, folds, n, est["dependency_tol"], cfg)
    final, w = None, None
    if method in ("excitation", "cv_subset"):
        # reweight the free fit's Jacobian to the final whitening
        ratio = _row_weight(cfg, n_comp) / prelim_weight
        J = prelim.jac[:n_meas]
        if np.any(ratio != 1.0):
            J = whiten(calib, J, sigma=1.0 / ratio, ref=1.0)
        prior_ident = np.array([prior_of[n] for n in ident])
        k = est["excitation_k"] if method == "excitation" else None
        kept, removed, ratios = excitation_order(
            J, ident, nuisance, prior_ident, noise, k
        )
        report["removal_order"] = list(zip(removed, ratios))
        if method == "excitation":
            report["excitation_k"] = est["excitation_k"]
            final = kept
        else:
            final = _choose_subset(calib, ident, removed, est, report)
    elif method == "map":
        final, w = all_names, weights(all_names)
    elif method == "map_cv":
        scale = _choose_scale(calib, all_names, weights, est, report, nuisance)
        report["prior_scale"] = scale
        final, w = all_names, weights(all_names, scale)

    cfg["param_name"] = _canonical(all_names, final)
    cfg["prior_weights"] = None if w is None else w
    cfg["prior_noise"] = None if w is None else noise
    cfg["absorbed_param_name"] = report["dependent"]
    report["param_name"] = list(cfg["param_name"])
    cfg["estimation_report"] = report
    calib.estimation_report = report
    logger.info(
        "estimation '%s': %d parameters (noise %.3g, %s)",
        method,
        len(cfg["param_name"]),
        noise,
        noise_source,
    )
    return report
```

## `compliance_summary(calib, x)`

How well the fit `x` separates each compliance gain from its offset.

A gain deflects its joint by `k * tau` and the offset by a constant, so postures with nearly the same gravity torque, or one payload, separate them poorly. One entry per fitted gain:

- `name`, `value`, `std_dev`;
- `prior`: the expected size the fit used (`None` for a free fit). A `std_dev` close to it means the data did not inform the gain;
- `offset`: the same joint's fitted offset parameter, or `None` when the selection left it out (then another parameter may stand for it);
- `correlation`: between the gain and that offset, from the fit's covariance (the posterior one for `map`), or `None`.

Source code in `src/figaroh/calibration/estimation.py`

```
def compliance_summary(calib, x) -> List[dict]:
    """How well the fit ``x`` separates each compliance gain from its offset.

    A gain deflects its joint by ``k * tau`` and the offset by a constant, so
    postures with nearly the same gravity torque, or one payload, separate
    them poorly. One entry per fitted gain:

    - ``name``, ``value``, ``std_dev``;
    - ``prior``: the expected size the fit used (``None`` for a free fit). A
      ``std_dev`` close to it means the data did not inform the gain;
    - ``offset``: the same joint's fitted offset parameter, or ``None`` when
      the selection left it out (then another parameter may stand for it);
    - ``correlation``: between the gain and that offset, from the fit's
      covariance (the posterior one for ``map``), or ``None``.
    """
    cfg = calib.calib_config
    C = getattr(calib, "_C_param", None)
    names = list(cfg["param_name"])
    weights, noise = cfg.get("prior_weights"), cfg.get("prior_noise")
    out = []
    for i, name in enumerate(names):
        if not _is_compliance(name):
            continue
        offset = _offset_of(name, names, cfg["calib_model"])
        rho = None
        if C is not None and offset is not None:
            j = names.index(offset)
            scale = np.sqrt(C[i, i] * C[j, j])
            rho = float(C[i, j] / scale) if scale > 0 else None
        out.append(
            {
                "name": name,
                "value": float(x[i]),
                "std_dev": None if C is None else float(np.sqrt(C[i, i])),
                "prior": (
                    float(noise / weights[i])
                    if weights is not None and weights[i] > 0
                    else None
                ),
                "offset": offset,
                "correlation": rho,
            }
        )
    return out
```

## `lift_structural(calib, priors=None, refine_iterations=3)`

Weighted minimum-norm lift of fitted base parameters to joint corrections.

The `structural` method estimates one representative per group of dependent joint parameters; which one is a numerical accident. Among all joint corrections that reproduce the fit, return the most plausible under the expected sizes `priors` (default: the estimation priors):

```
theta = argmin theta' P^-1 theta  subject to  M_full theta = t
```

`M_full` is the base mapping before any row was dropped; `t` holds the fitted value of every kept joint row, and 0 on the rows the base frame carries (`base_frame_row_names`) and on the rows the fit dropped (held at 0). The result does not depend on which representatives were chosen.

`M` is a first-order (structural) map, so with corrections of tens of mrad the lifted model drifts from the fit by up to ~0.1 mm. When the measured postures are available, `refine_iterations` Gauss-Newton steps then make the lifted model reproduce the fitted predictions at those postures, each step taking the smallest correction in the same prior-weighted norm.

Returns:

| Type                  | Description                                                     |
| --------------------- | --------------------------------------------------------------- |
| `(names, theta, cov)` | joint parameter names                                           |
|                       | (base_mapping_param_names), lifted values, and their covariance |
|                       | conditional on this lift (propagated from the fitted base       |
|                       | parameters; directions the data does not see have zero variance |
|                       | here, not their prior).                                         |

Source code in `src/figaroh/calibration/estimation.py`

```
def lift_structural(
    calib, priors: Optional[Dict[str, float]] = None, refine_iterations: int = 3
):
    """Weighted minimum-norm lift of fitted base parameters to joint corrections.

    The ``structural`` method estimates one representative per group of
    dependent joint parameters; which one is a numerical accident. Among all
    joint corrections that reproduce the fit, return the most plausible
    under the expected sizes ``priors`` (default: the estimation priors):

        theta = argmin theta' P^-1 theta  subject to  M_full theta = t

    ``M_full`` is the base mapping before any row was dropped; ``t`` holds
    the fitted value of every kept joint row, and 0 on the rows the base
    frame carries (``base_frame_row_names``) and on the rows the fit
    dropped (held at 0). The result does not depend on which
    representatives were chosen.

    ``M`` is a first-order (structural) map, so with corrections of tens of
    mrad the lifted model drifts from the fit by up to ~0.1 mm. When the
    measured postures are available, ``refine_iterations`` Gauss-Newton
    steps then make the lifted model reproduce the fitted predictions at
    those postures, each step taking the smallest correction in the same
    prior-weighted norm.

    Returns:
        (names, theta, cov): joint parameter names
        (``base_mapping_param_names``), lifted values, and their covariance
        conditional on this lift (propagated from the fitted base
        parameters; directions the data does not see have zero variance
        here, not their prior).
    """
    cfg = calib.calib_config
    M = np.asarray(cfg.get("base_mapping_matrix_full", cfg["base_mapping_matrix"]))
    rows_full = list(
        cfg.get("base_mapping_row_names_full", cfg["base_mapping_row_names"])
    )
    kept = list(cfg["base_mapping_row_names"])
    frame_rows = set(cfg.get("base_frame_row_names", []))
    names = list(cfg["base_mapping_param_names"])
    start, _ = cfg["base_mapping_slice"]
    x = np.asarray(calib.var_)
    C = np.asarray(calib._C_param)

    free = [
        (i, start + kept.index(r))
        for i, r in enumerate(rows_full)
        if r in kept and r not in frame_rows
    ]
    t = np.zeros(len(rows_full))
    for i, k in free:
        t[i] = x[k]

    sizes = (
        settings(cfg)["priors"] if priors is None else dict(DEFAULT_PRIORS, **priors)
    )
    P = prior_std(names, getattr(calib, "model", None), sizes) ** 2
    G = (P[:, None] * M.T) @ np.linalg.inv((M * P) @ M.T)
    theta = G @ t
    if refine_iterations and hasattr(calib, "q_measured"):
        frames = set(calib._frame_param_names())
        other = [
            n
            for n in cfg["param_name"]
            if n not in frames and not n.startswith(("d_", "offset"))
        ]
        if other:
            # e.g. contact-plane parameters: core's FK cannot evaluate the fit
            logger.info(
                "lift not refined (first order only): parameters %s are not "
                "joint or frame parameters",
                other[:3],
            )
        else:
            theta = _refine_lift(calib, names, theta, np.sqrt(P), refine_iterations)
    rows_i = [i for i, _ in free]
    var_k = [k for _, k in free]
    Gs = G[:, rows_i]
    cov = Gs @ C[np.ix_(var_k, var_k)] @ Gs.T
    return names, theta, cov
```

## config

Configuration parsing and parameter management for robot calibration.

This module handles all configuration-related functionality including:

- YAML configuration file parsing
- Unified to legacy config format conversion
- Parameter extraction and validation
- Frame and joint configuration management

## `regularization_coefficient(value)`

`coeff_regularize` from a config value; a non-zero value is an error.

The coefficient weighted `sqrt(c) * theta` rows that robot cost functions appended for every joint parameter, so a metre and a radian were penalised alike (#120). It was deprecated in 0.6.0 and removed in 1.0: `estimation.method: map` replaces it with priors of physical size per parameter group. Zero or absent is accepted and passed through.

Raises:

| Type                 | Description        |
| -------------------- | ------------------ |
| `ConfigurationError` | value is non-zero. |

Source code in `src/figaroh/calibration/config.py`

```
def regularization_coefficient(value):
    """``coeff_regularize`` from a config value; a non-zero value is an error.

    The coefficient weighted ``sqrt(c) * theta`` rows that robot cost
    functions appended for every joint parameter, so a metre and a radian
    were penalised alike (#120). It was deprecated in 0.6.0 and removed in
    1.0: ``estimation.method: map`` replaces it with priors of physical size
    per parameter group. Zero or absent is accepted and passed through.

    Raises:
        ConfigurationError: ``value`` is non-zero.
    """
    if value:
        raise ConfigurationError(
            f"regularization_coefficient ({value}) was removed in 1.0: it "
            "penalised metres and radians alike. Remove it (or set it to 0) "
            "and use estimation.method: map (priors per parameter group, "
            "docs/source/concepts/calibration_estimation.md; figaroh-plus#120)."
        )
    return value
```

## `rotation_threshold(value, measurability)`

Return `parameters.outlier_threshold_rotation` [rad], checked.

The threshold is compared with the angle of the residual rotation, which is observed only when all three rotation components are measured (figaroh-plus#296).

Parameters:

| Name            | Type | Description                                              | Default    |
| --------------- | ---- | -------------------------------------------------------- | ---------- |
| `value`         |      | Threshold in radians, or None for no attitude exclusion. | *required* |
| `measurability` |      | The six measured-component flags of a marker.            | *required* |

Returns:

| Type | Description                                    |
| ---- | ---------------------------------------------- |
|      | float or None: The threshold; None when unset. |

Raises:

| Type                 | Description                                                                      |
| -------------------- | -------------------------------------------------------------------------------- |
| `ConfigurationError` | value is not an angle between 0 and pi, or a rotation component is not measured. |

Source code in `src/figaroh/calibration/config.py`

```
def rotation_threshold(value, measurability):
    """Return ``parameters.outlier_threshold_rotation`` [rad], checked.

    The threshold is compared with the angle of the residual rotation, which
    is observed only when all three rotation components are measured
    (figaroh-plus#296).

    Args:
        value: Threshold in radians, or None for no attitude exclusion.
        measurability: The six measured-component flags of a marker.

    Returns:
        float or None: The threshold; None when unset.

    Raises:
        ConfigurationError: ``value`` is not an angle between 0 and pi, or a
            rotation component is not measured.
    """
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0.0 < value < math.pi
    ):
        raise ConfigurationError(
            "parameters.outlier_threshold_rotation must be an angle in "
            f"radians between 0 and pi, got {value!r}"
        )
    measured = sum(bool(m) for m in list(measurability)[3:6])
    if measured != 3:
        raise ConfigurationError(
            "parameters.outlier_threshold_rotation needs all three rotation "
            f"components measured, got {measured}: the angle of the residual "
            "rotation is not observed otherwise. Remove the key, or measure "
            "roll, pitch and yaw (measurements.markers[].measurable_dof)"
        )
    return float(value)
```

## `get_sup_joints(model, start_frame, end_frame)`

Get list of supporting joints between two frames in kinematic chain.

Finds all joints that contribute to relative motion between start_frame and end_frame by analyzing their support branches in the kinematic tree.

Parameters:

| Name          | Type    | Description            | Default    |
| ------------- | ------- | ---------------------- | ---------- |
| `model`       | `Model` | Robot model            | *required* |
| `start_frame` | `str`   | Name of starting frame | *required* |
| `end_frame`   | `str`   | Name of ending frame   | *required* |

Returns:

| Type | Description                                                                                                                                                                                   |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|      | list\[int\]: Joint IDs ordered from start to end frame, handling cases: 1. Branch entirely contained in another branch 2. Disjoint branches with fixed root 3. Partially overlapping branches |

Raises:

| Type         | Description                                      |
| ------------ | ------------------------------------------------ |
| `ValueError` | If end frame appears before start frame in chain |

Note

Excludes "universe" joints from returned list since they don't contribute to relative motion.

Source code in `src/figaroh/calibration/config.py`

```
def get_sup_joints(model, start_frame, end_frame):
    """Get list of supporting joints between two frames in kinematic chain.

    Finds all joints that contribute to relative motion between start_frame and
    end_frame by analyzing their support branches in the kinematic tree.

    Args:
        model (pin.Model): Robot model
        start_frame (str): Name of starting frame
        end_frame (str): Name of ending frame

    Returns:
        list[int]: Joint IDs ordered from start to end frame, handling cases:
            1. Branch entirely contained in another branch
            2. Disjoint branches with fixed root
            3. Partially overlapping branches

    Raises:
        ValueError: If end frame appears before start frame in chain

    Note:
        Excludes "universe" joints from returned list since they don't
        contribute to relative motion.
    """
    start_frameId = model.getFrameId(start_frame)
    end_frameId = model.getFrameId(end_frame)
    start_par = model.frames[start_frameId].parentJoint
    end_par = model.frames[end_frameId].parentJoint
    branch_s = model.supports[start_par].tolist()
    branch_e = model.supports[end_par].tolist()
    # remove 'universe' joint from branches
    if model.names[branch_s[0]] == "universe":
        branch_s.remove(branch_s[0])
    if model.names[branch_e[0]] == "universe":
        branch_e.remove(branch_e[0])

    # find over-lapping joints in two branches
    shared_joints = list(set(branch_s) & set(branch_e))
    # create a list of supporting joints between two frames
    list_1 = [x for x in branch_s if x not in branch_e]
    list_1.reverse()
    list_2 = [y for y in branch_e if y not in branch_s]
    # case 2: root_joint is fixed; branch_s and branch_e are separate
    if shared_joints == []:
        sup_joints = list_1 + list_2
    else:
        # case 1: branch_s is part of branch_e
        if shared_joints == branch_s:
            sup_joints = [branch_s[-1]] + list_2
        else:
            if shared_joints == branch_e:
                raise ValueError("End frame should be before start frame.")
            # case 3: there are overlapping joints between two branches
            sup_joints = list_1 + [shared_joints[-1]] + list_2
    return sup_joints
```

## `unified_to_legacy_config(robot, unified_calib_config)`

Convert unified configuration format to legacy calib_config format.

Maps the unified configuration structure to the `calib_config` dict the calibration classes consume.

Parameters:

| Name                   | Type           | Description                              | Default    |
| ---------------------- | -------------- | ---------------------------------------- | ---------- |
| `robot`                | `RobotWrapper` | Robot instance containing model and data | *required* |
| `unified_calib_config` | `dict`         | Configuration from create_task_config    | *required* |

Returns:

| Name   | Type   | Description                                   |
| ------ | ------ | --------------------------------------------- |
| `dict` | `dict` | Calibration configuration dict (calib_config) |

Raises:

| Type         | Description                                        |
| ------------ | -------------------------------------------------- |
| `KeyError`   | If required fields are missing from unified config |
| `ValueError` | If frame validation fails                          |

Example

> > > unified_config = create_task_config(robot, parsed_config, ... "calibration") legacy_config = unified_to_legacy_config(robot, unified_config)

Source code in `src/figaroh/calibration/config.py`

```
def unified_to_legacy_config(robot, unified_calib_config) -> dict:
    """Convert unified configuration format to legacy calib_config format.

    Maps the unified configuration structure to the ``calib_config`` dict the
    calibration classes consume.

    Args:
        robot (pin.RobotWrapper): Robot instance containing model and data
        unified_calib_config (dict): Configuration from create_task_config

    Returns:
        dict: Calibration configuration dict (``calib_config``)

    Raises:
        KeyError: If required fields are missing from unified config
        ValueError: If frame validation fails

    Example:
        >>> unified_config = create_task_config(robot, parsed_config,
        ...                                    "calibration")
        >>> legacy_config = unified_to_legacy_config(robot, unified_config)
    """
    # Initialize output configuration
    calib_config = {}

    # Extract unified config sections
    joints = unified_calib_config.get("joints", {})
    kinematics = unified_calib_config.get("kinematics", {})
    parameters = unified_calib_config.get("parameters", {})
    measurements = unified_calib_config.get("measurements", {})
    data = unified_calib_config.get("data", {})

    # 1. Extract basic robot information
    calib_config["robot_name"] = robot.model.name
    calib_config["q0"] = robot.q0
    calib_config["instance"] = unified_calib_config.get("instance", {})

    # 2. Extract and validate markers/measurements
    _extract_marker_info(calib_config, measurements)

    # 3. Extract and validate kinematic frames
    _extract_frame_info(calib_config, robot, kinematics)

    # 3a. Closed loops (#299), before anything assumes an open chain
    calib_config["closed_loops"] = parse_closed_loops(unified_calib_config, robot.model)

    # 4. Extract tool frame information
    _extract_tool_info(calib_config, robot, calib_config["end_frame"])

    # 5. Determine active joints
    _determine_active_joints(
        calib_config,
        robot,
        joints,
        calib_config["start_frame"],
        calib_config["end_frame"],
    )

    # 6. Extract poses
    _extract_poses(calib_config, measurements)

    # 7. Extract calibration parameters
    _extract_calibration_params(calib_config, robot, parameters)

    # 7a. Known payloads that differ between postures (#294)
    calib_config["payloads"] = parse_payload_table(
        measurements.get("payloads"), robot.model, calib_config["actJoint_idx"]
    )
    if calib_config["payloads"] and not calib_config["non_geom"]:
        logger.warning(
            "measurements.payloads has no effect without "
            "parameters.include_non_geometric"
        )
    # and frames that differ between measurement sessions (#295)
    calib_config["sessions"] = parse_sessions(measurements.get("sessions"))

    # 7b. Extract eye-hand (camera) calibration frames, if enabled
    _extract_eye_hand_params(calib_config, unified_calib_config)

    # 8. Extract data configuration
    calib_config["NbSample"] = data.get("number_of_samples", 500)
    calib_config["data_file"] = data.get("source_file")
    # held-out measurements in the same format; "" means none
    calib_config["validation_data_file"] = data.get("validation_data_file") or None
    calib_config["sample_configs_file"] = data.get("sample_configurations_file")

    return calib_config
```

## parameter

Parameter management utilities for robot calibration.

This module contains functions for creating and managing calibration parameter dictionaries, including:

- Joint offset parameters
- Geometric parameter offsets
- Base frame parameters
- End-effector marker parameters
- Frame management utilities

## `get_joint_offset(model, joint_names)`

Get dictionary of joint offset parameters.

Maps joint names to their offset parameters, handling special cases for different joint types and multiple DOF joints.

Parameters:

| Name          | Type | Description                          | Default    |
| ------------- | ---- | ------------------------------------ | ---------- |
| `model`       |      | Pinocchio robot model                | *required* |
| `joint_names` |      | List of joint names from model.names | *required* |

Returns:

| Name   | Type | Description                                                                                                     |
| ------ | ---- | --------------------------------------------------------------------------------------------------------------- |
| `dict` |      | Mapping of joint offset parameter names to initial zero values. Keys have format: "{offset_type}\_{joint_name}" |

Example

> > > offsets = get_joint_offset(robot.model, robot.model.names[1:]) print(offsets["offsetRZ_joint1"]) 0.0

Source code in `src/figaroh/calibration/parameter.py`

```
def get_joint_offset(model, joint_names):
    """Get dictionary of joint offset parameters.

    Maps joint names to their offset parameters, handling special cases for
    different joint types and multiple DOF joints.

    Args:
        model: Pinocchio robot model
        joint_names: List of joint names from model.names

    Returns:
        dict: Mapping of joint offset parameter names to initial zero values.
            Keys have format: "{offset_type}_{joint_name}"

    Example:
        >>> offsets = get_joint_offset(robot.model, robot.model.names[1:])
        >>> print(offsets["offsetRZ_joint1"])
        0.0
    """
    joint_off = []
    joint_names = list(model.names[1:])
    joints = list(model.joints[1:])
    if len(joint_names) != len(joints):
        raise ValueError(
            "Number of joint names does not match number of joints; "
            "check the imported model."
        )
    for id, joint in enumerate(joints):
        name = joint_names[id]
        shortname = joint.shortname()
        # an unaligned joint about a coordinate axis (up to sign) is named
        # after that axis; calc_updated_fkm applies the offset with the axis
        # sign, so it is q + offset (#205). A tilted axis keeps its name and
        # is refused there if it is calibrated.
        if shortname.endswith("Unaligned"):
            try:
                shortname = "JointModel" + _determine_axis_motion(joint)
            except ValueError:
                pass
        for i in range(joint.nv):
            if i > 0:
                offset_param = (
                    shortname.replace("JointModel", "offset")
                    + "{}".format(i + 1)
                    + "_"
                    + name
                )
            else:
                offset_param = shortname.replace("JointModel", "offset") + "_" + name
            joint_off.append(offset_param)

    phi_jo = [0] * len(joint_off)  # default zero values
    joint_off = dict(zip(joint_off, phi_jo))
    return joint_off
```

## `get_fullparam_offset(joint_names)`

Get dictionary of geometric parameter variations.

Creates mapping of geometric offset parameters for each joint's position and orientation.

Parameters:

| Name          | Type | Description                          | Default    |
| ------------- | ---- | ------------------------------------ | ---------- |
| `joint_names` |      | List of joint names from robot model | *required* |

Returns:

| Name   | Type | Description                                                                                                                                                                                      |
| ------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `dict` |      | Mapping of geometric parameter names to initial zero values. Keys have format: "d\_{param}\_{joint_name}" where param is: - px, py, pz: Position offsets - phix, phiy, phiz: Orientation offsets |

Example

> > > geo_params = get_fullparam_offset(robot.model.names[1:]) print(geo_params["d_px_joint1"]) 0.0

Source code in `src/figaroh/calibration/parameter.py`

```
def get_fullparam_offset(joint_names):
    """Get dictionary of geometric parameter variations.

    Creates mapping of geometric offset parameters for each joint's
    position and orientation.

    Args:
        joint_names: List of joint names from robot model

    Returns:
        dict: Mapping of geometric parameter names to initial zero values.
            Keys have format: "d_{param}_{joint_name}" where param is:
            - px, py, pz: Position offsets
            - phix, phiy, phiz: Orientation offsets

    Example:
        >>> geo_params = get_fullparam_offset(robot.model.names[1:])
        >>> print(geo_params["d_px_joint1"])
        0.0
    """
    geo_params = []

    for i in range(len(joint_names)):
        for j in FULL_PARAMTPL:
            # geo_params.append(j + ("_%d" % i))
            geo_params.append(j + "_" + joint_names[i])

    phi_gp = [0] * len(geo_params)  # default zero values
    geo_params = dict(zip(geo_params, phi_gp))
    return geo_params
```

## `base_frame_names(calib_config)`

Names of the unknown base frame: `BASE_TPL`, once per session when the base is a session frame (`base_px_<session>`, #295).

Source code in `src/figaroh/calibration/parameter.py`

```
def base_frame_names(calib_config):
    """Names of the unknown base frame: ``BASE_TPL``, once per session when
    the base is a session frame (``base_px_<session>``, #295)."""
    return [
        session_name(n, s) for s in frame_labels(calib_config, "base") for n in BASE_TPL
    ]
```

## `session_frame_names(calib_config, session)`

Names of the frame parameters that belong to `session` alone.

Source code in `src/figaroh/calibration/parameter.py`

```
def session_frame_names(calib_config, session):
    """Names of the frame parameters that belong to ``session`` alone."""
    frames = per_session_frames(calib_config)
    names = [session_name(n, session) for n in BASE_TPL] if "base" in frames else []
    return names + (_tool_names(calib_config, session) if "tool" in frames else [])
```

## `add_base_name(calib_config)`

Add base frame parameters to parameter list.

Updates calib_config["param_name"] with base frame parameters depending on calibration model type.

Parameters:

| Name           | Type | Description                                                                                                                     | Default    |
| -------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `calib_config` |      | Parameter dictionary containing: - calib_model: "full_params" or "joint_offset" - param_name: List of parameter names to update | *required* |

Side Effects

Modifies calib_config["param_name"] in place by:

- For full_params: Renames the base parameters the base frame replaces (`base_frame_absorbed_rows`, from `calculate_base_kinematics_regressor`) to the base frame parameters, and records them in `base_frame_row_names`. Without that key (a hand-built config), the first 6 structural base parameters (from `base_mapping_slice`, after any elastic `k_*` names) are renamed.
- For joint_offset: Prepends base parameters to list With one base frame per session (#295), the first session's names take these places at full_params and the others are appended: moving every base together is what replaces the first joint's placement.

Raises:

| Type         | Description                                                                                                               |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `ValueError` | At full_params, if the base frame does not replace exactly six base parameters (some of its directions are not observed). |

Source code in `src/figaroh/calibration/parameter.py`

```
def add_base_name(calib_config):
    """Add base frame parameters to parameter list.

    Updates calib_config["param_name"] with base frame parameters depending on
    calibration model type.

    Args:
        calib_config: Parameter dictionary containing:
            - calib_model: "full_params" or "joint_offset"
            - param_name: List of parameter names to update

    Side Effects:
        Modifies calib_config["param_name"] in place by:
        - For full_params: Renames the base parameters the base frame
          replaces (``base_frame_absorbed_rows``, from
          ``calculate_base_kinematics_regressor``) to the base frame
          parameters, and records them in ``base_frame_row_names``. Without
          that key (a hand-built config), the first 6 structural base
          parameters (from ``base_mapping_slice``, after any elastic
          ``k_*`` names) are renamed.
        - For joint_offset: Prepends base parameters to list
        With one base frame per session (#295), the first session's names
        take these places at full_params and the others are appended: moving
        every base together is what replaces the first joint's placement.

    Raises:
        ValueError: At full_params, if the base frame does not replace
            exactly six base parameters (some of its directions are not
            observed).
    """
    base_names = base_frame_names(calib_config)
    first, others = base_names[: len(BASE_TPL)], base_names[len(BASE_TPL) :]
    if calib_config["calib_model"] == "full_params":
        # the structural parameters start after any non-geometric names
        # (elastic k_*, #206); without them the slice starts at 0
        start, end = calib_config.get("base_mapping_slice", (0, 0))
        absorbed = calib_config.get("base_frame_absorbed_rows")
        if absorbed is None:
            calib_config["param_name"][start : start + len(BASE_TPL)] = first
            calib_config["param_name"].extend(others)
            return
        # renaming the first six by position dropped an independent
        # parameter when the selection grouped one of the first joint's
        # placement parameters with a later joint (#204)
        if len(absorbed) != len(BASE_TPL):
            raise ValueError(
                f"the base frame replaces {len(absorbed)} base parameters "
                f"({absorbed}), not {len(BASE_TPL)}: the measurements do not "
                "observe every base frame direction. Set known_baseframe."
            )
        names = calib_config["param_name"]
        for row, base_name in zip(absorbed, first):
            names[names.index(row, start, end)] = base_name
        names.extend(others)
        calib_config["base_frame_row_names"] = list(absorbed)
    elif calib_config["calib_model"] == "joint_offset":
        calib_config["param_name"] = base_names + calib_config["param_name"]
        # base_mapping_slice is positional: prepending shifts it
        if "base_mapping_slice" in calib_config:
            start, end = calib_config["base_mapping_slice"]
            calib_config["base_mapping_slice"] = (
                start + len(base_names),
                end + len(base_names),
            )
```

## `add_pee_name(calib_config)`

Add end-effector marker parameters to parameter list.

Adds parameters for each active measurement DOF of each marker.

Parameters:

| Name           | Type | Description                                                                                                                                                       | Default    |
| -------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `calib_config` |      | Parameter dictionary containing: - NbMarkers: Number of markers - measurability: List of booleans for active DOFs - param_name: List of parameter names to update | *required* |

Side Effects

Modifies calib_config["param_name"] in place by appending marker parameters in format: "{param_type}*{marker_num}", followed by "*" with one tool frame per session (#295)

Source code in `src/figaroh/calibration/parameter.py`

```
def add_pee_name(calib_config):
    """Add end-effector marker parameters to parameter list.

    Adds parameters for each active measurement DOF of each marker.

    Args:
        calib_config: Parameter dictionary containing:
            - NbMarkers: Number of markers
            - measurability: List of booleans for active DOFs
            - param_name: List of parameter names to update

    Side Effects:
        Modifies calib_config["param_name"] in place by appending marker
        parameters in format: "{param_type}_{marker_num}", followed by
        "_{session}" with one tool frame per session (#295)
    """
    calib_config["param_name"] = calib_config["param_name"] + [
        n
        for s in frame_labels(calib_config, "tool")
        for n in _tool_names(calib_config, s)
    ]
```

## `add_eemarker_frame(frame_name, p, rpy, model, data)`

Add a new frame attached to the end-effector.

Creates and adds a fixed frame to the robot model at the end-effector location, typically used for marker or tool frames.

Parameters:

| Name         | Type      | Description                                 | Default    |
| ------------ | --------- | ------------------------------------------- | ---------- |
| `frame_name` | `str`     | Name for the new frame                      | *required* |
| `p`          | `ndarray` | 3D position offset from parent frame        | *required* |
| `rpy`        | `ndarray` | Roll-pitch-yaw angles for frame orientation | *required* |
| `model`      | `Model`   | Robot model to add frame to                 | *required* |
| `data`       | `Data`    | Robot data structure                        | *required* |

Returns:

| Name  | Type | Description               |
| ----- | ---- | ------------------------- |
| `int` |      | ID of newly created frame |

Note

Currently hardcoded to attach to "arm_7_joint". This should be made configurable in future versions.

Source code in `src/figaroh/calibration/parameter.py`

```
def add_eemarker_frame(frame_name, p, rpy, model, data):
    """Add a new frame attached to the end-effector.

    Creates and adds a fixed frame to the robot model at the end-effector
    location, typically used for marker or tool frames.

    Args:
        frame_name (str): Name for the new frame
        p (ndarray): 3D position offset from parent frame
        rpy (ndarray): Roll-pitch-yaw angles for frame orientation
        model (pin.Model): Robot model to add frame to
        data (pin.Data): Robot data structure

    Returns:
        int: ID of newly created frame

    Note:
        Currently hardcoded to attach to "arm_7_joint". This should be made
        configurable in future versions.
    """
    p = np.array([0.1, 0.1, 0.1])
    R = pin.rpy.rpyToMatrix(rpy)
    frame_placement = pin.SE3(R, p)

    parent_jointId = model.getJointId("arm_7_joint")
    prev_frameId = model.getFrameId("arm_7_joint")
    ee_frame_id = model.addFrame(
        pin.Frame(
            frame_name,
            parent_jointId,
            prev_frameId,
            frame_placement,
            pin.FrameType(0),
            pin.Inertia.Zero(),
        ),
        False,
    )
    return ee_frame_id
```

## data_loader

Data loading and processing utilities for robot calibration.

This module provides functions for loading and processing calibration data from various file formats, including:

- CSV file reading for joint configurations
- Marker position/orientation data loading
- Data validation and cleanup
- Configuration vector management

## `get_idxq_from_jname(model, joint_name)`

Get index of joint in configuration vector.

Parameters:

| Name         | Type    | Description                     | Default    |
| ------------ | ------- | ------------------------------- | ---------- |
| `model`      | `Model` | Robot model                     | *required* |
| `joint_name` | `str`   | Name of joint to find index for | *required* |

Returns:

| Name  | Type | Description                              |
| ----- | ---- | ---------------------------------------- |
| `int` |      | Index of joint in configuration vector q |

Raises:

| Type         | Description                           |
| ------------ | ------------------------------------- |
| `ValueError` | If joint name does not exist in model |

Source code in `src/figaroh/calibration/data_loader.py`

```
def get_idxq_from_jname(model, joint_name):
    """Get index of joint in configuration vector.

    Args:
        model (pin.Model): Robot model
        joint_name (str): Name of joint to find index for

    Returns:
        int: Index of joint in configuration vector q

    Raises:
        ValueError: If joint name does not exist in model
    """
    if joint_name not in model.names:
        raise ValueError(f"Given joint name does not exist: {joint_name!r}")
    jointId = model.getJointId(joint_name)
    joint_idx = model.joints[jointId].idx_q
    return joint_idx
```

## `read_config_data(model, path_to_file)`

Read joint configurations from CSV file.

Parameters:

| Name           | Type    | Description                                      | Default    |
| -------------- | ------- | ------------------------------------------------ | ---------- |
| `model`        | `Model` | Robot model containing joint information         | *required* |
| `path_to_file` | `str`   | Path to CSV file containing joint configurations | *required* |

Returns:

| Name      | Type | Description                                                        |
| --------- | ---- | ------------------------------------------------------------------ |
| `ndarray` |      | Matrix of shape (n_samples, n_joints-1) containing joint positions |

Source code in `src/figaroh/calibration/data_loader.py`

```
def read_config_data(model, path_to_file):
    """Read joint configurations from CSV file.

    Args:
        model (pin.Model): Robot model containing joint information
        path_to_file (str): Path to CSV file containing joint configurations

    Returns:
        ndarray: Matrix of shape (n_samples, n_joints-1) containing joint
            positions
    """
    df = pd.read_csv(path_to_file)
    q = np.zeros([len(df), model.njoints - 1])
    for i in range(len(df)):
        for j, name in enumerate(model.names[1:].tolist()):
            jointidx = get_idxq_from_jname(model, name)
            q[i, jointidx] = df[name][i]
    return q
```

## `load_data(path_to_file, model, calib_config, del_list=[])`

Load joint configuration and marker data from CSV file.

Reads marker positions/orientations and joint configurations from a CSV file. Handles data validation, bad sample removal, and conversion to numpy arrays.

Parameters:

| Name           | Type    | Description                                                                                                                                                                                                                                                 | Default    |
| -------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `path_to_file` | `str`   | Path to CSV file containing recorded data                                                                                                                                                                                                                   | *required* |
| `model`        | `Model` | Robot model containing joint information                                                                                                                                                                                                                    | *required* |
| `calib_config` | `dict`  | Parameter dictionary containing: - NbMarkers: Number of markers to load - measurability: List indicating which DOFs are measured - actJoint_idx: List of active joint indices - config_idx: Configuration vector indices - q0: Default configuration vector | *required* |
| `del_list`     | `list`  | Indices of bad samples to remove. Defaults to [].                                                                                                                                                                                                           | `[]`       |

Returns:

| Name    | Type | Description                                                                                                                                      |
| ------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `tuple` |      | PEEm_exp (ndarray): Flattened marker measurements of shape (n_active_dofs,) q_exp (ndarray): Joint configurations of shape (n_samples, n_joints) |

Note

CSV file must contain columns:

- For each marker i: [xi, yi, zi, phixi, phiyi, phizi]
- Joint names matching model.names for active joints

Raises:

| Type       | Description                              |
| ---------- | ---------------------------------------- |
| `KeyError` | If required columns are missing from CSV |

Side Effects

- Prints joint headers
- Updates calib_config["NbSample"] with number of valid samples

Source code in `src/figaroh/calibration/data_loader.py`

```
def load_data(path_to_file, model, calib_config, del_list=[]):
    """Load joint configuration and marker data from CSV file.

    Reads marker positions/orientations and joint configurations from a CSV
    file. Handles data validation, bad sample removal, and conversion to
    numpy arrays.

    Args:
        path_to_file (str): Path to CSV file containing recorded data
        model (pin.Model): Robot model containing joint information
        calib_config (dict): Parameter dictionary containing:
            - NbMarkers: Number of markers to load
            - measurability: List indicating which DOFs are measured
            - actJoint_idx: List of active joint indices
            - config_idx: Configuration vector indices
            - q0: Default configuration vector
        del_list (list, optional): Indices of bad samples to remove.
            Defaults to [].

    Returns:
        tuple:
            - PEEm_exp (ndarray): Flattened marker measurements of shape
                (n_active_dofs,)
            - q_exp (ndarray): Joint configurations of shape
                (n_samples, n_joints)

    Note:
        CSV file must contain columns:
        - For each marker i: [xi, yi, zi, phixi, phiyi, phizi]
        - Joint names matching model.names for active joints

    Raises:
        KeyError: If required columns are missing from CSV

    Side Effects:
        - Prints joint headers
        - Updates calib_config["NbSample"] with number of valid samples
    """
    # read_csv
    df = pd.read_csv(path_to_file)

    # create headers for marker position
    PEE_headers = []
    pee_tpl = ["x", "y", "z", "phix", "phiy", "phiz"]
    for i in range(calib_config["NbMarkers"]):
        for j, state in enumerate(calib_config["measurability"]):
            if state:
                PEE_headers.extend(["{}{}".format(pee_tpl[j], i + 1)])

    # create headers for joint configurations
    joint_headers = [model.names[i] for i in calib_config["actJoint_idx"]]

    # check if all created headers present in csv file
    csv_headers = list(df.columns)
    for header in PEE_headers + joint_headers:
        if header not in csv_headers:
            logger.warning("%s does not exist in the file.", header)
            break

    # Extract marker position/location
    pose_ee = df[PEE_headers].to_numpy()

    # Extract joint configurations
    q_act = df[joint_headers].to_numpy()

    # remove bad data
    if del_list:
        pose_ee = np.delete(pose_ee, del_list, axis=0)
        q_act = np.delete(q_act, del_list, axis=0)

    # a missing (occluded) point would make every residual NaN: name the rows
    bad = ~np.isfinite(pose_ee).all(axis=1)
    if bad.any():
        rows = np.delete(np.arange(len(df)), del_list or [])[bad]
        raise ValueError(
            f"{path_to_file}: non-finite marker measurements in CSV rows "
            f"{rows.tolist()} (e.g. an occluded point); exclude them with "
            "del_list or clean the file"
        )

    # update number of data points
    calib_config["NbSample"] = q_act.shape[0]

    PEEm_exp = pose_ee.T
    PEEm_exp = PEEm_exp.flatten("C")

    q_exp = np.empty((calib_config["NbSample"], calib_config["q0"].shape[0]))
    for i in range(calib_config["NbSample"]):
        # a copy: q0 is robot.q0, which must not end up as the last sample (#125)
        config = calib_config["q0"].copy()
        config[calib_config["config_idx"]] = q_act[i, :]
        q_exp[i, :] = config

    return PEEm_exp, q_exp
```
