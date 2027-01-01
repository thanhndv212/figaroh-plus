# Copyright [2021-2026] Thanh Nguyen
# Copyright [2022-2024] [CNRS, Toward SAS]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Base class for robot dynamic parameter identification.
This module provides a generalized framework for dynamic parameter identification
that can be inherited by any robot type (TIAGo, UR10, MATE, etc.).
"""

import logging
import warnings
import os
import numpy as np
from abc import ABC, abstractmethod
import dataclasses
from datetime import datetime, timezone
from typing import Any, Dict, Optional

# FIGAROH imports
from figaroh.identification.identification_tools import (
    unified_to_legacy_identif_config,
)
from figaroh.utils.config_parser import (
    SETTINGS_LABEL,
    create_task_config,
    load_configuration,
)
from figaroh.tools.regressor import (
    build_regressor_basic,
    get_index_eliminate,
    build_regressor_reduced,
)
from figaroh.identification.identification_tools import get_standard_parameters
from figaroh.identification.parameter import (
    add_standard_additional_parameters,
    add_custom_parameters,
)
from figaroh.tools.solver import LinearSolver
from figaroh.utils.results_manager import plot_with_fallback
from figaroh.identification.reconstruction import _INERTIAL_KEYS

# Setup logger for this module
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _correlation(measured, estimated):
    """Pearson correlation of two series, NaN when it is undefined.

    Undefined means fewer than two samples or a constant series; reporting
    1.0 there (as before #264) read as a perfect fit.
    """
    measured = np.ravel(measured)
    estimated = np.ravel(estimated)
    if measured.size < 2 or measured.size != estimated.size:
        return float("nan")
    if np.ptp(measured) == 0 or np.ptp(estimated) == 0:
        return float("nan")
    return float(np.corrcoef(measured, estimated)[0, 1])


def _median_filter(x: np.ndarray, window: int) -> np.ndarray:
    """Running median that uses no sample from beyond the recording.

    ``scipy.signal.medfilt`` takes those samples as 0, which shifts the ends of
    a moving joint (#367). Here the window shrinks towards each end, and the end
    sample follows Tukey's end-point rule: the median of itself, its neighbour
    and the line through the next two. A steady motion stays exact, and a single
    outlier is still removed, also in the first or last sample.
    """
    from scipy import signal

    x = np.asarray(x, dtype=float)
    y = signal.medfilt(x, window)
    half = window // 2
    for i in range(1, half):
        y[i] = np.median(x[: 2 * i + 1])
        y[-1 - i] = np.median(x[-2 * i - 1 :])
    if half:
        y[0] = np.median([x[0], y[1], 3 * y[1] - 2 * y[2]])
        y[-1] = np.median([x[-1], y[-2], 3 * y[-2] - 2 * y[-3]])
    return y


class BaseIdentification(ABC):
    """
    Base class for robot dynamic parameter identification.

    Provides common functionality for all robots while allowing
    robot-specific implementations of key methods.
    """

    def __init__(self, robot, config_file="config/robot_config.yaml"):
        """Initialize base identification with robot model and configuration.

        Args:
            robot: Robot model loaded with FIGAROH
            config_file: Path to robot configuration YAML file
        """
        self.robot = robot
        self.model = self.robot.model
        self.data = self.robot.data

        # Load configuration initiating self.identif_config
        self.load_param(config_file)

        # Initialize attributes for identification results
        self.dynamic_regressor = None
        self.standard_parameter = None
        self.additional_parameters = None
        self.custom_parameters = None
        self.params_base = None
        self.dynamic_regressor_base = None
        self.phi_base = None
        self.rms_error = None
        self.correlation = None
        self.processed_data = None
        self.result = None
        self.num_samples = None
        self.tau_ref = None
        self.tau_identif = None
        self.tau_noised = None

        # Held-out validation dataset (separate file, never a split of the
        # training data). Populated by _load_validation_data() if
        # identif_config["validation_data_file"] is set.
        self._val_available = False
        self._val_processed_data = None
        self._val_num_samples = None

        # Data contract (#55): the TrajectoryData an adapter returned, if
        # any, its valid-sample masks, and the stage records of this run
        self.trajectory = None
        self._sample_mask = None
        self._val_trajectory = None
        self._val_sample_mask = None
        self.stages = []

        # Diagnostics captured during solve() for validation / reporting:
        # column indices eliminated by _eliminate_zero_columns() and the
        # base-column selection from the QR decomposition, both needed to
        # evaluate phi_base against a regressor built from new (held-out)
        # trajectory data.
        self._idx_eliminated = None
        self._base_indices = None
        self.selected = None
        self._decimate_used = False

        # Set default filter configuration, can be overridden in subclasses
        self.filter_config = self.identif_config.get(
            "filter_config",
            {
                "differentiation_method": "gradient",
                "filter_params": {
                    "nbutter": 4,
                    "f_butter": 2,
                    "med_fil": 5,
                    "f_sample": 100,
                },
            },
        )
        logger.info(f"{self.__class__.__name__} initialized")

    def initialize(self, truncate=None):
        self.process_data(truncate=truncate)
        self.calculate_full_regressor()
        self.initialize_standard_parameters()
        self.compute_reference_torque()

        # If a held-out validation dataset is configured, load and process
        # it now (mirrors BaseCalibration.load_data_set()). Never fails
        # initialization if validation data is missing/unavailable.
        val_data_source = self._validation_source()
        if val_data_source:
            try:
                self._load_validation_data(val_data_source)
            except Exception as e:
                if self._validation_required:
                    raise
                logger.warning(f"Validation data unavailable: {e}")

    # What the script API replaces to take data from memory (#301)
    _data_origin = ""
    _validation_required = False

    def _validation_source(self) -> Optional[str]:
        """What :meth:`load_trajectory_data` loads as held-out data."""
        return self.identif_config.get("validation_data_file")

    def solve(
        self,
        decimate=True,
        decimation_factor=10,
        zero_tolerance=0.001,
        plotting=None,
        save_results=False,
        html_report=False,
        wls=False,
        report=None,
    ):
        """Main solving method for dynamic parameter identification.

        This method implements the complete base parameter identification
        workflow including column elimination, optional decimation, QR
        decomposition, and quality metric computation.

        Args:
            decimate (bool): Whether to apply decimation to reduce data size
            decimation_factor (int): Factor for signal decimation (default: 10)
            zero_tolerance (float): Tolerance for eliminating zero columns
            plotting (bool): Whether to generate plots. Unset (``None``)
                means True with a ``FutureWarning``: from 2.0 the default
                is False.
            save_results (bool): Whether to save parameters to file
            html_report (bool): If True, also export an HTML diagnostic
                report (see :meth:`export_html_report`).
            wls (bool): If True, refine the OLS base-parameter estimate with
                iteratively-weighted least squares (Gautier, 1997) before
                computing quality metrics — see
                :meth:`_apply_weighted_least_squares`. Relative standard
                deviations from the WLS fit are stored under
                ``self.result["wls_std_deviations"]``.
            report (bool): If True, print the terminal quality report
                (:meth:`print_quality_report`). Unset (``None``) means True
                with a ``FutureWarning``: from 2.0 the default is False.

        Returns:
            ndarray: Base parameters phi_base

        Raises:
            RuntimeError: If prerequisites not met (dynamic_regressor, standard_parameter)
            ValueError: If data shapes are incompatible
            np.linalg.LinAlgError: If QR decomposition fails
        """
        from figaroh.tools._deprecation import resolve_changing_defaults

        flags = resolve_changing_defaults(
            f"{type(self).__name__}.solve",
            {"plotting": plotting, "report": report},
        )
        plotting, report = flags["plotting"], flags["report"]

        logger.info(
            f"Starting {self.__class__.__name__} dynamic parameter identification..."
        )

        # Steps 1-2: rows, regressor and active parameters of this run
        tau_processed, W_processed, active_params = self._prepare_fit(
            decimate, decimation_factor, zero_tolerance
        )

        # Step 3: Calculate base parameters
        from figaroh.tools.stages import record_stage

        try:
            results = self._calculate_base_parameters(
                tau_processed, W_processed, active_params
            )
        except Exception as e:
            record_stage(self, "fit", "failed", f"{type(e).__name__}: {e}")
            raise

        # Step 3b: Optional weighted least squares refinement
        wls_std = None
        if wls:
            phi_wls, wls_std = self._apply_weighted_least_squares()
            self.phi_base = phi_wls
            results["phi_base"] = phi_wls
            results["tau_estimated"] = self.dynamic_regressor_base @ phi_wls
            self.tau_identif = results["tau_estimated"]

        # Step 4: Store results and compute quality metrics
        self._run_finished_at = datetime.now(timezone.utc).isoformat()
        self._compute_quality_metrics()
        record_stage(
            self,
            "fit",
            "ok",
            "weighted least squares" if wls else "least squares",
            {
                "effort_rmse": (float(self.rms_error), "N·m or N (stacked joints)"),
                "rows": len(self.tau_noised),
                "base_parameters": len(self.phi_base),
            },
        )
        self._store_results(results)
        if wls_std is not None:
            self.result["wls_std_deviations"] = wls_std

        if report:
            self.print_quality_report()

        # Step 5: Optional plotting
        if plotting:
            self.plot_results()

        # Step 6: Optional parameter saving
        if save_results:
            self.save_results()

        # Step 7: Optional HTML diagnostic report
        if html_report:
            self.export_html_report()

        return self.phi_base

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

    def estimation_result(self, user_metadata: Optional[dict] = None):
        """The outcome of :meth:`solve` as a typed, unit-labelled result.

        Experimental (#302). Write it with
        :func:`figaroh.results.write_result`.

        Args:
            user_metadata: your own data, stored unchanged; JSON types only.

        Returns:
            EstimationResult: of a failed or rejected run too, then
            without values.

        Raises:
            ResultError: :meth:`solve` has not run, or a parameter has no
                known unit (see :meth:`result_parameters`).
        """
        from figaroh.results._identification import identification_result

        return identification_result(self, user_metadata)

    def _prepare_fit(self, decimate, decimation_factor, zero_tolerance):
        """Start a run and return the rows that enter its fit.

        Shared by :meth:`solve` and :meth:`solve_with_custom_solver`, so
        both fit the same rows: zero columns eliminated, decimated or not,
        masked samples left out, and only the joints of :meth:`fit_joints`.

        Returns:
            tuple: ``(tau, regressor, active_parameters)``.
        """
        self._run_started_at = datetime.now(timezone.utc).isoformat()
        self._run_finished_at = None
        self._decimate_used = decimate

        self._validate_prerequisites()

        # Step 1: Eliminate zero columns
        regressor_reduced, active_params = self._eliminate_zero_columns(zero_tolerance)

        # Step 2: Apply decimation if requested
        if decimate:
            tau_processed, W_processed = self._apply_decimation(
                regressor_reduced, decimation_factor
            )
        else:
            tau_processed, W_processed = self._prepare_undecimated_data(
                regressor_reduced
            )

        # Step 2b: leave out masked samples (after filtering/decimation)
        tau_processed, W_processed = self._mask_rows(
            tau_processed, W_processed, decimation_factor if decimate else 1
        )

        # Step 2c: keep only the joints whose effort enters the fit
        tau_processed, W_processed = self._select_fit_rows(tau_processed, W_processed)

        self._reset_solve_state(tau_processed, W_processed, active_params)
        return tau_processed, W_processed, active_params

    def _reset_solve_state(self, tau, W, active_params):
        """Start a solve: keep its rows, drop what an earlier solve left.

        The rows are kept for the optional physical_fit stage (#61). The
        weights, reconstruction, physical fit, selection and the ``export``
        stage record belong to the previous solve and no longer apply.
        """
        from figaroh.tools.stages import drop_stage

        self._solve_tau = tau
        self._solve_W = W
        self._solve_active = active_params
        self._wls_row_weight = None
        self._recon_result = None
        self._physical_fit = None
        self.selected = None
        drop_stage(self, "export")

    def solve_with_custom_solver(
        self,
        method="lstsq",
        regularization=None,
        alpha=0.0,
        constraints=None,
        bounds=None,
        decimate=False,
        decimation_factor=10,
        zero_tolerance=0.001,
        plotting=False,
        save_results=False,
        **solver_kwargs,
    ):
        """
        Alternative solving method using advanced linear solver.

        This method provides more flexibility than the default QR-based
        solve(), offering multiple solving methods, regularization, and
        constraints.

        Args:
            method (str): Solving method ('lstsq', 'ridge', 'lasso',
                'constrained', etc.)
            regularization (str): Optional check on the penalty the method
                applies ('l1', 'l2', 'elastic_net'); the method selects it
            alpha (float): Regularization strength (ridge, lasso,
                elastic_net, tikhonov)
            constraints (dict): Linear constraints ('constrained')
            bounds (tuple): Box constraints on parameters ('constrained')
            decimate (bool): Whether to apply decimation
            decimation_factor (int): Decimation factor if decimate=True
            zero_tolerance (float): Tolerance for eliminating zero columns
            plotting (bool): Whether to generate plots
            save_results (bool): Whether to save parameters to file
            **solver_kwargs: Additional arguments for LinearSolver

        Returns:
            ndarray: Identified base parameters

        Raises:
            ValueError: If an option is given that the method does not use
            RuntimeError: If the constrained solve does not converge

        Example:
            >>> # Ridge regression with L2 regularization
            >>> phi = identification.solve_with_custom_solver(
            ...     method='ridge', alpha=0.01)

            >>> # Constrained optimization with physical bounds
            >>> bounds = [(0, 100) for _ in range(n_params)]
            >>> phi = identification.solve_with_custom_solver(
            ...     method='constrained', bounds=bounds)
        """
        logger.info(
            f"Starting {self.__class__.__name__} identification "
            f"with custom solver..."
        )

        from figaroh.tools.stages import record_stage

        # Built first: an option the method does not use is refused before
        # the previous run's state is touched
        solver = LinearSolver(
            method=method,
            regularization=regularization,
            alpha=alpha,
            constraints=constraints,
            bounds=bounds,
            verbose=True,
            **solver_kwargs,
        )

        # Steps 1-2: the same rows as solve()
        tau_processed, W_processed, active_params = self._prepare_fit(
            decimate, decimation_factor, zero_tolerance
        )

        # Step 3: the base regressor of solve(), fitted by the chosen method
        try:
            results = self._calculate_base_parameters(
                tau_processed, W_processed, active_params
            )
            W_base = results["base_regressor"]
            phi_base = np.asarray(solver.solve(W_base, tau_processed))
        except Exception as e:
            record_stage(self, "fit", "failed", f"{type(e).__name__}: {e}")
            raise

        self.phi_base = phi_base
        self.tau_identif = W_base @ phi_base
        results.update(
            phi_base=phi_base,
            base_param_dict=dict(zip(results["base_param_dict"], phi_base)),
            tau_estimated=self.tau_identif,
            solver_info=solver.solver_info,
            solver_method=method,
            regularization=regularization,
            alpha=alpha,
        )

        # Step 4: Compute quality metrics and store
        self._run_finished_at = datetime.now(timezone.utc).isoformat()
        self._compute_quality_metrics()
        record_stage(
            self,
            "fit",
            "ok",
            f"custom solver: {method}",
            {
                "effort_rmse": (float(self.rms_error), "N·m or N (stacked joints)"),
                "rows": len(self.tau_noised),
                "base_parameters": len(self.phi_base),
            },
        )
        self._store_results(results)
        self.result["solver_method"] = method
        self.result["solver_info"] = solver.solver_info

        # Step 5: Optional plotting
        if plotting:
            self.plot_results()

        # Step 6: Optional parameter saving
        if save_results:
            self.save_results()

        logger.info(f"  RMSE: {self.rms_error:.6f}")
        logger.info(f"  Correlation: {self.correlation:.6f}")

        return self.phi_base

    def load_param(self, config_file, setting_type="identification"):
        """Load the identification parameters from the yaml file.

        A dictionary with the content of the file is accepted too (#301).

        Only the unified configuration format is supported; a legacy flat
        config raises an error naming ``figaroh.utils.config_migration``.

        Args:
            config_file (str): Path to a unified configuration file
            setting_type (str): Configuration section to load
        """
        given = isinstance(config_file, dict)
        label = SETTINGS_LABEL if given else config_file
        self._config_file_path = None if given else config_file
        try:
            logger.info(f"Loading config from {label}")
            unified_config = load_configuration(config_file)
            unified_identif_config = create_task_config(
                self.robot, unified_config, setting_type
            )
            # Convert unified format to the identif_config dict
            self.identif_config = unified_to_legacy_identif_config(
                self.robot, unified_identif_config
            )
        except Exception as e:
            logger.error(f"Error loading config {label}: {e}")
            raise

    @abstractmethod
    def load_trajectory_data(self, data_source: str = None):
        """Load and process CSV data.

        This method must be implemented by robot-specific subclasses
        to handle their specific data formats and file structures.

        Args:
            data_source: Optional override identifying an alternate dataset
                to load instead of the class's normal training data (e.g.
                a directory holding a held-out validation trajectory with
                the same file layout/naming as the training data). When
                ``None`` (default), the subclass loads its usual training
                data exactly as before. Passed through from
                ``identif_config["validation_data_file"]`` by
                :meth:`_load_validation_data`.

        Returns:
            dict: Dictionary with keys 'timestamps', 'positions',
            'velocities', 'accelerations', 'torques' (numpy arrays;
            'velocities'/'accelerations' may be None to be derived by
            differentiation).
        """
        pass

    def process_data(self, truncate=None):
        """Load and process data"""
        # Set default filter configuration
        filter_config = self.filter_config

        # load raw data: the legacy dict, or a TrajectoryData (#55)
        self.raw_data = self._adopt_trajectory(self.load_trajectory_data())

        # Truncate data if truncation indices are provided
        self.raw_data = self._truncate_data(self.raw_data, truncate)
        self._sample_mask = self._trajectory_mask(self.trajectory, truncate)

        # Apply filtering and differentiation kinematics data
        self.process_kinematics_data(filter_config)

        # Process joint torque data
        self.processed_data["torques"] = self.process_torque_data()

        # Update sample count to ensure consistency
        self.num_samples = self.processed_data["positions"].shape[0]

        # Build full configuration
        self._build_full_configuration()
        self._record_data_stage()

    def _adopt_trajectory(self, data, attr="trajectory"):
        """Accept a :class:`~figaroh.data.trajectory.TrajectoryData` (#55).

        Returns the legacy dict the pipeline works on; a legacy dict passes
        through. A ``TrajectoryData`` must hold joint effort already
        (``TrajectoryData.converted`` applies known constants): it is
        checked against the model, and a subclass that also overrides
        :meth:`process_torque_data` is refused, since its conversion would
        not be recorded. No drive-gain parameter exists in the
        identification model yet, so drive-side efforts (currents, motor
        torques, load fractions) are refused.
        """
        from figaroh.data.trajectory import TrajectoryData

        if not isinstance(data, TrajectoryData):
            setattr(self, attr, None)
            return data
        if type(self).process_torque_data is not BaseIdentification.process_torque_data:
            raise TypeError(
                f"{type(self).__name__} returns a TrajectoryData and overrides "
                "process_torque_data(); convert the effort in "
                "load_trajectory_data() with TrajectoryData.converted() so the "
                "conversion is recorded"
            )
        active = self.identif_config.get("active_joints")
        if active and list(active) != list(data.joint_names):
            raise ValueError(
                f"TrajectoryData joint order {list(data.joint_names)} differs "
                f"from active_joints {list(active)}"
            )
        data.check_effort(self.model)
        setattr(self, attr, data)
        return data.to_legacy()

    @staticmethod
    def _trajectory_mask(trajectory, truncate=None):
        """The valid-sample mask, truncated like the data; None if all valid."""
        if trajectory is None:
            return None
        mask = trajectory.mask
        if truncate is not None:
            mask = mask[truncate[0] : truncate[1]]
        return None if mask.all() else mask

    def _record_data_stage(self):
        from figaroh.tools.stages import record_stage

        mask = getattr(self, "_sample_mask", None)
        trajectory = getattr(self, "trajectory", None)
        metrics = {
            "samples": self.num_samples,
            "masked_samples": 0 if mask is None else int((~mask).sum()),
        }
        reason = "legacy dict"
        if trajectory is not None:
            kinds = sorted(set(trajectory.effort_kind))
            reason = (
                f"TrajectoryData{self._data_origin}, clock {trajectory.clock}, "
                f"effort {kinds}"
            )
            if trajectory.effort_conversion:
                reason += f" ({trajectory.effort_conversion})"
        record_stage(self, "data", "ok", reason, metrics)

    def _mask_rows(self, tau, regressor, factor=1):
        """Drop the rows of masked samples, after filtering (#55).

        Filtering and differentiation ran on the full recorded signal; only
        here, where regressor rows are built, are masked samples left out.
        With decimation (``factor``), decimated sample ``k`` is sample
        ``k * factor`` (``scipy.signal.decimate`` filters, then keeps every
        ``factor``-th sample), used only if that sample is valid.
        """
        mask = getattr(self, "_sample_mask", None)
        if mask is None:
            return tau, regressor
        kept = mask[::factor]
        n_active = len(self.identif_config["act_idxv"])
        if len(tau) != n_active * len(kept) or regressor.shape[0] != len(tau):
            raise ValueError(
                f"cannot apply the sample mask: {len(tau)} rows for "
                f"{n_active} joints x {len(kept)} samples"
            )
        rows = np.tile(kept, n_active)
        return tau[rows], regressor[rows]

    def fit_joints(self):
        """Active joints whose effort rows enter the fit, in active order.

        ``identif_config["torque_fit_joints"]`` names them; by default every
        active joint. The other active joints keep their kinematics in the
        regressor (their motion still loads the fitted joints) but their
        measured effort is neither fitted nor scored: use it for joints whose
        effort signal is not trusted (unknown force constant, quantised).
        """
        active = list(self.identif_config.get("active_joints", []))
        chosen = self.identif_config.get("torque_fit_joints")
        if chosen is None:
            return active
        unknown = [j for j in chosen if j not in active]
        if unknown:
            raise ValueError(
                f"torque_fit_joints {unknown} are not active joints {active}"
            )
        if not chosen:
            raise ValueError("torque_fit_joints is empty: nothing to fit")
        return [j for j in active if j in chosen]

    def _fit_blocks(self):
        """Positions of the fitted joints' row blocks, in active order."""
        active = list(self.identif_config.get("active_joints", []))
        n_active = len(self.identif_config["act_idxv"])
        if self.identif_config.get("torque_fit_joints") is None:
            return list(range(n_active))
        fit = set(self.fit_joints())
        return [i for i, j in enumerate(active) if j in fit]

    def _select_fit_rows(self, tau, regressor):
        """Keep the joint-major row blocks of :meth:`fit_joints`."""
        n_active = len(self.identif_config["act_idxv"])
        blocks = self._fit_blocks()
        if len(blocks) == n_active:
            return tau, regressor
        n = len(tau) // n_active
        rows = np.concatenate([np.arange(i * n, (i + 1) * n) for i in blocks])
        return tau[rows], regressor[rows]

    def calculate_full_regressor(self):
        """Build regressor matrix, compute pre-identified values of standard
        parameters, compute joint torques based on pre-identified standard
        parameters."""
        # Build full regressor matrix
        self.dynamic_regressor = build_regressor_basic(
            self.robot,
            self.processed_data["positions"],
            self.processed_data["velocities"],
            self.processed_data["accelerations"],
            self.identif_config,
        )

    def initialize_standard_parameters(
        self,
    ):
        """Initialize standard parameters for the robot."""

        # Compute standard parameters
        self.standard_parameter = get_standard_parameters(
            self.model, self.identif_config
        )

        # additional parameters can be added in robot-specific subclass
        if (
            self.identif_config.get("has_friction", False)
            or self.identif_config.get("has_actuator_inertia", False)
            or self.identif_config.get("has_joint_offset", False)
        ):
            self.additional_parameters = add_standard_additional_parameters(
                self.model, self.identif_config
            )
            self.standard_parameter.update(self.additional_parameters)

        # Add custom parameters specific to the robot
        if self.identif_config.get("has_custom_parameters", False):
            self.custom_parameters = add_custom_parameters(
                self.model, self.identif_config.get("custom_parameters", {})
            )
            self.standard_parameter.update(self.custom_parameters)

        # Convert all string values to floats in the standard_parameter dict
        for key, value in self.standard_parameter.items():
            if isinstance(value, str):
                self.standard_parameter[key] = float(value)

    def compute_reference_torque(self):
        """Compute reference joint torques based on standard parameters and dynamic regressor."""

        # joint torque estimated from p,v,a with std params
        phi_ref = np.array(list(self.standard_parameter.values()))
        tau_ref = np.dot(self.dynamic_regressor, phi_ref)

        # keep the active joints' blocks (not the first n_active blocks)
        self.tau_ref = self._take_active_joint_rows(tau_ref, self.num_samples)

    def _active_joint_rows(self, n_samples):
        """Row slices of the active joints in a full-model regressor.

        The regressor built by :mod:`figaroh.tools.regressor` is joint-major
        over every model joint: joint ``j`` occupies rows
        ``[j * n_samples, (j + 1) * n_samples)``. The active joints are in
        general neither all the joints nor the first ones (TIAGo identifies
        torso and arm out of many more), so the active rows are these
        slices, in ``act_idxv`` order, and never ``[:n_active * n_samples]``.

        Args:
            n_samples: Samples per joint in the regressor being indexed.

        Returns:
            list[slice]: One slice per active joint, in ``act_idxv`` order.
        """
        return [
            slice(idx * n_samples, (idx + 1) * n_samples)
            for idx in self.identif_config["act_idxv"]
        ]

    def _take_active_joint_rows(self, array, n_samples):
        """Active joints' rows of a full-model joint-major vector or matrix."""
        return np.concatenate(
            [array[rows] for rows in self._active_joint_rows(n_samples)]
        )

    def _load_validation_data(self, data_source: str):
        """Load and process a held-out validation trajectory.

        Unlike a train/validation split of one dataset, this loads a
        genuinely separate dataset — mirrors
        :meth:`BaseCalibration._load_validation_data`. Reuses the exact
        same per-robot loading/filtering/torque-processing pipeline as
        training data (via polymorphic dispatch to
        ``process_kinematics_data`` / ``process_torque_data``), so any
        robot-specific overrides (motor-to-joint conversion, torque
        scaling, etc.) apply identically to the validation set.

        Args:
            data_source: Passed through to :meth:`load_trajectory_data` as
                its ``data_source`` override — e.g. a directory holding
                validation CSVs with the same naming convention as the
                training data.

        Side Effects:
            - Sets self._val_processed_data / self._val_num_samples
            - Sets self._val_available = True
        """
        # Save training state so validation loading can reuse the same
        # instance methods without disturbing the training data already
        # held in self.raw_data / self.processed_data / self.num_samples.
        orig_raw_data = self.raw_data
        orig_processed_data = self.processed_data
        orig_num_samples = self.num_samples

        try:
            self.raw_data = self._adopt_trajectory(
                self.load_trajectory_data(data_source=data_source),
                attr="_val_trajectory",
            )
            self._val_sample_mask = self._trajectory_mask(self._val_trajectory)
            self.raw_data = self._truncate_data(self.raw_data, None)
            self.process_kinematics_data(self.filter_config)
            self.processed_data["torques"] = self.process_torque_data()
            self.num_samples = self.processed_data["positions"].shape[0]
            self._build_full_configuration()

            self._val_processed_data = self.processed_data
            self._val_num_samples = self.num_samples
            self._val_available = True
        finally:
            self.raw_data = orig_raw_data
            self.processed_data = orig_processed_data
            self.num_samples = orig_num_samples

    def _compute_validation_metrics(self):
        """Compute torque-prediction validation metrics on held-out data.

        Evaluates both the pre-identification standard/CAD parameters
        ("nominal") and the identified base parameters ("identified")
        against measured torques on a dataset never used for fitting —
        mirrors :meth:`BaseCalibration._compute_validation_metrics`.

        Returns:
            Dict with validation metrics, or None if solve() has not
            been run yet. When no separate validation set was
            configured (or it failed to load), this falls back to
            evaluating against the identification data itself so a
            V&V report can still be produced — a warning is logged and
            ``"validation_source"`` in the returned dict is set to
            ``"identification_data_fallback"`` so callers/report
            renderers can flag it as not an independent test.
        """
        if self._idx_eliminated is None or self._base_indices is None:
            return None

        from figaroh.tools.stages import record_stage

        if getattr(self, "_val_available", False):
            val_processed_data = self._val_processed_data
            n_val = self._val_num_samples
            validation_source = "validation_data"
            val_mask = getattr(self, "_val_sample_mask", None)
        else:
            logger.warning(
                "No separate validation data available "
                "(validation_data_file not configured or failed to "
                "load); falling back to identification data for "
                "validation metrics. These results are NOT an "
                "independent generalization test."
            )
            val_processed_data = self.processed_data
            n_val = self.num_samples
            validation_source = "identification_data_fallback"
            val_mask = getattr(self, "_sample_mask", None)

        q_val = val_processed_data["positions"]
        dq_val = val_processed_data["velocities"]
        ddq_val = val_processed_data["accelerations"]

        W_val_full = build_regressor_basic(
            self.robot, q_val, dq_val, ddq_val, self.identif_config
        )
        W_val_reduced = build_regressor_reduced(W_val_full, self._idx_eliminated)
        W_val_base = W_val_reduced[:, self._base_indices]

        act_idxv = self.identif_config["act_idxv"]
        n_active = len(act_idxv)
        n_rows = n_active * n_val

        def _select_active_joint_rows(vec: np.ndarray) -> np.ndarray:
            return self._take_active_joint_rows(vec, n_val)

        phi_std_vec = np.array(list(self.standard_parameter.values()))
        tau_val_nominal = _select_active_joint_rows(W_val_full @ phi_std_vec)
        sel = getattr(self, "selected", None)
        if sel is not None and sel.accepted:
            tau_val_identif = _select_active_joint_rows(sel.predict(W_val_full))
        else:
            tau_val_identif = _select_active_joint_rows(W_val_base @ self.phi_base)

        # Joint-major, matching the regressor's row convention (block j
        # occupies rows [j*n_val:(j+1)*n_val]) — torques columns are
        # already restricted to active joints in act_idxv order.
        tau_val_measured = np.asarray(val_processed_data["torques"]).T.flatten()[
            :n_rows
        ]

        # only the fitted joints' effort is scored; the others' measured
        # effort is not trusted (torque_fit_joints)
        blocks = self._fit_blocks()
        if len(blocks) != n_active:

            def _fitted(vec):
                return np.concatenate(
                    [vec[i * n_val : (i + 1) * n_val] for i in blocks]
                )

            tau_val_nominal = _fitted(tau_val_nominal)
            tau_val_identif = _fitted(tau_val_identif)
            tau_val_measured = _fitted(tau_val_measured)
            n_active = len(blocks)
            n_rows = n_active * n_val

        # masked samples are left out of the statistics (#55); the
        # per-joint series below keep every sample for plotting
        rows = (
            np.tile(val_mask, n_active)
            if val_mask is not None
            else np.ones(n_rows, bool)
        )

        def _stats(estimated):
            residuals = (tau_val_measured - estimated)[rows]
            return {
                "rmse": float(np.sqrt(np.mean(residuals**2))),
                "max": float(np.max(np.abs(residuals))),
                "mean": float(np.mean(np.abs(residuals))),
            }

        nominal_stats = _stats(tau_val_nominal)
        identif_stats = _stats(tau_val_identif)

        def _improvement(before, after):
            # Undefined without a nominal error to improve on.
            if before > 0:
                return (before - after) / before * 100
            return float("nan")

        correlation = _correlation(tau_val_measured[rows], tau_val_identif[rows])

        # Per-joint raw torque series (joint-major blocks of size n_val,
        # same convention as _compute_per_joint_stats) — feeds verify()'s
        # before/after `series` export (Step 3, Feature 6 Phase A).
        fit_names = self.fit_joints()
        joint_names = [
            fit_names[i] if i < len(fit_names) else f"joint_{i}"
            for i in range(n_active)
        ]

        def _per_joint(arr):
            return {
                joint_names[i]: arr[i * n_val : (i + 1) * n_val].tolist()
                for i in range(n_active)
            }

        # Per joint, in that joint's unit (#103): pooled numbers mix N and
        # N·m and are dominated by the largest torques (gravity). A joint
        # whose held-out RMSE is not below the std of its measured effort
        # is predicted no better than by a constant.
        per_joint_metrics = {}
        unpredictable = []
        z_measured, z_identified = [], []
        keep = val_mask if val_mask is not None else np.ones(n_val, bool)
        for i, name in enumerate(joint_names):
            sl = slice(i * n_val, (i + 1) * n_val)
            meas = tau_val_measured[sl][keep]
            ident = tau_val_identif[sl][keep]
            nom = tau_val_nominal[sl][keep]
            std = float(np.std(meas))
            rmse_id = float(np.sqrt(np.mean((meas - ident) ** 2)))
            rmse_nom = float(np.sqrt(np.mean((meas - nom) ** 2)))
            predictive = bool(rmse_id < std)
            if not predictive:
                unpredictable.append(name)
            unit = ""
            if self.model.existJointName(name):
                short = self.model.joints[self.model.getJointId(name)].shortname()
                if "Planar" in short:
                    unit = "N, N·m"
                elif short.startswith("JointModelP"):  # PX/PY/PZ/Unaligned
                    unit = "N"
                else:
                    unit = "N·m"
            per_joint_metrics[name] = {
                "unit": unit,
                "rmse_identified": rmse_id,
                "rmse_nominal": rmse_nom,
                "std_measured": std,
                "nrmse": rmse_id / std if std > 0 else float("inf"),
                "r2": 1.0 - rmse_id**2 / std**2 if std > 0 else float("-inf"),
                "predictive": predictive,
            }
            if std > 0:
                z_measured.append((meas - meas.mean()) / std)
                z_identified.append((ident - meas.mean()) / std)
        # correlation of per-joint standardised signals: every joint counts
        # alike, whatever its unit or torque range
        correlation_normalised = float("nan")
        if z_measured and sum(len(z) for z in z_measured) > 1:
            correlation_normalised = float(
                np.corrcoef(np.concatenate(z_measured), np.concatenate(z_identified))[
                    0, 1
                ]
            )

        n_used = n_val if val_mask is None else int(val_mask.sum())
        metrics = {
            "effort_rmse": (identif_stats["rmse"], "N·m or N"),
            "samples": n_used,
        }
        if validation_source == "validation_data":
            record_stage(self, "validation", "ok", "held-out trajectory", metrics)
        else:
            record_stage(
                self,
                "validation",
                "fallback",
                "no held-out data: evaluated on the identification data, "
                "not an independent test",
                metrics,
            )
        extra = {}
        if sel is not None:
            # stage whose numbers are in the identified series; a rejected
            # selection leaves the fit's under the legacy keys
            extra = {"estimate_stage": sel.stage if sel.accepted else "fit"}
            if sel.accepted and sel.stage == "physical_fit":
                extra["estimate_method"] = sel.effective_method
        not_fitted = [
            j
            for j in self.identif_config.get("active_joints", [])
            if j not in fit_names
        ]
        if not_fitted:
            # their effort was neither fitted nor scored (torque_fit_joints)
            extra["not_fitted_joints"] = not_fitted
        return {
            **extra,
            "n_val_samples": n_used,
            "validation_source": validation_source,
            "rmse_nominal": nominal_stats["rmse"],
            "rmse_identified": identif_stats["rmse"],
            "max_nominal": nominal_stats["max"],
            "max_identified": identif_stats["max"],
            "improvement_pct": _improvement(
                nominal_stats["rmse"], identif_stats["rmse"]
            ),
            # pooled over joints and units, kept for existing readers; the
            # verdict uses correlation_normalised (#103)
            "correlation": correlation,
            "correlation_normalised": correlation_normalised,
            "per_joint": per_joint_metrics,
            "unpredictable_joints": unpredictable,
            "joint_names": joint_names,
            "tau_nominal_per_joint": _per_joint(tau_val_nominal),
            "tau_identified_per_joint": _per_joint(tau_val_identif),
            "tau_measured_per_joint": _per_joint(tau_val_measured),
        }

    def _apply_filters(self, *signals, nbutter=4, f_butter=2, med_fil=5, f_sample=100):
        """Apply median and lowpass filters to any number of signals.

        Args:
            *signals: Variable number of signal arrays to filter
            nbutter (int): Butterworth filter order (default: 4)
            f_butter (float): Cutoff frequency in Hz (default: 2)
            med_fil (int): Median filter window size (default: 5)
            f_sample (float): Sampling frequency in Hz (default: 100)

        Returns:
            tuple: Filtered signals in the same order as input
        """
        from scipy import signal

        # Design Butterworth filter coefficients
        b1, b2 = signal.butter(nbutter, f_butter / (f_sample / 2), "low")

        filtered_signals = []

        for sig in signals:
            if sig is None:
                filtered_signals.append(None)
                continue

            # Ensure signal is 2D array
            if sig.ndim == 1:
                sig = sig.reshape(-1, 1)

            sig_filtered = np.zeros(sig.shape)

            # Apply filters to each column (joint/channel)
            for j in range(sig.shape[1]):
                # Apply median filter first
                sig_med = _median_filter(sig[:, j], med_fil)

                # Apply Butterworth lowpass filter
                sig_filtered[:, j] = signal.filtfilt(
                    b1,
                    b2,
                    sig_med,
                    padtype="odd",
                    padlen=3 * (max(len(b1), len(b2)) - 1),
                )

            filtered_signals.append(sig_filtered)

        # Return single array if only one signal, otherwise tuple
        if len(filtered_signals) == 1:
            return filtered_signals[0]
        return tuple(filtered_signals)

    def _differentiate_signal(self, time_vector, signal, method="gradient"):
        """Compute first derivative of a time series signal.

        Args:
            time_vector (ndarray): Time stamps corresponding to signal samples
            signal (ndarray): Signal to differentiate (1D or 2D array)
            method (str): Differentiation method ('gradient', 'forward', 'backward', 'central')

        Returns:
            ndarray: First derivative of the signal with same shape as input

        Raises:
            ValueError: If time_vector and signal have incompatible shapes
            ValueError: If method is not supported
        """
        # Validate inputs
        if signal.shape[0] != time_vector.shape[0]:
            raise ValueError(
                f"Time vector length {time_vector.shape[0]} "
                f"doesn't match signal length {signal.shape[0]}"
            )

        # Ensure signal is 2D
        if signal.ndim == 1:
            signal = signal.reshape(-1, 1)
            squeeze_output = True
        else:
            squeeze_output = False

        # Handle time vector shape (extract first column if 2D)
        if time_vector.ndim == 2:
            t = time_vector[:, 0]
        else:
            t = time_vector

        # Initialize output array
        derivative = np.zeros_like(signal)

        # Apply differentiation method to each column
        for j in range(signal.shape[1]):
            sig_col = signal[:, j]

            if method == "gradient":
                # Use numpy gradient (handles edge cases automatically)
                derivative[:, j] = np.gradient(sig_col, t)

            elif method == "forward":
                # Forward difference: df/dt ≈ (f[i+1] - f[i]) / (t[i+1] - t[i])
                derivative[:-1, j] = np.diff(sig_col) / np.diff(t)
                # Extrapolate last point
                derivative[-1, j] = derivative[-2, j]

            elif method == "backward":
                # Backward difference: df/dt ≈ (f[i] - f[i-1]) / (t[i] - t[i-1])
                derivative[1:, j] = np.diff(sig_col) / np.diff(t)
                # Extrapolate first point
                derivative[0, j] = derivative[1, j]

            elif method == "central":
                # Central difference: df/dt ≈ (f[i+1] - f[i-1]) / (t[i+1] - t[i-1])
                derivative[1:-1, j] = (sig_col[2:] - sig_col[:-2]) / (t[2:] - t[:-2])
                # Handle boundary conditions
                derivative[0, j] = (sig_col[1] - sig_col[0]) / (t[1] - t[0])
                derivative[-1, j] = (sig_col[-1] - sig_col[-2]) / (t[-1] - t[-2])

            else:
                raise ValueError(
                    f"Unsupported differentiation method: {method}. "
                    f"Use 'gradient', 'forward', 'backward', or 'central'"
                )

        # Return with original dimensionality
        if squeeze_output:
            return derivative.squeeze()
        return derivative

    def _build_full_configuration(self):
        """Build full configuration arrays for position, velocity, acceleration.

        This method expands the active joint data to full robot configuration
        by filling in default values for inactive joints. Uses vectorized
        operations for optimal performance.
        """
        # Validate required data
        required_keys = ["positions", "velocities", "accelerations"]
        for key in required_keys:
            if key not in self.processed_data or self.processed_data[key] is None:
                raise ValueError(f"Missing required data: {key}")

        # Get active joint data
        q_active = self.processed_data["positions"]
        dq_active = self.processed_data["velocities"]
        ddq_active = self.processed_data["accelerations"]

        # Create full configuration arrays efficiently
        config_data = [
            (q_active, np.zeros_like(self.robot.q0), self.identif_config["act_idxq"]),
            (dq_active, np.zeros_like(self.robot.v0), self.identif_config["act_idxv"]),
            (ddq_active, np.zeros_like(self.robot.v0), self.identif_config["act_idxv"]),
        ]

        full_configs = []
        for active_data, default_config, active_indices in config_data:
            # Initialize with defaults
            full_config = np.tile(default_config, (self.num_samples, 1))
            # Fill active joints
            full_config[:, active_indices] = active_data
            full_configs.append(full_config)

        # Update processed data efficiently
        config_keys = ["positions", "velocities", "accelerations"]
        self.processed_data.update(dict(zip(config_keys, full_configs)))

    def _truncate_data(self, data_dict, truncate=None):
        """Truncate data arrays based on provided indices.

        Args:
            data_dict (dict): Dictionary containing data arrays to truncate
            truncate (tuple/list): Truncation indices (start, end) or None for no truncation

        Returns:
            dict: Dictionary with truncated data arrays
        """
        if truncate is None:
            return data_dict.copy()

        if not isinstance(truncate, (list, tuple)) or len(truncate) != 2:
            raise ValueError(
                "Truncate parameter must be a tuple/list of length 2 (start, end)"
            )

        n_i, n_f = truncate
        truncated_data = {}

        for key, array in data_dict.items():
            if array is not None:
                truncated_data[key] = array[n_i:n_f]
            else:
                truncated_data[key] = None

        return truncated_data

    def process_kinematics_data(self, filter_config=None):
        """Process kinematics data (positions, velocities, accelerations) with filtering."""
        self.filter_kinematics_data(filter_config)

    def filter_kinematics_data(self, filter_config=None):
        """Apply filtering to data with configurable parameters.

        Args:
            filter_config (dict, optional): Filter configuration with keys:
                - differentiation_method: Method for derivative estimation
                - filter_params: Parameters for signal filtering

        Raises:
            ValueError: If required data is missing
        """
        # Validate required data
        if self.raw_data.get("timestamps") is None:
            raise ValueError("Timestamps are required for data processing")
        if self.raw_data.get("positions") is None:
            raise ValueError("Position data is required for processing")

        # Create processed data copy to avoid modifying raw data
        self.processed_data = {}

        # Process timestamps (no filtering needed)
        self.processed_data["timestamps"] = self.raw_data["timestamps"]

        # Define signal processing pipeline
        signal_pipeline = [
            ("positions", self.raw_data["positions"], None),
            ("velocities", self.raw_data.get("velocities"), "positions"),
            ("accelerations", self.raw_data.get("accelerations"), "velocities"),
        ]

        # Process signals through pipeline
        for signal_name, signal_data, dependency in signal_pipeline:
            if signal_data is not None:
                # Apply filtering to existing data
                self.processed_data[signal_name] = self._apply_filters(
                    signal_data, **filter_config["filter_params"]
                )
            else:
                # Estimate missing signal from dependency
                if dependency:
                    dependency_data = self.processed_data[dependency]
                    self.processed_data[signal_name] = self._differentiate_signal(
                        self.processed_data["timestamps"],
                        dependency_data,
                        method=filter_config["differentiation_method"],
                    )
                else:
                    raise ValueError(
                        f"Cannot process {signal_name}: no data or dependency"
                    )

    def process_torque_data(self, **kwargs):
        """Process torque data (generic implementation, should be overridden for robot-specific processing)."""
        # Generic torque processing - robots should override this method
        if self.raw_data["torques"] is not None:
            self.processed_data["torques"] = self.raw_data["torques"]
            return self.processed_data["torques"]
        else:
            raise ValueError("Torque data is required for processing")

    def _validate_prerequisites(self):
        """Validate that required data is available for calculation.

        Raises:
            RuntimeError: If required attributes are not set
        """
        if getattr(self, "dynamic_regressor", None) is None:
            raise RuntimeError(
                "Regressor matrix not calculated. "
                "Call calculate_full_regressor() first."
            )
        if getattr(self, "standard_parameter", None) is None:
            raise RuntimeError(
                "Standard parameters not loaded. "
                "Call calculate_full_regressor() first."
            )
        if getattr(self, "processed_data", None) is None:
            raise RuntimeError("Data not processed. Call process_data() first.")

    def _eliminate_zero_columns(self, zero_tolerance):
        """Eliminate columns with near-zero values from regressor matrix.

        Args:
            zero_tolerance (float): Tolerance for considering columns as zero

        Returns:
            tuple: (regressor_reduced, active_parameters)
        """
        idx_eliminated, active_parameters = get_index_eliminate(
            self.dynamic_regressor, self.standard_parameter, tol_e=zero_tolerance
        )
        regressor_reduced = build_regressor_reduced(
            self.dynamic_regressor, idx_eliminated
        )
        self.regressor_reduced = regressor_reduced
        self.active_parameters = active_parameters
        self._idx_eliminated = idx_eliminated
        return self.regressor_reduced, self.active_parameters

    def _apply_decimation(self, regressor_reduced, decimation_factor):
        """Apply signal decimation to reduce data size.

        Args:
            regressor_reduced (ndarray): Reduced regressor matrix
            decimation_factor (int): Factor for decimation

        Returns:
            tuple: (tau_decimated, regressor_decimated)
        """
        from scipy import signal

        # Decimate torque data
        tau_decimated_list = []
        num_joints = len(self.identif_config["act_idxv"])

        for i in range(num_joints):
            tau_joint = self.processed_data["torques"][:, i]
            tau_dec = signal.decimate(tau_joint, q=decimation_factor, zero_phase=True)
            tau_decimated_list.append(tau_dec)

        # Concatenate decimated torque data
        tau_decimated = tau_decimated_list[0]
        for i in range(1, len(tau_decimated_list)):
            tau_decimated = np.append(tau_decimated, tau_decimated_list[i])

        # Decimate regressor matrix
        regressor_decimated = self._decimate_regressor_matrix(
            regressor_reduced, decimation_factor
        )

        # Validate that decimated data is properly aligned
        if tau_decimated.shape[0] != regressor_decimated.shape[0]:
            raise ValueError(
                f"Decimated data size mismatch: "
                f"tau_decimated has {tau_decimated.shape[0]} samples, "
                f"regressor_decimated has {regressor_decimated.shape[0]} rows"
            )

        self.tau_decimated = tau_decimated
        self.regressor_decimated = regressor_decimated
        return self.tau_decimated, self.regressor_decimated

    def _decimate_regressor_matrix(self, regressor_reduced, decimation_factor):
        """Decimate the regressor matrix by joints.

        Args:
            regressor_reduced (ndarray): Reduced regressor matrix
            decimation_factor (int): Decimation factor

        Returns:
            ndarray: Decimated regressor matrix
        """
        from scipy import signal

        regressor_list = []

        for rows in self._active_joint_rows(self.num_samples):
            joint_regressor_decimated = []
            for j in range(regressor_reduced.shape[1]):
                column_data = regressor_reduced[rows, j]
                decimated_column = signal.decimate(
                    column_data, q=decimation_factor, zero_phase=True
                )
                joint_regressor_decimated.append(decimated_column)

            # Reconstruct matrix for this joint
            joint_matrix = np.zeros(
                (len(joint_regressor_decimated[0]), len(joint_regressor_decimated))
            )
            for k, column in enumerate(joint_regressor_decimated):
                joint_matrix[:, k] = column
            regressor_list.append(joint_matrix)

        # Concatenate all joint matrices
        total_rows = sum(matrix.shape[0] for matrix in regressor_list)
        regressor_decimated = np.zeros((total_rows, regressor_list[0].shape[1]))

        current_row = 0
        for matrix in regressor_list:
            next_row = current_row + matrix.shape[0]
            regressor_decimated[current_row:next_row, :] = matrix
            current_row = next_row

        return regressor_decimated

    def _prepare_undecimated_data(self, regressor_reduced):
        """Prepare data without decimation.

        Args:
            regressor_reduced (ndarray): Reduced regressor matrix

        Returns:
            tuple: (tau_flattened, regressor_active), the regressor holding
            the active joints' rows only, as the decimated path returns.

        Note:
            ``self.processed_data["torques"]`` has shape ``(num_samples,
            num_active_joints)`` — sample-major. The regressor rows built
            by :mod:`figaroh.tools.regressor` (and ``_apply_decimation``'s
            output) are joint-major: all samples of joint 0, then all
            samples of joint 1, etc. A plain ``.flatten()`` here would
            flatten sample-major, misaligning every row against the
            regressor/estimated-torque order. Transposing first makes the
            flatten joint-major, matching the regressor convention.
        """
        tau_data = self.processed_data["torques"]
        if hasattr(tau_data, "flatten"):
            tau_flattened = tau_data.T.flatten()
        else:
            tau_flattened = tau_data
        regressor_active = self._take_active_joint_rows(
            regressor_reduced, self.num_samples
        )
        return tau_flattened, regressor_active

    def _calculate_base_parameters(
        self, tau_processed, regressor_processed, active_parameters
    ):
        """Calculate base parameters using QR decomposition.

        Args:
            tau_processed (ndarray): Processed torque data
            regressor_processed (ndarray): Processed regressor matrix
            active_parameters (dict): Active parameter dictionary

        Returns:
            dict: Results from QR decomposition
        """
        from figaroh.identification.identification_tools import (
            IDENTIFICATION_TOL_QR,
            identification_qr_decomposer,
        )

        # Perform QR decomposition using explicit decomposer to access M matrix
        # Rank threshold: absolute ``tol_qr``, or, when
        # ``qr_relative_tolerance`` is set, that fraction of the largest
        # pivot (scale-independent; the absolute value stays as a floor).
        decomposer = identification_qr_decomposer(
            self.identif_config,
            tolerance=getattr(self, "tol_qr", IDENTIFICATION_TOL_QR),
        )
        W_base, base_param_dict, base_parameters, phi_base, phi_std = (
            decomposer.double_decomposition(
                tau_processed,
                regressor_processed,
                active_parameters,
                self.standard_parameter,
            )
        )

        cond_base = decomposer.get_diagnostics()["cond_R1"]
        if cond_base > 1e6:
            logger.warning(
                "Base regressor is ill-conditioned (cond = %.1e): some base "
                "parameters are barely excited and will fit noise. Set "
                "tasks.identification.problem.qr_relative_tolerance "
                "(e.g. 1e-4) to drop them, or improve the excitation.",
                cond_base,
            )

        # Store M matrix and params_r for optional reconstruction
        self._M_matrix = decomposer.get_M()
        self._params_r_for_recon = list(
            decomposer.get_M_labels()[1] or active_parameters.keys()
        )
        # Base-column selection, needed to evaluate phi_base against a
        # regressor built from held-out validation trajectory data (see
        # _compute_validation_metrics()).
        self._base_indices = decomposer.get_base_indices()

        # Calculate torque estimation (avoid redundant computation)
        tau_estimated = np.dot(W_base, phi_base)

        # Store key results for backward compatibility
        self.dynamic_regressor_base = W_base
        self.phi_base = phi_base
        self.params_base = list(base_param_dict.keys())
        self.tau_identif = tau_estimated
        self.tau_noised = tau_processed

        return {
            "base_regressor": W_base,
            "base_param_dict": base_param_dict,
            "base_parameters": base_parameters,
            "phi_base": phi_base,
            "tau_estimated": tau_estimated,
            "tau_processed": tau_processed,
            "M": self._M_matrix,
            "params_r": self._params_r_for_recon,
        }

    def _apply_weighted_least_squares(self):
        """Refine base parameters via iteratively-weighted least squares.

        Re-solves the base-parameter regression using inverse joint-residual-
        variance weighting (Gautier, 1997), starting from the OLS estimate
        already stored in ``self.phi_base``. Robot-agnostic: relies only on
        ``self.dynamic_regressor_base``, ``self.tau_noised``, and the active
        joint count (``self.identif_config["act_idxv"]``), all of which are
        set the same way by every ``BaseIdentification`` subclass.

        Note: the row-block count here must be the number of *identified*
        joints (``len(act_idxv)``), not ``self.model.nv`` — the two only
        coincide for robots where every model joint is identified (e.g. a
        bare 6-DOF arm). For a subset-identified robot like a mobile
        manipulator, ``model.nv`` includes joints the regressor never
        stacked rows for, which misaligns the per-joint residual slicing
        entirely.

        Returns:
            tuple: (phi_wls, std_wls) — refined base parameters and their
            relative standard deviations (%). Does not mutate
            ``self.result``; the caller is responsible for storing these.
        """
        W_b = self.dynamic_regressor_base
        tau = self.tau_noised
        n_active = len(self._fit_blocks())

        sig_ro_joint, diag_SIGMA = self._calculate_joint_variances(W_b, tau, n_active)
        self._joint_variances = sig_ro_joint
        # sqrt of the WLS weights, reused by the optional physical fit
        self._wls_row_weight = np.sqrt(1.0 / (diag_SIGMA + 1e-12))

        return self._solve_weighted_least_squares(W_b, tau, diag_SIGMA)

    def _calculate_joint_variances(self, W_b, tau, n_active):
        """Calculate joint-wise residual variances efficiently.

        Args:
            W_b: Base regressor matrix
            tau: Torque vector (flattened, stacked per joint)
            n_active: Number of identified (active) joints — the regressor
                stacks exactly this many equal-sized row blocks, one per
                active joint. Not necessarily ``self.model.nv``: a
                subset-identified robot has fewer active joints than total
                model DOF.

        Returns:
            tuple: (joint_variances, diagonal_covariance)
        """
        row_size = tau.shape[0]

        if W_b.shape[0] != row_size:
            raise ValueError(
                f"Dimension mismatch: regressor has {W_b.shape[0]} rows, "
                f"but torque has {row_size} elements"
            )

        samples_per_joint = row_size // n_active

        sig_ro_joint = np.zeros(n_active)
        diag_SIGMA = np.zeros(row_size)

        tau_pred_full = W_b @ self.phi_base
        residuals = tau - tau_pred_full

        for i in range(n_active):
            start_idx = i * samples_per_joint
            end_idx = (i + 1) * samples_per_joint
            if end_idx > row_size:
                end_idx = row_size

            residuals_joint = residuals[start_idx:end_idx]

            if len(residuals_joint) > 0:
                sig_ro_joint[i] = np.mean(residuals_joint**2)
            else:
                sig_ro_joint[i] = 1e-6

            diag_SIGMA[start_idx:end_idx] = sig_ro_joint[i]

        return sig_ro_joint, diag_SIGMA

    def _solve_weighted_least_squares(self, W_b, tau, diag_SIGMA):
        """Solve the weighted least squares problem.

        Args:
            W_b: Base regressor matrix
            tau: Torque vector
            diag_SIGMA: Diagonal covariance matrix values

        Returns:
            tuple: (phi_wls, std_wls) — WLS parameter estimates and their
            relative standard deviations (%).
        """
        weights = 1.0 / (diag_SIGMA + 1e-12)
        W_sqrt = np.sqrt(weights)[:, np.newaxis]

        W_weighted = W_b * W_sqrt
        tau_weighted = tau * W_sqrt.ravel()

        WTW = W_weighted.T @ W_weighted
        WTtau = W_weighted.T @ tau_weighted

        C_X = np.linalg.inv(WTW)
        phi_wls = C_X @ WTtau  # full precision (#142)

        std_wls = self._compute_wls_standard_deviations(C_X, phi_wls)

        return phi_wls, std_wls

    def _compute_wls_standard_deviations(self, C_X, phi_wls):
        """Compute weighted least squares standard deviations efficiently.

        Args:
            C_X: Covariance matrix
            phi_wls: WLS parameter estimates

        Returns:
            ndarray: Relative standard deviations as percentages
        """
        variances = np.diag(C_X)
        std_deviations = np.sqrt(variances)
        relative_std = 100 * std_deviations / np.abs(phi_wls)

        return np.around(relative_std, 2)

    def _compute_quality_metrics(self):
        """Compute quality metrics for the identification.

        Side Effects:
            - Updates self.rms_error
            - Updates self.correlation
        """
        from figaroh.identification.identification_tools import relative_stdev

        # Calculate quality metrics
        self.std_relative = relative_stdev(
            self.dynamic_regressor_base, self.phi_base, self.tau_noised
        )
        residuals = self.tau_noised - self.tau_identif
        self.rms_error = np.sqrt(np.mean(residuals**2))

        self.correlation = _correlation(self.tau_noised, self.tau_identif)

    def _store_results(self, identif_results):
        """Store calculation results in instance attributes.

        Args:
            identif_results (dict): Results from base parameter calculation
        """

        # Store results in instance attribute
        self.result = {
            "base regressor": identif_results["base_regressor"],
            "base parameters": identif_results["base_param_dict"],
            "base parameters values": identif_results["phi_base"],
            "base parameters names": list(identif_results["base_param_dict"].keys()),
            "condition number": np.linalg.cond(identif_results["base_regressor"]),
            "torque estimated": identif_results["tau_estimated"],
            "torque processed": identif_results["tau_processed"],
            "std dev of estimated param": self.std_relative,
            # N·m (revolute) / N (prismatic); "rmse norm (N/m)" is the
            # historical, mislabelled key, kept for existing readers (#55)
            "effort rmse": self.rms_error,
            "rmse norm (N/m)": self.rms_error,
            "num samples": self.num_samples,
            "identification config": getattr(self, "identif_config", {}),
            "task type": "identification",
        }

        # Optional full-parameter reconstruction (default-off, v0.4.2)
        self._apply_reconstruction_if_enabled(identif_results)

        # Optional physical-consistency projection of the reconstructed
        # fit (default-off); runs after reconstruction, its source (#163)
        self._apply_physical_consistency_if_enabled(identif_results)

        # Optional estimate selection (#61); absent for the default "fit"
        self._select_and_store_estimate()

        # Held-out validation metrics (only present if validation_data_file
        # was configured and successfully loaded)
        val_metrics = self._compute_validation_metrics()
        if val_metrics is not None:
            self.result["validation_metrics"] = val_metrics
        self._record_physical_stage()
        from figaroh.tools.stages import stages_as_dicts

        self.result["stages"] = stages_as_dicts(self)

        # Provenance snapshot — nominal model, config, software, data,
        # timestamps — consumed identically by print_quality_report,
        # export_html_report, verify(), and archive_run() so they can
        # never disagree about what produced this result.
        from figaroh.tools.provenance import collect_run_provenance

        self._run_provenance = collect_run_provenance(self, "identification")

        self._create_results_manager()

    def _create_results_manager(self):
        """Prepare plots and files of the results."""
        # Initialize ResultsManager for identification task
        try:
            from figaroh.utils.results_manager import ResultsManager

            # Get robot name from class or model
            robot_name = getattr(
                self,
                "robot_name",
                getattr(
                    self.model,
                    "name",
                    self.__class__.__name__.lower().replace("identification", ""),
                ),
            )

            # Initialize results manager for identification task
            self.results_manager = ResultsManager(
                "identification", robot_name, self.result
            )

        except ImportError as e:
            logger.warning(f"ResultsManager not available: {e}")
            self.results_manager = None

    def _select_and_store_estimate(self):
        """Run the physical fit if wanted and resolve ``select_stage``.

        Leaves ``self.result`` untouched for the default ``fit`` selection
        without an enabled physical fit.
        """
        from figaroh.identification import selection

        requested = selection.requested_stage(self)
        if selection.physical_fit_wanted(self):
            self._physical_fit = selection.run_physical_fit(self)
            self.result["physical_fit"] = selection.physical_fit_result(
                self._physical_fit
            )
        if requested == "fit":
            self.selected = None
            return
        sel = selection.select_estimate(self)
        self.selected = sel
        info = sel.as_dict()
        if sel.space == "standard" and sel.values is not None:
            info.update(self._selected_fit_rmse(sel))
        self.result["selected"] = info

    def _selected_fit_rmse(self, sel):
        """Effort RMSE of a standard-space candidate on the fitted rows."""
        names = list(self.standard_parameter.keys())
        eliminated = set(self._idx_eliminated or [])
        keep = [i for i in range(len(names)) if i not in eliminated]
        theta_active = np.asarray(sel.values, dtype=float)[keep]
        residual = self._solve_tau - self._solve_W @ theta_active
        n_active = max(len(self._fit_blocks()), 1)
        per = residual.size // n_active
        active_joints = self.fit_joints()
        per_joint = {}
        for i in range(n_active):
            name = active_joints[i] if i < len(active_joints) else f"joint_{i}"
            seg = residual[i * per : (i + 1) * per]
            per_joint[name] = float(np.sqrt(np.mean(seg**2))) if seg.size else 0.0
        return {
            "effort_rmse_fit": float(np.sqrt(np.mean(residual**2))),
            "effort_rmse_fit_per_joint": per_joint,
        }

    def _record_physical_stage(self):
        """Stage ``physical``: selected candidate > physical fit > legacy."""
        from figaroh.tools.stages import record_stage

        sel = getattr(self, "selected", None)
        pf = getattr(self, "_physical_fit", None)
        metrics = self._physical_fit_metrics(pf)
        if sel is not None:
            if sel.accepted:
                record_stage(self, "physical", "ok", sel.reason, metrics)
            else:
                swapped = bool(sel.extra.get("swapped_method"))
                record_stage(
                    self,
                    "physical",
                    "fallback" if swapped else "failed",
                    sel.reason,
                    metrics,
                )
            return
        if pf is not None:
            record_stage(
                self,
                "physical",
                "ok" if pf["accepted"] else "failed",
                pf["reason"],
                metrics,
            )
            return
        info = self.result.get("physical consistency")
        if not isinstance(info, dict):
            return
        from figaroh.tools.stages import record_stage

        status = str(info.get("status", "ok"))
        if status in ("skipped", "unavailable"):
            stage_status = "not_run"
        elif status in ("error", "failed"):
            stage_status = "failed"
        else:
            stage_status = "ok"
        record_stage(self, "physical", stage_status, str(info.get("reason", status)))

    @staticmethod
    def _physical_fit_metrics(pf):
        """Numeric metrics of a physical fit for its stage record.

        Empty unless the fit ran; ``objective_value`` only when a solution
        exists, so a failure never reads as a zero objective.
        """
        record = None if pf is None else pf.get("record")
        if record is None:
            return {}
        metrics = {"runtime_s": (float(record.runtime_s), "s")}
        if record.objective_value is not None:
            metrics["objective_value"] = float(record.objective_value)
        lc = pf.get("log_cholesky") or {}
        if lc.get("rank") is not None:
            metrics["rank"] = int(lc["rank"])
            metrics["null_space_dim"] = int(lc["null_space_dim"])
        interior = lc.get("interior") or {}
        if "nfev" in interior:
            metrics["nfev"] = int(interior["nfev"])
        if interior.get("identifiable_rms") is not None:
            metrics["identifiable_rms"] = float(interior["identifiable_rms"])
        return metrics

    def _apply_physical_consistency_if_enabled(self, identif_results):
        pc_cfg = {}
        raw_cfg = getattr(self, "identif_config", {}).get("physical_consistency", {})
        if isinstance(raw_cfg, dict):
            pc_cfg.update(raw_cfg)

        # Backward-compatible flat keys (if user sets them)
        legacy_enabled = getattr(self, "identif_config", {}).get(
            "physical_consistency_enabled", None
        )
        if legacy_enabled is not None:
            warnings.warn(
                "The flat 'physical_consistency_enabled' key is deprecated in "
                "1.0, will be removed in 2.0; use physical_consistency.enabled",
                DeprecationWarning,
                stacklevel=2,
            )
            pc_cfg["enabled"] = bool(legacy_enabled)

        enabled = bool(pc_cfg.get("enabled", False))
        if not enabled:
            return

        mass_min = float(pc_cfg.get("mass_min", 1e-6))
        psd_eig_tol = float(pc_cfg.get("psd_eig_tol", -1e-10))
        solver = str(pc_cfg.get("solver", "cvxopt"))
        verbose = bool(pc_cfg.get("verbose", False))
        max_seconds = pc_cfg.get("max_seconds", None)
        if max_seconds is not None:
            max_seconds = float(max_seconds)
        skip_if_feasible = bool(pc_cfg.get("skip_if_feasible", True))

        # Parse weights config (YAML: weights.mode / weights.manual)
        weights_cfg = pc_cfg.get("weights", {})
        if not isinstance(weights_cfg, dict):
            weights_cfg = {}
        weights_mode = str(weights_cfg.get("mode", "auto")).strip().lower()
        proj_weights: Optional[np.ndarray] = None
        if weights_mode == "manual":
            manual = weights_cfg.get("manual", {})
            if not isinstance(manual, dict):
                manual = {}
            w_m = float(manual.get("m", 1.0))
            w_h = float(manual.get("h", 1.0))
            w_sigma = float(manual.get("Sigma", 1.0))
            proj_weights = np.array(
                [
                    w_m,
                    w_h,
                    w_h,
                    w_h,
                    w_sigma,
                    w_sigma,
                    w_sigma,
                    w_sigma,
                    w_sigma,
                    w_sigma,
                ],
                dtype=float,
            )

        # Project the fit, never the nominal prior (#163). The solve gives
        # base parameters only, so the fit in standard-parameter space is
        # the full-parameter reconstruction; an explicit dict from the
        # solver output takes precedence.
        source_label = None
        parameter_dict = None
        fitted_names = None
        if isinstance(identif_results, dict):
            if isinstance(identif_results.get("parameter_dict"), dict):
                source_label = "identif_results.parameter_dict"
                parameter_dict = identif_results["parameter_dict"]
            elif isinstance(identif_results.get("standard_parameter_dict"), dict):
                source_label = "identif_results.standard_parameter_dict"
                parameter_dict = identif_results["standard_parameter_dict"]
        recon = getattr(self, "_recon_result", None)
        if parameter_dict is None and recon is not None:
            source_label = "reconstruction"
            fitted_names = recon.as_dict()
            # Parameters outside the reconstruction keep their nominal
            # values; only joints the reconstruction covers are projected.
            parameter_dict = dict(getattr(self, "standard_parameter", None) or {})
            parameter_dict.update(fitted_names)

        if not isinstance(parameter_dict, dict):
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "skipped",
                "reason": (
                    "no standard-parameter estimate of the fit; enable "
                    "reconstruction to project the identified parameters"
                ),
            }
            return

        joint_names = pc_cfg.get("joints", None)
        if joint_names is None:
            joint_names = list(self.model.names[1:])
            if fitted_names is not None:
                inertial = (
                    "m",
                    "mx",
                    "my",
                    "mz",
                    "Ixx",
                    "Ixy",
                    "Iyy",
                    "Ixz",
                    "Iyz",
                    "Izz",
                )
                joint_names = [
                    j
                    for j in joint_names
                    if any(f"{k}_{j}" in fitted_names for k in inertial)
                ]
        if not joint_names:
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "skipped",
                "reason": "no inertial parameters of the fit to project",
                "source": source_label,
            }
            return

        try:
            from figaroh.identification.physical_consistency import (
                check_p10_feasibility,
                param_dict_with_p10_by_joint,
                p10_by_joint_from_param_dict,
                project_robot_p10_lmi,
            )
        except Exception as e:
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "unavailable",
                "reason": f"import failed: {e}",
            }
            return

        # Build per-joint p10 vectors
        try:
            p10_by_joint = p10_by_joint_from_param_dict(
                parameter_dict=parameter_dict,
                joint_names=joint_names,
            )
        except KeyError as e:
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "skipped",
                "reason": f"missing inertial keys: {e}",
                "source": source_label,
            }
            return

        # Always compute feasibility diagnostics (cheap)
        feasibility = {
            joint: dataclasses.asdict(
                check_p10_feasibility(
                    p10,
                    mass_min=mass_min,
                    psd_eig_tol=psd_eig_tol,
                )
            )
            for joint, p10 in p10_by_joint.items()
        }

        if skip_if_feasible and all(
            rep.get("status") == "feasible" for rep in feasibility.values()
        ):
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "already_feasible",
                "source": source_label,
                "solver": solver,
                "mass_min": mass_min,
                "psd_eig_tol": psd_eig_tol,
                "feasibility": feasibility,
                "raw_parameters": dict(parameter_dict),
                "projected_parameters": dict(parameter_dict),
            }
            return

        # Project using SDP (requires picos backend). A constraint block that
        # cannot be built is an error: projecting without it would return
        # parameters the configuration did not ask for.
        from figaroh.identification.cad_constraints import (
            build_cad_constraints_from_config,
        )

        pc_cad_cfg = pc_cfg.get("cad_constraints", {})
        if not isinstance(pc_cad_cfg, dict):
            pc_cad_cfg = {}
        pc_cad_cst = build_cad_constraints_from_config(
            pc_cad_cfg, model=getattr(self, "model", None)
        )

        try:
            projected_p10_by_joint, robot_report = project_robot_p10_lmi(
                p10_by_link=p10_by_joint,
                mass_min=mass_min,
                psd_eig_tol=psd_eig_tol,
                weights=proj_weights,
                solver=solver,
                verbose=verbose,
                max_seconds=max_seconds,
                cad_constraints=pc_cad_cst,
            )
        except ImportError as e:
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "unavailable",
                "source": source_label,
                "reason": str(e),
                "mass_min": mass_min,
                "psd_eig_tol": psd_eig_tol,
                "feasibility": feasibility,
            }
            return
        except Exception as e:
            self.result["physical consistency"] = {
                "enabled": True,
                "status": "error",
                "source": source_label,
                "reason": str(e),
                "mass_min": mass_min,
                "psd_eig_tol": psd_eig_tol,
                "feasibility": feasibility,
            }
            return

        projected_parameter_dict = param_dict_with_p10_by_joint(
            parameter_dict=dict(parameter_dict),
            p10_by_joint=projected_p10_by_joint,
        )

        self.result["physical consistency"] = {
            "enabled": True,
            "status": robot_report.status,
            "source": source_label,
            "solver": solver,
            "mass_min": mass_min,
            "psd_eig_tol": psd_eig_tol,
            "feasibility": feasibility,
            "projection": dataclasses.asdict(robot_report),
            "raw_parameters": dict(parameter_dict),
            "projected_parameters": projected_parameter_dict,
        }

    def _apply_reconstruction_if_enabled(self, identif_results):
        """Reconstruct full parameter vector from base parameters (v0.4.2).

        Reads ``identif_config["reconstruction"]`` and, if ``enabled`` is
        truthy, runs :func:`~figaroh.identification.reconstruction.reconstruct_full_parameters`.
        Results are stored under ``self.result["reconstruction"]``.

        Args:
            identif_results (dict): Results dict from _calculate_base_parameters;
                expected to contain ``"M"``, ``"phi_base"``, and ``"params_r"``
                keys populated by the QRDecomposer.
        """
        recon_cfg = getattr(self, "identif_config", {}).get("reconstruction", {})
        if not isinstance(recon_cfg, dict):
            recon_cfg = {}
        from figaroh.identification.selection import requested_stage

        if not (
            bool(recon_cfg.get("enabled", False))
            or requested_stage(self) == "reconstruction"
        ):
            return

        M = identif_results.get("M", getattr(self, "_M_matrix", None))
        phi_base = identif_results.get("phi_base", getattr(self, "phi_base", None))
        params_r = identif_results.get(
            "params_r", getattr(self, "_params_r_for_recon", None)
        )

        if M is None or phi_base is None or params_r is None:
            self.result["reconstruction"] = {
                "enabled": True,
                "status": "skipped",
                "reason": "M matrix not available; run solve() first",
            }
            return

        method = str(recon_cfg.get("method", "nullspace"))
        prior_cfg = recon_cfg.get("prior", {})
        if not isinstance(prior_cfg, dict):
            prior_cfg = {}
        prior_source = str(prior_cfg.get("source", "dict"))
        prior_yaml_path = prior_cfg.get("yaml_path", None)
        weights = recon_cfg.get("weights", None)
        joint_names = list(self.model.names[1:])
        mass_min = float(recon_cfg.get("mass_min", 1e-6))
        psd_eig_tol = float(recon_cfg.get("psd_eig_tol", -1e-10))
        sdp_cfg = recon_cfg.get("sdp", {})
        if not isinstance(sdp_cfg, dict):
            sdp_cfg = {}
        solver = str(sdp_cfg.get("solver", "cvxopt"))
        max_seconds = sdp_cfg.get("max_seconds", None)

        try:
            from figaroh.identification.reconstruction import (
                BaseResult,
                reconstruct_full_parameters,
            )
        except Exception as exc:
            self.result["reconstruction"] = {
                "enabled": True,
                "status": "unavailable",
                "reason": str(exc),
            }
            return

        base_res = BaseResult(
            M=np.asarray(M, dtype=float),
            phi_base=np.asarray(phi_base, dtype=float).reshape(-1),
            params_r=list(params_r),
        )

        # Parse optional CAD constraints from config
        from figaroh.identification.cad_constraints import (
            build_cad_constraints_from_config,
        )

        cad_cfg = recon_cfg.get("cad_constraints", {})
        if not isinstance(cad_cfg, dict):
            cad_cfg = {}
        cad_cst = build_cad_constraints_from_config(
            cad_cfg, model=getattr(self, "model", None)
        )

        result = reconstruct_full_parameters(
            base_res,
            method=method,
            params_std_prior=getattr(self, "standard_parameter", None),
            prior_source=prior_source,
            prior_yaml_path=prior_yaml_path,
            model=getattr(self, "model", None),
            weights=weights,
            joint_names=joint_names,
            mass_min=mass_min,
            psd_eig_tol=psd_eig_tol,
            solver=solver,
            max_seconds=max_seconds,
            cad_constraints=cad_cst,
        )

        self._recon_result = result
        self.result["reconstruction"] = {
            "enabled": True,
            "status": result.status,
            "method": method,
            "base_residual_norm": result.base_residual_norm,
            "objective": result.objective,
            "theta_r_dict": result.as_dict(),
            "params_r": result.params_r,
        }
        if requested_stage(self) != "fit":
            self.result["reconstruction"]["effective_method"] = result.effective_method

    def _compute_per_joint_stats(self):
        """Per-joint torque residual statistics (mean/std/RMSE/max), the
        identification analogue of BaseCalibration's per-DOF stats.

        Both ``solve(decimate=True)`` (explicit per-joint loop) and
        ``solve(decimate=False)`` (``_prepare_undecimated_data``, which
        transposes before flattening) produce torque/regressor rows in the
        same joint-major block order, so slicing by joint is safe either
        way.

        Returns:
            Dict with joint_names/mean/std/rmse/max_abs lists, or None if
            unavailable.
        """
        if self.result is None:
            return None

        tau_measured = np.asarray(self.result["torque processed"]).flatten()
        tau_estimated = np.asarray(self.result["torque estimated"]).flatten()
        n_active = len(self._fit_blocks())
        if n_active == 0 or tau_measured.size % n_active != 0:
            return None

        n_per_joint = tau_measured.size // n_active
        active_joints = self.fit_joints()

        stats = {"joint_names": [], "mean": [], "std": [], "rmse": [], "max_abs": []}
        for i in range(n_active):
            sl = slice(i * n_per_joint, (i + 1) * n_per_joint)
            residual = tau_measured[sl] - tau_estimated[sl]
            name = active_joints[i] if i < len(active_joints) else f"joint_{i}"
            stats["joint_names"].append(name)
            stats["mean"].append(float(np.mean(residual)))
            stats["std"].append(float(np.std(residual)))
            stats["rmse"].append(float(np.sqrt(np.mean(residual**2))))
            stats["max_abs"].append(float(np.max(np.abs(residual))))
        return stats

    def print_quality_report(self):
        """Print a formatted identification quality report to the terminal.

        Reports condition number, overall torque residual statistics,
        per-joint residuals (when available), base-parameter uncertainty,
        held-out validation metrics (if configured), and optional
        physical-consistency / reconstruction status.
        """
        if self.result is None:
            logger.warning("No identification results to report. Run solve() first.")
            return

        result = self.result
        per_joint = self._compute_per_joint_stats()

        print()
        print("=" * 70)
        print("  IDENTIFICATION QUALITY REPORT")
        print("=" * 70)
        from figaroh.tools.stages import stages_line

        print(f"  Stages:          {stages_line(self)}")
        from figaroh.identification.selection import stage_label

        sel = getattr(self, "selected", None)
        if sel is not None:
            print(
                f"  Reported estimate: "
                f"{stage_label(sel.as_dict()) if sel.accepted else 'none'}"
                f" (requested {sel.requested}: {sel.status}; {sel.reason})"
            )

        cond_num = result.get("condition number", float("nan"))
        n_base = len(result.get("base parameters names", []))
        print(
            f"  Base parameters: {n_base}    "
            f"Samples: {result.get('num samples', 0)}"
        )
        if not np.isnan(cond_num):
            cond_label = (
                "well-conditioned"
                if cond_num < 100
                else "moderately-conditioned" if cond_num < 1000 else "ill-conditioned"
            )
            print(f"  Condition:    {cond_num:.1f} ({cond_label})")
        else:
            print("  Condition:    unavailable")
        rmse_label = "RMSE:" if sel is None else "RMSE (base fit):"
        print(
            f"  {rmse_label:<13s} {result.get('rmse norm (N/m)', float('nan')):.4f}    "
            f"Correlation: {self.correlation:.4f}"
        )
        selected_info = result.get("selected")
        if isinstance(selected_info, dict) and "effort_rmse_fit" in selected_info:
            print(
                f"  RMSE ({stage_label(selected_info)} estimate): "
                f"{selected_info['effort_rmse_fit']:.4f}"
            )

        if per_joint is not None:
            print("-" * 70)
            heading = "Per-Joint Torque Residuals (training set)"
            if sel is not None:
                heading = "Base fit residuals, per joint (training set)"
            print(f"  {heading}")
            names = per_joint["joint_names"]
            print(
                f"  {'Joint':<22s} {'Mean':>10s} {'Std':>10s} "
                f"{'RMSE':>10s} {'Max':>10s}"
            )
            print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
            for i in range(len(names)):
                m = f"{per_joint['mean'][i]:10.4f}"
                s = f"{per_joint['std'][i]:10.4f}"
                r = f"{per_joint['rmse'][i]:10.4f}"
                x = f"{per_joint['max_abs'][i]:10.4f}"
                print(f"  {names[i]:<22s} {m} {s} {r} {x}")
            per_joint_sel = (selected_info or {}).get("effort_rmse_fit_per_joint")
            if per_joint_sel:
                print(
                    f"  Selected estimate ({stage_label(selected_info)}) "
                    "RMSE per joint"
                )
                for name, value in per_joint_sel.items():
                    print(f"  {name:<22s} {value:10.4f}")
        else:
            print("-" * 70)
            print("  Per-joint residuals: unavailable")

        # ── Base-parameter uncertainty ──
        print("-" * 70)
        std_relative = getattr(self, "std_relative", None)
        base_names = result.get("base parameters names", [])
        if std_relative is not None and len(std_relative) == len(base_names):
            order = sorted(range(len(base_names)), key=lambda i: -abs(std_relative[i]))
            print("  Base-Parameter Uncertainty (top 5 by relative std-dev)")
            for i in order[:5]:
                print(f"    {base_names[i]:<50s} {std_relative[i]:8.1f}%")
        else:
            print("  Base-parameter uncertainty: unavailable")

        # ── Validation ──
        print("-" * 70)
        val = result.get("validation_metrics")
        if val is not None:
            if val.get("validation_source") == "identification_data_fallback":
                print(
                    "  ⚠ WARNING: no separate validation data "
                    "provided — falling back to identification data. "
                    "These are NOT an independent generalization test."
                )
                print(
                    f"  Validation (identification set, " f"n={val['n_val_samples']})"
                )
            else:
                print(f"  Validation (separate set, n={val['n_val_samples']})")
            print(
                f"    RMSE nominal:    {val['rmse_nominal']:.4f}    "
                f"RMSE identified: {val['rmse_identified']:.4f}"
            )
            print(
                f"    Improvement:     {val['improvement_pct']:.1f}%    "
                "Correlation (per-joint normalised): "
                f"{val.get('correlation_normalised', float('nan')):.4f}"
            )
            for name, m in val.get("per_joint", {}).items():
                flag = "" if m["predictive"] else "  <- not better than a constant"
                print(
                    f"    {name:24s} RMSE {m['rmse_identified']:.4g} {m['unit']}"
                    f"  std {m['std_measured']:.4g}  R² {m['r2']:.3f}{flag}"
                )
        else:
            print("  Validation: no separate validation data provided.")
            print(
                "    Set validation_data_file in the identification config "
                "to enable held-out FK/torque validation."
            )

        # ── Optional physical consistency / reconstruction ──
        pc = result.get("physical consistency")
        if pc is not None:
            print("-" * 70)
            print(f"  Physical consistency: {pc.get('status', 'unknown')}")
        recon = result.get("reconstruction")
        if recon is not None:
            print("-" * 70)
            print(f"  Full-parameter reconstruction: {recon.get('status', 'unknown')}")
        pfit = result.get("physical_fit")
        if pfit is not None:
            print("-" * 70)
            print(
                f"  Physical fit ({pfit.get('method', 'direct')}): "
                f"{pfit.get('status')} - {pfit.get('reason')}"
            )
            lc = pfit.get("log_cholesky")
            if lc:
                interior = lc.get("interior") or {}
                print(
                    f"    branch {lc.get('branch')}"
                    f"{' (forced)' if lc.get('branch_forced') else ''}, "
                    f"rank {lc.get('rank')}/{lc.get('n_params')}, "
                    f"pinned null space {lc.get('null_space_dim')}"
                )
                if interior:
                    print(
                        f"    interior stop {interior.get('stop_reason')}, "
                        f"nfev {interior.get('nfev')}"
                    )
                if lc.get("start_repairs"):
                    print(
                        "    repaired start links: "
                        + ", ".join(sorted(lc["start_repairs"]))
                    )
            plaus = pfit.get("mass_plausibility")
            if plaus:
                lo, hi = plaus["window"]
                print(
                    f"    mass ratio to nominal (window {lo:g}..{hi:g}, "
                    f"{plaus['window_source']}):"
                )
                for link, v in plaus["per_link"].items():
                    ratio = "n/a" if v["ratio"] is None else f"x{v['ratio']:.3g}"
                    flags = []
                    if v["bound"]:
                        flags.append(f"{v['bound']} bound active")
                    if link in plaus["implausible_links"]:
                        flags.append("IMPLAUSIBLE")
                    print(
                        f"      {link:22s} {v['mass']:.4g} / "
                        f"{v['nominal_mass']:.4g}  {ratio}"
                        + (f"  [{', '.join(flags)}]" if flags else "")
                    )

        print("=" * 70)

    def export_html_report(
        self, output_path: str = None, output_dir: str = "results"
    ) -> str:
        """Export the identification quality report as a self-contained
        HTML file — the visual counterpart of :meth:`print_quality_report`.

        Args:
            output_path: Explicit output file path. If None, writes to
                ``<output_dir>/identification_report.html``.
            output_dir: Directory used when output_path is not given
                (created if missing).

        Returns:
            The path the report was written to.

        Raises:
            AttributeError: If solve() has not been run yet.
        """
        if self.result is None:
            raise AttributeError(
                "No identification results available. Run solve() first."
            )

        from os import makedirs
        from os.path import join

        from figaroh.tools.identification_report import (
            generate_identification_report,
        )

        if output_path is None:
            makedirs(output_dir, exist_ok=True)
            output_path = join(output_dir, "identification_report.html")

        generate_identification_report(self, output_path=output_path)
        logger.info(f"HTML quality report written to {output_path}")
        return output_path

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
        if self.result is None:
            raise AttributeError(
                "No identification results available. Run solve() first."
            )

        from figaroh.tools._report_common import (
            IDENTIFICATION_DEFAULT_THRESHOLDS,
            scoped_verification,
        )
        from figaroh.tools.identification_report import _build_insights
        from figaroh.tools.provenance import collect_run_provenance

        thresholds = (
            thresholds if thresholds is not None else IDENTIFICATION_DEFAULT_THRESHOLDS
        )

        result = self.result
        base_names = result.get("base parameters names", [])
        std_relative_raw = getattr(self, "std_relative", None)
        std_relative = list(std_relative_raw) if std_relative_raw is not None else []
        validation = result.get("validation_metrics")

        # with a non-default select_stage the thresholds judge the selected
        # estimate, not the base fit it was derived from (#61)
        fit_rmse = result.get("rmse norm (N/m)", float("nan"))
        selected_info = result.get("selected")
        if (
            isinstance(selected_info, dict)
            and selected_info.get("effort_rmse_fit") is not None
        ):
            fit_rmse = selected_info["effort_rmse_fit"]
        metrics: Dict[str, float] = {
            "condition_number": result.get("condition number", float("nan")),
            "rmse": fit_rmse,
        }
        if validation is not None:
            # per-joint normalised: a pooled correlation is dominated by the
            # largest (gravity) torques and mixes N with N·m (#103)
            metrics["validation_correlation"] = validation.get(
                "correlation_normalised", validation.get("correlation", float("nan"))
            )
            metrics["validation_unpredictable_joints"] = float(
                len(validation.get("unpredictable_joints", []))
            )
            metrics["validation_improvement_pct"] = validation.get(
                "improvement_pct", float("nan")
            )

        joint_names = (validation or {}).get("joint_names", [])
        independent = (validation or {}).get("validation_source") == "validation_data"
        for joint in joint_names:
            observed = np.asarray(
                validation.get("tau_measured_per_joint", {}).get(joint, [])
            )
            predicted = np.asarray(
                validation.get("tau_identified_per_joint", {}).get(joint, [])
            )
            if observed.size and observed.shape == predicted.shape:
                prefix = "validation" if independent else "training"
                metrics[f"{prefix}_rmse:{joint}"] = float(
                    np.sqrt(np.mean((observed - predicted) ** 2))
                )
                metrics[f"{prefix}_abs_bias:{joint}"] = float(
                    abs(np.mean(observed - predicted))
                )
                metrics[f"{prefix}_peak_error:{joint}"] = float(
                    np.max(np.abs(observed - predicted))
                )
        sel = getattr(self, "selected", None)
        finite_parameters = result.get("base parameters values")
        finite_prediction = result.get("torque estimated")
        facts_extra = {}
        if sel is not None:
            # the candidate that was asked for, not the fit (#61)
            if sel.values is not None:
                finite_parameters = sel.values
                if sel.space == "standard":
                    eliminated = set(self._idx_eliminated or [])
                    keep = [i for i in range(len(sel.names)) if i not in eliminated]
                    finite_prediction = self._solve_W @ np.asarray(sel.values)[keep]
            facts_extra["selected_stage_accepted"] = (
                bool(sel.accepted),
                f"The requested {sel.requested} estimate was rejected: {sel.reason}",
            )
        verdict = scoped_verification(
            metrics,
            thresholds,
            scope,
            {
                "finite_parameters": finite_parameters,
                "finite_prediction": finite_prediction,
                "finite_measurements": result.get("torque processed"),
                "finite_fit_rmse": (
                    fit_rmse
                    if isinstance(selected_info, dict)
                    else result.get("rmse norm (N/m)")
                ),
            },
            independent,
            [f"validation_rmse:{j}" for j in joint_names],
            facts={
                "requested_validation_loaded": (
                    not self.identif_config.get("validation_data_file")
                    or bool(getattr(self, "_val_available", False))
                ),
                "matching_torque_shapes": (
                    np.shape(result["torque estimated"])
                    == np.shape(result["torque processed"])
                    if result.get("torque estimated") is not None
                    and result.get("torque processed") is not None
                    else None
                ),
                **facts_extra,
            },
        )
        verdict.insights = [
            i["text"]
            for i in _build_insights(result, std_relative, base_names, validation)
        ]
        verdict.metadata = getattr(
            self, "_run_provenance", None
        ) or collect_run_provenance(self, "identification")

        active_joints = self.identif_config.get("active_joints", [])
        if validation is not None and "tau_nominal_per_joint" in validation:
            verdict.series = {
                # every sample (masked ones too), like the per-joint series
                "time": list(
                    range(
                        len(next(iter(validation["tau_measured_per_joint"].values())))
                    )
                ),
                "joint_names": validation.get("joint_names", active_joints),
                "nominal": validation["tau_nominal_per_joint"],
                "fitted": validation["tau_identified_per_joint"],
                "measured": validation["tau_measured_per_joint"],
            }
        verdict.compat = {
            "active_joints": active_joints,
            "decimate": bool(getattr(self, "_decimate_used", False)),
            "sample_count": result.get("num samples", 0),
            "config_sha256": verdict.metadata.get("config", {}).get("sha256"),
        }
        from figaroh.tools.stages import apply_to_verdict

        # the reported parameters come from the fit (phi_base / var_) unless
        # select_stage asked for another estimate (#61)
        apply_to_verdict(
            verdict,
            self,
            selected_stage=(
                "fit" if sel is None else (sel.stage if sel.accepted else "none")
            ),
        )
        return verdict

    def _identified_joints(self):
        """Joints that carry at least one identified inertial parameter.

        A joint counts when a standard inertial column of its body was not
        eliminated from the regressor. The floating-base (free-flyer) joint
        is left out: its body is not a URDF joint.
        """
        eliminated = set(self._idx_eliminated or [])
        kept = {
            name
            for i, name in enumerate(self.standard_parameter.keys())
            if i not in eliminated
        }
        joints = []
        for jid, joint in enumerate(self.model.names):
            if jid == 0 or "FreeFlyer" in self.model.joints[jid].shortname():
                continue
            if any(f"{key}_{joint}" in kept for key in _INERTIAL_KEYS):
                joints.append(joint)
        return joints

    def export_urdf(
        self,
        nominal_urdf: str,
        output_path: Optional[str] = None,
        merged_bodies: str = "refuse",
    ) -> str:
        """Write the selected estimate's link inertials into a URDF.

        Needs ``select_stage`` ``reconstruction`` or ``physical_fit`` and an
        *accepted* estimate: the base-parameter fit has no per-link
        inertials, and a rejected estimate is not exported. Either case
        records stage ``export`` as failed and raises. On success the URDF is
        written, reloaded with Pinocchio as a check and ``export`` is
        recorded ``ok`` with the file as artifact.

        Args:
            nominal_urdf: Path of the nominal URDF the run was based on.
            output_path: Where to write; default ``<stem>_modified.urdf``
                beside the nominal one.
            merged_bodies: ``"refuse"`` (default) or ``"subtract_fixed"`` for
                joints whose Pinocchio body holds fixed-attached links, see
                :func:`figaroh.tools.urdf_exporter.export_urdf`.

        Returns:
            str: Absolute path of the written URDF.

        Raises:
            ValueError: no accepted standard-space estimate, or the exporter
                refused the parameters.
        """
        from figaroh.tools.stages import record_stage
        from figaroh.tools.urdf_exporter import export_urdf

        sel = getattr(self, "selected", None)
        try:
            if sel is None or sel.space != "standard":
                raise ValueError(
                    "the base-parameter fit has no link inertials to export; "
                    "set select_stage to 'reconstruction' or 'physical_fit'"
                )
            if not sel.accepted:
                raise ValueError(
                    f"the requested {sel.requested} estimate was rejected "
                    f"({sel.reason}); nothing to export"
                )
            params = {}
            # only joints whose inertials were identified: the free-flyer
            # body has no URDF joint and non-identified joints keep their
            # nominal values (also when a fixed link is merged into them)
            for joint, p10 in sel.link_p10(self._identified_joints()).items():
                for key, value in zip(_INERTIAL_KEYS, p10):
                    params[f"{key}_{joint}"] = float(value)
            out = export_urdf(
                nominal_urdf,
                params,
                output_path=output_path,
                merged_bodies=merged_bodies,
                psd_eig_tol=sel.psd_eig_tol,
            )
            import pinocchio as pin

            try:
                pin.buildModelFromUrdf(out)  # the file must load
            except Exception:
                os.remove(out)
                raise
        except (ValueError, KeyError) as exc:
            record_stage(self, "export", "failed", str(exc))
            self._refresh_result_stages()
            raise ValueError(f"export failed: {exc}") from exc
        except Exception as exc:  # I/O, Pinocchio reload, ...
            record_stage(self, "export", "failed", f"{type(exc).__name__}: {exc}")
            self._refresh_result_stages()
            raise
        record_stage(
            self,
            "export",
            "ok",
            f"{sel.stage} link inertials written",
            artifacts=[out],
        )
        self._refresh_result_stages()
        return out

    def _refresh_result_stages(self):
        """Keep ``result['stages']`` equal to the recorded stages."""
        if isinstance(self.result, dict) and "stages" in self.result:
            from figaroh.tools.stages import stages_as_dicts

            self.result["stages"] = stages_as_dicts(self)

    def export_verification_report(
        self,
        output_path: str = None,
        output_dir: str = "results",
        thresholds: Optional[Dict[str, Dict[str, Any]]] = None,
        scope: str = "prediction",
    ) -> str:
        """Write this identification's :meth:`verify` verdict as JSON.

        Args:
            output_path: Explicit file path. If omitted, defaults to
                ``{output_dir}/identification_verification.json``.
            output_dir: Directory used when ``output_path`` is omitted.
            thresholds: Forwarded to :meth:`verify`.
            scope: Forwarded to :meth:`verify`; default prediction acceptance.

        Returns:
            str: The path the JSON verdict was written to.
        """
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
            output_path = join(output_dir, "identification_verification.json")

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

    def plot_results(self):
        """Plot identification results using unified results manager."""
        if not hasattr(self, "result") or self.result is None:
            logger.warning("No identification results to plot. Run solve() first.")
            return

        def _basic_plots():
            try:
                import matplotlib.pyplot as plt

                # Extract data from self.result dictionary
                tau_measured = self.result.get("torque processed", np.array([]))
                tau_identified = self.result.get("torque estimated", np.array([]))
                parameter_values = self.result.get(
                    "base parameters values", np.array([])
                )

                if len(tau_measured) == 0 or len(tau_identified) == 0:
                    logger.warning("No torque data available for plotting")
                    return

                plt.figure(figsize=(12, 8))

                plt.subplot(2, 1, 1)
                plt.plot(tau_measured, label="Measured (with noise)", alpha=0.7)
                plt.plot(tau_identified, label="Identified", alpha=0.7)
                plt.xlabel("Sample")
                plt.ylabel("Torque (Nm)")
                plt.title(
                    f"{self.__class__.__name__} Torque Comparison"
                    + ("" if self.selected is None else " (base fit)")
                )
                plt.legend()
                plt.grid(True, alpha=0.3)

                plt.subplot(2, 1, 2)
                if len(parameter_values) > 0:
                    plt.bar(
                        range(len(parameter_values)),
                        parameter_values,
                        alpha=0.7,
                        label="Base Parameters",
                    )
                    plt.xlabel("Parameter Index")
                    plt.ylabel("Parameter Value")
                    plt.title("Identified Base Parameters")
                    plt.legend()
                    plt.grid(True, alpha=0.3)

                plt.tight_layout()
                plt.show()

            except ImportError:
                logger.warning("matplotlib not available for plotting")
            except Exception as e:
                logger.warning(f"Plotting failed: {e}")

        # Use pre-initialized results manager if available, else go straight
        # to the basic-plotting fallback.
        if hasattr(self, "results_manager") and self.results_manager is not None:
            plot_with_fallback(
                lambda: self.results_manager.plot_identification_results(
                    n_joints=len(self._fit_blocks()),
                    joint_names=self.fit_joints(),
                ),
                _basic_plots,
                logger,
                "identification",
            )
        else:
            _basic_plots()

    def save_results(self, output_dir="results"):
        """Save identification results using unified results manager.

        Returns:
            dict: format or file name -> path written; ``None`` when there
            is no result yet.

        Raises:
            Exception: Whatever the writer raised. A failed save is not
                reported as a return value.
        """
        if not hasattr(self, "result") or self.result is None:
            logger.warning("No identification results to save. Run solve() first.")
            return

        # Use pre-initialized results manager if available
        if hasattr(self, "results_manager") and self.results_manager is not None:
            # Save using unified manager with self.result data
            saved_files = self.results_manager.save_results(
                output_dir=output_dir, save_formats=["yaml", "csv", "npz"]
            )

            logger.info("Identification results saved using ResultsManager")
            for fmt, path in saved_files.items():
                logger.info(f"  {fmt}: {path}")

            return saved_files

        # Basic saving when no ResultsManager was set up
        import os
        import yaml
        import datetime

        os.makedirs(output_dir, exist_ok=True)

        # Extract data from self.result dictionary
        parameter_values = self.result.get("base parameters values", np.array([]))
        parameter_names = self.result.get("base parameters names", [])
        condition_number = self.result.get("condition number", 0)
        rmse_norm = self.result.get("rmse norm (N/m)", 0)
        std_dev_param = self.result.get("std dev of estimated param", np.array([]))

        results_dict = {
            "base_parameters": (
                parameter_values.tolist()
                if hasattr(parameter_values, "tolist")
                else parameter_values
            ),
            "parameter_names": [str(p) for p in parameter_names],
            "condition_number": float(condition_number),
            "rmse_norm": float(rmse_norm),
            "standard_deviation": (
                std_dev_param.tolist()
                if hasattr(std_dev_param, "tolist")
                else std_dev_param
            ),
        }

        robot_name = self.__class__.__name__.lower().replace("identification", "")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{robot_name}_identification_results_{timestamp}.yaml"

        with open(os.path.join(output_dir, filename), "w") as f:
            yaml.dump(results_dict, f, default_flow_style=False)

        logger.info(f"Results saved to {output_dir}/{filename}")
        return {filename: os.path.join(output_dir, filename)}
