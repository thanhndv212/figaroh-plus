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
Base class for robot optimal configuration generation for calibration.
This module provides a generalized framework for optimal configuration
generation that can be inherited by any robot type (TIAGo, UR10, MATE, etc.).
"""

import logging
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from abc import ABC
from yaml.loader import SafeLoader

# FIGAROH imports
from figaroh.calibration.closed_loops import require_open_chain
from figaroh.calibration.calibration_tools import (
    load_data,
    unified_to_legacy_config,
    calculate_base_kinematics_regressor,
)

from figaroh.utils.config_parser import (
    UnifiedConfigParser,
    create_task_config,
    is_unified_config,
    require_unified_config,
)

# Import from shared modules
from figaroh.utils.error_handling import (
    CalibrationError,
)
from figaroh.utils.results_manager import ResultsManager, plot_with_fallback

# Setup logger for this module
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class BaseOptimalCalibration(ABC):
    """Base class for robot optimal configuration generation for calibration.

    This class implements the framework for generating optimal robot
    configurations that maximize the observability of kinematic parameters
    during calibration. It uses Second-Order Cone Programming (SOCP) to
    solve the D-optimal design problem for parameter estimation.

    The class provides a Template Method pattern where the main workflow
    is defined, but specific optimization strategies can be customized
    by derived classes for different robot types.

    Workflow:
        1. Load candidate configurations from file (CSV or YAML)
        2. Calculate kinematic regressors for all candidates
        3. Compute information matrices for each configuration
        4. Solve SOCP optimization to find optimal subset
        5. Select configurations with significant weights
        6. Visualize and save results

    Key Features:
        - D-optimal experimental design for calibration
        - Support for multiple calibration models (full_params, joint_offset)
        - Automatic minimum configuration calculation
        - SOCP-based optimization with convex relaxation
        - Comprehensive visualization and analysis tools
        - File I/O for configuration management

    Mathematical Background:
        The method maximizes the determinant of the Fisher Information Matrix:
        max det(Σᵢ wᵢ Rᵢᵀ Rᵢ) subject to Σᵢ wᵢ ≤ 1, wᵢ ≥ 0

        Where:
        - Rᵢ is the kinematic regressor for configuration i
        - wᵢ is the weight assigned to configuration i
        - The objective maximizes parameter estimation precision

    Attributes:
        robot: Robot model instance loaded with FIGAROH
        model: Pinocchio robot model
        data: Pinocchio robot data
        calib_config (dict): Calibration parameters from configuration file
        optimal_configurations (dict): Selected optimal configurations
        optimal_weights (ndarray): Weights assigned to configurations
        minNbChosen (int): Minimum number of configurations required

        # Internal computation attributes
        R_rearr (ndarray): Rearranged kinematic regressor matrix
        detroot_whole (float): Determinant root of full information matrix
        w_list (list): Solution weights from SOCP optimization
        w_dict_sort (dict): Sorted weights by configuration index

    Example:
        >>> # Basic usage for TIAGo robot
        >>> from figaroh.robots import TiagoRobot
        >>> robot = TiagoRobot()
        >>>
        >>> # Create optimal calibration instance
        >>> opt_calib = TiagoOptimalCalibration(robot, "config/tiago.yaml")
        >>>
        >>> # Generate optimal configurations
        >>> opt_calib.solve(save_file=True)
        >>>
        >>> # Access results
        >>> print(f"Selected {len(opt_calib.optimal_configurations)} configs")
        >>> print(f"Minimum required: {opt_calib.minNbChosen}")

    See Also:
        BaseCalibration: Main calibration framework
        SOCPOptimizer: Second-order cone programming solver
        TiagoOptimalCalibration: TIAGo-specific implementation
        UR10OptimalCalibration: UR10-specific implementation
    """

    def __init__(self, robot, config_file="config/robot_config.yaml"):
        """Initialize optimal calibration with robot model and configuration.

        Sets up the optimal calibration framework by loading robot parameters,
        initializing optimization attributes, and calculating the minimum
        number of configurations required based on the calibration model.

        The minimum number of configurations is computed to ensure the
        optimization problem is well-posed and identifiable:
        - For full_params: considers all kinematic parameters
        - For joint_offset: considers only joint offset parameters

        Args:
            robot: Robot model instance loaded with FIGAROH. Must have
                  'model' and 'data' attributes for Pinocchio integration.
            config_file (str): Path to YAML configuration file containing
                             calibration parameters, sample file paths, and
                             optimization settings. Defaults to standard path.

        Raises:
            FileNotFoundError: If config_file does not exist
            KeyError: If required parameters missing from configuration
            ValueError: If calibration model type is unsupported

        Side Effects:
            - Loads and stores calibration parameters in self.calib_config
            - Calculates minimum required configurations (self.minNbChosen)
            - Initializes optimization result attributes to None
            - Prints initialization confirmation message

        Example:
            >>> robot = TiagoRobot()
            >>> opt_calib = BaseOptimalCalibration(robot, "config/tiago.yaml")
            TiagoOptimalCalibration initialized
        """
        self.robot = robot
        self.model = robot.model
        self.data = robot.data
        self._config_file = config_file
        self.load_param(config_file)

        # Initialize attributes for optimal calibration
        self.optimal_configurations = None
        self.optimal_weights = None
        self._sampleConfigs_file = self.calib_config.get("sample_configs_file")
        # load_param() only reads the "calibration" task, so the optimal task's
        # own output settings are picked up separately here.
        self._optimal_output_file = self._load_optimal_output_file(config_file)

        # Calculate minimum number of configurations needed
        if self.calib_config["calib_model"] == "full_params":
            self.minNbChosen = (
                int(
                    len(self.calib_config["actJoint_idx"])
                    * 6
                    / self.calib_config["calibration_index"]
                )
                + 1
            )
        elif self.calib_config["calib_model"] == "joint_offset":
            self.minNbChosen = (
                int(
                    len(self.calib_config["actJoint_idx"])
                    / self.calib_config["calibration_index"]
                )
                + 1
            )

        logger.info(f"{self.__class__.__name__} initialized")

    def initialize(self):
        """Initialize the optimization process by preparing all required data.

        This method orchestrates the initialization sequence required before
        optimization can begin. It ensures all mathematical components are
        properly computed and cached for efficient optimization.

        The initialization sequence:
        1. Load candidate configurations from external files
        2. Calculate kinematic regressors for all configurations
        3. Compute determinant root of the full information matrix

        Prerequisites:
            - Robot model and parameters must be loaded
            - Configuration file must specify valid sample data paths

        Side Effects:
            - Sets self.q_measured with candidate joint configurations
            - Sets self.R_rearr with rearranged kinematic regressor
            - Sets self._subX_dict and self._subX_list with info matrices
            - Sets self.detroot_whole with full matrix determinant root

        Raises:
            ValueError: If sample configuration file is invalid or missing
            RuntimeError: If regressor calculation fails

        See Also:
            load_candidate_configurations: Configuration data loading
            calculate_regressor: Kinematic regressor computation
            calculate_detroot_whole: Information matrix analysis
        """
        self.load_candidate_configurations()
        self.calculate_regressor()
        self.calculate_detroot_whole()

    def solve(self, save_file=False, selection_method="threshold", **selection_kwargs):
        """Solve the optimal configuration selection problem.

        This is the main entry point that orchestrates the complete optimal
        configuration generation workflow. It automatically handles
        initialization if not already performed, solves the SOCP optimization,
        and provides comprehensive results analysis.

        The method implements the complete D-optimal design workflow:
        1. Initialize data and regressors (if needed)
        2. Solve SOCP optimization for optimal weights
        3. Select configurations with significant weights
        4. Optionally save results to files
        5. Generate visualization plots

        Args:
            save_file (bool): Whether to save optimal configurations to YAML
                            file in results directory. Default False.
            selection_method (str): "threshold" (default) or "iroc" -- see
                            calculate_optimal_configurations for what each
                            one does.
            **selection_kwargs: Forwarded to calculate_optimal_configurations
                            (e.g. iroc_rel_tol, iroc_patience when
                            selection_method="iroc").

        Side Effects:
            - Updates self.optimal_configurations with selected configs
            - Updates self.optimal_weights with optimization weights
            - Creates visualization plots
            - May create output files if save_file=True
            - Prints progress and results to console

        Raises:
            RuntimeError: If minimum configuration requirement not met
            ValueError: If optimization problem is infeasible
            IOError: If file saving fails (logged as warning)

        Example:
            >>> opt_calib = TiagoOptimalCalibration(robot)
            >>> opt_calib.solve(save_file=True)
            12 configs are chosen: [0, 5, 12, 18, ...]
            Optimal configurations written to file successfully

        See Also:
            initialize: Data preparation workflow
            calculate_optimal_configurations: Core optimization solver
            plot: Results visualization
            save_results: File output management
        """
        if not hasattr(self, "R_rearr"):
            self.initialize()
        self.calculate_optimal_configurations(
            selection_method=selection_method, **selection_kwargs
        )
        if save_file:
            try:
                self.save_results()
                logger.info("Optimal configurations written to file successfully")
            except Exception as e:
                logger.warning(f"Could not write to file: {e}")
        self.plot()

    def load_param(self, config_file: str, setting_type: str = "calibration"):
        """Load calibration parameters from YAML configuration file.

        Only the unified configuration format is supported; a legacy flat
        config raises an error naming ``figaroh.utils.config_migration``.

        Args:
            config_file (str): Path to a unified configuration file
            setting_type (str): Configuration section to load
        """
        try:
            logger.info(f"Loading config from {config_file}")

            # The legacy flat format was removed in 1.0
            require_unified_config(config_file)
            parser = UnifiedConfigParser(config_file)
            unified_config = parser.parse()
            unified_calib_config = create_task_config(
                self.robot, unified_config, setting_type
            )
            # Convert unified format to the calib_config dict
            self.calib_config = unified_to_legacy_config(
                self.robot, unified_calib_config
            )
            require_open_chain(self.calib_config, "optimal calibration")

        except FileNotFoundError:
            raise CalibrationError(f"Configuration file not found: {config_file}")
        except Exception as e:
            raise CalibrationError(f"Failed to load configuration: {e}")

    def load_candidate_configurations(self):
        """Load candidate joint configurations from external data files.

        Reads robot joint configurations from CSV or YAML files that serve
        as the candidate pool for optimization. The method supports multiple
        file formats and automatically updates the sample count parameter.

        Supported formats:
        - CSV: Standard measurement data format with joint configurations
        - YAML: Structured format with named joints and configurations

        The YAML format expects:
        ```yaml
        calibration_joint_names: [joint1, joint2, ...]
        calibration_joint_configurations: [[q1_1, q1_2, ...], [q2_1, ...]]
        ```

        Side Effects:
            - Sets self.q_measured with loaded joint configurations
            - Updates self.calib_config["NbSample"] with actual sample count
            - May load self._configs for YAML format data

        Raises:
            ValueError: If sample_configs_file not specified in configuration
                       or if file format is not supported
            FileNotFoundError: If specified data file does not exist

        Example:
            >>> # Assuming config specifies "data/candidate_configs.yaml"
            >>> opt_calib.load_candidate_configurations()
            >>> print(opt_calib.q_measured.shape)  # (1000, 7) for TIAGo
        """
        from figaroh.calibration.calibration_tools import get_idxq_from_jname

        if self._sampleConfigs_file is None:
            raise ValueError("sample_configs_file not specified in " "configuration")

        if "csv" in self._sampleConfigs_file:
            _, self.q_measured = load_data(
                self._data_path, self.model, self.calib_config, []
            )
        elif "yaml" in self._sampleConfigs_file:
            with open(self._sampleConfigs_file, "r") as file:
                self._configs = yaml.load(file, Loader=yaml.SafeLoader)

            q_jointNames = self._configs["calibration_joint_names"]
            q_jointConfigs = np.array(
                self._configs["calibration_joint_configurations"]
            ).T

            df = pd.DataFrame.from_dict(dict(zip(q_jointNames, q_jointConfigs)))

            q = np.zeros([len(df), self.robot.q0.shape[0]])
            for i in range(len(df)):
                for j, name in enumerate(q_jointNames):
                    jointidx = get_idxq_from_jname(self.model, name)
                    q[i, jointidx] = df[name][i]
            self.q_measured = q

            # update number of samples
            self.calib_config["NbSample"] = self.q_measured.shape[0]
        else:
            raise ValueError("Data file format not supported. Use CSV or YAML format.")

    def calculate_regressor(self):
        """Calculate kinematic regressors and information matrices.

        Computes the kinematic regressor matrices that relate kinematic
        parameter variations to end-effector pose changes. This is the
        mathematical foundation for the optimization problem.

        The method performs several key computations:
        1. Calculate base kinematic regressors for all configurations
        2. Rearrange regressor matrix by sample order for efficiency
        3. Compute individual information matrices for each configuration
        4. Store results for optimization access

        Mathematical Background:
            For each configuration i, the regressor Rᵢ satisfies:
            δx = Rᵢ δθ
            where δx is pose variation and δθ is parameter variation.

            The information matrix is: Xᵢ = RᵢᵀRᵢ

        Side Effects:
            - Sets self.R_rearr with rearranged kinematic regressor
            - Sets self._subX_list with list of information matrices
            - Sets self._subX_dict with indexed information matrices
            - Prints parameter names for verification

        Returns:
            bool: True if calculation successful

        Prerequisites:
            - Joint configurations must be loaded (self.q_measured)
            - Robot model and parameters must be initialized

        See Also:
            calculate_base_kinematics_regressor: Core regressor computation
            rearrange_rb: Matrix rearrangement for optimization
            sub_info_matrix: Information matrix decomposition
        """
        (
            Rrand_b,
            R_b,
            R_e,
            paramsrand_base,
            paramsrand_e,
        ) = calculate_base_kinematics_regressor(
            self.q_measured, self.model, self.data, self.calib_config
        )

        # Rearrange the kinematic regressor by sample numbered order
        self.R_rearr = self.rearrange_rb(R_b, self.calib_config)
        subX_list, subX_dict = self.sub_info_matrix(self.R_rearr, self.calib_config)
        self._subX_dict = subX_dict
        self._subX_list = subX_list
        return True

    def calculate_detroot_whole(self):
        """Calculate determinant root of complete information matrix.

        Computes the determinant root of the full Fisher Information Matrix
        formed by all candidate configurations. This serves as the theoretical
        upper bound for the D-optimality criterion and is used for
        performance comparison.

        Mathematical Background:
            M_full = R^T R  (full regressor)
            detroot_whole = det(M_full)^(1/n) / sqrt(n)

            This represents the geometric mean of eigenvalues, normalized
            by matrix dimension for scale independence.

        Side Effects:
            - Sets self.detroot_whole with computed determinant root
            - Prints the computed value for verification

        Prerequisites:
            - Kinematic regressor must be calculated (self.R_rearr)
            - Requires picos library for determinant computation

        Raises:
            RuntimeError: If regressor calculation fails
            ImportError: If picos library not available

        See Also:
            calculate_regressor: Prerequisites for this computation
            plot: Uses this value for performance comparison
        """
        import picos as pc

        # Not an assert: the call computes the regressor and must run under -O.
        if not self.calculate_regressor():
            raise RuntimeError("Regressor calculation failed.")
        M_whole = np.matmul(self.R_rearr.T, self.R_rearr)
        self.detroot_whole = pc.DetRootN(M_whole) / np.sqrt(M_whole.shape[0])
        logger.info(f"detrootn of whole matrix: {self.detroot_whole}")

    def rearrange_rb(self, R_b, calib_config):
        """rearrange the kinematic regressor by sample numbered order"""
        Rb_rearr = np.empty_like(R_b)
        for i in range(calib_config["calibration_index"]):
            for j in range(calib_config["NbSample"]):
                Rb_rearr[j * calib_config["calibration_index"] + i, :] = R_b[
                    i * calib_config["NbSample"] + j
                ]
        return Rb_rearr

    def sub_info_matrix(self, R, calib_config):
        """Decompose regressor into individual configuration info matrices.

        Creates separate information matrices for each configuration by
        extracting the corresponding rows from the full regressor matrix.
        This decomposition enables individual configuration evaluation
        in the optimization process.

        Args:
            R (ndarray): Full rearranged kinematic regressor matrix
            calib_config (dict): Calibration parameters including sample count
                         and calibration index

        Returns:
            tuple: (subX_list, subX_dict) where:
                - subX_list: List of information matrices (RᵢᵀRᵢ)
                - subX_dict: Dictionary mapping config index to matrix

        Mathematical Details:
            For configuration i:
            Rᵢ = R[i*idx:(i+1)*idx, :]  (extract rows)
            Xᵢ = RᵢᵀRᵢ  (information matrix)

        Example:
            >>> R_full = np.random.rand(6000, 42)  # 1000 configs, 6 DOF
            >>> subX_list, subX_dict = self.sub_info_matrix(R_full, calib_config)
            >>> print(len(subX_list))  # 1000
            >>> print(subX_dict[0].shape)  # (42, 42)
        """
        subX_list = []
        idex = calib_config["calibration_index"]
        for it in range(calib_config["NbSample"]):
            sub_R = R[it * idex : (it * idex + idex), :]
            subX = np.matmul(sub_R.T, sub_R)
            subX_list.append(subX)
        subX_dict = dict(
            zip(
                np.arange(
                    calib_config["NbSample"],
                ),
                subX_list,
            )
        )
        return subX_list, subX_dict

    def calculate_optimal_configurations(
        self,
        selection_method="threshold",
        iroc_rel_tol=1e-3,
        iroc_patience=3,
    ):
        """Solve SOCP optimization to find optimal configuration subset.

        This is the core optimization method that solves the D-optimal
        experimental design problem using Second-Order Cone Programming.
        The method finds weights for each candidate configuration that
        maximize the determinant of the Fisher Information Matrix.

        Optimization Problem:
            maximize det(Σᵢ wᵢ Xᵢ)^(1/n)
            subject to: Σᵢ wᵢ ≤ 1, wᵢ ≥ 0

            Where Xᵢ are information matrices and wᵢ are configuration weights.

        Selection Process:
            1. Solve SOCP optimization for optimal (continuous-relaxation)
               weights
            2. Select a discrete subset from the weight ranking, via one of
               two interchangeable strategies (``selection_method``):

               - ``"threshold"`` (default, original behavior): keep every
                 configuration whose weight exceeds ``eps_opt`` (1e-5).
                 Simple, but says nothing about *how many* configurations
                 are actually enough -- it only discards the ones the SOCP
                 relaxation assigned essentially zero weight.
               - ``"iroc"``: rank-and-incrementally-test against the
                 normalized D-optimality criterion (the same quantity
                 :meth:`plot` already computes for visualization, here used
                 as a stopping rule instead): grow the selected subset one
                 configuration at a time in weight-rank order and stop at
                 the first point where the criterion's relative gain stays
                 below ``iroc_rel_tol`` for ``iroc_patience`` consecutive
                 configurations in a row (a plateau) -- i.e. an automatic,
                 data-driven minimal configuration count, rather than a
                 fixed threshold on individual weights. See
                 :meth:`_select_by_iroc`.
            3. Verify minimum configuration requirement is met
            4. Store selected configurations and weights

        Args:
            selection_method (str): "threshold" or "iroc" (see above).
            iroc_rel_tol (float): Relative-gain plateau tolerance, only
                used when ``selection_method="iroc"``.
            iroc_patience (int): Number of consecutive sub-tolerance gains
                required to declare a plateau, only used when
                ``selection_method="iroc"``.

        Side Effects:
            - Sets self.w_list with optimization solution weights
            - Sets self.w_dict_sort with sorted weight dictionary
            - Sets self.o1_history with the incremental D-optimality
              criterion trace when selection_method="iroc" (for
              inspection/plotting)
            - Sets self.optimal_configurations with selected configs
            - Sets self.optimal_weights with final weight values
            - Sets self.nb_chosen with number of selected configurations
            - Prints timing information and selection results

        Returns:
            bool: True if optimization successful and feasible

        Raises:
            RuntimeError: If regressor calculation fails or if insufficient
                          configurations selected (infeasible design)
            ValueError: If selection_method is not "threshold" or "iroc"

        Example:
            >>> opt_calib.calculate_optimal_configurations()
            solve time of socp: 2.35 seconds
            12 configs are chosen: [0, 5, 12, 18, 23, ...]
            >>> opt_calib.calculate_optimal_configurations(
            ...     selection_method="iroc"
            ... )
            9 configs are chosen: [0, 5, 12, 18, 23, 7, 14, 2, 9]

        See Also:
            SOCPOptimizer: The optimization solver implementation
            calculate_regressor: Required prerequisite computation
            _select_by_iroc: The O1-plateau automatic count selection
        """
        import time

        # Not an assert: the call computes the regressor and must run under -O.
        if not self.calculate_regressor():
            raise RuntimeError("Regressor calculation failed.")

        # Picos optimization (A-optimality, C-optimality, D-optimality)
        prev_time = time.time()
        SOCP_algo = SOCPOptimizer(self._subX_dict, self.calib_config)
        self.w_list, self.w_dict_sort = SOCP_algo.solve()
        solve_time = time.time() - prev_time
        logger.info(f"solve time of socp: {solve_time}")

        if selection_method == "threshold":
            chosen_config = self._select_by_threshold()
        elif selection_method == "iroc":
            chosen_config = self._select_by_iroc(iroc_rel_tol, iroc_patience)
        else:
            raise ValueError(
                "selection_method must be 'threshold' or 'iroc', got "
                f"{selection_method!r}."
            )

        if len(chosen_config) < self.minNbChosen:
            raise RuntimeError(
                "Infeasible design, try to increase NbSample "
                f"({len(chosen_config)} chosen, {self.minNbChosen} needed)."
            )

        logger.info(f"{len(chosen_config)} configs are chosen: {chosen_config}")
        self.nb_chosen = len(chosen_config)

        # Store optimal configurations and weights
        opt_ids = chosen_config
        opt_configs_values = []
        for opt_id in opt_ids:
            opt_configs_values.append(
                self._configs["calibration_joint_configurations"][opt_id]
            )
        self.optimal_configurations = self._configs.copy()
        self.optimal_configurations["calibration_joint_configurations"] = list(
            opt_configs_values
        )
        self.optimal_weights = self.w_list
        return True

    def _select_by_threshold(self):
        """Original selection rule: keep every ranked configuration whose
        SOCP weight exceeds ``eps_opt``. Sets ``self.eps_opt``."""
        self.eps_opt = 1e-5
        return [i for i in self.w_dict_sort if self.w_dict_sort[i] > self.eps_opt]

    def _select_by_iroc(self, rel_tol=1e-3, patience=3):
        """Automatic minimal-configuration-count selection via incremental
        D-optimality plateau detection ("IROC": Information Ranking for
        Optimal Calibration).

        The SOCP relaxation (:class:`SOCPOptimizer`) already ranks every
        candidate configuration by weight in ``self.w_dict_sort``. Instead
        of thresholding those weights individually (:meth:`_select_by_threshold`),
        this walks down the ranking and, at each candidate count ``k``,
        evaluates the same normalized D-optimality criterion
        :meth:`plot` uses for its diagnostic curve::

            O1(k) = det(Σ_{i in top-k} w_i · X_i)^(1/n) / sqrt(k)

        Since the ranking already orders configurations from most to least
        informative, ``O1(k)`` increases quickly at first and flattens out
        once further configurations stop adding meaningfully independent
        information. This stops at the first ``k`` after which the
        relative gain in ``O1`` stays below ``rel_tol`` for ``patience``
        consecutive steps in a row (so a single small dip doesn't trigger
        an early, spurious stop), and backs off to the count just before
        that plateau began -- i.e. it picks the elbow of the curve
        automatically, rather than requiring a hand-picked configuration
        count or per-weight threshold.

        Args:
            rel_tol (float): Minimum relative gain in O1(k) (vs. O1(k-1))
                that still counts as "still improving".
            patience (int): Number of consecutive sub-``rel_tol`` gains
                required before declaring a plateau and stopping.

        Returns:
            list: Chosen configuration indices (top-``k`` of the ranking,
            for the selected ``k``).

        Side Effects:
            - Sets self.o1_history: the O1(k) trace, k = minNbChosen..k_stop,
              for inspection/plotting.

        See Also:
            calculate_optimal_configurations: entry point (selection_method="iroc")
            plot: uses the same O1 criterion for its diagnostic curve
        """
        import picos as pc

        ranked = list(self.w_dict_sort.keys())
        max_k = len(ranked)
        o1_history = []
        flat_run = 0
        chosen_k = min(self.minNbChosen, max_k)

        for k in range(self.minNbChosen, max_k + 1):
            keys_k = ranked[:k]
            M_k = pc.sum(self.w_dict_sort[i] * self._subX_list[i] for i in keys_k)
            o1 = float(pc.DetRootN(M_k)) / np.sqrt(k)
            o1_history.append(o1)
            chosen_k = k

            if len(o1_history) > 1:
                prev = o1_history[-2]
                rel_gain = (o1 - prev) / prev if prev > 1e-12 else float("inf")
                if rel_gain < rel_tol:
                    flat_run += 1
                    if flat_run >= patience:
                        chosen_k = max(self.minNbChosen, k - patience)
                        break
                else:
                    flat_run = 0

        self.o1_history = o1_history
        logger.info(
            f"IROC selection: stopped at {chosen_k}/{max_k} configs "
            f"(O1 plateau, rel_tol={rel_tol}, patience={patience})"
        )
        return ranked[:chosen_k]

    def plot(self):
        """Generate comprehensive visualization of optimization results.

        Creates dual-panel plots that provide insight into the optimization
        quality and configuration selection process. The visualizations help
        assess the efficiency of the selected configuration subset.

        Plot Components:
        1. D-optimality criterion vs. number of configurations
           - Shows how information matrix determinant improves with
             additional configurations
           - Normalized against theoretical maximum (all configurations)
           - Helps identify diminishing returns point

        2. Configuration weights in logarithmic scale
           - Displays weight assigned to each candidate configuration
           - Configurations above threshold (eps_opt) are selected
           - Shows selection boundary and weight distribution

        Prerequisites:
            - Optimization must be completed (optimal_configurations available)
            - Information matrices must be computed

        Side Effects:
            - Creates matplotlib figure with two subplots
            - Displays plots using plt.show()
            - May block execution until plots are closed

        Returns:
            bool: True if plotting successful

        Mathematical Details:
            D-optimality ratio = detroot_whole / det(selected_subset)
            This ratio approaches 1.0 as selected subset approaches optimality.

        Example:
            >>> opt_calib.solve()
            >>> # Plot is automatically generated, or call manually:
            >>> opt_calib.plot()

        See Also:
            calculate_optimal_configurations: Generates data for plotting
            calculate_detroot_whole: Provides normalization reference
        """
        import picos as pc

        if getattr(self, "optimal_configurations", None) is None:
            raise RuntimeError("Calculate optimal configurations first.")

        # Plotting
        det_root_list = []
        n_key_list = []

        # Calculate det_root_list and n_key_list
        for nbc in range(self.minNbChosen, self.calib_config["NbSample"] + 1):
            n_key = list(self.w_dict_sort.keys())[0:nbc]
            n_key_list.append(n_key)
            M_i = pc.sum(self.w_dict_sort[i] * self._subX_list[i] for i in n_key)
            det_root_list.append(pc.DetRootN(M_i) / np.sqrt(nbc))

        # Create subplots
        fig, ax = plt.subplots(2)

        # Plot D-optimality criterion
        ratio = self.detroot_whole / det_root_list[-1]
        plot_range = self.calib_config["NbSample"] - self.minNbChosen
        ax[0].set_ylabel("D-optimality criterion", fontsize=20)
        ax[0].tick_params(axis="y", labelsize=18)
        ax[0].plot(ratio * np.array(det_root_list[:plot_range]))
        ax[0].spines["top"].set_visible(False)
        ax[0].spines["right"].set_visible(False)
        ax[0].grid(True, linestyle="--")

        # Plot quality of estimation
        ax[1].set_ylabel("Weight values (log)", fontsize=20)
        ax[1].set_xlabel("Data sample", fontsize=20)
        ax[1].tick_params(axis="both", labelsize=18)
        ax[1].tick_params(axis="y", labelrotation=30)
        ax[1].scatter(
            np.arange(len(list(self.w_dict_sort.values()))),
            list(self.w_dict_sort.values()),
        )
        ax[1].set_yscale("log")
        ax[1].spines["top"].set_visible(False)
        ax[1].spines["right"].set_visible(False)
        ax[1].grid(True, linestyle="--")
        plt.show()

        return True

    def plot_results(self):
        """Plot optimal calibration results using unified results manager."""
        if (
            not hasattr(self, "optimal_configurations")
            or self.optimal_configurations is None
        ):
            logger.warning(
                "No optimal configuration results to plot. Run solve() first."
            )
            return

        def _basic_plots():
            fig, ax = plt.subplots(1, 2, figsize=(14, 6))

            ax[0].bar(
                list(self.w_dict_sort.keys()),
                list(self.w_dict_sort.values()),
            )
            ax[0].set_xlabel("Configuration indices")
            ax[0].set_ylabel("Weights")
            ax[0].set_title("Chosen configurations")
            ax[0].spines["top"].set_visible(False)
            ax[0].spines["right"].set_visible(False)
            ax[0].grid(True, linestyle="--")

            ax[1].bar(
                list(self.w_dict_sort.keys()),
                list(self.w_dict_sort.values()),
            )
            ax[1].set_yscale("log")
            ax[1].spines["top"].set_visible(False)
            ax[1].spines["right"].set_visible(False)
            ax[1].grid(True, linestyle="--")
            plt.show()

        def _managed_plot():
            robot_name = self.calib_config.get("robot_name", self.model.name)
            results_manager = ResultsManager("optimal_calibration", robot_name)
            weights = (
                np.array(list(self.w_dict_sort.values()))
                if hasattr(self, "w_dict_sort")
                else np.array([])
            )
            results_manager.plot_optimal_calibration_results(
                configurations=self.optimal_configurations,
                weights=weights,
                title="Optimal Calibration Configuration Results",
            )

        plot_with_fallback(_managed_plot, _basic_plots, logger, "optimal_calibration")

    @staticmethod
    def _load_optimal_output_file(config_file):
        """Read ``tasks.optimal_configuration.output.output_file`` if present.

        ``load_param`` deliberately loads only the ``calibration`` task, so this
        reads the optimal task's output setting separately. Best-effort: a missing block, or an unreadable file all yield ``None`` and
        leave the default output location in place.

        Args:
            config_file (str): Path to the configuration file.

        Returns:
            str or None: Configured output file path, or None when unset.
        """
        try:
            if not is_unified_config(config_file):
                return None
            with open(config_file, "r") as f:
                raw = yaml.load(f, Loader=SafeLoader) or {}
            output = (
                raw.get("tasks", {}).get("optimal_configuration", {}).get("output", {})
            )
            path = output.get("output_file")
            # Guard the YAML `None`/`""` trap: a bare `None` in YAML parses as
            # the *string* "None", which is not a usable path.
            if not path or str(path).strip() in ("None", "null", "~"):
                return None
            return str(path)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Could not read optimal output_file: %s", e)
            return None

    def get_optimal_output_dir(self, default="results"):
        """Return the directory optimal-configuration results are written to.

        Honours the directory component of the configured
        ``tasks.optimal_configuration.output.output_file``. The *filename* is
        managed by :class:`ResultsManager` (timestamped, one file per format),
        so only the directory part of that setting is used.

        Args:
            default (str): Directory to use when nothing is configured.

        Returns:
            str: Output directory path.
        """
        configured = getattr(self, "_optimal_output_file", None)
        if not configured:
            return default
        return os.path.dirname(configured) or default

    def count_optimal_configurations(self):
        """Return the number of selected configurations.

        ``optimal_configurations`` is a *dict* holding the joint names alongside
        the selected joint configurations, so ``len()`` on it counts keys (2),
        not configurations. Always go through this helper.

        Returns:
            int: Number of selected joint configurations, 0 if none.
        """
        configs = getattr(self, "optimal_configurations", None)
        if not configs:
            return 0
        return len(configs.get("calibration_joint_configurations", []))

    def save_results(self, output_dir=None):
        """Save optimal configuration results using unified results manager.

        Args:
            output_dir (str, optional): Directory to write results into. When
                omitted, the directory configured under the unified config's
                ``tasks.optimal_configuration.output.output_file`` is used, and
                failing that ``"results"``.
        """
        if (
            not hasattr(self, "optimal_configurations")
            or self.optimal_configurations is None
        ):
            logger.warning(
                "No optimal configuration results to save. Run solve() first."
            )
            return

        if output_dir is None:
            output_dir = self.get_optimal_output_dir()

        try:
            # Initialize results manager
            robot_name = self.calib_config.get("robot_name", self.model.name)
            results_manager = ResultsManager("optimal_calibration", robot_name)

            # Prepare results dictionary
            results_dict = {
                "optimal_configurations": self.optimal_configurations,
                "selected_weights": (
                    self.w_dict_sort if hasattr(self, "w_dict_sort") else {}
                ),
                "minimum_configurations": getattr(self, "minNbChosen", 0),
                "configuration_count": self.count_optimal_configurations(),
                "calibration_config": self.calib_config,
            }

            # D-optimality determinant root of the full information matrix.
            # Named after what it is: this is NOT a condition number.
            if hasattr(self, "detroot_whole"):
                results_dict["d_optimality_detroot"] = float(self.detroot_whole)

            # Save using unified manager
            saved_files = results_manager.save_results(
                results_dict, output_dir, save_formats=["yaml", "csv"]
            )

            return saved_files

        except ImportError:
            # Fallback to existing saving
            import os
            import yaml

            os.makedirs(output_dir, exist_ok=True)

            robot_name = self.calib_config.get("robot_name", self.model.name)
            filename = f"{robot_name}_optimal_configurations.yaml"

            with open(os.path.join(output_dir, filename), "w") as stream:
                try:
                    yaml.dump(
                        self.optimal_configurations,
                        stream,
                        sort_keys=False,
                        default_flow_style=True,
                    )
                except yaml.YAMLError as exc:
                    logger.error(exc)
            logger.info(f"Results saved to {output_dir}/{filename}")

            return {"yaml": os.path.join(output_dir, filename)}


# SOCP Optimizer class used by BaseOptimalCalibration
class SOCPOptimizer:
    """Second-Order Cone Programming optimizer for configuration selection.

    Implements the mathematical optimization for D-optimal experimental design
    using Second-Order Cone Programming (SOCP). This class formulates and
    solves the convex optimization problem that maximizes the determinant
    of the Fisher Information Matrix.

    Mathematical Formulation:
        maximize t
        subject to: t ≤ det(Σᵢ wᵢ Xᵢ)^(1/n)
                   Σᵢ wᵢ ≤ 1
                   wᵢ ≥ 0

        Where:
        - t is auxiliary variable for objective
        - wᵢ are configuration weights
        - Xᵢ are information matrices
        - n is matrix dimension

    The problem is solved using the CVXOPT solver with picos interface.

    Attributes:
        pool (dict): Dictionary of information matrices indexed by config ID
        calib_config (dict): Calibration parameters including sample count
        problem: Picos optimization problem instance
        w: Decision variable for configuration weights
        t: Auxiliary variable for determinant objective
        solution: Optimization solution object

    Example:
        >>> optimizer = SOCPOptimizer(subX_dict, calib_config)
        >>> weights, sorted_weights = optimizer.solve()
        >>> print(f"Optimization status: {optimizer.solution.status}")
    """

    def __init__(self, subX_dict, calib_config):
        import picos as pc

        self.pool = subX_dict
        self.calib_config = calib_config
        self.problem = pc.Problem()
        self.w = pc.RealVariable("w", self.calib_config["NbSample"], lower=0)
        self.t = pc.RealVariable("t", 1)

    def add_constraints(self):
        import picos as pc

        Mw = pc.sum(
            self.w[i] * self.pool[i] for i in range(self.calib_config["NbSample"])
        )
        self.problem.add_constraint(1 | self.w <= 1)
        self.problem.add_constraint(self.t <= pc.DetRootN(Mw))

    def set_objective(self):
        self.problem.set_objective("max", self.t)

    def solve(self):
        self.add_constraints()
        self.set_objective()
        self.solution = self.problem.solve(solver="cvxopt")

        w_list = []
        for i in range(self.w.dim):
            w_list.append(float(self.w.value[i]))
        logger.info(f"sum of all element in vector solution: {sum(w_list)}")

        # to dict
        w_dict = dict(zip(np.arange(self.calib_config["NbSample"]), w_list))
        w_dict_sort = dict(reversed(sorted(w_dict.items(), key=lambda item: item[1])))
        return w_list, w_dict_sort


# DetMax Optimizer class
class Detmax:
    """Determinant Maximization optimizer using greedy exchange algorithm.

    This class implements a heuristic optimization algorithm for D-optimal
    experimental design that uses a greedy exchange strategy to find
    near-optimal configuration subsets. Unlike the SOCP approach, this
    method provides a combinatorial solution that directly selects
    discrete configurations.

    Algorithm Overview:
        The DetMax algorithm uses an iterative exchange procedure:
        1. Initialize with a random subset of configurations
        2. Iteratively add the configuration that maximally improves
           the determinant criterion
        3. Remove the configuration whose absence minimally degrades
           the determinant criterion
        4. Repeat until convergence (no beneficial exchanges)

    Mathematical Background:
        The algorithm maximizes det(Σᵢ∈S Xᵢ)^(1/n) where:
        - S is the selected configuration subset
        - Xᵢ are information matrices for configurations
        - n is the matrix dimension

        This is a discrete optimization problem (vs continuous SOCP).

    Advantages:
        - Provides exact discrete solution (no weight thresholding)
        - Computationally efficient for small to medium problems
        - Intuitive greedy strategy with good convergence properties
        - No external optimization solvers required

    Limitations:
        - May converge to local optima (not globally optimal)
        - Performance depends on random initialization
        - Computational complexity grows with candidate pool size

    Attributes:
        pool (dict): Dictionary of information matrices indexed by config ID
        nd (int): Number of configurations to select
        cur_set (list): Current configuration subset being evaluated
        fail_set (list): Configurations that failed selection criteria
        opt_set (list): Final optimal configuration subset
        opt_critD (list): Evolution of determinant criterion during
                        optimization

    Example:
        >>> # Create DetMax optimizer
        >>> detmax = Detmax(subX_dict, num_configs=12)
        >>>
        >>> # Run optimization
        >>> criterion_history = detmax.main_algo()
        >>>
        >>> # Get selected configurations
        >>> selected_configs = detmax.cur_set
        >>> final_criterion = criterion_history[-1]
        >>>
        >>> print(f"Selected {len(selected_configs)} configurations")
        >>> print(f"Final D-optimality: {final_criterion:.4f}")

    See Also:
        SOCPOptimizer: Alternative SOCP-based optimization approach
        BaseOptimalCalibration: Main calibration framework
    """

    def __init__(self, candidate_pool, NbChosen):
        """Initialize DetMax optimizer with candidate pool and target size.

        Sets up the determinant maximization optimizer with the candidate
        configuration pool and specifies the number of configurations to
        select in the final optimal subset.

        Args:
            candidate_pool (dict): Dictionary mapping configuration indices
                                 to their corresponding information matrices.
                                 Keys are configuration IDs, values are
                                 symmetric positive definite matrices.
            NbChosen (int): Number of configurations to select in the optimal
                          subset. Must be less than total candidates and
                          sufficient for parameter identifiability.

        Raises:
            ValueError: If NbChosen exceeds candidate pool size
            TypeError: If candidate_pool is not a dictionary

        Side Effects:
            - Initializes internal tracking lists (cur_set, fail_set, etc.)
            - Stores candidate pool and selection target

        Example:
            >>> # Information matrices dict
            >>> info_matrices = {0: X0, 1: X1, 2: X2, ...}
            >>> optimizer = Detmax(info_matrices, NbChosen=10)
        """
        self.pool = candidate_pool
        self.nd = NbChosen
        self.cur_set = []
        self.fail_set = []
        self.opt_set = []
        self.opt_critD = []

    def get_critD(self, set):
        """Calculate D-optimality criterion for configuration subset.

        Computes the determinant root of the Fisher Information Matrix
        formed by summing the information matrices of configurations
        in the specified subset. This serves as the objective function
        for the determinant maximization algorithm.

        Args:
            set (list): List of configuration indices from the candidate
                       pool to include in the criterion calculation

        Returns:
            float: D-optimality criterion value (determinant root)
                  Higher values indicate better parameter identifiability

        Raises:
            ValueError: If any configuration index not in candidate pool

        Mathematical Details:
            For subset S, computes: det(Σᵢ∈S Xᵢ)^(1/n)
            where Xᵢ are information matrices and n is matrix dimension

        Example:
            >>> subset = [0, 5, 12, 18]  # Configuration indices
            >>> criterion = optimizer.get_critD(subset)
            >>> print(f"D-optimality: {criterion:.6f}")
        """
        import picos as pc

        infor_mat = 0
        for idx in set:
            if idx not in self.pool:
                raise ValueError(f"chosen sample {idx!r} not in candidate pool")
            infor_mat += self.pool[idx]
        return float(pc.DetRootN(infor_mat))

    def main_algo(self, init_set=None):
        """Execute the main determinant maximization algorithm.

        Implements the DETMAX single-exchange algorithm for D-optimal
        experimental design. Each exchange adds the candidate outside the
        current subset that most increases the criterion, then removes the
        member whose absence decreases it least.

        Algorithm Steps:
        1. Start from ``init_set``, or a random subset of target size
        2. Exchange Loop:
           a. ADD PHASE: among the candidates not in the subset, add the one
              that maximally improves the criterion
           b. REMOVE PHASE: remove the member whose removal minimally hurts
           c. Keep the exchange only if the criterion strictly increased
        3. Repeat until no exchange improves the criterion
        4. Return optimization history

        Convergence Condition:
            The algorithm stops when the exchange would remove the
            configuration it just added, or would not increase the
            criterion. Each kept exchange strictly increases the criterion,
            so the loop terminates. The result is a local optimum of this
            add-then-remove step, not necessarily of every pairwise swap.

        Args:
            init_set (list, optional): Starting subset of ``NbChosen``
                distinct candidate indices. Defaults to a random sample
                drawn with the ``random`` module.

        Returns:
            list: History of D-optimality criterion values throughout
                 the optimization process, starting with the initial
                 subset's criterion. Last value is final criterion.

        Raises:
            ValueError: If ``NbChosen`` is not smaller than the pool size, or
                ``init_set`` is not ``NbChosen`` distinct pool indices.

        Side Effects:
            - Sets self.cur_set and self.opt_set to the final subset
            - Sets self.opt_critD to the optimization history
            - Uses random initialization (results may vary between runs)
              unless ``init_set`` is given

        Complexity:
            O(max_iterations × candidate_pool_size × target_subset_size)
            where max_iterations depends on problem structure and
            initialization

        Example:
            >>> optimizer = Detmax(info_matrices, NbChosen=10)
            >>> history = optimizer.main_algo()
            >>> print(f"Converged after {len(history)} iterations")
            >>> print(f"Final subset: {optimizer.cur_set}")
            >>> print(f"Final criterion: {history[-1]:.6f}")

        Note:
            The algorithm may converge to different local optima depending
            on the initial subset. For critical applications, consider
            running it from several starting subsets.
        """
        import random

        # get all indices in the pool
        pool_idx = tuple(self.pool.keys())
        if not 0 < self.nd < len(pool_idx):
            raise ValueError(
                f"NbChosen must be between 1 and {len(pool_idx) - 1} "
                f"for a pool of {len(pool_idx)} candidates, got {self.nd}"
            )

        if init_set is None:
            cur_set = random.sample(pool_idx, self.nd)
        else:
            cur_set = list(init_set)
            if len(set(cur_set)) != self.nd or not set(cur_set) <= set(pool_idx):
                raise ValueError(
                    f"init_set must hold {self.nd} distinct candidate indices"
                )

        cur_critD = self.get_critD(cur_set)
        self.opt_critD = [cur_critD]

        while True:
            # add: the best candidate among those not yet selected
            outside = [k for k in pool_idx if k not in cur_set]
            opt_k = max(outside, key=lambda k: self.get_critD(cur_set + [k]))
            added = cur_set + [opt_k]

            # remove: the member whose absence leaves the largest criterion
            rm_j = max(
                added,
                key=lambda j: self.get_critD([i for i in added if i != j]),
            )
            if rm_j == opt_k:
                break
            new_set = [i for i in added if i != rm_j]
            new_critD = self.get_critD(new_set)
            if new_critD <= cur_critD:
                break

            cur_set, cur_critD = new_set, new_critD
            self.opt_critD.append(cur_critD)

        self.cur_set = cur_set
        self.opt_set = list(cur_set)
        return self.opt_critD
