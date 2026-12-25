"""
Integration API for FIGAROH identification workflows.

Provides the high-level RobotIdentificationSystem class that wraps the
backend abstraction and BaseIdentification workflow into a simple,
one-line API.
"""

import os
import logging
import numpy as np
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass
class IdentificationResult:
    """Container for identification results.

    Attributes:
        phi_base: Identified base parameters
        params_base: Base parameter names
        phi_standard: Reconstructed standard parameters, in the order of
            ``raw["reconstruction"]["params_r"]``. None unless reconstruction
            is enabled and succeeded
        rms_error: RMS error of the identification
        correlation: Correlation between measured and estimated torques
        backend: Name of the backend used
        model_path: Path to the robot model
        config: Configuration used
        raw: Raw result dict from BaseIdentification (for advanced access)
    """

    phi_base: Optional[np.ndarray] = None
    params_base: Optional[list] = None
    phi_standard: Optional[np.ndarray] = None
    rms_error: Optional[float] = None
    correlation: Optional[float] = None
    backend: str = ""
    model_path: str = ""
    config: Optional[dict] = None
    raw: Optional[dict] = None


class _SimpleIdentification:
    """Concrete identification class for the integration API.

    Implements the BaseIdentification interface with a simple CSV-based
    data loading strategy. This wraps BaseIdentification's workflow so
    the integration API can use it without requiring robot-specific
    subclasses.

    Note:
        This is a lightweight wrapper around BaseIdentification.
        For advanced use cases, subclass BaseIdentification directly.
    """

    def __init__(self, robot, config_file="config/robot_config.yaml", data_dir=None):
        # Import here to avoid circular imports at module level
        from ..identification.base_identification import BaseIdentification

        # Store for load_trajectory_data
        self._config_file = config_file
        self._data_dir = data_dir

        # Dynamically create a concrete subclass
        class _ConcreteIdentification(BaseIdentification):
            """Concrete subclass that delegates load_trajectory_data."""

            def load_trajectory_data(self, data_source=None):
                return self._outer.load_trajectory_data(data_source)

        # Set the outer reference for delegation
        _ConcreteIdentification._outer = self

        # Create and initialize the identification instance
        self._identification = _ConcreteIdentification(robot, config_file)

    # Forward attribute access to the wrapped identification
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._identification, name)

    def _data_files(self, data_source=None):
        """Paths of the q, dq, ddq and tau files, checked to exist.

        ``data_source`` (a held-out directory) comes first, then the
        ``data_dir`` argument, then the config's ``data_dir``/``data_files``.
        """
        config = self._identification.identif_config
        overrides = config.get("data_files") or {}
        if data_source is not None:
            data_dir = data_source
            # the held-out directory uses the same file names
            overrides = {
                key: os.path.join(data_source, os.path.basename(path))
                for key, path in overrides.items()
                if self._data_dir is None
            }
        elif self._data_dir is not None:
            data_dir, overrides = self._data_dir, {}
        else:
            data_dir = config.get("data_dir")
        if data_dir is None and not overrides:
            raise ValueError(
                "No data source specified. The identification config must "
                "include a 'data_dir' field pointing to trajectory CSV files, "
                "or 'data_files' with explicit file paths."
            )

        files = {}
        for key in ("q", "dq", "ddq", "tau"):
            path = overrides.get(key)
            if path is None and data_dir is not None:
                path = os.path.join(data_dir, f"{key}.csv")
            if path is None or not os.path.exists(path):
                raise FileNotFoundError(
                    f"Data file for '{key}' not found: {path}. "
                    f"Ensure the file exists or specify 'data_files' in config."
                )
            files[key] = path
        return files

    def _active_joints(self):
        """The model's joint objects for ``active_joints``, in that order."""
        model = self._identification.model
        names = self._identification.identif_config.get("active_joints") or []
        known = list(model.names)[1:]
        if not names:
            raise ValueError(
                "The identification config lists no active joints. Set "
                f"'joints.active_joints'; the model has {known}."
            )
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"active_joints {unknown} are not in the model, which has {known}."
            )
        # joints whose position is not one value per velocity (cos/sin,
        # quaternion) have no valid "held at zero" value in the regressor
        unsupported = [
            name
            for name in known
            if model.joints[model.getJointId(name)].nq
            != model.joints[model.getJointId(name)].nv
        ]
        if unsupported:
            raise ValueError(
                f"Joints {unsupported} are continuous or free-flying, which the "
                "CSV files do not support. Give a continuous joint limits (type "
                "'revolute'), or subclass BaseIdentification."
            )
        return [model.joints[model.getJointId(name)] for name in names]

    def load_trajectory_data(self, data_source=None):
        """Load the trajectory from CSV files without a header.

        Every file has one row per sample and one column per joint **of the
        model**, in the model's order, whatever ``active_joints`` selects:

            - q.csv:    Joint positions (N x nq), rad or m
            - dq.csv:   Joint velocities (N x nv)
            - ddq.csv:  Joint accelerations (N x nv)
            - tau.csv:  Joint torques or forces (N x nv), N·m or N

        The files hold no time, so samples are spaced by the configured
        ``signal_processing.sampling_frequency`` (clock ``assumed``).

        Args:
            data_source: Directory of a held-out recording with the same file
                names (``validation_data_file``). None loads the training data.

        Returns:
            TrajectoryData: the active joints, in ``active_joints`` order

        Raises:
            ValueError: If no data source or active joint is configured, a
                joint is unsupported, or a file has the wrong number of columns
            FileNotFoundError: If data files not found
        """
        from ..data.source import DataSource
        from ..data.trajectory import JOINT_FORCE, JOINT_TORQUE, TrajectoryData

        files = self._data_files(data_source)
        joints = self._active_joints()
        config = self._identification.identif_config
        model = self._identification.model
        idx_q = [joint.idx_q for joint in joints]
        idx_v = [joint.idx_v for joint in joints]

        data = {}
        for key, path in files.items():
            values = np.loadtxt(path, delimiter=",", ndmin=2)
            width = model.nq if key == "q" else model.nv
            if values.shape[1] != width:
                raise ValueError(
                    f"{path} has {values.shape[1]} columns, expected {width}: one "
                    f"per joint of the model, in the order {list(model.names)[1:]}."
                )
            data[key] = values

        inactive = [
            name
            for name in list(model.names)[1:]
            if name not in config["active_joints"]
            and np.any(data["q"][:, model.joints[model.getJointId(name)].idx_q])
        ]
        if inactive:
            logger.warning(
                "Joints %s are not active but their recorded positions are not "
                "zero. The regressor holds them at zero, so the identified "
                "parameters may be wrong.",
                inactive,
            )

        # the base class places the active columns with these (robot classes
        # set them themselves)
        config["act_idxq"] = idx_q
        config["act_idxv"] = idx_v

        prismatic = [joint.shortname().startswith("JointModelP") for joint in joints]
        return TrajectoryData(
            t=np.arange(len(data["q"])) * config["ts"],
            joint_names=tuple(config["active_joints"]),
            q=data["q"][:, idx_q],
            dq=data["dq"][:, idx_v],
            ddq=data["ddq"][:, idx_v],
            effort=data["tau"][:, idx_v],
            effort_kind=tuple(JOINT_FORCE if p else JOINT_TORQUE for p in prismatic),
            effort_unit=tuple("N" if p else "N·m" for p in prismatic),
            clock="assumed",
            source=DataSource.from_files(files.values(), adapter="integration_api"),
        )


class RobotIdentificationSystem:
    """High-level API for robot dynamic parameter identification.

    Provides a simple interface that wraps the backend abstraction and
    BaseIdentification workflow. Supports switching between dynamics
    backends (Pinocchio, MuJoCo) with minimal code changes.

    Example:
        >>> # Create system from URDF
        >>> system = RobotIdentificationSystem.from_urdf("robot.urdf")
        >>>
        >>> # Or with specific backend
        >>> system = RobotIdentificationSystem.from_urdf(
        ...     "robot.urdf", backend="mujoco"
        ... )
        >>>
        >>> # Run identification
        >>> results = system.identify_parameters(
        ...     config="config/robot_config.yaml",
        ...     data_dir="data/",
        ...     plotting=False
        ... )
        >>> print(f"Identified {len(results.phi_base)} base parameters")
        >>> print(f"RMS error: {results.rms_error}")
    """

    def __init__(self, robot, backend_name="pinocchio", **kwargs):
        """Initialize identification system.

        Args:
            robot: Robot model (figaroh.tools.robot.Robot or RobotWrapper)
            backend_name: Name of the dynamics backend ('pinocchio', 'mujoco')
            **kwargs: Additional configuration
        """
        self.robot = robot
        self.backend_name = backend_name
        self._identification = None
        self._config = kwargs

    @classmethod
    def from_urdf(
        cls,
        urdf_path,
        backend="pinocchio",
        package_dirs=None,
        free_flyer=False,
        **kwargs,
    ):
        """Create identification system from URDF file.

        Args:
            urdf_path: Path to URDF file
            backend: Backend name ('pinocchio', 'mujoco')
            package_dirs: Package directories for mesh files
            free_flyer: Whether to add free-flyer joint
            **kwargs: Additional arguments for load_robot

        Returns:
            RobotIdentificationSystem instance
        """
        from ..tools.load_robot import load_robot

        robot = load_robot(
            urdf_path,
            package_dirs=package_dirs,
            isFext=free_flyer,
            loader="figaroh",
            **kwargs,
        )
        return cls(robot, backend_name=backend, **kwargs)

    @classmethod
    def from_mjcf(cls, mjcf_path, backend="mujoco", **kwargs):
        """Create identification system from MJCF file.

        .. note::
            MJCF support is not yet implemented. The identification workflow
            requires a Robot object (URDF-based). Full MJCF support requires
            refactoring BaseIdentification to accept a DynamicsBackend
            directly — planned for a future release.

        Args:
            mjcf_path: Path to MJCF file
            backend: Backend name (defaults to 'mujoco' for MJCF)
            **kwargs: Additional arguments

        Raises:
            NotImplementedError: Always raised — MJCF not yet supported
        """
        raise NotImplementedError(
            "from_mjcf is not yet supported. The identification workflow "
            "requires a Robot object (URDF-based). Use from_urdf instead. "
            "Full MJCF support requires refactoring BaseIdentification to "
            "accept a DynamicsBackend directly — planned for a future release."
        )

    def identify_parameters(
        self,
        config,
        data_dir=None,
        truncate=None,
        decimate=True,
        decimation_factor=10,
        zero_tolerance=0.001,
        plotting=False,
        save_results=False,
        report=None,
        **kwargs,
    ):
        """Run parameter identification.

        This is the main entry point. It:
        1. Creates a BaseIdentification subclass instance
        2. Loads configuration from YAML
        3. Processes trajectory data from CSV files
        4. Computes the regressor
        5. Solves for base parameters
        6. Returns structured results

        Args:
            config: Path to YAML config file, or a unified config dictionary
                (then ``data_dir`` is required)
            data_dir: Directory holding q.csv, dq.csv, ddq.csv and tau.csv, one
                column per joint of the model. Overrides ``data_dir`` and
                ``data_files`` of the config
            truncate: Optional truncation indices for data
            decimate: Whether to decimate the regressor
            decimation_factor: Decimation factor (default: 10)
            zero_tolerance: Tolerance for zero column elimination (default: 0.001)
            plotting: Whether to generate plots (default: False)
            save_results: Whether to save results to file (default: False)
            report: Whether to print the terminal quality report. Unset
                (``None``) means True with a ``FutureWarning``: from 2.0
                the default is False.
            **kwargs: Additional solver arguments

        Returns:
            IdentificationResult with identified parameters and metrics

        Raises:
            ValueError: If no data source is configured
            FileNotFoundError: If config or data files not found
        """
        from figaroh.tools._deprecation import resolve_changing_defaults

        report = resolve_changing_defaults(
            f"{type(self).__name__}.identify_parameters", {"report": report}
        )["report"]

        # A file is read in place, so a relative ``extends`` still resolves; the
        # parser only takes files, so a dictionary is written to one.
        temp_config = None
        if isinstance(config, (str, os.PathLike)):
            config_file = os.fspath(config)
        elif data_dir is None:
            raise ValueError(
                "config must be a file path. "
                "Use data_dir= to specify the trajectory data directory."
            )
        else:
            import tempfile
            import yaml

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False
            ) as tmp:
                yaml.dump(config, tmp)
            config_file = temp_config = tmp.name

        try:
            identification = _SimpleIdentification(
                self.robot, config_file, data_dir=data_dir
            )

            # Initialize: process data, compute regressor, compute reference torque
            identification.initialize(truncate=truncate)

            # Solve for base parameters
            phi_base = identification.solve(
                decimate=decimate,
                decimation_factor=decimation_factor,
                zero_tolerance=zero_tolerance,
                plotting=plotting,
                save_results=save_results,
                report=report,
            )

            # Extract results
            result_dict = identification.result or {}
            recon = result_dict.get("reconstruction") or {}
            phi_standard = None
            if recon.get("status") == "ok":
                phi_standard = np.array(
                    [recon["theta_r_dict"][name] for name in recon["params_r"]]
                )

            return IdentificationResult(
                phi_base=phi_base,
                params_base=result_dict.get("base parameters names"),
                phi_standard=phi_standard,
                rms_error=identification.rms_error,
                correlation=identification.correlation,
                backend=self.backend_name,
                model_path=getattr(self.robot, "robot_urdf", ""),
                config=identification.identif_config,
                raw=result_dict,
            )
        finally:
            if temp_config is not None:
                os.unlink(temp_config)

    @property
    def backend(self):
        """Access the underlying dynamics backend."""
        return self.robot.backend

    @property
    def nq(self) -> int:
        """Number of position variables."""
        return self.robot.model.nq

    @property
    def nv(self) -> int:
        """Number of velocity variables."""
        return self.robot.model.nv

    def __repr__(self) -> str:
        return (
            f"RobotIdentificationSystem("
            f"backend='{self.backend_name}', "
            f"nq={self.nq}, nv={self.nv})"
        )
