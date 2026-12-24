"""Test suite for the high-level integration API."""

import os
import re
import tempfile

import numpy as np
import pinocchio as pin
import pytest
import yaml

from figaroh.integration import RobotIdentificationSystem, IdentificationResult
from figaroh.identification.parameter import get_standard_parameters
from figaroh.integration.api import _SimpleIdentification
from figaroh.utils.config_migration import convert_legacy_to_unified

# ============================================================================
# Tests for RobotIdentificationSystem
# ============================================================================


class TestRobotIdentificationSystem:
    """Test system creation and basic properties."""

    def test_from_urdf(self, temp_urdf):
        """from_urdf creates instance with correct dimensions."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf)
        assert system.nq == 1
        assert system.nv == 1
        assert system.backend_name == "pinocchio"

    def test_from_urdf_with_backend(self, temp_urdf):
        """from_urdf with explicit backend works."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf, backend="pinocchio")
        assert system.backend_name == "pinocchio"

    def test_from_urdf_invalid_path(self):
        """from_urdf with invalid path raises error."""
        with pytest.raises(Exception):
            RobotIdentificationSystem.from_urdf("/nonexistent/robot.urdf")

    def test_repr(self, temp_urdf):
        """repr contains class name and backend."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf)
        rep = repr(system)
        assert "RobotIdentificationSystem" in rep
        assert "pinocchio" in rep

    def test_backend_property(self, temp_urdf):
        """backend property returns a DynamicsBackend."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf)
        backend = system.backend
        from figaroh.backends.base import DynamicsBackend

        assert isinstance(backend, DynamicsBackend)

    def test_nq_nv(self, temp_urdf):
        """nq and nv match robot dimensions."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf)
        assert system.nq == system.robot.model.nq
        assert system.nv == system.robot.model.nv

    def test_from_mjcf_not_implemented(self):
        """from_mjcf raises NotImplementedError with helpful message."""
        with pytest.raises(NotImplementedError, match="from_mjcf|MJCF"):
            RobotIdentificationSystem.from_mjcf("robot.xml")

    def test_init_with_robot(self, temp_urdf):
        """Direct init with a robot object works."""
        from figaroh.tools.robot import Robot

        robot = Robot(temp_urdf, package_dirs=os.path.dirname(temp_urdf))
        system = RobotIdentificationSystem(robot)
        assert system.backend_name == "pinocchio"
        assert system.nq == 1
        assert system.nv == 1


# ============================================================================
# Tests for IdentificationResult
# ============================================================================


class TestIdentificationResult:
    """Test the IdentificationResult dataclass."""

    def test_default_values(self):
        """Default values are None or appropriate defaults."""
        result = IdentificationResult()
        assert result.phi_base is None
        assert result.params_base is None
        assert result.phi_standard is None
        assert result.rms_error is None
        assert result.correlation is None
        assert result.backend == ""
        assert result.model_path == ""
        assert result.config is None
        assert result.raw is None

    def test_with_values(self):
        """All fields are stored correctly."""
        result = IdentificationResult(
            phi_base=np.array([1.0, 2.0]),
            params_base=["m1", "Ixx1"],
            phi_standard=np.array([0.5, 0.3]),
            rms_error=0.05,
            correlation=0.99,
            backend="pinocchio",
            model_path="/path/to/robot.urdf",
            config={"key": "value"},
            raw={"extra": "data"},
        )
        np.testing.assert_array_equal(result.phi_base, [1.0, 2.0])
        assert result.params_base == ["m1", "Ixx1"]
        np.testing.assert_array_equal(result.phi_standard, [0.5, 0.3])
        assert result.rms_error == 0.05
        assert result.correlation == 0.99
        assert result.backend == "pinocchio"
        assert result.model_path == "/path/to/robot.urdf"
        assert result.config == {"key": "value"}
        assert result.raw == {"extra": "data"}


# ============================================================================
# Tests for identify_parameters (data-related errors)
# ============================================================================


def _unified(identification):
    """Unified config for ``identification`` (legacy-shaped dict), no template."""
    doc = convert_legacy_to_unified({"identification": identification})
    doc.pop("extends", None)
    doc.setdefault("robot", {})["name"] = "test_robot"
    if "data_dir" in identification:
        doc["tasks"]["identification"]["data_dir"] = identification["data_dir"]
    return doc


class TestIdentifyParameters:
    """Test identify_parameters error cases."""

    def test_identify_no_data_dir(self, temp_urdf):
        """identify_parameters raises ValueError when no data_dir in config."""
        # Create minimal config without data_dir
        config = {"identification": {"ts": 0.01}}
        system = RobotIdentificationSystem.from_urdf(temp_urdf)

        with pytest.raises(ValueError, match="data_dir|No data source"):
            system.identify_parameters(config=config)

    def test_identify_invalid_config_file(self, temp_urdf):
        """identify_parameters with nonexistent config file raises error."""
        system = RobotIdentificationSystem.from_urdf(temp_urdf)
        with pytest.raises(FileNotFoundError):
            system.identify_parameters(config="/nonexistent/config.yaml")

    def _make_identif_config(self, tmpdir_path):
        """Create a minimal identification config dict with proper structure."""
        return {
            "robot_params": [
                {
                    "q_lim_def": [],
                    "dq_lim_def": [],
                    "fv": [],
                    "fs": [],
                    "Ia": [],
                    "offset": [],
                    "Iam6": 0.0,
                    "fvm6": 0.0,
                    "fsm6": 0.0,
                    "reduction_ratio": [],
                    "ratio_essential": [],
                }
            ],
            "problem_params": [
                {
                    "is_external_wrench": False,
                    "is_joint_torques": True,
                    "force_torque": [],
                    "external_wrench_offsets": [],
                    "has_friction": False,
                    "has_actuator_inertia": False,
                    "has_joint_offset": False,
                    "has_coupled_wrist": False,
                }
            ],
            "processing_params": [
                {
                    "ts": 0.01,
                    "cut_off_frequency_butterworth": 10.0,
                }
            ],
            "tls_params": [
                {
                    "mass_load": 0.0,
                    "which_body_loaded": 0,
                }
            ],
            "data_dir": tmpdir_path,
        }

    def test_identify_with_data_dir_but_no_files(self, temp_urdf):
        """identify_parameters with data_dir but no CSV files raises error."""
        # Create a temporary directory without data files
        with tempfile.TemporaryDirectory() as tmpdir:
            config_data = _unified(self._make_identif_config(tmpdir))

            # Write config to temp file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False
            ) as f:
                import yaml

                yaml.dump(config_data, f)
                config_path = f.name

            try:
                system = RobotIdentificationSystem.from_urdf(temp_urdf)
                with pytest.raises(FileNotFoundError, match="Data file"):
                    system.identify_parameters(config=config_path)
            finally:
                os.unlink(config_path)

    def test_identify_with_data_dir_override(self, temp_urdf):
        """identify_parameters with data_dir override but no files raises error."""
        # Create config without data_dir
        base_cfg = self._make_identif_config(None)
        del base_cfg["data_dir"]
        config_data = _unified(base_cfg)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            yaml.dump(config_data, f)
            config_path = f.name

        # Create temp data dir without CSV files
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                system = RobotIdentificationSystem.from_urdf(temp_urdf)
                with pytest.raises(FileNotFoundError, match="Data file"):
                    system.identify_parameters(
                        config=config_path,
                        data_dir=tmpdir,
                    )
            finally:
                os.unlink(config_path)


# ============================================================================
# Tests for identify_parameters on CSV recordings (#300)
# ============================================================================

JOINTS = ["shoulder", "elbow", "slide"]
RATE = 100.0


def _arm_urdf(path, inertias):
    """Two revolute joints and one prismatic; ``inertias``: (mass, com, I) x3."""
    joints = [("revolute", "0 1 0"), ("revolute", "0 1 0"), ("prismatic", "1 0 0")]
    xml = '<robot name="arm"><link name="base"/>'
    for i, ((kind, axis), (mass, com, inertia)) in enumerate(zip(joints, inertias)):
        parent = "base" if i == 0 else f"link{i - 1}"
        xml += (
            f'<link name="link{i}"><inertial><origin xyz="{com[0]} {com[1]} {com[2]}"/>'
            f'<mass value="{mass}"/><inertia ixx="{inertia[0]}" iyy="{inertia[1]}" '
            f'izz="{inertia[2]}" ixy="0" ixz="0" iyz="0"/></inertial></link>'
            f'<joint name="{JOINTS[i]}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="link{i}"/><origin xyz="0 0 0.3"/><axis xyz="{axis}"/>'
            '<limit lower="-3" upper="3" effort="100" velocity="9"/></joint>'
        )
    path.write_text(xml + "</robot>")
    return str(path)


def _record(directory, model, phase=0.0, still=()):
    """Write q, dq, ddq and tau of a multi-sine motion, columns in model order."""
    t = np.arange(0, 12, 1 / RATE)
    q, dq, ddq = (np.zeros((len(t), 3)) for _ in range(3))
    for j, terms in enumerate(
        [((0.8, 1.1), (0.3, 2.9)), ((0.7, 1.7), (0.3, 3.7)), ((0.2, 1.3), (0.1, 4.1))]
    ):
        if JOINTS[j] in still:
            continue
        for amp, w in terms:
            arg = w * t + 0.4 * j + phase
            q[:, j] += amp * np.sin(arg)
            dq[:, j] += amp * w * np.cos(arg)
            ddq[:, j] -= amp * w**2 * np.sin(arg)
    data = model.createData()
    tau = np.array([pin.rnea(model, data, *x).copy() for x in zip(q, dq, ddq)])
    directory.mkdir(exist_ok=True)
    for name, values in dict(q=q, dq=dq, ddq=ddq, tau=tau).items():
        np.savetxt(directory / f"{name}.csv", values, delimiter=",")
    return directory


def _config(active=JOINTS, **sections):
    return {
        "robot": {"name": "arm"},
        "tasks": {
            "identification": {
                "type": "identification",
                "joints": {"active_joints": list(active)},
                "problem": {
                    "use_joint_torques": True,
                    "include_external_forces": False,
                    "model_components": {
                        "friction": False,
                        "actuator_inertia": False,
                        "joint_offset": False,
                    },
                },
                "signal_processing": {
                    "sampling_frequency": RATE,
                    "cutoff_frequency": 20.0,
                },
                **sections,
            }
        },
    }


def _write(path, config):
    path.write_text(yaml.safe_dump(config))
    return str(path)


def _base_values(names, model):
    """Evaluate base-parameter expressions with the model's own parameters."""
    truth = get_standard_parameters(model)
    # longest first, so no name is replaced inside a longer one
    keys = sorted(truth, key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, keys)))
    return np.array(
        [
            eval(pattern.sub(lambda m: f"({float(truth[m.group()])!r})", name), {})
            for name in names
        ]
    )


@pytest.fixture
def arm(tmp_path):
    """The nominal system, the true model and a recording of the true robot."""
    nominal = [(1.0, (0.1, 0.0, 0.1), (0.01, 0.01, 0.01))] * 3
    true = [
        (3.0, (0.10, 0.02, 0.15), (0.05, 0.06, 0.04)),
        (2.0, (0.05, 0.01, 0.20), (0.03, 0.04, 0.02)),
        (1.2, (0.08, 0.03, 0.05), (0.01, 0.02, 0.015)),
    ]
    model = pin.buildModelFromUrdf(_arm_urdf(tmp_path / "true.urdf", true))
    system = RobotIdentificationSystem.from_urdf(
        _arm_urdf(tmp_path / "nominal.urdf", nominal)
    )
    return system, model, _record(tmp_path / "data", model)


class TestIdentifyFromCsv:
    """The documented q/dq/ddq/tau.csv layout runs and finds the true robot."""

    @staticmethod
    def _check(result, model, rtol=0.005):
        assert len(result.params_base) == len(result.phi_base) > 0
        truth = _base_values(result.params_base, model)
        scale = np.abs(truth).max()
        np.testing.assert_allclose(result.phi_base, truth, atol=rtol * scale)
        assert result.correlation > 0.999

    @pytest.mark.parametrize("decimate", [False, True])
    def test_recovers_true_parameters(self, arm, tmp_path, decimate):
        system, model, data = arm
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", _config()),
            data_dir=str(data),
            decimate=decimate,
            report=False,
        )
        self._check(result, model)
        assert result.phi_standard is None

    def test_active_joint_order_does_not_change_the_columns(self, arm, tmp_path):
        """Files stay in model order whatever the order of active_joints."""
        system, model, data = arm
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", _config(JOINTS[::-1])),
            data_dir=str(data),
            report=False,
        )
        self._check(result, model)

    def test_subset_of_joints(self, arm, tmp_path, caplog):
        system, model, _ = arm
        config = _write(tmp_path / "c.yaml", _config(["elbow", "slide"]))
        still = _record(tmp_path / "still", model, still=["shoulder"])
        with caplog.at_level("WARNING", logger="figaroh.integration.api"):
            result = system.identify_parameters(
                config=config, data_dir=str(still), report=False
            )
        self._check(result, model)
        assert "not active" not in caplog.text

    def test_moving_inactive_joint_is_reported(self, arm, tmp_path, caplog):
        """The regressor holds inactive joints at zero, so motion is an error source."""
        system, _, data = arm
        config = _write(tmp_path / "c.yaml", _config(["elbow", "slide"]))
        with caplog.at_level("WARNING", logger="figaroh.integration.api"):
            system.identify_parameters(config=config, data_dir=str(data), report=False)
        assert "shoulder" in caplog.text and "not active" in caplog.text

    def test_trajectory_records_clock_units_and_files(self, arm, tmp_path):
        system, _, data = arm
        identification = _SimpleIdentification(
            system.robot, _write(tmp_path / "c.yaml", _config()), data_dir=str(data)
        )
        trajectory = identification.load_trajectory_data()
        np.testing.assert_allclose(np.diff(trajectory.t), 1 / RATE)
        assert trajectory.clock == "assumed"
        assert trajectory.effort_unit == ("N·m", "N·m", "N")
        assert len(trajectory.source.files) == 4

    def test_config_with_relative_template(self, arm, tmp_path):
        system, model, data = arm
        (tmp_path / "templates").mkdir()
        _write(tmp_path / "templates" / "base.yaml", _config())
        config = {"extends": "templates/base.yaml", "robot": {"name": "arm"}}
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", config),
            data_dir=str(data),
            report=False,
        )
        self._check(result, model)

    def test_config_as_dict_is_not_modified(self, arm):
        system, model, data = arm
        config = _config()
        result = system.identify_parameters(
            config=config, data_dir=str(data), report=False
        )
        self._check(result, model)
        assert config == _config()

    @pytest.mark.parametrize("key", ["data_dir", "data_files"])
    def test_data_source_from_config(self, arm, tmp_path, key):
        system, model, data = arm
        files = {k: str(data / f"{k}.csv") for k in ("q", "dq", "ddq", "tau")}
        source = {"data_dir": str(data)} if key == "data_dir" else {key: files}
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", _config(**source)), report=False
        )
        self._check(result, model)

    def test_data_dir_argument_overrides_config_files(self, arm, tmp_path):
        system, model, data = arm
        files = {k: "/nonexistent.csv" for k in ("q", "dq", "ddq", "tau")}
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", _config(data_files=files)),
            data_dir=str(data),
            report=False,
        )
        self._check(result, model)

    def test_validation_directory_is_used(self, arm, tmp_path):
        system, model, data = arm
        held_out = _record(tmp_path / "held_out", model, phase=1.0)
        config = _config(data={"validation_data_file": str(held_out)})
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", config),
            data_dir=str(data),
            report=False,
        )
        metrics = result.raw["validation_metrics"]
        assert metrics["validation_source"] == "validation_data"

    def test_standard_parameters_with_reconstruction(self, arm, tmp_path):
        system, _, data = arm
        config = _config(reconstruction={"enabled": True})
        result = system.identify_parameters(
            config=_write(tmp_path / "c.yaml", config),
            data_dir=str(data),
            report=False,
        )
        recon = result.raw["reconstruction"]
        assert recon["status"] == "ok"
        assert len(result.phi_standard) == len(recon["params_r"])
        first = recon["params_r"][0]
        assert result.phi_standard[0] == recon["theta_r_dict"][first]

    def test_wrong_column_count(self, arm, tmp_path):
        system, _, data = arm
        tau = np.loadtxt(data / "tau.csv", delimiter=",")
        np.savetxt(data / "tau.csv", tau[:, :2], delimiter=",")
        with pytest.raises(ValueError, match=r"tau\.csv has 2 columns, expected 3"):
            system.identify_parameters(
                config=_write(tmp_path / "c.yaml", _config()),
                data_dir=str(data),
                report=False,
            )

    @pytest.mark.parametrize(
        "active, message", [([], "active_joints"), (["wrist"], "wrist")]
    )
    def test_invalid_active_joints(self, arm, tmp_path, active, message):
        system, _, data = arm
        with pytest.raises(ValueError, match=message):
            system.identify_parameters(
                config=_write(tmp_path / "c.yaml", _config(active)),
                data_dir=str(data),
                report=False,
            )

    def test_continuous_joint_is_refused(self, arm, tmp_path):
        """A continuous joint takes cos/sin in q: refused, not misread."""
        _, _, data = arm
        urdf = (tmp_path / "nominal.urdf").read_text()
        path = tmp_path / "continuous.urdf"
        path.write_text(urdf.replace('type="revolute"', 'type="continuous"', 1))
        system = RobotIdentificationSystem.from_urdf(str(path))
        with pytest.raises(ValueError, match="shoulder"):
            system.identify_parameters(
                config=_write(tmp_path / "c.yaml", _config()),
                data_dir=str(data),
                report=False,
            )


# ============================================================================
# Tests for imports
# ============================================================================


class TestImports:
    """Test that all symbols import correctly."""

    def test_import_all(self):
        """All expected symbols are exported from integration package."""
        from figaroh.integration import RobotIdentificationSystem
        from figaroh.integration import IdentificationResult

        assert RobotIdentificationSystem is not None
        assert IdentificationResult is not None
