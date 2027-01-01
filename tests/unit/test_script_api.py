"""calibrate() and identify() from a script (#301)."""

import copy
import dataclasses
import logging
import re
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import pytest
import yaml

from figaroh.calibration import BaseCalibration, calibrate, calibrated_model
from figaroh.data import PoseObservations, TrajectoryData
from figaroh.identification import BaseIdentification, identify
from figaroh.results import InvalidResultError, ResultError
from figaroh.utils.config_parser import ConfigurationError, parse_configuration
from figaroh.utils.error_handling import CalibrationError

TOOL = "effector_body"
BASE = pin.SE3(pin.rpy.rpyToMatrix(0.1, 0.2, 0.3), np.array([0.4, -0.2, 0.3]))
POINT = np.array([0.03, 0.02, 0.07])
# joints whose offset the base frame and the measured point cannot absorb
ERRORS = {"shoulder2_joint": 0.05, "shoulder3_joint": -0.04, "elbow_joint": 0.06}
RATE = 100.0


def _robot(model=None):
    model = pin.buildSampleModelManipulator() if model is None else model
    return types.SimpleNamespace(
        model=model,
        data=model.createData(),
        q0=pin.neutral(model),
        v0=np.zeros(model.nv),
    )


def _offsets(model):
    return np.array([ERRORS.get(name, 0.0) for name in list(model.names)[1:]])


def _tool_poses(model, q):
    data, frame = model.createData(), model.getFrameId(TOOL)
    for qi in q:
        pin.framesForwardKinematics(model, data, qi)
        yield data.oMf[frame].copy()


def _observe(model, seed=0, n=40, noise=5e-4):
    """Points measured on an arm whose joints are offset by ERRORS."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1.5, 1.5, (n, model.nq))
    values = np.full((n, 1, 6), np.nan)
    poses = _tool_poses(model, q + _offsets(model))
    values[:, 0, :3] = [(BASE * tool).act(POINT) for tool in poses]
    values[:, 0, :3] += rng.normal(0, noise, (n, 3))
    return PoseObservations(
        joint_names=list(model.names)[1:],
        q=q,
        values=values,
        point_names=("1",),
        measurability=[[1, 1, 1, 0, 0, 0]],
    )


def _move(model, seed=0, seconds=6.0, offsets=None):
    """A motion, and the torques of an arm with those joint offsets."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    w = 2 * np.pi * rng.uniform(0.2, 0.8, (3, 1, model.nv))
    a = rng.uniform(0.3, 1.0, (3, 1, model.nv))
    s, c = np.sin(w * t[:, None]), np.cos(w * t[:, None])
    q, dq, ddq = (a * s).sum(0), (a * w * c).sum(0), (-a * w**2 * s).sum(0)
    data, shift = model.createData(), 0.0 if offsets is None else offsets
    effort = [pin.rnea(model, data, *row) for row in zip(q + shift, dq, ddq)]
    return TrajectoryData(
        t=t,
        joint_names=list(model.names)[1:],
        q=q,
        dq=dq,
        ddq=ddq,
        effort=np.array(effort),
        effort_kind="joint_torque",
        effort_unit="N·m",
    )


def _true_arm():
    """The arm of _observe(), with its offsets in the joint placements."""
    arm = _robot()
    pin.forwardKinematics(arm.model, arm.data, _offsets(arm.model))
    for joint in range(1, arm.model.njoints):
        arm.model.jointPlacements[joint] = arm.data.liMi[joint].copy()
    arm.data = arm.model.createData()
    return arm


def _settings(model, level="joint_offset", **estimation):
    joints = list(model.names)[1:]
    marker = {
        "reference_joint": joints[-1],
        "measurable_dof": [True] * 3 + [False] * 3,
    }
    parameters = {"calibration_level": level}
    if estimation:
        parameters["estimation"] = estimation
    return {
        "tasks": {
            "common": {"joints": {"active_joints": joints}},
            "calibration": {
                "inherits_from": "common",
                "kinematics": {"base_frame": "universe", "tool_frame": TOOL},
                "parameters": parameters,
                "measurements": {"markers": [marker]},
                "data": {
                    "source_file": "no/such/file.csv",
                    "validation_data_file": "no/such/other.csv",
                },
            },
            "identification": {
                "inherits_from": "common",
                "signal_processing": {
                    "sampling_frequency": RATE,
                    "cutoff_frequency": 10.0,
                },
                "data": {"validation_data_file": "no/such/directory"},
            },
        },
    }


@pytest.fixture
def robot():
    return _robot()


@pytest.fixture(scope="module")
def observations():
    return _observe(pin.buildSampleModelManipulator())


@pytest.fixture(scope="module")
def trajectory():
    return _move(pin.buildSampleModelManipulator())


def _write(path, obs):
    points = pd.DataFrame(obs.values[:, 0, :3], columns=["x1", "y1", "z1"])
    points.join(pd.DataFrame(obs.q, columns=obs.joint_names)).to_csv(path, index=False)


def _numbers(result):
    """Everything but the run identity."""
    return dataclasses.replace(result, run=None, stages=())


# ── the same numbers as the file route ──────────────────────────


@pytest.mark.parametrize("estimation", [{}, {"method": "map", "noise_std": 0.5}])
@pytest.mark.parametrize("level", ["joint_offset", "full_params"])
def test_calibration_matches_the_file_route(
    robot, observations, tmp_path, level, estimation
):
    class FromFile(BaseCalibration):
        def cost_function(self, var):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return super().cost_function(var)

    data, held_out = tmp_path / "data.csv", tmp_path / "validation.csv"
    _write(data, observations)
    _write(held_out, _observe(robot.model, seed=5, n=10))
    settings = _settings(robot.model, level, **estimation)
    files = settings["tasks"]["calibration"]["data"]
    files.update(source_file=str(data), validation_data_file=str(held_out))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings))

    calib = FromFile(_robot(), str(config))
    calib.calib_config.update(known_baseframe=False, known_tipframe=False)
    calib.initialize()
    calib.solve(enable_logging=False, report=False)
    expected = calib.estimation_result()
    assert expected.valid
    # pandas may read a number back one bit off, so read both from the files
    given = [
        PoseObservations.from_csv(path, calib.model, calib.calib_config)
        for path in (data, held_out)
    ]
    for spec in (settings, parse_configuration(str(config))):
        result = calibrate(robot, given[0], spec, validation=given[1])
        assert _numbers(result) == _numbers(expected)
        assert result.run.data == {} and len(expected.run.data) == 2
        assert result.stages[0].reason.endswith("from memory")


@pytest.mark.parametrize("problem", [{}, {"wls": True}])
def test_identification_matches_the_file_route(robot, trajectory, tmp_path, problem):
    held_out = _move(robot.model, seed=3)
    settings = _settings(robot.model)
    task = settings["tasks"]["identification"]
    task["problem"] = {"has_friction": True, **problem}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings))

    class FromFile(BaseIdentification):
        def load_trajectory_data(self, data_source=None):
            return trajectory if data_source is None else held_out

    ident = FromFile(_robot(), str(config))
    columns = list(range(robot.model.nv))
    ident.identif_config.update(act_idxq=columns, act_idxv=columns)
    ident.initialize()
    ident.solve(plotting=False, report=False, wls=problem.get("wls", False))
    expected = ident.estimation_result()
    for spec in (settings, parse_configuration(str(config))):
        result = identify(robot, trajectory, spec, validation=held_out)
        assert _numbers(result) == _numbers(expected)
        assert result.valid and "from memory" in result.stages[0].reason


# ── no side effects ─────────────────────────────────────────────


def _snapshot(robot):
    model = robot.model
    return (
        [np.array(m.homogeneous) for m in model.jointPlacements],
        [i.toDynamicParameters() for i in model.inertias],
        robot.q0.copy(),
        robot.v0.copy(),
    )


@pytest.mark.parametrize("task", ["calibration", "identification"])
def test_repeated_calls_change_nothing(
    robot, observations, trajectory, tmp_path, monkeypatch, capsys, task
):
    monkeypatch.chdir(tmp_path)
    handlers = list(logging.getLogger().handlers)
    settings = _settings(robot.model)
    before, given = _snapshot(robot), copy.deepcopy(settings)
    run, data = (
        (calibrate, observations) if task == "calibration" else (identify, trajectory)
    )
    arrays = {k: np.copy(v) for k, v in vars(data).items() if k in ("q", "effort")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first, second = (run(robot, data, settings) for _ in range(2))
    assert _numbers(first) == _numbers(second)
    assert settings == given
    for old, new in zip(before, _snapshot(robot)):
        np.testing.assert_array_equal(old, new)
    for name, value in arrays.items():
        np.testing.assert_array_equal(getattr(data, name), value)
    assert capsys.readouterr() == ("", "")
    assert list(tmp_path.iterdir()) == []
    assert logging.getLogger().handlers == handlers


# ── calibrate, then identify ────────────────────────────────────


def test_calibrate_then_identify_a_simulated_arm(robot, observations):
    model = robot.model
    settings = _settings(model)
    calibration = calibrate(
        robot, observations, settings, validation=_observe(model, seed=7)
    )
    for joint, error in ERRORS.items():
        (offset,) = [
            p for p in calibration.parameters if p.joint == joint and p.estimate
        ]
        assert offset.estimate == pytest.approx(error, abs=5 * offset.std)

    corrected = calibrated_model(robot, calibration)
    motion = _move(model, offsets=_offsets(model))
    held_out = _move(model, seed=2, offsets=_offsets(model))

    def held_out_rmse(arm):
        result = identify(arm, motion, settings, validation=held_out)
        (rmse,) = [m for m in result.quality if m.name == "validation.effort_rmse"]
        return rmse.value

    # what is left comes from filtering: the true geometry does no better
    true = held_out_rmse(_true_arm())
    assert held_out_rmse(corrected) == pytest.approx(true, rel=0.01)
    assert held_out_rmse(robot) > 4 * true


@pytest.mark.parametrize("level", ["joint_offset", "full_params"])
def test_calibrated_model_predicts_the_measurements(robot, observations, level):
    result = calibrate(robot, observations, _settings(robot.model, level))
    before = _snapshot(robot)
    new = calibrated_model(robot, result)
    for old, now in zip(before, _snapshot(robot)):
        np.testing.assert_array_equal(old, now)
    frames = {f.role: f for f in result.frames}
    x, y, z, w = frames["base"].quaternion_xyzw
    base = pin.SE3(pin.Quaternion(w, x, y, z).matrix(), np.array(frames["base"].xyz))
    point = np.array(frames["tool"].xyz)
    poses = _tool_poses(new.model, observations.q)
    predicted = np.array([(base * tool).act(point) for tool in poses])
    error = predicted - observations.values[:, 0, :3]
    (rmse,) = [m.value for m in result.quality if m.name == "fit.rmse"]
    assert np.sqrt(np.mean(np.sum(error**2, axis=1))) == pytest.approx(rmse, rel=1e-6)


def test_calibrated_model_follows_the_sign_of_a_reversed_axis():
    """An offset about -z is q + offset there too."""
    model = pin.Model()
    joint = model.addJoint(
        0,
        pin.JointModelRevoluteUnaligned(np.array([0.0, 0.0, -1.0])),
        pin.SE3.Random(),
        "turn",
    )
    result = _edited_result(model, "joint_offset", "offsetRZ_turn", "turn", 0.3)
    new = calibrated_model(_robot(model), result).model
    poses = []
    for m, q in ((model, 0.8), (new, 0.5)):
        data = m.createData()
        pin.forwardKinematics(m, data, np.array([q]))
        poses.append(data.oMi[joint].homogeneous)
    np.testing.assert_allclose(*poses, atol=1e-12)


def _edited_result(model, kind, name, joint, value):
    """A calibration result of ``model`` with one parameter."""
    arm = _robot()
    done = calibrate(arm, _observe(arm.model), _settings(arm.model))
    template = next(p for p in done.parameters if p.estimate and p.joint)
    parameter = dataclasses.replace(
        template, kind=kind, name=name, joint=joint, estimate=value
    )
    return dataclasses.replace(
        done,
        parameters=(parameter,),
        covariance=None,
        covariance_reason="edited",
        model=dataclasses.replace(done.model, name=model.name or "unknown"),
    )


def test_calibrated_model_refuses(robot, observations, trajectory, temp_urdf):
    settings = _settings(robot.model)
    done = calibrate(robot, observations, settings)

    def refused(match, result, error=ResultError, arm=robot):
        with pytest.raises(error, match=match):
            calibrated_model(arm, result)

    refused("EstimationResult", {"offset": 1.0}, TypeError)
    refused("identification", identify(robot, trajectory, settings))
    failed = dataclasses.replace(
        done,
        status="failed",
        status_reason="it diverged",
        parameters=(),
        frames=(),
        covariance=None,
        covariance_reason="it diverged",
    )
    refused("it diverged", failed, InvalidResultError)
    renamed = dataclasses.replace(done.model, name="another")
    refused("another", dataclasses.replace(done, model=renamed))
    with_file = _robot()
    with_file.robot_urdf = temp_urdf
    refused("URDF", done, arm=with_file)
    method = dataclasses.replace(done.method, settings={"closed_loops": True})
    refused("load_closed_loop_parameters", dataclasses.replace(done, method=method))
    joint = "elbow_joint"
    refused(
        "compliance",
        _edited_result(robot.model, "compliance", "k_RY_elbow_joint", joint, 1e-4),
    )
    refused(
        "cannot apply 'odd'",
        _edited_result(robot.model, "joint_offset", "odd", joint, 1e-4),
    )


def test_a_corrected_model_is_no_longer_the_urdf(temp_urdf):
    arm = _robot(pin.buildModelFromUrdf(temp_urdf))
    arm.robot_urdf = temp_urdf
    from figaroh.tools._script import urdf_sha256

    result = _edited_result(arm.model, "joint_offset", "offsetRZ_joint1", "joint1", 0.1)
    identity = dataclasses.replace(
        result.model, urdf_sha256=urdf_sha256(arm), urdf_sha256_reason=None
    )
    result = dataclasses.replace(result, model=identity)
    new = calibrated_model(arm, result)
    assert new.robot_urdf is None and arm.robot_urdf == temp_urdf
    with pytest.raises(ResultError, match="URDF"):  # not applied twice
        calibrated_model(new, result)


# ── failed runs and wrong input ─────────────────────────────────


def test_a_calibration_that_does_not_converge_has_no_values(
    robot, observations, monkeypatch
):
    solve = BaseCalibration.solve_optimisation

    def unconverged(self, *args, **kwargs):
        result, outliers = solve(self, *args, **kwargs)
        result.success, result.message = False, "out of evaluations"
        return result, outliers

    monkeypatch.setattr(BaseCalibration, "solve_optimisation", unconverged)
    result = calibrate(robot, observations, _settings(robot.model))
    assert result.status == "failed" and "evaluations" in result.status_reason
    assert all(p.estimate is None for p in result.parameters if p.state != "fixed")


@pytest.mark.parametrize("task", ["calibration", "identification"])
def test_a_numerical_breakdown_is_a_failed_run(
    robot, observations, trajectory, monkeypatch, task
):
    def breaks(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    settings = _settings(robot.model)
    if task == "calibration":
        monkeypatch.setattr(BaseCalibration, "solve_optimisation", breaks)
        result = calibrate(robot, observations, settings)
    else:
        monkeypatch.setattr(BaseIdentification, "_calculate_base_parameters", breaks)
        result = identify(robot, trajectory, settings)
    assert result.status == "failed" and "singular" in result.status_reason


def test_wrong_settings_give_the_error_of_a_file(robot, observations, tmp_path):
    settings = _settings(robot.model, method="guess")
    data, config = tmp_path / "data.csv", tmp_path / "config.yaml"
    _write(data, observations)
    settings["tasks"]["calibration"]["data"] = {"source_file": str(data)}
    config.write_text(yaml.safe_dump(settings))

    class FromFile(BaseCalibration):
        pass

    messages = []
    for run in (
        lambda: FromFile(_robot(), str(config)).initialize(),
        lambda: calibrate(robot, observations, settings),
    ):
        with pytest.raises(CalibrationError) as caught:
            run()
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


def test_settings_that_need_a_file_are_refused(robot, trajectory):
    with pytest.raises(ConfigurationError, match="parse_configuration"):
        identify(robot, trajectory, {"extends": "base.yaml", "tasks": {}})
    with pytest.raises(TypeError, match="parse_configuration"):
        identify(robot, trajectory, "config.yaml")
    with pytest.raises(ConfigurationError, match="config_migration"):
        identify(robot, trajectory, {"calibration": {"calib_level": "x"}})


def test_wrong_data_is_refused(robot, observations, trajectory):
    settings = _settings(robot.model)
    with pytest.raises(TypeError, match="observations must be a PoseObservations"):
        calibrate(robot, trajectory, settings)
    with pytest.raises(TypeError, match="validation must be a TrajectoryData"):
        identify(robot, trajectory, settings, validation=observations)
    with pytest.raises(TypeError, match="Pinocchio model"):
        identify(types.SimpleNamespace(), trajectory, settings)

    twice = dataclasses.replace(
        observations,
        values=np.repeat(observations.values, 2, axis=1),
        measurability=np.repeat(observations.measurability, 2, axis=0),
        point_names=("1", "2"),
    )
    with pytest.raises(ValueError, match="2 points.*describe 1"):
        calibrate(robot, twice, settings)
    flat = dataclasses.replace(observations, measurability=[[1, 1, 0, 0, 0, 0]])
    with pytest.raises(ValueError, match=r"\['x', 'y'\].*\['x', 'y', 'z'\]"):
        calibrate(robot, flat, settings)
    # held-out data that were given must be used, not skipped with a warning
    shuffled = dataclasses.replace(
        observations, joint_names=observations.joint_names[::-1]
    )
    with pytest.raises(CalibrationError, match="joint order"):
        calibrate(robot, observations, settings, validation=shuffled)
    renamed = dataclasses.replace(trajectory, joint_names=trajectory.joint_names[::-1])
    with pytest.raises(ValueError, match="joint order"):
        identify(robot, trajectory, settings, validation=renamed)

    settings["tasks"]["common"]["joints"]["active_joints"] = ["knee"]
    with pytest.raises(ValueError, match="'knee' is not in the model"):
        identify(robot, trajectory, settings)


def test_every_recorded_joint_is_active_by_default(robot, trajectory):
    settings = _settings(robot.model)
    expected = identify(robot, trajectory, settings)
    del settings["tasks"]["common"]["joints"]
    assert _numbers(identify(robot, trajectory, settings)) == _numbers(expected)


# ── warnings ────────────────────────────────────────────────────


@pytest.mark.parametrize("noise, warned", [(0.5, False), (5e-4, True)])
def test_noise_in_the_wrong_unit_is_reported(
    robot, observations, caplog, noise, warned
):
    settings = _settings(robot.model, method="map", noise_std=noise)
    calibrate(robot, observations, settings)
    assert ("times the given noise" in caplog.text) == warned


def test_a_filter_for_another_rate_is_reported(robot, trajectory, caplog):
    settings = _settings(robot.model)
    identify(robot, trajectory, settings)
    assert "sampled at" not in caplog.text
    processing = settings["tasks"]["identification"]["signal_processing"]
    processing["sampling_frequency"] = 1000.0
    identify(robot, trajectory, settings)
    assert "sampled at 100 Hz but the filter is designed for 1000 Hz" in caplog.text


def test_the_documented_script_runs(robot):
    page = Path(__file__).parents[2] / "docs/source/workflows/script.md"
    blocks = re.findall(r"^```python\n(.*?)^```", page.read_text("utf-8"), re.M | re.S)
    observations, motion = _observe(robot.model), _move(robot.model)
    names = {
        "robot": robot,
        "joint_names": list(robot.model.names)[1:],
        "tool_frame": TOOL,
        "q": observations.q,
        "points": observations.values[:, 0, :3],
        "t": motion.t,
        "motion": motion.q,
        "torque": motion.effort,
    }
    exec("\n".join(blocks), names)
    assert names["calibration"].valid and names["identification"].valid
