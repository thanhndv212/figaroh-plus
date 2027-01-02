"""Load and bias of a force/torque sensor, and the contact wrench (#304)."""

import types
import warnings

import numpy as np
import pinocchio as pin
import pytest

from figaroh.identification import (
    SensorMotion,
    compensate_wrench,
    identify_sensor_load,
)
from figaroh.identification._body_fit import P10
from figaroh.identification.config import _extract_problem_config
from figaroh.results import read_result, write_result

FRAME = "sensor"
CENTRE = np.array([0.02, -0.01, 0.07])
INERTIA = np.array([[5e-3, 4e-4, -3e-4], [4e-4, 6e-3, 2e-4], [-3e-4, 2e-4, 3e-3]])
LOAD = pin.Inertia(1.5, CENTRE, INERTIA)
BIAS = np.array([3.0, -2.0, 5.0, 0.1, -0.2, 0.05])
NOISE = np.array([0.1, 0.1, 0.1, 0.005, 0.005, 0.005])
TRUE = dict(zip([f"{k}_load" for k in P10], LOAD.toDynamicParameters()))
TRUE.update(zip(["cx_load", "cy_load", "cz_load"], CENTRE))
TRUE.update(
    zip(["bias_fx", "bias_fy", "bias_fz", "bias_tx", "bias_ty", "bias_tz"], BIAS)
)
SIGN = {"sensor_on_load": 1.0, "load_on_sensor": -1.0}
DOWN = np.array([0.0, 0.0, -9.81])


def _robot():
    """The sample arm with a turned, shifted sensor frame inside the chain."""
    model = pin.buildSampleModelManipulator()
    place = pin.SE3(pin.rpy.rpyToMatrix(0.3, -0.5, 0.9), np.array([0.05, 0.02, 0.1]))
    joint = model.njoints - 2
    model.addFrame(pin.Frame(FRAME, joint, 0, place, pin.FrameType.OP_FRAME))
    return types.SimpleNamespace(model=model, q0=pin.neutral(model))


def _trajectory(model, n=200, rate=100.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / rate
    w = 2 * np.pi * rng.uniform(0.2, 0.8, (3, 1, model.nv))
    a = rng.uniform(0.3, 1.0, (3, 1, model.nv))
    s, c = np.sin(w * t[:, None]), np.cos(w * t[:, None])
    return t, (a * s).sum(0), (a * w * c).sum(0), (-a * w**2 * s).sum(0)


def _moving(seed=0, n=200):
    robot = _robot()
    _, q, dq, ddq = _trajectory(robot.model, n, seed=seed)
    return SensorMotion.from_joints(robot, FRAME, robot.model.names[1:], q, dq, ddq)


def _tilted(rotations):
    return SensorMotion.from_poses(None, None, np.array(rotations), static=True)


THREE = [np.eye(3), pin.rpy.rpyToMatrix(0.6, 0, 0), pin.rpy.rpyToMatrix(0, 0.6, 0)]


def _read(motion, direction, contact=None, noise=0, seed=0):
    """What the sensor reads, from Newton and Euler at the centre of mass.

    ``contact`` is the wrench the environment applies to the load, at the
    sensor frame.
    """
    out = np.zeros((motion.n_samples, 6))
    for i in range(motion.n_samples):
        v, w = motion.velocity[i, :3], motion.velocity[i, 3:]
        dw = motion.acceleration[i, 3:]
        origin = motion.acceleration[i, :3] + np.cross(w, v)
        centre = origin + np.cross(dw, CENTRE) + np.cross(w, np.cross(w, CENTRE))
        force = LOAD.mass * (centre - motion.gravity[i])
        moment = INERTIA @ dw + np.cross(w, INERTIA @ w) + np.cross(CENTRE, force)
        needed = np.concatenate([force, moment])
        if contact is not None:
            needed = needed - contact
        out[i] = SIGN[direction] * needed + BIAS
    return out + noise * NOISE * np.random.default_rng(seed).normal(size=out.shape)


@pytest.mark.parametrize("direction", SIGN)
def test_three_postures_give_mass_centre_and_bias(direction):
    """Acceptance: three directions of gravity are enough, without inertia."""
    motion = _tilted(THREE)
    result = identify_sensor_load(
        motion, _read(motion, direction), direction=direction, wrench_std=NOISE
    )
    assert result.valid
    for p in result.parameters:
        if p.kind == "inertia":
            assert p.estimate is None and "at rest" in p.estimate_reason
        else:
            assert p.estimate == pytest.approx(TRUE[p.name], abs=1e-9), p.name
    assert len(result.redundancy.held) == 12


@pytest.mark.parametrize("direction", SIGN)
@pytest.mark.parametrize("given", [None, NOISE])
def test_motion_gives_everything(direction, given):
    """Acceptance: all ten parameters and the bias."""
    motion = _moving()
    result = identify_sensor_load(
        motion, _read(motion, direction), direction=direction, wrench_std=given
    )
    assert result.valid and not result.redundancy.held
    assert len(result.parameters) == 25
    for name, value in TRUE.items():
        assert result.parameter(name).estimate == pytest.approx(value, abs=1e-8), name


@pytest.mark.parametrize("angle", [0.0, 1e-3, 0.02])
def test_similar_orientations_are_reported(angle):
    """Acceptance: no value when the weight cannot be told from the bias."""
    small = [np.eye(3)] + [
        pin.rpy.rpyToMatrix(*rpy) for rpy in ((angle, 0, 0), (0, angle, 0))
    ]
    motion = _tilted(small)
    wrench = _read(motion, "load_on_sensor")
    result = identify_sensor_load(
        motion, wrench, direction="load_on_sensor", wrench_std=NOISE
    )
    found = {p.name: p for p in result.parameters}
    for name in ("m_load", "mz_load", "cz_load", "bias_fz"):
        if name in found:
            assert found[name].estimate is None and found[name].estimate_reason
    if angle:
        text = result.status_reason + str([p.estimate_reason for p in found.values()])
        assert "too similar" in text


def test_a_tilt_about_one_axis_gives_part_of_the_answer():
    motion = _tilted([pin.rpy.rpyToMatrix(a, 0, 0) for a in (-0.02, 0, 0.02, 0.4)])
    result = identify_sensor_load(
        motion,
        _read(motion, "load_on_sensor"),
        direction="load_on_sensor",
        wrench_std=NOISE,
    )
    assert result.valid
    for p in result.parameters:
        if p.estimate is not None:
            assert p.estimate == pytest.approx(TRUE[p.name], abs=1e-7), p.name


def test_nothing_remains_without_contact():
    """Acceptance: the mean remaining wrench is zero within its uncertainty."""
    scores = []
    for seed in range(20):
        motion = _moving(seed)
        result = identify_sensor_load(
            motion,
            _read(motion, "load_on_sensor", noise=1, seed=seed),
            direction="load_on_sensor",
        )
        other = _moving(seed + 100, n=60)
        rest = compensate_wrench(
            result, other, _read(other, "load_on_sensor", noise=1, seed=seed + 50)
        )
        scores.append(rest.mean / rest.mean_std)
        assert np.sqrt(np.mean((rest.wrench / rest.std) ** 2)) == pytest.approx(
            1, abs=0.3
        )
    scores = np.array(scores)
    assert np.abs(scores).max() < 4
    assert np.sqrt(np.mean(scores**2)) == pytest.approx(1, abs=0.35)


@pytest.mark.parametrize("direction", SIGN)
def test_a_contact_force_is_found_at_the_tip(direction):
    """Acceptance: value and sign of a force at a chosen frame."""
    motion = _moving()
    result = identify_sensor_load(
        motion, _read(motion, direction), direction=direction, wrench_std=NOISE
    )
    tip = pin.SE3(pin.rpy.rpyToMatrix(0.2, 0.4, -0.3), np.array([0.01, 0.03, 0.2]))
    push = np.array([1.0, -4.0, 7.0])
    at_sensor = np.concatenate(
        [tip.rotation @ push, np.cross(tip.translation, tip.rotation @ push)]
    )
    wrench = _read(motion, direction, contact=at_sensor)
    found = compensate_wrench(result, motion, wrench, at=tip)
    np.testing.assert_allclose(found.wrench[:, :3], np.tile(push, (200, 1)), atol=1e-7)
    np.testing.assert_allclose(found.wrench[:, 3:], 0, atol=1e-7)


def test_a_table_that_carries_the_load_pushes_it_up():
    motion = _tilted(THREE)
    result = identify_sensor_load(
        motion,
        _read(motion, "load_on_sensor"),
        direction="load_on_sensor",
        wrench_std=NOISE,
    )
    level = _tilted([np.eye(3)])
    # the table carries everything: the sensor reads its bias only
    found = compensate_wrench(result, level, BIAS[None])
    np.testing.assert_allclose(found.mean[:3], [0, 0, 1.5 * 9.81], atol=1e-8)


def test_poses_give_the_same_motion_as_joints():
    robot = _robot()
    model, data = robot.model, robot.model.createData()
    t, q, dq, ddq = _trajectory(model, n=600, rate=400.0)
    joints = SensorMotion.from_joints(robot, FRAME, model.names[1:], q, dq, ddq)
    frame = model.getFrameId(FRAME)
    poses = []
    for row in q:
        pin.framesForwardKinematics(model, data, row)
        poses.append(data.oMf[frame].copy())
    motion = SensorMotion.from_poses(
        t, [p.translation for p in poses], [p.rotation for p in poses], frame=FRAME
    )
    inside = slice(40, -40)  # a spline is less exact at its ends
    np.testing.assert_allclose(motion.gravity, joints.gravity, atol=1e-9)
    for key, tol in (("velocity", 1e-5), ("acceleration", 0.1)):
        np.testing.assert_allclose(
            getattr(motion, key)[inside], getattr(joints, key)[inside], atol=tol
        )
    mask = np.zeros(len(t), dtype=bool)
    mask[inside] = True
    result = identify_sensor_load(
        motion,
        _read(joints, "load_on_sensor"),
        direction="load_on_sensor",
        mask=mask,
    )
    for name, value in TRUE.items():
        # 0.1 m/s² of spline error on 1.5 kg
        assert result.parameter(name).estimate == pytest.approx(value, abs=5e-3), name


def test_the_standard_deviations_match_the_scatter():
    motion = _moving(n=100)
    runs = [
        identify_sensor_load(
            motion,
            _read(motion, "load_on_sensor", noise=1, seed=seed),
            direction="load_on_sensor",
        )
        for seed in range(40)
    ]
    for name, value in TRUE.items():
        found = [run.parameter(name) for run in runs]
        score = [(p.estimate - value) / p.std for p in found]
        assert np.sqrt(np.mean(np.square(score))) == pytest.approx(1, abs=0.4), name


def test_an_unknown_inertia_is_not_taken_as_zero():
    still, moving = _tilted(THREE), _moving(n=20)
    result = identify_sensor_load(
        still,
        _read(still, "load_on_sensor"),
        direction="load_on_sensor",
        wrench_std=NOISE,
    )
    moving = SensorMotion(
        "sensor", moving.velocity, moving.acceleration, moving.gravity
    )
    with pytest.raises(ValueError, match="static=True"):
        compensate_wrench(result, moving, np.zeros((20, 6)))


def test_the_result_can_be_written_and_used_again(tmp_path):
    motion = _moving(n=50)
    wrench = _read(motion, "load_on_sensor", noise=1)
    result = identify_sensor_load(motion, wrench, direction="load_on_sensor")
    write_result(result, tmp_path / "result.json")
    again = read_result(tmp_path / "result.json")
    np.testing.assert_array_equal(
        compensate_wrench(again, motion, wrench).wrench,
        compensate_wrench(result, motion, wrench).wrench,
    )


def test_wrong_arguments():
    motion = _tilted(THREE)
    wrench = _read(motion, "load_on_sensor")
    with pytest.raises(ValueError, match="direction"):
        identify_sensor_load(motion, wrench, direction="down")
    with pytest.raises(ValueError, match="shape"):
        identify_sensor_load(motion, wrench[:2], direction="load_on_sensor")
    with pytest.raises(ValueError, match="6 positive"):
        identify_sensor_load(
            motion, wrench, direction="load_on_sensor", wrench_std=[1, 1]
        )
    with pytest.raises(TypeError, match="SensorMotion"):
        identify_sensor_load(wrench, wrench, direction="load_on_sensor")
    with pytest.raises(ValueError, match="dq and ddq"):
        robot = _robot()
        SensorMotion.from_joints(
            robot, FRAME, robot.model.names[1:], np.zeros((3, robot.model.nv))
        )
    with pytest.raises(ValueError, match="rotation matrices"):
        _tilted([np.eye(3), 2 * np.eye(3)])
    result = identify_sensor_load(
        motion, wrench, direction="load_on_sensor", wrench_std=NOISE
    )
    other = SensorMotion.from_poses(
        None, None, np.array(THREE), frame="flange", static=True
    )
    with pytest.raises(ValueError, match="flange"):
        compensate_wrench(result, other, wrench)


@pytest.mark.parametrize("value, warns", [(True, True), (False, False), ([], False)])
def test_the_offsets_key_is_deprecated(value, warns):
    found = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _extract_problem_config(found, {"external_wrench_offsets": value})
    assert found["external_wrench_offsets"] == value
    assert [w.category for w in caught] == [FutureWarning] * warns
    assert all("identify_sensor_load" in str(w.message) for w in caught)
