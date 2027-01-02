"""identify_payload(): only what the robot carries (#303)."""

import dataclasses
import types

import numpy as np
import pinocchio as pin
import pytest

from figaroh.data import TrajectoryData
from figaroh.identification import identify_payload
from figaroh.identification._body_fit import P10, at_centre_of_mass, fit_body
from figaroh.results import read_result, write_result

FRAME = "flange"
MASS, CENTRE = 2.0, np.array([0.03, -0.02, 0.08])
INERTIA = np.array([[8e-3, 1e-3, -5e-4], [1e-3, 1e-2, 7e-4], [-5e-4, 7e-4, 6e-3]])
PAYLOAD = pin.Inertia(MASS, CENTRE, INERTIA)
TRUE = dict(zip([f"{k}_payload" for k in P10], PAYLOAD.toDynamicParameters()))
TRUE.update(zip(["cx_payload", "cy_payload", "cz_payload"], CENTRE))
TENSOR = {
    "xx": (0, 0),
    "xy": (0, 1),
    "yy": (1, 1),
    "xz": (0, 2),
    "yz": (1, 2),
    "zz": (2, 2),
}
TRUE.update({f"Ic{k}_payload": INERTIA[ij] for k, ij in TENSOR.items()})


def _model(payload=None, mass_error=None):
    """The sample arm with a turned, shifted flange on its last joint."""
    model = pin.buildSampleModelManipulator()
    last = model.njoints - 1
    place = pin.SE3(pin.rpy.rpyToMatrix(0.3, -0.5, 0.9), np.array([0.05, 0.02, 0.1]))
    model.addFrame(pin.Frame(FRAME, last, 0, place, pin.FrameType.OP_FRAME))
    for i, error in enumerate([] if mass_error is None else mass_error, 1):
        body = model.inertias[i]
        model.inertias[i] = pin.Inertia(
            body.mass * (1 + error), body.lever, body.inertia * (1 + error)
        )
    if payload is not None:
        model.appendBodyToJoint(last, payload, place)
    return model


def _robot(model=None):
    model = _model() if model is None else model
    return types.SimpleNamespace(model=model, q0=pin.neutral(model))


def _record(model, seed=0, n=150, static=False, noise=0.0, friction=None, noise_seed=9):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 25.0
    if static:
        q = rng.uniform(-1.5, 1.5, (n, model.nv))
        dq = ddq = np.zeros_like(q)
    else:
        w = 2 * np.pi * rng.uniform(0.2, 0.8, (3, 1, model.nv))
        a = rng.uniform(0.3, 1.0, (3, 1, model.nv))
        s, c = np.sin(w * t[:, None]), np.cos(w * t[:, None])
        q, dq, ddq = (a * s).sum(0), (a * w * c).sum(0), (-a * w**2 * s).sum(0)
    data = model.createData()
    effort = np.array([pin.rnea(model, data, *row) for row in zip(q, dq, ddq)])
    if friction is not None:
        fv, fs, off = friction
        effort = effort + fv * dq + fs * np.sign(dq) + off
    effort = effort + noise * np.random.default_rng(noise_seed).normal(size=q.shape)
    return TrajectoryData(
        t=t,
        joint_names=list(model.names)[1:],
        q=q,
        dq=dq,
        ddq=ddq,
        effort=effort,
        effort_kind="joint_torque",
        effort_unit="N·m",
    )


def _mass_error(result):
    return abs(result.parameter("m_payload").estimate - MASS)


@pytest.mark.parametrize("two", [False, True])
def test_motion_recovers_everything(two):
    """Acceptance: noise-free motion gives all ten parameters."""
    unloaded = _record(_model(), seed=1, n=120) if two else None
    result = identify_payload(
        _robot(), _record(_model(PAYLOAD)), FRAME, unloaded=unloaded
    )
    assert result.valid and not result.redundancy.held
    assert len(result.parameters) == 19
    for name, value in TRUE.items():
        assert result.parameter(name).estimate == pytest.approx(value, abs=1e-8), name


def test_postures_at_rest_give_mass_and_centre_only():
    """Acceptance: the inertia is reported as not determined."""
    data = _record(_model(PAYLOAD), n=12, static=True)
    data = dataclasses.replace(data, dq=None, ddq=None)
    result = identify_payload(_robot(), data, FRAME, static=True)
    for p in result.parameters:
        if p.name.startswith("I"):
            assert p.state == "fixed" and p.estimate is None
            assert "at rest" in p.estimate_reason
        else:
            assert p.estimate == pytest.approx(TRUE[p.name], abs=1e-9)
    assert len(result.redundancy.held) == 12
    assert result.covariance.names == (
        "m_payload",
        "mx_payload",
        "my_payload",
        "mz_payload",
    )


@pytest.mark.parametrize("seed", range(4))
def test_two_recordings_cancel_the_robot_model_error(seed):
    """Acceptance: 5 % error on the link masses of the robot."""
    error = np.random.default_rng(seed).normal(0, 0.05, 6)
    real, real_loaded = _model(None, error), _model(PAYLOAD, error)
    loaded = _record(real_loaded, seed=seed, noise=0.02, noise_seed=1)
    unloaded = _record(real, seed=seed, noise=0.02, noise_seed=2)
    one = identify_payload(_robot(), loaded, FRAME, link_mass_std=0.05)
    two = identify_payload(
        _robot(), loaded, FRAME, unloaded=unloaded, link_mass_std=0.05
    )
    assert _mass_error(two) < 0.2 * _mass_error(one)
    p1, p2 = one.parameter("m_payload"), two.parameter("m_payload")
    assert _mass_error(one) < 4 * p1.std and _mass_error(two) < 4 * p2.std
    quality = {m.name: m.value for m in two.quality}
    # the same motion twice: the model error cancels exactly
    assert quality["fit.mass_std_from_robot_model"] < 1e-9
    quality = {m.name: m.value for m in one.quality}
    assert (
        quality["fit.mass_std_from_robot_model"]
        > 10 * quality["fit.mass_std_from_noise"]
    )


def test_same_motion_twice_is_the_fit_of_the_difference():
    error = np.full(6, 0.05)
    loaded = _record(_model(PAYLOAD, error), noise=0.01, noise_seed=1)
    unloaded = _record(_model(None, error), noise=0.01, noise_seed=2)
    two = identify_payload(_robot(), loaded, FRAME, unloaded=unloaded)
    model = _model()
    data = model.createData()
    empty = np.array(
        [pin.rnea(model, data, *r) for r in zip(loaded.q, loaded.dq, loaded.ddq)]
    )
    difference = dataclasses.replace(
        loaded, effort=loaded.effort - unloaded.effort + empty
    )
    one = identify_payload(_robot(), difference, FRAME)
    for a, b in zip(two.parameters, one.parameters):
        assert a.estimate == pytest.approx(b.estimate, abs=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
def test_standard_deviation_matches_the_scatter(weighted):
    clean, sigma = _record(_model(PAYLOAD), n=100), 0.05
    errors = []
    for seed in range(40):
        noise = np.random.default_rng(seed).normal(0, sigma, clean.effort.shape)
        data = dataclasses.replace(clean, effort=clean.effort + noise)
        result = identify_payload(
            _robot(), data, FRAME, effort_std=sigma if weighted else None
        )
        errors.append(
            [
                (p.estimate - TRUE[p.name]) / p.std
                for p in map(
                    result.parameter, ("m_payload", "cz_payload", "mx_payload")
                )
            ]
        )
    assert np.all(np.abs(np.sqrt(np.mean(np.square(errors), axis=0)) - 1) < 0.35)


@pytest.mark.parametrize("two", [False, True])
def test_friction_is_separated(two):
    rng = np.random.default_rng(5)
    friction = rng.uniform(0.5, 2.0, (3, 6))
    loaded = _record(_model(PAYLOAD), friction=friction)
    unloaded = _record(_model(), seed=3, friction=friction) if two else None
    result = identify_payload(
        _robot(),
        loaded,
        FRAME,
        unloaded=unloaded,
        friction=("viscous", "coulomb", "offset"),
    )
    assert result.parameter("m_payload").estimate == pytest.approx(MASS, abs=1e-8)
    for key, values in zip(("fv", "fs", "off"), friction):
        for joint, value in zip(loaded.joint_names, values):
            p = result.parameter(f"{key}_{joint}")
            assert p.joint == joint and p.estimate == pytest.approx(value, abs=1e-8)
    assert result.parameter("fv_elbow_joint").unit == "N·m·s/rad"


def test_physical_limits():
    """Noise asks for an impossible inertia: the reported body is possible."""
    point = pin.Inertia(0.5, np.array([0.0, 0.0, 0.05]), 1e-7 * np.eye(3))
    loaded = _record(_model(point), noise=0.3, n=100)
    result = identify_payload(_robot(), loaded, FRAME)
    p10 = [result.parameter(f"{k}_payload").estimate for k in P10]
    assert {m.name: m.value for m in result.quality}["physical.limit_active"] == 1
    P = pin.PseudoInertia.FromDynamicParameters(np.array(p10)).toMatrix()
    assert np.linalg.eigvalsh(P).min() > -1e-8
    assert abs(p10[0] - 0.5) < 5 * result.parameter("m_payload").std


def test_no_payload_has_no_centre():
    result = identify_payload(_robot(), _record(_model(), noise=0.05), FRAME)
    p = result.parameter("cx_payload")
    assert result.valid and p.estimate is None and "zero" in p.estimate_reason


def test_a_vertical_axis_alone_determines_nothing():
    robot, loaded = _robot(), _model(PAYLOAD)
    data = robot.model.createData()
    pin.computeJointJacobians(robot.model, data, robot.q0)
    axis = data.J[3:, 0]
    for model in (robot.model, loaded):
        model.gravity.linear = -9.81 * axis
    data = _record(loaded, n=10, static=True)
    first = data.joint_names[:1]
    result = identify_payload(robot, data, FRAME, static=True, joints=first)
    assert result.status == "failed" and "no parameter" in result.status_reason
    assert not result.parameters


def test_one_moving_joint_gives_only_what_it_shows():
    """Every value that is given is right; the others say they are unknown."""
    data = _record(_model(PAYLOAD))
    still = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    q = np.where(still, 0.4, data.q)
    dq, ddq = data.dq * (1 - still), data.ddq * (1 - still)
    model = _model(PAYLOAD)
    work = model.createData()
    effort = np.array([pin.rnea(model, work, *row) for row in zip(q, dq, ddq)])
    data = dataclasses.replace(data, q=q, dq=dq, ddq=ddq, effort=effort)
    result = identify_payload(_robot(), data, FRAME)
    given = [p for p in result.parameters if p.estimate is not None]
    assert result.valid and 0 < len(given) < 19
    for p in given:
        assert p.estimate == pytest.approx(TRUE[p.name], abs=1e-6), p.name


def test_subset_of_joints_ignores_other_efforts():
    data = _record(_model(PAYLOAD))
    kinds = ["motor_current"] + ["joint_torque"] * 5
    units = ["A"] + ["N·m"] * 5
    data = dataclasses.replace(data, effort_kind=kinds, effort_unit=units)
    with pytest.raises(ValueError, match="motor_current"):
        identify_payload(_robot(), data, FRAME)
    result = identify_payload(_robot(), data, FRAME, joints=data.joint_names[1:])
    assert result.parameter("m_payload").estimate == pytest.approx(MASS, abs=1e-8)


def test_mask_drops_samples():
    data = _record(_model(PAYLOAD))
    effort = data.effort.copy()
    effort[:30] += 100.0
    mask = np.arange(len(data.t)) >= 30
    data = dataclasses.replace(data, effort=effort, mask=mask)
    result = identify_payload(_robot(), data, FRAME)
    assert result.parameter("m_payload").estimate == pytest.approx(MASS, abs=1e-8)


def test_arguments_are_not_changed_and_the_file_keeps_the_result(tmp_path):
    robot, data = _robot(), _record(_model(PAYLOAD), noise=0.01)
    before = robot.model.copy()
    result = identify_payload(robot, data, FRAME, link_mass_std=0.03)
    assert robot.model == before and not hasattr(robot, "stages")
    write_result(result, tmp_path / "result.json")
    assert read_result(tmp_path / "result.json") == result


@pytest.mark.parametrize(
    "change, match",
    [
        ({"frame": "nowhere"}, "not in the model"),
        ({"frame": "universe"}, "does not move"),
        ({"joints": ["nothing"]}, "has no joint"),
        ({"joints": []}, "once"),
        ({"friction": "stiction"}, "friction"),
        ({"effort_std": -1.0}, "positive"),
        ({"effort_std": [1.0, 2.0]}, "one for each"),
        ({"effort_std": {"elbow_joint": 1.0}}, "one value for each"),
        ({"link_mass_std": 5}, "relative"),
        ({"static": True}, "at rest"),
    ],
)
def test_wrong_arguments(change, match):
    args = {"frame": FRAME, **change}
    with pytest.raises(ValueError, match=match):
        identify_payload(_robot(), _record(_model(PAYLOAD), n=5), **args)


def test_missing_derivatives_are_refused():
    data = dataclasses.replace(_record(_model(PAYLOAD), n=5), ddq=None)
    with pytest.raises(ValueError, match="needs dq and ddq"):
        identify_payload(_robot(), data, FRAME)
    with pytest.raises(TypeError, match="TrajectoryData"):
        identify_payload(_robot(), {"q": data.q}, FRAME)


def test_centre_of_mass_jacobian():
    p10 = PAYLOAD.toDynamicParameters()
    _, J = at_centre_of_mass(p10)
    step = 1e-6
    for k in range(10):
        d = np.eye(10)[k] * step
        up, down = at_centre_of_mass(p10 + d)[0], at_centre_of_mass(p10 - d)[0]
        np.testing.assert_allclose(J[:, k], (up - down) / (2 * step), atol=1e-6)


def test_fewer_rows_than_parameters():
    rng = np.random.default_rng(0)
    fit = fit_body(rng.normal(size=(4, 10)), rng.normal(size=4), np.ones(10))
    assert fit.rank == 4 and not fit.determined.any()
