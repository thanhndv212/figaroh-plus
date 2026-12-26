"""Calibration kinematics give the same values with any backend (#313)."""

import numpy as np
import pinocchio as pin
import pytest
from test_mujoco_jacobian import URDF

from figaroh.backends.mujoco import MUJOCO_AVAILABLE, MuJoCoBackend
from figaroh.backends.pinocchio import PinocchioBackend
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    calculate_identifiable_kinematics_model,
    calculate_kinematics_model,
    get_rel_jac,
    get_rel_kinreg,
)

BACKENDS = {
    "pinocchio-same-data": lambda path, model, data: PinocchioBackend.from_model(
        model, data
    ),
    "pinocchio-own-data": lambda path, model, data: PinocchioBackend.from_model(
        model, model.createData()
    ),
    "pinocchio-own-model": lambda path, model, data: PinocchioBackend(path),
    "mujoco": lambda path, model, data: MuJoCoBackend(path),
}
PARAMETERS = {
    "d_px_j1": 0.01,
    "d_phiy_j2": 0.02,
    "d_pz_j3": -0.015,
    "k_RZ_j1": 1e-3,
    "k_RY_j2": 2e-3,
    "pEEx_1": 0.05,
}
Q = np.array([[0.5, 0.2, 0.1], [-1.1, 0.9, -0.3]])


@pytest.fixture(params=BACKENDS)
def make_backend(request):
    if request.param == "mujoco" and not MUJOCO_AVAILABLE:
        pytest.skip("MuJoCo not installed")
    return BACKENDS[request.param]


@pytest.fixture
def robot(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text(URDF)
    model = pin.buildModelFromUrdf(str(path))
    # tilted, so that the torque about the vertical first joint counts too
    model.gravity.linear = np.array([3.0, -5.0, -8.0])
    return str(path), model


def _config(model, **changes):
    config = dict(
        param_name=[],
        NbSample=len(Q),
        NbMarkers=1,
        calibration_index=6,
        measurability=[True] * 6,
        start_frame="universe",
        end_frame="tool",
        actJoint_idx=[1, 2, 3],
        calib_model="full_params",
        non_geom=False,
        IDX_TOOL=model.getFrameId("tool"),
        base_to_ref_frame=None,
        ref_frame=None,
        payloads=None,
    )
    config.update(changes)
    return config


def _compare(robot, make_backend, call):
    path, model = robot
    expected = call(model, model.createData(), None)
    data = model.createData()
    got = call(model, data, make_backend(path, model, data))
    assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_nominal_poses(robot, make_backend):
    config = _config(robot[1])
    _compare(
        robot,
        make_backend,
        lambda m, d, b: calc_updated_fkm(m, d, np.array([]), Q, config, backend=b),
    )


@pytest.mark.parametrize("payload", [False, True])
def test_poses_with_parameters_and_elasticity(robot, make_backend, payload):
    """The parameters are in the caller's model only, not in the backend's."""
    path, model = robot
    config = _config(model, param_name=list(PARAMETERS), non_geom=True)
    if payload:
        weight = {"mass": 3.0, "center_of_mass": [0.02, 0.0, 0.08], "frame": "tool"}
        config.update(payloads={"weight": weight}, sample_payload=["weight"] * len(Q))
    values = np.array(list(PARAMETERS.values()))

    def poses(m, d, b):
        return calc_updated_fkm(m, d, values, Q, config, backend=b)

    _compare(robot, make_backend, poses)
    # every parameter moves the poses
    full = poses(model, model.createData(), None)
    for j in range(len(values)):
        without = np.where(np.arange(len(values)) == j, 0.0, values)
        moved = calc_updated_fkm(model, model.createData(), without, Q, config)
        assert np.abs(moved - full).max() > 1e-5


def test_relative_regressor_and_jacobian(robot, make_backend):
    for function in (get_rel_kinreg, get_rel_jac):
        _compare(
            robot,
            make_backend,
            lambda m, d, b: function(m, d, "l1", "tool", Q[0], backend=b),
        )


@pytest.mark.parametrize("output", [2, 3])
def test_regressor_and_jacobian(robot, make_backend, output):
    config = _config(robot[1])
    _compare(
        robot,
        make_backend,
        lambda m, d, b: calculate_kinematics_model(Q[0], m, d, config, b)[output],
    )


@pytest.mark.parametrize("start_frame", ["universe", "l1"])
@pytest.mark.parametrize("calib_model", ["full_params", "joint_offset"])
def test_stacked_regressor(robot, make_backend, start_frame, calib_model):
    config = _config(robot[1], start_frame=start_frame, calib_model=calib_model)
    _compare(
        robot,
        make_backend,
        lambda m, d, b: calculate_identifiable_kinematics_model(
            Q, m, d, config, backend=b
        ),
    )
