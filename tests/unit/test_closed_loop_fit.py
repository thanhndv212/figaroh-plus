# Copyright [2021-2027] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fits of invented mechanisms with closed loops (#299): no real robot."""

import json
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pinocchio as pin
import pytest
import yaml
from scipy.optimize import least_squares
from test_calibration_closed_loops import _robot as four_bar_robot

from figaroh.calibration import closed_loop_kinematics, estimation
from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import calc_updated_fkm
from figaroh.calibration.parameter import BASE_TPL
from figaroh.utils.error_handling import CalibrationError, ConfigurationError

POSE = ["x1", "y1", "z1", "phix1", "phiy1", "phiz1"]
POSE_STD = np.array([1e-4] * 3 + [3e-4] * 3)


def _at(*p):
    return pin.SE3(np.eye(3), np.array(p, dtype=float))


def _add(model, parent, kind, placement, name):
    parent = model.getJointId(parent) if parent else 0
    model.addJoint(parent, getattr(pin, f"JointModel{kind}")(), placement, name)


def _frame(model, name, joint, placement):
    parent = model.getJointId(joint)
    model.addFrame(pin.Frame(name, parent, 0, placement, pin.FrameType.OP_FRAME))


def _mechanism(model, active, loops, reference, low, high, known, **more):
    loops = [dict(zip(("name", "frame_a", "frame_b", "axes"), x)) for x in loops]
    table = {"reference_posture": reference, "loops": loops, **more}
    return SimpleNamespace(
        model=model, active=active, table=table, low=low, high=high, known=known
    )


def four_bar():
    """A crank, a coupler that carries the marker, and a rocker, about z."""
    m = pin.Model()
    _add(m, None, "RZ", _at(0, 0, 0), "crank")
    _add(m, "crank", "RZ", _at(0.4, 0, 0), "coupler")
    _add(m, None, "RZ", _at(0.45, 0, 0), "rocker")
    _frame(m, "rocker_tip", "rocker", _at(0.35, 0, 0))
    _frame(m, "coupler_tip", "coupler", _at(0.37, 0, 0))
    _frame(m, "marker", "coupler", _at(0.2, 0.1, 0.02))
    # where the coupler and rocker meet, on the upper side
    B, D = 0.4 * np.array([np.cos(1.0), np.sin(1.0)]), np.array([0.45, 0])
    d = np.linalg.norm(D - B)
    along, u = (0.37**2 - 0.35**2 + d**2) / (2 * d), (D - B) / d
    C = B + along * u + np.sqrt(0.37**2 - along**2) * np.array([-u[1], u[0]])
    return _mechanism(
        m,
        ["crank"],
        [("bar", "rocker_tip", "coupler_tip", ["x", "y"])],
        {
            "crank": 1.0,
            "coupler": float(np.arctan2(*(C - B)[::-1]) - 1.0),
            "rocker": float(np.arctan2(*(C - D)[::-1])),
        },
        [0.3],
        [1.8],
        known=True,
    )


def parallelogram():
    """A tree cut from a URDF. This special four-bar determines less."""
    return _mechanism(
        four_bar_robot().model,
        ["crank"],
        [("bar", "tip_a", "tip_b", ["x", "y"])],
        {"crank": 1.0, "coupler": -1.0, "rocker": 1.0},
        [0.5],
        [2.2],
        known=True,
    )


def serial():
    """A chain whose knee is driven by a crank through a rod; unknown frames."""
    m = pin.Model()
    _add(m, None, "RZ", _at(0, 0, 0.9), "yaw")
    _add(m, "yaw", "RY", _at(0.05, 0, 0), "hip")
    _add(m, "hip", "RY", _at(-0.02, 0.03, -0.06), "crank")
    _add(m, "crank", "RY", _at(0.07, 0, 0), "rod")
    _add(m, "hip", "RY", _at(0, 0, -0.4), "knee")
    _add(m, "knee", "RX", _at(0.01, 0, -0.38), "ankle")
    _add(m, "yaw", "RX", _at(0, 0.2, 0), "elsewhere")
    _frame(m, "lever", "knee", _at(0.05, 0.03, 0.01))
    _frame(m, "rod_tip", "rod", _at(0, 0, -0.33))
    _frame(m, "marker", "ankle", _at(0, 0, 0))
    return _mechanism(
        m,
        ["yaw", "hip", "crank", "ankle", "elsewhere"],
        [("rod", "lever", "rod_tip", ["x", "z"])],
        {"rod": -0.09},
        [-1.0, -0.8, -0.4, -0.5, -1.0],
        [1.0, 0.8, 0.4, 0.5, 1.0],
        known=False,
    )


def platform():
    """Six legs with a ball joint at the top, and a floating platform."""
    rng = np.random.default_rng(3)
    a = np.radians([-15, 15, 105, 135, 225, 255])
    c = np.radians([-45, 45, 75, 165, 195, 285])
    b = np.c_[0.6 * np.cos(a), 0.6 * np.sin(a), 0 * a] + rng.normal(0, 0.02, (6, 3))
    p = np.c_[0.35 * np.cos(c), 0.35 * np.sin(c), 0 * c] + rng.normal(0, 0.02, (6, 3))
    m = pin.Model()
    _add(m, None, "FreeFlyer", pin.SE3.Identity(), "platform")
    reference, loops, wanted = {"platform": [0, 0, 0.7, 0, 0, 0, 1.0]}, [], []
    for i in range(6):
        _add(m, None, "RX", _at(*b[i]), f"rx{i}")
        _add(m, f"rx{i}", "RY", _at(0, 0, 0), f"ry{i}")
        _add(m, f"ry{i}", "PZ", _at(0, 0, 0), f"slide{i}")
        _frame(m, f"rod{i}", f"slide{i}", _at(0, 0, 0))
        _frame(m, f"top{i}", "platform", _at(*p[i]))
        d = p[i] + [0, 0, 0.7] - b[i]
        reference[f"rx{i}"] = float(np.arctan2(-d[1], d[2]))
        reference[f"ry{i}"] = float(np.arcsin(d[0] / np.linalg.norm(d)))
        reference[f"slide{i}"] = float(np.linalg.norm(d))
        loops.append((f"leg{i}", f"rod{i}", f"top{i}", ["x", "y", "z"]))
        wanted += [f"d_p{k}_rx{i}" for k in "xyz"] + [f"d_pz_slide{i}"]
        wanted += [f"d_p{k}_loop_b_leg{i}" for k in "xyz"]
    _frame(m, "marker", "platform", _at(0.1, 0.05, 0.03))
    home = np.array([reference[f"slide{i}"] for i in range(6)])
    active = [f"slide{i}" for i in range(6)]
    out = _mechanism(
        m, active, loops, reference, home - 0.1, home + 0.1, True, parameters=wanted
    )
    out.b, out.p = b, p
    return out


class Calibration(BaseCalibration):
    known = True

    def load_param(self, *args, **kwargs):
        super().load_param(*args, **kwargs)
        self.calib_config["known_baseframe"] = self.known
        self.calib_config["known_tipframe"] = self.known

    def cost_function(self, var):
        est = self.get_pose_from_measure(var)
        return self._compute_logmap_residuals(self.PEE_measured, est)


class Bench:
    def __init__(self, folder, mechanism):
        self.folder, self.mech, self.count = folder, mechanism, 0

    def file(self, readings, poses, std=POSE_STD):
        self.count += 1
        path = self.folder / f"{self.count}.csv"
        data = pd.DataFrame(poses, columns=POSE)
        data[self.mech.active] = readings
        data[[f"std_{c}" for c in POSE]] = np.tile(std, (len(poses), 1))
        data.to_csv(path, index=False, float_format="%.17g")
        return str(path)

    def calibrator(
        self,
        source="none.csv",
        validation=None,
        estimation=None,
        dofs=(True,) * 6,
        cls=Calibration,
        del_list=None,
        **table,
    ):
        data = {"source_file": source}
        if validation:
            data["validation_data_file"] = validation
        task = {
            "type": "kinematic_calibration",
            "joints": {"active_joints": self.mech.active},
            "kinematics": {
                "tool_frame": "marker",
                "closed_loops": {**self.mech.table, **table},
            },
            "measurements": {"markers": [{"measurable_dof": list(dofs)}]},
            "parameters": {"estimation": estimation or {}},
            "data": data,
        }
        config = {"robot": {"name": "x"}, "tasks": {"calibration": task}}
        self.count += 1
        path = self.folder / f"{self.count}.yaml"
        path.write_text(yaml.safe_dump(json.loads(json.dumps(config))))
        model = self.mech.model.copy()
        robot = SimpleNamespace(
            model=model, data=model.createData(), q0=pin.neutral(model)
        )
        made = type(cls.__name__, (cls,), {"known": self.mech.known})
        return made(robot, str(path), del_list)

    def postures(self, n, rng):
        """Readings, and closed postures of the nominal mechanism."""
        solver = self.calibrator()._loop_solver
        readings = rng.uniform(self.mech.low, self.mech.high, (n, len(self.mech.low)))
        q = []
        for reading in readings:
            closed, _, problem = solver.follow(reading)
            assert problem is None, problem
            q.append(closed)
        return readings, np.array(q)

    def poses(self, names, x, q):
        return self.calibrator()._loop_kinematics.pose_vectors(names, x, q)


FRAMES = dict(zip(BASE_TPL, [0.3, -0.2, 0.1, 0.05, -0.1, 0.4]))
FRAMES.update(
    zip(
        [f"{n}_1" for n in ("pEEx", "pEEy", "pEEz", "phiEEx", "phiEEy", "phiEEz")],
        [0.02, 0.05, -0.08, 0.2, 0.1, -0.3],
    )
)


def _data(bench, n=30, n_test=20, size=1e-3):
    """True errors of the identifiable parameters, and noise-free poses."""
    rng = np.random.default_rng(0)
    readings, q = bench.postures(n, rng)
    test, q_test = bench.postures(n_test, rng)
    frames = [] if bench.mech.known else list(FRAMES)
    nominal = bench.poses(frames, [FRAMES[k] for k in frames], q)
    calib = bench.calibrator(bench.file(readings, nominal))
    calib.initialize()
    names = calib.calib_config["param_name"]
    x = np.array([FRAMES.get(k, e) for k, e in zip(names, rng.normal(0, size, 99))])
    return SimpleNamespace(
        names=names,
        x=x,
        readings=readings,
        q=q,
        poses=bench.poses(names, x, q),
        test=test,
        test_poses=bench.poses(names, x, q_test),
        rng=rng,
    )


def _solve(calib, **kwargs):
    calib.initialize()
    return calib.solve(enable_logging=False, report=False, **kwargs)


@pytest.fixture(scope="module", params=[four_bar, parallelogram, serial, platform])
def case(request, tmp_path_factory):
    bench = Bench(tmp_path_factory.mktemp("loops"), request.param())
    return bench, _data(bench)


COUNTS = {
    "rocker_tip": (14, 24),
    "tip_a": (12, 24),
    "lever": (25, 54),
    "rod0": (42, 42),
}


def test_noise_free_recovery(case):
    bench, d = case
    calib = bench.calibrator(
        bench.file(d.readings, d.poses), bench.file(d.test, d.test_poses)
    )
    result = _solve(calib)
    assert calib.calib_config["param_name"] == d.names
    total = len(d.names) + len(calib.calib_config["absorbed_param_name"])
    assert (len(d.names), total) == COUNTS[bench.mech.table["loops"][0]["frame_a"]]
    assert calib.STATUS == "CALIBRATED"
    np.testing.assert_allclose(result.x, d.x, atol=1e-8)
    # the loops close at the solution
    kin = calib._loop_kinematics
    values = {n: v for n, v in zip(d.names, result.x) if n in kin.places}
    closed = kin._solve(values, calib.q_measured, None, False)["q"]
    with kin._geometry(values):
        assert max(np.abs(kin.solver.error(q)).max() for q in closed) < 1e-9
    # the separate validation file goes through the loops too
    metrics = calib._compute_validation_metrics()
    assert metrics["validation_source"] == "validation_data"
    assert np.abs(metrics["residuals_calibrated"]).max() < 1e-8
    assert np.abs(metrics["residuals_nominal"]).max() > 1e-4
    # the model itself is left nominal
    for mine, given in zip(
        calib.model.jointPlacements, bench.mech.model.jointPlacements
    ):
        assert mine == given


def test_noise_is_reduced_on_other_postures(case):
    bench, d = case
    noise = d.rng.normal(0, POSE_STD, d.poses.shape)
    calib = bench.calibrator(bench.file(d.readings, d.poses + noise))
    result = _solve(calib)
    _, q = bench.postures(20, np.random.default_rng(5))
    true = bench.poses(d.names, d.x, q)
    frames = calib._unknown_frame_names(calib.calib_config)
    before = [v if n in frames else 0.0 for n, v in zip(d.names, d.x)]

    def error(x):
        return np.linalg.norm((bench.poses(d.names, x, q) - true)[:, :3], axis=1).max()

    assert error(result.x) < 0.3 * error(before)
    z = (result.x - d.x) / np.array(calib.std_dev)
    assert np.sqrt(np.mean(z**2)) < 2.0


def test_platform_agrees_with_leg_lengths(tmp_path):
    """Each leg length is a distance between two points of the measured pose."""
    bench = Bench(tmp_path, platform())
    d = _data(bench)
    result = _solve(bench.calibrator(bench.file(d.readings, d.poses)))
    marker = bench.mech.model.frames[bench.mech.model.getFrameId("marker")].placement
    tops = [
        pin.SE3(pin.rpy.rpyToMatrix(v[3:]), v[:3]) * marker.inverse() for v in d.poses
    ]

    def residual(x):
        v, out = dict(zip(d.names, x)), []
        for i in range(6):
            b = bench.mech.b[i] + [v[f"d_p{k}_rx{i}"] for k in "xyz"]
            p = bench.mech.p[i] + [v[f"d_p{k}_loop_b_leg{i}"] for k in "xyz"]
            for T, reading in zip(tops, d.readings):
                length = np.linalg.norm(T.act(p) - b)
                out.append(length - v[f"d_pz_slide{i}"] - reading[i])
        return np.array(out)

    direct = least_squares(residual, 0 * d.x, method="lm", xtol=1e-15, ftol=1e-15)
    np.testing.assert_allclose(result.x, direct.x, atol=1e-8)


@pytest.mark.parametrize(
    "dofs", [(True,) * 6, (True, True, True, False, False, False), (0, 1, 0, 0, 0, 1)]
)
def test_exact_jacobians(tmp_path, dofs):
    """Against finite differences, for a cost function that weights and turns."""
    bench = Bench(tmp_path, serial())
    d = _data(bench, 6)

    class Weighted(Calibration):
        def cost_function(self, var):
            est = self.get_pose_from_measure(var)
            r = self._compute_logmap_residuals(
                self.PEE_measured, est, position_frame="world"
            )
            return r * np.repeat(np.arange(1, 7)[np.array(dofs, bool)], 6)

    calib = bench.calibrator(
        bench.file(d.readings, d.poses),
        dofs=[bool(v) for v in dofs],
        cls=Weighted,
    )
    calib.load_data_set()
    cfg = calib.calib_config
    names = cfg["param_name"] = list(calib._loop_kinematics.places) + [
        n for n in FRAMES if n in calib._unknown_frame_names(cfg)
    ]
    x = np.random.default_rng(1).normal(0, 2e-3, len(names))
    x += [FRAMES.get(n, 0.0) for n in names]
    cfg["prior_weights"] = np.arange(len(names), dtype=float)
    here = calib.get_pose_from_measure(x)

    def difference(function):
        step = 1e-6 * np.eye(len(x))
        return np.column_stack(
            [(function(x + s) - function(x - s)) / 2e-6 for s in step]
        )

    np.testing.assert_allclose(
        closed_loop_kinematics.objective_jacobian(calib, x),
        difference(calib._objective),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        calib.measurement_jacobian(names, x),
        difference(
            lambda y: calib._compute_logmap_residuals(
                here, calib.get_pose_from_measure(y)
            )
        ),
        atol=1e-7,
    )


def test_a_joint_error_means_the_same_as_in_an_open_chain(tmp_path):
    bench = Bench(tmp_path, serial())
    calib = bench.calibrator()
    names = [f"d_p{k}_ankle" for k in "xyz"] + [f"d_phi{k}_ankle" for k in "xyz"]
    names += list(FRAMES)
    x = np.array([1e-2, -2e-2, 3e-2, 0.1, -0.2, 0.3, *FRAMES.values()])
    _, q = bench.postures(4, np.random.default_rng(0))
    cfg = dict(calib.calib_config, closed_loops=None, NbSample=4, param_name=names)
    open_chain = calc_updated_fkm(calib.model, calib.data, x, q, cfg)
    np.testing.assert_allclose(
        bench.poses(names, x, q).T.flatten(), open_chain, atol=1e-10
    )


def test_wrong_poses_name_their_rows(case):
    bench, d = case
    poses, test = d.poses.copy(), d.test_poses.copy()
    poses[[3, 11], :3] += 0.15
    calib = bench.calibrator(bench.file(d.readings, poses))
    with pytest.raises(CalibrationError, match=r"rows \[3, 11\].*del_list") as error:
        calib.load_data_set()
    assert "another assembly" in str(error.value)
    assert calib.stages[0].status == "failed"

    calib = bench.calibrator(bench.file(d.readings, poses), del_list=[3, 11])
    result = _solve(calib)
    np.testing.assert_allclose(result.x, d.x, atol=1e-8)

    test[5, :3] += 0.15
    calib = bench.calibrator(bench.file(d.readings, d.poses), bench.file(d.test, test))
    with pytest.raises(CalibrationError, match=r"rows \[5\].*remove them"):
        calib.load_data_set()


def test_other_assembly_is_found(tmp_path):
    """The coupler and rocker of a four-bar can fold to the other side."""
    bench = Bench(tmp_path, parallelogram())
    d = _data(bench)
    solver = bench.calibrator()._loop_solver
    crank = d.readings[4, 0]
    # mirror the tip about the line from the coupler joint to the rocker joint
    line = np.array([0.5 - 0.3 * np.cos(crank), -0.3 * np.sin(crank)])
    turn = 2 * np.arctan2(line[1], line[0])
    model = solver.model
    q = d.q[4].copy()
    i, j = (model.joints[model.getJointId(n)].idx_q for n in ("coupler", "rocker"))
    q[i], q[j] = turn - (crank + q[i]) - crank, turn - q[j]
    # the rocker tip relative to its joint: mirror C - D about the same line
    q = solver.close(q)
    assert q is not None and np.abs(q - d.q[4]).max() > 0.1
    solver.update(q)
    M = solver.data.oMf[model.getFrameId("marker")]
    d.poses[4] = np.r_[M.translation, pin.rpy.matrixToRpy(M.rotation)]
    calib = bench.calibrator(bench.file(d.readings, d.poses))
    with pytest.raises(CalibrationError, match=r"rows \[4\]"):
        calib.load_data_set()


def test_steps_that_open_a_loop_are_rejected(tmp_path, monkeypatch):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)
    calib = bench.calibrator(bench.file(d.readings, d.poses))
    calib.initialize()
    close, calls = calib._loop_solver.close, []

    def fail_once(q, *args):
        calls.append(1)
        # after the evaluation at the start, 30 postures
        return None if 30 < len(calls) <= 60 else close(q, *args)

    monkeypatch.setattr(calib._loop_solver, "close", fail_once)
    calib._loop_kinematics._cache = {}
    result = calib.solve(enable_logging=False, report=False)
    np.testing.assert_allclose(result.x, d.x, atol=1e-8)
    assert calib.rejected_loop_steps == 1
    fit = next(s for s in calib.stages if s.stage == "fit")
    assert fit.metrics["rejected_loop_steps"]["value"] == 1


def test_start_that_does_not_close_names_its_rows(tmp_path):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)
    calib = bench.calibrator(bench.file(d.readings, d.poses), del_list=[0])
    calib.initialize()
    x = np.zeros(len(d.names))
    x[d.names.index("d_px_coupler")] = 5.0
    with pytest.raises(CalibrationError, match=r"do not close at CSV rows \[1, 2, 3,"):
        calib.solve_optimisation(var_init=x)


@pytest.mark.parametrize("method", ["excitation", "map", "map_cv", "cv_subset"])
def test_other_methods(tmp_path, method):
    bench = Bench(tmp_path, serial())
    d = _data(bench, 25)
    noise = d.rng.normal(0, POSE_STD, d.poses.shape)
    settings = {"method": method, "noise_std": "per_posture", "cv_folds": 3}
    calib = bench.calibrator(
        bench.file(d.readings, d.poses + noise),
        bench.file(d.test, d.test_poses),
        estimation=settings,
    )
    _solve(calib)
    metrics = calib._compute_validation_metrics()
    assert np.abs(metrics["residuals_calibrated"][:60]).max() < 5e-4
    with pytest.raises(CalibrationError, match="redistribute_parameters"):
        calib.redistribute_parameters()


@pytest.mark.parametrize("weight", [1.0, 1000.0])
def test_joint_noise_adds_to_the_pose_noise(tmp_path, weight):
    bench = Bench(tmp_path, serial())
    d = _data(bench, 25)

    class Weighted(Calibration):
        def cost_function(self, var):
            return weight * super().cost_function(var)

    source = bench.file(d.readings, d.poses, POSE_STD * weight)
    joints = dict(zip(bench.mech.active, [1e-3, 2e-3, 3e-3, 4e-3, 5e-3]))
    settings = {"noise_std": "per_posture"}
    calib = bench.calibrator(
        source, estimation=settings, cls=Weighted, joint_noise_std=joints
    )
    for _ in range(2):  # loading again must not add the noise twice
        calib.load_data_set()
    R, s = calib.noise_rotation, calib.sample_noise_std
    cov = R @ (s[:, :, None] ** 2 * R.transpose(0, 2, 1)) / weight**2

    # against readings drawn with that noise, on the nominal mechanism
    solver, rng = calib._loop_solver, np.random.default_rng(2)
    q = calib.q_measured[3]
    names, x = list(FRAMES), list(calib._loop_frames.values())
    kin = calib._loop_kinematics
    here = kin.poses(names, x, [q])[0]
    draws = solver.readings(q) + rng.normal(0, list(joints.values()), (4000, 5)) / 10
    moved = kin.poses(names, x, [solver.with_readings(q, r) for r in draws])
    twists = 10 * np.array([pin.log6(here.actInv(M)).vector for M in moved])
    expected = np.cov(twists.T) + np.diag(POSE_STD**2)
    np.testing.assert_allclose(cov[3], expected, atol=0.06 * np.abs(expected).max())
    assert calib.create_param_list() and calib.solve(enable_logging=False, report=False)


def test_partly_measured_pose(tmp_path):
    bench = Bench(tmp_path, serial())
    d = _data(bench)
    calib = bench.calibrator(
        bench.file(d.readings, d.poses), dofs=[True] * 3 + [False] * 3
    )
    _solve(calib)
    residual = calib.get_pose_from_measure(calib.LM_result.x) - calib.PEE_measured
    assert np.abs(residual).max() < 1e-8


def test_default_cost_function_and_exclusion_of_outliers(tmp_path):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)
    d.poses[7, 0] += 2e-3  # too small to be another assembly

    class Default(Calibration):
        cost_function = BaseCalibration.cost_function

    calib = bench.calibrator(bench.file(d.readings, d.poses), cls=Default)
    calib.initialize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = calib.solve(enable_logging=False, report=False, outlier_threshold=5e-4)
    np.testing.assert_allclose(result.x, d.x, atol=1e-8)
    assert calib._excluded_rows is not None


def test_extra_cost_rows_are_refused(tmp_path):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)

    class Regularised(Calibration):
        def cost_function(self, var):
            return np.append(super().cost_function(var), 0.1 * var)

    calib = bench.calibrator(bench.file(d.readings, d.poses), cls=Regularised)
    with pytest.raises(CalibrationError, match="measurement residuals only"):
        _solve(calib)


def test_exports_are_refused_and_reports_are_written(tmp_path):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)
    calib = bench.calibrator(bench.file(d.readings, d.poses))
    _solve(calib)
    for export in (calib.redistribute_parameters, calib.joint_corrections):
        for args in ({}, {"lift": False})[: 1 + (export == calib.joint_corrections)]:
            with pytest.raises(CalibrationError, match="closed_loops"):
                export(**args)
        with pytest.raises(CalibrationError, match="export_closed_loop_parameters"):
            export()
    calib.print_quality_report()
    assert calib.export_html_report(str(tmp_path / "report.html"))


def test_candidates(tmp_path):
    bench = Bench(tmp_path, serial())
    names = estimation.joint_candidates(None, bench.calibrator().calib_config)
    joints = ["yaw", "hip", "crank", "rod", "knee", "ankle"]  # not "elsewhere"
    kinds = ["px", "py", "pz", "phix", "phiy", "phiz"]
    assert names == [f"d_{k}_{j}" for j in joints for k in kinds] + [
        f"d_{k}_loop_{side}_rod" for side in "ab" for k in kinds[:3]
    ]
    chosen = ["d_px_loop_b_rod", "d_px_crank"]
    config = bench.calibrator(parameters=chosen).calib_config
    assert estimation.joint_candidates(None, config) == chosen[::-1]
    assert estimation.settings(config)["dependency_tol"] == 1e-4
    config = bench.calibrator(estimation={"dependency_tol": 1e-6}).calib_config
    assert estimation.settings(config)["dependency_tol"] == 1e-6

    legs = platform()
    legs.table.pop("parameters")
    legs.table["loops"][0]["axes"] = ["x", "y", "z", "rx"]
    config = {
        "kinematics": {"tool_frame": "marker", "closed_loops": legs.table},
        "joints": {"active_joints": legs.active},
    }
    from figaroh.calibration.closed_loops import parse_closed_loops

    places = parse_closed_loops(config, legs.model)["parameters"]
    assert not any(n.endswith("_platform") for n in places)
    assert "d_phix_loop_a_leg0" in places and "d_phix_loop_a_leg1" not in places


def test_one_frame_in_two_loops():
    """Errors that share a frame add up instead of replacing each other."""
    model = four_bar_robot().model
    tip = model.getFrameId("tip_a")
    places = {"one": ("frame", tip, 0), "two": ("frame", tip, 0)}
    solver = SimpleNamespace(model=model)
    kin = closed_loop_kinematics.ClosedLoopKinematics(solver, places, tip)
    x = model.frames[tip].placement.translation[0]
    with kin._geometry({"one": 0.1, "two": 0.2}):
        assert model.frames[tip].placement.translation[0] == pytest.approx(x + 0.3)
    assert model.frames[tip].placement.translation[0] == x


@pytest.mark.parametrize(
    "table, message",
    [
        ({"parameters": []}, "list of parameter names"),
        ({"parameters": ["d_px_nowhere"]}, r"unknown parameters \['d_px_nowhere'\]"),
        ({"joint_noise_std": -1.0}, "not negative"),
        ({"joint_noise_std": [1.0, 2.0]}, "one per measured joint"),
        ({"joint_noise_std": {"rocker": 1.0}}, "unknown keys"),
        ({"joint_noise_std": 1e-4}, "per_posture"),
    ],
)
def test_wrong_options(tmp_path, table, message):
    with pytest.raises((CalibrationError, ConfigurationError), match=message):
        Bench(tmp_path, four_bar()).calibrator(**table)
