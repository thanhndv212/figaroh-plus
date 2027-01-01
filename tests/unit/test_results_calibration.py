"""The result of a calibration says enough to rebuild the robot (#302)."""

import json

import numpy as np
import pinocchio as pin
import pytest

import test_calibration_compliance_methods as compliance
import test_calibration_multi_point as points
import test_calibration_sessions as sessions
import test_closed_loop_fit as loops
from test_calibration_compliance_methods import NOISE

from figaroh.calibration.base_calibration import (
    BaseCalibration,
    _fit_rmse_metrics,
)
from figaroh.results import (
    InvalidResultError,
    ResultError,
    read_result,
    result_schema,
    write_result,
)

jsonschema = pytest.importorskip("jsonschema")


def _through_file(result, tmp_path):
    path = write_result(result, tmp_path / "result.json")
    with open(path, encoding="utf-8") as f:
        jsonschema.validate(json.load(f), result_schema())
    back = read_result(path, allow_invalid=True)
    assert back == result
    return back


# ── an independent reader: uses only what the file says ─────────


def _pose(frame):
    x, y, z, w = frame.quaternion_xyzw
    return pin.SE3(pin.Quaternion(w, x, y, z).toRotationMatrix(), np.array(frame.xyz))


def _frame(result, role, session, marker=None):
    (found,) = [
        f
        for f in result.frames
        if f.role == role and f.session in (None, session) and f.marker == marker
    ]
    return found


def predict(nominal, result, q, labels=None):
    """Marker poses (markers, 6, postures) in the frame of the measurements."""
    model = nominal.copy()
    shift, twist, gain = np.zeros(model.nv), {}, np.zeros(model.nv)
    for p in result.parameters:
        if p.joint is None:
            continue
        joint = model.getJointId(p.joint)
        assert model.joints[joint].nv == 1
        if p.kind == "joint_offset":
            shift[model.joints[joint].idx_v] += p.estimate
        elif p.kind == "compliance":
            gain[model.joints[joint].idx_v] += p.estimate
        else:
            assert p.kind == "joint_placement"
            axis = "xyz".index(p.name.split("_")[1][-1])
            linear = "translation along" in p.description
            assert p.unit == ("m" if linear else "rad")
            twist.setdefault(joint, np.zeros(6))[axis + 3 * (not linear)] = p.estimate
    for joint, v in twist.items():
        model.jointPlacements[joint] = model.jointPlacements[joint] * pin.SE3(
            pin.exp3(v[3:]), v[:3]
        )
    data, out = model.createData(), []
    markers = sorted({f.marker for f in result.frames if f.role == "tool"})
    roles = {f.role for f in result.frames}
    for i, qi in enumerate(q):
        session = None if labels is None else labels[i]
        qi = pin.integrate(model, qi, shift)
        effort = pin.computeGeneralizedGravity(model, data, qi)
        qi = pin.integrate(model, qi, gain * effort)
        pin.framesForwardKinematics(model, data, qi)

        def at(name):
            return data.oMf[model.getFrameId(name)]

        poses = []
        for k in markers:
            tool = _frame(result, "tool", session, k)
            world_marker = at(tool.parent) * _pose(tool)
            if "camera" in roles:
                camera = _frame(result, "camera", session)
                seen = (at(camera.parent) * _pose(camera)).actInv(world_marker)
                start = result.method.settings["measured_in"]
                pose = at(start).actInv(at(camera.child)) * seen
            else:
                base = _frame(result, "base", session)
                assert base.parent == result.method.settings["measured_in"]
                pose = _pose(base) * at(base.child).actInv(world_marker)
            poses.append(np.r_[pose.translation, pin.rpy.matrixToRpy(pose.rotation)])
        out.append(poses)
    return np.array(out).transpose(1, 2, 0)


def _check(calib, tmp_path, labels=None):
    result = _through_file(calib.estimation_result(), tmp_path)
    assert result.valid
    got = predict(calib.model, result, calib.q_measured, labels)
    seen = got[:, np.array(calib.calib_config["measurability"], bool)]
    expected = calib.get_pose_from_measure(calib.LM_result.x)
    np.testing.assert_allclose(seen.ravel(), expected, rtol=0, atol=1e-9)
    # what the solver holds and what the file says are the same numbers
    names = calib.calib_config["param_name"]
    fitted = [p for p in result.parameters if p.state == "estimated"]
    assert [p.name for p in fitted] == names
    np.testing.assert_array_equal([p.estimate for p in fitted], calib.LM_result.x)
    assert result.covariance.names == tuple(names)
    np.testing.assert_allclose([p.std for p in fitted], calib.std_dev, rtol=1e-12)
    held = {h.name for h in result.redundancy.held}
    assert held == {p.name for p in result.parameters if p.state == "fixed"}
    return result


@pytest.fixture(autouse=True)
def _enough_evaluations(monkeypatch):
    """SciPy < 1.16 counts the calls of the numerical Jacobian, so the default
    limit of 1000 can stop these fits after about 20 iterations."""
    minimise = BaseCalibration._minimise
    monkeypatch.setattr(
        BaseCalibration,
        "_minimise",
        lambda self, x0, method, max_nfev: minimise(self, x0, method, 100 * max_nfev),
    )


# ── every kind of calibration ───────────────────────────────────


@pytest.mark.parametrize("level", ["full_params", "joint_offset"])
@pytest.mark.parametrize("camera", [False, True])
def test_frames_per_session(tiago_model, tmp_path, camera, level):
    labels = sessions._labels(A=20, B=17)
    calib = sessions._blank(tiago_model, None, sessions.BOTH, labels, level)
    if camera:
        calib.calib_config.update(
            base_to_ref_frame="head_2_link", ref_frame="torso_lift_link"
        )
    sessions._measure(calib, sessions._joint_errors(calib), NOISE)
    result = _check(sessions._solve(calib), tmp_path, labels)
    first = "camera" if camera else "base"
    assert [(f.role, f.session) for f in result.frames] == [
        (first, "A"),
        (first, "B"),
        ("tool", "A"),
        ("tool", "B"),
    ]
    assert result.covariance.kind == "least_squares"


def test_several_markers_with_partly_measured_poses(tiago_model, tmp_path):
    calib, _ = points._fit(tiago_model, 2, points._postures(tiago_model))
    result = _check(calib, tmp_path)
    tools = [f for f in result.frames if f.role == "tool"]
    assert [f.marker for f in tools] == [1, 2]
    for f in tools:
        assert f.state == "partly_estimated"
        assert f.held == tuple(f"phiEE{a}_{f.marker}" for a in "xyz")


@pytest.mark.parametrize("method", ["excitation", "map"])
def test_compliance(tiago_model, tmp_path, method):
    calib = compliance._calibrator(
        tiago_model, compliance._est(method), noise=NOISE, torso=1e-6
    )
    result = _check(compliance._solve(calib), tmp_path)
    units = {p.joint: p.unit for p in result.parameters if p.kind == "compliance"}
    assert units["torso_lift_joint"] == "m/N"
    assert units["arm_1_joint"] == "rad/(N·m)"
    assert result.covariance.kind == (
        "posterior" if method == "map" else "least_squares"
    )


def test_known_frames_are_listed_as_fixed(tiago_model, tmp_path):
    calib = sessions._blank(tiago_model, None, sessions.BASE_ONLY, None, "joint_offset")
    cfg = calib.calib_config
    cfg.update(sessions=None, known_baseframe=True, known_tipframe=True, NbSample=20)
    calib.q_measured = points._postures(tiago_model, 20)
    sessions._measure(calib, {}, NOISE)
    result = _check(sessions._solve(calib), tmp_path)
    assert [(f.role, f.state) for f in result.frames] == [
        ("base", "fixed"),
        ("tool", "fixed"),
    ]


@pytest.mark.parametrize(
    "mechanism",
    [loops.four_bar, loops.serial, loops.platform],
    ids=lambda m: m.__name__,
)
def test_closed_loops(tmp_path, mechanism):
    bench = loops.Bench(tmp_path, mechanism())
    d = loops._data(bench)
    noisy = d.poses + d.rng.normal(0, loops.POSE_STD, d.poses.shape)
    calib = bench.calibrator(bench.file(d.readings, noisy))
    loops._solve(calib)
    result = _through_file(calib.estimation_result(), tmp_path)
    fitted = {p.name: p for p in result.parameters if p.state == "estimated"}
    assert list(fitted) == d.names
    assert [p.estimate for p in fitted.values()] == calib.LM_result.x.tolist()
    kinds = {p.kind for p in result.parameters}
    assert {"joint_placement", "loop_frame"} <= kinds
    assert result.method.settings["closed_loops"] is True


# ── invalid runs, unknown parameters ────────────────────────────


@pytest.fixture
def solved(tiago_model):
    return points._fit(tiago_model, 1, points._postures(tiago_model))[0]


def test_rmse_units_follow_the_measured_components(tiago_model):
    calib = sessions._blank(tiago_model, labels=sessions._labels(A=20, B=17))
    sessions._measure(calib, sessions._joint_errors(calib), NOISE)
    solved = sessions._solve(calib)
    quality = {m.name: m for m in solved.estimation_result().quality}
    residuals = solved._compute_logmap_residuals(
        solved.PEE_measured, solved.get_pose_from_measure(solved.LM_result.x)
    ).reshape(6, -1)
    position = np.sqrt(np.mean(np.sum(residuals[:3] ** 2, axis=0)))
    orientation = np.sqrt(np.mean(np.sum(residuals[3:] ** 2, axis=0)))
    for name, unit, value in (
        ("fit.rmse", "m and rad", np.hypot(position, orientation)),
        ("fit.position_rmse", "m", position),
        ("fit.orientation_rmse", "rad", orientation),
    ):
        assert quality[name].unit == unit
        assert quality[name].value == pytest.approx(value, rel=1e-9)

    for measured, unit in (([1, 1, 1, 0, 0, 0], "m"), ([0, 0, 0, 1, 1, 1], "rad")):
        config = {"measurability": measured, "calibration_index": 3}
        assert _fit_rmse_metrics({"rmse": 0.5}, config) == {"rmse": (0.5, unit)}


def test_a_failed_fit_has_no_numbers(solved, tmp_path, monkeypatch):
    fit = next(s for s in solved.stages if s.stage == "fit")
    failed = type(fit)("fit", "failed", "stopped at /home/someone/data.csv", {}, [])
    monkeypatch.setattr(solved, "stages", [failed])
    result = _through_file(solved.estimation_result(), tmp_path)
    assert (result.status, result.status_reason) == ("failed", "stopped at data.csv")
    fitted = [p for p in result.parameters if p.state == "estimated"]
    assert fitted
    assert all(p.estimate is None and p.std is None for p in fitted)
    assert result.covariance is None
    assert all(f.xyz is None for f in result.frames if f.state != "fixed")
    with pytest.raises(InvalidResultError, match="failed"):
        read_result(tmp_path / "result.json")


def test_an_exception_in_a_second_solve_does_not_leave_the_first_values(
    solved, monkeypatch
):
    assert solved.estimation_result().valid
    before = solved.estimation_result().run

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(type(solved), "cost_function", boom)
    with pytest.raises(Exception, match="boom"):
        solved.solve(plotting=False, enable_logging=False)
    result = solved.estimation_result()
    assert result.status == "failed" and "boom" in result.status_reason
    assert result.run.started != before.started
    assert result.run.finished >= result.run.started


def test_before_solve(tiago_model):
    calib = sessions._blank(tiago_model)
    with pytest.raises(ResultError, match="solve"):
        calib.estimation_result()


def test_a_parameter_of_a_subclass_must_be_described(solved, monkeypatch):
    names = solved.calib_config["param_name"]
    monkeypatch.setitem(solved.calib_config, "param_name", ["table_height"] + names[1:])
    with pytest.raises(ResultError, match="table_height.*result_parameters"):
        solved.estimation_result()
    monkeypatch.setattr(
        type(solved),
        "result_parameters",
        lambda self: {"table_height": {"unit": "m", "description": "Height."}},
        raising=False,
    )
    p = solved.estimation_result().parameter("table_height")
    assert (p.unit, p.kind, p.description) == ("m", "custom", "Height.")
    assert BaseCalibration.result_parameters(solved) == {}
