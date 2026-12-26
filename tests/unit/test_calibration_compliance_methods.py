"""Joint compliance with every estimation method (#293).

Simulated TIAGo poses (position and orientation) from a known truth: joint
placement errors plus one compliance gain per joint.
"""

import numpy as np
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.calibration import estimation
from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    random_joint_configuration,
)
from figaroh.calibration.config import unified_to_legacy_config
from figaroh.calibration.parameter import BASE_TPL, EE_TPL
from figaroh.utils.error_handling import CalibrationError

TIP = [f"{e}_1" for e in EE_TPL]
FRAME_VALUES = [0.01, 0.2, -0.3, 0.01, 0.005, -0.003, 0.06, -0.003, 0.07, 0.01, 0, 0]
GAIN = 1e-4  # rad/(N m): about 2 mrad at the shoulder
TORSO = "k_PZ_torso_lift_joint"  # carries a constant load
NOISE = [3e-4] * 3 + [1e-3] * 3  # m, rad
METHODS = ("excitation", "map", "map_cv", "cv_subset")


class _Robot:
    def __init__(self, model):
        self.model, self.data = model, model.createData()
        self.q0 = pin.neutral(model)


class _PoseCalib(BaseCalibration):
    """Position residual in metres, orientation as the angle-axis error."""

    def cost_function(self, var):
        got = self.get_pose_from_measure(var).reshape(6, -1)
        meas = np.asarray(self.PEE_measured).reshape(6, -1)
        res = got - meas
        for i in range(got.shape[1]):
            R = pin.rpy.rpyToMatrix(meas[3:, i]).T @ pin.rpy.rpyToMatrix(got[3:, i])
            res[3:, i] = pin.log3(R)
        return res.ravel()


def _config(model, est, level="full_params", non_geom=True, payloads=None):
    cfg = unified_to_legacy_config(
        _Robot(model),
        {
            "joints": {},
            "kinematics": {
                "base_frame": "universe",
                "tool_frame": "wrist_ft_tool_link",
            },
            "parameters": {
                "calibration_level": level,
                "include_non_geometric": non_geom,
                "estimation": est,
            },
            "measurements": {
                "payloads": payloads,
                "markers": [
                    {"reference_joint": "arm_7_joint", "measurable_dof": [True] * 6}
                ],
            },
            "data": {"source_file": "unused.csv"},
        },
    )
    cfg["known_baseframe"] = cfg["known_tipframe"] = False
    return cfg


def _poses(calib, values, names, q):
    cfg = dict(calib.calib_config, param_name=list(names), NbSample=len(q))
    return calc_updated_fkm(calib.model, calib.data, np.asarray(values), q, cfg)


def _calibrator(
    model,
    est,
    level="full_params",
    n=40,
    noise=None,
    seed=0,
    non_geom=True,
    payloads=None,
    labels=None,  # one per posture, fitted then held out (#294)
    torso=0.0,
):
    calib = _PoseCalib.__new__(_PoseCalib)
    calib.model, calib.data = model, model.createData()
    calib.calib_config = cfg = _config(model, est, level, non_geom, payloads)
    cfg["sample_payload"] = labels
    calib.del_list_ = []
    rng = np.random.default_rng(seed)
    joints = estimation.joint_candidates(model, cfg)
    gains = estimation.compliance_candidates(calib)
    sizes = estimation.prior_std(joints, model, estimation.DEFAULT_PRIORS)
    k = GAIN * (1.0 + 0.5 * rng.normal(size=len(gains)))
    if TORSO in gains:
        k[gains.index(TORSO)] = torso
    calib.true_names = list(BASE_TPL) + joints + gains + TIP
    calib.true_values = np.r_[
        FRAME_VALUES[:6], rng.normal(0.0, sizes), k, FRAME_VALUES[6:]
    ]
    q = np.array([random_joint_configuration(model, rng) for _ in range(2 * n)])
    clean = _poses(calib, calib.true_values, calib.true_names, q).reshape(6, -1)
    calib.q_measured, calib.q_held = q[:n], q[n:]
    calib.held_true = clean[:, n:]
    measured = clean[:, :n].copy()
    if noise is not None:
        e = rng.normal(size=measured.shape) * np.asarray(noise)[:, None]
        measured[:3] += e[:3]
        for i in range(n):
            R = pin.rpy.rpyToMatrix(measured[3:, i]) @ pin.exp3(e[3:, i])
            measured[3:, i] = pin.rpy.matrixToRpy(R)
    calib.PEE_measured = measured.ravel()
    cfg["NbSample"] = n
    if labels is not None:
        cfg["sample_payload"], calib.held_payload = labels[:n], labels[n:]
    return calib


def _solve(calib):
    calib.create_param_list()
    calib.solve(plotting=False, enable_logging=False)
    return calib


def _held_out(calib):
    """RMS position (m) and attitude (rad) error against the noise-free truth."""
    names = calib.calib_config["param_name"]
    got = _poses(calib, calib.LM_result.x, names, calib.q_held).reshape(6, -1)
    pos = np.linalg.norm(got[:3] - calib.held_true[:3], axis=0)
    ang = [
        np.linalg.norm(pin.log3(pin.rpy.rpyToMatrix(a).T @ pin.rpy.rpyToMatrix(b)))
        for a, b in zip(calib.held_true[3:].T, got[3:].T)
    ]
    return np.sqrt(np.mean(pos**2)), np.sqrt(np.mean(np.square(ang)))


def _est(method, **kw):
    return dict(
        {"method": method, "priors": {"compliance": GAIN}, "noise_std": NOISE}, **kw
    )


# ── settings ────────────────────────────────────────────────────


@pytest.mark.parametrize("method", METHODS)
def test_missing_compliance_prior_is_an_error(tiago_model, method):
    calib = _calibrator(tiago_model, {"method": method}, n=10)
    with pytest.raises(CalibrationError, match=r"priors\.compliance.*rad/\(N m\)"):
        calib.create_param_list()


@pytest.mark.parametrize("value", [0, -1e-5, None, True, "soft", float("nan")])
def test_invalid_prior_is_an_error(value):
    with pytest.raises(estimation.EstimationError, match="priors.compliance"):
        estimation.settings({"estimation": {"priors": {"compliance": value}}})


def test_yaml_number_without_a_dot_is_accepted():
    # PyYAML reads ``1e-5`` as a string
    s = estimation.settings({"estimation": {"priors": {"compliance": "1e-5"}}})
    assert s["priors"]["compliance"] == 1e-5
    assert "compliance" not in estimation.settings({})["priors"]


def test_prior_group_of_gains_and_unknown_names(tiago_model):
    assert estimation.prior_group("k_RZ_arm_1_joint", tiago_model) == "compliance"
    # the gain of a joint whose name looks like a frame parameter
    assert estimation.prior_group("k_RZ_KNEE", tiago_model) == "compliance"
    with pytest.raises(estimation.EstimationError, match="table_z"):
        estimation.prior_group("table_z", tiago_model)


# ── methods ─────────────────────────────────────────────────────


@pytest.mark.parametrize("level", ["full_params", "joint_offset"])
@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs_with_compliance(tiago_model, method, level):
    est = _est(method, cv_folds=3, cv_multipliers=[0.3, 1.0, 3.0], cv_sizes=[5, 12])
    calib = _solve(_calibrator(tiago_model, est, level, n=20, noise=NOISE))
    cfg = calib.calib_config
    gains = estimation.compliance_candidates(calib)
    assert len(gains) == 8
    report = cfg["estimation_report"]
    assert set(gains) <= set(report["candidates"])
    assert cfg["param_name"][:6] == list(BASE_TPL)
    assert cfg["param_name"][-6:] == TIP
    if method.startswith("map"):
        assert set(gains) <= set(cfg["param_name"])
    else:
        # gains are candidates for removal: the torso's constant load is
        # the same as an offset
        assert TORSO not in cfg["param_name"]


def test_map_recovers_the_truth_without_noise(tiago_model):
    # 30 times the usual priors. With 100 times, directions the data hardly
    # determine are almost flat: rounding alone then decides whether the solver
    # converges in 15 evaluations, creeps for 300 or stops early (seen in CI).
    wide = {g: 30 * v for g, v in estimation.DEFAULT_PRIORS.items()}
    est = {
        "method": "map",
        "priors": dict(wide, compliance=30 * GAIN),
        "noise_std": 1e-5,
    }
    calib = _solve(_calibrator(tiago_model, est))
    names = calib.calib_config["param_name"]
    assert names == calib.true_names
    # identifiable combinations: poses the fit has not seen
    pos, ang = _held_out(calib)
    assert pos < 1e-7 and ang < 1e-7
    # every gain but the torso's (constant load: the same as an offset)
    error = dict(zip(names, np.asarray(calib.LM_result.x) - calib.true_values))
    for name in estimation.compliance_candidates(calib):
        if name != TORSO:
            assert abs(error[name]) < 1e-2 * GAIN, name


def test_map_cv_predicts_better_than_structural(tiago_model, record_property):
    est = _est("map_cv", cv_folds=3, cv_multipliers=[0.3, 1.0, 3.0])
    a = _solve(_calibrator(tiago_model, est, n=30, noise=NOISE))
    b = _solve(_calibrator(tiago_model, {"method": "structural"}, n=30, noise=NOISE))
    errors = {"map_cv": _held_out(a), "structural": _held_out(b)}
    record_property("held_out_m_rad", errors)
    print({k: [float(v) for v in e] for k, e in errors.items()})
    assert errors["map_cv"][0] < errors["structural"][0]
    assert errors["map_cv"][1] < errors["structural"][1]


def test_map_without_the_gains_predicts_worse(tiago_model):
    """The gains matter on this truth: the same fit without them is worse."""
    calib = _calibrator(tiago_model, _est("map"), noise=NOISE)
    rigid = _calibrator(tiago_model, _est("map"), noise=NOISE)
    rigid.calib_config["non_geom"] = False
    assert _held_out(_solve(calib))[0] < 0.7 * _held_out(_solve(rigid))[0]


def test_joint_without_gravity_torque_has_no_gain(tiago_model):
    """A zero column is not mistaken for an independent one."""
    model = tiago_model.copy()
    model.gravity.linear = np.zeros(3)
    calib = _calibrator(model, _est("excitation", excitation_k=1e30), n=20)
    calib.create_param_list()
    gains = estimation.compliance_candidates(calib)
    assert set(gains) <= set(calib.calib_config["estimation_report"]["dependent"])


# ── report ──────────────────────────────────────────────────────


@pytest.mark.parametrize("level", ["full_params", "joint_offset"])
def test_report_gives_gain_offset_correlation(tiago_model, level, capsys, tmp_path):
    calib = _solve(_calibrator(tiago_model, _est("map"), level, noise=NOISE))
    entries = {c["name"]: c for c in calib.evaluation_metrics["compliance"]}
    assert set(entries) == set(estimation.compliance_candidates(calib))
    names = calib.calib_config["param_name"]
    C = calib._C_param
    offset = {
        "full_params": "d_phiz_arm_2_joint",
        "joint_offset": "offsetRZ_arm_2_joint",
    }
    c = entries["k_RZ_arm_2_joint"]
    assert c["offset"] == offset[level]
    i, j = names.index(c["name"]), names.index(c["offset"])
    assert c["correlation"] == pytest.approx(C[i, j] / np.sqrt(C[i, i] * C[j, j]))
    assert c["prior"] == pytest.approx(GAIN)
    assert c["std_dev"] < GAIN
    assert entries[TORSO]["offset"] is not None
    calib.print_quality_report()
    assert "Compliance gains" in capsys.readouterr().out
    html = calib.export_html_report(str(tmp_path / "r.html"))
    text = (tmp_path / "r.html").read_text() if html else ""
    assert "Joint compliance" in text and "k_RZ_arm_2_joint" in text


def test_nothing_is_reported_without_compliance(tiago_model):
    est = {"method": "map", "noise_std": NOISE}
    calib = _solve(_calibrator(tiago_model, est, non_geom=False, noise=NOISE))
    assert "compliance" not in calib.evaluation_metrics
    assert "compliance" not in calib.calib_config["estimation_report"]["priors"]


def test_export_refuses_fitted_gains_only(tiago_model):
    calib = _solve(_calibrator(tiago_model, _est("map"), "joint_offset", noise=NOISE))
    with pytest.raises(CalibrationError, match="k_"):
        calib.joint_corrections()
    kept = calib.joint_corrections(drop_unsupported=True)
    assert kept and all(n.startswith("offset") for n in kept)
