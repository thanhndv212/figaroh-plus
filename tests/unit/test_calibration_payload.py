"""Known payloads that differ between calibration postures (#294)."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from test_calibration_compliance_methods import (
    GAIN,
    NOISE,
    TORSO,
    _calibrator,
    _config,
    _est,
    _solve,
)
from test_calibration_validation_data import _Robot, _calibration, _unified, _write_csv

from figaroh.backends.mujoco import MUJOCO_AVAILABLE, MuJoCoBackend
from figaroh.backends.pinocchio import PinocchioBackend
from figaroh.calibration import estimation
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    random_joint_configuration,
)
from figaroh.calibration.config import unified_to_legacy_config
from figaroh.calibration.payload import PayloadError, payload_gravity_torque
from figaroh.tools.provenance import collect_run_provenance
from figaroh.utils.error_handling import CalibrationError, ConfigurationError

TOOL = "wrist_ft_tool_link"
WEIGHT = {"mass": 3.0, "center_of_mass": [0.02, -0.01, 0.08], "frame": TOOL}
TABLE = {"none": {"mass": 0}, "weight": WEIGHT}


def _labels(n, *names):
    """``names`` in turn over the 2n postures of ``_calibrator``."""
    return np.resize(np.array(names, dtype=object), 2 * n)


def _with_body(model, payload):
    """The model with the payload attached as a rigid body."""
    loaded = model.copy()
    frame = model.frames[model.getFrameId(payload["frame"])]
    body = pin.Inertia(
        payload["mass"], np.array(payload["center_of_mass"]), np.zeros((3, 3))
    )
    loaded.appendBodyToJoint(frame.parentJoint, body, frame.placement)
    return loaded


# ── torque ──────────────────────────────────────────────────────


@pytest.mark.parametrize("gravity", [[0, 0, -9.81], [3.0, -5.0, 7.0]])
def test_torque_equals_the_model_with_the_body_added(tiago_model, gravity):
    model = tiago_model.copy()
    model.gravity.linear = np.array(gravity, dtype=float)
    loaded = _with_body(model, WEIGHT)
    data, loaded_data = model.createData(), loaded.createData()
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = random_joint_configuration(model, rng)
        robot = pin.computeGeneralizedGravity(model, data, q).copy()
        got = robot + payload_gravity_torque(model, data, q, WEIGHT)
        expected = pin.computeGeneralizedGravity(loaded, loaded_data, q)
        np.testing.assert_allclose(got, expected, atol=1e-10)


@pytest.mark.parametrize("use_backend", [False, True])
def test_each_posture_gets_its_own_payload(tiago_model, use_backend):
    calib = _calibrator(
        tiago_model, _est("map"), n=4, payloads=TABLE, labels=_labels(4, "none")
    )
    model, names, x = tiago_model.copy(), calib.true_names, calib.true_values
    q = calib.q_measured
    cfg = dict(calib.calib_config, param_name=names)
    cfg["sample_payload"] = ["weight", "none", "weight", "none"]
    data = model.createData()
    backend = PinocchioBackend.from_model(model, data) if use_backend else None
    got = calc_updated_fkm(model, data, x, q, cfg, backend=backend)
    plain = dict(cfg, payloads=None)
    empty = calc_updated_fkm(model, model.createData(), x, q, plain)
    loaded = _with_body(model, WEIGHT)
    full = calc_updated_fkm(loaded, loaded.createData(), x, q, plain)
    got, empty, full = (a.reshape(6, -1) for a in (got, empty, full))
    np.testing.assert_allclose(got[:, ::2], full[:, ::2], atol=1e-12)
    np.testing.assert_array_equal(got[:, 1::2], empty[:, 1::2])
    assert np.abs(full - empty)[:3].max() > 1e-4
    # the model is left as it was
    for a, b in zip(model.jointPlacements, tiago_model.jointPlacements):
        np.testing.assert_array_equal(a.homogeneous, b.homogeneous)


@pytest.mark.skipif(not MUJOCO_AVAILABLE, reason="MuJoCo not installed")
def test_mujoco_backend_is_refused(two_joint_urdf):
    model = pin.buildModelFromUrdf(two_joint_urdf)
    unified = _unified()
    unified["parameters"]["include_non_geometric"] = True
    unified["measurements"]["payloads"] = {"none": {"mass": 0}}
    cfg = unified_to_legacy_config(_Robot(model), unified)
    cfg.update(param_name=[], NbSample=1, sample_payload=["none"])
    with pytest.raises(NotImplementedError, match="Pinocchio backend.*MuJoCo"):
        calc_updated_fkm(
            model,
            model.createData(),
            [],
            np.zeros((1, model.nq)),
            cfg,
            backend=MuJoCoBackend(two_joint_urdf),
        )


# ── estimation ──────────────────────────────────────────────────


def test_two_payloads_recover_the_gains_without_noise(tiago_model):
    """Of every joint whose gravity torque varies, the torso's included.

    The torso's load is constant with one payload only; arm_1 is vertical and
    never carries any.
    """
    # not wider: see test_map_recovers_the_truth_without_noise
    wide = {g: 30 * v for g, v in estimation.DEFAULT_PRIORS.items()}
    est = {
        "method": "map",
        "priors": dict(wide, compliance=30 * GAIN),
        "noise_std": 1e-5,
    }
    calib = _calibrator(
        tiago_model,
        est,
        "joint_offset",
        payloads=TABLE,
        labels=_labels(40, "none", "weight"),
        torso=GAIN,
    )
    _solve(calib)
    names = calib.calib_config["param_name"]
    assert names == calib.true_names
    error = dict(zip(names, np.asarray(calib.LM_result.x) - calib.true_values))

    model, data = calib.model, calib.data
    tau = []
    for q, label in zip(calib.q_measured, calib.calib_config["sample_payload"]):
        tau.append(pin.computeGeneralizedGravity(model, data, q).copy())
        if label == "weight":
            tau[-1] += payload_gravity_torque(model, data, q, WEIGHT)
    spread = np.std(tau, axis=0)
    loaded = []
    for name in estimation.compliance_candidates(calib):
        joint = next(j for j in model.names if name.endswith(j))
        if spread[model.joints[model.getJointId(joint)].idx_v] > 1e-3:
            loaded.append(name)
            assert abs(error[name]) < 1e-4 * GAIN, name
    assert TORSO in loaded and len(loaded) == 7


def test_two_payloads_determine_the_gains_better(tiago_model, record_property):
    """Same postures and noise, one payload or two."""
    wide = dict(estimation.DEFAULT_PRIORS, compliance=100 * GAIN)
    est = {"method": "map", "priors": wide, "noise_std": NOISE}
    std = {}
    for case in (("none",), ("weight",), ("none", "weight")):
        calib = _calibrator(
            tiago_model,
            est,
            noise=NOISE,
            payloads=TABLE,
            labels=_labels(40, *case),
            torso=GAIN,
        )
        _solve(calib)
        std[case] = {
            c["name"]: c["std_dev"] for c in calib.evaluation_metrics["compliance"]
        }
    record_property("std_dev", str(std))
    print(json.dumps({"+".join(k): v for k, v in std.items()}, indent=1))
    one, heavy, two = std.values()
    assert set(two) == set(one) and len(two) == 8
    assert all(two[k] < one[k] for k in two)
    assert two[TORSO] < 0.1 * min(one[TORSO], heavy[TORSO])


@pytest.mark.parametrize("method", ["map_cv", "cv_subset"])
def test_folds_keep_each_label_with_its_posture(tiago_model, method, monkeypatch):
    est = _est(method, cv_folds=3, cv_multipliers=[1.0], cv_sizes=[12])
    # not periodic, so that a shifted slice would be noticed
    labels = np.random.default_rng(3).permutation(_labels(15, "none", "weight"))
    calib = _calibrator(
        tiago_model, est, "joint_offset", 15, NOISE, payloads=TABLE, labels=labels
    )
    of_posture = {tuple(q): lab for q, lab in zip(calib.q_measured, labels)}
    sizes, original = set(), estimation._fit

    def spy(calib, *args, **kwargs):
        got = calib.calib_config["sample_payload"]
        assert list(got) == [of_posture[tuple(q)] for q in calib.q_measured]
        sizes.add(len(got))
        return original(calib, *args, **kwargs)

    monkeypatch.setattr(estimation, "_fit", spy)
    _solve(calib)
    assert 10 in sizes
    assert list(calib.calib_config["sample_payload"]) == list(labels[:15])


def test_unloaded_postures_equal_no_table(tiago_model):
    """A table whose payload is never used changes nothing, to the last bit."""
    est = _est("map")
    a = _solve(_calibrator(tiago_model, est, "joint_offset", 15, NOISE))
    b = _calibrator(
        tiago_model,
        est,
        "joint_offset",
        15,
        NOISE,
        payloads=TABLE,
        labels=_labels(15, "none"),
    )
    _solve(b)
    np.testing.assert_array_equal(a.LM_result.x, b.LM_result.x)


# ── configuration ───────────────────────────────────────────────


def test_table_is_read(tiago_model):
    entry = dict(WEIGHT, mass="3e0", inertia=[1e-3, 0, 0, 1e-3, 0, "1e-3"])
    cfg = _config(tiago_model, {}, payloads={2: entry, "none": {"mass": 0}})
    assert cfg["payloads"]["2"] == WEIGHT
    assert cfg["payloads"]["none"]["mass"] == 0
    assert _config(tiago_model, {})["payloads"] is None
    values = collect_run_provenance(SimpleNamespace(calib_config=cfg), "calibration")
    assert json.loads(json.dumps(values["config"]["values"]["payloads"]))["2"] == WEIGHT


@pytest.mark.parametrize(
    "table, match",
    [
        ([], "must map each payload"),
        ({}, "must map each payload"),
        ({"a": 2.0}, "payloads.a must be a mapping"),
        ({"a": {}}, r"a\.mass must be"),
        ({"a": dict(WEIGHT, mass=-1)}, "must not be negative"),
        ({"a": dict(WEIGHT, mass=float("nan"))}, r"a\.mass must be"),
        ({"a": dict(WEIGHT, mass=True)}, r"a\.mass must be"),
        ({"a": {"mass": 1.0, "frame": TOOL}}, "needs center_of_mass and frame"),
        ({"a": dict(WEIGHT, center_of_mass=[0, 0])}, r"center_of_mass must be 3"),
        ({"a": dict(WEIGHT, com=[0, 0, 0])}, r"unknown keys \['com'\]"),
        ({"a": dict(WEIGHT, frame="nowhere")}, "'nowhere' does not exist"),
        ({"a": dict(WEIGHT, frame="universe")}, "not carried by any active joint"),
        ({"a": dict(WEIGHT, inertia=[1, 1, 1])}, "inertia must be 6"),
        ({1: WEIGHT, "1": WEIGHT}, "defined twice"),
    ],
)
def test_invalid_table_is_an_error(tiago_model, table, match):
    with pytest.raises(ConfigurationError, match=match):
        _config(tiago_model, {}, payloads=table)


def test_table_without_compliance_warns(tiago_model, caplog):
    _config(tiago_model, {}, non_geom=False, payloads=TABLE)
    assert "no effect without parameters.include_non_geometric" in caplog.text


# ── labels in the CSV files ─────────────────────────────────────


def _loaded(tmp_path, urdf, train, val=None, payloads=True, del_list=()):
    """Load CSV files whose ``payload`` column is given (``None``: no column)."""
    model = pin.buildModelFromUrdf(urdf)
    files = {}
    for seed, (name, labels) in enumerate([("train", train), ("val", val)]):
        n = 5 if labels is None else len(labels)
        files[name] = _write_csv(tmp_path / f"{name}.csv", n, seed)
        if labels is not None:
            pd.read_csv(files[name]).assign(payload=labels).to_csv(
                files[name], index=False
            )
    unified = _unified(files["val"] if val is not None else "")
    unified["parameters"]["include_non_geometric"] = True
    if payloads:
        weight = {"mass": 1.0, "center_of_mass": [0.1, 0, 0], "frame": "link2"}
        unified["measurements"]["payloads"] = {"none": {"mass": 0}, "01": weight}
    cfg = unified_to_legacy_config(_Robot(model), unified)
    calib = _calibration(model, cfg, files["train"])
    calib.del_list_ = list(del_list)
    calib.load_data_set()
    return calib


def test_labels_follow_the_valid_rows(tmp_path, two_joint_urdf):
    # a wrong label in an excluded row does not matter
    calib = _loaded(
        tmp_path, two_joint_urdf, ["none", "?", "01"], ["01", "none"], del_list=[1]
    )
    assert list(calib.calib_config["sample_payload"]) == ["none", "01"]
    assert list(calib._payload_val) == ["01", "none"]


def test_labels_are_read_as_written(tmp_path, two_joint_urdf):
    labels = ["NA", "01", "None", "", "null", "1.0"]
    calib = _loaded(tmp_path, two_joint_urdf, labels, payloads=False)
    assert list(calib.observations.payload) == labels


def test_validation_uses_its_own_payloads(tmp_path, two_joint_urdf):
    calib = _loaded(tmp_path, two_joint_urdf, ["none"] * 4, ["01", "none", "01"])
    cfg = calib.calib_config
    # the marker must be off both axes for a deflection to move it
    gains = estimation.compliance_candidates(calib)
    cfg["param_name"] = gains + ["pEEx_1", "pEEz_1"]
    calib.LM_result = SimpleNamespace(x=np.r_[np.full(len(gains), 1e-3), 0.1, 0.1])
    got = calib._compute_validation_metrics()["residuals_calibrated"]
    calib._payload_val = np.array(["none"] * 3, dtype=object)
    unloaded = calib._compute_validation_metrics()["residuals_calibrated"]
    changed = np.abs(got - unloaded).reshape(3, 3).max(axis=0) > 1e-9
    assert not changed[1]
    assert changed[[0, 2]].all()


@pytest.mark.parametrize("bad", ["", "None", "1", "none "])
def test_unknown_label_names_the_csv_row(tmp_path, two_joint_urdf, bad):
    with pytest.raises(CalibrationError, match=rf"train\.csv.*CSV row 2: '{bad}'"):
        _loaded(tmp_path, two_joint_urdf, ["none", "01", bad])


def test_unknown_label_in_the_validation_file_is_an_error(tmp_path, two_joint_urdf):
    with pytest.raises(PayloadError, match=r"val\.csv.*CSV row 1: 'x'"):
        _loaded(tmp_path, two_joint_urdf, ["none"], ["01", "x"])


def test_table_needs_the_column(tmp_path, two_joint_urdf):
    with pytest.raises(CalibrationError, match="no 'payload' column"):
        _loaded(tmp_path, two_joint_urdf, None)


def test_column_without_a_table_is_ignored_with_a_warning(
    tmp_path, two_joint_urdf, caplog
):
    calib = _loaded(tmp_path, two_joint_urdf, ["a", "b"], payloads=False)
    assert calib.calib_config["sample_payload"] is None
    assert "the payloads are ignored" in caplog.text


def test_label_count_must_match_the_postures(tiago_model):
    calib = _calibrator(tiago_model, _est("map"), n=4)
    cfg = calib.calib_config
    cfg.update(payloads=TABLE, sample_payload=["none"] * 3)
    with pytest.raises(PayloadError, match="each of the 4 postures, got 3"):
        calib.get_pose_from_measure(np.zeros(len(cfg["param_name"])))
