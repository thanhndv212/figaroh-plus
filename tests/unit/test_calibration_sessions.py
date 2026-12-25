"""Base and tool frames per measurement session (#295).

Simulated TIAGo poses from a known truth, with a base and/or tool frame that
moved between the sessions.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_calibration_compliance_methods import (
    FRAME_VALUES,
    NOISE,
    _config,
    _PoseCalib,
    _Robot,
)

from figaroh.calibration import estimation
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    random_joint_configuration,
)
from figaroh.calibration.config import unified_to_legacy_config
from figaroh.calibration.parameter import BASE_TPL, EE_TPL, session_frame_names
from figaroh.calibration.sessions import (
    SessionError,
    parse_sessions,
    set_sample_sessions,
)
from figaroh.tools.export_validation import verify_calibration_export
from figaroh.tools.provenance import collect_run_provenance
from figaroh.tools.urdf_exporter import export_urdf
from figaroh.utils.error_handling import CalibrationError, ConfigurationError

BASE = {
    "A": [0.01, 0.2, -0.3, 0.01, 0.005, -0.003],
    "B": [0.5, -0.4, 0.1, 0.05, -0.1, 0.7],
    "C": [-0.3, 0.6, 0.2, -0.1, 0.2, -1.2],
}
TOOL = {
    "A": FRAME_VALUES[6:],
    "B": [0.02, 0.05, 0.1, -0.02, 0.1, 0.3],
    "C": [0.1, 0.01, 0.0, 0.3, 0.0, -0.1],
}
BASE_ONLY, TOOL_ONLY, BOTH = ["base"], ["tool"], ["base", "tool"]


def _frame_truth(name):
    """True value of a frame parameter; a shared frame is session A's."""
    parts = name.split("_")
    if parts[0] == "base":
        return BASE[parts[2] if len(parts) > 2 else "A"][
            BASE_TPL.index("_".join(parts[:2]))
        ]
    return TOOL[parts[2] if len(parts) > 2 else "A"][EE_TPL.index(parts[0])]


def _labels(**counts):
    """Labels in turn, not in blocks, so that a wrong slice is noticed."""
    labels = np.concatenate([np.full(n, s, object) for s, n in counts.items()])
    return np.random.default_rng(1).permutation(labels)


def _blank(model, est=None, per_session=BASE_ONLY, labels=None, level="full_params"):
    calib = _PoseCalib.__new__(_PoseCalib)
    calib.model, calib.data = model, model.createData()
    calib.calib_config = cfg = _config(
        model, est or {"method": "structural"}, level, non_geom=False
    )
    cfg["sessions"] = parse_sessions({"per_session": per_session})
    calib.del_list_ = []
    if labels is not None:
        set_sample_sessions(cfg, labels)
        cfg["NbSample"] = len(labels)
        rng = np.random.default_rng(0)
        calib.q_measured = np.array(
            [random_joint_configuration(model, rng) for _ in labels]
        )
    return calib


def _measure(calib, joints, noise=None, seed=5):
    """Set the measured poses of the truth ``joints`` and the true frames."""
    names = calib._unknown_frame_names(calib.calib_config)
    truth = {n: _frame_truth(n) for n in names}
    truth.update(joints)
    cfg = dict(calib.calib_config, param_name=list(truth))
    poses = calc_updated_fkm(
        calib.model, calib.data, list(truth.values()), calib.q_measured, cfg
    )
    if noise is not None:
        e = np.random.default_rng(seed).normal(size=(6, len(calib.q_measured)))
        poses = poses + (e * np.asarray(noise)[:, None]).ravel()
    calib.PEE_measured = poses
    return truth


def _joint_errors(calib, seed=2):
    """Errors on every joint parameter, of the default expected size."""
    names = estimation.joint_candidates(calib.model, calib.calib_config)
    sizes = estimation.prior_std(names, calib.model, estimation.DEFAULT_PRIORS)
    return dict(zip(names, np.random.default_rng(seed).normal(0.0, sizes)))


def _solve(calib):
    calib.create_param_list()
    calib.solve(plotting=False, enable_logging=False, report=False)
    return calib


def _fitted(calib):
    return dict(zip(calib.calib_config["param_name"], calib.LM_result.x))


# ── acceptance: known truth ─────────────────────────────────────


@pytest.mark.parametrize("level", ["full_params", "joint_offset"])
@pytest.mark.parametrize("per_session", [BASE_ONLY, TOOL_ONLY, BOTH])
def test_two_sessions_recover_the_truth(tiago_model, per_session, level):
    """Errors on the identifiable joint parameters, so the truth is unique."""
    calib = _blank(tiago_model, None, per_session, _labels(A=10, B=7), level)
    _measure(calib, {})
    calib.create_param_list()
    frames = set(calib._frame_param_names())
    joints = [n for n in calib.calib_config["param_name"] if n not in frames]
    every = _joint_errors(calib)
    truth = _measure(calib, {n: every[n] for n in joints})

    # the same parameters again on the data with these errors
    calib.calib_config["param_name"] = []
    fitted = _fitted(_solve(calib))
    assert set(fitted) == set(truth)
    assert joints
    for name, value in truth.items():
        assert fitted[name] == pytest.approx(value, abs=1e-6), name
    assert calib.evaluation_metrics["rmse"] < 1e-7


@pytest.mark.parametrize("method", ["map", "map_cv", "cv_subset", "excitation"])
def test_estimation_methods_fit_the_sessions(tiago_model, method):
    est = {
        "method": method,
        "noise_std": NOISE,
        "cv_folds": 3,
        "cv_multipliers": [1.0],
        "cv_sizes": [12],
    }
    calib = _blank(tiago_model, est, BASE_ONLY, _labels(A=12, B=6))
    _measure(calib, _joint_errors(calib), NOISE)
    _solve(calib)
    cfg = calib.calib_config
    own = [f"{n}_{s}" for s in cfg["session_labels"] for n in BASE_TPL]
    assert cfg["param_name"][:12] == own
    assert cfg["param_name"][-6:] == [f"{e}_1" for e in EE_TPL]
    # free, without a prior
    assert set(own) <= set(cfg["estimation_report"]["nuisance"])
    if cfg["prior_weights"] is not None:
        assert not np.any(cfg["prior_weights"][:12])
    # 12 joint parameters fit less well; one shared base is off by decimetres
    limit = 3.0 if method == "cv_subset" else 1.0
    assert calib.evaluation_metrics["per_dof_stats"]["overall"]["pos_rmse_mm"] < limit


def test_one_frame_for_both_sessions_fits_worse(tiago_model, record_property):
    rmse = {}
    for per_session in (BASE_ONLY, []):
        calib = _blank(tiago_model, None, BASE_ONLY, _labels(A=8, B=8))
        _measure(calib, _joint_errors(calib), NOISE)
        calib.calib_config["sessions"] = parse_sessions({"per_session": per_session})
        rmse[bool(per_session)] = _solve(calib).evaluation_metrics["rmse"]
    record_property("rmse", str(rmse))
    assert rmse[False] > 100 * rmse[True]


# ── acceptance: default unchanged ───────────────────────────────


@pytest.mark.parametrize(
    "method, level", [("structural", "full_params"), ("map_cv", "joint_offset")]
)
def test_one_session_gives_the_same_numbers(tiago_model, method, level):
    """No sessions, an empty list, and one session: equal to the last bit."""
    est = {
        "method": method,
        "noise_std": NOISE,
        "cv_folds": 3,
        "cv_multipliers": [1.0],
    }
    if method == "structural":
        est = {"method": method}
    x = []
    for sessions in (None, {"per_session": []}, {"per_session": BOTH}):
        calib = _blank(tiago_model, est, [], _labels(A=10), level)
        _measure(calib, _joint_errors(calib), NOISE)
        calib.calib_config["sessions"] = parse_sessions(sessions)
        x.append(_solve(calib).LM_result.x)
        assert ("session_frames" in calib.evaluation_metrics) == (len(x) == 3)
    np.testing.assert_array_equal(x[0], x[1])
    np.testing.assert_array_equal(x[0], x[2])


# ── forward kinematics ──────────────────────────────────────────


@pytest.mark.parametrize("camera", [False, True])
def test_each_posture_uses_the_frames_of_its_session(tiago_model, camera):
    """Same poses as evaluating each session alone; labels with underscores."""
    names = {"1": "A", "1_1": "B"}
    labels = np.array(["1", "1_1", "1_1", "1", "1_1"], dtype=object)
    calib = _blank(tiago_model, None, BOTH, labels)
    cfg = dict(calib.calib_config, NbMarkers=2)
    if camera:
        cfg.update(base_to_ref_frame="head_2_link", ref_frame="torso_lift_link")
    rng = np.random.default_rng(0)
    values = {
        n: v
        for s in names
        for n, v in zip(session_frame_names(cfg, s), rng.normal(size=18))
    }
    q, model = calib.q_measured, calib.model

    def poses(cfg, q, values):
        cfg = dict(cfg, param_name=list(values), NbSample=len(q))
        out = calc_updated_fkm(model, calib.data, list(values.values()), q, cfg)
        return out.reshape(12, -1)

    got = poses(cfg, q, values)
    for s in names:
        alone = {
            n.removesuffix(f"_{s}"): values[n] for n in session_frame_names(cfg, s)
        }
        expected = poses(dict(cfg, sessions=None), q[labels == s], alone)
        np.testing.assert_array_equal(got[:, labels == s], expected)


def test_postures_without_a_known_session_are_refused(tiago_model):
    calib = _blank(tiago_model, None, BASE_ONLY, _labels(A=2, B=2))
    cfg = dict(calib.calib_config, param_name=[])
    with pytest.raises(SessionError, match=r"\['C'\] have no frames"):
        calc_updated_fkm(
            calib.model,
            calib.data,
            [],
            calib.q_measured,
            dict(cfg, sample_session=["A", "B", "C", "A"]),
        )
    with pytest.raises(SessionError, match="each of the 4 postures, got 3"):
        calc_updated_fkm(
            calib.model,
            calib.data,
            [],
            calib.q_measured,
            dict(cfg, sample_session=["A", "B", "A"]),
        )


# ── acceptance: too few postures ────────────────────────────────


@pytest.mark.parametrize("method", ["structural", "map"])
@pytest.mark.parametrize("per_session, n", [(BASE_ONLY, 1), (BOTH, 2)])
def test_too_few_postures_name_the_session(tiago_model, method, per_session, n):
    calib = _blank(tiago_model, {"method": method}, per_session, _labels(A=20, B=n))
    _measure(calib, {})
    with pytest.raises(CalibrationError, match=f"session 'B' .* {n} posture"):
        calib.create_param_list()


def test_equal_postures_name_the_session(tiago_model):
    """Enough values, but one posture repeated: no separate base and tool."""
    labels = _labels(A=20, B=6)
    calib = _blank(tiago_model, None, BOTH, labels)
    calib.q_measured[labels == "B"] = calib.q_measured[labels == "B"][0]
    _measure(calib, {})
    with pytest.raises(SessionError, match="session 'B' .*not determined"):
        calib.create_param_list()


def test_outlier_removal_keeps_enough_of_each_session(tiago_model, caplog):
    labels = _labels(A=20, B=2)
    calib = _blank(tiago_model, None, BASE_ONLY, labels)
    _measure(calib, {})
    poses = calib.PEE_measured.reshape(6, -1)
    poses[0, np.flatnonzero(labels == "B")[0]] += 0.5
    calib.create_param_list()
    calib.solve(
        plotting=False, enable_logging=False, report=False, outlier_threshold=0.05
    )
    assert "session 'B' has too few" in caplog.text
    assert not set(np.flatnonzero(labels == "B")) & set(calib.outlier_indices)


# ── cross-validation ────────────────────────────────────────────


def test_every_training_set_holds_every_session():
    labels = _labels(A=30, B=3, C=5)
    for seed in range(20):
        folds = estimation._folds(38, 5, seed, labels)
        assert sorted(np.concatenate(folds)) == list(range(38))
        assert max(map(len, folds)) - min(map(len, folds)) <= 1
        for test in folds:
            assert set(np.delete(labels, test)) == {"A", "B", "C"}
    # unchanged without sessions
    perm = np.random.default_rng(0).permutation(38)
    for a, b in zip(estimation._folds(38, 5, 0), np.array_split(perm, 5)):
        np.testing.assert_array_equal(a, np.sort(b))


def test_fold_without_enough_of_a_session_is_an_error(tiago_model):
    """Two postures fix the base; a training set with one of them does not."""
    est = {"method": "map_cv", "noise_std": NOISE, "cv_folds": 3}
    calib = _blank(tiago_model, est, BASE_ONLY, _labels(A=20, B=2))
    _measure(calib, {}, NOISE)
    with pytest.raises(CalibrationError, match="session 'B' .*CV fold"):
        calib.create_param_list()


def test_folds_keep_each_label_with_its_posture(tiago_model, monkeypatch):
    est = {
        "method": "map_cv",
        "noise_std": NOISE,
        "cv_folds": 3,
        "cv_multipliers": [1.0],
    }
    labels = _labels(A=9, B=6)
    calib = _blank(tiago_model, est, BASE_ONLY, labels, "joint_offset")
    _measure(calib, {}, NOISE)
    of_posture = {tuple(q): s for q, s in zip(calib.q_measured, labels)}
    sizes, original = set(), estimation._fit

    def spy(calib, *args, **kwargs):
        got = calib.calib_config["sample_session"]
        assert list(got) == [of_posture[tuple(q)] for q in calib.q_measured]
        sizes.add(len(got))
        return original(calib, *args, **kwargs)

    monkeypatch.setattr(estimation, "_fit", spy)
    calib.create_param_list()
    assert sizes == {10}
    assert list(calib.calib_config["sample_session"]) == list(labels)


# ── acceptance: export and reports ──────────────────────────────


def test_export_shares_the_joints_and_lists_the_frames(
    tiago_model, tiago_urdf_path, tmp_path, capsys
):
    calib = _blank(tiago_model, None, BOTH, _labels(A=10, B=7))
    _measure(calib, _joint_errors(calib))
    _solve(calib)
    joints, frames = calib.joint_corrections(), calib.metrology_frames()
    assert not [n for n in joints if n.endswith(("_A", "_B")) or n in frames]
    assert set(joints) == set(calib.calib_config["base_mapping_param_names"])
    assert set(frames) == {
        n for s in "AB" for n in session_frame_names(calib.calib_config, s)
    }

    out = tmp_path / "calibrated.urdf"
    export_urdf(tiago_urdf_path, {**joints, **frames}, output_path=out)
    result = verify_calibration_export(calib, exported_urdf=str(out), n_samples=6)
    assert result.passed

    reported = calib.evaluation_metrics["session_frames"]
    assert list(reported) == calib.calib_config["session_labels"]
    for s, values in reported.items():
        assert {f"{n}_{s}": v for n, v in values.items()} == {
            n: v for n, v in frames.items() if n.endswith(f"_{s}")
        }
    calib.print_quality_report()
    assert "Frames per session" in capsys.readouterr().out
    calib.export_html_report(str(tmp_path / "r.html"))
    text = (tmp_path / "r.html").read_text()
    assert "Frames per session" in text and "<th>B</th>" in text


# ── configuration ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "table, match",
    [
        ([], "must be a mapping"),
        ({}, "per_session must list frames"),
        ({"per_session": "base"}, "per_session must list frames"),
        ({"per_session": ["camera"]}, "per_session must list frames"),
        ({"per_session": ["base", "base"]}, "per_session must list frames"),
        ({"per_session": BASE_ONLY, "frames": 1}, r"unknown keys \['frames'\]"),
        ({"per_session": BASE_ONLY, "validation_frames": [1]}, "must map a session"),
        ({"per_session": [], "validation_frames": {"C": [1]}}, "needs a frame"),
        ({"per_session": BASE_ONLY, "validation_frames": {"C": []}}, "distinct CSV"),
        ({"per_session": BASE_ONLY, "validation_frames": {"C": [-1]}}, "distinct CSV"),
        ({"per_session": BASE_ONLY, "validation_frames": {"C": [1, 1]}}, "distinct"),
        ({"per_session": BASE_ONLY, "validation_frames": {"C": [1.5]}}, "distinct CSV"),
        (
            {"per_session": BASE_ONLY, "validation_frames": {1: [1], "1": [2]}},
            "defined twice",
        ),
    ],
)
def test_invalid_settings_are_an_error(table, match):
    with pytest.raises(ConfigurationError, match=match):
        parse_sessions(table)


@pytest.mark.parametrize(
    "known, per_session",
    [("known_baseframe", BASE_ONLY), ("known_tipframe", TOOL_ONLY)],
)
def test_a_known_frame_cannot_be_per_session(tiago_model, known, per_session):
    calib = _blank(tiago_model, None, per_session, _labels(A=5, B=5))
    calib.calib_config[known] = True
    with pytest.raises(SessionError, match=known):
        calib.create_param_list()


def test_parameters_need_the_data(tiago_model):
    with pytest.raises(CalibrationError, match="load the data before"):
        _blank(tiago_model).create_param_list()


# ── CSV files and validation sessions ───────────────────────────


def _csv(calib, path, labels, column=True):
    """Write postures of ``labels`` measured with the true frames."""
    n = len(labels)
    other = _blank(calib.model, None, BASE_ONLY, np.asarray(labels, dtype=object))
    rng = np.random.default_rng(len(str(path)) + n)
    other.q_measured = np.array(
        [random_joint_configuration(calib.model, rng) for _ in range(n)]
    )
    _measure(other, _joint_errors(other))
    poses = other.PEE_measured.reshape(6, n)
    table = {f"{c}1": poses[i] for i, c in enumerate("x y z phix phiy phiz".split())}
    for j in other.calib_config["actJoint_idx"]:
        joint = calib.model.joints[j]
        table[calib.model.names[j]] = other.q_measured[:, joint.idx_q]
    if column:
        table["session_id"] = labels
    pd.DataFrame(table).to_csv(path, index=False)
    return str(path)


def _from_files(model, tmp_path, train, val=None, frames=None, **kw):
    """A calibrator configured and loaded from files, as a user's is."""
    calib = _PoseCalib.__new__(_PoseCalib)
    calib.model, calib.data = model, model.createData()
    sessions = {"per_session": BASE_ONLY}
    if frames is not None:
        sessions["validation_frames"] = frames
    marker = {"reference_joint": "arm_7_joint", "measurable_dof": [True] * 6}
    unified = {
        "joints": {},
        "kinematics": {"base_frame": "universe", "tool_frame": "wrist_ft_tool_link"},
        "parameters": {"calibration_level": "full_params"},
        "measurements": {"markers": [marker], "sessions": sessions},
        "data": {"source_file": "unused.csv"},
    }
    calib.calib_config = cfg = unified_to_legacy_config(_Robot(model), unified)
    cfg["known_baseframe"] = cfg["known_tipframe"] = False
    calib._data_path = _csv(calib, tmp_path / "train.csv", train, **kw)
    if val is not None:
        cfg["validation_data_file"] = _csv(calib, tmp_path / "val.csv", val)
    calib.del_list_ = []
    return calib


TRAIN = ["A", "B"] * 8


def test_fitted_sessions_are_validated_with_their_frames(tiago_model, tmp_path):
    calib = _from_files(tiago_model, tmp_path, TRAIN, ["B", "A", "B", "B"])
    calib.load_data_set()
    assert list(calib.calib_config["sample_session"]) == TRAIN
    _solve(calib)
    metrics = calib._compute_validation_metrics()
    assert metrics["n_val_samples"] == 4
    assert metrics["pos_rmse_calibrated_mm"] < 1e-3
    assert "validation_session_frames" not in metrics


def test_new_validation_session_is_refused(tiago_model, tmp_path):
    calib = _from_files(tiago_model, tmp_path, TRAIN, ["A", "C", "C", "C"])
    with pytest.raises(SessionError, match=r"\['C'\] are not in the fit"):
        calib.load_data_set()


def test_new_validation_session_is_scored_on_its_other_postures(tiago_model, tmp_path):
    val = ["A", "C", "C", "B", "C", "C", "C"]
    calib = _from_files(tiago_model, tmp_path, TRAIN, val, {"C": [2, 4, 6]})
    calib.load_data_set()
    _solve(calib)
    x = calib.LM_result.x.copy()
    metrics = calib._compute_validation_metrics()
    assert metrics["n_val_samples"] == 4
    assert metrics["pos_rmse_calibrated_mm"] < 1e-3
    assert metrics["orient_rmse_calibrated_deg"] < 1e-4
    fit = metrics["validation_session_frames"]["C"]
    assert fit["postures"] == 3 and set(fit["frames"]) == {f"{n}_C" for n in BASE_TPL}
    # the fit itself is untouched
    np.testing.assert_array_equal(calib.LM_result.x, x)
    assert calib.calib_config["session_labels"] == ["A", "B"]
    assert not [n for n in calib.metrology_frames() if n.endswith("_C")]

    # the postures that estimate the frames are not scored, the others are
    rows = calib._PEE_val.reshape(6, -1)
    rows[0, 4] += 1e-3  # used for the frame: moves the frame
    moved = calib._compute_validation_metrics()
    assert moved["n_val_samples"] == 4
    assert 0.01 < moved["pos_rmse_calibrated_mm"] < 1.0
    rows[0, 4] -= 1e-3
    rows[0, 5] += 0.1  # scored
    assert calib._compute_validation_metrics()["pos_max_calibrated_mm"] == (
        pytest.approx(100, rel=1e-3)
    )


@pytest.mark.parametrize(
    "frames, match",
    [
        ({"C": [1, 3]}, r"C: CSV rows \[3\] .* not postures of session 'C'"),
        ({"C": [1, 99]}, r"CSV rows \[99\]"),
        ({"C": [1, 2, 4]}, "none is left to score"),
        ({"C": [1, 2], "A": [0]}, r"\['A'\] are in the fit"),
        ({"C": [1, 2], "D": [0]}, r"\['D'\] are in the fit or not in"),
    ],
)
def test_wrong_validation_frames_are_an_error(tiago_model, tmp_path, frames, match):
    val = ["A", "C", "C", "B", "C"]
    calib = _from_files(tiago_model, tmp_path, TRAIN, val, frames)
    with pytest.raises(SessionError, match=match):
        calib.load_data_set()


def test_too_few_validation_frame_postures_stop_before_the_fit(tiago_model, tmp_path):
    calib = _from_files(tiago_model, tmp_path, TRAIN, ["C"] * 4, {"C": [1]})
    calib.load_data_set()
    with pytest.raises(SessionError, match="session 'C' .*validation_frames"):
        calib.create_param_list()


def test_labels_are_read_as_written(tiago_model, tmp_path):
    labels = ["01", "1", "NA"] * 4
    calib = _from_files(tiago_model, tmp_path, TRAIN)
    table = pd.read_csv(calib._data_path).iloc[:12].assign(session_id=labels)
    table.to_csv(calib._data_path, index=False)
    calib.load_data_set()
    assert calib.calib_config["session_labels"] == ["01", "1", "NA"]


def test_missing_labels_are_an_error(tiago_model, tmp_path):
    calib = _from_files(tiago_model, tmp_path, TRAIN, column=False)
    with pytest.raises(CalibrationError, match="'session_id' column is missing"):
        calib.load_data_set()
    table = pd.read_csv(calib._data_path)
    labels = ["A"] * 10 + [""] + ["B"] * 5
    table.assign(session_id=labels).to_csv(calib._data_path, index=False)
    with pytest.raises(CalibrationError, match=r"no session_id in CSV rows \[10\]"):
        calib.load_data_set()
    # an excluded row needs no session
    calib.del_list_ = [10]
    calib.load_data_set()
    assert calib.calib_config["NbSample"] == 15


def test_settings_are_in_the_provenance(tiago_model, tmp_path):
    cfg = _from_files(tiago_model, tmp_path, TRAIN, frames={3: [1, 2]}).calib_config
    values = collect_run_provenance(SimpleNamespace(calib_config=cfg), "calibration")
    assert json.loads(json.dumps(values["config"]["values"]["sessions"])) == {
        "per_session": ["base"],
        "validation_frames": {"3": [1, 2]},
    }
    assert _config(tiago_model, {})["sessions"] is None
