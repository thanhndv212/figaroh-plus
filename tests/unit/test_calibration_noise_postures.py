"""Measurement noise given for each posture (#297).

``estimation.noise_std: per_posture`` reads one standard deviation per posture
and measured component from the data (CSV columns ``std_x1``, ...). It weights
the fit of every method, the priors and the reported uncertainty.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.calibration import estimation
from figaroh.calibration.calibration_tools import calc_updated_fkm
from figaroh.calibration.sessions import parse_sessions, set_sample_sessions
from figaroh.data.observations import PoseObservations
from figaroh.tools._report_common import noise_ratio_text
from figaroh.utils.error_handling import CalibrationError

from test_calibration_compliance_methods import GAIN, NOISE
from test_calibration_compliance_methods import _calibrator as _pose_calibrator
from test_calibration_estimation import _Calib, _calibrator
from test_calibration_noise_components import SIGMA, _anisotropic, _rotations
from test_calibration_payload import TABLE
from test_calibration_sessions import _frame_truth, _labels

PER_POSTURE = estimation.PER_POSTURE
CSV_COLUMNS = ["std_x1", "std_y1", "std_z1"]


def _unequal(n, sigma=2e-4, factor=5.0):
    """(n, 3): every other posture has ``factor`` times the noise."""
    return np.outer(np.where(np.arange(n) % 2, factor, 1.0), np.full(3, sigma))


def _solve(calib):
    calib.create_param_list()
    calib.solve(plotting=False, enable_logging=False, report=False)
    return calib


def _with_noise(model, est, std, stated=None, seed=0, level="joint_offset", cls=None):
    """TIAGo calibrator with noise ``std`` (n, 3) and the ``stated`` one."""
    n = len(std)
    calib = _calibrator(model, level, est, n=n, noise=0.0, seed=seed, cls=cls)
    e = np.random.default_rng(seed + 100).normal(size=(n, 3)) * std
    calib.PEE_measured = calib.PEE_measured + e.T.ravel()  # DOF-major
    calib.sample_noise_std = std if stated is None else stated
    return calib


# ── acceptance: repeated draws with a known truth ───────────────


def _draws(model, method, noise, std, n_draws):
    """Errors and reported standard deviations, (draws, parameters)."""
    n = len(std)
    calib = _calibrator(
        model, "joint_offset", {"method": method, "noise_std": noise}, n=n, noise=0.0
    )
    calib.sample_noise_std = std
    calib.create_param_list()
    cfg = calib.calib_config
    names = list(cfg["param_name"])
    joints = estimation.joint_candidates(model, cfg)
    sizes = estimation.prior_std(joints, model, estimation.DEFAULT_PRIORS)
    rng = np.random.default_rng(7)
    errors, reported = [], []
    for _ in range(n_draws):
        truth = dict(calib.truth)
        # a prior-based fit is calibrated over truths drawn from its prior
        drawn = rng.normal(0.0, sizes)
        truth.update(zip(joints, drawn if method == "map" else 0.0 * drawn))
        if method == "structural":  # only what the fit can tell apart
            truth.update({j: d for j, d in zip(joints, drawn) if j in names})
        true_cfg = dict(cfg, param_name=list(truth))
        pee = calc_updated_fkm(
            model, calib.data, list(truth.values()), calib.q_measured, true_cfg
        )
        calib.PEE_measured = pee + (rng.normal(size=(n, 3)) * std).T.ravel()
        true = np.array([truth[k] for k in names])
        # from the truth, and without the evaluation: only to save time
        result, _ = calib.solve_optimisation(var_init=true)
        calib.calc_stddev(result)
        errors.append(result.x - true)
        reported.append(calib.std_dev)
    return np.array(errors), np.array(reported, dtype=float)


@pytest.mark.parametrize("method", ["structural", "map"])
def test_repeated_draws(tiago_model, method, record_property):
    """Smaller spread than one noise value, and a true reported uncertainty."""
    std = _unequal(16)
    one = float(np.sqrt(np.mean(std**2)))
    n_draws = 40
    weighted, reported = _draws(tiago_model, method, PER_POSTURE, std, n_draws)
    single, _ = _draws(tiago_model, method, one, std, n_draws)
    spread = np.std(weighted, axis=0) / np.std(single, axis=0)
    normalised = float(np.std(weighted / reported))
    record_property("spread_ratio", str(spread.round(2).tolist()))
    record_property("normalised_std", normalised)
    assert np.median(spread) < 0.75
    # with a prior, equal where the prior decides and not the data; the margin
    # is for the 40 draws (all below 1.0 with 200)
    assert np.all(spread < (0.8 if method == "structural" else 1.1))
    assert 0.9 < normalised < 1.1


# ── acceptance: equal postures, and the setting absent ──────────


@pytest.mark.parametrize("method", ["map", "map_cv", "excitation", "cv_subset"])
def test_equal_postures_give_the_component_result(tiago_model, method):
    est = {"method": method, "cv_folds": 3, "cv_multipliers": [1.0], "cv_sizes": [4]}
    n = 24
    a = _anisotropic(tiago_model, dict(est, noise_std=SIGMA), n=n)
    b = _anisotropic(tiago_model, dict(est, noise_std=PER_POSTURE), n=n)
    b.sample_noise_std = np.tile(SIGMA, (n, 1))
    _solve(a), _solve(b)
    np.testing.assert_array_equal(a.LM_result.x, b.LM_result.x)
    np.testing.assert_array_equal(a.std_dev, b.std_dev)
    assert a.evaluation_metrics["noise_ratio"] == b.evaluation_metrics["noise_ratio"]
    assert b.calib_config["estimation_report"]["noise_std"] == SIGMA


def test_structural_reads_only_the_noise_per_posture(tiago_model):
    fits = {}
    for noise in (None, SIGMA, PER_POSTURE):
        est = {"method": "structural", "noise_std": noise}
        calib = _with_noise(tiago_model, est, _unequal(24))
        fits[str(noise)] = _solve(calib)
    none, listed, posture = fits.values()
    np.testing.assert_array_equal(none.LM_result.x, listed.LM_result.x)
    for calib in (none, listed):
        assert "noise_ratio" not in calib.evaluation_metrics
        assert not set(estimation._NOISE_KEYS) & set(calib.calib_config)
    assert not np.array_equal(none.LM_result.x, posture.LM_result.x)
    # the setting removed: nothing of the weighting is left
    posture.calib_config["estimation"]["noise_std"] = None
    posture.solve(plotting=False, enable_logging=False, report=False)
    np.testing.assert_array_equal(none.LM_result.x, posture.LM_result.x)


# ── the weighted problem is the hand-built one ──────────────────


class _ByHand(_Calib):
    def cost_function(self, var):
        std = self.by_hand
        return super().cost_function(var) * (std.min() / std).T.ravel()


@pytest.mark.parametrize("method", ["structural", "map", "excitation"])
def test_the_fit_is_the_weighted_problem(tiago_model, method):
    std = _unequal(24) * np.random.default_rng(3).uniform(0.5, 2.0, (24, 3))
    a = _with_noise(tiago_model, {"method": method, "noise_std": PER_POSTURE}, std)
    b = _with_noise(
        tiago_model, {"method": method, "noise_std": std.min()}, std, cls=_ByHand
    )
    b.by_hand = std
    _solve(a), _solve(b)
    assert a.calib_config["param_name"] == b.calib_config["param_name"]
    np.testing.assert_allclose(a.LM_result.x, b.LM_result.x, atol=1e-8)
    np.testing.assert_allclose(a.std_dev, b.std_dev, rtol=1e-4)
    if method != "structural":
        report = a.calib_config["estimation_report"]
        assert report["noise_std"] == PER_POSTURE
        assert report["noise_source"] == "given per posture"
        assert report["noise_std_min"] == std.min(axis=0).tolist()
        assert report["noise_std_max"] == std.max(axis=0).tolist()


def test_sensor_frame_noise_per_posture():
    n = 6
    std = np.random.default_rng(0).uniform(1e-4, 1e-3, (n, 3))
    R = _rotations(n)
    calib = SimpleNamespace(
        calib_config={
            "NbSample": n,
            "measurement_noise_std": PER_POSTURE,
            "measurement_noise_ref": std.min(),
        },
        PEE_measured=np.zeros(3 * n),
        noise_rotation=R,
        sample_noise_std=std,
    )
    r = np.random.default_rng(4).normal(size=3 * n)
    w = estimation.whiten(calib, r).reshape(3, n).T
    for i, ri in enumerate(r.reshape(3, n).T):
        cov = R[i] @ np.diag(std[i] ** 2) @ R[i].T
        expected = std.min() ** 2 * ri @ np.linalg.solve(cov, ri)
        assert w[i] @ w[i] == pytest.approx(expected, rel=1e-12)


def test_folds_use_the_noise_of_their_postures(tiago_model):
    std = _unequal(20) * np.arange(1, 21)[:, None]
    est = {"method": "map", "noise_std": PER_POSTURE}
    calib = _with_noise(tiago_model, est, std)
    calib.create_param_list()
    x = np.zeros(len(calib.calib_config["param_name"]))
    rows = calib._objective(x)[:60].reshape(3, 20)
    idx = np.array([1, 4, 17])
    with estimation._samples(calib, idx):
        np.testing.assert_array_equal(calib.sample_noise_std, std[idx])
        np.testing.assert_allclose(
            calib._objective(x)[:9].reshape(3, 3), rows[:, idx], rtol=1e-12
        )
    assert calib.sample_noise_std is std


@pytest.mark.parametrize("stated", [None, np.ones((19, 3)), -np.ones((20, 3))])
def test_noise_set_on_the_calibrator_is_checked(tiago_model, stated):
    est = {"method": "structural", "noise_std": PER_POSTURE}
    calib = _with_noise(tiago_model, est, _unequal(20))
    calib.sample_noise_std = stated
    calib.create_param_list()
    with pytest.raises(CalibrationError, match="sample_noise_std"):
        calib.solve(plotting=False, enable_logging=False, report=False)


def test_wrong_sample_is_still_excluded(tiago_model):
    """Exclusion compares millimetres, so a noisy posture is not protected."""
    est = {"method": "structural", "noise_std": PER_POSTURE}
    calib = _with_noise(tiago_model, est, _unequal(24))
    pee = calib.PEE_measured.copy()
    pee[5] += 0.2
    calib.PEE_measured = pee
    calib.create_param_list()
    calib.solve(
        plotting=False, enable_logging=False, report=False, outlier_threshold=0.05
    )
    assert list(calib.evaluation_metrics["excluded_samples"]) == [5]
    assert calib.evaluation_metrics["noise_ratio"]["overall"] < 1.5


# ── observed against stated noise ───────────────────────────────


@pytest.mark.parametrize("method", ["structural", "map"])
@pytest.mark.parametrize("optimistic", [1.0, 4.0])
def test_ratio_shows_optimistic_noise(tiago_model, method, optimistic):
    std = _unequal(60)
    est = {"method": method, "noise_std": PER_POSTURE}
    calib = _solve(_with_noise(tiago_model, est, std, std / optimistic))
    noise = calib.evaluation_metrics["noise_ratio"]
    assert noise["overall"] == pytest.approx(optimistic, rel=0.15)
    np.testing.assert_allclose(noise["per_component"], optimistic, rtol=0.3)
    text = noise_ratio_text(calib.evaluation_metrics)
    assert ("far from 1" in text) == (optimistic > 2)


def test_free_fit_ratio_counts_the_parameters(tiago_model):
    std = _unequal(20)
    est = {"method": "structural", "noise_std": PER_POSTURE}
    calib = _solve(_with_noise(tiago_model, est, std))
    chi2 = np.sum((calib.LM_result.fun / std.min()) ** 2)
    dof = 60 - len(calib.LM_result.x)
    ratio = calib.evaluation_metrics["noise_ratio"]["overall"]
    assert ratio == pytest.approx(np.sqrt(chi2 / dof), rel=1e-9)


def test_ratio_is_reported(tiago_model, capsys, tmp_path):
    est = {"method": "structural", "noise_std": PER_POSTURE}
    calib = _solve(_with_noise(tiago_model, est, _unequal(20)))
    calib.print_quality_report()
    text = noise_ratio_text(calib.evaluation_metrics)
    assert text.startswith("observed / stated = ")
    assert all(f"{c} " in text for c in "XYZ") or all(f"{c} " in text for c in "xyz")
    assert text in capsys.readouterr().out
    from figaroh.tools.report import _summary_section

    assert "observed / stated" in _summary_section(calib.evaluation_metrics, 20)
    assert noise_ratio_text({}) == ""
    del calib.evaluation_metrics["noise_ratio"]
    assert "observed / stated" not in _summary_section(calib.evaluation_metrics, 20)


# ── CSV ─────────────────────────────────────────────────────────


def _csv(tmp_path, calib, std, edit=None):
    """Write the calibrator's data; ``edit(df)`` changes it before writing."""
    n = calib.calib_config["NbSample"]
    df = pd.DataFrame(calib.PEE_measured.reshape(3, n).T, columns=["x1", "y1", "z1"])
    model, cfg = calib.model, calib.calib_config
    for j in cfg["actJoint_idx"]:
        df[model.names[j]] = calib.q_measured[:, model.joints[j].idx_q]
    if std is not None:
        df[CSV_COLUMNS] = std
    if edit:
        df = df.astype(object)
        edit(df)
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    calib._data_path = str(path)
    calib.sample_noise_std = None
    return calib


def _loaded(tmp_path, model, noise=PER_POSTURE, std="unequal", edit=None, drop=()):
    given = _unequal(20)
    est = {"method": "structural", "noise_std": noise}
    calib = _with_noise(model, est, given)
    _csv(tmp_path, calib, given if isinstance(std, str) else std, edit)
    calib.del_list_ = list(drop)
    calib.load_data_set()
    return calib


def test_columns_are_read_and_used(tmp_path, tiago_model):
    calib = _loaded(tmp_path, tiago_model)
    np.testing.assert_allclose(calib.sample_noise_std, _unequal(20))
    assert _solve(calib).evaluation_metrics["noise_ratio"]["overall"] < 1.5


@pytest.mark.parametrize("value", [None, 0, -1e-3, "bad"])
def test_bad_value_names_the_row(tmp_path, tiago_model, value):
    def edit(df):
        df.loc[7, "std_y1"] = value

    with pytest.raises(CalibrationError, match=r"row 7: std_y1"):
        _loaded(tmp_path, tiago_model, edit=edit)
    # a row left out of the fit needs no value; the others keep their own
    calib = _loaded(tmp_path, tiago_model, edit=edit, drop=[7])
    np.testing.assert_allclose(
        calib.sample_noise_std, np.delete(_unequal(20), 7, axis=0)
    )


def test_missing_column_is_named(tmp_path, tiago_model):
    with pytest.raises(CalibrationError, match=r"\['std_z1'\]"):
        _loaded(tmp_path, tiago_model, edit=lambda df: df.pop("std_z1"))
    with pytest.raises(CalibrationError, match="std_x1.*std_y1.*std_z1"):
        _loaded(tmp_path, tiago_model, std=None)


def test_columns_without_the_setting_are_ignored(tmp_path, tiago_model, caplog):
    with caplog.at_level(logging.WARNING):
        calib = _loaded(tmp_path, tiago_model, noise=None)
    assert "std_*" in caplog.text and "per_posture" in caplog.text
    assert calib.sample_noise_std is None
    plain = _loaded(tmp_path, tiago_model, noise=None, std=None)
    np.testing.assert_array_equal(_solve(calib).LM_result.x, _solve(plain).LM_result.x)


def test_observations_carry_the_noise():
    values = np.zeros((4, 2, 6))
    std = np.arange(48.0).reshape(4, 2, 6)
    kw = dict(
        q=np.zeros((4, 1)),
        joint_names=("j",),
        values=values,
        point_names=("1", "2"),
        measurability=np.ones((2, 6), bool),
    )
    obs = PoseObservations(**kw, noise_std=std)
    np.testing.assert_array_equal(obs.select_points(["2"]).noise_std, std[:, 1:])
    with pytest.raises(ValueError, match="noise_std"):
        PoseObservations(**kw, noise_std=std[:3])


# ── the five extensions together (#293 to #297) ─────────────────


HEAVY = dict(TABLE, weight=dict(TABLE["weight"], mass=10.0))


def _combined(model, table=HEAVY):
    """Two bases, two payloads, a gain per joint and unequal noise; the truth."""
    n = 28
    est = {"method": "map", "priors": {"compliance": GAIN}, "noise_std": PER_POSTURE}
    payloads = np.resize(np.array(["none", "weight"], dtype=object), 2 * n)
    calib = _pose_calibrator(model, est, n=n, payloads=HEAVY, labels=payloads)
    cfg = calib.calib_config
    truth = {
        name: value
        for name, value in zip(calib.true_names, calib.true_values)
        if not (name.startswith("base_") or name.endswith("_1"))
    }
    cfg["sessions"] = parse_sessions({"per_session": ["base"]})
    set_sample_sessions(cfg, _labels(A=n // 2, B=n // 2))
    truth.update({f: _frame_truth(f) for f in calib._unknown_frame_names(cfg)})

    true_cfg = dict(cfg, param_name=list(truth))
    pee = calc_updated_fkm(
        model, calib.data, list(truth.values()), calib.q_measured, true_cfg
    ).reshape(6, n)
    rng = np.random.default_rng(3)
    factor = rng.permutation(np.where(np.arange(n) % 2, 5.0, 1.0))
    std = np.outer(factor, NOISE)
    e = rng.normal(size=(n, 6)) * std
    pee[:3] += e[:, :3].T
    for i in range(n):  # attitude noise in the body frame, as the residual
        R = pin.rpy.rpyToMatrix(pee[3:, i]) @ pin.exp3(e[i, 3:])
        pee[3:, i] = pin.rpy.matrixToRpy(R)
    calib.PEE_measured, calib.sample_noise_std = pee.ravel(), std
    cfg["payloads"] = table  # for the fit; the data always have both
    return _solve(calib), truth


def test_sessions_payloads_compliance_and_unequal_noise(tiago_model, record_property):
    calib, truth = _combined(tiago_model)
    names = calib.calib_config["param_name"]
    assert set(names) == set(truth)
    assert sum(k.startswith("k_") for k in names) == 8
    metrics = calib.evaluation_metrics
    assert set(metrics["session_frames"]) == {"A", "B"}
    # the reported uncertainty covers the errors, and the noise is explained
    error = calib.LM_result.x - np.array([truth[k] for k in names])
    rms = np.sqrt(np.mean((error / np.asarray(calib.std_dev, dtype=float)) ** 2))
    ratio = metrics["noise_ratio"]["overall"]
    # one payload left out of the model shows in the ratio
    without, _ = _combined(tiago_model, table=None)
    worse = without.evaluation_metrics["noise_ratio"]["overall"]
    record_property("rms_ratio_worse", f"{rms:.3f} {ratio:.3f} {worse:.3f}")
    assert 0.7 < rms < 1.3
    assert ratio == pytest.approx(1.0, abs=0.15)
    assert worse > 1.5 * ratio
