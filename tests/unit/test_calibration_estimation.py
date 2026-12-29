"""Calibration estimation methods (#113).

Synthetic TIAGo measurements from known joint errors; each method must keep
the parameter layout the robot cost functions rely on (base frame first,
tool point last), estimate the frames freely, and behave as documented.
"""

import numpy as np
import pytest

try:
    import pinocchio as pin  # noqa: F401
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.calibration import estimation
from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    cartesian_to_SE3,
    chain_jacobian,
    random_joint_configuration,
)
from figaroh.calibration.config import unified_to_legacy_config
from figaroh.calibration.parameter import BASE_TPL
from figaroh.utils.error_handling import CalibrationError

TIP = ["pEEx_1", "pEEy_1", "pEEz_1"]
FRAMES = {
    "base_px": 0.01,
    "base_py": 0.2,
    "base_pz": -0.3,
    "base_phix": 0.01,
    "base_phiy": 0.005,
    "base_phiz": -0.003,
    "pEEx_1": 0.06,
    "pEEy_1": -0.003,
    "pEEz_1": 0.07,
}


class _Robot:
    def __init__(self, model):
        self.model = model
        self.data = model.createData()
        self.q0 = pin.neutral(model)


class _Calib(BaseCalibration):
    def cost_function(self, var):
        pee = calc_updated_fkm(
            self.model, self.data, var, self.q_measured, self.calib_config
        )
        return pee - self.PEE_measured


def _calibrator(model, level, estimation_cfg, n=40, noise=2e-4, seed=0, cls=None):
    unified = {
        "joints": {},
        "kinematics": {"base_frame": "universe", "tool_frame": "wrist_ft_tool_link"},
        "parameters": {"calibration_level": level, "estimation": estimation_cfg},
        "measurements": {
            "markers": [
                {
                    "reference_joint": "arm_7_joint",
                    "measurable_dof": [True] * 3 + [False] * 3,
                }
            ]
        },
        "data": {"source_file": "unused.csv"},
    }
    cfg = unified_to_legacy_config(_Robot(model), unified)
    cfg["known_baseframe"] = False
    cfg["known_tipframe"] = False
    cls = cls or _Calib
    calib = cls.__new__(cls)
    calib.model, calib.data, calib.calib_config = model, model.createData(), cfg
    rng = np.random.default_rng(seed)
    q = np.array([random_joint_configuration(model, rng) for _ in range(n)])
    cfg["NbSample"] = n
    calib.q_measured = q
    truth = dict(FRAMES)
    for name in estimation.joint_candidates(model, cfg):
        group = estimation.prior_group(name, model)
        truth[name] = rng.normal(0.0, estimation.DEFAULT_PRIORS[group])
    names = list(BASE_TPL) + estimation.joint_candidates(model, cfg) + TIP
    values = np.array([truth[k] for k in names])
    true_cfg = dict(cfg, param_name=names)
    pee = calc_updated_fkm(model, calib.data, values, q, true_cfg)
    calib.PEE_measured = pee + rng.normal(0.0, noise, pee.shape)
    calib.truth = truth
    calib.del_list_ = []
    return calib


def _layout_ok(names):
    assert names[:6] == list(BASE_TPL)
    assert names[-3:] == TIP


# ── settings and priors ─────────────────────────────────────────


def test_settings_merge_defaults_and_reject_unknown():
    s = estimation.settings(
        {"estimation": {"method": "map", "priors": {"rotation": 1e-3}}}
    )
    assert s["priors"]["rotation"] == 1e-3
    assert s["priors"]["translation"] == estimation.DEFAULT_PRIORS["translation"]
    assert estimation.settings({})["method"] == "structural"
    with pytest.raises(estimation.EstimationError):
        estimation.settings({"estimation": {"method": "lasso"}})
    with pytest.raises(estimation.EstimationError):
        estimation.settings({"estimation": {"priors": {"wrist": 1.0}}})


def test_prior_groups_follow_joint_axes(tiago_model):
    g = lambda n: estimation.prior_group(n, tiago_model)  # noqa: E731
    assert g("d_phiz_arm_2_joint") == "joint_offset"  # revolute about z
    assert g("d_phix_arm_2_joint") == "rotation"
    assert g("d_pz_torso_lift_joint") == "prismatic_offset"  # prismatic along z
    assert g("d_px_torso_lift_joint") == "translation"
    assert g("offsetRZ_arm_5_joint") == "joint_offset"
    assert g("offsetPZ_torso_lift_joint") == "prismatic_offset"
    assert g("base_px") is None and g("pEEx_1") is None


def test_a_joint_with_ee_in_its_name_gets_a_prior():
    """``EE`` marks a frame parameter only outside a joint name (#348)."""
    model = pin.Model()
    model.addJoint(0, pin.JointModelRY(), pin.SE3.Identity(), "KNEE")
    model.addJoint(1, pin.JointModelPZ(), pin.SE3.Identity(), "SLIDE_EE")
    groups = {
        "d_px_KNEE": "translation",
        "d_phix_KNEE": "rotation",
        "d_phiy_KNEE": "joint_offset",
        "d_pz_SLIDE_EE": "prismatic_offset",
        "d_px_loop_a_KNEE": "translation",
        "offsetRY_KNEE": "joint_offset",
        "offsetPZ_SLIDE_EE": "prismatic_offset",
        "base_px": None,
        "pEEx_1": None,
        "phiEEz_1": None,
    }
    for name, group in groups.items():
        assert estimation.prior_group(name, model) == group, name


def test_candidates_cover_the_active_joints(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {"method": "map"}, n=5)
    names = estimation.joint_candidates(tiago_model, calib.calib_config)
    assert len(names) == 8
    assert names[0] == "offsetPZ_torso_lift_joint"
    full = _calibrator(tiago_model, "full_params", {"method": "map"}, n=5)
    assert len(estimation.joint_candidates(tiago_model, full.calib_config)) == 48


# ── methods ─────────────────────────────────────────────────────


def test_excitation_keeps_frames_and_layout(tiago_model):
    calib = _calibrator(tiago_model, "full_params", {"method": "excitation"})
    calib.create_param_list()
    cfg = calib.calib_config
    _layout_ok(cfg["param_name"])
    report = cfg["estimation_report"]
    assert report["method"] == "excitation"
    # every removal was beyond k, every kept joint parameter within it
    assert all(r > 1.0 for _, r in report["removal_order"])
    kept_joints = [n for n in cfg["param_name"] if n.startswith("d_")]
    assert 0 < len(kept_joints) < 48
    assert set(report["dependent"]).isdisjoint(cfg["param_name"])


def test_map_estimates_everything_and_shrinks_unexcited(tiago_model):
    calib = _calibrator(tiago_model, "full_params", {"method": "map"})
    calib.create_param_list()
    cfg = calib.calib_config
    assert len(cfg["param_name"]) == 6 + 48 + 3
    w = cfg["prior_weights"]
    assert np.all(w[:6] == 0) and np.all(w[-3:] == 0) and np.all(w[6:-3] > 0)
    calib.solve(plotting=False, enable_logging=False)
    std = dict(zip(cfg["param_name"], calib.std_dev))

    def prior(n):
        return estimation.prior_std([n], tiago_model, estimation.DEFAULT_PRIORS)[0]

    # absorbed entirely by the free tool point: the data says nothing about
    # it, so its posterior equals its prior
    assert "d_pz_arm_7_joint" in cfg["estimation_report"]["dependent"]
    assert std["d_pz_arm_7_joint"] == pytest.approx(prior("d_pz_arm_7_joint"), rel=0.02)
    # no parameter is less certain than its prior
    for n in cfg["param_name"][6:-3]:
        assert std[n] <= prior(n) * 1.001
    redistributed = calib.redistribute_parameters()
    assert set(redistributed) == set(cfg["estimation_report"]["candidates"])


def test_map_prior_size_controls_shrinkage(tiago_model):
    tiny = {
        "translation": 1e-9,
        "rotation": 1e-9,
        "joint_offset": 1e-9,
        "prismatic_offset": 1e-9,
    }
    calib = _calibrator(tiago_model, "joint_offset", {"method": "map", "priors": tiny})
    calib.create_param_list()
    calib.solve(plotting=False, enable_logging=False)
    joints = np.asarray(calib.LM_result.x[6:-3])
    assert np.abs(joints).max() < 1e-6


def test_map_cv_is_deterministic_and_reports_its_curve(tiago_model):
    est = {"method": "map_cv", "cv_folds": 4, "cv_multipliers": [0.1, 1.0, 10.0]}
    a = _calibrator(tiago_model, "joint_offset", est)
    a.create_param_list()
    b = _calibrator(tiago_model, "joint_offset", est)
    b.create_param_list()
    ra, rb = a.calib_config["estimation_report"], b.calib_config["estimation_report"]
    assert ra["prior_scale"] == rb["prior_scale"]
    assert set(ra["prior_scale"].values()) <= {0.1, 1.0, 10.0}
    assert len(ra["cv_curve"]) == 3
    np.testing.assert_array_equal(
        a.calib_config["prior_weights"], b.calib_config["prior_weights"]
    )


def test_cv_subset_rules(tiago_model):
    est = {"method": "cv_subset", "cv_folds": 4}
    a = _calibrator(tiago_model, "joint_offset", est)
    a.create_param_list()
    b = _calibrator(tiago_model, "joint_offset", dict(est, cv_rule="one_se"))
    b.create_param_list()
    ra, rb = a.calib_config["estimation_report"], b.calib_config["estimation_report"]
    n_removable = len(ra["removal_order"])
    assert [c["n_joint"] for c in ra["cv_curve"]] == list(range(n_removable + 1))
    assert rb["n_joint_chosen"] <= ra["n_joint_chosen"]
    _layout_ok(a.calib_config["param_name"])


def test_given_noise_is_used(tiago_model):
    calib = _calibrator(
        tiago_model, "joint_offset", {"method": "map", "noise_std": 1e-3}
    )
    calib.create_param_list()
    report = calib.calib_config["estimation_report"]
    assert report["noise_std"] == 1e-3 and report["noise_source"] == "given"


def _count_fits(monkeypatch):
    calls = []
    fit = estimation._fit

    def counting(calib, names, weights=None, **kw):
        calls.append(weights is None)
        return fit(calib, names, weights, **kw)

    monkeypatch.setattr(estimation, "_fit", counting)
    return calls


@pytest.mark.parametrize("method", ["map", "map_cv"])
def test_given_noise_skips_the_preliminary_fit(tiago_model, monkeypatch, method):
    # figaroh-plus#211: the free fit only feeds the noise estimate and the
    # excitation Jacobian; map and map_cv with noise_std given use neither
    calls = _count_fits(monkeypatch)
    est = {"method": method, "noise_std": 1e-3, "cv_multipliers": [1.0]}
    calib = _calibrator(tiago_model, "joint_offset", est)
    calib.create_param_list()
    report = calib.calib_config["estimation_report"]
    # map_cv's fold fits carry prior weights; no unweighted fit ran
    assert not any(calls)
    assert report["prelim_converged"] is None and report["prelim_nfev"] == 0


@pytest.mark.parametrize(
    "est",
    [{"method": "map"}, {"method": "excitation", "noise_std": 1e-3}],
)
def test_preliminary_fit_runs_when_used(tiago_model, monkeypatch, est):
    calls = _count_fits(monkeypatch)
    calib = _calibrator(tiago_model, "joint_offset", est)
    calib.create_param_list()
    report = calib.calib_config["estimation_report"]
    assert calls == [True]
    assert report["prelim_converged"] is True and report["prelim_nfev"] > 0


def test_unconverged_preliminary_fit_warns(tiago_model, monkeypatch, caplog):
    monkeypatch.setattr(estimation, "PRELIM_MAX_NFEV", 2)
    calib = _calibrator(tiago_model, "joint_offset", {"method": "map"})
    with caplog.at_level("WARNING", logger=estimation.__name__):
        calib.create_param_list()
    report = calib.calib_config["estimation_report"]
    assert report["prelim_converged"] is False
    assert 0 < report["prelim_nfev"]
    assert "did not converge" in caplog.text and "noise_std" in caplog.text


def test_non_structural_methods_need_data(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {"method": "map"})
    del calib.PEE_measured
    with pytest.raises(CalibrationError, match="load the data"):
        calib.create_param_list()


def test_structural_default_unchanged(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {})
    calib.create_param_list()
    cfg = calib.calib_config
    assert "estimation_report" not in cfg
    assert cfg.get("prior_weights") is None
    assert "base_mapping_matrix" in cfg


# ── determinism of the selection (#113) ─────────────────────────


def _selected(model, perturb=0.0, order=None):
    calib = _calibrator(model, "full_params", {"method": "excitation"})
    if order is not None:
        n = calib.calib_config["NbSample"]
        pee = calib.PEE_measured.reshape(-1, n)
        calib.q_measured = calib.q_measured[order]
        calib.PEE_measured = pee[:, order].ravel()
    if perturb:
        rng = np.random.default_rng(7)
        calib.PEE_measured = calib.PEE_measured + perturb * rng.standard_normal(
            calib.PEE_measured.shape
        )
    calib.create_param_list()
    report = calib.calib_config["estimation_report"]
    return list(calib.calib_config["param_name"]), [
        n for n, _ in report["removal_order"]
    ]


def test_excitation_selection_is_stable_to_noise_and_sample_order(tiago_model):
    """The selected set must not hinge on floating-point details, unlike the
    structural QR's tie-breaks (figaroh-plus#113)."""
    ref = _selected(tiago_model)
    assert _selected(tiago_model, perturb=1e-12) == ref
    order = np.random.default_rng(3).permutation(40)
    assert _selected(tiago_model, order=order) == ref


def test_excitation_order_ignores_column_order(tiago_model):
    """Permuting the candidate columns gives the same removals and kept set."""
    calib = _calibrator(tiago_model, "joint_offset", {"method": "excitation"})
    calib.create_param_list()
    names = list(calib.calib_config["param_name"])
    frames = calib._frame_param_names()
    x0 = np.zeros(len(names))
    from figaroh.calibration.calibration_tools import measurement_jacobian

    J = measurement_jacobian(
        tiago_model, calib.data, x0, calib.q_measured, calib.calib_config
    )
    prior = estimation.prior_std(names, tiago_model, estimation.DEFAULT_PRIORS)
    kept, removed, _ = estimation.excitation_order(J, names, frames, prior, 1e-3, k=0.5)
    perm = np.random.default_rng(1).permutation(len(names))
    names_p = [names[i] for i in perm]
    kept_p, removed_p, _ = estimation.excitation_order(
        J[:, perm], names_p, frames, prior[perm], 1e-3, k=0.5
    )
    assert removed_p == removed
    assert set(kept_p) == set(kept)


# ── custom measurement models (#210) ────────────────────────────

SESSIONS = 2
PLANE = [f"plane_{a}_s{k}" for k in range(SESSIONS) for a in ("h", "rx", "ry")]


class _PlaneCalib(BaseCalibration):
    """Signed distance of the tool point to one plane per session.

    The plane offsets and tilts are the nuisance parameters; the session of
    each posture is per-sample state.
    """

    per_sample_attributes = ("session_ids",)
    extra_nuisance = ()

    def nuisance_param_names(self):
        return PLANE + list(self.extra_nuisance)

    def get_pose_from_measure(self, var):
        cfg = self.calib_config
        values = dict(zip(cfg["param_name"], var))
        joints = [n for n in cfg["param_name"] if n not in self.nuisance_param_names()]
        fk_cfg = dict(cfg, param_name=joints, NbSample=len(self.q_measured))
        p = calc_updated_fkm(
            self.model, self.data, [values[n] for n in joints], self.q_measured, fk_cfg
        ).reshape(3, -1)
        out = np.empty(p.shape[1])
        for i, k in enumerate(self.session_ids):
            normal = pin.exp3(
                np.array([values[f"plane_rx_s{k}"], values[f"plane_ry_s{k}"], 0.0])
            )[:, 2]
            h = 0.5 + 0.1 * k + values[f"plane_h_s{k}"]
            out[i] = normal @ p[:, i] - h - sum(values[n] for n in self.extra_nuisance)
        return out

    def cost_function(self, var):
        return self.get_pose_from_measure(var) - self.PEE_measured


def _plane_calibrator(model, est, sessions=None, n=60, noise=2e-4, seed=0):
    calib = _calibrator(model, "joint_offset", est, n=n, cls=_PlaneCalib)
    cfg = calib.calib_config
    cfg["known_baseframe"] = cfg["known_tipframe"] = True
    rng = np.random.default_rng(seed + 1)
    calib.session_ids = (
        np.arange(n) % SESSIONS if sessions is None else np.asarray(sessions)
    )
    truth = {
        n_: v for n_, v in calib.truth.items() if not n_.startswith(("base", "pEE"))
    }
    truth.update({n_: rng.normal(0.0, 5e-3) for n_ in PLANE})
    names = list(truth)
    cfg["param_name"] = names
    calib.PEE_measured = calib.get_pose_from_measure(
        np.array([truth[k] for k in names])
    ) + rng.normal(0.0, noise, n)
    calib.truth = truth
    return calib


@pytest.mark.parametrize("method", ["excitation", "map", "map_cv", "cv_subset"])
def test_custom_measurement_runs_every_method(tiago_model, method):
    """A point-to-plane calibrator with its own nuisance parameters (#210)."""
    est = {"method": method, "cv_folds": 4, "cv_multipliers": [0.3, 1.0, 3.0]}
    calib = _plane_calibrator(tiago_model, est)
    calib.create_param_list()
    cfg = calib.calib_config
    report = cfg["estimation_report"]
    assert report["nuisance"] == PLANE
    assert cfg["param_name"][-len(PLANE) :] == PLANE  # kept, after the joints
    if cfg["prior_weights"] is not None:
        w = dict(zip(cfg["param_name"], cfg["prior_weights"]))
        assert all(w[n] == 0 for n in PLANE)
    # the vertical torso offset is the plane height: dependent, dropped
    assert "offsetPZ_torso_lift_joint" in report["dependent"]
    fit = estimation._fit(calib, cfg["param_name"], cfg["prior_weights"])
    rms = estimation._measurement_rms(calib, cfg["param_name"], fit.x)
    assert rms < 3e-4


def test_nuisance_gauge_is_refused(tiago_model):
    calib = _plane_calibrator(tiago_model, {"method": "map"})
    calib.extra_nuisance = ("probe_length",)  # same direction as each plane_h
    with pytest.raises(CalibrationError, match="fix a gauge"):
        calib.create_param_list()


def test_cv_fold_missing_a_session_is_refused(tiago_model):
    sessions = np.zeros(60, dtype=int)
    sessions[:3] = 1  # three postures fix session 1's plane, two do not
    est = {"method": "map_cv", "cv_folds": 4}
    calib = _plane_calibrator(tiago_model, est, sessions=sessions)
    with pytest.raises(CalibrationError, match="CV fold"):
        calib.create_param_list()
    ok = _plane_calibrator(tiago_model, {"method": "map"}, sessions=sessions)
    ok.create_param_list()  # no folds: the full data determines the planes


def test_samples_slices_per_sample_attributes(tiago_model):
    calib = _plane_calibrator(tiago_model, {"method": "map"}, n=10)
    sessions, pee = calib.session_ids.copy(), calib.PEE_measured.copy()
    idx = np.array([1, 4, 7])
    with estimation._samples(calib, idx):
        np.testing.assert_array_equal(calib.session_ids, sessions[idx])
        np.testing.assert_array_equal(calib.PEE_measured, pee[idx])
        assert calib.calib_config["NbSample"] == 3
    np.testing.assert_array_equal(calib.session_ids, sessions)


def test_default_hooks_match_the_pose_model(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {"method": "map"}, n=5)
    cfg = calib.calib_config
    assert calib.nuisance_param_names() == list(BASE_TPL) + TIP
    names = list(BASE_TPL) + estimation.joint_candidates(tiago_model, cfg) + TIP
    x = np.full(len(names), 1e-3)
    from figaroh.calibration.calibration_tools import measurement_jacobian

    np.testing.assert_array_equal(
        calib.measurement_jacobian(names, x),
        measurement_jacobian(
            tiago_model, calib.data, x, calib.q_measured, dict(cfg, param_name=names)
        ),
    )


# ── exact chain Jacobian (#210) ─────────────────────────────────


@pytest.mark.parametrize("start", ["universe", "base_link"])
def test_chain_jacobian_matches_finite_differences(tiago_model, start):
    calib = _calibrator(tiago_model, "full_params", {"method": "map"}, n=3)
    cfg = dict(calib.calib_config, start_frame=start)
    names = estimation.joint_candidates(tiago_model, cfg)
    cfg.update(param_name=names, measurability=[True] * 6, calibration_index=6)
    x = np.random.default_rng(1).normal(0.0, 1e-2, len(names))
    J = chain_jacobian(tiago_model, calib.data, x, calib.q_measured, cfg)
    assert J.shape == (3, 6, len(names))

    def poses(v):
        p = calc_updated_fkm(tiago_model, calib.data, v, calib.q_measured, cfg)
        p = p.reshape(6, -1)
        return [cartesian_to_SE3(p[:, i]) for i in range(p.shape[1])]

    base, h = poses(x), 1e-6
    for k in range(len(names)):
        dx = np.zeros_like(x)
        dx[k] = h
        hi, lo = poses(x + dx), poses(x - dx)
        for i, M in enumerate(base):
            fd = (
                pin.log6(M.actInv(hi[i])).vector - pin.log6(M.actInv(lo[i])).vector
            ) / (2 * h)
            np.testing.assert_allclose(J[i][:, k], fd, atol=1e-7)
    with pytest.raises(ValueError, match="full_params"):
        chain_jacobian(
            tiago_model,
            calib.data,
            x,
            calib.q_measured,
            dict(cfg, calib_model="joint_offset"),
        )
