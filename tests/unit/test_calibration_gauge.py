"""Calibration gauge handling, initialisation and determinism (#102, #99).

When the base and tip frames are estimated, joint parameters they absorb
must be dropped on the actual measurement Jacobian; the frames start at a
closed-form estimate; and the selected parameter set must not depend on
Pinocchio's global random generator.
"""

import numpy as np
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import (
    calc_updated_fkm,
    calculate_identifiable_kinematics_model,
    drop_calibration_parameters,
    estimate_frames_closed_form,
    get_rel_transform,
    random_joint_configuration,
    rows_absorbed_by_base_frame,
    select_identifiable_parameters,
)
from figaroh.calibration.config import unified_to_legacy_config
from figaroh.calibration.parameter import (
    BASE_TPL,
    EE_TPL,
    FULL_PARAMTPL,
    add_base_name,
    get_fullparam_offset,
)
from figaroh.calibration.sessions import session_name, set_sample_sessions
from figaroh.tools.qrdecomposition import ordered_column_basis
from figaroh.tools.regressor import eliminate_non_dynaffect


class _Robot:
    def __init__(self, model):
        self.model = model
        self.data = model.createData()
        self.q0 = pin.neutral(model)


def _tiago_config(model, level, measurable):
    unified = {
        "joints": {},
        "kinematics": {"base_frame": "universe", "tool_frame": "wrist_ft_tool_link"},
        "parameters": {"calibration_level": level},
        "measurements": {
            "markers": [
                {"reference_joint": "arm_7_joint", "measurable_dof": measurable}
            ]
        },
        "data": {"source_file": "unused.csv"},
    }
    cfg = unified_to_legacy_config(_Robot(model), unified)
    cfg["known_baseframe"] = False
    cfg["known_tipframe"] = False
    return cfg


def _configurations(model, n, seed=1):
    rng = np.random.default_rng(seed)
    return np.array([random_joint_configuration(model, rng) for _ in range(n)])


# ── determinism (#99) ───────────────────────────────────────────


def test_random_configuration_is_seeded_and_within_limits(tiago_model):
    a = random_joint_configuration(tiago_model, np.random.default_rng(3))
    pin.seed(42)  # global generator must not matter
    b = random_joint_configuration(tiago_model, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    for joint in tiago_model.joints[1:]:
        if joint.nq == 1:
            lo = tiago_model.lowerPositionLimit[joint.idx_q]
            hi = tiago_model.upperPositionLimit[joint.idx_q]
            if np.isfinite(lo) and np.isfinite(hi) and hi - lo <= 2 * np.pi:
                assert lo <= a[joint.idx_q] <= hi


def test_structural_regressor_ignores_global_rng(tiago_model):
    model, data = tiago_model, tiago_model.createData()
    cfg = _tiago_config(model, "full_params", [True] * 3 + [False] * 3)
    cfg["NbSample"] = 20
    pin.seed(0)
    first = calculate_identifiable_kinematics_model([], model, data, cfg)
    pin.seed(123)
    second = calculate_identifiable_kinematics_model([], model, data, cfg)
    np.testing.assert_array_equal(first, second)


def _selected_parameters(model, cfg):
    calib = BaseCalibration.__new__(BaseCalibration)
    calib.model, calib.data, calib.calib_config = model, model.createData(), cfg
    calib.create_param_list()
    return list(cfg["param_name"])


def test_parameter_selection_ignores_global_rng(tiago_model):
    """The selected set is the same whatever ran before in the process."""
    selections = []
    for seed in (0, 1, 123):
        pin.seed(seed)
        np.random.seed(seed)
        cfg = _tiago_config(tiago_model, "full_params", [True] * 3 + [False] * 3)
        cfg["NbSample"] = 20
        selections.append(_selected_parameters(tiago_model, cfg))
    assert selections[0] == selections[1] == selections[2]


def test_random_seed_is_configured_and_recorded(tiago_model):
    from figaroh.tools.provenance import _CALIBRATION_CONFIG_KEYS, _config_values

    cfg = _tiago_config(tiago_model, "full_params", [True] * 3 + [False] * 3)
    assert cfg["random_seed"] == 0  # default
    unified = {
        "joints": {},
        "kinematics": {"base_frame": "universe", "tool_frame": "wrist_ft_tool_link"},
        "parameters": {"calibration_level": "full_params", "random_seed": 7},
        "measurements": {
            "markers": [
                {"reference_joint": "arm_7_joint", "measurable_dof": [True] * 3}
            ]
        },
        "data": {"source_file": "unused.csv"},
    }
    cfg = unified_to_legacy_config(_Robot(tiago_model), unified)
    assert cfg["random_seed"] == 7
    assert _config_values(cfg, _CALIBRATION_CONFIG_KEYS)["random_seed"] == 7


# ── closed-form frame initialisation ────────────────────────────


@pytest.mark.parametrize("orient", [False, True])
def test_closed_form_recovers_base_and_tip(tiago_model, orient):
    model, data = tiago_model, tiago_model.createData()
    measurable = [True] * 3 + [orient] * 3
    cfg = _tiago_config(model, "full_params", measurable)
    tip = [
        f"{e}_1"
        for e, m in zip(
            ["pEEx", "pEEy", "pEEz", "phiEEx", "phiEEy", "phiEEz"], measurable
        )
        if m
    ]
    cfg["param_name"] = list(BASE_TPL) + tip
    q = _configurations(model, 25)
    cfg["NbSample"] = len(q)
    base = [1.5, -0.7, 0.4, 0.2, -0.1, 2.9]  # far from zero: yaw 166 deg
    tip_true = [0.12, -0.03, 0.2, 0.3, -0.2, 0.5][: len(tip)]
    truth = np.array(base + tip_true)
    PEE = calc_updated_fkm(model, data, truth, q, cfg)

    guess = estimate_frames_closed_form(model, data, q, PEE, cfg)

    est = np.array([guess[n] for n in cfg["param_name"]])
    np.testing.assert_allclose(est[:3], truth[:3], atol=1e-9)
    np.testing.assert_allclose(
        pin.rpy.rpyToMatrix(est[3:6]), pin.rpy.rpyToMatrix(truth[3:6]), atol=1e-9
    )
    np.testing.assert_allclose(est[6:9], truth[6:9], atol=1e-9)


@pytest.mark.parametrize("sessions", [None, 2])
@pytest.mark.parametrize("angle_deg", [120, 150, 180])
def test_closed_form_recovers_far_turned_tip(tiago_model, angle_deg, sessions):
    """The start is right however far the tip is turned (6D poses)."""
    model, data = tiago_model, tiago_model.createData()
    for seed in range(5):
        rng = np.random.default_rng(seed)
        axes = rng.normal(size=(3, 3))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        R_tip = pin.exp3(np.radians(angle_deg) * axes[0])
        bases = [pin.SE3(pin.exp3(2.0 * a), rng.uniform(-1, 1, 3)) for a in axes[1:]]
        cfg = _tiago_config(model, "full_params", [True] * 6)
        q = _configurations(model, 20, seed=seed)
        cfg["NbSample"] = len(q)
        labels = [None]
        if sessions:
            labels = ["a", "b"]
            cfg["sessions"] = {"per_session": ["base"]}
            set_sample_sessions(cfg, ["a"] * 10 + ["b"] * 10)
        base_names = [session_name(n, s) for s in labels for n in BASE_TPL]
        cfg["param_name"] = base_names + [f"{e}_1" for e in EE_TPL]
        tip = pin.SE3(R_tip, np.array([0.1, -0.05, 0.2]))
        poses = []
        for i, qi in enumerate(q):
            pin.framesForwardKinematics(model, data, qi)
            chain = get_rel_transform(model, data, cfg["start_frame"], cfg["end_frame"])
            pose = bases[i // 10 if sessions else 0] * chain * tip
            poses.append(np.r_[pose.translation, pin.rpy.matrixToRpy(pose.rotation)])

        guess = estimate_frames_closed_form(model, data, q, np.array(poses).T, cfg)

        for s, base in zip(labels, bases):
            est = np.array([guess[session_name(n, s)] for n in BASE_TPL])
            np.testing.assert_allclose(est[:3], base.translation, atol=1e-6)
            np.testing.assert_allclose(
                pin.rpy.rpyToMatrix(est[3:]), base.rotation, atol=1e-6
            )
        est = np.array([guess[f"{e}_1"] for e in EE_TPL])
        np.testing.assert_allclose(est[:3], tip.translation, atol=1e-6)
        np.testing.assert_allclose(pin.rpy.rpyToMatrix(est[3:]), R_tip, atol=1e-6)


def test_closed_form_skips_partial_position_measurement(tiago_model):
    model, data = tiago_model, tiago_model.createData()
    cfg = _tiago_config(model, "full_params", [False, False, True, True, True, False])
    cfg["param_name"] = list(BASE_TPL)
    q = _configurations(model, 5)
    assert estimate_frames_closed_form(model, data, q, np.zeros(3 * 5), cfg) == {}


# ── data-level identifiability ──────────────────────────────────


def test_select_drops_combinations_and_keeps_frames():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 40))
    J = np.column_stack([a, b, 2.0 * a - 0.5 * b, c, 1e3 * c])
    kept, dropped = select_identifiable_parameters(
        J, ["base_px", "base_py", "j1", "j2", "j3"], always_keep=["base_px", "base_py"]
    )
    assert kept == ["base_px", "base_py", "j2"]
    assert dropped == ["j1", "j3"]  # j1 = combination of frames; j3 ~ j2 (units)


def test_drop_parameters_keeps_base_mapping_aligned():
    cfg = {
        "param_name": ["base_px", "a", "b", "c", "pEEx_1"],
        "base_mapping_slice": (1, 4),
        "base_mapping_matrix": np.arange(9.0).reshape(3, 3),
        "base_mapping_row_names": ["a", "b", "c"],
    }
    drop_calibration_parameters(cfg, ["b"])
    assert cfg["param_name"] == ["base_px", "a", "c", "pEEx_1"]
    assert cfg["base_mapping_slice"] == (1, 3)
    assert cfg["base_mapping_row_names"] == ["a", "c"]
    np.testing.assert_array_equal(cfg["base_mapping_matrix"], [[0, 1, 2], [6, 7, 8]])


def test_add_base_name_shifts_joint_offset_slice():
    cfg = {
        "calib_model": "joint_offset",
        "param_name": ["x", "y"],
        "base_mapping_slice": (0, 2),
    }
    add_base_name(cfg)
    assert cfg["param_name"][:6] == list(BASE_TPL)
    assert cfg["base_mapping_slice"] == (6, 8)


def test_joint_offset_drops_parameters_absorbed_by_base(tiago_model):
    """TIAGo: torso (vertical prismatic) and arm_1 (vertical revolute) are
    absorbed by the base's z translation and yaw."""
    model = tiago_model
    cfg = _tiago_config(model, "joint_offset", [True] * 3 + [False] * 3)
    calib = BaseCalibration.__new__(BaseCalibration)
    calib.model, calib.data, calib.calib_config = model, model.createData(), cfg
    q = _configurations(model, 30)
    cfg["NbSample"] = len(q)
    calib.q_measured = q

    calib.create_param_list()  # no measurements yet: structural set only
    rng = np.random.default_rng(2)
    truth = rng.normal(scale=0.01, size=len(cfg["param_name"]))
    calib.PEE_measured = calc_updated_fkm(model, calib.data, truth, q, cfg)

    cfg = _tiago_config(model, "joint_offset", [True] * 3 + [False] * 3)
    cfg["NbSample"] = len(q)
    calib.calib_config = cfg
    calib.create_param_list()  # with measurements: data-level selection

    dropped = cfg["absorbed_param_name"]
    assert "offsetPZ_torso_lift_joint" in dropped
    assert "offsetRZ_arm_1_joint" in dropped
    assert all(n in cfg["param_name"] for n in BASE_TPL)
    assert not any(n in cfg["param_name"] for n in dropped)


# ── orientation residual near the +-pi wrap ─────────────────────


def test_logmap_residual_across_yaw_wrap():
    calib = BaseCalibration.__new__(BaseCalibration)
    calib.calib_config = {"measurability": [True] * 6, "NbSample": 1, "NbMarkers": 1}
    eps = 1e-3
    measured = np.array([0, 0, 0, 0, 0, np.pi - eps])
    estimated = np.array([0, 0, 0, 0, 0, -np.pi + eps])
    res = calib._compute_logmap_residuals(measured, estimated)
    assert np.linalg.norm(res[3:]) == pytest.approx(2 * eps, abs=1e-9)


# ── draw-independent structural selection (#204) ────────────────


def _selection_for_seed(model, seed, selection):
    cfg = _tiago_config(model, "full_params", [True] * 3 + [False] * 3)
    cfg["NbSample"] = 20
    cfg["random_seed"] = seed
    cfg["estimation"] = {"structural_selection": selection}
    return _selected_parameters(model, cfg)


def test_ordered_selection_ignores_the_random_draw(tiago_model):
    """LAPACK pivoting follows ``random_seed``; ``ordered`` does not."""
    seeds = range(5)
    lapack = [_selection_for_seed(tiago_model, s, "lapack") for s in seeds]
    ordered = [_selection_for_seed(tiago_model, s, "ordered") for s in seeds]
    # the problem is a real one: the default selection moves with the draw
    assert len({tuple(sel) for sel in lapack}) > 1
    assert len({tuple(sel) for sel in ordered}) == 1
    # same number of base parameters either way
    assert {len(sel) for sel in lapack} == {len(ordered[0])}


def test_structural_selection_rejects_unknown_value(tiago_model):
    with pytest.raises(ValueError, match="structural_selection"):
        _selection_for_seed(tiago_model, 0, "nope")


# ── the base frame replaces a span, not the first six names (#204) ─────


def _rank(*blocks):
    return np.linalg.matrix_rank(np.hstack(blocks))


def test_base_frame_replaces_the_first_joint_span(tiago_model):
    """A base set without all of the first joint's placement parameters.

    LAPACK pivoting can group one of the first joint's parameters with a
    later joint (Staubli TX40: ``d_phiz_joint_1``). Renaming the first six
    base parameters then dropped an independent one. Built here by
    selecting the first joint's columns last, so it does not depend on the
    pivoting.
    """
    model = tiago_model
    cfg = _tiago_config(model, "full_params", [True] * 6)
    cfg["NbSample"] = 20
    names = list(get_fullparam_offset(list(model.names[1:])))
    R = calculate_identifiable_kinematics_model([], model, model.createData(), cfg)
    R_e, params_e = eliminate_non_dynaffect(R, dict.fromkeys(names, 0), tol_e=1e-6)
    first = params_e[0].removeprefix("d_px_")
    own = [f"{tpl}_{first}" for tpl in FULL_PARAMTPL]
    last = [i for i, n in enumerate(params_e) if n in own]
    order = [i for i in range(len(params_e)) if i not in last] + last
    P, rank = ordered_column_basis(R_e[:, order], tol=1e-6)
    idx = sorted(order[j] for j in P[:rank])
    rows = [params_e[i] for i in idx]
    assert not set(own) <= set(rows)  # the defect's precondition

    absorbed = rows_absorbed_by_base_frame(
        R, names, R_e[:, idx], rows, params_e, tol=1e-6
    )

    B = R[:, [names.index(n) for n in own]]
    rest = [i for i, n in zip(idx, rows) if n not in absorbed]
    assert len(absorbed) == len(BASE_TPL)
    # the base frame and the remaining parameters span the structure
    assert _rank(B, R_e[:, rest]) == rank
    # renaming the first six instead loses a direction
    assert _rank(B, R_e[:, idx[len(BASE_TPL) :]]) < rank


def test_add_base_name_renames_the_absorbed_rows():
    cfg = {
        "calib_model": "full_params",
        "param_name": ["k_RZ_a"] + [f"p{i}" for i in range(8)],
        "base_mapping_slice": (1, 9),
        "base_frame_absorbed_rows": ["p0", "p1", "p2", "p3", "p4", "p6"],
    }
    add_base_name(cfg)
    assert cfg["param_name"] == ["k_RZ_a"] + BASE_TPL[:5] + ["p5", BASE_TPL[5], "p7"]
    assert cfg["base_frame_row_names"] == ["p0", "p1", "p2", "p3", "p4", "p6"]


def test_add_base_name_refuses_an_unobserved_base_direction():
    cfg = {
        "calib_model": "full_params",
        "param_name": [f"p{i}" for i in range(8)],
        "base_mapping_slice": (0, 8),
        "base_frame_absorbed_rows": ["p0", "p1", "p2"],
    }
    with pytest.raises(ValueError, match="known_baseframe"):
        add_base_name(cfg)


@pytest.mark.parametrize("selection", ["lapack", "ordered"])
def test_full_params_base_frame_rows_are_recorded(tiago_model, selection):
    cfg = _tiago_config(tiago_model, "full_params", [True] * 3 + [False] * 3)
    cfg["NbSample"] = 20
    cfg["estimation"] = {"structural_selection": selection}
    names = _selected_parameters(tiago_model, cfg)
    rows = cfg["base_frame_row_names"]
    assert len(rows) == len(BASE_TPL)
    assert set(BASE_TPL) <= set(names)
    assert not set(rows) & set(names)
