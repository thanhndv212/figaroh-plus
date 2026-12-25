"""Calibration outlier exclusion (#98, attitude errors #296).

Samples whose position error exceeds ``outlier_eps`` (metres, from
``parameters.outlier_threshold``) are excluded and the rest refitted; the
evaluation covers the kept samples and names the excluded ones. With
``parameters.outlier_threshold_rotation`` (radians) a wrong attitude excludes a
sample too.
"""

from types import MethodType

import numpy as np
import pytest

try:
    import pinocchio as pin  # noqa: F401
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from test_calibration_estimation import _calibrator
from test_calibration_sessions import NOISE, _blank, _joint_errors, _labels, _measure

from figaroh.calibration.config import _extract_calibration_params
from figaroh.tools.provenance import collect_run_provenance
from figaroh.tools.report import generate_calibration_report
from figaroh.utils.error_handling import CalibrationError, ConfigurationError

OUTLIER = 7


def _with_outlier(model, threshold):
    calib = _calibrator(model, "joint_offset", {}, n=30)
    n = calib.calib_config["NbSample"]
    calib.PEE_measured[0 * n + OUTLIER] += 0.10  # 10 cm on x
    calib.calib_config["outlier_eps"] = threshold
    calib.create_param_list()
    return calib


def test_gross_outlier_is_excluded_and_refitted(tiago_model):
    calib = _with_outlier(tiago_model, 0.02)
    result, excluded = calib.solve_optimisation()
    assert excluded == [OUTLIER]

    evaluation = calib._evaluate_solution(result, excluded)
    assert evaluation["excluded_samples"] == [OUTLIER]
    assert evaluation["excluded_sample_errors"][0] > 0.05
    assert evaluation["outlier_threshold"] == 0.02
    assert evaluation["n_outliers"] == 1
    # the kept samples fit to the noise level (0.2 mm per component)
    assert evaluation["rmse"] < 1e-3
    # the excluded sample's rows are zero and do not count as observations
    n_meas = len(calib.PEE_measured)
    assert calib.residual_dof == n_meas - 3 - len(result.x)


def test_without_threshold_the_outlier_stays_in_the_fit(tiago_model):
    calib = _with_outlier(tiago_model, None)
    result, excluded = calib.solve_optimisation()
    assert excluded == []
    evaluation = calib._evaluate_solution(result, excluded)
    assert evaluation["excluded_samples"] == []
    assert evaluation["rmse"] > 5e-3  # the 10 cm error dominates


def test_explicit_threshold_overrides_config(tiago_model):
    calib = _with_outlier(tiago_model, None)
    _, excluded = calib.solve_optimisation(outlier_threshold=0.02)
    assert excluded == [OUTLIER]


def test_clean_data_excludes_nothing(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {}, n=30)
    calib.calib_config["outlier_eps"] = 0.02
    calib.create_param_list()
    _, excluded = calib.solve_optimisation()
    assert excluded == []


def test_one_fit_cannot_exclude(tiago_model):
    calib = _with_outlier(tiago_model, 0.02)
    _, excluded = calib.solve_optimisation(max_iterations=1)
    assert excluded == []


def test_position_errors_use_position_components_of_every_marker(tiago_model):
    calib = _calibrator(tiago_model, "joint_offset", {}, n=4)
    cfg = calib.calib_config
    # contact-like: z, roll, pitch measured; two markers
    cfg["measurability"] = [False, False, True, True, True, False]
    residuals = np.zeros((2, 3, 4))
    residuals[0, 1, 2] = 1.0  # roll of sample 2: not a position
    residuals[1, 0, 3] = 0.03  # z of sample 3, second marker
    calib.PEE_measured = residuals.ravel()
    errors = calib._sample_position_errors(residuals.ravel())
    np.testing.assert_allclose(errors, [0.0, 0.0, 0.0, 0.03])
    rows = calib._sample_rows([3])
    assert list(rows) == [3, 7, 11, 15, 19, 23]

    cfg["measurability"] = [False, False, False, True, True, True]
    assert calib._sample_position_errors(np.zeros(12)) is None


# ── attitude errors (#296) ──────────────────────────────────────

WRONG = [3, 8]
TWO_DEG = np.radians(2.0)
ATTITUDE_ONLY = [False] * 3 + [True] * 3


def _residuals(self, var):
    """The library's residual: ``_blank``'s class assumes six components."""
    return self._compute_logmap_residuals(
        self.PEE_measured, self.get_pose_from_measure(var)
    )


def _poses(model, wrong_deg=0.0, threshold=TWO_DEG, measured=None, n=20, seed=0):
    """Simulated 6D poses; samples ``WRONG`` have only their attitude wrong."""
    calib = _blank(model, None, [], _labels(A=n), "joint_offset")
    calib.cost_function = MethodType(_residuals, calib)
    cfg = calib.calib_config
    _measure(calib, _joint_errors(calib), NOISE)
    poses = calib.PEE_measured.reshape(6, n)
    rng = np.random.default_rng(seed)
    for s in WRONG:
        axis = rng.normal(size=3)
        turn = pin.exp3(axis / np.linalg.norm(axis) * np.radians(wrong_deg))
        R = pin.rpy.rpyToMatrix(poses[3:, s])
        poses[3:, s] = pin.rpy.matrixToRpy(R @ turn)
    if measured is not None:
        cfg["measurability"] = list(measured)
        cfg["calibration_index"] = sum(measured)
        calib.PEE_measured = poses[np.flatnonzero(measured)].ravel()
    if threshold is not None:
        cfg["outlier_eps_rotation"] = threshold
    calib.create_param_list()
    return calib


def _solved(calib, **kwargs):
    calib.solve(plotting=False, enable_logging=False, report=False, **kwargs)
    return calib


@pytest.mark.parametrize("measured", [None, ATTITUDE_ONLY], ids=["6D", "attitude"])
@pytest.mark.parametrize("wrong_deg", [5.0, 20.0, 60.0])
def test_only_the_wrong_attitudes_are_excluded(tiago_model, wrong_deg, measured):
    """Including errors large enough to bend the first fit for every sample."""
    calib = _solved(_poses(tiago_model, wrong_deg, measured=measured))
    assert calib.outlier_indices == WRONG
    evaluation = calib.evaluation_metrics
    assert evaluation["excluded_sample_reasons"] == ["attitude"] * 2
    np.testing.assert_allclose(
        np.degrees(evaluation["excluded_sample_rotation_errors"]), wrong_deg, atol=0.2
    )
    assert evaluation["outlier_threshold_rotation"] == TWO_DEG


def test_position_and_attitude_outliers_are_told_apart(tiago_model):
    calib = _poses(tiago_model, 20.0)
    poses = calib.PEE_measured.reshape(6, -1)
    poses[0, 5] += 0.3  # position only
    poses[1, 8] += 0.3  # both
    _solved(calib, max_iterations=5)
    assert calib.outlier_indices == [3, 5, 8]
    assert calib.evaluation_metrics["excluded_sample_reasons"] == [
        "attitude",
        "position",
        "position and attitude",
    ]


def test_attitude_error_is_the_angle_of_the_worst_marker(tiago_model):
    calib = _poses(tiago_model, n=20)
    residuals = np.zeros((2, 6, 20))
    residuals[0, 3:, 2] = [0.03, 0.0, 0.04]  # an angle of 0.05
    residuals[1, 4, 2] = 0.02
    residuals[1, 5, 7] = 0.06
    residuals[0, 0, 9] = 1.0  # a position
    errors = calib._sample_attitude_errors(residuals.ravel())
    np.testing.assert_allclose(errors[[2, 7, 9]], [0.05, 0.06, 0.0])


def test_position_exclusion_is_unchanged_without_a_wrong_attitude(tiago_model):
    """Every sample above the position threshold goes at once, as before."""
    calib = _poses(tiago_model)
    residuals = np.zeros((6, 20))
    residuals[0, [1, 4]] = [0.06, 0.9]
    args = (residuals.ravel(), 0.05, TWO_DEG)
    assert calib._samples_to_exclude(*args, []) == ([1, 4], [1, 4])
    assert calib._samples_to_exclude(*args, [4]) == ([1], [1])
    residuals[3, 7] = np.radians(60.0)
    # 0.06/0.05 is far below 60/2: judged again after the next fit
    assert calib._samples_to_exclude(residuals.ravel(), 0.05, TWO_DEG, []) == (
        [4, 7],
        [1, 4, 7],
    )


def test_samples_left_over_are_reported(tiago_model, caplog):
    calib = _solved(_poses(tiago_model, 20.0), max_iterations=1)
    assert calib.outlier_indices == []
    assert "Raise max_iterations" in caplog.text
    assert "attitude error >" in caplog.text


def test_without_the_key_nothing_changes(tiago_model):
    """A null key, and one that no sample exceeds, equal to the last bit."""
    results = {}
    for name, threshold in (("unset", None), ("wide", 3.0)):
        calib = _poses(tiago_model, 5.0, threshold=threshold)
        calib.PEE_measured[5] += 0.3
        results[name] = _solved(calib)
    unset, wide = results["unset"], results["wide"]
    assert unset.outlier_indices == wide.outlier_indices == [5]
    assert np.array_equal(unset.LM_result.x, wide.LM_result.x)
    added = set(wide.evaluation_metrics) - set(unset.evaluation_metrics)
    assert added == {
        "outlier_threshold_rotation",
        "excluded_sample_rotation_errors",
        "excluded_sample_reasons",
    }


def test_reports_list_reason_and_degrees(tiago_model, capsys):
    calib = _solved(_poses(tiago_model, 20.0))
    values = collect_run_provenance(calib, "calibration")["config"]["values"]
    assert values["outlier_eps_rotation"] == TWO_DEG
    calib.print_quality_report()
    text = capsys.readouterr().out
    assert "attitude error > 2.00 deg" in text
    errors = np.degrees(calib.evaluation_metrics["excluded_sample_rotation_errors"])
    html = generate_calibration_report(calib)
    assert "<h2>Excluded samples</h2>" in html
    for sample, error in zip(WRONG, errors):
        assert f"#{sample}: attitude (" in text
        assert f"{error:.2f} deg)" in text
        assert f"{error:.2f} deg</td>" in html


@pytest.mark.parametrize("value", [0, -0.1, 5.0, True, "2 deg", float("nan")])
def test_threshold_must_be_an_angle_in_radians(tiago_model, value):
    with pytest.raises(ConfigurationError, match="radians between 0 and pi"):
        _parse(tiago_model, value, [True] * 6)


@pytest.mark.parametrize("rotation", [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
def test_threshold_needs_all_rotation_components(tiago_model, rotation):
    measured = [True] * 3 + [bool(m) for m in rotation]
    with pytest.raises(ConfigurationError, match=f"got {sum(rotation)}: the angle"):
        _parse(tiago_model, 0.03, measured)
    # also when a robot class changes the components after parsing
    calib = _poses(tiago_model)
    calib.calib_config["measurability"] = measured
    with pytest.raises(CalibrationError, match="all three rotation components"):
        calib.solve_optimisation(np.zeros(len(calib.calib_config["param_name"])))


def test_threshold_is_read_from_the_configuration(tiago_model):
    assert _parse(tiago_model, 0.03, [True] * 6)["outlier_eps_rotation"] == 0.03
    for unset in ({}, {"outlier_threshold_rotation": None}):
        cfg = {"measurability": [True] * 3 + [False] * 3}
        _extract_calibration_params(cfg, None, unset)
        assert "outlier_eps_rotation" not in cfg


def _parse(model, value, measured):
    cfg = {"measurability": measured}
    _extract_calibration_params(cfg, None, {"outlier_threshold_rotation": value})
    return cfg
