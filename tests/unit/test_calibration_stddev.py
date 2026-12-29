"""Parameter standard errors from BaseCalibration.calc_stddev (#107).

``least_squares``' ``result.cost`` is ``0.5 * sum(fun**2)``; the residual
variance is ``sum(r**2) / (m - n)`` over the measurement residuals.
"""

from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from test_calibration_estimation import _calibrator

from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.tools._report_common import UNCERTAINTY_WARN_PCT
from figaroh.tools.report import _build_insights


def _bare(n_meas):
    calib = BaseCalibration.__new__(BaseCalibration)
    calib.calib_config = {"NbSample": n_meas, "calibration_index": 1}
    calib.PEE_measured = np.zeros(n_meas)
    return calib


def test_variance_uses_measurement_rows_only():
    rng = np.random.default_rng(0)
    m, n = 40, 3
    J_meas = rng.normal(size=(m, n))
    r_meas = rng.normal(scale=2e-3, size=m)
    reg_rows = np.sqrt(0.01) * np.eye(n)  # e.g. a subclass regulariser
    result = SimpleNamespace(
        x=np.ones(n),
        fun=np.concatenate([r_meas, 0.5 * np.ones(n)]),
        jac=np.vstack([J_meas, reg_rows]),
    )
    result.cost = 0.5 * np.sum(result.fun**2)
    calib = _bare(m)

    calib.calc_stddev(result)

    sigma_sq = np.sum(r_meas**2) / (m - n)
    expected = sigma_sq * np.linalg.pinv(result.jac.T @ result.jac)
    np.testing.assert_allclose(calib._C_param, expected, rtol=1e-12)
    np.testing.assert_allclose(calib.std_dev, np.sqrt(np.diag(expected)), rtol=1e-12)


def test_standard_errors_match_sampling_spread():
    """Linear model, known noise: reported SE ~ spread of the estimates."""
    rng = np.random.default_rng(1)
    m, n, sigma = 60, 4, 1.5e-3
    J = rng.normal(size=(m, n))
    x_true = np.array([0.02, -0.01, 0.005, 0.03])
    estimates, reported = [], []
    for _ in range(300):
        y = J @ x_true + rng.normal(scale=sigma, size=m)
        result = least_squares(lambda x: J @ x - y, np.zeros(n), method="lm")
        calib = _bare(m)
        calib.calc_stddev(result)
        estimates.append(result.x)
        reported.append(calib.std_dev)
    spread = np.std(estimates, axis=0)
    mean_reported = np.mean(reported, axis=0)
    np.testing.assert_allclose(mean_reported, spread, rtol=0.15)
    np.testing.assert_allclose(
        mean_reported, sigma * np.sqrt(np.diag(np.linalg.inv(J.T @ J))), rtol=0.05
    )
    assert np.all(np.array(calib.std_pctg) > 0)


def test_relative_uncertainty_is_in_percent():
    m = 40
    J = np.random.default_rng(2).normal(size=(m, 3))
    fun = np.random.default_rng(3).normal(scale=1e-3, size=m)
    result = SimpleNamespace(x=np.array([0.01, -2.0, 0.0]), fun=fun, jac=J)
    calib = _bare(m)
    calib.calc_stddev(result)
    std = np.array(calib.std_dev)
    np.testing.assert_allclose(calib.std_pctg[:2], 100 * std[:2] / [0.01, 2.0])
    # the ratio to a value of 0 is undefined, not 0 %
    assert np.isnan(calib.std_pctg[2])


def test_reports_flag_a_poorly_identified_parameter(tiago_model, capsys):
    calib = _calibrator(tiago_model, "full_params", {"method": "structural"})
    calib.create_param_list(calib.q_measured)
    calib.solve(enable_logging=False, report=False)
    names = calib.calib_config["param_name"]
    ratio = 100 * np.array(calib.std_dev) / np.abs(calib.LM_result.x)
    worst = int(np.argmax(ratio))
    assert ratio[worst] > UNCERTAINTY_WARN_PCT
    calib.print_quality_report()
    assert f"{ratio[worst]:.1f}%" in capsys.readouterr().out
    insights = _build_insights(calib.evaluation_metrics, None, names, None)
    count = int((ratio > UNCERTAINTY_WARN_PCT).sum())
    assert any(i["text"].startswith(f"{count} parameter(s) have") for i in insights)
