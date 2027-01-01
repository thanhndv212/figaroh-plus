"""Calibration fits behave the same with every supported SciPy (#361)."""

import numpy as np
import pytest
import test_calibration_compliance_methods as compliance
from scipy.optimize import least_squares

from figaroh.calibration import estimation


def _problem(x):
    """60 residuals of 30 parameters of very different size."""
    t = np.linspace(0.0, 1.0, 60)[:, None]
    basis = np.cos(np.pi * np.arange(30) * t) * np.logspace(0, 3, 30)
    target = np.sin(5.0 * t[:, 0])
    y = basis @ x
    return y + 0.1 * y**2 - target


def test_the_limit_does_not_count_the_jacobian():
    """20 evaluations are enough, though one Jacobian alone takes 30 calls."""
    fit = estimation.least_squares_numeric(_problem, np.zeros(30), "lm", 20)
    assert fit.success and fit.nfev < 20
    stopped = estimation.least_squares_numeric(_problem, np.zeros(30), "lm", 2)
    assert stopped.status == 0


def test_old_scipy_gets_the_same_fit_as_the_current_one(monkeypatch):
    """The replacement Jacobian takes the same steps as SciPy's own."""
    monkeypatch.setattr(estimation, "_OLD_LM", True)
    got = estimation.least_squares_numeric(_problem, np.zeros(30), "lm", 100)
    exact = least_squares(
        _problem, np.zeros(30), jac="3-point", x_scale="jac", xtol=1e-14, ftol=1e-14
    )
    assert got.success
    np.testing.assert_allclose(got.fun, exact.fun, atol=1e-6)


@pytest.mark.parametrize("method", ["excitation", "map"])
def test_a_calibration_takes_few_evaluations(tiago_model, method):
    """These fits took up to more than 1000 evaluations before SciPy 1.16."""
    calib = compliance._calibrator(
        tiago_model, compliance._est(method), noise=compliance.NOISE
    )
    fit = compliance._solve(calib).LM_result
    assert fit.success and fit.nfev <= 10
