"""physical_fit.mass_ratio_bounds from config, and mass plausibility (#237, Q2.6)."""

import logging

import numpy as np
import pytest

try:
    import pinocchio as pin
except ImportError:
    pytest.skip("Pinocchio not available", allow_module_level=True)

from test_data_contract_wiring import _trajectory  # noqa: E402
from test_estimate_selection import _run  # noqa: E402

from figaroh.identification import physical_fit as pf  # noqa: E402
from figaroh.identification import selection  # noqa: E402
from figaroh.identification.config import (  # noqa: E402
    PHYSICAL_FIT_DEFAULTS,
    _extract_selection_config,
)

RTOL = pf.MASS_RATIO_RTOL
# Excludes the prior (the data's truth), so lower bounds must become active.
BOUNDS = [1.2, 3.0]


@pytest.fixture(scope="module")
def model():
    return pin.buildSampleModelManipulator()


@pytest.fixture(scope="module")
def traj(model):
    return _trajectory(model)


def _parse(pf_cfg):
    out = {}
    _extract_selection_config(out, {"physical_fit": pf_cfg})
    return out["physical_fit"]


# ── config ──


def test_default_is_no_bounds():
    assert PHYSICAL_FIT_DEFAULTS["mass_ratio_bounds"] is None
    assert _parse({"enabled": True})["mass_ratio_bounds"] is None


@pytest.mark.parametrize("method", ["direct", "log_cholesky"])
def test_bounds_are_parsed_for_both_methods(method):
    out = _parse({"method": method, "mass_ratio_bounds": [0.5, 3]})
    assert out["mass_ratio_bounds"] == (0.5, 3.0)


@pytest.mark.parametrize(
    "value",
    [[2.0, 1.0], [-0.1, 2.0], [1.0], "0.5,2", [float("nan"), 2.0], [0.5, np.inf]],
)
def test_bad_bounds_fail_clearly(value):
    with pytest.raises(ValueError, match="mass_ratio_bounds"):
        _parse({"mass_ratio_bounds": value})
    with pytest.raises(ValueError, match="mass_ratio_bounds"):
        pf.PhysicalPolicy(mass_ratio_bounds=value)


# ── links without a nominal mass ──


def _problem(model, prior, bounds):
    joints = list(model.names[1:])
    names = [f"{k}_{j}" for j in joints for k in pf._INERTIAL_KEYS]
    Y = np.eye(len(names))
    return pf.build_problem(
        Y,
        Y @ prior,
        names,
        joints,
        prior=prior,
        policy=pf.PhysicalPolicy(mass_ratio_bounds=bounds),
    )


def test_link_without_nominal_mass_gets_no_ratio(model):
    prior = np.concatenate(
        [inertia.toDynamicParameters() for inertia in model.inertias[1:]]
    )
    prior[0] = 0.0  # first link: no nominal mass, so no ratio
    p = _problem(model, prior, (0.5, 2.0))
    idx = pf._link_indices(p)
    first, second = list(idx)[:2]
    assert pf.link_mass_bounds(p, idx[first]) is None
    m0 = prior[idx[second]["m"]]
    assert pf.link_mass_bounds(p, idx[second]) == pytest.approx((0.5 * m0, 2.0 * m0))

    theta = prior.copy()
    theta[idx[second]["m"]] = 0.5 * m0  # on its lower bound
    rep = pf.mass_plausibility(p, theta)
    assert rep["per_link"][first]["ratio"] is None
    assert rep["per_link"][first]["bound"] is None
    assert rep["per_link"][second]["ratio"] == pytest.approx(0.5)
    assert rep["per_link"][second]["bound"] == "lower"
    assert rep["active_bounds"] == [second]
    assert rep["window"] == [0.5, 2.0] and rep["window_source"] == "mass_ratio_bounds"


def test_default_window_flags_and_logs_implausible_masses(model, caplog):
    prior = np.concatenate(
        [inertia.toDynamicParameters() for inertia in model.inertias[1:]]
    )
    p = _problem(model, prior, None)
    idx = pf._link_indices(p)
    heavy = list(idx)[2]
    theta = prior.copy()
    theta[idx[heavy]["m"]] *= 49.0  # the TIAGo arm_3 case
    rep = pf.mass_plausibility(p, theta)
    assert rep["window_source"] == "default"
    assert rep["window"] == list(pf.MASS_PLAUSIBILITY_WINDOW)
    assert rep["implausible_links"] == [heavy]
    assert rep["active_bounds"] == []
    with caplog.at_level(logging.WARNING, logger="figaroh.identification.selection"):
        selection._log_implausible_masses(rep)
    assert heavy in caplog.text and "49" in caplog.text


# ── through the workflow ──


@pytest.mark.parametrize("method", ["direct", "log_cholesky"])
def test_bounds_reach_the_fit_and_hold(model, traj, method):
    pytest.importorskip("picos")
    ident = _run(
        model,
        traj,
        select_stage="physical_fit",
        physical_fit={"method": method, "mass_ratio_bounds": BOUNDS},
    )
    info = ident.result["physical_fit"]
    assert info["status"] == "accepted"
    assert info["mass_ratio_bounds"] == BOUNDS
    assert ident._physical_fit["record"].notes["mass_ratio_bounds"] == BOUNDS
    if method == "log_cholesky":
        assert info["log_cholesky"]["branch"] == "boundary"
    plaus = info["mass_plausibility"]
    assert plaus["window"] == BOUNDS and plaus["implausible_links"] == []
    assert plaus["active_bounds"]
    for link, row in plaus["per_link"].items():
        assert BOUNDS[0] * (1 - RTOL) <= row["ratio"] <= BOUNDS[1] * (1 + RTOL), link


def test_default_behaviour_is_unchanged(model, traj):
    pytest.importorskip("picos")
    implicit = _run(model, traj, select_stage="physical_fit")
    explicit = _run(
        model,
        traj,
        select_stage="physical_fit",
        physical_fit={"mass_ratio_bounds": None},
    )
    np.testing.assert_array_equal(
        implicit._physical_fit["record"].theta, explicit._physical_fit["record"].theta
    )
    info = implicit.result["physical_fit"]
    assert info["mass_ratio_bounds"] is None
    assert info["mass_plausibility"]["window_source"] == "default"
    assert info["mass_plausibility"]["active_bounds"] == []


@pytest.fixture(scope="module")
def bounded(model, traj):
    pytest.importorskip("picos")
    return _run(
        model,
        traj,
        select_stage="physical_fit",
        physical_fit={"mass_ratio_bounds": BOUNDS},
    )


def test_text_and_html_reports_show_ratios(bounded, capsys):
    from figaroh.tools.identification_report import generate_identification_report

    bounded.print_quality_report()
    text = capsys.readouterr().out
    assert "mass ratio to nominal" in text and "bound active" in text
    html = generate_identification_report(bounded)
    assert "Mass plausibility" in html and "lower bound" in html


def test_verification_does_not_judge_plausibility(bounded):
    # Decision (#237): plausibility is reported, not a verification gate.
    # The physical stage stays the feasibility verdict.
    before = bounded.verify(scope="execution")
    plaus = bounded.result["physical_fit"]["mass_plausibility"]
    saved = list(plaus["implausible_links"])
    plaus["implausible_links"] = list(plaus["per_link"])
    try:
        after = bounded.verify(scope="execution")
    finally:
        plaus["implausible_links"] = saved
    assert after.status == before.status and after.stages == before.stages
    assert [c.name for c in after.checks] == [c.name for c in before.checks]
    assert not any("mass" in c.name for c in after.checks)
