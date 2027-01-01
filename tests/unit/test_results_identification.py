"""The result of an identification predicts the measured efforts (#302)."""

import dataclasses
import json

import numpy as np
import pinocchio as pin
import pytest

from test_data_contract_wiring import _Ident, _trajectory
from test_estimate_selection import _break_solver, _run

from figaroh.results import ResultError, read_result, result_schema, write_result
from figaroh.tools.run_archive import archive_run

jsonschema = pytest.importorskip("jsonschema")


@pytest.fixture(scope="module")
def model():
    return pin.buildSampleModelManipulator()


@pytest.fixture(scope="module")
def traj(model):
    clean = _trajectory(model)
    noise = np.random.default_rng(4).normal(0, 0.05, clean.effort.shape)
    return dataclasses.replace(clean, effort=clean.effort + noise)


def _through_file(result, tmp_path):
    path = write_result(result, tmp_path / "result.json")
    with open(path, encoding="utf-8") as f:
        jsonschema.validate(json.load(f), result_schema())
    back = read_result(path, allow_invalid=True)
    assert back == result
    return back


@pytest.mark.parametrize("wls", [False, True])
def test_base_parameters(model, traj, tmp_path, wls):
    ident = _Ident(model)
    ident.trajectory_to_return = traj
    ident.initialize()
    ident.solve(decimate=False, plotting=False, report=False, wls=wls)
    result = _through_file(ident.estimation_result(), tmp_path)
    assert [p.name for p in result.parameters] == list(ident.params_base)
    assert [p.estimate for p in result.parameters] == list(ident.phi_base)
    kind = "weighted_least_squares" if wls else "least_squares"
    assert result.covariance.kind == kind
    # the existing keys are percentages with two decimals
    key = "wls_std_deviations" if wls else "std dev of estimated param"
    percent = [100 * p.std / abs(p.estimate) for p in result.parameters]
    np.testing.assert_allclose(percent, ident.result[key], rtol=1e-9, atol=0.00501)


def test_the_combinations_give_the_nominal_values(model, traj):
    """The terms applied to the inertias of the model, read independently."""
    result = _run(model, traj).estimation_result()
    order = ["m", "mx", "my", "mz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz"]
    standard = {
        f"{key}_{model.names[j]}": value
        for j in range(1, model.njoints)
        for key, value in zip(order, model.inertias[j].toDynamicParameters())
    }
    combined = {c.name: c.terms for c in result.redundancy.combinations}
    assert set(combined) == {p.name for p in result.parameters}
    for p in result.parameters:
        total = sum(c * standard[n] for n, c in combined[p.name])
        assert p.nominal == pytest.approx(total, abs=1e-9)


def test_physical_fit_accepted_and_rejected(model, traj, tmp_path, monkeypatch):
    pytest.importorskip("picos")
    ident = _run(model, traj, select_stage="physical_fit")
    result = _through_file(ident.estimation_result(), tmp_path)
    assert result.valid and result.method.stage == "physical_fit"
    assert result.covariance is None and "not propagated" in result.covariance_reason
    values = dict(zip(ident.selected.names, ident.selected.values))
    assert {p.name: p.estimate for p in result.parameters} == pytest.approx(values)

    _break_solver(monkeypatch)
    ident = _run(model, traj, select_stage="physical_fit")
    result = _through_file(ident.estimation_result(), tmp_path)
    assert result.status == "rejected" and result.status_reason
    assert all(p.estimate is None for p in result.parameters if p.state == "estimated")
    assert any(p.state == "estimated" for p in result.parameters)


@pytest.mark.parametrize("method, covered", [("ridge", False), ("qr", True)])
def test_custom_solver(model, traj, method, covered):
    ident = _Ident(model)
    ident.trajectory_to_return = traj
    ident.initialize()
    options = {"alpha": 1e-6} if method == "ridge" else {}
    ident.solve_with_custom_solver(method=method, decimate=False, **options)
    result = ident.estimation_result()
    assert result.method.name == method
    assert (result.covariance is not None) == covered
    if not covered:
        assert "ridge" in result.covariance_reason


def test_custom_parameters_need_a_unit(model, traj):
    ident = _run(model, traj)
    entry = {"values": [0.0] * model.nv, "per_joint": True}
    ident.identif_config.update(
        has_custom_parameters=True, custom_parameters={"drag": entry}
    )
    joint = model.names[1]
    with pytest.raises(
        ResultError, match=rf"drag_{joint}.*custom_parameters\.drag\.unit"
    ):
        ident.estimation_result()
    entry["unit"] = "N·m·s²/rad²"
    assert ident.estimation_result().valid


def test_units_follow_the_joint_type():
    from types import SimpleNamespace

    from figaroh.results._identification import _Meanings

    m = pin.Model()
    for name, joint in (("turn", pin.JointModelRZ()), ("slide", pin.JointModelPZ())):
        m.addJoint(0, joint, pin.SE3.Identity(), name)
    ident = SimpleNamespace(model=m, identif_config={}, result_parameters=lambda: {})
    known = _Meanings(ident)
    units = {
        "Ia": ("kg·m²", "kg"),
        "fv": ("N·m·s/rad", "N·s/m"),
        "fs": ("N·m", "N"),
        "off": ("N·m", "N"),
        "mx": ("kg·m", "kg·m"),
    }
    for key, (turn, slide) in units.items():
        assert known[f"{key}_turn"].unit == turn
        assert known[f"{key}_slide"].unit == slide
    with pytest.raises(ResultError, match="stiction_turn"):
        known["stiction_turn"]


def test_before_solve(model):
    with pytest.raises(ResultError, match="solve"):
        _Ident(model).estimation_result()


def test_archive_adds_the_file_and_changes_no_other(model, traj, tmp_path, monkeypatch):
    ident = _run(model, traj)

    def archive(name):
        run_dir = tmp_path / name / "asset" / "identification" / "run"
        run_dir.mkdir(parents=True)
        archive_run(ident, run_dir)
        return run_dir

    new = archive("new")
    assert read_result(new / "result.json") == ident.estimation_result()

    def refuse(*args):
        raise ResultError("no unit")

    monkeypatch.setattr(type(ident), "estimation_result", refuse)
    # visible without any logging configuration, and kept in the archive
    with pytest.warns(UserWarning, match="result.json not written: no unit"):
        old = archive("old")
    reasons = [
        json.loads((tmp_path / name / "index.jsonl").read_text())["no_result_file"]
        for name in ("new", "old")
    ]
    assert reasons == [None, "no unit"]
    names = {p.name for p in old.iterdir()}
    assert {p.name for p in new.iterdir()} == names | {"result.json"}
    for name in ("parameters.csv", "stages.json"):
        assert (new / name).read_bytes() == (old / name).read_bytes()
