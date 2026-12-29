"""``save_results()`` after a real ``solve()`` (#352)."""

import logging

import numpy as np
import pandas as pd
import pytest
import yaml
from test_calibration_estimation import _calibrator

from figaroh.utils.results_manager import ResultsManager


@pytest.fixture
def calib(tiago_model):
    calib = _calibrator(tiago_model, "full_params", {"method": "structural"})
    calib.create_param_list(calib.q_measured)
    return calib


def test_solve_writes_the_results(calib, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calib.solve(enable_logging=False, report=False, save_results=True)
    written = {p.suffix for p in (tmp_path / "results").iterdir()}
    assert written == {".yaml", ".csv", ".npz"}


def test_saved_files_can_be_read(calib, tmp_path):
    calib.solve(enable_logging=False, report=False)
    saved = calib.save_results(output_dir=str(tmp_path))
    with open(saved["yaml"]) as f:
        data = yaml.safe_load(f)
    assert data["calibrated parameters names"] == calib.calib_config["param_name"]
    assert data["calibrated parameters values"] == calib.LM_result.x.tolist()
    residuals = calib.results_data["residuals"]
    table = pd.read_csv(saved["csv"])
    np.testing.assert_allclose(table["residuals_0"], residuals[:, 0])
    assert table["rmse"].dropna().tolist() == pytest.approx(
        [calib.results_data["rmse"]]
    )
    with np.load(saved["npz"], allow_pickle=True) as arrays:
        np.testing.assert_array_equal(arrays["residuals"], residuals)


def test_before_solve_nothing_is_written(calib, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert calib.save_results(output_dir=str(tmp_path)) is None
    assert "Run solve() first" in caplog.text
    assert not list(tmp_path.iterdir())


def test_identification_columns_of_different_lengths(tmp_path):
    results = {
        "task type": "identification",
        "base parameters values": np.array([1.0, 2.0]),
        "torque estimated": np.arange(5.0),
        "effort rmse": 0.1,
    }
    manager = ResultsManager("identification", "robot", results)
    table = pd.read_csv(manager.save_results(output_dir=str(tmp_path))["csv"])
    assert table.count().to_dict() == {
        "base parameters values": 2,
        "torque estimated": 5,
        "effort rmse": 1,
    }
