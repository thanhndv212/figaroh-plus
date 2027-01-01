# Copyright [2021-2027] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Report and parameter file of robots with closed loops (#299, step 4)."""

import re

import numpy as np
import pinocchio as pin
import pytest
import yaml
from test_closed_loop_fit import (
    POSE_STD,
    Bench,
    _at,
    _data,
    _frame,
    _solve,
    four_bar,
    parallelogram,
    platform,
    serial,
)

from figaroh.calibration._loop_solver import CLOSED, SINGULAR
from figaroh.tools.closed_loop_export import (
    build_closed_loop_parameters,
    export_closed_loop_parameters,
    load_closed_loop_parameters,
)
from figaroh.tools.report import _build_insights
from figaroh.tools.stages import record_stage
from figaroh.utils.error_handling import CalibrationError


@pytest.fixture(scope="module", params=[four_bar, parallelogram, serial, platform])
def solved(request, tmp_path_factory):
    bench = Bench(tmp_path_factory.mktemp("loops"), request.param())
    d = _data(bench)
    d.noisy = d.poses + d.rng.normal(0, POSE_STD, d.poses.shape)
    calib = bench.calibrator(
        bench.file(d.readings, d.noisy), bench.file(d.test, d.test_poses)
    )
    _solve(calib)
    return bench, d, calib


def test_closure_at_the_solution(solved):
    _, _, calib = solved
    closure = calib.evaluation_metrics["closed_loops"]
    names, x = calib.calib_config["param_name"], calib.var_
    # solved again on a corrected copy, without the cache of the fit
    model = calib._loop_kinematics.corrected_model(names, x)
    solver = calib._loop_solver
    nominal, data = solver.model, solver.data
    try:
        solver.model, solver.data = model, model.createData()
        closed = [solver.close(q) for q in calib.q_measured]
        quality = [solver.quality(q) for q in closed]
    finally:
        solver.model, solver.data = nominal, data
    ratio = [s for s, _ in quality]
    assert closure["smallest_regularity"] == pytest.approx(min(ratio), rel=1e-6)
    row = calib.loop_rows[int(np.argmin(ratio))]
    assert closure["smallest_regularity_row"] == row
    assert closure["other_assembly_rows"] == []
    assert 0 <= closure["worst_error"] < CLOSED
    assert closure["unit"] == "m"
    assert closure["worst_error_loop"] in closure["loops"]
    assert closure["rejected_steps"] == calib.rejected_loop_steps


def test_reports_show_the_loops_and_held_out_errors(solved, tmp_path, capsys):
    _, _, calib = solved
    calib.print_quality_report()
    terminal = capsys.readouterr().out
    with open(calib.export_html_report(str(tmp_path / "r.html"))) as f:
        page = f.read()
    for text in (terminal, page):
        assert re.search(r"Closed loops: \d+ closed at every posture", text)
        assert "trial steps rejected" in text
    assert "Condition:" in terminal
    assert "export_closed_loop_parameters" in page
    saved = calib.results_manager.save_results(
        output_dir=str(tmp_path), save_formats=["yaml"]
    )
    with open(saved["yaml"]) as f:
        assert "smallest_regularity" in f.read()
    # position and attitude on postures that were not fitted, before and after
    limits = {
        "position_rmse_mm": {"threshold": 0.5, "comparison": "max"},
        "orientation_rmse_deg": {"threshold": 0.1, "comparison": "max"},
    }
    assert calib.verify(thresholds=limits).passed
    metrics = calib._compute_validation_metrics()
    assert metrics["validation_source"] == "validation_data"
    n = len(metrics["residuals_nominal"]) // 6
    for part in (slice(0, 3 * n), slice(3 * n, None)):
        before, after = (
            np.linalg.norm(np.asarray(metrics[f"residuals_{k}"]).ravel()[part])
            for k in ("nominal", "calibrated")
        )
        assert after < before


def test_the_parameter_file_reproduces_the_fit(solved, tmp_path):
    bench, d, calib = solved
    path = export_closed_loop_parameters(calib, tmp_path / "p.yaml")
    names, x = calib.calib_config["param_name"], np.asarray(calib.var_)
    model = load_closed_loop_parameters(path, bench.mech.model)
    # postures that were not fitted, with only the measurement setup applied
    _, q = bench.postures(10, np.random.default_rng(11))
    expected = calib._loop_kinematics.pose_vectors(names, x, q)
    with open(path) as f:
        data = yaml.safe_load(f)
    setup = data["measurement_frames"]
    assert set(setup) == set(calib.metrology_frames())
    nominal = bench.mech.model
    try:
        bench.mech.model = model
        found = bench.poses(list(setup), [v["value"] for v in setup.values()], q)
    finally:
        bench.mech.model = nominal
    np.testing.assert_allclose(found, expected, atol=1e-10)
    # complete placements: loading twice changes nothing
    again = load_closed_loop_parameters(path, model)
    for a, b in zip(again.jointPlacements, model.jointPlacements):
        np.testing.assert_allclose(a.homogeneous, b.homogeneous, atol=1e-14)

    values = {**data["geometric_errors"], **setup}
    assert {n: v["value"] for n, v in values.items()} == dict(zip(names, x))
    assert [values[n]["std_dev"] for n in names] == list(map(float, calib.std_dev))
    for name, v in values.items():
        assert v["unit"] == ("rad" if "phi" in name else "m")
    everything = {*data["geometric_errors"], *data["not_estimated"]}
    assert everything == set(calib._loop_kinematics.places)
    table = data["closed_loops"]
    assert table["loops"] == bench.mech.table["loops"]
    assert table["measured_joints"] == bench.mech.active
    assert data["fit"]["condition_number"] > 0


def test_the_file_covers_what_was_not_fitted(tmp_path):
    bench = Bench(tmp_path, platform())  # its parameters are listed
    d = _data(bench)
    calib = bench.calibrator(bench.file(d.readings, d.poses))
    _solve(calib)
    path = export_closed_loop_parameters(calib, tmp_path / "p.yaml")
    other = bench.mech.model.copy()
    other.jointPlacements[other.getJointId("ry0")] = _at(0.1, 0, 0)
    other.frames[other.getFrameId("marker")].placement = _at(0.1, 0, 0)
    a = load_closed_loop_parameters(path, other)
    b = load_closed_loop_parameters(path, bench.mech.model)
    for i in range(a.njoints):
        assert a.jointPlacements[i].isApprox(b.jointPlacements[i])
    for i in range(a.nframes):
        assert a.frames[i].placement.isApprox(b.frames[i].placement)


def test_files_and_robots_that_do_not_match(tmp_path):
    bench = Bench(tmp_path, four_bar())
    d = _data(bench)
    calib = bench.calibrator(bench.file(d.readings, d.poses))
    calib.initialize()
    with pytest.raises(CalibrationError, match="solve"):
        build_closed_loop_parameters(calib)
    calib.solve(enable_logging=False, report=False)
    path = export_closed_loop_parameters(calib, tmp_path / "p.yaml")
    with pytest.raises(ValueError, match="no joint crank.*no frame marker"):
        load_closed_loop_parameters(path, pin.Model())
    moved = pin.Model()
    for j, parent in (("crank", 0), ("coupler", 0), ("rocker", 0)):
        moved.addJoint(parent, pin.JointModelRZ(), pin.SE3.Identity(), j)
    _frame(moved, "rocker_tip", "rocker", _at(0, 0, 0))
    _frame(moved, "coupler_tip", "coupler", _at(0, 0, 0))
    _frame(moved, "marker", "coupler", _at(0, 0, 0))
    with pytest.raises(ValueError, match="joint coupler is on joint universe"):
        load_closed_loop_parameters(path, moved)
    with open(path) as f:
        data = yaml.safe_load(f)
    for change, message in (({"format": "x"}, "is not a"), ({"version": 9}, "version")):
        wrong = tmp_path / "wrong.yaml"
        wrong.write_text(yaml.safe_dump({**data, **change}))
        with pytest.raises(ValueError, match=message):
            load_closed_loop_parameters(wrong, bench.mech.model)

    record_stage(calib, "fit", "failed", "stopped early")
    with pytest.raises(CalibrationError, match="allow_failed_fit"):
        export_closed_loop_parameters(calib, tmp_path / "failed.yaml")
    assert not (tmp_path / "failed.yaml").exists()
    assert export_closed_loop_parameters(
        calib, tmp_path / "failed.yaml", allow_failed_fit=True
    )


def test_open_chains_are_sent_to_the_urdf():
    class Open:
        _loop_kinematics = None

    with pytest.raises(CalibrationError, match="URDF"):
        build_closed_loop_parameters(Open())


def test_insights_name_the_rows():
    closure = {
        "other_assembly_rows": [],
        "smallest_regularity": SINGULAR / 2,
        "smallest_regularity_row": 7,
        "nearly_singular": SINGULAR,
    }

    def text(**change):
        found = _build_insights({"closed_loops": {**closure, **change}}, 10, [], None)
        return " ".join(i["text"] for i in found)

    assert "row 7 is nearly singular" in text()
    assert "[3]" in text(other_assembly_rows=[3])
    assert "singular" not in text(smallest_regularity=0.9)
