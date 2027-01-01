"""Measurement noise in m and rad: ``estimation.measurement_noise`` (#370)."""

import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")

from figaroh.calibration import BaseCalibration, calibrate, estimation  # noqa: E402
from figaroh.calibration.script import _ScriptCalibration  # noqa: E402
from figaroh.data import PoseObservations  # noqa: E402
from figaroh.utils.error_handling import CalibrationError  # noqa: E402

from test_script_api import (  # noqa: E402
    BASE,
    POINT,
    _offsets,
    _robot,
    _settings,
    _tool_poses,
)

NOISE = {"position": 5e-4, "orientation": 3e-3}
METHODS = ["structural", "excitation", "map", "map_cv", "cv_subset"]


@pytest.fixture(scope="module")
def poses():
    """Full poses of a marker, with the noise of NOISE."""
    model = pin.buildSampleModelManipulator()
    rng = np.random.default_rng(3)
    q = rng.uniform(-1.5, 1.5, (30, model.nq))
    marker = pin.SE3(np.eye(3), POINT)
    values = np.empty((len(q), 1, 6))
    for row, tool in zip(values, _tool_poses(model, q + _offsets(model))):
        pose = BASE * tool * marker
        turn = pin.exp3(rng.normal(0, NOISE["orientation"], 3))
        row[0, :3] = pose.translation + rng.normal(0, NOISE["position"], 3)
        row[0, 3:] = pin.rpy.matrixToRpy(pose.rotation @ turn)
    return PoseObservations(
        joint_names=list(model.names)[1:],
        q=q,
        values=values,
        point_names=("1",),
        measurability=[[1] * 6],
    )


def _pose_settings(**est):
    settings = _settings(_robot().model, **est)
    marker = settings["tasks"]["calibration"]["measurements"]["markers"][0]
    marker["measurable_dof"] = [True] * 6
    return settings


def _solve(poses, weights, declared=True, **est):
    """Fit with a cost function that weights m and rad by ``weights``."""

    class Weighted(_ScriptCalibration):
        residual_weights = weights if declared else None
        _declared_residual_weights = BaseCalibration._declared_residual_weights

        def cost_function(self, var):
            raw = self._default_cost(var)
            return self.apply_measurement_weighting(
                raw, *(w / d for w, d in zip(weights, self._default_weights()))
            )

    calib = Weighted(_robot(), poses, _pose_settings(**est))
    calib.initialize()
    calib.solve(enable_logging=False, report=False)
    return calib.estimation_result()


def _values(result):
    assert result.valid
    fitted = [p for p in result.parameters if p.state == "estimated"]
    assert fitted
    return (
        [p.name for p in fitted],
        np.array([p.estimate for p in fitted]),
        np.array([p.std for p in fitted]),
    )


@pytest.mark.parametrize("method", METHODS)
def test_the_weights_of_the_cost_function_do_not_matter(poses, method):
    est = {"method": method, "measurement_noise": NOISE}
    names, x, std = _values(calibrate(_robot(), poses, _pose_settings(**est)))
    for weights in [(1.0, 1.0), (1.0, 0.5)]:
        other, y, other_std = _values(_solve(poses, weights, **est))
        assert other == names
        # the solver stops at a relative tolerance, far below the noise
        assert np.max(np.abs(y - x) / std) < 1e-3
        np.testing.assert_allclose(other_std, std, rtol=1e-3)


def test_it_is_noise_std_in_other_units(poses):
    """The default weights are 1 / 0.001 m and 1 / 0.01 rad."""
    physical = calibrate(
        _robot(), poses, _pose_settings(method="map", measurement_noise=NOISE)
    )
    relative = calibrate(
        _robot(), poses, _pose_settings(method="map", noise_std=[0.5] * 3 + [0.3] * 3)
    )
    for a, b in zip(_values(physical)[1:], _values(relative)[1:]):
        np.testing.assert_allclose(a, b, rtol=1e-9)
    assert physical.method.settings["measurement_noise"] == NOISE
    assert "measurement_noise" not in relative.method.settings


def test_structural_uses_it(poses):
    """Unlike a plain ``noise_std``, which that method does not read."""
    plain = _values(calibrate(_robot(), poses, _pose_settings()))[1]
    ignored = _values(calibrate(_robot(), poses, _pose_settings(noise_std=0.5)))[1]
    noise = {"position": 5e-4, "orientation": 1.0}
    used = _values(calibrate(_robot(), poses, _pose_settings(measurement_noise=noise)))
    np.testing.assert_array_equal(ignored, plain)
    assert np.max(np.abs(used[1] - plain)) > 1e-5


@pytest.mark.parametrize(
    "est, message",
    [
        ({"measurement_noise": NOISE, "noise_std": 1.0}, "not both"),
        ({"measurement_noise": 5e-4}, "must be a mapping"),
        ({"measurement_noise": {}}, "must be a mapping"),
        ({"measurement_noise": {"angle": 1e-3}}, "must be a mapping"),
        ({"measurement_noise": {"position": 0}}, "position must be a positive"),
        ({"measurement_noise": {"position": "1 mm"}}, "position must be a positive"),
    ],
)
def test_wrong_settings_are_refused(est, message):
    with pytest.raises(estimation.EstimationError, match=message):
        estimation.settings({"estimation": est})


def test_a_number_read_as_text_is_accepted():
    """YAML reads 5e-4, without a decimal point, as text."""
    est = {"measurement_noise": {"position": "5e-4"}}
    out = estimation.settings({"estimation": est})
    assert out["measurement_noise"] == {"position": 5e-4}


@pytest.mark.parametrize("method", ["structural", "map"])
def test_a_measured_kind_without_noise_is_refused(poses, method):
    settings = _pose_settings(method=method, measurement_noise={"position": 5e-4})
    with pytest.raises(CalibrationError, match="no orientation"):
        calibrate(_robot(), poses, settings)


@pytest.mark.parametrize("method", ["structural", "map"])
def test_a_cost_function_must_declare_its_weights(poses, method):
    est = {"method": method, "measurement_noise": NOISE}
    with pytest.raises(CalibrationError, match="residual_weights"):
        _solve(poses, (1.0, 1.0), declared=False, **est)


@pytest.mark.parametrize("weights", [(1.0,), (1.0, 0.0), (1.0, np.nan)])
def test_wrong_weights_are_refused(weights):
    class Wrong(BaseCalibration):
        residual_weights = weights

    with pytest.raises(estimation.EstimationError, match="two positive numbers"):
        Wrong.__new__(Wrong)._declared_residual_weights()


def test_other_measurements_are_refused():
    calib = BaseCalibration.__new__(BaseCalibration)
    calib.calib_config = {
        "estimation": {"measurement_noise": NOISE},
        "measurability": [True] * 3 + [False] * 3,
        "NbMarkers": 1,
        "NbSample": 5,
    }
    calib.PEE_measured = np.zeros(10)  # two components, not three
    with pytest.raises(estimation.EstimationError, match="components of its own"):
        estimation.physical_noise(calib)


@pytest.mark.parametrize("factor, warned", [(1.0, False), (1000.0, True)])
def test_noise_in_millimetres_is_reported(poses, caplog, factor, warned):
    noise = {kind: factor * std for kind, std in NOISE.items()}
    calibrate(_robot(), poses, _pose_settings(measurement_noise=noise))
    assert ("Check that it is in m and rad" in caplog.text) == warned
    assert "weighted as if" not in caplog.text
