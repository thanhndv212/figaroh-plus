# Copyright [2021-2026] Thanh Nguyen
# Copyright [2022-2024] [CNRS, Toward SAS]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Calibrate from a script, without a subclass or files (#301)."""

import logging

import numpy as np

from figaroh.calibration import estimation
from figaroh.calibration.base_calibration import BaseCalibration
from figaroh.calibration.calibration_tools import (
    _axis_sign,
    apply_joint_offset,
    update_joint_placement,
)
from figaroh.calibration.parameter import FULL_PARAMTPL, JOINT_OFFSETTPL
from figaroh.data.observations import DOF, PoseObservations
from figaroh.results.result import EstimationResult, InvalidResultError, ResultError
from figaroh.tools._script import (
    check_settings,
    check_type,
    copy_robot,
    urdf_sha256,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_NOISE_FACTOR = 10.0  # residuals this far from the given noise are reported


class _ScriptCalibration(BaseCalibration):
    """The base calibration, with data from memory and no output."""

    _data_origin = "memory"
    _validation_required = True

    def __init__(self, robot, observations, settings, validation=None):
        self._given = observations
        self._given_validation = validation
        super().__init__(copy_robot(robot), settings)
        # the paths in the settings are not opened, so they are not recorded
        for key in ("data_file", "validation_data_file", "sample_configs_file"):
            self.calib_config[key] = None
        self._data_path = "observations"  # what messages call the data
        self.calib_config["known_baseframe"] = False
        self.calib_config["known_tipframe"] = False
        self._check_observations("observations", observations)
        if validation is not None:
            self._check_observations("validation", validation)

    def _check_observations(self, what, observations):
        """Refuse poses that the settings would read as something else."""
        if observations.values is None:
            return  # to_legacy() names the constraint
        markers = self.calib_config["NbMarkers"]
        points = len(observations.point_names)
        if points != markers:
            raise ValueError(
                f"{what} has {points} points but the settings describe {markers} "
                "(measurements.markers); select_points() picks some of them"
            )
        measured = np.array(self.calib_config["measurability"], dtype=bool)
        for name, row in zip(observations.point_names, observations.measurability):
            if not np.array_equal(row, measured):
                raise ValueError(
                    f"{what}: point '{name}' has {_names(row)} but the settings "
                    f"say {_names(measured)} (measurable_dof)"
                )

    def _read_observations(self):
        return self._given

    def _validation_source(self):
        return None if self._given_validation is None else "validation"

    def _read_validation_observations(self, path):
        return self._given_validation

    def cost_function(self, var):
        return self._default_cost(var)

    def _declared_residual_weights(self):
        return self._default_weights()

    def _create_results_manager(self):
        self.results_manager = None


def _names(measured):
    return [name for name, used in zip(DOF, measured) if used]


def _note_weights(calib):
    """Say which weights apply when no noise is given."""
    est = estimation.settings(calib.calib_config)
    measured = calib.calib_config["measurability"]
    if (
        est["noise_std"] is None
        and est["measurement_noise"] is None
        and any(measured[:3])
        and any(measured[3:])
    ):
        logger.warning(
            "positions and angles are weighted as if their noise were 0.001 m "
            "and 0.01 rad; set parameters.estimation.measurement_noise to weight "
            "them by their own noise, in m and rad"
        )


def _check_noise_units(calib):
    """Warn when the residuals contradict the given noise.

    The unit of ``noise_std`` is a trap: the default residuals are divided by
    0.001 m and 0.01 rad, and it applies to what is left.
    """
    noise = estimation.settings(calib.calib_config)["noise_std"]
    physical = estimation.physical_noise(calib)
    if physical is not None:
        noise = physical.reshape(-1, 1)
    elif estimation.reads_posture_noise(calib.calib_config):
        noise = np.asarray(calib.sample_noise_std, dtype=float).T
    elif noise is None or isinstance(noise, str):
        return
    else:
        noise = np.reshape(np.asarray(noise, dtype=float), (-1, 1))
    residuals = calib._default_cost(calib.LM_result.x)
    residuals = residuals.reshape(estimation.n_components(calib), -1)
    if noise.shape[1] not in (1, residuals.shape[1]):
        return  # postures were excluded from one of them only
    ratio = np.sqrt(np.mean((residuals / noise) ** 2, axis=1))
    if np.all(ratio <= _NOISE_FACTOR) and np.all(ratio >= 1 / _NOISE_FACTOR):
        return
    if physical is not None:
        logger.warning(
            "the residuals are %.3g to %.3g times the given noise "
            "(estimation.measurement_noise). Check that it is in m and rad; if "
            "it is, the model does not describe the measurements that well",
            ratio.min(),
            ratio.max(),
        )
    else:
        logger.warning(
            "the residuals are %.3g to %.3g times the given noise. The noise "
            "is relative to the default weights: 1 means 0.001 m for a position "
            "and 0.01 rad for an angle. If the noise was given in m and rad, "
            "the estimate and its standard deviations are wrong: give it as "
            "estimation.measurement_noise instead",
            ratio.min(),
            ratio.max(),
        )


def calibrate(robot, observations, settings, validation=None) -> EstimationResult:
    """Calibrate the geometry of a robot from measured poses.

    Experimental (#301). It runs :class:`BaseCalibration` with its default
    residuals, and prints, plots and writes nothing. The arguments are not
    changed. Warnings go to the ``figaroh`` loggers.

    Args:
        robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
            Pinocchio ``model`` and a reference posture ``q0``.
        observations (PoseObservations): the measured poses. Masked postures
            are not used.
        settings (dict): the content of a configuration file, or the return
            value of :func:`~figaroh.utils.config_parser.parse_configuration`.
            Data paths in it are not opened and may be absent.
        validation (PoseObservations): held-out poses, used only for the
            validation metrics.

    Returns:
        EstimationResult: with status ``failed`` and no values when the
        solver did not converge.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the observations do not match the settings.
        CalibrationError: the settings or the data cannot be used.
    """
    check_type("observations", observations, PoseObservations)
    if validation is not None:
        check_type("validation", validation, PoseObservations)
    check_settings(settings)
    calib = _ScriptCalibration(robot, observations, settings, validation)
    calib.initialize()
    _note_weights(calib)
    try:
        calib.solve(enable_logging=False, report=False)
    except np.linalg.LinAlgError as e:
        logger.warning("the calibration failed: %s", e)
        return calib.estimation_result()
    result = calib.estimation_result()
    if result.valid:
        _check_noise_units(calib)
    return result


def calibrated_model(robot, result: EstimationResult):
    """A copy of ``robot`` whose model has the calibrated joint geometry.

    Experimental (#301). Pass it to
    :func:`figaroh.identification.identify`. Only joint offsets and joint
    placements are applied. The base, camera and tool frames say where the
    measuring device and the markers are; they stay in ``result.frames``.

    The copy has no URDF file (``robot_urdf`` is None), because no file
    describes its model.

    Args:
        robot: the robot that was given to :func:`calibrate`.
        result (EstimationResult): its result, or one read from a file.

    Raises:
        InvalidResultError: the calibration failed.
        ResultError: the result is not a calibration of this model, or has
            corrections that a rigid open-chain model cannot hold.
    """
    check_type("result", result, EstimationResult)
    if result.task != "calibration":
        raise ResultError(f"the result is of an {result.task}, not of a calibration")
    if not result.valid:
        raise InvalidResultError(
            f"the calibration is {result.status}: {result.status_reason}"
        )
    new = copy_robot(robot)
    model = new.model
    _check_same_model(robot, model, result)
    if result.method.settings.get("closed_loops"):
        raise ResultError(
            "the model of a robot with closed loops cannot hold the corrections "
            "of its loops; use figaroh.tools.closed_loop_export."
            "load_closed_loop_parameters()"
        )
    fitted = [p for p in result.parameters if p.state == "estimated"]
    compliant = [p.name for p in fitted if p.kind == "compliance"]
    if compliant:
        raise ResultError(f"a rigid model cannot hold the compliance {compliant}")
    joint_errors = [p for p in fitted if p.joint is not None]
    if not joint_errors:
        logger.warning("the calibration estimated no joint parameter to apply")
    corrections: dict = {}
    for p in joint_errors:
        template = {"joint_offset": JOINT_OFFSETTPL, "joint_placement": FULL_PARAMTPL}
        names = [f"{t}_{p.joint}" for t in template.get(p.kind, ())]
        if p.name not in names or not model.existJointName(p.joint):
            raise ResultError(f"cannot apply '{p.name}' ({p.kind}) to the model")
        key = (p.kind, model.getJointId(p.joint))
        corrections.setdefault(key, np.zeros(6))[names.index(p.name)] = p.estimate
    for (kind, joint), value in corrections.items():
        if kind == "joint_offset":
            for axis in np.flatnonzero(value):
                value[axis] *= _axis_sign(model, joint, axis)
            apply_joint_offset(model, joint, value)
        else:
            update_joint_placement(model, joint, value)
    new.data = model.createData()
    if hasattr(new, "robot_urdf"):
        new.robot_urdf = None
    return new


def _check_same_model(robot, model, result):
    name = model.name or "unknown"  # as the result calls a model without one
    if result.model.name != name:
        raise ResultError(
            f"the result is for the model '{result.model.name}', not for '{name}'"
        )
    if result.model.urdf_sha256 != urdf_sha256(robot):
        raise ResultError(
            f"the URDF file of '{name}' is not the one that was "
            "calibrated, or only one of the two models was loaded from a file"
        )
