# Copyright [2021-2027] Thanh Nguyen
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

"""Identify from a script, without a subclass or files (#301)."""

import logging

import numpy as np

from figaroh.data.trajectory import TrajectoryData
from figaroh.identification.base_identification import BaseIdentification
from figaroh.results.result import EstimationResult
from figaroh.tools._script import check_settings, check_type, copy_robot

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_RATE_TOLERANCE = 0.01


class _ScriptIdentification(BaseIdentification):
    """The base identification, with data from memory and no output."""

    _data_origin = " from memory"
    _validation_required = True

    def __init__(self, robot, trajectory, settings, validation=None):
        self._given = trajectory
        self._given_validation = validation
        super().__init__(copy_robot(robot), settings)
        config = self.identif_config
        # the paths in the settings are not opened, so they are not recorded
        for key in ("validation_data_file", "data_dir", "data_files"):
            config.pop(key, None)
        if not config.get("active_joints"):
            config["active_joints"] = list(trajectory.joint_names)
        joints = [self._joint(name) for name in config["active_joints"]]
        config["act_idxq"] = [joint.idx_q for joint in joints]
        config["act_idxv"] = [joint.idx_v for joint in joints]
        self._check_rate("trajectory", trajectory)
        if validation is not None:
            self._check_rate("validation", validation)

    def _joint(self, name):
        if not self.model.existJointName(name):
            raise ValueError(
                f"joint '{name}' is not in the model, which has "
                f"{list(self.model.names)[1:]}"
            )
        joint = self.model.joints[self.model.getJointId(name)]
        if joint.nq != 1 or joint.nv != 1:
            raise ValueError(
                f"joint '{name}' is continuous or has several degrees of freedom, "
                "which identify() does not support. Give a continuous joint "
                "limits (type 'revolute'), or subclass BaseIdentification."
            )
        return joint

    def _check_rate(self, what, trajectory):
        """The filter is designed for the configured rate, not for ``t``."""
        configured = float(self.filter_config["filter_params"]["f_sample"])
        recorded = 1.0 / float(np.median(np.diff(trajectory.t)))
        if abs(recorded - configured) > _RATE_TOLERANCE * configured:
            logger.warning(
                "%s is sampled at %.4g Hz but the filter is designed for %.4g Hz; "
                "set signal_processing.sampling_frequency",
                what,
                recorded,
                configured,
            )

    def load_trajectory_data(self, data_source=None):
        return self._given if data_source is None else self._given_validation

    def _validation_source(self):
        return None if self._given_validation is None else "validation"

    def _create_results_manager(self):
        self.results_manager = None


def identify(robot, trajectory, settings, validation=None) -> EstimationResult:
    """Identify the dynamic parameters of a robot from a recorded motion.

    Experimental (#301). It runs :class:`BaseIdentification`, and prints,
    plots and writes nothing. The arguments are not changed. Warnings go to
    the ``figaroh`` loggers. As in ``solve()``, the fit uses every tenth
    sample of the filtered signals.

    Args:
        robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
            Pinocchio ``model`` and a reference posture ``q0``, such as the
            return value of :func:`figaroh.calibration.calibrated_model`.
        trajectory (TrajectoryData): positions and joint efforts. Missing
            velocities and accelerations are derived. Its joints must be
            ``joints.active_joints``, in that order; without that setting,
            all its joints are active.
        settings (dict): the content of a configuration file, or the return
            value of :func:`~figaroh.utils.config_parser.parse_configuration`.
            Data paths in it are not opened and may be absent.
            ``problem.wls`` selects weighted least squares.
        validation (TrajectoryData): a held-out motion, used only for the
            validation metrics.

    Returns:
        EstimationResult: without values when its status is ``failed`` (the
        fit broke down) or ``rejected`` (``select_stage`` asked for an
        estimate that did not meet its conditions).

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the settings are wrong or do not match the data.
    """
    check_type("trajectory", trajectory, TrajectoryData)
    if validation is not None:
        check_type("validation", validation, TrajectoryData)
    check_settings(settings)
    ident = _ScriptIdentification(robot, trajectory, settings, validation)
    ident.initialize()
    try:
        ident.solve(
            plotting=False,
            report=False,
            wls=bool(ident.identif_config.get("wls", False)),
        )
    except np.linalg.LinAlgError as e:
        if not any(s.stage == "fit" and s.status == "failed" for s in ident.stages):
            raise
        logger.warning("the identification failed: %s", e)
    return ident.estimation_result()
