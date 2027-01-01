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

"""What calibrate() and identify() share (#301)."""

import copy

import numpy as np

from figaroh.tools.provenance import _config_file_sha256


def copy_robot(robot):
    """A robot whose model, data and reference posture can be changed freely.

    Meshes are shared with ``robot``: nothing here changes them.
    """
    if getattr(robot, "model", None) is None:
        raise TypeError(
            f"robot must have a Pinocchio model; {type(robot).__name__} has none"
        )
    new = copy.copy(robot)
    new.model = robot.model.copy()
    new.data = new.model.createData()
    for name in ("q0", "v0"):
        value = getattr(robot, name, None)
        if value is not None:
            setattr(new, name, np.array(value, dtype=float))
    if hasattr(robot, "_backend"):
        new._backend = None  # it wraps the model of ``robot``
    return new


def check_type(what, value, expected):
    if not isinstance(value, expected):
        raise TypeError(
            f"{what} must be a {expected.__name__}, not {type(value).__name__}"
        )


def check_settings(settings):
    if not isinstance(settings, dict):
        raise TypeError(
            f"settings must be a dict, not {type(settings).__name__}; "
            "figaroh.utils.config_parser.parse_configuration(path) reads a file"
        )


def urdf_sha256(robot):
    """SHA-256 of the robot's URDF file, None when there is no such file."""
    digest = _config_file_sha256(getattr(robot, "robot_urdf", None))
    return None if digest in (None, "unknown", "unavailable") else digest
