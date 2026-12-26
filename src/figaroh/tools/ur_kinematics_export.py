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

"""Kinematics file of the Universal Robots ROS driver.

Writes a solved ``BaseCalibration`` in the layout of the UR description's
``default_kinematics.yaml`` and of the file ``ur_calibration`` extracts from
a robot (figaroh-plus#298)::

    kinematics:
      shoulder: {x, y, z, roll, pitch, yaw}
      upper_arm, forearm, wrist_1, wrist_2, wrist_3: ...
      hash: calib_...

Each group is the complete ``<origin>`` of one joint, not a correction, so
the file replaces the input one. Pass it to the UR description as
``kinematics_params``, or to the driver's launch file as
``kinematics_params_file``.

The driver compares only ``hash`` with the robot's, and warns when it
differs. The hash is therefore copied from the input file, and the driver
can't tell that the file holds a further calibration: a header comment says
so. The robot's controller keeps its own calibration; Cartesian commands
that it resolves itself don't use this file.
"""

import copy
import logging
import os
from typing import Dict, Optional

import numpy as np
import pinocchio as pin
import yaml

from figaroh.calibration.calibration_tools import (
    apply_joint_offset,
    update_joint_placement,
)
from figaroh.tools.geometric_calibration_export import _rpy_delta, _urdf_origin
from figaroh.tools.urdf_exporter import _parse_param_name

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = [
    "build_ur_kinematics",
    "export_ur_kinematics_yaml",
]

# group of the file -> joint whose <origin> it is, from base to flange
# (ur_macro.xacro of Universal_Robots_ROS2_Description)
_UR_JOINTS = {
    "shoulder": "shoulder_pan_joint",
    "upper_arm": "shoulder_lift_joint",
    "forearm": "elbow_joint",
    "wrist_1": "wrist_1_joint",
    "wrist_2": "wrist_2_joint",
    "wrist_3": "wrist_3_joint",
}
_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")

# largest difference (m, rad) between the input file and the calibrated
# model; the published files round pi/2 to 10 digits (2e-10 rad)
_MATCH_TOLERANCE = 1e-9


def _read_ur_kinematics(path) -> dict:
    """The parsed file, checked: six complete groups and a hash."""
    with open(path) as stream:
        data = yaml.safe_load(stream)
    groups = data.get("kinematics") if isinstance(data, dict) else None
    if not isinstance(groups, dict):
        raise ValueError(f"{path}: no 'kinematics' mapping")
    for name in _UR_JOINTS:
        group = groups.get(name)
        values = [group.get(f) for f in _FIELDS] if isinstance(group, dict) else [None]
        if not all(type(v) in (int, float) and np.isfinite(v) for v in values):
            raise ValueError(
                f"{path}: kinematics.{name} needs finite numbers for "
                f"{', '.join(_FIELDS)}"
            )
    if not groups.get("hash"):
        raise ValueError(f"{path}: no kinematics.hash, which the UR driver checks")
    return data


def _group_origin(group: dict) -> pin.SE3:
    xyz_rpy = np.array([group[f] for f in _FIELDS], dtype=float)
    return pin.SE3(pin.rpy.rpyToMatrix(xyz_rpy[3:]), xyz_rpy[:3])


def _check_ur_model(model, groups: dict, tf_prefix: str, source) -> None:
    """The calibrated model must be the arm the input file describes.

    Otherwise the corrections belong to another nominal geometry, e.g. a fit
    on the default URDF exported with the file extracted from the robot.
    """
    previous = None
    for name, joint in _UR_JOINTS.items():
        joint = tf_prefix + joint
        if not model.existJointName(joint):
            raise ValueError(
                f"Joint {joint!r} not found in the calibrated model; a UR "
                f"kinematics file needs the UR description's joint names "
                f"(tf_prefix={tf_prefix!r})"
            )
        jid = model.getJointId(joint)
        if model.joints[jid].shortname() not in ("JointModelRZ", "JointModelRUBZ"):
            raise ValueError(f"Joint {joint!r} doesn't turn about +z")
        # wrist to shoulder: nothing the file can't hold may sit in between
        if previous is not None and model.parents[jid] != previous:
            raise ValueError(
                f"Joint {joint!r} doesn't follow {model.names[previous]!r} directly"
            )
        origin = model.jointPlacements[jid] if previous else _urdf_origin(model, joint)
        error = _group_origin(groups[name]).actInv(origin)
        distance = np.linalg.norm(error.translation)
        angle = np.linalg.norm(pin.log3(error.rotation))
        if max(distance, angle) > _MATCH_TOLERANCE:
            raise ValueError(
                f"kinematics.{name} in {source} isn't the origin of {joint!r} in "
                f"the calibrated model: {distance:.3g} m and {angle:.3g} rad "
                f"apart. Calibrate with a URDF generated from this file, or "
                f"pass the file the URDF was generated from."
            )
        previous = jid


def _corrected_model(model, corrections: Dict[str, float]):
    """``(model, joints)``: a copy with the corrections applied as the fit
    applies them, and the names of the joints that changed."""
    values: Dict[tuple, np.ndarray] = {}
    for name, value in corrections.items():
        category, joint, index, _ = _parse_param_name(name)
        values.setdefault((joint, category), np.zeros(6))[index] = value
    model = model.copy()
    for (joint, category), xyz_rpy in values.items():
        apply = (
            apply_joint_offset if category == "joint_offset" else update_joint_placement
        )
        apply(model, model.getJointId(joint), xyz_rpy)
    return model, {joint for (joint, _), v in values.items() if v.any()}


def build_ur_kinematics(
    calibrator,
    nominal_kinematics,
    *,
    tf_prefix: str = "",
    drop_unsupported: bool = False,
    allow_failed_fit: bool = False,
) -> dict:
    """The content of a UR kinematics file for a solved ``BaseCalibration``.

    Each corrected group is the joint's complete origin. The groups of joints
    without a correction, ``hash`` and any other entry are copied from the
    input file.

    The base and measurement frames of the fit aren't part of the robot and
    aren't in the file. Read them with
    :meth:`~figaroh.calibration.base_calibration.BaseCalibration.metrology_frames`.

    Args:
        calibrator: A solved ``BaseCalibration`` of an arm with the joints of
            the UR description.
        nominal_kinematics: The kinematics file the calibrated URDF was
            generated from: the one extracted from the robot, or the
            description's ``config/<type>/default_kinematics.yaml``.
        tf_prefix: Prefix of the joint names, as given to the UR description.
        drop_unsupported: Leave out the fitted corrections that the file
            can't hold (compliance, joints outside the arm) instead of
            raising. The file then doesn't reproduce the fit.
        allow_failed_fit: Export although the ``fit`` stage ``failed``, for
            diagnosis only (``BaseCalibration.require_exportable``).

    Returns:
        ``{"kinematics": {"shoulder": {"x": ...}, ..., "hash": ...}}``

    Raises:
        FileNotFoundError: ``nominal_kinematics`` doesn't exist.
        ValueError: The input file is incomplete, it doesn't describe the
            calibrated model, or the fit corrected a joint outside the arm.
        CalibrationError: The fit failed, or it has parameters other than
            joint corrections (``BaseCalibration.joint_corrections``).
    """
    data = _read_ur_kinematics(nominal_kinematics)
    corrections = calibrator.joint_corrections(
        drop_unsupported=drop_unsupported, allow_failed_fit=allow_failed_fit
    )
    model = calibrator.model
    _check_ur_model(model, data["kinematics"], tf_prefix, nominal_kinematics)

    arm = {tf_prefix + joint for joint in _UR_JOINTS.values()}
    outside = [
        n for n, v in corrections.items() if v and _parse_param_name(n)[1] not in arm
    ]
    if outside and not drop_unsupported:
        raise ValueError(
            f"{len(outside)} correction(s) on joints a UR kinematics file "
            f"doesn't have: {outside[:6]}. Pass drop_unsupported=True to "
            f"export the arm's corrections only."
        )
    if outside:
        logger.warning("Not in the UR kinematics file: %s", outside)
        corrections = {n: v for n, v in corrections.items() if n not in outside}

    corrected, changed = _corrected_model(model, corrections)
    data = copy.deepcopy(data)
    for name, joint in _UR_JOINTS.items():
        joint = tf_prefix + joint
        if joint not in changed:
            continue
        group = data["kinematics"][name]
        origin = _urdf_origin(corrected, joint)
        # of the equal rpy triplets, the one next to the input's
        rpy = np.array([group[f] for f in _FIELDS[3:]], dtype=float)
        rpy = rpy + _rpy_delta(rpy, origin.rotation)
        for field, value in zip(_FIELDS, np.r_[origin.translation, rpy]):
            group[field] = float(value)
    return data


def export_ur_kinematics_yaml(
    calibrator,
    output_path,
    *,
    nominal_kinematics,
    tf_prefix: str = "",
    drop_unsupported: bool = False,
    header_comment: Optional[str] = None,
    allow_failed_fit: bool = False,
) -> str:
    """:func:`build_ur_kinematics` + write as YAML for the UR ROS driver.

    Check the written file with
    :func:`~figaroh.tools.export_validation.verify_calibration_export`
    (``ur_kinematics=``).

    Args:
        calibrator: See :func:`build_ur_kinematics`.
        output_path: Destination YAML file. It can't be the input file.
        nominal_kinematics: See :func:`build_ur_kinematics`.
        tf_prefix: See :func:`build_ur_kinematics`.
        drop_unsupported: See :func:`build_ur_kinematics`.
        header_comment: Optional text for the header, e.g. the data file.
        allow_failed_fit: See :func:`build_ur_kinematics`.

    Returns:
        ``output_path`` as a string.
    """
    if os.path.exists(output_path) and os.path.samefile(
        output_path, nominal_kinematics
    ):
        raise ValueError(f"Refusing to overwrite the input file {output_path}")
    data = build_ur_kinematics(
        calibrator,
        nominal_kinematics,
        tf_prefix=tf_prefix,
        drop_unsupported=drop_unsupported,
        allow_failed_fit=allow_failed_fit,
    )
    header = [
        "Further calibration by FIGAROH, not the kinematics stored in the robot.",
        f"Input: {os.path.basename(nominal_kinematics)}. Its hash is copied, because",
        "the UR driver compares it with the robot's. The driver doesn't compare the",
        "values, so it can't report that they differ from the robot's.",
        *(header_comment or "").splitlines(),
    ]
    with open(output_path, "w") as f:
        f.writelines(f"# {line}\n" for line in header)
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    logger.info("UR kinematics written to %s", output_path)
    return str(output_path)
