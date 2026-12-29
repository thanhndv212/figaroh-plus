# Copyright [2021-2026] Thanh Nguyen

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parameter file of a calibrated robot with closed kinematic loops (#299).

A URDF describes a tree, so it can't hold the frames where a loop closes. The
result of such a calibration is a YAML file with:

- ``joints`` and ``frames``: the complete calibrated placement of every joint
  and frame that carries the marker or a loop, whether it was fitted or not.
  ``xyz`` is in metres and ``quaternion_xyzw`` is a unit quaternion, relative to
  the parent joint. They replace the placements of the nominal model. They are
  not corrections to add;
- ``geometric_errors``: the fitted values behind them, with their standard
  deviations. A value ``v`` of a joint or frame multiplies its nominal placement
  on the right by ``SE3(exp3(v[3:]), v[:3])``;
- ``measurement_frames``: the fitted base and tool frames of the measurement
  setup, which are not part of the robot;
- ``closed_loops``: the loops, couplings and reference posture, and ``fit``: the
  quality of the calibration.

:func:`load_closed_loop_parameters` applies a file to a model.
"""

import logging
import math
from typing import Any, Dict

import numpy as np
import pinocchio as pin
import yaml

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

FORMAT = "figaroh_closed_loop_parameters"
VERSION = 1

__all__ = [
    "build_closed_loop_parameters",
    "export_closed_loop_parameters",
    "load_closed_loop_parameters",
]


def _number(value):
    """A plain float, or None for a value that could not be estimated."""
    value = float(value)
    return value if math.isfinite(value) else None


def _placement(parent, M) -> Dict[str, Any]:
    return {
        "parent_joint": str(parent),
        "xyz": M.translation.tolist(),
        "quaternion_xyzw": pin.Quaternion(M.rotation).coeffs().tolist(),
    }


def build_closed_loop_parameters(
    calibrator, *, allow_failed_fit: bool = False
) -> Dict[str, Any]:
    """The content of the parameter file, as plain Python types.

    Args:
        calibrator: a solved ``BaseCalibration`` whose configuration has
            ``kinematics.closed_loops``
        allow_failed_fit: export although the ``fit`` stage ``failed``, for
            diagnosis only; see ``BaseCalibration.require_exportable``

    Raises:
        CalibrationError: the robot has no closed loops, ``solve()`` has not
            run, or the fit failed.
    """
    from figaroh.calibration._loop_solver import AXES
    from figaroh.utils.error_handling import CalibrationError

    kin = getattr(calibrator, "_loop_kinematics", None)
    if kin is None:
        raise CalibrationError(
            "the parameter file is for robots with kinematics.closed_loops; "
            "export an open chain to a URDF"
        )
    if getattr(calibrator, "evaluation_metrics", None) is None:
        raise CalibrationError("the parameter file requires solve() to have run first")
    calibrator.require_exportable(allow_failed_fit)

    cfg, evaluation = calibrator.calib_config, calibrator.evaluation_metrics
    names, x = list(cfg["param_name"]), np.asarray(calibrator.var_, dtype=float)
    model = kin.corrected_model(names, x)
    table = cfg["closed_loops"]
    loop_frames = [f for _, a, b, _ in table["loops"] for f in (a, b)]
    # dict: each frame once, in order
    used = list(dict.fromkeys([*loop_frames, kin.end]))
    joints = {j for f in used for j in model.supports[model.frames[f].parentJoint]}

    errors, setup = {}, {}
    for name, value, std in zip(names, x, calibrator.std_dev):
        if name in kin.places:
            entries, angle = errors, kin.places[name][2] >= 3
        else:
            entries, angle = setup, "phi" in name
        entries[name] = {
            "value": float(value),
            "std_dev": _number(std),
            "unit": "rad" if angle else "m",
        }

    reference = {}
    for joint in list(model.joints)[1:]:
        q = kin.solver.reference[joint.idx_q : joint.idx_q + joint.nq]
        reference[str(model.names[joint.id])] = q.tolist()
    return {
        "format": FORMAT,
        "version": VERSION,
        "robot": str(model.name),
        "tool_frame": str(model.frames[kin.end].name),
        "joints": {
            str(model.names[j]): _placement(
                model.names[model.parents[j]], model.jointPlacements[j]
            )
            for j in sorted(joints - {0})
        },
        "frames": {
            str(model.frames[f].name): _placement(
                model.names[model.frames[f].parentJoint], model.frames[f].placement
            )
            for f in used
        },
        "closed_loops": {
            "measured_joints": [str(model.names[j]) for j in table["measured"]],
            "loops": [
                {
                    "name": str(name),
                    "frame_a": str(model.frames[a].name),
                    "frame_b": str(model.frames[b].name),
                    "axes": [AXES[k] for k in axes],
                }
                for name, a, b, axes in table["loops"]
            ],
            "couplings": {
                str(model.names[j]): {"joint": str(model.names[other]), "ratio": ratio}
                for j, (other, ratio) in table["coupling"].items()
            },
            "nominal_reference_configuration": reference,
        },
        "geometric_errors": errors,
        "not_estimated": [n for n in kin.places if n not in errors],
        "measurement_frames": setup,
        "fit": {
            "method": str((cfg.get("estimation") or {}).get("method", "structural")),
            "converged": bool(evaluation["optimization_success"]),
            "samples": int(cfg["NbSample"]),
            "excluded_samples": [int(i) for i in evaluation["excluded_samples"]],
            "condition_number": _number(evaluation["condition_number"]),
            "closure": evaluation["closed_loops"],
        },
    }


def export_closed_loop_parameters(
    calibrator, output_path, *, allow_failed_fit: bool = False
) -> str:
    """:func:`build_closed_loop_parameters` + write as YAML.

    Returns:
        ``output_path`` as a string.
    """
    data = build_closed_loop_parameters(calibrator, allow_failed_fit=allow_failed_fit)
    header = [
        "Calibrated geometry of a robot with closed loops, written by FIGAROH.",
        "joints and frames: complete placements in the parent joint, in metres and",
        "as unit quaternions (x, y, z, w). They replace the nominal placements.",
        "geometric_errors: the fitted values, already included in the placements.",
        "Values of not_estimated are held at 0. Several parts can have the same effect",
        "on the marker, so a single value isn't necessarily the error of one part.",
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(f"# {line}\n" for line in header)
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None, width=1000)
    logger.info("closed-loop parameters written to %s", output_path)
    return str(output_path)


def load_closed_loop_parameters(path, model):
    """Copy of ``model`` with the calibrated placements of a parameter file.

    Args:
        path: a file of :func:`export_closed_loop_parameters`
        model: the Pinocchio model of the same robot, nominal or already
            calibrated: the placements are replaced, so loading twice is safe

    Returns:
        A new ``pinocchio.Model``. Create its data again; passive joints still
        have to be solved.

    Raises:
        ValueError: the file has another format, or doesn't describe ``model``.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a FIGAROH closed-loop parameter file")
    if data.get("version") != VERSION:
        raise ValueError(
            f"{path} has version {data.get('version')!r}, expected {VERSION}"
        )
    out = model.copy()
    problems = []

    def read(kind, name, entry, parent):
        if parent != entry["parent_joint"]:
            problems.append(
                f"{kind} {name} is on joint {parent}, not {entry['parent_joint']}"
            )
        rotation = pin.Quaternion(np.array(entry["quaternion_xyzw"], dtype=float))
        rotation.normalize()
        return pin.SE3(rotation.matrix(), np.array(entry["xyz"], dtype=float))

    for name, entry in data["joints"].items():
        if not out.existJointName(name):
            problems.append(f"no joint {name}")
            continue
        j = out.getJointId(name)
        out.jointPlacements[j] = read("joint", name, entry, out.names[out.parents[j]])
    for name, entry in data["frames"].items():
        if not out.existFrame(name):
            problems.append(f"no frame {name}")
            continue
        frame = out.frames[out.getFrameId(name)]
        frame.placement = read("frame", name, entry, out.names[frame.parentJoint])
    if problems:
        raise ValueError(f"{path} describes another robot: {'; '.join(problems)}")
    return out
