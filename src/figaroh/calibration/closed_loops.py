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

"""Configuration and postures of robots with closed kinematic loops (#299).

``kinematics.closed_loops`` describes a tree model cut once per loop. The
measured joints are ``joints.active_joints``; the passive joints of each
posture are solved when the data are loaded. See
docs/decisions/closed-loop-calibration.md.

Poses, derivatives and fits are in :mod:`.closed_loop_kinematics`. Functions
that work only on open chains refuse such a configuration
(:func:`require_open_chain`).
"""

import logging

import numpy as np
import pinocchio as pin

from ..utils.error_handling import CalibrationError, ConfigurationError
from ._loop_solver import AXES, SINGULAR, LoopError, LoopSolver

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

WHERE = "kinematics.closed_loops"
_LISTED = 10  # postures explained one by one in an error
#: what to do with a result that no URDF can describe
PARAMETER_FILE = (
    "write the parameter file with "
    "figaroh.tools.closed_loop_export.export_closed_loop_parameters()"
)


def require_open_chain(calib_config, what, instead=None) -> None:
    """Refuse a closed-loop configuration where only open chains work.

    ``instead`` tells the user what to do.

    Raises:
        CalibrationError: the configuration has closed loops.
    """
    if calib_config.get("closed_loops"):
        advice = f": {instead}" if instead else ""
        raise CalibrationError(f"{what} does not support {WHERE}{advice}")


def _mapping(value, where, required, optional=()):
    if not isinstance(value, dict):
        raise ConfigurationError(f"{where} must be a mapping, got {value!r}")
    unknown = sorted(str(k) for k in set(value) - {*required, *optional})
    if unknown:
        raise ConfigurationError(
            f"{where}: unknown keys {unknown}, expected {[*required, *optional]}"
        )
    missing = [k for k in required if k not in value]
    if missing:
        raise ConfigurationError(f"{where}: missing keys {missing}")
    return value


def _numbers(value, where):
    try:
        out = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        out = np.array([np.nan])
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ConfigurationError(f"{where} must be finite numbers, got {value!r}")
    return out


def _joint(model, name, where):
    if name not in list(model.names)[1:]:
        raise ConfigurationError(f"{where}: unknown joint {name!r}")
    return model.getJointId(name)


def _refuse_unsupported(config) -> None:
    kinematics = config.get("kinematics") or {}
    parameters = config.get("parameters") or {}
    measurements = config.get("measurements") or {}
    markers = measurements.get("markers") or [{}]
    level = parameters.get("calibration_level", "full_params")
    for what, found in (
        (f"calibration_level {level}", level != "full_params"),
        ("joint compliance", parameters.get("include_non_geometric")),
        ("payloads", measurements.get("payloads")),
        ("sessions", measurements.get("sessions")),
        ("several markers", len(markers) > 1),
        (
            "a marker without any measurable_dof",
            not any(markers[0].get("measurable_dof", [True])),
        ),
        ("eye-hand calibration", (config.get("eye_hand") or {}).get("enabled")),
        (
            "a base_frame other than universe",
            kinematics.get("base_frame", "universe") != "universe",
        ),
        ("free_flying_base", kinematics.get("free_flying_base")),
    ):
        if found:
            raise ConfigurationError(f"{WHERE} does not support {what}")


def _reference(model, table):
    """Configuration of the reference posture; unlisted joints are neutral."""
    where = f"{WHERE}.reference_posture"
    if not isinstance(table, dict) or not table:
        raise ConfigurationError(f"{where} must map joints to positions, got {table!r}")
    q = pin.neutral(model)
    for name, value in table.items():
        joint = model.joints[_joint(model, name, where)]
        values = _numbers(value, f"{where}.{name}")
        if joint.nv == 1 and joint.nq == 2 and len(values) == 1:
            # a continuous joint is stored as cos, sin; accept its angle
            values = np.array([np.cos(values[0]), np.sin(values[0])])
        if len(values) != joint.nq:
            raise ConfigurationError(
                f"{where}.{name} needs {joint.nq} values, got {len(values)}"
            )
        q[joint.idx_q : joint.idx_q + joint.nq] = values
    q = pin.normalize(model, q)
    if not np.isfinite(q).all():
        raise ConfigurationError(f"{where} has a zero quaternion")
    return q


def _candidates(model, loops, end, wanted):
    """Every place that can carry an error: ``{name: (kind, id, axis)}``.

    ``d_<axis>_<joint>`` for the joints that carry the marker or a loop, as for
    an open chain, then ``d_<axis>_loop_a_<loop>`` and ``..._loop_b_...`` for
    the frames of each loop, with rotations when the loop constrains one. A
    floating joint has no fixed geometry. ``wanted`` restricts the list.
    """
    from .parameter import FULL_PARAMTPL  # it imports .config, which imports this

    where = f"{WHERE}.parameters"
    used = [end] + [f for _, a, b, _ in loops for f in (a, b)]
    joints = {j for f in used for j in model.supports[_parent_joint(model, f)]}
    places = {}

    def add(name, place):
        if name in places:
            raise ConfigurationError(
                f"{WHERE}: parameter {name} is ambiguous, rename the loop"
            )
        places[name] = place

    for j in sorted(joints - {0}):
        if "FreeFlyer" not in model.joints[j].shortname():
            for k, axis in enumerate(FULL_PARAMTPL):
                add(f"{axis}_{model.names[j]}", ("joint", j, k))
    for name, a, b, axes in loops:
        for side, f in (("a", a), ("b", b)):
            for k, axis in enumerate(FULL_PARAMTPL[: 6 if max(axes) > 2 else 3]):
                add(f"{axis}_loop_{side}_{name}", ("frame", f, k))
    if wanted is None:
        return places
    if not isinstance(wanted, (list, tuple)) or not wanted:
        raise ConfigurationError(f"{where} must be a list of parameter names")
    unknown = [n for n in wanted if n not in list(places)]
    if unknown:
        raise ConfigurationError(f"{where}: unknown parameters {unknown}")
    return {n: place for n, place in places.items() if n in wanted}


def _parent_joint(model, frame):
    f = model.frames[frame]
    return f.parentJoint if hasattr(f, "parentJoint") else f.parent


def _joint_noise(config, model, value, measured):
    """Standard deviation of each measured joint, or None."""
    if value is None:
        return None
    where = f"{WHERE}.joint_noise_std"
    if isinstance(value, dict):
        names = [model.names[j] for j in measured]
        _mapping(value, where, names)
        value = [value[n] for n in names]
    noise = _numbers(value, where)
    if len(noise) not in (1, len(measured)) or (noise < 0).any():
        raise ConfigurationError(
            f"{where} must be one number, or one per measured joint, not negative"
        )
    estimation = (config.get("parameters") or {}).get("estimation") or {}
    if estimation.get("noise_std") != "per_posture":
        raise ConfigurationError(
            f"{where} needs parameters.estimation.noise_std: per_posture"
        )
    return np.broadcast_to(noise, len(measured)).tolist()


def parse_closed_loops(config, model):
    """Validate ``kinematics.closed_loops``; ``None`` when it is absent.

    Args:
        config: the unified calibration task configuration
        model: the tree model, cut once per loop

    Returns:
        ``loops`` (name, frame ids, axis indices), ``measured`` joint ids,
        ``coupling`` and ``reference`` configuration, as
        :class:`~figaroh.calibration._loop_solver.LoopSolver` takes them;
        ``parameters``, the candidates ``{name: (kind, id, axis)}``; and
        ``joint_noise_std``, one value per measured joint or None.

    Raises:
        ConfigurationError: naming the key, or the unsupported option.
    """
    table = (config.get("kinematics") or {}).get("closed_loops")
    if table is None:
        return None
    _mapping(
        table,
        WHERE,
        ("reference_posture", "loops"),
        ("couplings", "parameters", "joint_noise_std"),
    )
    _refuse_unsupported(config)

    # A misspelt name must not turn a measured joint into a passive one
    active = (config.get("joints") or {}).get("active_joints")
    if not active or not isinstance(active, (list, tuple)):
        raise ConfigurationError(
            f"{WHERE} needs joints.active_joints: the list of measured joints"
        )
    measured = [_joint(model, name, "joints.active_joints") for name in active]

    if not isinstance(table["loops"], (list, tuple)) or not table["loops"]:
        raise ConfigurationError(f"{WHERE}.loops must be a list of loops")
    loops = []
    for i, loop in enumerate(table["loops"]):
        where = f"{WHERE}.loops[{i}]"
        _mapping(loop, where, ("name", "frame_a", "frame_b", "axes"))
        name = str(loop["name"])
        if name in [known for known, *_ in loops]:
            raise ConfigurationError(f"{where}: name {name!r} is used twice")
        for key in ("frame_a", "frame_b"):
            if not isinstance(loop[key], str) or not model.existFrame(loop[key]):
                raise ConfigurationError(f"{where}.{key}: unknown frame {loop[key]!r}")
        axes = loop["axes"]
        if (
            not isinstance(axes, (list, tuple))
            or not axes
            or any(a not in AXES for a in axes)
            or len(set(axes)) != len(axes)
        ):
            raise ConfigurationError(
                f"{where}.axes must list distinct axes among {list(AXES)}, "
                f"got {axes!r}"
            )
        ids = [model.getFrameId(loop[key]) for key in ("frame_a", "frame_b")]
        loops.append((name, *ids, [AXES.index(a) for a in axes]))

    coupling = {}
    couplings = table.get("couplings") or {}
    if not isinstance(couplings, dict):
        raise ConfigurationError(f"{WHERE}.couplings must be a mapping")
    for name, value in couplings.items():
        where = f"{WHERE}.couplings.{name}"
        _mapping(value, where, ("joint", "ratio"))
        joint = _joint(model, name, f"{WHERE}.couplings")
        if joint not in measured:
            raise ConfigurationError(f"{where}: not one of joints.active_joints")
        ratio = _numbers(value["ratio"], f"{where}.ratio")
        if len(ratio) != 1:
            raise ConfigurationError(f"{where}.ratio must be one number")
        coupling[joint] = (_joint(model, value["joint"], where), float(ratio[0]))

    tool = (config.get("kinematics") or {}).get("tool_frame")
    if not isinstance(tool, str) or not model.existFrame(tool):
        raise ConfigurationError(f"kinematics.tool_frame: unknown frame {tool!r}")
    return {
        "loops": loops,
        "measured": measured,
        "coupling": coupling,
        "reference": _reference(model, table["reference_posture"]),
        "parameters": _candidates(
            model, loops, model.getFrameId(tool), table.get("parameters")
        ),
        "joint_noise_std": _joint_noise(
            config, model, table.get("joint_noise_std"), measured
        ),
    }


def build_solver(model, closed_loops) -> LoopSolver:
    """The loop solver of a parsed configuration, at its reference posture.

    Raises:
        LoopError: the mechanism cannot be solved, or does not nearly close at
            the reference posture.
    """
    solver = LoopSolver(
        model,
        closed_loops["loops"],
        closed_loops["measured"],
        closed_loops["coupling"],
    )
    solver.set_reference(closed_loops["reference"])
    return solver


def listed_problems(problems, path, remedy, advice=None) -> str:
    """Message that names the CSV row of every unusable posture."""
    lines = [f"  row {r}: {why}" for r, why in list(problems.items())[:_LISTED]]
    if len(problems) > _LISTED:
        lines.append(f"  and {len(problems) - _LISTED} more")
    if advice:
        lines.append(advice)
    return (
        f"{path}: unusable postures in CSV rows {list(problems)} (counted "
        f"from 0 after the header); {remedy}\n" + "\n".join(lines)
    )


def close_postures(solver, q, rows, path, remedy):
    """Solve the passive joints of every posture.

    Args:
        q: postures (n, nq); only the measured joints are read
        rows: the CSV row of each posture, counted from 0 after the header
        path: the data file, for messages
        remedy: how the user can exclude a row, for messages

    Returns:
        ``(q, regularity)``: the closed postures, and the smallest singular
        value on the path to each, relative to the reference posture.

    Raises:
        LoopError: naming the CSV row of every posture that does not close, or
            that is nearly singular.
    """
    closed, worst, end, problems = [], [], [], {}
    for row, posture in zip(rows, q):
        new, smallest, problem = solver.follow(posture[solver.iq])
        if problem:
            problems[int(row)] = problem
            continue
        closed.append(new)
        worst.append(smallest)
        end.append(solver.quality(new)[0])
    if problems:
        advice = None
        if len(problems) == len(q):
            advice = (
                "No posture can be used: check the reference posture, and the "
                "units, signs and zeros of the measured joints."
            )
        raise LoopError(listed_problems(problems, path, remedy, advice))
    # The limit on singular postures is relative to the reference. If that is
    # itself nearly singular next to the data, the limit means little.
    if end and np.median(end) > 1 / SINGULAR:
        logger.warning(
            "%s.reference_posture is nearly singular: a typical posture of %s "
            "is %.0f times more regular, so singular postures may go "
            "unnoticed. Choose a reference in the middle of the workspace",
            WHERE,
            path,
            np.median(end),
        )
    return np.array(closed).reshape(-1, solver.model.nq), np.array(worst)
