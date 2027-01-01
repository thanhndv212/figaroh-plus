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

"""Build the result of a calibration (#302)."""

import numpy as np
import pinocchio as pin

from figaroh.calibration import estimation
from figaroh.calibration.calibration_tools import cartesian_to_SE3
from figaroh.calibration.parameter import BASE_TPL, EE_TPL, ELAS_TPL, FULL_PARAMTPL
from figaroh.calibration.sessions import frame_labels, session_name

from ._common import (
    NOT_ESTIMATED,
    Meaning,
    build,
    covariance,
    declared_meanings,
    fit_record,
    joint_motion,
    parameter,
    unknown_parameter,
)
from .result import (
    FrameEstimate,
    HeldParameter,
    Method,
    ParameterCombination,
    Redundancy,
)

MEASUREMENT = "measurement"  # the frame the measured poses are given in
_COMPONENTS = ("x", "y", "z", "roll", "pitch", "yaw")
_COEFFICIENT_FLOOR = 1e-10  # below it, a term of a combination is rounding noise
_NOT_CONVERGED = "the fit failed"
_UNKNOWN_BEFORE = "the pose was not known before the run"


def _frame_slots(cfg):
    """The base (or camera) and tool frames, and their six parameter names."""
    camera = cfg.get("base_to_ref_frame")
    slots = []
    for s in frame_labels(cfg, "base"):
        frame = (
            {"role": "camera", "parent": cfg["ref_frame"], "child": camera}
            if camera is not None
            else {"role": "base", "parent": MEASUREMENT, "child": cfg["start_frame"]}
        )
        slots.append(({**frame, "session": s}, [session_name(n, s) for n in BASE_TPL]))
    for s in frame_labels(cfg, "tool"):
        for k in range(1, cfg["NbMarkers"] + 1):
            frame = {
                "role": "tool",
                "parent": cfg["end_frame"],
                "child": f"marker_{k}",
                "marker": k,
                "session": s,
            }
            names = [session_name(f"{e}_{k}", s) for e in EE_TPL]
            slots.append((frame, names))
    return slots


def _frame_meanings(slots):
    out = {}
    for frame, names in slots:
        of = "" if frame["session"] is None else f", session {frame['session']}"
        for k, name in enumerate(names):
            unit = "m" if k < 3 else "rad"
            what = f"{frame['child']} in {frame['parent']}{of}"
            out[name] = Meaning(
                f"{frame['role']}_frame",
                f"{_COMPONENTS[k]} of {what}"
                + ("" if k < 3 else " (R = Rz(yaw) Ry(pitch) Rx(roll))"),
                unit,
            )
    return out


def _place_meaning(name, owner, joint=None, body=None):
    """Meaning of ``d_<axis>_<owner>``."""
    k = next(i for i, t in enumerate(FULL_PARAMTPL) if name.startswith(f"{t}_"))
    axis = "xyz"[k % 3]
    what = (
        f"translation along {axis}"
        if k < 3
        else f"{axis} component of the rotation vector"
    )
    return Meaning(
        "joint_placement" if joint else "loop_frame",
        f"Correction of the placement of {owner}, in its nominal frame: {what}. "
        "Corrected placement = nominal * (exp(rotation vector), translation).",
        "m" if k < 3 else "rad",
        joint,
        body,
    )


def _loop_meanings(calib):
    model, out = calib.model, {}
    for name, (kind, i, _) in calib._loop_kinematics.places.items():
        if kind == "joint":
            joint = model.names[i]
            out[name] = _place_meaning(name, f"joint {joint}", joint=joint)
        else:
            frame = model.frames[i].name
            out[name] = _place_meaning(name, f"loop frame {frame}", body=frame)
    return out


def _joint_meanings(model):
    """Every joint parameter name an open chain can have."""
    out = {}
    for joint in list(model.names)[1:]:
        for t in FULL_PARAMTPL:
            name = f"{t}_{joint}"
            out[name] = _place_meaning(name, f"joint {joint}", joint=joint)
        for t in ELAS_TPL:
            unit = "m/N" if t.startswith("k_P") else "rad/(N·m)"
            out[f"{t}_{joint}"] = Meaning(
                "compliance",
                f"Compliance of joint {joint}: its position moves by this value "
                "times the gravity effort on the joint.",
                unit,
                joint,
            )
        j = model.joints[model.getJointId(joint)]
        for name, column in _offset_names(model, joint, j):
            out[name] = Meaning(
                "joint_offset",
                f"Offset of joint {joint}: true position = reported position + "
                "offset.",
                joint_motion(model, joint, column),
                joint,
            )
    return out


def _offset_names(model, joint, j):
    from figaroh.calibration.parameter import get_joint_offset

    # a joint may be the end of another's name: compare what precedes it
    names = [
        n
        for n in get_joint_offset(model, model.names)
        if n.endswith(f"_{joint}") and "_" not in n[: -len(joint) - 1]
    ]
    return [(n, i) for i, n in enumerate(names)] if len(names) == j.nv else []


def _frames(calib, slots, values, declared):
    """``values`` are the fitted ones, or ``None`` for an invalid result."""
    fitted = set(calib.calib_config["param_name"]) - set(declared)
    own_model = _measures_its_own_way(calib)
    out = []
    for frame, names in slots:
        used = tuple(n for n in names if n in fitted)
        held = tuple(n for n in names if n not in used)
        if not used:
            if not own_model:
                eye = {"xyz": (0.0,) * 3, "quaternion_xyzw": (0.0, 0.0, 0.0, 1.0)}
                out.append(FrameEstimate(state="fixed", **eye, **frame))
            continue
        pose = {"reason": _NOT_CONVERGED}
        if values is not None:
            M = cartesian_to_SE3([values.get(n, 0.0) for n in names])
            pose = {
                "xyz": tuple(M.translation.tolist()),
                "quaternion_xyzw": tuple(pin.Quaternion(M.rotation).coeffs().tolist()),
            }
        state = "partly_estimated" if held else "estimated"
        out.append(
            FrameEstimate(state=state, parameters=used, held=held, **pose, **frame)
        )
    return tuple(out)


def _measures_its_own_way(calib):
    from figaroh.calibration.base_calibration import BaseCalibration

    own = type(calib).get_pose_from_measure
    return own is not BaseCalibration.get_pose_from_measure


def _candidates(calib):
    cfg = calib.calib_config
    if calib._loop_solver is not None:
        return list(calib._loop_kinematics.places)
    report = cfg.get("estimation_report")
    if report is not None:
        return list(report["candidates"])
    return estimation.joint_candidates(
        calib.model, cfg
    ) + estimation.compliance_candidates(calib)


def _redundancy(calib, held):
    cfg = calib.calib_config
    report = cfg.get("estimation_report") or {}
    removed = {n for n, _ in report.get("removal_order", ())}
    absorbed = set(cfg.get("absorbed_param_name") or ())
    base = set(cfg.get("base_frame_row_names") or ())
    M = cfg.get("base_mapping_matrix_full")
    columns = list(cfg.get("base_mapping_param_names") or ()) if M is not None else []

    def reason(name):
        if name in base:
            return "the base frame takes its place"
        if name in absorbed:
            return "the data cannot separate it from the fitted parameters"
        if name in removed:
            return "left out by the parameter selection of the estimation method"
        if name in columns:
            return "depends on fitted parameters, see combinations"
        return "not identifiable from the measured quantity"

    combinations = []
    if M is not None:
        fitted = set(cfg["param_name"])
        for name, row in zip(cfg["base_mapping_row_names_full"], np.asarray(M)):
            terms = tuple(
                (c, float(v))
                for c, v in zip(columns, row)
                if abs(v) > _COEFFICIENT_FLOOR
            )
            if name in fitted and name not in base and len(terms) > 1:
                combinations.append(ParameterCombination(name, terms))
    return Redundancy(
        tuple(combinations), tuple(HeldParameter(n, reason(n)) for n in held)
    )


def _covariance(calib, names):
    """``(covariance, reason)``, one of them ``None``."""
    C = getattr(calib, "_C_param", None)
    if C is None:
        return None, (
            f"{getattr(calib, 'residual_dof', 0)} residual degrees of freedom: "
            "the noise cannot be estimated"
        )
    J = np.asarray(calib.LM_result.jac)
    size = np.linalg.norm(J, axis=0)
    if not np.all(size > 0) or np.linalg.matrix_rank(J / size) < len(names):
        return None, "the data does not determine all parameters"
    if not np.all(np.isfinite(C)):
        return None, "the covariance is not finite"
    prior = calib.calib_config.get("prior_noise") is not None
    return covariance("posterior" if prior else "least_squares", names, C), None


def _method(calib):
    cfg = calib.calib_config
    est = estimation.settings(cfg)
    report = cfg.get("estimation_report") or {}
    camera = cfg.get("base_to_ref_frame") is not None
    out = {
        "calibration_level": cfg["calib_model"],
        "include_non_geometric": bool(cfg.get("non_geom")),
        "closed_loops": calib._loop_solver is not None,
        "start_frame": cfg["start_frame"],
        "end_frame": cfg["end_frame"],
        # the frame the measured poses are given in
        "measured_in": cfg["start_frame"] if camera else MEASUREMENT,
        "measurability": [bool(m) for m in cfg["measurability"]],
    }
    if "noise_std" in report:
        out["noise_std"] = report["noise_std"]
        out["noise_source"] = report.get("noise_source")
    elif est.get("noise_std") is not None:
        out["noise_std"] = est["noise_std"]
    if est["measurement_noise"] is not None:
        out["measurement_noise"] = est["measurement_noise"]  # m and rad
    if cfg.get("prior_noise") is not None:
        out["priors"] = est["priors"]
        out["prior_scale"] = report.get("prior_scale")
    return Method(est["method"], "fit", out)


def calibration_result(calib, user_metadata=None):
    """See :meth:`BaseCalibration.estimation_result`."""
    fit = fit_record(calib)
    ok = fit.status == "ok"
    cfg = calib.calib_config
    names = list(cfg["param_name"])
    slots = _frame_slots(cfg)
    declared = declared_meanings(calib)
    loops = calib._loop_solver is not None
    # exact names, the more specific last: a session or a joint may have a
    # name that reads like another parameter
    meanings = {
        **(_loop_meanings(calib) if loops else _joint_meanings(calib.model)),
        **_frame_meanings(slots),
        **declared,
    }
    frame_names = {n for _, group in slots for n in group}
    cov, why = _covariance(calib, names) if ok else (None, _NOT_CONVERGED)
    std = None if cov is None else np.sqrt(np.diag(np.asarray(cov.matrix)))
    values = calib.var_ if ok else None

    parameters = []
    for i, name in enumerate(names):
        if name not in meanings:
            raise unknown_parameter(calib, name)
        joint = name not in frame_names and name not in declared
        parameters.append(
            parameter(
                name,
                meanings[name],
                "estimated",
                0.0 if joint else None,
                None if values is None else values[i],
                None if std is None else std[i],
                {
                    "nominal": "not given" if name in declared else _UNKNOWN_BEFORE,
                    "estimate": _NOT_CONVERGED if not ok else None,
                    "std": why,
                },
            )
        )
    held = [n for n in _candidates(calib) if n not in names]
    for name in held:
        if name not in meanings:
            raise unknown_parameter(calib, name)
        parameters.append(
            parameter(
                name, meanings[name], "fixed", 0.0, 0.0, None, {"std": NOT_ESTIMATED}
            )
        )
    metrics = []
    if ok:
        condition = calib.results_data.get("condition_number", float("nan"))
        metrics.append(("fit.condition_number", condition, "1"))
    return build(
        calib,
        "calibration",
        "ok" if ok else "failed",
        "" if ok else fit.reason or "the solver did not converge",
        _method(calib),
        metrics=metrics,
        user_metadata=user_metadata,
        parameters=tuple(parameters),
        covariance=cov,
        covariance_reason=why,
        frames=_frames(
            calib, slots, dict(zip(names, map(float, values))) if ok else None, declared
        ),
        redundancy=_redundancy(calib, held),
    )
