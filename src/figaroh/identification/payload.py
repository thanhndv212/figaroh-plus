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

"""Identify only the payload of a robot whose own model is known (#303)."""

import logging
import types
from dataclasses import replace

import numpy as np
import pinocchio as pin

from figaroh.data.trajectory import TrajectoryData
from figaroh.identification._body_fit import (
    P10,
    P10_SCALE,
    body_wrench_regressor,
    fit_body,
)
from figaroh.results._body import NO_NOMINAL, body_parameters
from figaroh.results._common import Meaning, build, covariance, joint_motion, parameter
from figaroh.results._identification import _JOINT
from figaroh.results.result import EstimationResult, HeldParameter, Method, Redundancy
from figaroh.tools._script import check_type, copy_robot
from figaroh.tools.stages import record_stage

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_FRICTION = {"viscous": "fv", "coulomb": "fs", "offset": "off"}


class _Recording:
    """The rows of one recording, joint by joint (all samples of a joint)."""

    def __init__(self, model, q0, frame, data, joints, static, links):
        n, nv = data.n_samples, model.nv
        moving = [_joint(model, name) for name in data.joint_names]
        rows = [_joint(model, name).idx_v for name in joints]
        columns = [data.joint_names.index(name) for name in joints]
        zero = np.zeros_like(data.q)
        dq, ddq = (zero, zero) if static else (data.dq, data.ddq)

        base = np.array(q0, dtype=float)
        neutral = pin.neutral(model)
        for joint in moving:
            base[joint.idx_q : joint.idx_q + joint.nq] = neutral[
                joint.idx_q : joint.idx_q + joint.nq
            ]
        index = [joint.idx_v for joint in moving]
        pose, v, a = np.zeros((n, nv)), np.zeros((n, nv)), np.zeros((n, nv))
        pose[:, index], v[:, index], a[:, index] = data.q, dq, ddq

        samples = np.flatnonzero(data.mask)
        shape = (len(samples), len(rows))
        self.body = np.zeros((*shape, 10))
        self.links = np.zeros((*shape, model.njoints - 1 if links else 0))
        effort = np.zeros(shape)
        work = model.createData()
        inertias = [body.toDynamicParameters() for body in model.inertias[1:]]
        for k, i in enumerate(samples):
            q = pin.integrate(model, base, pose[i])
            effort[k] = (
                data.effort[i, columns] - pin.rnea(model, work, q, v[i], a[i])[rows]
            )
            pin.forwardKinematics(model, work, q, v[i], a[i])
            pin.updateFramePlacement(model, work, frame)
            Y = body_wrench_regressor(
                pin.getFrameVelocity(model, work, frame, pin.LOCAL),
                pin.getFrameAcceleration(model, work, frame, pin.LOCAL),
                work.oMf[frame].rotation.T @ model.gravity.linear,
            )
            J = pin.computeFrameJacobian(model, work, q, frame, pin.LOCAL)
            self.body[k] = J[:, rows].T @ Y
            if links:
                W = pin.computeJointTorqueRegressor(model, work, q, v[i], a[i])[rows]
                for j, p in enumerate(inertias):
                    self.links[k, :, j] = W[:, 10 * j : 10 * j + 10] @ p
        self.n = len(samples)
        self.effort = effort.T.ravel()
        self.body = self.body.transpose(1, 0, 2).reshape(-1, 10)
        self.links = self.links.transpose(1, 0, 2).reshape(len(self.effort), -1)
        self.dq = dq[samples][:, columns]

    def friction(self, terms):
        """One block of columns per term, with one column per joint."""
        shapes = {
            "viscous": self.dq,
            "coulomb": np.sign(self.dq),
            "offset": np.ones_like(self.dq),
        }
        nj = self.dq.shape[1]
        out = np.zeros((self.n * nj, 0))
        for term in terms:
            block = np.zeros((self.n * nj, nj))
            for j in range(nj):
                block[j * self.n : (j + 1) * self.n, j] = shapes[term][:, j]
            out = np.hstack([out, block])
        return out


def _joint(model, name):
    if not model.existJointName(name):
        raise ValueError(
            f"joint '{name}' is not in the model, which has {list(model.names)[1:]}"
        )
    joint = model.joints[model.getJointId(name)]
    if joint.nv != 1:
        raise ValueError(f"joint '{name}' has {joint.nv} degrees of freedom, not 1")
    return joint


def _check_recording(what, data, model, joints, static):
    check_type(what, data, TrajectoryData)
    missing = [name for name in joints if name not in data.joint_names]
    if missing:
        raise ValueError(f"{what} has no joint {missing}; it has {data.joint_names}")
    columns = [data.joint_names.index(name) for name in joints]
    # only the efforts that are used must be joint efforts
    replace(
        data,
        joint_names=tuple(joints),
        q=data.q[:, columns],
        dq=None,
        ddq=None,
        effort=data.effort[:, columns],
        effort_kind=tuple(data.effort_kind[c] for c in columns),
        effort_unit=tuple(data.effort_unit[c] for c in columns),
        effort_raw=None,
        effort_raw_kind=(),
        effort_raw_unit=(),
        origin={},
    ).check_effort(model)
    if not data.mask.any():
        raise ValueError(f"{what}: the mask leaves no sample")
    given = [x for x in (data.dq, data.ddq) if x is not None]
    if static:
        if any(np.any(x) for x in given):
            raise ValueError(
                f"{what} has velocities or accelerations that are not zero, "
                "but static=True says that every sample is a posture at rest"
            )
    elif len(given) != 2:
        raise ValueError(
            f"{what} needs dq and ddq. Filter the positions and derive them, or "
            "pass static=True when every sample is a posture at rest"
        )


def _noise(effort_std, joints):
    if effort_std is None:
        return None
    if isinstance(effort_std, dict):
        if set(effort_std) != set(joints):
            raise ValueError(f"effort_std needs one value for each of {list(joints)}")
        effort_std = [effort_std[name] for name in joints]
    std = np.asarray(effort_std, dtype=float)
    if std.shape not in ((), (len(joints),)):
        raise ValueError(f"effort_std needs one value, or one for each of {joints}")
    std = np.broadcast_to(std, (len(joints),))
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("effort_std must be positive")
    return std


def identify_payload(
    robot,
    loaded,
    frame,
    *,
    unloaded=None,
    static=False,
    joints=None,
    friction=(),
    effort_std=None,
    link_mass_std=None,
) -> EstimationResult:
    """Identify the ten inertial parameters of what a robot carries.

    Experimental (#303). The parameters of the robot are held fixed. The
    function prints, plots and writes nothing, and changes no argument.

    Args:
        robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
            Pinocchio ``model`` and a reference posture ``q0``. Its model must
            not contain the payload. Joints that are not in the data stay at
            ``q0``.
        loaded (TrajectoryData): joint positions and efforts with the payload,
            in N·m and N. It needs ``dq`` and ``ddq`` unless ``static``. The
            signals are used as they are: filter them first.
        frame (str): the frame the payload is attached to, such as the flange.
        unloaded (TrajectoryData): the same motion without the payload. Errors
            of the robot model and friction that are common to both recordings
            then cancel. The samples need not match one to one.
        static (bool): every sample is a posture at rest. This gives the mass
            and the centre of mass, and no inertia.
        joints (list[str]): joints whose efforts are used; default all joints
            of ``loaded``.
        friction: terms to fit for each of ``joints``, out of ``"viscous"``,
            ``"coulomb"`` and ``"offset"``. With ``unloaded``, they are common
            to both recordings.
        effort_std: standard deviation of the effort noise, one value or one
            per joint (a sequence in the order of ``joints``, or a dict). It
            weights the fit. Without it all efforts weigh the same and the
            noise is taken from the residual.
        link_mass_std (float): relative standard deviation of the link masses
            of the robot model, such as 0.05. Its effect on the payload is
            added to the covariance. The estimate does not change.

    Returns:
        EstimationResult: ``m_payload``, ``mx_payload`` ... ``Izz_payload`` at
        ``frame``, ``cx_payload`` ... for the centre of mass, and
        ``Icxx_payload`` ... for the inertia about it. What the data does not
        determine has no value and states the reason. The status is ``failed``
        when no value could be computed.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the arguments do not match each other or the model.
    """
    check_type("loaded", loaded, TrajectoryData)
    robot = copy_robot(robot)
    model = robot.model
    if not model.existFrame(frame):
        raise ValueError(f"frame '{frame}' is not in the model")
    frame_id = model.getFrameId(frame)
    if model.frames[frame_id].parentJoint == 0:
        raise ValueError(f"frame '{frame}' does not move with any joint")
    joints = tuple(loaded.joint_names if joints is None else joints)
    if not joints or len(set(joints)) != len(joints):
        raise ValueError(f"joints must name each joint once: {joints}")
    friction = (friction,) if isinstance(friction, str) else tuple(friction)
    wrong = [term for term in friction if term not in _FRICTION]
    if wrong or len(set(friction)) != len(friction):
        raise ValueError(f"friction takes each of {tuple(_FRICTION)} once: {friction}")
    std = _noise(effort_std, joints)
    if link_mass_std is not None and not 0 < link_mass_std < 1:
        raise ValueError("link_mass_std is relative: give a value between 0 and 1")
    for what, data in (("loaded", loaded), ("unloaded", unloaded)):
        if data is not None:
            _check_recording(what, data, model, joints, static)

    run = types.SimpleNamespace(robot=robot, model=model, stages=[])
    q0 = getattr(robot, "q0", None)
    q0 = pin.neutral(model) if q0 is None else q0
    links = link_mass_std is not None
    recordings = [
        _Recording(model, q0, frame_id, data, joints, static, links)
        for data in (loaded, unloaded)
        if data is not None
    ]
    samples = sum(r.n for r in recordings)
    record_stage(run, "data", "ok", "given from memory", {"samples": (samples, "1")})

    A, b = _rows(recordings, friction)
    scale = np.concatenate(
        [P10_SCALE] * len(recordings) + [np.ones(len(friction) * len(joints))]
    )
    weight = None
    if std is not None:
        weight = np.concatenate([np.repeat(1.0 / std, r.n) for r in recordings])
    fit = fit_body(A, b, scale, weight)
    error = np.zeros_like(fit.covariance)
    if links:
        half = fit.gain @ np.vstack([r.links for r in recordings]) * link_mass_std
        error = half @ half.T
    return _result(
        run, fit, error, recordings, frame, joints, friction, std, link_mass_std, static
    )


def _rows(recordings, friction):
    """The payload, then the model error both recordings see, then friction."""
    b = np.concatenate([r.effort for r in recordings])
    terms = np.vstack([r.friction(friction) for r in recordings])
    Y = recordings[0].body
    if len(recordings) == 1:
        return np.hstack([Y, terms]), b
    both = np.vstack([r.body for r in recordings])
    payload = np.vstack([Y, np.zeros_like(recordings[1].body)])
    return np.hstack([payload, both, terms]), b


def _result(
    run, fit, error, recordings, frame, joints, friction, std, link_mass_std, static
):
    settings = {
        "frame": frame,
        "recordings": "loaded and unloaded" if len(recordings) == 2 else "loaded",
        "static": bool(static),
        "joints": list(joints),
        "friction": list(friction),
        "effort_std": None if std is None else std.tolist(),
        "link_mass_std": link_mass_std,
    }
    if std is None:
        name, kind = "least_squares", "least_squares"
    else:
        name, kind = "weighted_least_squares", "weighted_least_squares"
    method = Method(name, "payload", settings)

    why = fit.failure
    if why is None and not fit.determined[:10].any():
        why = "the data determines no parameter of the payload"
    if why is not None:
        logger.warning("the payload was not identified: %s", why)
        record_stage(run, "fit", "failed", why)
        return build(
            run, "identification", "failed", why, method, covariance_reason=why
        )

    metrics = {"rank": (fit.rank, "1")}
    first = 0
    residual = [[] for _ in joints]
    for r in recordings:
        for j in range(len(joints)):
            residual[j].append(fit.residual[first : first + r.n])
            first += r.n
    for joint, parts in zip(joints, residual):
        unit = "N·m" if joint_motion(run.model, joint) == "rad" else "N"
        rms = np.sqrt(np.mean(np.concatenate(parts) ** 2))
        metrics[f"residual_rms_{joint}"] = (float(rms), unit)
    if fit.determined[0]:
        noise = np.sqrt(fit.covariance[0, 0])
        metrics["mass_std_from_noise"] = (float(noise), "kg")
        if link_mass_std is not None:
            model_error = float(np.sqrt(error[0, 0]))
            metrics["mass_std_from_robot_model"] = (model_error, "kg")
    record_stage(run, "fit", "ok", "", metrics)
    record_stage(
        run,
        "physical",
        "ok",
        (
            "the data alone asks for an impossible body: these are the closest "
            "values with a positive mass and a valid inertia"
            if fit.limited
            else "the fit needed no physical limit"
        ),
        {"limit_active": (int(fit.limited), "1")},
    )

    total = fit.covariance + error
    no_std = None
    if not np.all(np.isfinite(total)):
        no_std = f"{fit.dof} residual degrees of freedom: noise cannot be estimated"
        total = np.zeros_like(total)
    unknown = (
        "postures at rest do not determine it"
        if static
        else "the recorded motion does not determine it"
    )
    parameters = body_parameters(
        "payload", "payload", frame, fit, total, unknown, no_std
    )
    names = [f"{key}_payload" for key in P10]
    index = list(range(10))
    first = 10 * len(recordings)
    for term in friction:
        key = _FRICTION[term]
        kind_, text, angular, linear = _JOINT[key]
        for joint in joints:
            known = bool(fit.determined[first])
            unit = angular if joint_motion(run.model, joint) == "rad" else linear
            reason = None if known else unknown
            parameters.append(
                parameter(
                    f"{key}_{joint}",
                    Meaning(kind_, f"{text} of joint {joint}", unit, joint),
                    "estimated" if known else "fixed",
                    None,
                    fit.x[first] if known else None,
                    np.sqrt(total[first, first]) if known and not no_std else None,
                    {
                        "nominal": NO_NOMINAL,
                        "estimate": reason,
                        "std": reason or no_std,
                    },
                )
            )
            names.append(f"{key}_{joint}")
            index.append(first)
            first += 1
    used = [(n, i) for n, i in zip(names, index) if fit.determined[i]]
    order = [i for _, i in used]
    cov = None
    if no_std is None:
        cov = covariance(kind, [n for n, _ in used], total[np.ix_(order, order)])
    return build(
        run,
        "identification",
        "ok",
        "",
        method,
        parameters=tuple(parameters),
        covariance=cov,
        covariance_reason=no_std,
        redundancy=Redundancy(
            held=tuple(
                HeldParameter(p.name, p.estimate_reason)
                for p in parameters
                if p.estimate is None
            )
        ),
    )
