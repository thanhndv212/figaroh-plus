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

"""Load and bias of a force/torque sensor, and the contact wrench (#304)."""

import logging
import types
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from figaroh.identification._body_fit import (
    P10,
    P10_SCALE,
    body_wrench_regressor,
    determined_by,
    fit_body,
)
from figaroh.identification._joint_states import joint_states
from figaroh.results._body import NO_NOMINAL, body_parameters
from figaroh.results._common import Meaning, build, covariance, parameter
from figaroh.results.result import EstimationResult, HeldParameter, Method, Redundancy
from figaroh.tools._script import check_type, copy_robot
from figaroh.tools.stages import record_stage

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

LOAD_ON_SENSOR = "load_on_sensor"
SENSOR_ON_LOAD = "sensor_on_load"
_SIGN = {SENSOR_ON_LOAD: 1.0, LOAD_ON_SENSOR: -1.0}
_WRENCH = ("fx", "fy", "fz", "tx", "ty", "tz")
_BIAS = tuple(f"bias_{key}" for key in _WRENCH)
_LOAD = tuple(f"{key}_load" for key in P10)
_TASK = "identification"
# Gravity directions that differ less than this (RMS, rad) do not separate the
# weight from the bias: a bias drift or a pose error would decide the result.
MIN_TILT = 0.05


@dataclass(frozen=True, eq=False)
class SensorMotion:
    """Motion of the frame of a force/torque sensor.

    Experimental (#304). Everything is in the axes of the sensor frame, one row
    per sample. Build it with :meth:`from_joints` or :meth:`from_poses`.

    Attributes:
        frame (str): name of the sensor frame.
        velocity: spatial velocity (n, 6), linear part first.
        acceleration: spatial acceleration (n, 6), without gravity.
        gravity: gravity vector (n, 3), in m/s².
        static (bool): every sample is taken as a posture at rest.
        robot: the robot of :meth:`from_joints`, None for poses.
    """

    frame: str
    velocity: np.ndarray
    acceleration: np.ndarray
    gravity: np.ndarray
    static: bool = False
    robot: Optional[object] = None

    def __post_init__(self):
        n = len(self.gravity)
        for key, size in (("velocity", 6), ("acceleration", 6), ("gravity", 3)):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (n, size):
                raise ValueError(f"{key} has shape {value.shape}, not {(n, size)}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{key} contains non-finite values")
            object.__setattr__(self, key, value)
        if n == 0:
            raise ValueError("the motion has no sample")

    @property
    def n_samples(self) -> int:
        return len(self.gravity)

    @classmethod
    def from_joints(
        cls, robot, frame, joint_names, q, dq=None, ddq=None, *, static=False
    ) -> "SensorMotion":
        """Motion of ``frame`` from the joints, through the robot model.

        Args:
            robot: a :class:`~figaroh.tools.robot.Robot`, or any object with a
                Pinocchio ``model`` and a reference posture ``q0``. Joints that
                are not in ``joint_names`` stay at ``q0``.
            frame (str): the sensor frame. Its origin is the point about which
                the sensor gives the moment.
            joint_names: the joint of each column of ``q``.
            q, dq, ddq: positions, velocities and accelerations
                (n_samples, n_joints). They are used as they are: filter first.
            static (bool): every sample is a posture at rest; ``dq`` and
                ``ddq`` are not used.
        """
        robot = copy_robot(robot)
        model = robot.model
        if not model.existFrame(frame):
            raise ValueError(f"frame '{frame}' is not in the model")
        frame_id = model.getFrameId(frame)
        names = [str(name) for name in joint_names]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"joint_names must name each joint once: {names}")
        q = np.asarray(q, dtype=float)
        if static:
            dq = ddq = np.zeros_like(q)
        elif dq is None or ddq is None:
            raise ValueError(
                "dq and ddq are needed. Filter the positions and derive them, or "
                "pass static=True when every sample is a posture at rest"
            )
        dq, ddq = np.asarray(dq, dtype=float), np.asarray(ddq, dtype=float)
        for key, value in (("q", q), ("dq", dq), ("ddq", ddq)):
            if value.ndim != 2 or value.shape != (len(q), len(names)):
                raise ValueError(
                    f"{key} has shape {value.shape}, not (n_samples, {len(names)})"
                )
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{key} contains non-finite values")
        q0 = getattr(robot, "q0", None)
        q0 = pin.neutral(model) if q0 is None else q0
        states = joint_states(model, q0, names, q, dq, ddq)
        v, a, g = np.zeros((len(q), 6)), np.zeros((len(q), 6)), np.zeros((len(q), 3))
        data = model.createData()
        for i in range(len(q)):
            pin.forwardKinematics(model, data, *states(i))
            pin.updateFramePlacement(model, data, frame_id)
            v[i] = pin.getFrameVelocity(model, data, frame_id, pin.LOCAL).vector
            a[i] = pin.getFrameAcceleration(model, data, frame_id, pin.LOCAL).vector
            g[i] = data.oMf[frame_id].rotation.T @ model.gravity.linear
        return cls(frame, v, a, g, bool(static), robot)

    @classmethod
    def from_poses(
        cls,
        t,
        position,
        rotation,
        *,
        frame="sensor",
        gravity=(0.0, 0.0, -9.81),
        static=False,
    ) -> "SensorMotion":
        """Motion from measured poses of the sensor frame, without a robot.

        Velocities and accelerations are the derivatives of splines through the
        poses. Noise grows strongly in them: filter the poses first.

        Args:
            t: times in s, strictly increasing. Not used when ``static``.
            position: origin of the sensor frame in a fixed frame (n, 3), in m.
                Not used when ``static``.
            rotation: orientations of the sensor frame in the fixed frame
                (n, 3, 3); their columns are the axes of the sensor.
            frame (str): name of the sensor frame, for the result.
            gravity: gravity vector in the fixed frame, in m/s².
            static (bool): every sample is a posture at rest.
        """
        R = np.asarray(rotation, dtype=float)
        if R.ndim != 3 or R.shape[1:] != (3, 3) or not len(R):
            raise ValueError(f"rotation has shape {R.shape}, not (n_samples, 3, 3)")
        n = len(R)
        if not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4) or np.any(
            np.linalg.det(R) < 0
        ):
            raise ValueError("rotation must hold rotation matrices")
        gravity = np.asarray(gravity, dtype=float)
        if gravity.shape != (3,) or not np.linalg.norm(gravity) > 0:
            raise ValueError("gravity must be a vector of 3 values that is not zero")
        g = np.einsum("nji,j->ni", R, gravity)
        v, a = np.zeros((n, 6)), np.zeros((n, 6))
        if not static:
            t = np.asarray(t, dtype=float)
            x = np.asarray(position, dtype=float)
            if t.shape != (n,) or x.shape != (n, 3):
                raise ValueError(
                    f"t and position have shapes {t.shape} and {x.shape}, "
                    f"not {(n,)} and {(n, 3)}"
                )
            if n < 4 or not np.all(np.diff(t) > 0):
                raise ValueError("t needs at least 4 strictly increasing times")
            path, turn = CubicSpline(t, x), RotationSpline(t, Rotation.from_matrix(R))
            v[:, :3] = np.einsum("nji,nj->ni", R, path(t, 1))
            v[:, 3:] = turn(t, 1)
            # the spatial acceleration, not that of the origin
            a[:, :3] = np.einsum("nji,nj->ni", R, path(t, 2))
            a[:, :3] -= np.cross(v[:, 3:], v[:, :3])
            a[:, 3:] = turn(t, 2)
        return cls(str(frame), v, a, g, bool(static))

    def _regressor(self, gravity=None):
        """``Y`` (n, 6, 10) of the wrench that the sensor applies to the load."""
        gravity = self.gravity if gravity is None else gravity
        rows = zip(self.velocity, self.acceleration, gravity)
        return np.array(
            [body_wrench_regressor(pin.Motion(v), pin.Motion(a), g) for v, a, g in rows]
        )


@dataclass(frozen=True, eq=False)
class ContactWrench:
    """The wrench that the environment applies to the load.

    Experimental (#304). Force first, then the moment about the origin of the
    chosen frame, in its axes.

    Attributes:
        wrench: (n, 6), in N and N·m.
        std: standard deviation of each value (n, 6), from the uncertainty of
            the load and the bias and, when it is known, the sensor noise.
        mean: mean wrench (6,).
        mean_std: its standard deviation (6,). The errors of the load and the
            bias are common to all samples, so they do not average out.
    """

    wrench: np.ndarray
    std: np.ndarray
    mean: np.ndarray
    mean_std: np.ndarray


def _check_wrench(wrench, motion, direction):
    check_type("motion", motion, SensorMotion)
    if direction not in _SIGN:
        raise ValueError(f"direction must be one of {tuple(_SIGN)}, not {direction!r}")
    wrench = np.asarray(wrench, dtype=float)
    if wrench.shape != (motion.n_samples, 6):
        raise ValueError(
            f"wrench has shape {wrench.shape}, not {(motion.n_samples, 6)}: one row "
            "of 3 forces and 3 moments for each sample of the motion"
        )
    return wrench


def _check_std(wrench_std):
    if wrench_std is None:
        return None
    std = np.asarray(wrench_std, dtype=float)
    if std.shape != (6,) or not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("wrench_std needs 6 positive values: 3 forces, 3 moments")
    return std


def _with_bias(Y, sign):
    n = len(Y)
    bias = np.broadcast_to(np.eye(6), (n, 6, 6))
    return np.concatenate([sign * Y, bias], axis=2)


def _tilt(gravity):
    """RMS spread of the gravity directions along three axes, and the gravity
    without the spread that is too small to use."""
    size = np.linalg.norm(gravity, axis=1).mean()
    mean = gravity.mean(axis=0)
    _, s, Vt = np.linalg.svd(gravity - mean, full_matrices=False)
    spread = np.zeros(3)
    spread[: len(s)] = s / np.sqrt(len(gravity)) / size
    keep = Vt[spread[: len(s)] >= MIN_TILT]
    return spread, mean + (gravity - mean) @ keep.T @ keep


def identify_sensor_load(
    motion, wrench, *, direction, wrench_std=None, mask=None
) -> EstimationResult:
    """Identify the load and the bias of a six-axis force/torque sensor.

    Experimental (#304). The load is everything that is mounted beyond the
    sensor. It must touch nothing else in the recording. The function prints,
    plots and writes nothing.

    Args:
        motion (SensorMotion): motion of the sensor frame.
        wrench: what the sensor reads (n_samples, 6): forces in N, then
            moments in N·m about the origin of the sensor frame, in its axes.
        direction (str): ``"load_on_sensor"`` when the sensor reads the wrench
            that the load applies to it, or ``"sensor_on_load"`` for the
            opposite. At rest, the force of the first one points down.
        wrench_std: standard deviation of the noise of the 6 channels. It
            weights the fit. Without it, it is taken from the residual of the
            forces and of the moments.
        mask: bool (n_samples,), the samples to use; default all.

    Returns:
        EstimationResult: ``m_load``, ``mx_load`` ... ``Izz_load`` at the
        sensor frame, ``cx_load`` ... for the centre of mass, ``Icxx_load`` ...
        for the inertia about it, and ``bias_fx`` ... ``bias_tz``. What the data
        does not determine has no value and states the reason.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the arguments do not match each other.
    """
    wrench = _check_wrench(wrench, motion, direction)
    given = _check_std(wrench_std)
    if mask is None:
        mask = np.ones(len(wrench), dtype=bool)
    mask = np.asarray(mask)
    if mask.shape != (len(wrench),) or mask.dtype != bool:
        raise ValueError(f"mask must be a bool array of shape {(len(wrench),)}")
    if not mask.any():
        raise ValueError("the mask leaves no sample")
    wrench = wrench[mask]
    if not np.all(np.isfinite(wrench)):
        raise ValueError("wrench contains non-finite values")
    motion = replace(
        motion,
        velocity=motion.velocity[mask],
        acceleration=motion.acceleration[mask],
        gravity=motion.gravity[mask],
    )
    n, sign = len(wrench), _SIGN[direction]
    model = getattr(motion.robot, "model", None)
    run = types.SimpleNamespace(robot=motion.robot, model=model, stages=[])
    record_stage(run, "data", "ok", "given from memory", {"samples": (n, "1")})

    A = _with_bias(motion._regressor(), sign).reshape(-1, 16)
    b = wrench.ravel()
    # a bias of 1 N, and the moment it has at the typical distance
    scale = np.concatenate([P10_SCALE, [1.0] * 3, [0.1] * 3])
    std = given
    if std is None:
        # forces and moments have different units: find the noise of each
        fit = fit_body(A, b, scale, np.tile([1.0] * 3 + [10.0] * 3, n))
        r = fit.residual.reshape(-1, 6)
        free = max(1.0 - fit.rank / len(b), 1.0 / len(b))
        noise = np.sqrt([np.mean(r[:, :3] ** 2), np.mean(r[:, 3:] ** 2)]) / free**0.5
        # exact data has no noise: keep the weights and the covariance finite
        size = np.sqrt(np.mean(wrench[:, :3] ** 2)) + 1e-9
        noise = np.maximum(noise, [1e-12 * size, 1e-13 * size])
        std = np.repeat(noise, 3)
    weight = np.tile(1.0 / std, n)
    fit = fit_body(A, b, scale, weight)

    spread, gravity = _tilt(motion.gravity)
    reasons = {}
    if np.any(spread < MIN_TILT):
        similar = _with_bias(motion._regressor(gravity), sign).reshape(-1, 16)
        weak = fit.determined & ~determined_by(similar, scale, weight)
        for i in np.flatnonzero(weak):
            reasons[i] = (
                "the orientations are too similar to separate the weight of the "
                f"load from the bias: tilt the sensor by more than {MIN_TILT} rad "
                "(RMS) about two axes"
            )
        known = fit.determined & ~weak
        both = np.outer(known, known)
        fit = replace(
            fit,
            determined=known,
            covariance=np.where(both, fit.covariance, 0.0),
            gain=fit.gain * known[:, None],
        )
    return _result(run, fit, motion, direction, std, given is not None, spread, reasons)


def _result(run, fit, motion, direction, std, given, spread, reasons):
    settings = {
        "frame": motion.frame,
        "direction": direction,
        "static": motion.static,
        "motion": "joints" if motion.robot is not None else "poses",
        "wrench_std": std.tolist(),
        "wrench_std_from": "user" if given else "residual",
    }
    method = Method("weighted_least_squares", "sensor_load", settings)
    why = fit.failure
    if why is None and not fit.determined.any():
        why = next(iter(reasons.values()), "the data determines no parameter")
    if why is not None:
        logger.warning("the sensor load was not identified: %s", why)
        record_stage(run, "fit", "failed", why)
        return build(run, _TASK, "failed", why, method, covariance_reason=why)

    residual = fit.residual.reshape(-1, 6)
    metrics = {"rank": (fit.rank, "1")}
    for i, key in enumerate(_WRENCH):
        rms = float(np.sqrt(np.mean(residual[:, i] ** 2)))
        metrics[f"residual_rms_{key}"] = (rms, "N" if i < 3 else "N·m")
    # the two largest are needed for the centre of mass
    metrics["tilt_first"] = (float(spread[0]), "rad")
    metrics["tilt_second"] = (float(spread[1]), "rad")
    record_stage(run, "fit", "ok", "", metrics)
    limited = (
        "the data alone asks for an impossible body: these are the closest values "
        "with a positive mass and a valid inertia"
    )
    record_stage(
        run,
        "physical",
        "ok",
        limited if fit.limited else "the fit needed no physical limit",
        {"limit_active": (int(fit.limited), "1")},
    )
    no_std = None
    if fit.dof <= 0 and not given:
        no_std = f"{fit.dof} residual degrees of freedom: noise cannot be estimated"
    unknown = (
        "postures at rest do not determine it"
        if motion.static
        else "the recorded motion does not determine it"
    )
    if reasons:
        unknown = next(iter(reasons.values()))
    elif not fit.determined[:4].all():
        unknown = "the recorded orientations do not separate the load from the bias"
    parameters = body_parameters(
        "load", "load", motion.frame, fit, fit.covariance, unknown, no_std
    )
    if motion.static:
        rest = "postures at rest do not determine it"
        parameters = [
            (
                replace(p, estimate_reason=rest, std_reason=rest)
                if p.kind == "inertia" and p.estimate is None
                else p
            )
            for p in parameters
        ]
    for i, name in enumerate(_BIAS, 10):
        known = bool(fit.determined[i])
        text = "Force" if i < 13 else "Moment"
        why = None if known else reasons.get(i, unknown)
        parameters.append(
            parameter(
                name,
                Meaning(
                    "sensor_bias",
                    f"{text} the sensor reads along {name[-1]} without any load, "
                    f"in frame {motion.frame}",
                    "N" if i < 13 else "N·m",
                    None,
                    motion.frame,
                ),
                "estimated" if known else "fixed",
                None,
                fit.x[i] if known else None,
                np.sqrt(fit.covariance[i, i]) if known and not no_std else None,
                {"nominal": NO_NOMINAL, "estimate": why, "std": why or no_std},
            )
        )
    cov = None
    if no_std is None:
        used = np.flatnonzero(fit.determined)
        names = [(_LOAD + _BIAS)[i] for i in used]
        cov = covariance(
            "weighted_least_squares", names, fit.covariance[np.ix_(used, used)]
        )
    return build(
        run,
        _TASK,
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


def compensate_wrench(result, motion, wrench, *, at=None) -> ContactWrench:
    """What the environment applies to the load, from what the sensor reads.

    Experimental (#304). Removes the bias, the weight and the inertial forces of
    the load. The result has the same sign whatever the ``direction`` of the
    sensor: a table that pushes the load up gives a force that points up.

    Args:
        result (EstimationResult): from :func:`identify_sensor_load`. The
            direction and the sensor frame are taken from it.
        motion (SensorMotion): motion of the sensor frame, in the same frame.
        wrench: what the sensor reads (n_samples, 6).
        at (pinocchio.SE3): pose of the chosen frame in the sensor frame, for a
            frame fixed to the load such as the tip of a tool. Default: the
            sensor frame.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: the arguments do not match, or the motion needs a parameter
            that ``result`` does not have.
    """
    check_type("result", result, EstimationResult)
    settings = result.method.settings
    if result.method.stage != "sensor_load":
        raise ValueError("result must come from identify_sensor_load()")
    if not result.valid:
        raise ValueError(f"result has no load: {result.status_reason}")
    direction = settings["direction"]
    wrench = _check_wrench(wrench, motion, direction)
    if motion.frame != settings["frame"]:
        raise ValueError(
            f"the motion is that of frame '{motion.frame}', and the load was "
            f"identified in frame '{settings['frame']}'"
        )
    if at is not None:
        check_type("at", at, pin.SE3)
    names = _LOAD + _BIAS
    values = [result.parameter(name).estimate for name in names]
    known = np.array([value is not None for value in values])
    x = np.array([0.0 if value is None else value for value in values])
    sign = _SIGN[direction]
    A = _with_bias(motion._regressor(), sign)
    needed = np.abs(A).max(axis=(0, 1)) > 1e-9
    missing = [name for name, k, u in zip(names, known, needed) if u and not k]
    if missing:
        hint = ""
        if all(name.startswith("I") for name in missing):
            hint = ". For slow motions, a motion with static=True neglects them"
        raise ValueError(
            f"result has no value for {missing}, which this motion needs{hint}"
        )
    # The sensor carries the load together with the environment, so what it
    # gives less than the load needs comes from the environment.
    T = np.eye(6) if at is None else at.inverse().toDualActionMatrix()
    contact = sign * (A @ x - wrench) @ T.T
    C = np.zeros((16, 16))
    if result.covariance is not None:
        index = [names.index(name) for name in result.covariance.names]
        C[np.ix_(index, index)] = result.covariance.matrix
        noise = T @ np.diag(np.square(settings["wrench_std"])) @ T.T
        TA = T @ A
        variance = np.einsum("nij,jk,nik->ni", TA, C, TA) + np.diag(noise)
        M = TA.mean(axis=0)
        mean_variance = np.diag(M @ C @ M.T + noise / len(wrench))
    else:
        variance = np.full(contact.shape, np.nan)
        mean_variance = np.full(6, np.nan)
    return ContactWrench(
        wrench=contact,
        std=np.sqrt(np.maximum(variance, 0.0)),
        mean=contact.mean(axis=0),
        mean_std=np.sqrt(np.maximum(mean_variance, 0.0)),
    )
