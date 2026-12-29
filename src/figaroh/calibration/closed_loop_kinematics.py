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

"""Poses, derivatives and fits of robots with closed kinematic loops (#299).

:class:`ClosedLoopKinematics` replaces the open-chain forward kinematics of
:class:`~figaroh.calibration.base_calibration.BaseCalibration` when the
configuration has ``kinematics.closed_loops``. It knows joints, frames and
loops, and never a kind of robot. See docs/decisions/closed-loop-calibration.md.
"""

import logging
from contextlib import contextmanager

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

from ..utils.error_handling import CalibrationError
from . import estimation
from ._loop_solver import AXES, SINGULAR, LoopError
from .calibration_tools import cartesian_to_SE3
from .closed_loops import listed_problems
from .parameter import BASE_TPL, EE_TPL

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: A measured pose is wrong, or of another assembly, when it is this many times
#: further from the model than the expected errors explain
WRONG_POSE = 5.0
_ZERO_COLUMN = 1e-9  # relative to the largest: a parameter that moves nothing
_POSE_FLOOR = 1e-4  # m and rad, pose error allowed to a posture errors do not move
_HOLD = 1e-4  # a residual of 0.1 mm or mrad weighs as much as one prior deviation
_STEP = 1e-6  # finite difference of the cost function by the pose, m and rad
_TOOL = [f"{e}_1" for e in EE_TPL]


def placement_derivative(v):
    """Local twist of ``SE3(exp3(v[3:]), v[:3])`` by ``v``."""
    D = np.zeros((6, 6))
    D[:3, :3] = pin.exp3(v[3:]).T
    D[3:, 3:] = pin.Jexp3(v[3:])
    return D


def rpy_frame_derivative(v):
    """Local twist of ``cartesian_to_SE3(v)`` by ``v`` (roll, pitch, yaw)."""
    v = np.asarray(v, dtype=float)
    Rx = pin.rpy.rpyToMatrix(np.array([v[3], 0.0, 0.0]))
    Ry = pin.rpy.rpyToMatrix(np.array([0.0, v[4], 0.0]))
    D = np.zeros((6, 6))
    D[:3, :3] = pin.rpy.rpyToMatrix(v[3:]).T
    D[3:, 3] = [1, 0, 0]
    D[3:, 4] = Rx.T @ [0, 1, 0]
    D[3:, 5] = Rx.T @ Ry.T @ [0, 0, 1]
    return D


class ClosedLoopKinematics:
    """Pose of the marker with geometric errors and the loops closed.

    Args:
        solver: the :class:`~figaroh.calibration._loop_solver.LoopSolver`
        places: ``{parameter: (kind, id, axis)}``, the candidates of
            :func:`~figaroh.calibration.closed_loops.parse_closed_loops`
        end: id of the frame that carries the marker
    """

    def __init__(self, solver, places, end):
        self.solver, self.places, self.end = solver, places, end
        self._cache = {}
        self._twist = None

    # ── the mechanism, without the base and tool frames ──

    @contextmanager
    def _geometry(self, values):
        """The model with the errors ``values`` applied to its placements.

        Yields the local twist of each changed placement by the parameters,
        ``{id: 6 x p}`` for the joints and for the frames.
        """
        model = self.solver.model
        errors = {}
        for name, value in values.items():
            kind, i, k = self.places[name]
            # one frame may belong to two loops: its errors add up
            errors.setdefault((kind, i), np.zeros(6))[k] += value
        changes = {"joint": {}, "frame": {}}
        for (kind, i), v in errors.items():
            block = np.zeros((6, len(values)))
            D = placement_derivative(v)
            for c, name in enumerate(values):
                if self.places[name][:2] == (kind, i):
                    block[:, c] = D[:, self.places[name][2]]
            changes[kind][i] = block
        saved = {}
        try:
            for (kind, i), v in errors.items():
                delta = pin.SE3(pin.exp3(v[3:]), v[:3])
                if kind == "joint":
                    saved[kind, i] = model.jointPlacements[i].copy()
                    model.jointPlacements[i] = saved[kind, i] * delta
                else:
                    saved[kind, i] = model.frames[i].placement.copy()
                    model.frames[i].placement = saved[kind, i] * delta
            yield changes["joint"], changes["frame"]
        finally:
            for (kind, i), M in saved.items():
                if kind == "joint":
                    model.jointPlacements[i] = M
                else:
                    model.frames[i].placement = M

    def _solve(self, values, q, rows, derivatives):
        """Close every posture of ``q``; the last geometry is remembered."""
        q = np.asarray(q, dtype=float)
        key = (tuple(values.items()), q.shape, q.tobytes())
        if self._cache.get("key") != key:
            self._cache = {"key": key}
        cache = self._cache
        if ("Jx" if derivatives else "poses") in cache:
            return cache
        solver, known = self.solver, cache.get("q")
        closed, poses, Jx, Jm, failed = [], [], [], [], []
        with self._geometry(values) as (joints, frames):
            for i, start in enumerate(q):
                new = solver.close(start) if known is None else known[i]
                if new is None:
                    failed.append(int(rows[i]) if rows is not None else i)
                    continue
                solver.update(new)
                closed.append(new)
                poses.append(solver.data.oMf[self.end].copy())
                if derivatives and not failed:
                    by_x, by_reading = solver.frame_derivatives(
                        new, self.end, joints, frames
                    )
                    Jx.append(by_x)
                    Jm.append(by_reading)
        if failed:
            what = "CSV rows" if rows is not None else "postures"
            raise LoopError(
                f"the loops do not close at {what} {failed} with these "
                "geometric parameters"
            )
        cache.update(q=closed, poses=poses)
        if derivatives:
            cache["Jx"], cache["Jm"] = np.array(Jx), np.array(Jm)
        return cache

    def corrected_model(self, names, x):
        """Copy of the model with the fitted joint and loop-frame errors.

        Its passive joints are not solved; base and tool frames are left out.
        """
        with self._geometry(self._split(names, x)[0]):
            return self.solver.model.copy()

    def closure(self, names, x, q, rows):
        """How well the loops close at a solution, for the reports.

        Returns:
            dict: ``loops``, their names; ``worst_error`` with its ``unit``
            (m or rad), ``worst_error_loop``, ``worst_error_axis`` and
            ``worst_error_row``; ``smallest_regularity``, the smallest singular
            value of the passive joints relative to the reference posture, with
            ``smallest_regularity_row`` and the limit ``nearly_singular``; and
            ``other_assembly_rows``, the postures that are on the other side of
            a singular posture from the reference.
        """
        values = self._split(names, x)[0]
        closed = self._solve(values, q, rows, False)["q"]
        with self._geometry(values):
            errors = np.array([np.abs(self.solver.error(p)) for p in closed])
            quality = [self.solver.quality(p) for p in closed]
        components = [(name, k) for name, _, _, axes in self.solver.loops for k in axes]
        posture, c = np.unravel_index(errors.argmax(), errors.shape)
        loop, axis = components[c]
        regularity = np.array([s for s, _ in quality])
        return {
            "loops": [str(name) for name, *_ in self.solver.loops],
            "worst_error": float(errors[posture, c]),
            "unit": "m" if axis < 3 else "rad",
            "worst_error_loop": str(loop),
            "worst_error_axis": AXES[axis],
            "worst_error_row": int(rows[posture]),
            "smallest_regularity": float(regularity.min()),
            "smallest_regularity_row": int(rows[regularity.argmin()]),
            "nearly_singular": SINGULAR,
            "other_assembly_rows": [
                int(row) for row, (_, same) in zip(rows, quality) if not same
            ],
        }

    # ── the measured marker ──

    def _split(self, names, x):
        if len(names) != len(x):
            raise ValueError(f"{len(x)} values for {len(names)} parameters")
        unknown = [n for n in names if n not in {*self.places, *BASE_TPL, *_TOOL}]
        if unknown:
            raise CalibrationError(f"not parameters of this mechanism: {unknown}")
        value = dict(zip(names, np.asarray(x, dtype=float).tolist()))
        base, tool = (
            np.array([value.get(n, 0.0) for n in frame]) for frame in (BASE_TPL, _TOOL)
        )
        return {n: v for n, v in value.items() if n in self.places}, base, tool

    def poses(self, names, x, q, rows=None):
        """Marker pose at each posture of ``q``, as SE3.

        Raises:
            LoopError: naming the ``rows`` whose loops do not close.
        """
        values, base, tool = self._split(names, x)
        wMo, eMf = cartesian_to_SE3(base), cartesian_to_SE3(tool)
        if self._twist is not None:
            eMf = eMf * pin.exp6(pin.Motion(self._twist))
        return [wMo * M * eMf for M in self._solve(values, q, rows, False)["poses"]]

    def pose_vectors(self, names, x, q, rows=None):
        """:meth:`poses` as (postures, 6): position, then roll, pitch, yaw."""
        return np.array(
            [
                np.r_[M.translation, pin.rpy.matrixToRpy(M.rotation)]
                for M in self.poses(names, x, q, rows)
            ]
        ).reshape(-1, 6)

    def derivatives(self, names, x, q, rows=None):
        """Local twist of the marker by the parameters and by the readings.

        Returns:
            ``(Jx, Jm)``: (postures, 6, parameters) and (postures, 6, measured
            joints).
        """
        values, base, tool = self._split(names, x)
        cache = self._solve(values, q, rows, True)
        eMf = cartesian_to_SE3(tool)
        to_marker = eMf.inverse().action
        out = np.zeros((len(cache["q"]), 6, len(names)))
        inner = [i for i, n in enumerate(names) if n in values]
        out[:, :, inner] = to_marker @ cache["Jx"]
        by_base, by_tool = rpy_frame_derivative(base), rpy_frame_derivative(tool)
        for c, name in enumerate(names):
            if name in _TOOL:
                out[:, :, c] = by_tool[:, _TOOL.index(name)]
            elif name in BASE_TPL:
                column = by_base[:, BASE_TPL.index(name)]
                for i, M in enumerate(cache["poses"]):
                    out[i, :, c] = (M * eMf).inverse().action @ column
        return out, to_marker @ cache["Jm"]

    def by_twist(self, function, n):
        """Derivative of ``function()`` by a local twist of each marker pose.

        ``function`` reads the poses through this object. Row ``c * n + i`` of
        its result must depend on the pose of posture ``i`` only, so one
        central difference serves all postures, and no loop is solved again.

        Returns:
            (postures, components, 6)
        """
        columns = []
        try:
            for k in range(6):
                sides = []
                for step in (_STEP, -_STEP):
                    self._twist = np.zeros(6)
                    self._twist[k] = step
                    sides.append(np.array(function(), dtype=float))
                columns.append((sides[0] - sides[1]) / (2 * _STEP))
        finally:
            self._twist = None
        return np.array(columns).reshape(6, -1, n).transpose(2, 1, 0)


def _flat(J):
    """(postures, components, p) to the rows of ``PEE_measured``."""
    return J.transpose(1, 0, 2).reshape(-1, J.shape[2])


# ── what the calibrator asks for ────────────────────────────────


def measurement_jacobian(calib, names, x, q=None, rows=None):
    """Exact derivative of the pose error in the axes of the residual.

    Rows follow ``PEE_measured``. The error is that of
    ``BaseCalibration._compute_logmap_residuals``: in the marker's axes when
    the full pose is measured.
    """
    if q is None:
        q, rows = calib.q_measured, calib.loop_rows
    kin, n = calib._loop_kinematics, len(q)
    J = kin.derivatives(names, x, q, rows)[0]
    # The offset of a passive joint moves nothing. The selection normalises
    # every column, so rounding errors would pass for a parameter.
    size = np.sqrt((J**2).sum(axis=(0, 1)))
    J[:, :, size < _ZERO_COLUMN * size.max(initial=0.0)] = 0.0
    dofs = np.flatnonzero(calib.calib_config["measurability"])
    if len(dofs) < 6:
        # the unmeasured components change the axes of the others
        def error():
            est = kin.pose_vectors(names, x, q, rows)[:, dofs].T.flatten()
            return calib._compute_logmap_residuals(here, est, n_samples=n)

        here = kin.pose_vectors(names, x, q, rows)[:, dofs].T.flatten()
        J = kin.by_twist(error, n) @ J
    return _flat(J)


def _cost_by_twist(calib, x):
    """Derivative of the robot's cost function by the pose, by posture."""
    n, m = calib.calib_config["NbSample"], len(calib.PEE_measured)

    def cost():
        out = np.asarray(calib.cost_function(x))
        if len(out) != m:
            raise CalibrationError(
                f"the cost function returns {len(out)} rows for {m} measured "
                "values: with closed loops it must return the measurement "
                "residuals only. Regularise with estimation.method: map"
            )
        return out

    return calib._loop_kinematics.by_twist(cost, n)


def objective_jacobian(calib, x):
    """Derivative of ``calib._objective`` by ``param_name``."""
    cfg = calib.calib_config
    J = calib._loop_kinematics.derivatives(
        cfg["param_name"], x, calib.q_measured, calib.loop_rows
    )[0]
    J = estimation.whiten(calib, _flat(_cost_by_twist(calib, x) @ J))
    excluded = getattr(calib, "_excluded_rows", None)
    if excluded is not None and len(excluded):
        J[excluded] = 0.0
    weights = cfg.get("prior_weights")
    return J if weights is None else np.vstack([J, np.diag(weights)])


def minimise(calib, x0, method="lm", max_nfev=1000):
    """Least squares of ``calib._objective`` with exact derivatives.

    A free fit starts from one held near ``x0`` by the priors: from the nominal
    geometry, a weakly determined parameter can take it to a wrong minimum.

    A trial step to a geometry whose loops cannot close gets a large residual,
    so the optimiser rejects it and tries a shorter one
    (``calib.rejected_loop_steps`` counts them). The start must close.

    Raises:
        LoopError: naming the CSV rows that do not close at ``x0``.
    """
    cfg = calib.calib_config
    names, start = list(cfg["param_name"]), np.array(x0, dtype=float)
    first = calib._objective(start)
    too_large = np.full(len(first), 1e3 * (1.0 + np.abs(first).max(initial=0.0)))

    def objective(x):
        try:
            return calib._objective(x)
        except LoopError:
            calib.rejected_loop_steps += 1
            return too_large

    def jacobian(x):
        return objective_jacobian(calib, x)

    J = jacobian(start)
    size = np.linalg.norm(J, axis=0)
    scale = 1.0 / np.where(size > 0, size, 1.0)

    def fit(function, derivative, x, tol, method):
        return least_squares(
            function,
            x,
            jac=derivative,
            method=method,
            x_scale=scale,
            xtol=tol,
            ftol=tol,
            gtol=tol,
            max_nfev=max_nfev,
        )

    x, held = start, None
    if cfg.get("prior_weights") is None:
        priors = estimation.settings(cfg)["priors"]
        std = estimation.prior_std(
            names, calib.model, priors, calib.nuisance_param_names()
        )
        # in the units of the cost function, which may weight its residuals
        unit = np.linalg.norm(J) / np.linalg.norm(
            measurement_jacobian(calib, names, start)
        )
        hold = unit * _HOLD / std
        held = fit(
            lambda x: np.r_[objective(x), hold * (x - start)],
            lambda x: np.vstack([jacobian(x), np.diag(hold)]),
            start,
            1e-6,
            "lm",
        )
        x = held.x
    result = fit(objective, jacobian, x, 1e-13, method)
    if held is not None:
        result.nfev += held.nfev
    return result


# ── checks and noise of the data ────────────────────────────────


def _pose_error_ratio(calib, q, PEE, rows, frames=None):
    """Pose error of the nominal model over its expected size, by posture.

    The size comes from the prior of every candidate, so a posture where small
    errors move the pose a lot is allowed more. Unknown frames are fitted
    first, by a robust loss, so that wrong postures do not bend them; pass
    ``frames`` to use known values instead.

    Returns:
        ``(ratio per posture, {frame parameter: value})``
    """
    cfg, kin = calib.calib_config, calib._loop_kinematics
    n = len(q)
    c = len(PEE) // n
    dofs = np.flatnonzero(cfg["measurability"])
    unknown = calib._unknown_frame_names(cfg)
    names = unknown + list(kin.places)
    k = len(unknown)
    std = estimation.prior_std(names, calib.model, estimation.settings(cfg)["priors"])
    guess = frames
    if frames is None:
        guess = calib.initial_frame_guess() if unknown else {}
    x = np.array([guess.get(name, 0.0) for name in names])

    def error(f):
        est = kin.pose_vectors(names, np.r_[f, x[k:]], q, rows)
        return calib._compute_logmap_residuals(
            PEE, est[:, dofs].T.flatten(), n_samples=n
        )

    def ratio(f):
        r = error(f).reshape(c, n).T
        J = measurement_jacobian(calib, names, np.r_[f, x[k:]], q, rows)
        J = J.reshape(c, n, -1).transpose(1, 0, 2)[:, :, k:] * std[k:]
        cov = J @ J.transpose(0, 2, 1) + _POSE_FLOOR**2 * np.eye(c)
        L = np.linalg.cholesky(cov)
        return np.linalg.solve(L, r[:, :, None])[:, :, 0] / np.sqrt(c)

    if unknown and frames is None:
        if not set(unknown) <= set(guess):  # no closed form: start from a fit
            x[:k] = least_squares(error, x[:k]).x
        x[:k] = least_squares(lambda f: ratio(f).ravel(), x[:k], loss="cauchy").x
    return np.linalg.norm(ratio(x[:k]), axis=1), dict(zip(unknown, x[:k].tolist()))


def check_poses(calib, q, PEE, rows, path, remedy, frames=None):
    """Refuse measured poses that expected errors cannot explain.

    Args:
        q: closed postures; PEE: their measured poses, as ``PEE_measured``
        rows, path, remedy: as for
            :func:`~figaroh.calibration.closed_loops.close_postures`
        frames: values of the unknown frames; fitted when None

    Returns:
        the values of the unknown frames.

    Raises:
        LoopError: naming the CSV rows.
    """
    if not len(q):
        return frames or {}
    ratio, frames = _pose_error_ratio(calib, q, PEE, rows, frames)
    limit = WRONG_POSE * max(1.0, float(np.median(ratio)))
    problems = {
        int(rows[i]): f"the measured pose is {ratio[i]:.0f} times further from the "
        "nominal model than expected errors explain: another assembly of the "
        "loops, or a wrong measurement"
        for i in np.flatnonzero(ratio > limit)
    }
    if problems:
        raise LoopError(listed_problems(problems, path, remedy))
    return frames


def propagate_joint_noise(calib, frames):
    """Add the noise of the measured joints to that of each pose.

    The covariance of a posture gains ``J_m S_m J_m^T``, with ``J_m`` the
    derivative of the cost function's residual by the readings, at the nominal
    geometry. Its axes go in ``noise_rotation`` and its standard deviations in
    ``sample_noise_std``, which the estimation already weights by (#297).
    """
    noise = calib.calib_config["closed_loops"]["joint_noise_std"]
    if noise is None:
        return
    if calib.noise_rotation is not None and not calib._joint_noise_applied:
        raise CalibrationError(
            "closed_loops.joint_noise_std sets noise_rotation, which this "
            "calibrator already defines"
        )
    names = list(frames)
    x = np.array([frames[n] for n in names])
    Jm = calib._loop_kinematics.derivatives(
        names, x, calib.q_measured, calib.loop_rows
    )[1]
    with estimation._params(calib, names):
        J = _cost_by_twist(calib, x) @ Jm * np.asarray(noise)
    cov = J @ J.transpose(0, 2, 1)
    cov += np.array([np.diag(s**2) for s in calib.sample_noise_std])
    variance, axes = np.linalg.eigh(cov)
    calib.sample_noise_std, calib.noise_rotation = np.sqrt(variance), axes
    calib._joint_noise_applied = True
