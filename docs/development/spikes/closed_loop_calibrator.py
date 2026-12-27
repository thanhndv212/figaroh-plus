"""Prototype calibrator for robots with closed loops (#299); not library code.

One :class:`BaseCalibration` subclass, driven by the ``closed_loops`` section of
the configuration. It knows joints, frames, loops and measurements, and never a
kind of robot. ``closed_loop_prototype.py`` runs it on four invented mechanisms.
"""

from contextlib import contextmanager
from unittest import mock

import numpy as np
import pinocchio as pin
import yaml
from scipy.optimize import least_squares

from figaroh.calibration import base_calibration, estimation
from figaroh.calibration.base_calibration import BaseCalibration, CalibrationError
from figaroh.calibration.calibration_tools import (
    cartesian_to_SE3,
    select_identifiable_parameters,
)
from figaroh.calibration.parameter import BASE_TPL, EE_TPL, FULL_PARAMTPL

AXES = ("x", "y", "z", "rx", "ry", "rz")
CLOSED = 1e-11  # loop error at convergence, m and rad
SINGULAR = 0.2  # smallest singular value, relative to the reference posture
WRONG_POSE = 5.0  # pose error, in units of what the expected errors explain, and
# in units of the median posture when the errors are larger than expected


class LoopError(CalibrationError):
    """A loop that cannot be solved, or postures that cannot be used."""


def log3_derivative(R):
    """``pin.Jlog3``, with a series near zero where it can return NaN."""
    w = pin.log3(R)
    if np.linalg.norm(w) > 1e-4:
        return pin.Jlog3(R)
    W = pin.skew(w)
    return np.eye(3) + W / 2 + W @ W / 12


def placement_derivative(v):
    """Local twist of ``SE3(exp3(v[3:]), v[:3])`` by ``v``."""
    D = np.zeros((6, 6))
    D[:3, :3] = pin.exp3(v[3:]).T
    D[3:, 3:] = pin.Jexp3(v[3:])
    return D


def rpy_frame_derivative(v):
    """Local twist of ``cartesian_to_SE3(v)`` by ``v`` (roll, pitch, yaw)."""
    Rx = pin.rpy.rpyToMatrix(np.array([v[3], 0.0, 0.0]))
    Ry = pin.rpy.rpyToMatrix(np.array([0.0, v[4], 0.0]))
    D = np.zeros((6, 6))
    D[:3, :3] = pin.rpy.rpyToMatrix(np.asarray(v[3:], dtype=float)).T
    D[3:, 3] = [1, 0, 0]
    D[3:, 4] = Rx.T @ [0, 1, 0]
    D[3:, 5] = Rx.T @ Ry.T @ [0, 0, 1]
    return D


class LoopSolver:
    """Closes the loops of a tree model with its passive joints.

    Args:
        loops: ``(name, frame id a, frame id b, axis indices)``
        measured: ids of the measured one-DoF joints
        coupling: ``{measured id: (other joint id, ratio)}``, meaning
            ``q = reading + ratio * q_other``
    """

    def __init__(self, model, loops, measured, coupling=None):
        self.model, self.data, self.loops = model, model.createData(), loops
        joints = [model.joints[j] for j in measured]
        if any(j.nv != 1 or j.nq != 1 for j in joints):
            raise LoopError("measured joints must have one degree of freedom")
        self.iq = np.array([j.idx_q for j in joints], dtype=int)
        iv = np.array([j.idx_v for j in joints], dtype=int)
        passive = np.setdiff1d(np.arange(model.nv), iv)
        # joint velocity = S * passive velocity + E * rate of the readings
        self.passive = passive
        self.S = np.zeros((model.nv, len(passive)))
        self.S[passive, np.arange(len(passive))] = 1.0
        self.E = np.zeros((model.nv, len(iv)))
        self.E[iv, np.arange(len(iv))] = 1.0
        self.C = np.zeros((len(iv), model.nq))
        for j, (other, ratio) in (coupling or {}).items():
            o = model.joints[other]
            if o.idx_v not in passive or o.nq != 1:
                raise LoopError("a joint is coupled to one passive one-DoF joint")
            k = list(measured).index(j)
            self.C[k, o.idx_q] = ratio
            self.S[iv[k], list(passive).index(o.idx_v)] = ratio
        self.n_equations = sum(len(axes) for *_, axes in loops)
        self._scales = None

    # ── loop error and its derivatives ──

    def update(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)

    def _relative(self, loop):
        _, a, b, axes = loop
        return self.data.oMf[a].actInv(self.data.oMf[b]), a, b, axes

    def error(self, q):
        self.update(q)
        out = []
        for loop in self.loops:
            M, _, _, axes = self._relative(loop)
            out.append(np.r_[M.translation, pin.log3(M.rotation)][axes])
        return np.concatenate(out)

    def rows(self, twist_of):
        """Derivative of the loop error, given each frame's local twist."""
        out = []
        for loop in self.loops:
            M, a, b, axes = self._relative(loop)
            Ta, Tb, R = twist_of(a), twist_of(b), M.rotation
            linear = R @ Tb[:3] - Ta[:3] + pin.skew(M.translation) @ Ta[3:]
            angular = log3_derivative(R) @ (Tb[3:] - R.T @ Ta[3:])
            out.append(np.vstack([linear, angular])[axes])
        return np.vstack(out)

    def frame_jacobian(self, f):
        return pin.getFrameJacobian(self.model, self.data, f, pin.LOCAL)

    def jacobian(self, q):
        """Derivative of the loop error by every joint velocity."""
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.rows(self.frame_jacobian)

    # ── readings ──

    def readings(self, q):
        return q[self.iq] - self.C @ q

    def with_readings(self, q, reading):
        q = q.copy()
        q[self.iq] = reading + self.C @ q
        return q

    # ── closing the loops ──

    def close(self, q, max_iter=30):
        """Newton at constant readings; ``None`` when the loops do not close."""
        error = self.error(q)
        size = np.abs(error).max()
        for _ in range(max_iter):
            if size < CLOSED:
                return q
            step = np.linalg.lstsq(self.jacobian(q) @ self.S, -error, rcond=1e-12)[0]
            step = self.S @ step * min(1.0, 0.3 / max(np.abs(step).max(), 1e-300))
            for _ in range(6):
                new = pin.integrate(self.model, q, step)
                new_error = self.error(new)
                new_size = np.abs(new_error).max()
                if new_size < size or new_size < CLOSED:
                    break
                step = step / 2
            else:
                return q if size < 1e-9 else None  # rounding, or stuck
            q, error, size = new, new_error, new_size
        return q if size < CLOSED else None

    def set_reference(self, q):
        """Check that the mechanism is solvable, and close the reference."""
        n = self.S.shape[1]
        if self.n_equations != n:
            raise LoopError(
                f"the loops give {self.n_equations} equations for {n} passive "
                "velocities: "
                + (
                    "a passive joint is free to move"
                    if self.n_equations < n
                    else "measured joints are redundant, or an axis is "
                    "constrained that should not be"
                )
            )
        closed = self.close(q)
        if closed is None or np.abs(pin.difference(self.model, q, closed)).max() > 0.1:
            raise LoopError(
                "the loops do not nearly close at the reference posture (error "
                f"{np.abs(self.error(q)).max():.2g})"
            )
        # lengths made dimensionless by the size of the mechanism
        self.update(closed)
        points = [
            self.data.oMf[f].translation for _, a, b, _ in self.loops for f in (a, b)
        ]
        points += [M.translation for M in list(self.data.oMi)[1:]]
        size = np.linalg.norm(np.array(points) - np.mean(points, axis=0), axis=1).max()
        row = np.concatenate(
            [[1 / size if k < 3 else 1.0 for k in axes] for *_, axes in self.loops]
        )
        linear = np.zeros(self.model.nv, dtype=bool)
        for j in self.model.joints:
            name = j.shortname()
            if "FreeFlyer" in name:
                linear[j.idx_v : j.idx_v + 3] = True
            elif "ModelP" in name:
                linear[j.idx_v] = True
        column = np.where(linear[self.passive], size, 1.0)
        self._scales = row[:, None], column
        s = np.linalg.svd(self.scaled(closed), compute_uv=False)
        if s[-1] < 1e-6 * s[0]:
            raise LoopError(
                f"rank {int((s > 1e-6 * s[0]).sum())} of {n} at the reference "
                "posture: it is singular, or a passive joint is free to move"
            )
        self.reference, self.s_ref = closed, s[-1]
        self.sign = np.sign(np.linalg.det(self.scaled(closed)))

    def scaled(self, q):
        row, column = self._scales
        return row * (self.jacobian(q) @ self.S) * column

    def quality(self, q):
        """Smallest singular value relative to the reference, and det sign."""
        J = self.scaled(q)
        s = np.linalg.svd(J, compute_uv=False)
        return s[-1] / self.s_ref, np.sign(np.linalg.det(J)) == self.sign

    def tangent(self, q, d_reading):
        """Joint velocity that keeps the loops closed."""
        J = self.jacobian(q)
        d = self.E @ d_reading
        return d - self.S @ np.linalg.solve(J @ self.S, J @ d)

    def follow(self, reading, q=None, first=0.1, smallest=1e-4):
        """Move the readings on a straight path from the reference posture.

        Returns ``(q, worst quality on the path, problem)``; ``problem`` is
        ``None`` for a usable posture. The predicted step must be near the
        corrected one, so a solution cannot jump to another branch unseen, and
        no step may lose more than half of the smallest singular value.
        """
        q = self.reference if q is None else q
        start = self.readings(q)
        s, step, worst = 0.0, first, self.quality(q)[0]
        now = worst
        while s < 1.0:
            h = min(step, 1.0 - s)
            v = self.tangent(q, h * (reading - start))
            new = None
            if np.abs(v).max() < 0.5:
                guess = pin.integrate(self.model, q, v)
                new = self.close(
                    self.with_readings(guess, start + (s + h) * (reading - start))
                )
            if new is not None:
                gap = np.abs(pin.difference(self.model, guess, new)).max()
                quality, same = self.quality(new)
                if gap < 0.05 and same and quality > 0.5 * now:
                    q, s, now = new, s + h, quality
                    worst = min(worst, now)
                    step = min(1.5 * step, 0.25)
                    continue
            step = h / 2
            if step < smallest:
                if now < 0.2:
                    return None, worst, f"path stops at a singular posture ({s:.0%})"
                return None, worst, f"loops do not close beyond {s:.0%} of the path"
        return q, worst, None


class ClosedLoopCalibration(BaseCalibration):
    """Calibration of a tree whose loops are closed by the passive joints."""

    # ── configuration ──

    def load_param(self, config_file, setting_type="calibration"):
        super().load_param(config_file, setting_type)
        with open(config_file) as stream:
            task = yaml.safe_load(stream)["tasks"][setting_type]
        cfg, model = self.calib_config, self.model
        loops = task["kinematics"]["closed_loops"]
        names = task.get("joints", {}).get("active_joints") or []
        joints = set(model.names) - {"universe"}
        unknown = [n for n in names if n not in joints]
        if unknown or not names:
            raise LoopError(f"active_joints must name the measured joints: {unknown}")
        for key, bad in (
            (
                "calibration_level must be full_params",
                cfg["calib_model"] != "full_params",
            ),
            ("joint compliance", cfg["non_geom"]),
            ("several markers", cfg["NbMarkers"] != 1),
            ("sessions", bool(cfg["sessions"])),
            ("eye-hand calibration", cfg["base_to_ref_frame"] is not None),
            ("a base_frame other than universe", cfg["start_frame"] != "universe"),
        ):
            if bad:
                raise LoopError(f"not supported with closed loops: {key}")
        cfg["known_baseframe"] = loops.get("known_base_frame", False)
        cfg["known_tipframe"] = loops.get("known_tool_frame", False)

        self.loops = []
        for loop in loops["loops"]:
            ids = [model.getFrameId(loop[k]) for k in ("frame_a", "frame_b")]
            if max(ids) >= model.nframes:
                raise LoopError(f"loop {loop['name']}: unknown frame")
            axes = [AXES.index(a) for a in loop["axes"]]
            self.loops.append((loop["name"], *ids, axes))
        coupling = {
            model.getJointId(j): (model.getJointId(c["joint"]), float(c["ratio"]))
            for j, c in (loops.get("couplings") or {}).items()
        }
        self.solver = LoopSolver(model, self.loops, cfg["actJoint_idx"], coupling)
        q = pin.neutral(model)
        for name, value in loops["reference_posture"].items():
            if name not in joints:
                raise LoopError(f"reference_posture: unknown joint {name}")
            j = model.joints[model.getJointId(name)]
            q[j.idx_q : j.idx_q + j.nq] = value
        self.solver.set_reference(pin.normalize(model, q))
        self.joint_noise_std = loops.get("joint_noise_std")
        self._set_candidates(loops.get("parameters"))
        self._cache = {}

    def _set_candidates(self, wanted):
        """Every place that can carry an error: ``{name: (kind, id, axis)}``.

        ``d_<axis>_<joint>``, as for an open chain, and
        ``d_<axis>_loop_a_<loop>``, which the prior groups already understand.
        """
        model, places = self.model, {}
        for j in range(1, model.njoints):
            if model.joints[j].nv == 1:  # a floating joint has no geometry
                for k, tpl in enumerate(FULL_PARAMTPL):
                    places[f"{tpl}_{model.names[j]}"] = ("joint", j, k)
        for name, a, b, axes in self.loops:
            for side, f in (("a", a), ("b", b)):
                for k, tpl in enumerate(FULL_PARAMTPL):
                    if k < 3 or max(axes) > 2:
                        places[f"{tpl}_loop_{side}_{name}"] = ("frame", f, k)
        unknown = [n for n in wanted or [] if n not in places]
        if unknown:
            raise LoopError(f"closed_loops.parameters: unknown {unknown}")
        self.places = {n: places[n] for n in wanted or places}

    # ── geometry with parameters ──

    @contextmanager
    def _geometry(self, x):
        """The model with the errors ``x`` of ``param_name`` applied."""
        values = dict(zip(self.calib_config["param_name"], x))
        blocks = {}
        for name, value in values.items():
            if name in self.places:
                kind, i, k = self.places[name]
                blocks.setdefault((kind, i), np.zeros(6))[k] = value
        model, saved = self.model, {}
        for (kind, i), v in blocks.items():
            delta = pin.SE3(pin.exp3(v[3:]), v[:3])
            if kind == "joint":
                saved[kind, i] = model.jointPlacements[i].copy()
                model.jointPlacements[i] = saved[kind, i] * delta
            else:
                saved[kind, i] = model.frames[i].placement.copy()
                model.frames[i].placement = saved[kind, i] * delta
        frames = [
            np.array([values.get(n, 0.0) for n in names])
            for names in (BASE_TPL, [f"{e}_1" for e in EE_TPL])
        ]
        try:
            yield {key: placement_derivative(v) for key, v in blocks.items()}, frames
        finally:
            for (kind, i), M in saved.items():
                if kind == "joint":
                    model.jointPlacements[i] = M
                else:
                    model.frames[i].placement = M

    def evaluate(self, x, derivatives=False):
        """Poses at parameters ``x``, loops closed at every posture.

        With ``derivatives``, also the local twist of each pose by the
        parameters and by the readings (implicit function theorem).
        """
        names = self.calib_config["param_name"]
        key = (
            np.asarray(x, dtype=float).tobytes(),
            tuple(names),
            self.q_measured.tobytes(),
        )
        if self._cache.get("key") != key:
            self._cache = {"key": key}
        cache = self._cache
        if ("jacobians" if derivatives else "poses") in cache:
            return cache
        solver, end = self.solver, self.calib_config["IDX_TOOL"]
        poses, qs, Jx, Jm, failed = [], cache.get("q", []), [], [], []
        closed = bool(qs)
        with self._geometry(x) as (blocks, (base, tool)):
            wMo, eMf = cartesian_to_SE3(base), cartesian_to_SE3(tool)
            to_marker = eMf.inverse().action
            columns = {n: self.places[n] for n in names if n in self.places}
            for i, start in enumerate(self.q_measured):
                q = qs[i] if closed else solver.close(start)
                if q is None:
                    failed.append(i)
                    continue
                if not closed:
                    qs.append(q)
                solver.update(q)
                oMe = solver.data.oMf[end].copy()
                poses.append(wMo * oMe * eMf)
                if not derivatives:
                    continue
                J = solver.jacobian(q)

                def twist(f):
                    reg = pin.computeFrameKinematicRegressor(
                        self.model, solver.data, f, pin.LOCAL
                    )
                    out = np.zeros((6, len(names)))
                    for c, n in enumerate(names):
                        if n not in columns:
                            continue
                        kind, j, k = columns[n]
                        if kind == "joint":
                            block = reg[:, 6 * (j - 1) : 6 * j]
                            out[:, c] = block @ blocks[kind, j][:, k]
                        elif j == f:
                            out[:, c] = blocks[kind, j][:, k]
                    return out

                right = np.hstack([solver.rows(twist), J @ solver.E])
                dq = -solver.S @ np.linalg.solve(J @ solver.S, right)
                dq[:, len(names) :] += solver.E
                out = solver.frame_jacobian(end) @ dq
                out[:, : len(names)] += twist(end)
                out = to_marker @ out
                Db = (oMe * eMf).inverse().action @ rpy_frame_derivative(base)
                Dt = rpy_frame_derivative(tool)
                for k in range(6):
                    for name, D in ((BASE_TPL[k], Db), (f"{EE_TPL[k]}_1", Dt)):
                        if name in names:
                            out[:, names.index(name)] = D[:, k]
                Jx.append(out[:, : len(names)])
                Jm.append(out[:, len(names) :])
        if failed:
            raise LoopError(
                f"the loops stop closing during the fit at CSV rows {self._rows(failed)}"
            )
        cache.update(poses=poses, q=qs)
        if derivatives:
            cache["jacobians"] = np.array(Jx), np.array(Jm)
        return cache

    def _rows(self, samples):
        obs = self.observations
        if obs is None or obs.mask.sum() != len(self.q_measured):
            return list(samples)
        return obs.sample_index[obs.mask][list(samples)].tolist()

    # ── hooks of BaseCalibration ──

    def _measured_dofs(self):
        return np.flatnonzero(self.calib_config["measurability"])

    def get_pose_from_measure(self, res_):
        poses = self.evaluate(res_)["poses"]
        full = [np.r_[M.translation, pin.rpy.matrixToRpy(M.rotation)] for M in poses]
        return np.array(full).T[self._measured_dofs()].flatten()

    def measurement_jacobian(self, names, x, step=None):
        """Exact, in the axes of the residual (the measured body frame)."""
        cfg = self.calib_config
        saved, cfg["param_name"] = cfg["param_name"], list(names)
        try:
            J = self.evaluate(x, derivatives=True)["jacobians"][0]
        finally:
            cfg["param_name"] = saved
        J = J.transpose(1, 0, 2)[self._measured_dofs()].reshape(-1, len(names))
        # The offset of a passive joint moves nothing. The selection normalises
        # every column, so rounding errors would pass for a parameter.
        size = np.linalg.norm(J, axis=0)
        J[:, size < 1e-9 * size.max(initial=0.0)] = 0.0
        return J

    def cost_function(self, var):
        """Pose residual. A trial step to a geometry whose loops cannot close
        gets a large one, so that the optimiser rejects it and tries a shorter
        step; the start and the solution of a fit must close."""
        try:
            poses = self.get_pose_from_measure(var)
        except LoopError:
            if not self._can_reject:
                raise
            self.rejected_steps += 1
            return np.full(len(self.PEE_measured), 10.0)  # m, rad
        return self._compute_logmap_residuals(self.PEE_measured, poses)

    def _optimize_with_outlier_removal(self, var_init, *args, **kwargs):
        self.get_pose_from_measure(var_init)
        with self._rejecting():
            out = super()._optimize_with_outlier_removal(var_init, *args, **kwargs)
        self.get_pose_from_measure(out[0].x)
        return out

    _can_reject, rejected_steps = False, 0

    @contextmanager
    def _rejecting(self):
        self._can_reject, self.rejected_steps = True, 0
        try:
            yield
        finally:
            self._can_reject = False

    def load_data_set(self):
        super().load_data_set()
        self._close_postures()

    def _close_postures(self):
        """Solve every posture from the reference; report the unusable rows."""
        problems, qs, quality = {}, [], []
        for i, q in enumerate(self.q_measured):
            new, worst, problem = self.solver.follow(q[self.solver.iq])
            if problem is None and worst < SINGULAR:
                problem = f"nearly singular ({worst:.3f} of the reference)"
            if problem:
                problems[i] = problem
            qs.append(q if new is None else new)
            quality.append(worst)
        self.path_quality = np.array(quality)
        good = np.setdiff1d(np.arange(len(qs)), list(problems))
        with estimation._samples(self, good):
            self.q_measured = np.array(qs)[good]
            ratio = self._pose_error_ratio()
        self.pose_ratio = np.full(len(qs), np.nan)
        self.pose_ratio[good] = ratio
        limit = WRONG_POSE * max(1.0, np.median(ratio)) if len(good) else 0.0
        for i in good[ratio > limit]:
            problems[i] = (
                f"measured pose is {self.pose_ratio[i]:.0f} times further than "
                "expected errors explain: another assembly, or a wrong measurement"
            )
        self.problems = {self._rows([i])[0]: problems[i] for i in sorted(problems)}
        if problems:
            lines = [f"  row {row}: {why}" for row, why in self.problems.items()]
            raise LoopError("\n".join(["unusable postures (see del_list):"] + lines))
        self.q_measured = np.array(qs)
        self._propagate_joint_noise()

    def _pose_error_ratio(self):
        """Pose error of the nominal model over its expected size, by posture.

        The size comes from the prior of every candidate, so a posture where
        small errors move the pose a lot is allowed more. Unknown frames are
        fitted first, by a robust loss, so that wrong postures do not bend them.
        """
        cfg = self.calib_config
        frames = self.nuisance_param_names()
        names = frames + list(self.places)
        priors = estimation.settings(cfg)["priors"]
        std = estimation.prior_std(names, self.model, priors, frames)[len(frames) :]
        with estimation._params(self, names):
            guess = self.initial_frame_guess() if frames else {}
            x = np.array([guess.get(n, 0.0) for n in names])
            m, c = cfg["NbSample"], len(self._measured_dofs())

            def ratio(x):
                r = self.cost_function(x).reshape(c, m).T
                J = self.measurement_jacobian(names, x).reshape(c, m, -1)
                J = J.transpose(1, 0, 2)[:, :, len(frames) :] * std
                cov = J @ J.transpose(0, 2, 1) + 1e-8 * np.eye(c)
                L = np.linalg.cholesky(cov)
                return np.linalg.solve(L, r[:, :, None])[:, :, 0] / np.sqrt(c)

            if frames:

                def loss(f):
                    return ratio(np.r_[f, x[len(frames) :]]).flatten()

                fit = least_squares(loss, x[: len(frames)], loss="cauchy")
                x[: len(frames)] = fit.x
            return np.linalg.norm(ratio(x), axis=1)

    def _propagate_joint_noise(self):
        """Add ``J_m S_m J_m^T`` to the pose covariance of each posture.

        Its axes and standard deviations go in ``noise_rotation`` and
        ``sample_noise_std``, which the library already weights by (#297).
        """
        if self.joint_noise_std is None:
            return
        if not estimation.reads_posture_noise(self.calib_config):
            raise LoopError("joint_noise_std needs estimation.noise_std: per_posture")
        names = self.nuisance_param_names()
        with estimation._params(self, names):
            guess = self.initial_frame_guess() if names else {}
            x = np.array([guess.get(n, 0.0) for n in names])
            Jm = self.evaluate(x, derivatives=True)["jacobians"][1]
        Jm = Jm[:, self._measured_dofs()]
        cov = self.joint_noise_std**2 * Jm @ Jm.transpose(0, 2, 1)
        cov += np.array([np.diag(s**2) for s in self.sample_noise_std])
        values, vectors = np.linalg.eigh(cov)
        self.sample_noise_std, self.noise_rotation = np.sqrt(values), vectors

    def create_param_list(self, q=None):
        """Select on the measured postures, whatever the method."""
        cfg = self.calib_config
        candidates = list(self.places)
        if estimation.settings(cfg)["method"] != "structural":
            # library hook 1: this function lists the parameters of the
            # measured joints of an open chain
            with mock.patch.object(
                estimation, "joint_candidates", lambda *_: list(candidates)
            ):
                return super().create_param_list(q)
        nuisance = self.nuisance_param_names()
        names = nuisance + candidates
        tol = estimation.settings(cfg)["dependency_tol"]
        x = np.zeros(len(names))
        guess = self.initial_frame_guess() if nuisance else {}
        x[: len(nuisance)] = [guess.get(n, 0.0) for n in nuisance]
        J = self.measurement_jacobian(names, x)
        estimation.check_nuisance(J, names, nuisance, tol)
        kept, dropped = select_identifiable_parameters(J, names, nuisance, tol=tol)
        cfg["param_name"], cfg["absorbed_param_name"] = kept, dropped
        return True

    def _compute_validation_metrics(self):
        # library hook 2: it calls the open-chain kinematics by name
        def poses(model, data, x, q, cfg):
            return self.get_pose_from_measure(x)

        if self.calib_config.get("validation_data_file"):
            raise LoopError("a validation file is not supported by the prototype")
        with mock.patch.object(base_calibration, "calc_updated_fkm", poses):
            return super()._compute_validation_metrics()

    def redistribute_parameters(self):
        raise LoopError("corrections cannot be spread over the joints of a loop")

    # ── the same fit with the exact Jacobian (the library has no hook for it) ──

    def fit_exact(self, x0=None):
        """The library's objective, minimised with exact derivatives.

        A first fit is held near the nominal geometry by the priors. The free
        fit starts from it: from the nominal geometry, a weakly determined
        parameter can take it to a wrong minimum.
        """
        names = list(self.calib_config["param_name"])
        estimation.weight_structural(self)
        dofs, n = self._measured_dofs(), len(self.q_measured)

        def jacobian(x):
            J = self.evaluate(x, derivatives=True)["jacobians"][0]
            meas = self.PEE_measured.reshape(len(dofs), n)
            if len(dofs) == 6:  # residual log(meas^-1 est)
                for i, M in enumerate(self.evaluate(x)["poses"]):
                    J = J if i else J.copy()
                    J[i] = pin.Jlog6(cartesian_to_SE3(meas[:, i]).actInv(M)) @ J[i]
            J = J.transpose(1, 0, 2)[dofs].reshape(-1, len(names))
            return estimation.whiten(self, J)

        x0 = estimation._start(self, names) if x0 is None else x0
        scale = np.linalg.norm(jacobian(x0), axis=0)
        priors = estimation.settings(self.calib_config)["priors"]
        frames = [n for n in names if n in self.nuisance_param_names()]
        # a residual of 0.1 mm or mrad weighs as much as one prior deviation
        hold = 1e-4 / estimation.prior_std(names, self.model, priors, frames)
        hold[[n in frames for n in names]] = 0.0
        start = np.array(x0)

        def fit(x0, hold, tol):
            return least_squares(
                lambda x: np.r_[self._objective(x), hold * (x - start)], x0,
                jac=lambda x: np.vstack([jacobian(x), np.diag(hold)]),
                method="lm", x_scale=1 / scale, xtol=tol, ftol=tol, gtol=tol,
            )  # fmt: skip

        with self._rejecting():
            fit = fit(fit(x0, hold, 1e-6).x, 0 * hold, 1e-13)
        self.get_pose_from_measure(fit.x)
        return fit
