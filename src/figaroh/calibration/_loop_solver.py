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

"""Internal frame-based closure for a Pinocchio tree cut at each loop.

All twists are local and ordered linear then angular. Configuration vectors
use nq coordinates, while Newton steps and derivatives use nv velocities.
"""

import numpy as np
import pinocchio as pin

from figaroh.utils.error_handling import CalibrationError

AXES = ("x", "y", "z", "rx", "ry", "rz")
CLOSED = 1e-11  # loop error at convergence, m and rad
SINGULAR = 0.2  # smallest singular value, relative to the reference posture


class LoopError(CalibrationError):
    """A loop that cannot be solved, or postures that cannot be used."""


def log3_derivative(R):
    """``pin.Jlog3``, with a series near zero where it can return NaN."""
    w = pin.log3(R)
    if np.linalg.norm(w) > 1e-4:
        return pin.Jlog3(R)
    W = pin.skew(w)
    return np.eye(3) + W / 2 + W @ W / 12


class LoopSolver:
    """Closes the loops of a tree model with its passive joints.

    Args:
        loops: ``(name, frame id a, frame id b, axis indices)``
        measured: ids of the measured one-DoF joints
        coupling: ``{measured id: (other joint id, ratio)}``, meaning
            ``q = reading + ratio * q_other``
    """

    def __init__(self, model, loops, measured, coupling=None):
        self.model, self.data = model, model.createData()
        self.loops = []
        for name, a, b, axes in loops:
            if not (0 <= a < model.nframes and 0 <= b < model.nframes and a != b):
                raise LoopError(f"{name} requires two distinct model frames")
            axes = list(axes)
            if (
                not axes
                or len(set(axes)) != len(axes)
                or any(k not in range(len(AXES)) for k in axes)
            ):
                raise LoopError(f"{name} requires distinct axis indices from 0 to 5")
            self.loops.append((name, a, b, np.asarray(axes, dtype=int)))
        if not self.loops:
            raise LoopError("at least one loop is required")
        measured = tuple(measured)
        if len(set(measured)) != len(measured) or any(
            not 0 < j < model.njoints for j in measured
        ):
            raise LoopError("expected distinct measured joint ids")
        joints = [model.joints[j] for j in measured]
        for i, j in zip(measured, joints):
            if j.nv != 1:
                raise LoopError(
                    f"measured joint {model.names[i]} must have one degree of freedom"
                )
            if j.nq != 1:
                raise LoopError(
                    f"measured joint {model.names[i]} is continuous, which is not "
                    "supported: make it revolute"
                )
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
            if (
                j not in measured
                or not 0 < other < model.njoints
                or not np.isfinite(ratio)
            ):
                raise LoopError(
                    "invalid measured joint, passive joint or coupling ratio"
                )
            o = model.joints[other]
            if o.idx_v not in passive or o.nq != 1 or o.nv != 1:
                raise LoopError(
                    "a joint is coupled to one passive one-DoF joint, which must "
                    "not be continuous"
                )
            k = list(measured).index(j)
            self.C[k, o.idx_q] = ratio
            self.S[iv[k], list(passive).index(o.idx_v)] = ratio
        self.n_equations = sum(len(axes) for *_, axes in self.loops)
        self._check_dimensions()
        self.reference = None

    # ── loop error and its derivatives ──

    def update(self, q):
        pin.forwardKinematics(self.model, self.data, self._configuration(q))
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
        pin.computeJointJacobians(self.model, self.data, self._configuration(q))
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
        q = self._configuration(q)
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
                return None
            q, error, size = new, new_error, new_size
        return q if size < CLOSED else None

    def set_reference(self, q):
        """Check that the mechanism is solvable, and close the reference.

        Call it again after changing the placements in the model: the stored
        posture, its smallest singular value and its assembly belong to the
        geometry at the time of the call.
        """
        self.reference = None
        q = self._configuration(q)
        n = len(self.passive)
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
        if size == 0:
            size = 1.0  # coincident origins, use SI units
        row = np.concatenate(
            [[1 / size if k < 3 else 1.0 for k in axes] for *_, axes in self.loops]
        )
        linear = np.zeros(self.model.nv, dtype=bool)
        for j in list(self.model.joints)[1:]:
            name = j.shortname()
            if "FreeFlyer" in name or "Translation" in name:
                linear[j.idx_v : j.idx_v + 3] = True
            elif "Planar" in name:
                linear[j.idx_v : j.idx_v + 2] = True
            elif "ModelP" in name:
                linear[j.idx_v] = True
        column = np.where(linear[self.passive], size, 1.0)
        self._scales = row[:, None], column
        s = np.linalg.svd(self.scaled(closed), compute_uv=False)
        if s[-1] <= 1e-6 * s[0]:
            raise LoopError(
                f"rank {int((s > 1e-6 * s[0]).sum())} of {n} at the reference "
                "posture: it is singular, or a passive joint is free to move"
            )
        self.reference, self.s_ref = closed.copy(), s[-1]
        self.sign = np.linalg.slogdet(self.scaled(closed))[0]

    def scaled(self, q):
        row, column = self._scales
        return row * (self.jacobian(q) @ self.S) * column

    def quality(self, q):
        """Smallest singular value relative to the reference, and det sign."""
        if self.reference is None:
            raise LoopError("set a reference posture first")
        J = self.scaled(q)
        s = np.linalg.svd(J, compute_uv=False)
        return s[-1] / self.s_ref, np.linalg.slogdet(J)[0] == self.sign

    def tangent(self, q, d_reading):
        """Joint velocity that keeps the loops closed."""
        J = self.jacobian(q)
        d = self.E @ d_reading
        return d - self.S @ self._solve(J, J @ d)

    def follow(self, reading):
        """Move the readings on a straight path from the reference posture.

        Returns ``(q, worst quality on the path, problem)``; ``problem`` is
        ``None`` for a usable posture. The predicted step must be near the
        corrected one, to reduce the risk of switching assemblies, and
        no step may lose more than half of the smallest singular value.
        """
        if self.reference is None:
            raise LoopError("set a reference posture first")
        reading = np.asarray(reading, dtype=float)
        if reading.shape != self.iq.shape or not np.isfinite(reading).all():
            raise LoopError("expected one finite reading per measured joint")
        q = self.reference
        first, smallest = 0.1, 1e-4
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
                if now < SINGULAR:
                    return None, worst, f"path stops at a singular posture ({s:.0%})"
                return None, worst, f"loops do not close beyond {s:.0%} of the path"
        if worst < SINGULAR:
            return None, worst, "path approaches a singular posture"
        return q, worst, None

    def _check_dimensions(self):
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

    def _configuration(self, q):
        q = np.asarray(q, dtype=float)
        if (
            q.shape != (self.model.nq,)
            or not np.isfinite(q).all()
            or not pin.isNormalized(self.model, q, 1e-8)
        ):
            raise LoopError("expected a finite, normalized model configuration")
        return q

    def frame_derivatives(self, q, frame, joint_changes, frame_changes):
        """Local pose derivatives by placement parameters and sensor readings.

        Each changes mapping takes joint or frame ids to 6 x p matrices of
        local placement twists at fixed q. Both mappings use the same p
        columns. A parameter may affect multiple placements. Supply a
        regular closed posture, as returned by follow.
        """
        if not 0 <= frame < self.model.nframes:
            raise LoopError("invalid output frame")
        if any(not 0 < j < self.model.njoints for j in joint_changes):
            raise LoopError("invalid joint placement id")
        if any(not 0 <= f < self.model.nframes for f in frame_changes):
            raise LoopError("invalid frame placement id")
        J = self.jacobian(q)
        if np.max(np.abs(self.error(q))) >= CLOSED:
            raise LoopError("derivatives require a closed posture")
        changes = [*joint_changes.values(), *frame_changes.values()]
        p = changes[0].shape[1] if changes and changes[0].ndim == 2 else 0
        if any(block.shape != (6, p) for block in changes):
            raise LoopError("placement derivatives must share shape (6, p)")

        def twist(f):
            out = np.zeros((6, p))
            if joint_changes:
                reg = pin.computeFrameKinematicRegressor(
                    self.model, self.data, f, pin.LOCAL
                )
                for j, block in joint_changes.items():
                    out += reg[:, 6 * (j - 1) : 6 * j] @ block
            if f in frame_changes:
                out += frame_changes[f]
            return out

        # Differentiate r(q, x) = 0 for geometry and readings together.
        rhs = np.hstack([self.rows(twist), J @ self.E])
        dq = -self.S @ self._solve(J, rhs)
        dq[:, p:] += self.E
        pose = self.frame_jacobian(frame) @ dq
        pose[:, :p] += twist(frame)
        return pose[:, :p], pose[:, p:]

    def _solve(self, J, rhs):
        try:
            return np.linalg.solve(J @ self.S, rhs)
        except np.linalg.LinAlgError as exc:
            raise LoopError("singular passive Jacobian") from exc
