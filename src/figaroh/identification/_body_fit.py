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

"""Fit the ten inertial parameters of one rigid body (#339).

Shared by the payload (#303) and the force/torque sensor load (#304). The
parameters are those of Pinocchio: ``[m, mx, my, mz, Ixx, Ixy, Iyy, Ixz, Iyz,
Izz]``, with the inertia about the origin of the frame of the body.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pinocchio as pin

from figaroh.identification.physical_consistency import check_p10_feasibility
from figaroh.identification.physical_fit import (
    PhysicalPolicy,
    build_problem,
    solve_direct_effort_fit,
)

P10 = ("m", "mx", "my", "mz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz")
MASS_MIN = 1e-6  # kg
# Columns are compared for a body of this size, so that kg, kg·m and kg·m²
# are on one scale when the rank is decided.
LENGTH = 0.1  # m
P10_SCALE = np.array([1.0] + [LENGTH] * 3 + [LENGTH**2] * 6)
# Singular values below this fraction of the largest one are noise.
RANK_RTOL = 1e-5
# And so are those below this one per row: 1 kg, seen from a joint whose axis
# is vertical, leaves only rounding.
RANK_ATOL = 1e-9
# A parameter is undetermined when a direction the data cannot see contains
# more than this share of it.
NULL_SHARE = 1e-4
_PSD_TOL = -1e-9


def body_wrench_regressor(velocity, acceleration, gravity):
    """``Y`` of ``wrench = Y p10``: what moves one body, seen in its frame.

    All arguments are in the frame of the body: its spatial velocity and
    spatial acceleration, and the gravity vector. The wrench is the force and
    the moment about the origin of the frame that the support applies to the
    body.
    """
    a = pin.Motion(acceleration.linear - gravity, acceleration.angular)
    return pin.bodyRegressor(velocity, a)


@dataclass(frozen=True)
class BodyFit:
    """Least-squares fit of a body (the first ten values) and other terms."""

    x: np.ndarray
    determined: np.ndarray  # bool, per value
    covariance: np.ndarray  # zero for undetermined values
    gain: np.ndarray  # x changes by gain @ (change of the data)
    residual: np.ndarray  # of the data, not weighted
    rank: int
    dof: int
    limited: bool = False  # a physical limit changed the values
    failure: Optional[str] = None


def fit_body(A, b, scale, weight=None) -> BodyFit:
    """Fit ``A x = b``; the first ten columns are those of the body.

    Args:
        A, b: the rows.
        scale: typical size of each value, to decide the rank.
        weight: 1 / standard deviation of each row. The covariance then uses
            these instead of the residual.

    The unconstrained solution is kept when a body can have it. Otherwise the
    fit is solved again within the physical limits. The covariance is that of
    the unconstrained fit in both cases.
    """
    w = np.ones(len(b)) if weight is None else np.asarray(weight, dtype=float)
    Aw, bw = A * w[:, None] * scale, b * w
    if len(bw) < len(scale):  # empty rows, so that Vt holds every direction
        empty = len(scale) - len(bw)
        Aw = np.vstack([Aw, np.zeros((empty, len(scale)))])
        bw = np.append(bw, np.zeros(empty))
    U, s, Vt = np.linalg.svd(Aw, full_matrices=False)
    rank, determined = _rank(s, Vt, w)
    V = Vt[:rank].T
    null = Vt[rank:].T
    gain = scale[:, None] * (V / s[:rank]) @ (U[: len(b), :rank].T * w)
    x = gain @ b
    residual = b - A @ x
    dof = len(b) - rank
    variance = 1.0
    if weight is None:
        variance = float(residual @ residual) / dof if dof > 0 else np.nan
    half = (scale[:, None] * V / s[:rank]) * determined[:, None]
    fit = dict(
        determined=determined,
        covariance=variance * half @ half.T,
        gain=gain * determined[:, None],
        rank=rank,
        dof=dof,
    )
    if _possible(x[:10], determined[:10], null[:10]):
        return BodyFit(x=x, residual=residual, **fit)
    y, failure = _fit_within_limits(Aw, bw, x / scale)
    if failure:
        return BodyFit(x=x, residual=residual, failure=failure, **fit)
    change = np.linalg.norm(Aw @ (y - x / scale))
    if change <= 1e-4 * np.linalg.norm(bw):
        # only undetermined values had to change
        return BodyFit(x=x, residual=residual, **fit)
    y = y * scale
    return BodyFit(x=y, residual=b - A @ y, limited=True, **fit)


def _rank(s, Vt, w):
    rank = int(np.sum(s > max(RANK_RTOL * s[0], RANK_ATOL * np.linalg.norm(w))))
    return rank, np.linalg.norm(Vt[rank:].T, axis=1) <= NULL_SHARE


def determined_by(A, scale, weight):
    """Which values the rows determine (bool, per value), without any data."""
    R = np.linalg.qr(A * weight[:, None] * scale, mode="r")
    R = np.vstack([R, np.zeros((len(scale) - len(R), len(scale)))])
    _, s, Vt = np.linalg.svd(R)
    return _rank(s, Vt, weight)[1]


def _possible(p10, determined, null) -> bool:
    """Whether the values are certainly those of some body."""
    if determined.all():
        report = check_p10_feasibility(p10, mass_min=MASS_MIN, psd_eig_tol=_PSD_TOL)
        return report.status == "feasible"
    # a free inertia can be chosen for any positive mass and any centre
    free = null.shape[1] > 0 and np.linalg.matrix_rank(null[4:], tol=NULL_SHARE) == 6
    return bool(determined[:4].all() and free and p10[0] >= MASS_MIN)


def _fit_within_limits(Aw, bw, y):
    """``(scaled values, None)`` of the fit with a positive mass and a valid
    inertia, or ``(None, why it failed)``."""
    size = float(np.linalg.norm(bw)) or 1.0
    other = Aw[:, 10:]
    # what the other terms can explain says nothing about the body
    Q = np.zeros((len(bw), 0))
    if other.shape[1]:
        U, s, _ = np.linalg.svd(other, full_matrices=False)
        Q = U[:, s > RANK_RTOL * max(s[0], 1e-300)]
    Y = Aw[:, :10] - Q @ (Q.T @ Aw[:, :10])
    d = bw - Q @ (Q.T @ bw)
    names = [f"{key}_body" for key in P10]
    # a ball near the unconstrained solution, which the weight barely pulls to
    mass = max(float(y[0]), 0.1)
    centre = np.clip(y[1:4] * LENGTH / mass, -1.0, 1.0)
    ball = pin.Inertia(mass, centre, 0.4 * mass * LENGTH**2 * np.eye(3))
    problem = build_problem(
        Y / P10_SCALE / size,
        d / size,
        names,
        ["body"],
        prior=ball.toDynamicParameters(),
        policy=PhysicalPolicy(mass_min=MASS_MIN, prior_weight=1e-9),
    )
    record = solve_direct_effort_fit(problem)
    if not record.accepted:
        why = record.exception or f"solver status {record.solver_status}"
        return None, f"the fit within the physical limits failed: {why}"
    y = np.asarray(record.theta) / P10_SCALE
    rest = np.linalg.lstsq(other, bw - Aw[:, :10] @ y, rcond=RANK_RTOL)[0]
    return np.concatenate([y, rest]), None


def at_centre_of_mass(p10):
    """Centre of mass and inertia about it, and their derivative to ``p10``.

    Returns ``values`` (9,) and ``jacobian`` (9, 10): the three coordinates,
    then the inertia in the order of ``P10``. Axes are those of the frame.
    """
    m, h = p10[0], p10[1:4]
    values, J = np.zeros(9), np.zeros((9, 10))
    values[:3] = h / m
    J[:3, 0] = -h / m**2
    J[:3, 1:4] = np.eye(3) / m
    for row, (i, j) in enumerate(((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)), 3):
        same = float(i == j)
        shift = same * (h @ h) - h[i] * h[j]
        values[row] = p10[row + 1] - shift / m
        J[row, row + 1] = 1.0
        J[row, 0] = shift / m**2
        J[row, 1:4] = -2.0 * same * h / m
        J[row, 1 + i] += h[j] / m
        J[row, 1 + j] += h[i] / m
    return values, J
