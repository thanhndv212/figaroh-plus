# Copyright [2021-2027] Thanh Nguyen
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

"""Choosing which calibration parameters to estimate, and how (#113).

``calib_config["estimation"]["method"]`` selects one of:

``structural`` (default)
    The structural base parameters from random configurations, then the
    data-level elimination of frame-absorbed parameters (#102). Unchanged
    behaviour. ``structural_selection`` picks how the independent columns
    are chosen among exactly dependent ones: ``lapack`` (default) takes the
    largest residual first, so the selected names follow the random draw
    (``random_seed``); ``ordered`` takes the first independent columns in
    joint order, which is the same for every draw (#204).
``excitation``
    Start from every joint parameter of the calibration level, drop exact
    dependencies on the measured postures, then remove, one at a time, the
    parameter whose predicted standard error is largest relative to its
    expected size, while that ratio exceeds ``excitation_k``. Kept
    parameters are estimated freely.
``map``
    Estimate every joint parameter with a zero-mean Gaussian prior of the
    given expected sizes (``priors``). Weakly excited directions stay near
    nominal; nothing is dropped.
``map_cv``
    ``map`` with the prior sizes scaled by a factor chosen by k-fold
    cross-validation over the training postures (optionally one factor per
    parameter group). Needs no robot-specific sizes.
``cv_subset``
    Nested parameter sets in the ``excitation`` removal order; the set size
    is chosen by k-fold cross-validation over the training postures.

With ``include_non_geometric`` every method also estimates one compliance gain
``k_<axis>_<joint>`` per active joint (#293). Outside ``structural`` the gains
are candidates like the joint parameters, and their expected size
``priors.compliance`` must be given: it has no default, because a plausible
value depends on the robot.

Nuisance parameters are always estimated freely (no prior): by default the
base and tool frames, or what the calibrator's
:meth:`~BaseCalibration.nuisance_param_names` returns (#210). Noise is
``noise_std`` in the units of the cost function's measurement residuals
(metres for position unless the robot's cost function weights them), or,
when ``None``, estimated from a free fit of the identifiable parameters.
``noise_std`` may also be one value per measurement component, given or
estimated (``per_component``); the measurement residuals are then whitened
before the fit, the prior weighting and the covariance (#215).
``per_posture`` takes one value per posture and component from the data
(CSV columns ``std_x1``, ...); it also weights the ``structural`` fit, which
reads no other ``noise_std`` (#297).
``measurement_noise`` gives the noise in m and rad instead, and weights every
method (#370).
That fit also gives ``excitation`` and ``cv_subset`` their Jacobian; it is
skipped for ``map`` and ``map_cv`` when ``noise_std`` is given, and a fit
that stops unconverged is logged and reported as ``prelim_converged`` (#211).
Selection runs once, in :meth:`BaseCalibration.create_param_list`; the
choices and diagnostics are stored in ``calib_config["estimation_report"]``.
See the guide ``docs/source/concepts/calibration_estimation.md``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy
from scipy.optimize import least_squares

from figaroh.data.observations import DOF

from .calibration_tools import (
    calc_updated_fkm,
    measurement_jacobian,
    select_identifiable_parameters,
)
from .config import _build_elastic_param_names
from .parameter import (
    ELAS_TPL,
    base_frame_names,
    get_fullparam_offset,
    get_joint_offset,
    session_frame_names,
)
from .sessions import SessionError, per_session_frames, posture_sessions

logger = logging.getLogger(__name__)

METHODS = ("structural", "excitation", "map", "map_cv", "cv_subset")
#: ``noise_std`` value asking for one noise estimate per measurement component
PER_COMPONENT = "per_component"
#: ``noise_std`` value reading one noise per posture and component (#297)
PER_POSTURE = "per_posture"
#: keys of ``estimation.measurement_noise``, in m and rad (#370)
NOISE_KINDS = ("position", "orientation")
STRUCTURAL_SELECTIONS = ("lapack", "ordered")
#: rad/(N m) for a revolute joint, m/N for a prismatic one (#293)
COMPLIANCE = "compliance"
GROUPS = ("translation", "rotation", "joint_offset", "prismatic_offset", COMPLIANCE)
# no entry for COMPLIANCE: a plausible size depends on the robot
DEFAULT_PRIORS = {
    "translation": 1e-3,  # m, placement translation
    "rotation": 2e-3,  # rad, placement rotation
    "joint_offset": 2e-2,  # rad, revolute joint-angle offset
    "prismatic_offset": 2e-3,  # m, prismatic joint offset
}
DEFAULTS = {
    "method": "structural",
    "priors": DEFAULT_PRIORS,
    "noise_std": None,
    "measurement_noise": None,
    "excitation_k": 1.0,
    "cv_folds": 5,
    "cv_seed": 0,
    "cv_multipliers": [0.1, 0.3, 1.0, 3.0, 10.0],
    "cv_per_group": False,
    "cv_sizes": None,
    "cv_rule": "min",
    "dependency_tol": 1e-7,
    "structural_selection": "lapack",
}
# with closed loops, 1e-7 keeps combinations that noise leaves uncertain by
# tenths of a radian (docs/decisions/closed-loop-calibration.md)
_CLOSED_LOOP_DEPENDENCY_TOL = 1e-4
# a compliance column below this norm is finite-difference noise: the joint
# carries no gravity torque on these postures (#293)
_ZERO_COMPLIANCE_COLUMN = 1e-8
# evaluation cap of the free fit behind the noise estimate and the
# excitation Jacobian (#211)
PRELIM_MAX_NFEV = 2000
_BASE_MAPPING_KEYS = (
    "base_mapping_matrix",
    "base_mapping_param_names",
    "base_mapping_row_names",
    "base_mapping_slice",
)
# whitening read by :func:`whiten` (#215), and the noise the user stated for
# the residuals it returns, read by :func:`noise_ratio` (#297)
_NOISE_KEYS = (
    "measurement_noise_std",
    "measurement_noise_ref",
    "measurement_noise_stated",
)


class EstimationError(ValueError):
    """Invalid estimation settings or data for the chosen method."""


def settings(calib_config: dict) -> dict:
    """``calib_config["estimation"]`` merged over :data:`DEFAULTS`."""
    user = dict(calib_config.get("estimation") or {})
    out = dict(DEFAULTS)
    if calib_config.get("closed_loops"):
        out["dependency_tol"] = _CLOSED_LOOP_DEPENDENCY_TOL
    out.update(user)
    out["priors"] = dict(DEFAULT_PRIORS, **(user.get("priors") or {}))
    if out["method"] not in METHODS:
        raise EstimationError(
            f"estimation.method '{out['method']}' not in {', '.join(METHODS)}"
        )
    unknown = set(out["priors"]) - set(GROUPS)
    if unknown:
        raise EstimationError(f"unknown prior groups {sorted(unknown)}")
    out["priors"] = {g: _prior_size(g, v) for g, v in out["priors"].items()}
    if out["structural_selection"] not in STRUCTURAL_SELECTIONS:
        raise EstimationError(
            "estimation.structural_selection must be one of "
            f"{', '.join(STRUCTURAL_SELECTIONS)}"
        )
    if out["cv_rule"] not in ("min", "one_se"):
        raise EstimationError("estimation.cv_rule must be 'min' or 'one_se'")
    _check_noise_setting(out["noise_std"])
    if out["measurement_noise"] is not None:
        if out["noise_std"] is not None:
            raise EstimationError(
                "give estimation.measurement_noise (m and rad) or "
                "estimation.noise_std (units of the residuals), not both"
            )
        out["measurement_noise"] = _physical_setting(out["measurement_noise"])
    return out


def _physical_setting(noise) -> Dict[str, float]:
    """The checked ``estimation.measurement_noise``, in m and rad (#370)."""
    where = "estimation.measurement_noise"
    if not isinstance(noise, dict) or not noise or set(noise) - set(NOISE_KINDS):
        raise EstimationError(
            f"{where} must be a mapping with the keys position (m) and "
            f"orientation (rad), not {noise!r}"
        )
    return {kind: _positive(f"{where}.{kind}", v) for kind, v in noise.items()}


def _prior_size(group: str, value) -> float:
    return _positive(f"estimation.priors.{group}", value)


def _positive(where: str, value) -> float:
    try:
        size = float(value)
    except (TypeError, ValueError):
        size = np.nan
    if isinstance(value, bool) or not 0 < size < np.inf:
        raise EstimationError(f"{where} must be a positive number, not {value!r}")
    return size


def _check_noise_setting(noise) -> None:
    if noise is None:
        return
    if isinstance(noise, str):
        if noise in (PER_COMPONENT, PER_POSTURE):
            return
        raise EstimationError(
            f"estimation.noise_std must be a number, a list of numbers, null, "
            f"'{PER_COMPONENT}' or '{PER_POSTURE}', not '{noise}'"
        )
    values = np.asarray(noise, dtype=float)
    if values.ndim > 1 or values.size == 0:
        raise EstimationError("estimation.noise_std must be a number or a flat list")
    if not np.all(np.isfinite(values) & (values > 0)):
        raise EstimationError("estimation.noise_std values must be positive")


# ── measurement noise per component (#215) and posture (#297) ───


def n_components(calib) -> int:
    """Measurement components per sample: ``len(PEE_measured) / NbSample``."""
    n = calib.calib_config["NbSample"]
    m = len(calib.PEE_measured)
    if n <= 0 or m % n:
        raise EstimationError(
            f"{m} measurements are not a whole number of components for " f"{n} samples"
        )
    return m // n


def _noise_rotation(calib, n_comp=None):
    """The calibrator's per-sample sensor-frame rotations, or None."""
    R = getattr(calib, "noise_rotation", None)
    if R is None:
        return None
    R = np.asarray(R, dtype=float)
    if n_comp is not None:
        n = calib.calib_config["NbSample"]
        if R.shape != (n, n_comp, n_comp):
            raise EstimationError(
                f"noise_rotation has shape {R.shape}, expected "
                f"({n}, {n_comp}, {n_comp}): one rotation per sample over "
                "the measurement components"
            )
        if not np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(n_comp), atol=1e-9):
            raise EstimationError("noise_rotation matrices must be orthonormal")
    return R


def whiten(calib, rows, sigma=None, ref=None):
    """Measurement rows of ``rows`` (residuals or Jacobian) whitened.

    Off (``rows`` returned as is) unless unequal noise is set
    (``calib_config["measurement_noise_std"]``): one value per component, or
    ``per_posture`` for those of ``calib.sample_noise_std`` (#297). The
    first ``len(PEE_measured)`` rows, DOF-major, are scaled by
    ``ref / sigma`` of their component, with ``ref`` the smallest sigma
    (``measurement_noise_ref``): the problem keeps one noise level ``ref``
    for the priors and the covariance. With per-sample rotations
    (``calib.noise_rotation``, R_i) the sensor-frame covariance
    Sigma = diag(sigma**2) becomes R_i Sigma R_i^T, and sample i's rows are
    multiplied by ref * R_i diag(1/sigma) R_i^T. Later rows are unchanged.
    ``sigma`` and ``ref`` override the configured values.
    """
    cfg = calib.calib_config
    if sigma is None:
        sigma = cfg.get("measurement_noise_std")
        ref = cfg.get("measurement_noise_ref")
    if sigma is None:
        return rows
    if isinstance(sigma, str):  # PER_POSTURE
        sigma = calib.sample_noise_std
    # (components, 1 or samples)
    sigma = np.atleast_2d(np.asarray(sigma, dtype=float)).T
    rows = np.array(rows, dtype=float)
    n, c = cfg["NbSample"], len(sigma)
    head = rows[: n * c].reshape((c, n) + rows.shape[1:])
    scale = (ref / sigma).reshape(sigma.shape + (1,) * (head.ndim - 2))
    R = _noise_rotation(calib)
    if R is None:
        head = head * scale
    else:
        sensor = np.einsum("ikc,ki...->ci...", R, head)
        head = np.einsum("ikc,ci...->ki...", R, sensor * scale)
    rows[: n * c] = head.reshape((n * c,) + rows.shape[1:])
    return rows


def component_noise(calib, residuals, n_params) -> np.ndarray:
    """Noise per measurement component from free-fit residuals.

    Each component's rows share the ``n_params`` degrees of freedom equally,
    so ``sigma_c = sqrt(sum r_c**2 / (NbSample - n_params / n_components))``.
    With ``calib.noise_rotation`` the residuals are first expressed in the
    sensor frame. The residuals hold the unmodelled systematic error too: the
    estimate is noise plus model error.
    """
    n, c = calib.calib_config["NbSample"], n_components(calib)
    r = np.asarray(residuals, dtype=float)[: n * c].reshape(c, n)
    R = _noise_rotation(calib)
    if R is not None:
        r = np.einsum("ikc,ki->ci", R, r)
    dof = n - n_params / c
    if dof <= 0:
        raise EstimationError(
            "too few samples to estimate the noise per component; set "
            "estimation.noise_std"
        )
    return np.sqrt(np.sum(r**2, axis=1) / dof)


def physical_noise(calib) -> Optional[np.ndarray]:
    """``estimation.measurement_noise`` in the units of the residuals (#370).

    One value per measurement component: the noise in m or rad times the
    weight the cost function gives that component
    (:attr:`BaseCalibration.residual_weights`). ``None`` when it is not set.
    """
    noise = settings(calib.calib_config)["measurement_noise"]
    if noise is None:
        return None
    where = "estimation.measurement_noise"
    cfg = calib.calib_config
    measured = np.flatnonzero(cfg["measurability"])
    n_comp = n_components(calib)
    if n_comp != len(measured) * cfg["NbMarkers"]:
        raise EstimationError(
            f"{where} needs measured positions and angles; this calibrator has "
            f"{n_comp} components of its own. Give estimation.noise_std, one "
            "value per component"
        )
    kinds = [NOISE_KINDS[int(dof >= 3)] for dof in measured]
    absent = sorted(set(kinds) - set(noise))
    if absent:
        raise EstimationError(f"{where} has no {absent[0]}, which is measured")
    weights = dict(zip(NOISE_KINDS, calib._declared_residual_weights()))
    sigma = [noise[kind] * weights[kind] for kind in kinds]
    return np.tile(sigma, cfg["NbMarkers"])


def reads_posture_noise(calib_config) -> bool:
    """Whether ``estimation.noise_std`` is ``per_posture`` (#297)."""
    noise = (calib_config.get("estimation") or {}).get("noise_std")
    return isinstance(noise, str) and noise == PER_POSTURE


def posture_noise(observations, path) -> np.ndarray:
    """Noise of each valid posture, (postures, components), from the data.

    Raises:
        EstimationError: a column is missing, or a value is not a positive
            number. CSV rows are counted from 0 after the header, like
            ``del_list``.
    """
    columns = [
        (i, d, f"std_{DOF[d]}{point}")
        for i, point in enumerate(observations.point_names)
        for d in range(6)
        if observations.measurability[i, d]
    ]
    std = observations.noise_std
    if std is None:
        std = np.full(observations.values.shape, np.nan)
    absent = [name for i, d, name in columns if np.all(np.isnan(std[:, i, d]))]
    if absent:
        raise EstimationError(
            f"{path}: estimation.noise_std is '{PER_POSTURE}' but the columns "
            f"{absent} are missing or empty"
        )
    keep = observations.mask
    values = np.column_stack([std[keep, i, d] for i, d, _ in columns])
    bad = [
        f"row {observations.sample_index[keep][s]}: {columns[c][2]} = {values[s, c]:g}"
        for s, c in np.argwhere(~(np.isfinite(values) & (values > 0)))
    ]
    if bad:
        more = f" and {len(bad) - 10} more" if len(bad) > 10 else ""
        raise EstimationError(
            f"{path}: the measurement noise must be a positive number in CSV "
            f"{', '.join(bad[:10])}{more} (rows counted from 0 after the header)"
        )
    return values


def _posture_sigma(calib) -> np.ndarray:
    """The checked ``calib.sample_noise_std``, (samples, components)."""
    shape = (calib.calib_config["NbSample"], n_components(calib))
    sigma = getattr(calib, "sample_noise_std", None)
    if sigma is None:
        raise EstimationError(
            f"estimation.noise_std is '{PER_POSTURE}': load the data, or set "
            "sample_noise_std, before the fit"
        )
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape != shape:
        raise EstimationError(
            f"sample_noise_std has shape {sigma.shape}, expected {shape}: one "
            "value per sample and measurement component"
        )
    bad = np.flatnonzero(~np.all(np.isfinite(sigma) & (sigma > 0), axis=1))
    if len(bad):
        raise EstimationError(
            f"sample_noise_std must be positive; samples {bad[:10].tolist()}"
        )
    return sigma


def _set_posture_noise(calib) -> float:
    """Turn on whitening by ``calib.sample_noise_std``; return the noise level.

    Without differences between the postures this is the noise per component.
    """
    sigma = _posture_sigma(calib)
    cfg = calib.calib_config
    if np.all(sigma == sigma[0]):
        return _set_component_noise(cfg, sigma[0])
    cfg["measurement_noise_std"] = PER_POSTURE
    cfg["measurement_noise_ref"] = float(np.min(sigma))
    return cfg["measurement_noise_ref"]


def weight_structural(calib) -> None:
    """Weight the ``structural`` fit by the noise stated for it.

    That is ``measurement_noise`` (#370) or the noise per posture (#297).
    Nothing changes for any other ``noise_std``, which this method does not
    read. The other methods set their noise in :func:`configure`.
    """
    cfg = calib.calib_config
    if settings(cfg)["method"] != "structural":
        return
    for key in _NOISE_KEYS:
        cfg.pop(key, None)
    if reads_posture_noise(cfg):
        _noise_rotation(calib, n_components(calib))
        cfg["measurement_noise_stated"] = _set_posture_noise(calib)
        return
    sigma = physical_noise(calib)
    if sigma is not None:
        _noise_rotation(calib, n_components(calib))
        cfg["measurement_noise_stated"] = _set_component_noise(cfg, sigma)


def noise_ratio(calib, result) -> Optional[dict]:
    """Observed over stated measurement noise after a fit (#297).

    ``None`` when the fit used no stated noise. The squared residuals, in
    units of the stated noise, are divided by the degrees of freedom the fit
    leaves them, ``sum(1 - h)`` with ``h`` the leverage of each row: the number
    of rows minus that of parameters in a free fit, more with priors. The
    expected ratio is 1; unmodelled errors raise it.

    Returns:
        ``{"overall": ratio, "per_component": [ratio, ...]}``, ``nan`` without
        degrees of freedom.
    """
    stated = calib.calib_config.get("measurement_noise_stated")
    if stated is None:
        return None
    m, c = len(calib.PEE_measured), n_components(calib)
    J = np.asarray(result.jac)
    kept = np.ones(m, dtype=bool)
    excluded = getattr(calib, "_excluded_rows", None)
    if excluded is not None:
        kept[excluded] = False
    # columns scaled first: metres, radians and compliance gains differ widely
    size = np.linalg.norm(J, axis=0)
    U, s, _ = np.linalg.svd(J / np.where(size > 0, size, 1.0), full_matrices=False)
    U = U[:m, s > s[0] * max(J.shape) * np.finfo(float).eps]
    leverage = np.sum(U**2, axis=1)
    free = np.where(kept, 1.0 - leverage, 0.0).reshape(c, -1).sum(axis=1)
    square = np.where(kept, np.asarray(result.fun)[:m] / stated, 0.0) ** 2
    square = square.reshape(c, -1).sum(axis=1)

    def ratio(total, dof):
        return float(np.sqrt(total / dof)) if dof > 1e-6 else float("nan")

    return {
        "overall": ratio(square.sum(), free.sum()),
        "per_component": [ratio(s, f) for s, f in zip(square, free)],
    }


# ── candidates and priors ──────────────────────────────────────


def joint_candidates(model, calib_config: dict) -> List[str]:
    """Every joint parameter of the calibration level, in joint order.

    With closed loops, those of the passive joints and loop frames too.
    """
    if calib_config.get("closed_loops"):
        return list(calib_config["closed_loops"]["parameters"])
    act = [model.names[j] for j in calib_config["actJoint_idx"]]
    if calib_config["calib_model"] == "full_params":
        return list(get_fullparam_offset(act))
    names = list(get_joint_offset(model, act))  # covers every model joint
    by_joint = {n.split("_", 1)[1]: n for n in names}
    return [by_joint[j] for j in act if j in by_joint]


def compliance_candidates(calib) -> List[str]:
    """One compliance gain per active joint, or none without ``non_geom``."""
    if not calib.calib_config.get("non_geom"):
        return []
    return _build_elastic_param_names(calib, calib.calib_config["actJoint_idx"])


def _is_compliance(name: str) -> bool:
    return name.startswith(tuple(f"{k}_" for k in ELAS_TPL))


def _joint_axis(model, joint: str):
    """('R' or 'P', axis letter) for an axis-aligned 1-DoF joint, else None."""
    if model is None or not model.existJointName(joint):
        return None
    short = model.joints[model.getJointId(joint)].shortname()
    tail = short.replace("JointModel", "")
    if len(tail) == 2 and tail[0] in "RP" and tail[1] in "XYZ":
        return tail[0], tail[1].lower()
    return None


def prior_group(name: str, model) -> Optional[str]:
    """Prior group of a parameter name; ``None`` for frame parameters.

    Raises:
        EstimationError: The name is neither a frame, a joint nor a
            compliance parameter, so it has no expected size.
    """
    if _is_compliance(name):
        return COMPLIANCE
    if name.startswith("d_"):  # before the frames: a joint may be named KNEE
        _, kind, joint = name.split("_", 2)
        axis = _joint_axis(model, joint)
        if axis == ("R", kind[-1]) and kind.startswith("phi"):
            return "joint_offset"
        if axis == ("P", kind[-1]) and kind.startswith("p"):
            return "prismatic_offset"
        return "rotation" if kind.startswith("phi") else "translation"
    if name.startswith("offsetP"):
        return "prismatic_offset"
    if name.startswith("offset"):
        return "joint_offset"
    if name.startswith("base_") or "EE" in name:
        return None
    raise EstimationError(f"parameter '{name}' belongs to no prior group")


def prior_std(
    names: Sequence[str], model, priors: Dict[str, float], nuisance=()
) -> np.ndarray:
    """Expected size per parameter; ``inf`` for frame and nuisance parameters."""
    nuisance = set(nuisance)
    out = []
    for n in names:
        group = None if n in nuisance else prior_group(n, model)
        out.append(np.inf if group is None else float(priors[group]))
    return np.array(out)


# ── fitting helpers ─────────────────────────────────────────────


def _sample_rows(n: int, ndof: int, idx) -> np.ndarray:
    """Rows of a DOF-major measurement vector that belong to samples ``idx``."""
    idx = np.asarray(idx)
    return np.concatenate([d * n + idx for d in range(ndof)])


@contextmanager
def _samples(calib, idx):
    """Restrict the calibrator's measurements to sample indices ``idx``.

    Slices ``q_measured``, ``PEE_measured`` and every attribute named in
    ``calib.per_sample_attributes`` (first axis), and the payload and session
    labels, and sets ``NbSample``.
    """
    cfg = calib.calib_config
    n = cfg["NbSample"]
    pee = np.asarray(calib.PEE_measured)
    ndof = pee.size // n
    extra = tuple(getattr(calib, "per_sample_attributes", ()))
    for a in ("noise_rotation", "sample_noise_std", "loop_rows"):
        if getattr(calib, a, None) is not None and a not in extra:
            extra += (a,)
    saved = (calib.q_measured, calib.PEE_measured, n)
    labels = {
        key: cfg[key]
        for key in ("sample_payload", "sample_session")
        if cfg.get(key) is not None
    }
    saved_extra = {a: getattr(calib, a) for a in extra}
    idx = np.asarray(idx)
    calib.q_measured = np.asarray(calib.q_measured)[idx]
    calib.PEE_measured = pee[_sample_rows(n, ndof, idx)]
    for a, value in saved_extra.items():
        setattr(calib, a, np.asarray(value)[idx])
    cfg["NbSample"] = len(idx)
    for key, value in labels.items():
        cfg[key] = np.asarray(value, dtype=object)[idx]
    try:
        yield
    finally:
        calib.q_measured, calib.PEE_measured, cfg["NbSample"] = saved
        cfg.update(labels)
        for a, value in saved_extra.items():
            setattr(calib, a, value)


@contextmanager
def _params(calib, names, weights=None):
    cfg = calib.calib_config
    saved = (cfg["param_name"], cfg.get("prior_weights"))
    cfg["param_name"] = list(names)
    cfg["prior_weights"] = weights
    try:
        yield
    finally:
        cfg["param_name"], cfg["prior_weights"] = saved


def _start(calib, names):
    guess = calib.initial_frame_guess()
    return np.array([guess.get(n, 0.0) for n in names])


_OLD_LM = tuple(int(v) for v in scipy.__version__.split(".")[:2]) < (1, 16)


def _forward_jacobian(fun, x):
    """Forward differences with the steps that SciPy >= 1.16 uses."""
    step = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
    step = np.where(x >= 0, step, -step)
    f0 = np.asarray(fun(x))
    J = np.empty((len(f0), len(x)))
    for i in range(len(x)):
        moved = x.copy()
        moved[i] += step[i]
        J[:, i] = (fun(moved) - f0) / (moved[i] - x[i])
    return J


def least_squares_numeric(fun, x0, method: str, max_nfev: int):
    """``scipy.optimize.least_squares`` with a finite-difference Jacobian.

    Gives ``lm`` the behaviour of SciPy >= 1.16 with every version (#361).
    Older ones count the calls that estimate the Jacobian in ``max_nfev``,
    do not scale the parameters, and use steps relative to the parameter,
    which are lost in rounding for parameters near zero.
    """
    options = {}
    if method == "lm" and _OLD_LM:
        options = {"jac": lambda x: _forward_jacobian(fun, x), "x_scale": "jac"}
    return least_squares(fun, x0, method=method, max_nfev=max_nfev, **options)


def _fit(calib, names, weights=None, max_nfev=2000):
    """Least squares of the calibrator's objective over ``names``."""
    with _params(calib, names, weights):
        x0 = _start(calib, names)
        m = len(calib._objective(x0))
        method = "lm" if m >= len(names) else "trf"
        if getattr(calib, "_loop_solver", None) is not None:
            return calib._minimise(x0, method, max_nfev)
        return least_squares_numeric(calib._objective, x0, method, max_nfev)


def _measurement_rms(calib, names, x) -> float:
    with _params(calib, names):
        r = np.asarray(whiten(calib, calib.cost_function(x)))
        r = r[: len(calib.PEE_measured)]
    return float(np.sqrt(np.mean(r**2)))


def _folds(n: int, k: int, seed: int, sessions=None) -> List[np.ndarray]:
    """Held-out sample indices of each fold.

    With the ``sessions`` of the samples, every session is spread evenly over
    the folds, so that each training set contains it (#295).
    """
    if k < 2 or k > n:
        raise EstimationError(f"cv_folds={k} needs 2 <= k <= {n} samples")
    perm = np.random.default_rng(seed).permutation(n)
    if sessions is None:
        return [np.sort(f) for f in np.array_split(perm, k)]
    by_session = np.concatenate(
        [perm[sessions[perm] == s] for s in dict.fromkeys(sessions)]
    )
    return [np.sort(by_session[i::k]) for i in range(k)]


def _calib_folds(calib, est) -> List[np.ndarray]:
    n = calib.calib_config["NbSample"]
    sessions = posture_sessions(calib.calib_config, n)
    return _folds(n, est["cv_folds"], est["cv_seed"], sessions)


def _cv_error(calib, names, weights_fn, folds) -> np.ndarray:
    """Held-out measurement RMS per fold; ``weights_fn(names)`` or None."""
    n = calib.calib_config["NbSample"]
    errors = []
    for test in folds:
        train = np.setdiff1d(np.arange(n), test)
        w = weights_fn(names) if weights_fn else None
        with _samples(calib, train):
            x = _fit(calib, names, w).x
        with _samples(calib, test):
            errors.append(_measurement_rms(calib, names, x))
    return np.array(errors)


# ── selection ───────────────────────────────────────────────────


def check_nuisance(J, names, nuisance, tol, where="on this data") -> None:
    """Raise when the nuisance columns of ``J`` are dependent among themselves.

    Nuisance parameters get no prior, so a direction they share would drift
    freely instead of being fixed by the data.
    """
    if not nuisance:
        return
    cols = [names.index(n) for n in nuisance]
    _, dependent = select_identifiable_parameters(J[:, cols], nuisance, tol=tol)
    if dependent:
        raise EstimationError(
            f"nuisance parameters are not identifiable {where}: fix a gauge "
            f"(dependent on the others: {dependent})"
        )


def check_sessions(J, names, calib_config, samples=None, tol=1e-4, where="") -> None:
    """Raise when a session's own postures do not determine its frames (#295).

    A session needs more measured values than it has frame parameters of its
    own, or it says nothing about the joints and its fit cannot be checked.

    Args:
        J: measurement Jacobian over ``names``, DOF-major rows of every sample
        samples: the samples to use; all by default
    """
    if not per_session_frames(calib_config):
        return
    n = calib_config["NbSample"]
    labels = posture_sessions(calib_config, n)
    samples = np.arange(n) if samples is None else np.asarray(samples)
    for s in calib_config["session_labels"]:
        own = [p for p in session_frame_names(calib_config, s) if p in names]
        idx = samples[labels[samples] == s]
        rows = _sample_rows(n, J.shape[0] // n, idx)
        dependent = []
        if len(rows) > len(own):
            Js = J[np.ix_(rows, [names.index(p) for p in own])]
            _, dependent = select_identifiable_parameters(Js, own, tol=tol)
        if own and (dependent or len(rows) <= len(own)):
            why = f"; not determined: {dependent}" if dependent else ""
            raise SessionError(
                f"session '{s}' has too few or too similar postures{where}: "
                f"{len(idx)} posture(s), {len(rows)} measured values, for the "
                f"{len(own)} parameters of its own frames "
                f"({', '.join(per_session_frames(calib_config))}){why}. Add "
                "postures or leave the session out"
            )


def identifiable(calib, names, nuisance, tol):
    """Drop exact dependencies on the measured postures (nuisance kept).

    Returns the kept names and the measurement Jacobian over ``names``
    (:meth:`BaseCalibration.measurement_jacobian`). Raises when the nuisance
    parameters are dependent among themselves (:func:`check_nuisance`).
    """
    x0 = _start(calib, names)
    J = calib.measurement_jacobian(names, x0)
    for i, name in enumerate(names):
        # normalised, a column of rounding noise would look independent
        if (
            name not in nuisance
            and _is_compliance(name)
            and np.linalg.norm(J[:, i]) < _ZERO_COMPLIANCE_COLUMN
        ):
            J[:, i] = 0.0
    check_nuisance(J, names, nuisance, tol)
    kept, _ = select_identifiable_parameters(J, names, nuisance, tol=tol)
    return kept, J


def _check_folds(J, names, nuisance, folds, n, tol, calib_config) -> None:
    """Every CV training set must determine the nuisance parameters.

    A fold whose training samples miss, for example, every posture of one
    session leaves that session's nuisance parameters undetermined.
    """
    ndof = J.shape[0] // n
    for k, test in enumerate(folds):
        train = np.setdiff1d(np.arange(n), test)
        where = (
            f"on the training samples of CV fold {k} (reduce cv_folds or add samples)"
        )
        check_sessions(J, names, calib_config, train, tol, where=f" {where}")
        check_nuisance(
            J[_sample_rows(n, ndof, train)], names, nuisance, tol, where=where
        )


def excitation_order(J, names, frames, prior, noise, k=None):
    """Backward elimination by predicted standard error / expected size.

    ``frames`` are the nuisance parameters, never removed. Returns (kept,
    removed in order, ratio at removal). With ``k`` None the elimination runs
    until only ``frames`` remain.
    """
    active = list(names)
    removed, ratios = [], []
    while True:
        cols = [names.index(n) for n in active]
        Ja = J[:, cols]
        cov = noise**2 * np.linalg.inv(Ja.T @ Ja)
        ratio = np.sqrt(np.abs(np.diag(cov))) / prior[cols]
        joint = [i for i, n in enumerate(active) if n not in frames]
        if not joint:
            break
        worst = max(joint, key=lambda i: (ratio[i], -i))
        if k is not None and ratio[worst] <= k:
            break
        removed.append(active[worst])
        ratios.append(float(ratio[worst]))
        active.pop(worst)
    return active, removed, ratios


def _canonical(order, names):
    keep = set(names)
    return [n for n in order if n in keep]


def _all_names(calib, candidates, nuisance) -> List[str]:
    """Nuisance and candidate parameters in the order of ``param_name``.

    Base frame first, the other nuisance parameters last: the layout the robot
    cost functions read.
    """
    clash = sorted(set(nuisance) & set(candidates))
    if clash:
        raise EstimationError(f"nuisance parameters {clash} are joint parameters")
    base = base_frame_names(calib.calib_config)
    head = [n for n in nuisance if n in base]
    return head + candidates + [n for n in nuisance if n not in head]


def configure_structural_loops(calib) -> None:
    """Set ``param_name`` for ``structural`` with closed loops (#299).

    The parameters identifiable at the measured postures, not at random ones:
    a random posture of the joints does not close the loops.
    """
    cfg = calib.calib_config
    if not (hasattr(calib, "q_measured") and hasattr(calib, "PEE_measured")):
        raise EstimationError(
            "with closed loops the parameters are selected on the measured "
            "postures: load the data before create_param_list()"
        )
    nuisance = list(calib.nuisance_param_names())
    names = _all_names(calib, joint_candidates(calib.model, cfg), nuisance)
    for key in _BASE_MAPPING_KEYS + _NOISE_KEYS:
        cfg.pop(key, None)
    cfg["prior_weights"] = cfg["prior_noise"] = None
    kept, _ = identifiable(calib, names, nuisance, settings(cfg)["dependency_tol"])
    cfg["param_name"] = kept
    cfg["absorbed_param_name"] = [n for n in names if n not in kept]
    logger.info(
        "closed loops: %d of %d parameters are identifiable", len(kept), len(names)
    )


def configure(calib) -> dict:
    """Set ``param_name`` and prior weights for a non-structural method.

    The candidates are every joint parameter of the calibration level, the
    compliance gains with ``include_non_geometric`` (#293), and the
    calibrator's nuisance parameters
    (:meth:`BaseCalibration.nuisance_param_names`, by default the unknown
    base and tool frames), which get no prior. A calibrator with its own
    measurement model (not an end-effector pose) works here when it keeps
    this contract (#210):

    - the first ``len(PEE_measured)`` entries of ``cost_function`` are the
      measurement residuals, laid out DOF-major (all samples of the first
      measured component, then the next), with no regularisation rows
      appended (use priors, #120); later rows are ignored;
    - parameters are read by name from ``calib_config["param_name"]``, which
      this function changes;
    - :meth:`BaseCalibration.measurement_jacobian` is the derivative of the
      quantity measured (by default a finite difference of
      :meth:`BaseCalibration.get_pose_from_measure`);
    - all per-sample state is ``q_measured``, ``PEE_measured`` or an
      attribute named in ``per_sample_attributes``, so that the
      cross-validation folds can slice it; ``NbSample`` follows the slice;
    - the nuisance parameters are identifiable on the data, and on every
      fold's training samples for ``map_cv`` and ``cv_subset``; otherwise
      :class:`EstimationError` asks for a gauge.
    """
    cfg = calib.calib_config
    est = settings(cfg)
    if cfg.get("non_geom") and COMPLIANCE not in est["priors"]:
        raise EstimationError(
            f"estimation.method '{est['method']}' with include_non_geometric "
            f"needs estimation.priors.{COMPLIANCE}: the expected size of a "
            "joint compliance, in rad/(N m) for a revolute joint and m/N for a "
            "prismatic one. It has no default because it depends on the robot"
        )
    if not (hasattr(calib, "q_measured") and hasattr(calib, "PEE_measured")):
        raise EstimationError(
            f"estimation.method '{est['method']}' selects on the measured "
            "postures: load the data before create_param_list()"
        )
    model = calib.model
    candidates = joint_candidates(model, cfg) + compliance_candidates(calib)
    nuisance = list(calib.nuisance_param_names())
    all_names = _all_names(calib, candidates, nuisance)
    cfg["param_name"] = list(all_names)
    for key in _BASE_MAPPING_KEYS + _NOISE_KEYS:
        cfg.pop(key, None)
    prior = prior_std(all_names, model, est["priors"], nuisance)
    prior_of = dict(zip(all_names, prior))

    ident, J_all = identifiable(calib, all_names, nuisance, est["dependency_tol"])
    method = est["method"]
    n_meas = len(calib.PEE_measured)
    n_comp = n_components(calib)
    rotation = _noise_rotation(calib, n_comp)
    noise, noise_source = est["noise_std"], "given"
    if est["measurement_noise"] is not None:
        noise, noise_source = physical_noise(calib), "given in m and rad"
    per_component = isinstance(noise, str) and noise == PER_COMPONENT
    per_posture = isinstance(noise, str) and noise == PER_POSTURE
    sigma = None  # one noise per component, when not one scalar
    if per_posture:
        noise = _set_posture_noise(calib)
        noise_source = "given per posture"
        sigma = np.asarray(calib.sample_noise_std, dtype=float)
        # equal postures are one noise per component
        per_posture = cfg.get("measurement_noise_std") == PER_POSTURE
        sigma = sigma if per_posture else sigma[0]
    elif not per_component and np.ndim(noise) == 1:
        sigma = np.asarray(noise, dtype=float)
        if len(sigma) != n_comp:
            raise EstimationError(
                f"estimation.noise_std has {len(sigma)} values; the "
                f"measurements have {n_comp} components per sample"
            )
        noise = _set_component_noise(cfg, sigma)
    if not (noise is None or per_component):
        cfg["measurement_noise_stated"] = noise
    dof = n_meas - len(ident)
    if (noise is None or per_component) and dof <= 0:
        raise EstimationError(
            "too few measurements to estimate the noise; set estimation.noise_std"
        )
    # the free fit feeds only the noise estimate and the excitation
    # Jacobian; skip it when neither is needed (#211)
    prelim = None
    # per-component row weights of the free fit, hence of its Jacobian
    prelim_weight = _row_weight(cfg, n_comp)
    if noise is None or per_component or method in ("excitation", "cv_subset"):
        prelim = _fit(calib, ident, max_nfev=PRELIM_MAX_NFEV)
        if not prelim.success:
            logger.warning(
                "estimation '%s': the free fit of the %d identifiable "
                "parameters did not converge (%s, %d evaluations); its noise "
                "estimate and excitation Jacobian are unreliable. Set "
                "estimation.noise_std to skip it for map and map_cv.",
                method,
                len(ident),
                prelim.message,
                prelim.nfev,
            )
    if per_component:
        # the unweighted fit lets the noisiest component pull the others'
        # residuals: estimate again after one fit weighted by the first
        # estimate (further rounds change it by well under 1%)
        sigma = component_noise(calib, prelim.fun, len(ident))
        _set_component_noise(cfg, sigma)
        if cfg.get("measurement_noise_std") is not None:
            prelim = _fit(calib, ident, max_nfev=PRELIM_MAX_NFEV)
            with _params(calib, ident):
                raw = calib.cost_function(prelim.x)
            prelim_weight = _row_weight(cfg, n_comp)
            sigma = component_noise(calib, raw, len(ident))
            for key in _NOISE_KEYS:
                cfg.pop(key, None)
        noise = _set_component_noise(cfg, sigma)
        noise_source = (
            "estimated per component (free fit of the identifiable "
            "parameters): noise plus model error"
        )
    elif noise is None:
        noise = float(np.sqrt(np.sum(prelim.fun[:n_meas] ** 2) / dof))
        noise_source = "estimated (free fit of the identifiable parameters)"
    whitened = cfg.get("measurement_noise_std") is not None
    report = {
        "method": est["method"],
        "candidates": candidates,
        "nuisance": nuisance,
        "dependent": [n for n in all_names if n not in ident],
        # one value, or one per measurement component (then whitened
        # to the smallest, ``noise_std_ref``); the range over the postures
        # is in ``noise_std_min`` and ``noise_std_max``
        "noise_std": (
            PER_POSTURE
            if per_posture
            else [float(v) for v in sigma] if whitened else noise
        ),
        "noise_source": noise_source,
        "measurement_noise": est["measurement_noise"],
        "priors": est["priors"],
        # None: the free fit did not run
        "prelim_converged": None if prelim is None else bool(prelim.success),
        "prelim_nfev": 0 if prelim is None else int(prelim.nfev),
    }
    if whitened:
        report["noise_std_ref"] = noise
        report["noise_rotated"] = rotation is not None
    if per_posture:
        report["noise_std_min"] = sigma.min(axis=0).tolist()
        report["noise_std_max"] = sigma.max(axis=0).tolist()

    def weights(names, scale=None):
        scale = scale or {}
        s = np.array(
            [
                (
                    np.inf
                    if n in nuisance
                    else prior_of[n] * scale.get(prior_group(n, model), 1.0)
                )
                for n in names
            ]
        )
        return np.where(np.isfinite(s), noise / s, 0.0)

    if method in ("map_cv", "cv_subset"):
        n = cfg["NbSample"]
        folds = _calib_folds(calib, est)
        _check_folds(J_all, all_names, nuisance, folds, n, est["dependency_tol"], cfg)
    final, w = None, None
    if method in ("excitation", "cv_subset"):
        # reweight the free fit's Jacobian to the final whitening
        ratio = _row_weight(cfg, n_comp) / prelim_weight
        J = prelim.jac[:n_meas]
        if np.any(ratio != 1.0):
            J = whiten(calib, J, sigma=1.0 / ratio, ref=1.0)
        prior_ident = np.array([prior_of[n] for n in ident])
        k = est["excitation_k"] if method == "excitation" else None
        kept, removed, ratios = excitation_order(
            J, ident, nuisance, prior_ident, noise, k
        )
        report["removal_order"] = list(zip(removed, ratios))
        if method == "excitation":
            report["excitation_k"] = est["excitation_k"]
            final = kept
        else:
            final = _choose_subset(calib, ident, removed, est, report)
    elif method == "map":
        final, w = all_names, weights(all_names)
    elif method == "map_cv":
        scale = _choose_scale(calib, all_names, weights, est, report, nuisance)
        report["prior_scale"] = scale
        final, w = all_names, weights(all_names, scale)

    cfg["param_name"] = _canonical(all_names, final)
    cfg["prior_weights"] = None if w is None else w
    cfg["prior_noise"] = None if w is None else noise
    cfg["absorbed_param_name"] = report["dependent"]
    report["param_name"] = list(cfg["param_name"])
    cfg["estimation_report"] = report
    calib.estimation_report = report
    logger.info(
        "estimation '%s': %d parameters (noise %.3g, %s)",
        method,
        len(cfg["param_name"]),
        noise,
        noise_source,
    )
    return report


def _row_weight(cfg, n_comp) -> np.ndarray:
    """Per-component weights :func:`whiten` applies (ones when off).

    Also ones for noise per posture: it is given, so it does not change
    between the free fit and the final one.
    """
    sigma = cfg.get("measurement_noise_std")
    if sigma is None or isinstance(sigma, str):
        return np.ones(n_comp)
    return cfg["measurement_noise_ref"] / np.asarray(sigma, dtype=float)


def _set_component_noise(cfg, sigma) -> float:
    """Turn on whitening for unequal ``sigma``; return the problem's noise.

    Equal values are one scalar noise: no whitening, so the scalar results
    are reproduced exactly (a rotation of an isotropic covariance is the
    same covariance).
    """
    sigma = np.asarray(sigma, dtype=float)
    ref = float(np.min(sigma))
    if np.all(sigma == ref):
        return ref
    cfg["measurement_noise_std"] = [float(v) for v in sigma]
    cfg["measurement_noise_ref"] = ref
    return ref


def _choose_scale(calib, names, weights, est, report, nuisance=()) -> Dict[str, float]:
    folds = _calib_folds(calib, est)
    grid = [float(m) for m in est["cv_multipliers"]]
    curve = {}

    def score(scale):
        key = tuple(sorted(scale.items()))
        if key not in curve:
            err = _cv_error(calib, names, lambda n: weights(n, scale), folds)
            curve[key] = (float(err.mean()), float(err.std(ddof=1) / np.sqrt(len(err))))
        return curve[key][0]

    groups = [g for g in GROUPS if g in est["priors"]]
    best = min(grid, key=lambda m: score({g: m for g in groups}))
    scale = {g: best for g in groups}
    if est["cv_per_group"]:
        present = {prior_group(n, calib.model) for n in names if n not in nuisance} - {
            None
        }
        for _ in range(2):
            for g in groups:
                if g not in present:
                    continue
                scale[g] = min(grid, key=lambda m: score(dict(scale, **{g: m})))
    report["cv_curve"] = [
        {"scale": dict(k), "rms": v[0], "se": v[1]} for k, v in curve.items()
    ]
    return scale


def _choose_subset(calib, ident, removed, est, report) -> List[str]:
    folds = _calib_folds(calib, est)
    n_joint = len(removed)
    sizes = est["cv_sizes"] or list(range(n_joint + 1))
    sizes = sorted({int(s) for s in sizes if 0 <= int(s) <= n_joint})
    curve = []
    for size in sizes:
        drop = set(removed[: n_joint - size])
        names = [n for n in ident if n not in drop]
        err = _cv_error(calib, names, None, folds)
        curve.append(
            {
                "n_joint": size,
                "rms": float(err.mean()),
                "se": float(err.std(ddof=1) / np.sqrt(len(err))),
            }
        )
    best = min(curve, key=lambda c: (c["rms"], c["n_joint"]))
    chosen = best
    if est["cv_rule"] == "one_se":
        limit = best["rms"] + best["se"]
        chosen = min(
            (c for c in curve if c["rms"] <= limit), key=lambda c: c["n_joint"]
        )
    report["cv_curve"] = curve
    report["cv_rule"] = est["cv_rule"]
    report["n_joint_chosen"] = chosen["n_joint"]
    drop = set(removed[: n_joint - chosen["n_joint"]])
    return [n for n in ident if n not in drop]


# ── compliance diagnostics (#293) ───────────────────────────────


def _offset_of(gain: str, names: Sequence[str], level: str) -> Optional[str]:
    """The fitted offset of the joint a compliance gain belongs to."""
    _, axis, joint = gain.split("_", 2)
    if level == "full_params":
        kind = "phi" if axis[0] == "R" else "p"
        name = f"d_{kind}{axis[1].lower()}_{joint}"
        return name if name in names else None
    offsets = (n for n in names if n.startswith("offset"))
    return next((n for n in offsets if n.split("_", 1)[1] == joint), None)


def compliance_summary(calib, x) -> List[dict]:
    """How well the fit ``x`` separates each compliance gain from its offset.

    A gain deflects its joint by ``k * tau`` and the offset by a constant, so
    postures with nearly the same gravity torque, or one payload, separate
    them poorly. One entry per fitted gain:

    - ``name``, ``value``, ``std_dev``;
    - ``prior``: the expected size the fit used (``None`` for a free fit). A
      ``std_dev`` close to it means the data did not inform the gain;
    - ``offset``: the same joint's fitted offset parameter, or ``None`` when
      the selection left it out (then another parameter may stand for it);
    - ``correlation``: between the gain and that offset, from the fit's
      covariance (the posterior one for ``map``), or ``None``.
    """
    cfg = calib.calib_config
    C = getattr(calib, "_C_param", None)
    names = list(cfg["param_name"])
    weights, noise = cfg.get("prior_weights"), cfg.get("prior_noise")
    out = []
    for i, name in enumerate(names):
        if not _is_compliance(name):
            continue
        offset = _offset_of(name, names, cfg["calib_model"])
        rho = None
        if C is not None and offset is not None:
            j = names.index(offset)
            scale = np.sqrt(C[i, i] * C[j, j])
            rho = float(C[i, j] / scale) if scale > 0 else None
        out.append(
            {
                "name": name,
                "value": float(x[i]),
                "std_dev": None if C is None else float(np.sqrt(C[i, i])),
                "prior": (
                    float(noise / weights[i])
                    if weights is not None and weights[i] > 0
                    else None
                ),
                "offset": offset,
                "correlation": rho,
            }
        )
    return out


# ── lift of structural base parameters (#111) ───────────────────


def lift_structural(
    calib, priors: Optional[Dict[str, float]] = None, refine_iterations: int = 3
):
    """Weighted minimum-norm lift of fitted base parameters to joint corrections.

    The ``structural`` method estimates one representative per group of
    dependent joint parameters; which one is a numerical accident. Among all
    joint corrections that reproduce the fit, return the most plausible
    under the expected sizes ``priors`` (default: the estimation priors):

        theta = argmin theta' P^-1 theta  subject to  M_full theta = t

    ``M_full`` is the base mapping before any row was dropped; ``t`` holds
    the fitted value of every kept joint row, and 0 on the rows the base
    frame carries (``base_frame_row_names``) and on the rows the fit
    dropped (held at 0). The result does not depend on which
    representatives were chosen.

    ``M`` is a first-order (structural) map, so with corrections of tens of
    mrad the lifted model drifts from the fit by up to ~0.1 mm. When the
    measured postures are available, ``refine_iterations`` Gauss-Newton
    steps then make the lifted model reproduce the fitted predictions at
    those postures, each step taking the smallest correction in the same
    prior-weighted norm.

    Returns:
        (names, theta, cov): joint parameter names
        (``base_mapping_param_names``), lifted values, and their covariance
        conditional on this lift (propagated from the fitted base
        parameters; directions the data does not see have zero variance
        here, not their prior).
    """
    cfg = calib.calib_config
    M = np.asarray(cfg.get("base_mapping_matrix_full", cfg["base_mapping_matrix"]))
    rows_full = list(
        cfg.get("base_mapping_row_names_full", cfg["base_mapping_row_names"])
    )
    kept = list(cfg["base_mapping_row_names"])
    frame_rows = set(cfg.get("base_frame_row_names", []))
    names = list(cfg["base_mapping_param_names"])
    start, _ = cfg["base_mapping_slice"]
    x = np.asarray(calib.var_)
    C = np.asarray(calib._C_param)

    free = [
        (i, start + kept.index(r))
        for i, r in enumerate(rows_full)
        if r in kept and r not in frame_rows
    ]
    t = np.zeros(len(rows_full))
    for i, k in free:
        t[i] = x[k]

    sizes = (
        settings(cfg)["priors"] if priors is None else dict(DEFAULT_PRIORS, **priors)
    )
    P = prior_std(names, getattr(calib, "model", None), sizes) ** 2
    G = (P[:, None] * M.T) @ np.linalg.inv((M * P) @ M.T)
    theta = G @ t
    if refine_iterations and hasattr(calib, "q_measured"):
        frames = set(calib._frame_param_names())
        other = [
            n
            for n in cfg["param_name"]
            if n not in frames and not n.startswith(("d_", "offset"))
        ]
        if other:
            # e.g. contact-plane parameters: core's FK cannot evaluate the fit
            logger.info(
                "lift not refined (first order only): parameters %s are not "
                "joint or frame parameters",
                other[:3],
            )
        else:
            theta = _refine_lift(calib, names, theta, np.sqrt(P), refine_iterations)
    rows_i = [i for i, _ in free]
    var_k = [k for _, k in free]
    Gs = G[:, rows_i]
    cov = Gs @ C[np.ix_(var_k, var_k)] @ Gs.T
    return names, theta, cov


def _refine_lift(calib, names, theta, scale, iterations):
    """Make the lifted joint corrections reproduce the fit at the postures."""
    cfg = calib.calib_config
    model, data, q = calib.model, calib.data, calib.q_measured
    fitted = list(cfg["param_name"])
    x = np.asarray(calib.var_)
    frames = calib._frame_param_names()
    frame_values = np.array([x[fitted.index(n)] for n in frames])
    target = calc_updated_fkm(model, data, x, q, cfg)
    lifted_cfg = dict(cfg, param_name=frames + list(names))
    nf = len(frames)
    for _ in range(iterations):
        var = np.r_[frame_values, theta]
        r = calc_updated_fkm(model, data, var, q, lifted_cfg) - target
        J = measurement_jacobian(model, data, var, q, lifted_cfg)[:, nf:]
        # unobservable directions show up as finite-difference noise
        # (~1e-11 relative): truncate them instead of inverting them
        step = np.linalg.lstsq(J * scale, r, rcond=1e-6)[0]
        theta = theta - scale * step
    return theta
