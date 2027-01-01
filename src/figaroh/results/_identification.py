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

"""Build the result of an identification (#302)."""

import numpy as np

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
    HeldParameter,
    Method,
    ParameterCombination,
    Redundancy,
    ResultError,
)

_INERTIAL = {
    "m": ("mass", "Mass", "kg"),
    **{
        f"m{a}": (
            "first_moment",
            f"Mass times the {a} coordinate of the centre",
            "kg·m",
        )
        for a in "xyz"
    },
    **{
        f"I{a}": ("inertia", f"Inertia {a}, about the origin of the frame", "kg·m²")
        for a in ("xx", "xy", "yy", "xz", "yz", "zz")
    },
}
# kind, description, unit of a revolute joint, unit of a prismatic joint
_JOINT = {
    "fv": ("viscous_friction", "Viscous friction", "N·m·s/rad", "N·s/m"),
    "fs": ("coulomb_friction", "Coulomb friction", "N·m", "N"),
    "Ia": ("actuator_inertia", "Actuator inertia at the joint", "kg·m²", "kg"),
    "off": ("effort_offset", "Constant offset of the measured effort", "N·m", "N"),
}
_OLS = ("lstsq", "qr", "svd")  # custom solvers that minimise the same residual
_COEFFICIENT_FLOOR = 1e-10  # below it, a term of a combination is rounding noise


def _custom_meanings(ident):
    """The configured custom parameters; each needs a ``unit``."""
    cfg, out = ident.identif_config, {}
    if not cfg.get("has_custom_parameters", False):
        return out
    for key, entry in (cfg.get("custom_parameters") or {}).items():
        if not isinstance(entry, dict):
            continue  # the solver skips it too
        joints = list(ident.model.names)[1:] if entry.get("per_joint", True) else [None]
        for joint in joints:
            name = key if joint is None else f"{key}_{joint}"
            unit = entry.get("unit")
            if not unit:
                raise ResultError(
                    f"the unit of parameter '{name}' is unknown: set "
                    f"custom_parameters.{key}.unit"
                )
            what = f"Custom parameter {key}"
            out[name] = Meaning("custom", what, str(unit), joint)
    return out


class _Meanings:
    """Meaning of a standard parameter by its exact name."""

    def __init__(self, ident):
        self.ident = ident
        self.known = {**_custom_meanings(ident), **declared_meanings(ident)}
        self.standard = {
            f"{key}_{joint}": (key, joint)
            for joint in list(ident.model.names)[1:]
            for key in (*_INERTIAL, *_JOINT)
        }

    def __getitem__(self, name) -> Meaning:
        if name in self.known:
            return self.known[name]
        if name not in self.standard:
            raise unknown_parameter(self.ident, name)
        key, joint = self.standard[name]
        if key in _INERTIAL:
            kind, what, unit = _INERTIAL[key]
            text = f"{what} of the bodies moved by joint {joint}, in its frame"
            return Meaning(kind, text, unit, joint, joint)
        kind, what, angular, linear = _JOINT[key]
        model = self.ident.model
        nv = model.joints[model.getJointId(joint)].nv
        motions = {joint_motion(model, joint, c) for c in range(nv)}
        if len(motions) != 1:
            raise unknown_parameter(self.ident, name)
        unit = angular if motions == {"rad"} else linear
        return Meaning(kind, f"{what} of joint {joint}", unit, joint)


def _base_covariance(ident):
    """``(covariance, reason)`` of the base parameters, one of them ``None``."""
    solver = ident.result.get("solver_method")
    if solver is not None and solver not in _OLS:
        return None, f"not computed for the solver '{solver}'"
    W = np.asarray(ident.dynamic_regressor_base, dtype=float)
    n = W.shape[1]
    if np.linalg.matrix_rank(W) < n:
        return None, "the data does not determine all parameters"
    names, weight = list(ident.params_base), ident._wls_row_weight
    if weight is not None:
        weighted = W * np.asarray(weight)[:, None]
        C = np.linalg.inv(weighted.T @ weighted)
        return covariance("weighted_least_squares", names, C), None
    dof = W.shape[0] - n
    if dof <= 0:
        return None, f"{dof} residual degrees of freedom: noise cannot be estimated"
    residual = np.asarray(ident.tau_noised) - W @ np.asarray(ident.phi_base)
    C = residual @ residual / dof * np.linalg.inv(W.T @ W)
    return covariance("least_squares", names, C), None


def _combinations(ident):
    M, columns = np.asarray(ident._M_matrix), list(ident._params_r_for_recon)
    return tuple(
        ParameterCombination(
            name,
            tuple(
                (c, float(v))
                for c, v in zip(columns, row)
                if abs(v) > _COEFFICIENT_FLOOR
            ),
        )
        for name, row in zip(ident.params_base, M)
    )


def _held(ident):
    active = set(ident._params_r_for_recon)
    why = "no effect on the measured effort in this motion"
    return tuple(
        HeldParameter(n, why) for n in ident.standard_parameter if n not in active
    )


def _base_space(ident, meanings):
    cov, why = _base_covariance(ident)
    std = None if cov is None else np.sqrt(np.diag(np.asarray(cov.matrix)))
    columns = list(ident._params_r_for_recon)
    nominal = np.asarray(ident._M_matrix) @ np.array(
        [float(ident.standard_parameter[c]) for c in columns]
    )
    parameters = []
    for i, name in enumerate(ident.params_base):
        # its own column has coefficient 1, so it carries the unit
        pivot = meanings[columns[ident._base_indices[i]]]
        meaning = Meaning(
            "base_parameter",
            "Combination of standard parameters, see redundancy.combinations",
            pivot.unit,
        )
        parameters.append(
            parameter(
                name,
                meaning,
                "estimated",
                nominal[i],
                ident.phi_base[i],
                None if std is None else std[i],
                {"std": why},
            )
        )
    redundancy = Redundancy(_combinations(ident), _held(ident))
    return parameters, cov, why, redundancy


def _standard_space(ident, meanings):
    sel = ident.selected
    active = set(ident._params_r_for_recon)
    nominal = {n: float(v) for n, v in ident.standard_parameter.items()}
    values = {} if sel.values is None else dict(zip(sel.names, sel.values))
    no_std = f"not propagated to the {sel.requested}"
    no_value = f"the {sel.requested} was rejected"
    parameters = []
    for name, before in nominal.items():
        value = float(values.get(name, before))
        fitted = name in active or value != before
        parameters.append(
            parameter(
                name,
                meanings[name],
                "estimated" if fitted else "fixed",
                before,
                value if sel.accepted or not fitted else None,
                None,
                {
                    "estimate": None if sel.accepted else no_value,
                    "std": (
                        NOT_ESTIMATED
                        if not fitted
                        else no_std if sel.accepted else no_value
                    ),
                },
            )
        )
    fixed = {p.name for p in parameters if p.state == "fixed"}
    held = tuple(h for h in _held(ident) if h.name in fixed)
    return parameters, None, no_std if sel.accepted else no_value, Redundancy((), held)


def identification_result(ident, user_metadata=None):
    """See :meth:`BaseIdentification.estimation_result`."""
    fit = fit_record(ident)
    meanings = _Meanings(ident)
    if fit.status != "ok":
        why = "the fit failed"
        return build(
            ident,
            "identification",
            "failed",
            fit.reason or why,
            Method("least_squares", "fit"),
            user_metadata=user_metadata,
            covariance_reason=why,
        )
    sel, metrics = ident.selected, []
    solver = ident.result.get("solver_method")
    wls = ident._wls_row_weight is not None
    name = solver or ("weighted_least_squares" if wls else "ordinary_least_squares")
    settings = {"joints": list(ident.fit_joints())}
    if solver:
        info = ident.result.get("solver_info") or {}
        plain = (bool, int, float, str)
        settings["solver"] = {k: v for k, v in info.items() if isinstance(v, plain)}
    metrics.append(("fit.condition_number", ident.result["condition number"], "1"))
    status, reason, stage = "ok", "", "fit"
    if sel is None:
        parts = _base_space(ident, meanings)
    else:
        parts = _standard_space(ident, meanings)
        stage = sel.requested
        settings["effective_method"] = sel.effective_method
        settings.update(sel.extra)
        if not sel.accepted:
            status, reason = "rejected", sel.reason
        rmse = (ident.result.get("selected") or {}).get("effort_rmse_fit")
        if rmse is not None:
            unit = "N·m or N (stacked joints)"
            metrics.append((f"{sel.requested}.effort_rmse", rmse, unit))
    parameters, cov, why, redundancy = parts
    return build(
        ident,
        "identification",
        status,
        reason,
        Method(name, stage, settings),
        metrics=metrics,
        user_metadata=user_metadata,
        parameters=tuple(parameters),
        covariance=cov,
        covariance_reason=why,
        redundancy=redundancy,
    )
