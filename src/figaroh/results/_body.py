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

"""Describe the fit of one rigid body as result parameters (#303, #304)."""

import numpy as np

from ._common import Meaning, parameter
from ._identification import _INERTIAL

_TENSOR = ("xx", "xy", "yy", "xz", "yz", "zz")
NO_NOMINAL = "no value is assumed before the fit"


def body_parameters(what, suffix, frame, fit, covariance, unknown, no_std=None):
    """The parameters of a body: ten at ``frame``, nine at its centre of mass.

    Args:
        what: the body, such as ``payload``.
        suffix: the names are ``m_<suffix>``, ``cx_<suffix>`` and so on.
        fit (BodyFit): its first ten values are those of the body.
        covariance: of all values of the fit.
        unknown: why a value is undetermined.
        no_std: why there is no standard deviation, None when there is one.
    """
    from figaroh.identification._body_fit import P10, at_centre_of_mass

    p10, known = fit.x[:10], fit.determined[:10]
    C = covariance[:10, :10]
    out = []

    def add(key, kind, text, unit, value, variance, why):
        reasons = {"nominal": NO_NOMINAL, "estimate": why, "std": why or no_std}
        std = None if why or no_std else np.sqrt(max(variance, 0.0))
        meaning = Meaning(kind, text, unit, None, frame)
        state = "fixed" if why else "estimated"
        value = None if why else value
        name = f"{key}_{suffix}"
        out.append(parameter(name, meaning, state, None, value, std, reasons))

    for i, key in enumerate(P10):
        kind, text, unit = _INERTIAL[key]
        text = f"{text} of the {what}, in frame {frame}"
        add(key, kind, text, unit, p10[i], C[i, i], None if known[i] else unknown)

    # At the centre of mass everything is divided by the mass
    no_centre = None
    if not known[:4].all():
        no_centre = unknown
    elif p10[0] <= 2.0 * np.sqrt(max(C[0, 0], 0.0)):
        no_centre = "the mass cannot be told from zero"
    values, J = at_centre_of_mass(p10) if no_centre is None else (np.zeros(9), None)
    variances = np.zeros(9) if J is None else np.einsum("ij,jk,ik->i", J, C, J)
    for i, axis in enumerate("xyz"):
        text = f"Centre of mass of the {what}, {axis} coordinate in frame {frame}"
        add(f"c{axis}", "centre_of_mass", text, "m", values[i], variances[i], no_centre)
    for i, axes in enumerate(_TENSOR, 3):
        # I_C moves with the mass and the first moment too
        why = no_centre or (None if known[i + 1] else unknown)
        text = (
            f"Inertia {axes} of the {what}, about its centre of mass, "
            f"with the axes of frame {frame}"
        )
        add(f"Ic{axes}", "inertia", text, "kg·m²", values[i], variances[i], why)
    return out
