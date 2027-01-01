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

"""The types of an estimation result (#302).

They hold plain Python values only and do not depend on a solver. A number that
does not exist is ``None`` and the matching ``*_reason`` says why; the
constructors refuse one without the other.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from figaroh.tools.stages import StageResult

SCHEMA_VERSION = 1
TASKS = ("calibration", "identification")
STATUSES = ("ok", "failed", "rejected")


class ResultError(ValueError):
    """A result cannot be built, written or read."""


class InvalidResultError(ResultError):
    """The file is of a failed run or a rejected estimate: it has no values."""


def _one_of(what, value, allowed):
    if value not in allowed:
        raise ResultError(f"{what} must be one of {allowed}, not {value!r}")


def _value_or_reason(what, value, reason):
    if (value is None) != bool(reason):
        raise ResultError(f"{what}: give either a value or the reason it is missing")
    for v in value if isinstance(value, tuple) else (value,):
        if isinstance(v, float) and not math.isfinite(v):
            raise ResultError(f"{what} is {v}: use None and a reason")


def json_copy(value, where="user_metadata"):
    """Deep copy of ``value``.

    Raises:
        ResultError: a part of it is not a JSON type, and would come back
            changed from a file (a tuple, a NumPy number, NaN, a key that is
            not a string).
    """
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is list:
        return [json_copy(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if type(value) is dict:
        for key in value:
            if type(key) is not str:
                raise ResultError(f"{where}: the key {key!r} is not a string")
        return {k: json_copy(v, f"{where}.{k}") for k, v in value.items()}
    raise ResultError(
        f"{where} is {value!r} ({type(value).__name__}); only None, bool, int, "
        "finite float, str, list and dict can be stored in JSON unchanged"
    )


@dataclass(frozen=True)
class ParameterEstimate:
    """One parameter: what it means, and its value before and after the run.

    ``estimate`` is the complete value, not a correction to add to
    ``nominal``. ``std`` is the absolute standard deviation in ``unit``.
    ``state`` is ``estimated``, or ``fixed`` for a value the run did not
    determine.
    """

    name: str
    kind: str
    description: str
    unit: str
    state: str
    joint: Optional[str] = None
    body: Optional[str] = None
    nominal: Optional[float] = None
    nominal_reason: Optional[str] = None
    estimate: Optional[float] = None
    estimate_reason: Optional[str] = None
    std: Optional[float] = None
    std_reason: Optional[str] = None

    def __post_init__(self):
        _one_of(f"{self.name}: state", self.state, ("estimated", "fixed"))
        if not self.unit:
            raise ResultError(f"{self.name} has no unit; use '1' if dimensionless")
        for key in ("nominal", "estimate", "std"):
            reason = getattr(self, f"{key}_reason")
            _value_or_reason(f"{self.name}: {key}", getattr(self, key), reason)


@dataclass(frozen=True)
class Covariance:
    """Covariance of the estimated parameters, in the order of ``names``.

    The entry of two parameters has the product of their units. ``kind`` is
    ``least_squares``, ``weighted_least_squares`` or ``posterior`` (includes
    the priors).
    """

    kind: str
    names: Tuple[str, ...]
    matrix: Tuple[Tuple[float, ...], ...]

    def __post_init__(self):
        n = len(self.names)
        if len(self.matrix) != n or any(len(row) != n for row in self.matrix):
            raise ResultError(f"the covariance of {n} parameters is not {n} x {n}")
        if not all(math.isfinite(v) for row in self.matrix for v in row):
            raise ResultError("the covariance has values that are not finite")


@dataclass(frozen=True)
class FrameEstimate:
    """Pose of ``child`` in ``parent``.

    A point ``p`` given in ``child`` is ``R p + xyz`` in ``parent``. ``R`` is
    the rotation of the unit quaternion ``quaternion_xyzw``; ``xyz`` is in
    metres. ``role`` is ``base``, ``tool`` or ``camera``. ``state`` is
    ``estimated``, ``partly_estimated`` (``held`` names the components that
    stayed at 0) or ``fixed`` (a frame that was given as known).
    ``parameters`` names the fitted parameters behind the pose.
    """

    role: str
    parent: str
    child: str
    state: str
    xyz: Optional[Tuple[float, ...]] = None
    quaternion_xyzw: Optional[Tuple[float, ...]] = None
    reason: Optional[str] = None
    parameters: Tuple[str, ...] = ()
    held: Tuple[str, ...] = ()
    marker: Optional[int] = None
    session: Optional[str] = None

    def __post_init__(self):
        what = f"{self.role} frame"
        _one_of("role", self.role, ("base", "tool", "camera"))
        states = ("estimated", "partly_estimated", "fixed")
        _one_of(f"{what}: state", self.state, states)
        for key, size in (("xyz", 3), ("quaternion_xyzw", 4)):
            value = getattr(self, key)
            _value_or_reason(f"{what}: {key}", value, self.reason)
            if value is not None and len(value) != size:
                raise ResultError(f"{what}: {key} needs {size} numbers")


@dataclass(frozen=True)
class ParameterCombination:
    """What a fitted value stands for: the sum of ``coefficient * parameter``.

    ``terms`` holds ``(name, coefficient)``. A coefficient has the unit of the
    combination divided by the unit of its parameter.
    """

    name: str
    terms: Tuple[Tuple[str, float], ...]


@dataclass(frozen=True)
class HeldParameter:
    """A candidate parameter that was not fitted, and why."""

    name: str
    reason: str


@dataclass(frozen=True)
class Redundancy:
    """What the values stand for when the data cannot separate parameters."""

    combinations: Tuple[ParameterCombination, ...] = ()
    held: Tuple[HeldParameter, ...] = ()


@dataclass(frozen=True)
class Method:
    """Estimator, the stage whose values are reported, and the settings that
    change what the values mean."""

    name: str
    stage: str
    settings: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelIdentity:
    """The nominal model: its name and the SHA-256 of its URDF file."""

    name: str
    urdf_sha256: Optional[str] = None
    urdf_sha256_reason: Optional[str] = None

    def __post_init__(self):
        reason = self.urdf_sha256_reason
        _value_or_reason("urdf_sha256", self.urdf_sha256, reason)


@dataclass(frozen=True)
class Metric:
    """A quality figure, named ``<stage>.<metric>``."""

    name: str
    unit: str
    value: Optional[float] = None
    value_reason: Optional[str] = None

    def __post_init__(self):
        _value_or_reason(self.name, self.value, self.value_reason)


@dataclass(frozen=True)
class RunIdentity:
    """When and with what the result was computed.

    ``data`` maps the configuration key of each input file to its SHA-256, or
    to ``None`` when the file could not be read.
    """

    run_id: str
    started: str
    finished: str
    figaroh_version: str
    data: Dict[str, Optional[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class EstimationResult:
    """The outcome of one calibration or identification run.

    ``status`` is ``ok``, ``failed`` (the solver did not converge) or
    ``rejected`` (the requested estimate did not meet its conditions). Only an
    ``ok`` result has estimated values, a covariance and fitted frames.
    """

    task: str
    status: str
    method: Method
    model: ModelIdentity
    run: RunIdentity
    status_reason: str = ""
    parameters: Tuple[ParameterEstimate, ...] = ()
    covariance: Optional[Covariance] = None
    covariance_reason: Optional[str] = None
    frames: Tuple[FrameEstimate, ...] = ()
    redundancy: Redundancy = field(default_factory=Redundancy)
    quality: Tuple[Metric, ...] = ()
    stages: Tuple[StageResult, ...] = ()
    user_metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        _one_of("task", self.task, TASKS)
        _one_of("status", self.status, STATUSES)
        _value_or_reason("covariance", self.covariance, self.covariance_reason)
        names = [p.name for p in self.parameters]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ResultError(f"parameters given twice: {twice}")
        if self.covariance is not None:
            fitted = {p.name for p in self.parameters if p.state == "estimated"}
            other = [n for n in self.covariance.names if n not in fitted]
            if other:
                raise ResultError(f"covariance of parameters not estimated: {other}")
        if self.status != "ok":
            values = [
                p.name
                for p in self.parameters
                if p.state == "estimated" and (p.estimate, p.std) != (None, None)
            ] + [
                f"{f.role} frame"
                for f in self.frames
                if f.state != "fixed" and f.xyz is not None
            ]
            if values or self.covariance is not None:
                raise ResultError(
                    f"a {self.status} result must not have estimated values: "
                    f"{values or 'covariance'}"
                )

    @property
    def valid(self) -> bool:
        return self.status == "ok"

    def parameter(self, name: str) -> ParameterEstimate:
        """The parameter called ``name``.

        Raises:
            KeyError: there is none.
        """
        for p in self.parameters:
            if p.name == name:
                return p
        raise KeyError(name)
