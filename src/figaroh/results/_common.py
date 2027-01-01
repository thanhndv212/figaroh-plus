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

"""What the calibration and identification builders share (#302)."""

import math
import re
from typing import Any, Dict, NamedTuple, Optional

import numpy as np
import pinocchio as pin

from figaroh.tools.provenance import collect_run_provenance
from figaroh.tools.stages import StageResult

from .result import (
    Covariance,
    EstimationResult,
    Method,
    Metric,
    ModelIdentity,
    ParameterEstimate,
    ResultError,
    RunIdentity,
    json_copy,
)

NOT_ESTIMATED = "not estimated"
# an absolute POSIX or Windows path, of which only the last part is kept
_PATH = re.compile(r"(?<![\w.:/\\])(?:/|[A-Za-z]:[\\/])(?:[^\s'\"/\\]+[/\\])+")


class Meaning(NamedTuple):
    """What a parameter name stands for."""

    kind: str
    description: str
    unit: str
    joint: Optional[str] = None
    body: Optional[str] = None


def declared_meanings(obj) -> Dict[str, Meaning]:
    """The parameters a subclass describes in ``result_parameters()``."""
    out = {}
    for name, entry in (obj.result_parameters() or {}).items():
        if not isinstance(entry, dict) or not entry.get("unit"):
            raise ResultError(
                f"result_parameters(): '{name}' needs a dictionary with a 'unit'"
            )
        out[name] = Meaning(
            kind=str(entry.get("kind", "custom")),
            description=str(entry.get("description", "Parameter of this workflow.")),
            unit=str(entry["unit"]),
        )
    return out


def unknown_parameter(obj, name) -> ResultError:
    return ResultError(
        f"the meaning and unit of parameter '{name}' are unknown. Describe it in "
        f"{type(obj).__name__}.result_parameters()."
    )


def joint_motion(model, joint: str, column: int = 0) -> str:
    """``rad`` or ``m``: what a joint's velocity ``column`` moves."""
    j = model.joints[model.getJointId(joint)]
    data = j.createData()
    # calc() takes the whole configuration and reads it at idx_q; a slice makes
    # it read past the end of the array.
    j.calc(data, pin.neutral(model))
    S = np.asarray(data.S, dtype=float).reshape(6, -1)
    return "rad" if np.any(S[3:, column]) else "m"


def parameter(name, meaning: Meaning, state, nominal, estimate, std, reasons=None):
    """A parameter whose missing numbers have the given ``reasons``."""
    reasons = reasons or {}
    values = {"nominal": nominal, "estimate": estimate, "std": std}
    clean: Dict[str, Any] = {}
    for key, value in values.items():
        value = None if value is None else float(value)
        if value is not None and not math.isfinite(value):
            value = None
        clean[key] = value
        if value is None:
            clean[f"{key}_reason"] = reasons.get(key) or f"no finite {key}"
    return ParameterEstimate(
        name=name,
        kind=meaning.kind,
        description=meaning.description,
        unit=meaning.unit,
        joint=meaning.joint,
        body=meaning.body,
        state=state,
        **clean,
    )


def covariance(kind, names, matrix) -> Covariance:
    rows = np.asarray(matrix, dtype=float).tolist()
    return Covariance(kind, tuple(names), tuple(tuple(row) for row in rows))


def _plain(value):
    """A JSON value: ``None`` for a number that is not finite."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    return str(value)


def without_paths(text) -> str:
    """``text`` with only the file name of each absolute path."""
    return _PATH.sub("", str(text))


def _stages(obj):
    return tuple(
        StageResult(
            s.stage,
            s.status,
            without_paths(s.reason),
            {
                k: {"value": _plain(m["value"]), "unit": str(m["unit"])}
                for k, m in s.metrics.items()
            },
            [without_paths(a) for a in s.artifacts],
        )
        for s in obj.stages
    )


def _metric(name, value, unit):
    value = _plain(value)
    if value is None:
        return Metric(name, unit or "1", None, "not a finite number")
    return Metric(name, unit or "1", float(value))


def build(
    obj,
    task,
    status,
    reason,
    method: Method,
    *,
    metrics=(),
    user_metadata=None,
    **parts,
) -> EstimationResult:
    """The result, with what both tasks take from the run record.

    ``metrics`` are ``(name, value, unit)`` besides those of the stages.
    """
    provenance = getattr(obj, "_run_provenance", None)
    started = getattr(obj, "_run_started_at", None)
    if provenance is None or provenance["timestamps"]["run_started"] != started:
        # solve() stopped before it stored one: this is of an earlier solve()
        provenance = collect_run_provenance(obj, task)
    digest = provenance["model"]["urdf_sha256"]
    known = digest not in (None, "unknown", "unavailable")
    times = provenance["timestamps"]
    quality = [
        _metric(f"{s.stage}.{name}", m["value"], m["unit"])
        for s in obj.stages
        if s.stage in ("fit", "validation", "physical")
        for name, m in s.metrics.items()
        if not isinstance(m["value"], (str, dict, list, tuple))
    ]
    quality += [_metric(*m) for m in metrics]
    return EstimationResult(
        task=task,
        status=status,
        status_reason=without_paths(reason),
        method=Method(method.name, method.stage, _plain(method.settings)),
        model=ModelIdentity(
            str(provenance["model"]["robot_name"]),
            digest if known else None,
            None if known else "the model was not loaded from a known URDF file",
        ),
        run=RunIdentity(
            run_id=str(provenance["run_id"]),
            started=str(times["run_started"]),
            # an earlier solve() may have left its end time
            finished=str(max(times["run_finished"], times["run_started"])),
            figaroh_version=str(provenance["software"].get("figaroh", "unknown")),
            data={
                key: entry.get("sha256") for key, entry in provenance["data"].items()
            },
        ),
        quality=tuple(quality),
        stages=_stages(obj),
        user_metadata=json_copy({} if user_metadata is None else user_metadata),
        **parts,
    )


def fit_record(obj):
    """The ``fit`` stage record.

    Raises:
        ResultError: ``solve()`` has not run.
    """
    for s in getattr(obj, "stages", None) or []:
        if s.stage == "fit":
            return s
    raise ResultError("estimation_result() needs solve() to have run")
