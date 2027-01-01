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

"""Write and read an estimation result as strict JSON (#302).

The JSON Schema ``result.schema.json`` next to this module describes the file.
"""

import json
import os
import typing
from dataclasses import MISSING, asdict, fields, is_dataclass
from importlib import resources
from typing import Any, Dict

from .result import (
    SCHEMA_VERSION,
    EstimationResult,
    InvalidResultError,
    ResultError,
    json_copy,
)


def result_schema() -> Dict[str, Any]:
    """The JSON Schema (draft 2020-12) of the file."""
    path = resources.files("figaroh.results") / "result.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def write_result(result: EstimationResult, path) -> str:
    """Write ``result`` to ``path`` as JSON.

    The file is replaced only once it is complete.

    Returns:
        ``path`` as a string.

    Raises:
        ResultError: the metadata, method settings or stage metrics of the
            result contain something that is not a JSON type.
    """
    data = asdict(result)
    json_copy(data["user_metadata"])
    json_copy(data["method"]["settings"], "method.settings")
    json_copy([s["metrics"] for s in data["stages"]], "stage metrics")
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    path = os.fspath(path)
    partial = f"{path}.part"
    with open(partial, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.replace(partial, path)
    return path


def _build(kind, data, where):
    """``data`` as an instance of the annotated type ``kind``."""
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin is typing.Union:  # Optional
        return None if data is None else _build(args[0], data, where)
    if origin is tuple:
        if not isinstance(data, list):
            raise ResultError(f"{where} is not a list")
        kinds = [args[0]] * len(data) if args[-1] is Ellipsis else args
        if len(kinds) != len(data):
            raise ResultError(f"{where} has {len(data)} entries, not {len(kinds)}")
        return tuple(
            _build(k, v, f"{where}[{i}]") for i, (k, v) in enumerate(zip(kinds, data))
        )
    if is_dataclass(kind):
        if not isinstance(data, dict):
            raise ResultError(f"{where} is not an object")
        hints, given = typing.get_type_hints(kind), {}
        for f in fields(kind):
            if f.name in data:
                key = f"{where}.{f.name}"
                given[f.name] = _build(hints[f.name], data[f.name], key)
            elif f.default is MISSING and f.default_factory is MISSING:
                raise ResultError(f"{where} has no {f.name!r}")
        try:
            return kind(**given)  # type: ignore[operator]
        except ResultError:
            raise
        except ValueError as e:
            raise ResultError(f"{where}: {e}") from e
    if kind is float and type(data) is int:
        return float(data)
    plain = {dict: dict, list: list}.get(origin, kind)
    if plain is not Any and type(data) is not plain:
        raise ResultError(f"{where} is {data!r}, not a {plain.__name__}")
    return data


def _not_json(token):
    raise ResultError(f"{token} is not a JSON number")


def read_result(path, allow_invalid: bool = False) -> EstimationResult:
    """Read a file of :func:`write_result`.

    Args:
        path: the file
        allow_invalid: return the result of a failed run or a rejected
            estimate too. It has reasons and metrics, but no values.

    Raises:
        InvalidResultError: the status is not ``ok`` and ``allow_invalid`` is
            False.
        ResultError: the file is not a FIGAROH result, or a newer FIGAROH
            wrote it with a later schema version.
    """
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f, parse_constant=_not_json)
        except ValueError as e:
            raise ResultError(f"{path} is not a FIGAROH result file: {e}") from e
    version = data.get("schema_version") if isinstance(data, dict) else None
    if type(version) is not int or version < 1:
        raise ResultError(f"{path} is not a FIGAROH result file: no schema_version")
    if version > SCHEMA_VERSION:
        raise ResultError(
            f"{path} has schema version {version}; this FIGAROH reads up to "
            f"{SCHEMA_VERSION}. Update FIGAROH."
        )
    result = _build(EstimationResult, data, "result")
    if not result.valid and not allow_invalid:
        raise InvalidResultError(
            f"{path} is the result of a {result.status} run "
            f"({result.status_reason or 'no reason given'}) and has no values. "
            "Use allow_invalid=True to read its reasons and metrics."
        )
    return result
