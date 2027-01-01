"""Types and file format of an estimation result (#302)."""

import dataclasses
import json
import typing

import numpy as np
import pytest

from figaroh import results
from figaroh.results import (
    EstimationResult,
    FrameEstimate,
    Method,
    ModelIdentity,
    ParameterEstimate,
    ResultError,
    RunIdentity,
    read_result,
    result_schema,
    write_result,
)
from figaroh.results._common import without_paths
from figaroh.results.result import json_copy


def _parameter(name="a", **changes):
    given = dict(nominal=0.0, estimate=0.1, std_reason="unknown")
    return ParameterEstimate(
        name, "custom", "A.", "m", "estimated", **{**given, **changes}
    )


def _result(**changes):
    given = dict(
        task="calibration",
        status="ok",
        method=Method("least_squares", "fit"),
        model=ModelIdentity("robot", "ab"),
        run=RunIdentity("id", "2026-12-30T00:00:00", "2026-12-30T00:00:01", "1.7.0"),
        parameters=(_parameter(),),
        covariance_reason="unknown",
    )
    return EstimationResult(**{**given, **changes})


@pytest.fixture
def written(tmp_path):
    """Write a result, change its JSON, return the path."""

    def write(change=lambda data: None, **changes):
        path = tmp_path / "result.json"
        write_result(_result(**changes), path)
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    return write


def test_numbers_and_metadata_come_back_unchanged(tmp_path):
    values = [0.1 + 0.2, 5e-324, -1.7976931348623157e308, -0.0, 1e23]
    metadata = {"é": [1, 1.0, True, None, {"deep": values}], "empty": {}}
    given = _result(
        parameters=tuple(_parameter(f"p{i}", estimate=v) for i, v in enumerate(values)),
        user_metadata=metadata,
    )
    back = read_result(write_result(given, tmp_path / "r.json"))
    assert back == given
    assert repr(back) == repr(given)  # 1 and 1.0, 0.0 and -0.0 are equal
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


@pytest.mark.parametrize(
    "value", [(1, 2), np.float64(1.0), float("nan"), {1: "a"}, {"a": [object()]}]
)
def test_metadata_json_would_change_is_refused(tmp_path, value):
    with pytest.raises(ResultError, match="user_metadata"):
        json_copy(value)
    with pytest.raises(ResultError, match="user_metadata"):
        write_result(_result(user_metadata={"x": value}), tmp_path / "r.json")
    assert not list(tmp_path.iterdir())


def test_versions_and_keys(written):
    path = written(lambda d: d.update(schema_version=2))
    with pytest.raises(ResultError, match="Update FIGAROH"):
        read_result(path)
    path = written(lambda d: (d.update(new=1), d["parameters"][0].update(new=1)))
    assert read_result(path) == _result()
    path = written(lambda d: d["parameters"][0].pop("unit"))
    with pytest.raises(ResultError, match=r"parameters\[0\] has no 'unit'"):
        read_result(path)
    path = written(lambda d: d["parameters"][0].update(estimate="0.1"))
    with pytest.raises(ResultError, match=r"parameters\[0\].estimate"):
        read_result(path)


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"schema_version": NaN}'])
def test_other_files_are_refused(tmp_path, text):
    path = tmp_path / "r.json"
    path.write_text(text)
    with pytest.raises(ResultError):
        read_result(path)


def test_contradictions_are_refused():
    with pytest.raises(ResultError, match="reason"):
        _parameter(estimate=None)
    with pytest.raises(ResultError, match="nan"):
        _parameter(estimate=float("nan"))
    with pytest.raises(ResultError, match="unit"):
        ParameterEstimate("a", "custom", "A.", "", "estimated")
    with pytest.raises(ResultError, match="twice"):
        _result(parameters=(_parameter(), _parameter()))
    for status in ("failed", "rejected"):
        with pytest.raises(ResultError, match="must not have estimated values"):
            _result(status=status)
    with pytest.raises(ResultError, match="4 numbers"):
        FrameEstimate("base", "a", "b", "fixed", (0.0,) * 3, (1.0,) * 3)


def test_absolute_paths_are_shortened():
    assert without_paths("no /home/me/x/data.csv here") == "no data.csv here"
    assert without_paths(r"C:\Users\me\data.csv") == "data.csv"
    assert without_paths("N·m/rad and a/b") == "N·m/rad and a/b"


def _objects(kind, seen):
    """Every dataclass reachable from ``kind``."""
    if dataclasses.is_dataclass(kind):
        if kind not in seen:
            seen.add(kind)
            for hint in typing.get_type_hints(kind).values():
                _objects(hint, seen)
    for arg in typing.get_args(kind):
        _objects(arg, seen)
    return seen


def test_the_schema_has_the_fields_of_the_types():
    jsonschema = pytest.importorskip("jsonschema")
    schema = result_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    described = []

    def walk(node):
        if isinstance(node, dict):
            if "properties" in node:
                described.append(frozenset(node["properties"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    for kind in _objects(EstimationResult, set()):
        names = frozenset(f.name for f in dataclasses.fields(kind))
        assert names in described, kind.__name__


def test_all_names_exist():
    assert all(hasattr(results, name) for name in results.__all__)
