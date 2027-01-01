# Copyright [2021-2026] Thanh Nguyen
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

"""Longitudinal run archive — a fleet's V&V history.

``export_html_report()``/``export_verification_report()`` write to fixed
filenames that get overwritten by the next run, so a robot calibrated
monthly only ever has its most recent report on disk. :func:`archive_run`
instead writes each run to its own immutable, timestamped directory under
``results/runs/{asset_id}/{task}/{timestamp}_{git_short}/`` and appends a
one-line summary to ``results/runs/index.jsonl`` — a zero-dependency,
git-diffable, ``jq``-able index of every run ever performed, per asset.

Call after :meth:`~figaroh.identification.base_identification.BaseIdentification.solve`
(and, typically, after ``export_html_report()``/``export_verification_report()``
so their output gets copied in alongside the raw provenance/parameters).
"""

import csv
import json
import logging
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "compute_run_dir",
    "archive_run",
]


def _safe_path_component(value: Any) -> str:
    """Collapse anything that isn't alnum/dash/dot/underscore into '-',
    so a user-supplied asset_id can never escape the archive root or
    collide with filesystem-reserved characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return cleaned or "unnamed"


def _yaml_safe(value: Any) -> Any:
    """Best-effort conversion to pure Python primitives for YAML/JSON
    dumping. Config dicts carry numpy arrays and, for some robots,
    live pinocchio joint objects (``act_J``) — this never raises;
    anything it doesn't recognize becomes its ``str()``."""
    if isinstance(value, dict):
        return {str(k): _yaml_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, np.bool_):
            return bool(value)
    except ImportError:
        pass
    return str(value)


def _extract_parameters(obj: Any) -> Tuple[List[str], List[Any]]:
    """(names, values) of the fitted result — identification and
    calibration objects expose this under different attribute names."""
    result = getattr(obj, "result", None)
    selected = result.get("selected") if isinstance(result, dict) else None
    if isinstance(selected, dict):
        # select_stage asked for another estimate (#61): a rejected one
        # writes no parameters; the fit goes to fit_parameters.csv
        if selected.get("status") != "accepted" or selected.get("values") is None:
            return [], []
        return list(selected["names"]), list(selected["values"])
    if isinstance(result, dict) and "base parameters names" in result:
        return (
            list(result.get("base parameters names", [])),
            list(result.get("base parameters values", [])),
        )
    calib_config = getattr(obj, "calib_config", None)
    results_data = getattr(obj, "results_data", None)
    if isinstance(calib_config, dict) and isinstance(results_data, dict):
        return (
            list(calib_config.get("param_name", [])),
            list(results_data.get("calibrated parameters values", [])),
        )
    return [], []


def _append_index(
    root: Path,
    provenance: Dict[str, Any],
    run_dir: Path,
    no_result_file: Optional[str] = None,
) -> None:
    passed = None
    metrics: Dict[str, Any] = {}
    stages: Dict[str, Any] = {}
    selected_stage = None
    verdict_path = run_dir / "verdict.json"
    if verdict_path.exists():
        try:
            with open(verdict_path) as f:
                verdict_data = json.load(f)
            passed = verdict_data.get("passed")
            metrics = verdict_data.get("metrics", {})
            stages = verdict_data.get("stages", {})
            selected_stage = verdict_data.get("selected_stage")
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read verdict for index entry: {e}")

    entry = {
        "run_id": provenance.get("run_id"),
        "asset_id": provenance.get("asset", {}).get("asset_id"),
        "is_specified": provenance.get("asset", {}).get("is_specified"),
        "task": provenance.get("task"),
        "robot_name": provenance.get("model", {}).get("robot_name"),
        "run_finished": provenance.get("timestamps", {}).get("run_finished"),
        "passed": passed,
        "metrics": metrics,
        # per-stage verdicts and the reported stage (#63); absent in old runs
        "stages": stages,
        "selected_stage": selected_stage,
        # why this run has no result.json (#302); null when it was written
        "no_result_file": no_result_file,
        "path": str(run_dir),
    }
    index_path = root / "index.jsonl"
    with open(index_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def compute_run_dir(obj: Any, root: str = "results/runs") -> Path:
    """Compute this run's dedicated directory path from provenance.

    Deterministic for a given ``obj._run_provenance`` — safe to call more
    than once (e.g. once for the HTML report's output_path, again for the
    verdict's) and get back the identical path, since the timestamp is
    read from the already-fixed provenance record, never re-derived from
    wall clock.

    Args:
        obj: A ``BaseIdentification``/``BaseCalibration`` instance after
            :meth:`solve` has been called (i.e. ``_run_provenance`` is
            populated).
        root: Archive root directory (created if missing).

    Returns:
        Path: The directory for this run, created if missing.

    Raises:
        AttributeError: If called before :meth:`solve`.
    """
    provenance = getattr(obj, "_run_provenance", None)
    if provenance is None:
        raise AttributeError("No run provenance available. Run solve() first.")

    task = provenance.get("task", "unknown")
    asset_id = provenance.get("asset", {}).get("asset_id", "unknown")

    run_finished = provenance.get("timestamps", {}).get("run_finished")
    try:
        dt = datetime.fromisoformat(run_finished)
    except (TypeError, ValueError):
        dt = datetime.now(timezone.utc)
    ts_compact = dt.strftime("%Y%m%dT%H%M%SZ")
    git_short = provenance.get("software", {}).get("git_commit", "nogit")[:8]

    root_path = Path(root)
    run_dir = (
        root_path
        / _safe_path_component(asset_id)
        / _safe_path_component(task)
        / f"{ts_compact}_{_safe_path_component(git_short)}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_result_file(obj: Any, run_dir: Path) -> Optional[str]:
    """Write ``result.json`` (#302). Returns why it was not written, if so."""
    if not hasattr(obj, "estimation_result"):
        return f"{type(obj).__name__} has no estimation_result()"
    from figaroh.results import ResultError, write_result

    try:
        write_result(obj.estimation_result(), run_dir / "result.json")
    except ResultError as e:
        # a warning, not a log record: the NullHandler above hides those from
        # scripts that do not configure logging
        warnings.warn(f"result.json not written: {e}", UserWarning, stacklevel=3)
        return str(e)
    return None


def archive_run(obj: Any, run_dir: Path) -> str:
    """Finalize archiving into an already-computed run_dir.

    Writes provenance.json / config.snapshot.yaml / parameters.csv /
    result.json (:mod:`figaroh.results`), and
    appends the index.jsonl entry (reading run_dir/verdict.json for
    pass/metrics if the caller already wrote one there).

    A result that ``result.json`` cannot describe raises a ``UserWarning``;
    the reason is kept as ``no_result_file`` in the index entry and the other
    files are still written.

    Args:
        obj: A ``BaseIdentification``/``BaseCalibration`` instance after
            :meth:`solve` has been called (i.e. ``_run_provenance`` is
            populated).
        run_dir: The directory for this run (typically obtained via
            :func:`compute_run_dir`). Expected to already exist; the
            caller should have written ``report.html`` and/or
            ``verdict.json`` there before calling this function.

    Returns:
        str: The path to this run's archive directory (echoed back for
            convenience).

    Raises:
        AttributeError: If called before :meth:`solve`.
    """
    provenance = getattr(obj, "_run_provenance", None)
    if provenance is None:
        raise AttributeError("No run provenance available. Run solve() first.")

    with open(run_dir / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=2, default=str)

    config = getattr(obj, "identif_config", None) or getattr(obj, "calib_config", None)
    if config:
        with open(run_dir / "config.snapshot.yaml", "w") as f:
            yaml.dump(_yaml_safe(config), f, default_flow_style=False, sort_keys=True)

    stages = getattr(obj, "stages", None)
    if stages:
        from figaroh.tools.stages import SCHEMA_VERSION, stages_as_dicts

        with open(run_dir / "stages.json", "w") as f:
            json.dump(
                {"schema_version": SCHEMA_VERSION, "stages": stages_as_dicts(obj)},
                f,
                indent=2,
                default=str,
            )

    param_names, param_values = _extract_parameters(obj)
    if param_names:
        with open(run_dir / "parameters.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["parameter", "value"])
            writer.writerows(zip(param_names, param_values))

    result = getattr(obj, "result", None)
    if isinstance(result, dict) and isinstance(result.get("selected"), dict):
        # the base-parameter fit stays available beside the selected estimate
        with open(run_dir / "fit_parameters.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["parameter", "value"])
            writer.writerows(
                zip(
                    result.get("base parameters names", []),
                    result.get("base parameters values", []),
                )
            )

    no_result_file = _write_result_file(obj, run_dir)

    # Determine the root for index (run_dir is .../root/asset/task/timestamp/)
    root_path = run_dir.parent.parent.parent
    _append_index(root_path, provenance, run_dir, no_result_file)
    logger.info(f"Run archived to {run_dir}")
    return str(run_dir)
