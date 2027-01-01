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

"""HTML diagnostic report generation for calibration results.

Renders the same statistics as
``BaseCalibration.print_quality_report()`` (convergence, per-DOF
residuals, parameter uncertainty, correlation, validation) as a
self-contained, shareable HTML page instead of terminal text — with a
visual encoding of which parameters are well identified and which are
not, and an auto-generated "insights" list flagging things worth a
second look.
"""

import logging
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

from figaroh.tools._report_common import (
    _SERIES_CHART_SCRIPT,
    _STYLE,
    UNCERTAINTY_WARN_PCT,
    _correlation_section,
    _esc,
    _insights_section,
    _param_uncertainty_section,
    _provenance_section,
    _stages_section,
    excluded_samples,
    closed_loops_text,
    noise_ratio_text,
    _run_title,
    _series_panel_section,
)

# Re-exported for downstream report consumers that import them from here.
from figaroh.tools._report_common import (  # noqa: F401
    UNCERTAINTY_CAUTION_PCT,
    _uncertainty_tier,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

OUTLIER_WARN_PCT = 10.0


__all__ = [
    "generate_calibration_report",
]


def _build_insights(
    eval_: Dict[str, Any],
    n_samples: int,
    param_names: List[str],
    validation: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Auto-flag things worth a second look. Returns list of
    {'level': 'warn'|'info', 'text': str}."""
    insights: List[Dict[str, str]] = []

    if not eval_.get("optimization_success", True):
        insights.append(
            {
                "level": "warn",
                "text": "Optimization did not report success — treat "
                "results with caution.",
            }
        )

    cond_label = eval_.get("condition_label", "unavailable")
    cond_num = eval_.get("condition_number", float("nan"))
    if cond_label == "ill-conditioned":
        insights.append(
            {
                "level": "warn",
                "text": f"Condition number {cond_num:.1f} is ill-conditioned "
                "— consider a richer excitation trajectory or fewer "
                "simultaneously identified parameters.",
            }
        )
    elif cond_label == "moderately conditioned":
        insights.append(
            {
                "level": "info",
                "text": f"Condition number {cond_num:.1f} is moderately "
                "conditioned — usable, but not optimal.",
            }
        )

    loops = eval_.get("closed_loops") or {}
    if loops.get("other_assembly_rows"):
        insights.append(
            {
                "level": "warn",
                "text": f"CSV rows {loops['other_assembly_rows']} are on the other "
                "side of a singular posture from the reference with the fitted "
                "geometry — check their measurements and the fitted values.",
            }
        )
    elif loops and loops["smallest_regularity"] < loops["nearly_singular"]:
        insights.append(
            {
                "level": "warn",
                "text": f"The posture of CSV row {loops['smallest_regularity_row']} is "
                "nearly singular with the fitted geometry — small errors move its "
                "passive joints a lot.",
            }
        )

    outlier_pct = eval_.get("outlier_percentage", 0.0)
    n_outliers = eval_.get("n_outliers", 0)
    if outlier_pct > OUTLIER_WARN_PCT:
        insights.append(
            {
                "level": "warn",
                "text": f"{n_outliers} samples excluded as outliers "
                f"({outlier_pct:.1f}% of {n_samples} samples: "
                f"{eval_.get('excluded_samples', [])}) — "
                "check data quality if this seems high.",
            }
        )

    residual_dof = eval_.get("residual_dof")
    if residual_dof is not None and residual_dof <= 0:
        insights.append(
            {
                "level": "warn",
                "text": f"{residual_dof} residual degrees of freedom "
                "(no more observations than parameters): parameter "
                "uncertainty is not estimable and the fit residual says "
                "nothing about accuracy.",
            }
        )

    std_pctg = eval_.get("param_stddev_percentage", [])
    poor = [
        param_names[i] if i < len(param_names) else f"param_{i}"
        for i, sp in enumerate(std_pctg)
        if sp is not None and not math.isnan(sp) and sp > UNCERTAINTY_WARN_PCT
    ]
    if poor:
        names = ", ".join(poor[:6]) + (", ..." if len(poor) > 6 else "")
        insights.append(
            {
                "level": "warn",
                "text": f"{len(poor)} parameter(s) have >"
                f"{UNCERTAINTY_WARN_PCT:.0f}% relative uncertainty "
                f"and are poorly identified: {names}.",
            }
        )

    corr_pairs = eval_.get("correlated_pairs", [])
    if corr_pairs:
        insights.append(
            {
                "level": "warn",
                "text": f"{len(corr_pairs)} parameter pair(s) are strongly "
                "correlated (|ρ| > 0.8) — the excitation "
                "trajectory may not separate them; consider fixing "
                "one or redesigning the trajectory.",
            }
        )

    if validation is None:
        insights.append(
            {
                "level": "info",
                "text": "No held-out validation computed by this "
                "calibration — these metrics reflect fit quality on the "
                "training set only, not generalization.",
            }
        )
    else:
        if validation.get("validation_source") == "calibration_data_fallback":
            insights.append(
                {
                    "level": "warn",
                    "text": "No validation_data_file loaded — "
                    "validation metrics fall back to the "
                    "calibration data itself and do NOT test "
                    "generalization to new configurations.",
                }
            )

    if not insights:
        insights.append(
            {
                "level": "info",
                "text": "No issues detected by these diagnostics; this is not an acceptance verdict.",
            }
        )

    return insights


def _summary_section(eval_: Dict[str, Any], n_samples: int) -> str:
    status_ok = eval_.get("optimization_success", False)
    status = "converged" if status_ok else "failed"
    status_class = "ok" if status_ok else "bad"
    cond_num = eval_.get("condition_number", float("nan"))
    cond_label = eval_.get("condition_label", "unavailable")
    cond_str = (
        f"{cond_num:.1f} ({_esc(cond_label)})"
        if not math.isnan(cond_num)
        else _esc(cond_label)
    )
    noise = noise_ratio_text(eval_)
    noise_line = (
        f'<p class="muted">Measurement noise: {_esc(noise)}</p>' if noise else ""
    )
    loops = closed_loops_text(eval_)
    loops_line = f'<p class="muted">Closed loops: {_esc(loops)}</p>' if loops else ""
    return f"""
    <div class="stat-row">
      <div class="stat">
        <div class="stat-label">Convergence</div>
        <div class="stat-value tag {status_class}">{_esc(status)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Iterations</div>
        <div class="stat-value">{eval_.get("n_iterations", 0)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Cost</div>
        <div class="stat-value">{eval_.get("cost", float("nan")):.6f}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Samples</div>
        <div class="stat-value">{n_samples}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Excluded outliers</div>
        <div class="stat-value">{eval_.get("n_outliers", 0)}
          ({eval_.get("outlier_percentage", 0.0):.1f}%)</div>
      </div>
      <div class="stat">
        <div class="stat-label">Condition number</div>
        <div class="stat-value">{cond_str}</div>
      </div>
    </div>
    {noise_line}
    {loops_line}
    """


def _excluded_section(eval_: Dict[str, Any]) -> str:
    """Table of the samples excluded as outliers; empty when there are none."""
    samples = excluded_samples(eval_)
    if not samples:
        return ""
    has_angle = eval_.get("outlier_threshold_rotation") is not None
    rows = "".join(
        "<tr>"
        f"<td>{_esc(s['sample'])}</td>"
        f"<td>{_esc(s['reason'])}</td>"
        f"<td class=\"num\">{_esc(s['position'])}</td>"
        + (f"<td class=\"num\">{_esc(s['attitude'])}</td>" if has_angle else "")
        + "</tr>"
        for s in samples
    )
    return f"""
  <section>
    <h2>Excluded samples</h2>
    <div class="card">
    <table class="data">
      <thead>
        <tr><th>Sample</th><th>Threshold exceeded</th><th>Position error</th>
            {"<th>Attitude error</th>" if has_angle else ""}</tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
    </div>
  </section>
"""


def _per_dof_section(per_dof: Dict[str, Any]) -> str:
    names = per_dof.get("dof_names", [])
    if not names:
        return '<p class="muted">No per-DOF residual data available.</p>'

    rows = []
    for i, name in enumerate(names):

        def _at(key):
            arr = per_dof.get(key, [])
            return arr[i] if i < len(arr) else float("nan")

        rows.append(
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td class=\"num\">{_at('mean'):.4f}</td>"
            f"<td class=\"num\">{_at('std'):.4f}</td>"
            f"<td class=\"num\">{_at('rmse'):.4f}</td>"
            f"<td class=\"num\">{_at('max_abs'):.4f}</td>"
            f"<td class=\"num\">{_at('r_squared'):.4f}</td>"
            "</tr>"
        )

    # aggregates are NaN for a kind with no measured component (#100)
    overall = per_dof.get("overall", {})
    stats = []
    for stat, key in (("RMSE", "rmse"), ("MAE", "mae"), ("max", "max")):
        for kind, prefix, unit, digits in (
            ("Position", "pos", "mm", 2),
            ("Orientation", "orient", "deg", 4),
        ):
            value = overall.get(f"{prefix}_{key}_{unit}")
            if value is None or math.isnan(value):
                continue
            stats.append(
                f"""
          <div class="stat">
            <div class="stat-label">{kind} {stat}</div>
            <div class="stat-value">{value:.{digits}f} {unit}</div>
          </div>"""
            )
    overall_html = (
        f'<div class="stat-row" style="margin-top:14px;">{"".join(stats)}</div>'
        if stats
        else ""
    )

    return f"""
    <table class="data">
      <thead>
        <tr><th>DOF</th><th>Mean</th><th>Std</th><th>RMSE</th>
            <th>Max</th><th>R²</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
    {overall_html}
    """


def _calibration_uncertainty_section(
    eval_: Dict[str, Any], param_names: List[str]
) -> str:
    std_dev = eval_.get("param_stdev", [])
    if std_dev and all(math.isnan(sd) for sd in std_dev):
        # calc_stddev() found no residual degrees of freedom (#100)
        return (
            f'<p class="muted">{eval_.get("residual_dof", 0)} residual '
            "degrees of freedom — uncertainty not estimable.</p>"
        )
    return _param_uncertainty_section(
        param_names,
        std_dev,
        eval_.get("param_stddev_percentage", []),
        eval_.get("param_values"),
    )


def _validation_section(validation: Optional[Dict[str, Any]]) -> str:
    if validation is None:
        return (
            '<p class="muted">Validation not computed by this '
            "calibration. Set validation_data_file, or report a held-out "
            "evaluation done outside BaseCalibration, to test "
            "generalization beyond the excitation trajectory.</p>"
        )

    def _row(label, nominal, calibrated, improvement, unit):
        arrow = "↓" if improvement > 0 else "↑"
        return (
            "<tr>"
            f"<td>{_esc(label)}</td>"
            f'<td class="num">{nominal:.2f} {unit}</td>'
            f'<td class="num">{calibrated:.2f} {unit}</td>'
            f'<td class="num">{improvement:.1f}% {arrow}</td>'
            "</tr>"
        )

    warning_html = ""
    if validation.get("validation_source") == "calibration_data_fallback":
        warning_html = (
            '<p class="warning">⚠ No validation_data_file was loaded by '
            "this calibration — falling back to calibration data. These "
            "metrics are <strong>not</strong> an independent "
            "generalization test; a held-out evaluation done elsewhere "
            "is not shown here.</p>"
        )

    rows = [
        _row(
            label,
            validation[f"{kind}_nominal_{unit}"],
            validation[f"{kind}_calibrated_{unit}"],
            validation[f"{kind.split('_')[0]}_improvement_pct"],
            unit,
        )
        for label, kind, unit in (
            ("Position RMSE", "pos_rmse", "mm"),
            ("Orientation RMSE", "orient_rmse", "deg"),
            ("Position max", "pos_max", "mm"),
            ("Orientation max", "orient_max", "deg"),
        )
        # skip a kind with no measured component (#100)
        if not math.isnan(validation[f"{kind}_nominal_{unit}"])
    ]
    # several points of one body (#119): position RMSE of each
    if validation.get("n_markers", 1) > 1:
        for k, (nominal, calibrated) in enumerate(
            zip(
                validation.get("pos_rmse_nominal_per_point_mm", []),
                validation.get("pos_rmse_calibrated_per_point_mm", []),
            )
        ):
            gain = (nominal - calibrated) / nominal * 100 if nominal else 0.0
            rows.append(
                _row(f"Position RMSE, point {k + 1}", nominal, calibrated, gain, "mm")
            )

    set_label = (
        "calibration set (fallback)"
        if validation.get("validation_source") == "calibration_data_fallback"
        else "held-out set"
    )
    return f"""
    {warning_html}
    <p class="muted">{set_label}, n={validation.get("n_val_samples", 0)}</p>
    <table class="data">
      <thead>
        <tr><th>Metric</th><th>Nominal</th><th>Calibrated</th>
            <th>Improvement</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
    """


def _redistributed_section(
    redistributed: Optional[Dict[str, Dict[str, float]]], closed_loops: bool = False
) -> str:
    """Render the minimum-norm-redistributed standard-parameter table.

    Shares ``_param_uncertainty_section`` verbatim with the base-only
    "Parameter uncertainty" section above it — same table/tier-bar
    rendering, different (larger, redistributed) parameter set.
    """
    if closed_loops:
        return (
            '<p class="muted">Not available for robots with closed loops. Write '
            "the fitted geometry with "
            "figaroh.tools.closed_loop_export.export_closed_loop_parameters()."
            "</p>"
        )
    if not redistributed:
        return (
            '<p class="muted">Redistribution not available for this run '
            "(requires create_param_list() to have populated the "
            "base-mapping; see BaseCalibration.redistribute_parameters).</p>"
        )

    names = list(redistributed.keys())
    values = [redistributed[n]["value"] for n in names]
    std_dev = [redistributed[n]["std_dev"] for n in names]
    std_pctg = [
        100.0 * sd / abs(v) if v != 0 else float("nan")
        for v, sd in zip(values, std_dev)
    ]
    intro = (
        '<p class="muted">Joint corrections for export '
        "(BaseCalibration.redistribute_parameters). For the structural "
        "method, the fitted base parameters are lifted onto every joint "
        "parameter by a weighted minimum-norm lift with the expected error "
        "sizes, holding base-frame and dropped rows at 0: parameters that "
        "were represented by another one in the fit get their share. It "
        "does not change what the model predicts. The standard deviations "
        "are conditional on that lift, not unconditional physical "
        "uncertainties of individual parameters.</p>"
    )
    return intro + _param_uncertainty_section(names, std_dev, std_pctg, values)


def _compliance_section(compliance: Optional[List[Dict[str, Any]]]) -> str:
    """Compliance gains against their joint's offset (#293); empty without."""
    if not compliance:
        return ""

    def num(value, spec):
        return "n/a" if value is None else format(value, spec)

    rows = "".join(
        "<tr>"
        f"<td>{_esc(c['name'])}</td>"
        f'<td class="num">{num(c["value"], ".3e")}</td>'
        f'<td class="num">{num(c["std_dev"], ".1e")}</td>'
        f'<td class="num">{num(c["prior"], ".1e")}</td>'
        f"<td>{_esc(c['offset'] or 'not estimated')}</td>"
        f'<td class="num">{num(c["correlation"], "+.3f")}</td>'
        "</tr>"
        for c in compliance
    )
    return f"""
  <section>
    <h2>Joint compliance</h2>
    <div class="card">
    <p class="muted">Gains in rad/(N&middot;m) for revolute joints and m/N for
    prismatic ones. A correlation near &plusmn;1 means the postures do not
    separate the gain from the joint offset; a standard deviation near the
    prior means the data did not inform the gain.</p>
    <table class="data">
      <thead><tr><th>Gain</th><th>Value</th><th>Std dev</th><th>Prior</th>
        <th>Joint offset</th><th>Correlation</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    </div>
  </section>
"""


def _session_frames_section(frames: Optional[Dict[str, Dict[str, float]]]) -> str:
    """Base and tool frames of each session (#295); empty without."""
    if not frames:
        return ""
    head = "".join(f"<th>{_esc(s)}</th>" for s in frames)
    rows = "".join(
        f"<tr><td>{_esc(name)}</td>"
        + "".join(f'<td class="num">{f[name]:+.6f}</td>' for f in frames.values())
        + "</tr>"
        for name in next(iter(frames.values()))
    )
    return f"""
  <section>
    <h2>Frames per session</h2>
    <div class="card">
    <p class="muted">Measurement frames estimated for each session (m, rad).
    They describe the setup; the joint corrections are shared by every
    session.</p>
    <table class="data">
      <thead><tr><th>Parameter</th>{head}</tr></thead>
      <tbody>{rows}</tbody>
    </table>
    </div>
  </section>
"""


def generate_calibration_report(
    calibrator, output_path: Optional[str] = None, title: Optional[str] = None
) -> str:
    """Render a self-contained HTML diagnostic report for a calibration run.

    Reuses the metrics already computed by
    ``BaseCalibration.print_quality_report()`` — no new computation is
    performed here, only presentation.

    Args:
        calibrator: A ``BaseCalibration`` instance after ``solve()`` has
            been called (i.e. ``evaluation_metrics``/``results_data`` are
            populated).
        output_path: If given, the HTML is also written to this path.
        title: Optional report title. Defaults to the robot's class name.

    Returns:
        The rendered HTML document as a string.

    Raises:
        AttributeError: If ``calibrator`` has not been solved yet.
    """
    eval_ = calibrator.evaluation_metrics
    calib_config = calibrator.calib_config
    n_samples = calib_config.get("NbSample", 0)
    param_names = calib_config.get("param_name", [])

    validation = None
    results_data = getattr(calibrator, "results_data", None) or {}
    if "validation_metrics" in results_data:
        validation = results_data["validation_metrics"]

    insights = _build_insights(eval_, n_samples, param_names, validation)

    redistributed = None
    try:
        redistributed = calibrator.redistribute_parameters()
    except Exception as e:
        logger.debug("redistribute_parameters unavailable for report: %s", e)

    provenance = getattr(calibrator, "_run_provenance", None)
    report_title = title or (
        f"{_run_title(provenance, type(calibrator).__name__)} "
        "— Calibration Quality Report"
    )
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    from figaroh.tools.provenance import collect_splits
    from figaroh.tools.stages import stages_as_dicts

    stage_records = stages_as_dicts(calibrator)
    splits = collect_splits(calibrator)

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_esc(report_title)}</title>
<style>{_STYLE}</style>
<script>{_SERIES_CHART_SCRIPT}</script>
</head>
<body>
<div class="page">
  <h1>{_esc(report_title)}</h1>
  <p class="subtitle">Generated {_esc(timestamp)}</p>

  <section>
    <h2>Provenance</h2>
    <div class="card">{_provenance_section(provenance)}</div>
  </section>

  <section>
    <h2>Summary</h2>
    <div class="card">{_summary_section(eval_, n_samples)}</div>
  </section>

  <section>
    <h2>Stages and data</h2>
    <div class="card">{_stages_section(stage_records, splits)}</div>
  </section>
  {_excluded_section(eval_)}

  <section>
    <h2>Insights</h2>
    {_insights_section(insights)}
  </section>

  <section>
    <h2>Per-DOF residuals</h2>
    <div class="card">{_per_dof_section(eval_.get("per_dof_stats", {}))}</div>
  </section>

  <section>
    <h2>Validation</h2>
    <div class="card">{_validation_section(validation)}</div>
  </section>

  <section>
    <h2>Before / after</h2>
    <div class="card">{_series_panel_section(
        validation, "calibration", "series-panel"
    )}</div>
  </section>

  <section>
    <h2>Parameter uncertainty</h2>
    <div class="card">{_calibration_uncertainty_section(eval_, param_names)}</div>
  </section>

  <section>
    <h2>Redistributed standard parameters</h2>
    <div class="card">{_redistributed_section(
        redistributed, "closed_loops" in eval_
    )}</div>
  </section>

  <section>
    <h2>Parameter correlation</h2>
    <div class="card">{_correlation_section(
        eval_.get("correlated_pairs", [])
    )}</div>
  </section>
{_compliance_section(eval_.get("compliance"))}
{_session_frames_section(eval_.get("session_frames"))}
  <footer>Generated by figaroh.tools.report</footer>
</div>
</body>
</html>
"""

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(doc)

    return doc
