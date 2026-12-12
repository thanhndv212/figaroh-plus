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

"""HTML diagnostic report generation for dynamic identification results.

Renders the same statistics as
``BaseIdentification.print_quality_report()`` (condition number, torque
residuals, base-parameter uncertainty, held-out validation, optional
physical-consistency / reconstruction status) as a self-contained,
shareable HTML page — the identification analogue of
``tools/report.py``'s calibration report.

Identification and calibration produce structurally different
diagnostics (a one-shot linear QR solve vs. an iterative nonlinear fit
with outlier removal), so this is a separate adapter rather than a
forced re-use of ``generate_calibration_report`` — see
``docs/decisions/roadmap-mujoco-sysid-inspired-features.md`` (Feature
1b) for the comparison that motivated this split. Only the
domain-independent HTML/CSS layer is shared, via
``tools/_report_common.py``.
"""

import math
from datetime import datetime
from typing import Any, Dict, List, Optional

from figaroh.tools._report_common import (
    _SERIES_CHART_SCRIPT,
    _STYLE,
    UNCERTAINTY_WARN_PCT,
    _esc,
    _insights_section,
    _param_uncertainty_section,
    _provenance_section,
    _stages_section,
    _run_title,
    _series_panel_section,
)

CONDITION_ILL_THRESHOLD = 1000.0
CONDITION_MODERATE_THRESHOLD = 100.0
LOW_CORRELATION_WARN = 0.9


__all__ = [
    "generate_identification_report",
]


def _condition_label(cond_num: float) -> str:
    if math.isnan(cond_num):
        return "unavailable"
    if cond_num > CONDITION_ILL_THRESHOLD:
        return "ill-conditioned"
    if cond_num > CONDITION_MODERATE_THRESHOLD:
        return "moderately conditioned"
    return "well-conditioned"


def _build_insights(
    result: Dict[str, Any],
    std_relative: Optional[List[float]],
    base_names: List[str],
    validation: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Auto-flag things worth a second look. Returns list of
    {'level': 'warn'|'info', 'text': str}."""
    insights: List[Dict[str, str]] = []

    cond_num = result.get("condition number", float("nan"))
    cond_label = _condition_label(cond_num)
    if cond_label == "ill-conditioned":
        insights.append(
            {
                "level": "warn",
                "text": f"Condition number {cond_num:.1f} is ill-conditioned "
                "— consider a richer excitation trajectory or fewer "
                "simultaneously identified base parameters.",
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

    if std_relative:
        poor = [
            base_names[i] if i < len(base_names) else f"param_{i}"
            for i, sp in enumerate(std_relative)
            if sp is not None and not math.isnan(sp) and abs(sp) > UNCERTAINTY_WARN_PCT
        ]
        if poor:
            names = ", ".join(poor[:6]) + (", ..." if len(poor) > 6 else "")
            insights.append(
                {
                    "level": "warn",
                    "text": f"{len(poor)} base parameter(s) have >"
                    f"{UNCERTAINTY_WARN_PCT:.0f}% relative uncertainty "
                    f"and are poorly identified: {names}.",
                }
            )

    if validation is None:
        insights.append(
            {
                "level": "info",
                "text": "No held-out validation data provided — these "
                "metrics reflect fit quality on the training set "
                "only, not generalization. Set "
                "validation_data_file in the identification config "
                "to enable it.",
            }
        )
    else:
        if validation.get("validation_source") == ("identification_data_fallback"):
            insights.append(
                {
                    "level": "warn",
                    "text": "No separate validation data provided — "
                    "validation metrics fall back to the "
                    "identification data itself and do NOT test "
                    "generalization to new trajectories.",
                }
            )
        unpredictable = validation.get("unpredictable_joints", [])
        if unpredictable:
            insights.append(
                {
                    "level": "warn",
                    "text": "Held-out effort of "
                    + ", ".join(unpredictable)
                    + " is predicted no better than by a constant (RMSE ≥ "
                    "std of the measured effort): do not trust the "
                    "parameters these joints drive.",
                }
            )
        corr = validation.get(
            "correlation_normalised", validation.get("correlation", float("nan"))
        )
        if not math.isfinite(corr):
            insights.append(
                {
                    "level": "warn",
                    "text": "Validation torque correlation could not be "
                    "computed (too few samples or a constant signal).",
                }
            )
        elif corr < LOW_CORRELATION_WARN:
            insights.append(
                {
                    "level": "warn",
                    "text": f"Validation torque correlation is only "
                    f"{corr:.3f} — the identified model may not "
                    "generalize well beyond the excitation "
                    "trajectory used for fitting.",
                }
            )

    pc = result.get("physical consistency")
    if isinstance(pc, dict) and pc.get("status") not in (
        None,
        "already_feasible",
        "feasible",
    ):
        insights.append(
            {
                "level": (
                    "warn" if pc.get("status") in ("error", "unavailable") else "info"
                ),
                "text": f"Physical-consistency projection status: "
                f"{pc.get('status')}.",
            }
        )

    recon = result.get("reconstruction")
    if isinstance(recon, dict) and recon.get("status") not in (
        None,
        "success",
    ):
        insights.append(
            {
                "level": "warn",
                "text": f"Full-parameter reconstruction status: "
                f"{recon.get('status')}.",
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


def _summary_section(result: Dict[str, Any], correlation: float) -> str:
    cond_num = result.get("condition number", float("nan"))
    cond_label = _condition_label(cond_num)
    rmse_norm = result.get("rmse norm (N/m)", float("nan"))
    cond_str = (
        f"{cond_num:.1f} ({_esc(cond_label)})"
        if not math.isnan(cond_num)
        else _esc(cond_label)
    )
    n_base = len(result.get("base parameters names", []))
    selected = result.get("selected")
    selected_stat = ""
    rmse_label = "RMSE"
    if isinstance(selected, dict):
        rmse_label = "RMSE (base fit)"
        selected_stat = f"""
      <div class="stat">
        <div class="stat-label">Reported estimate</div>
        <div class="stat-value">{_esc(_selected_label(selected))}</div>
      </div>"""
        if selected.get("effort_rmse_fit") is not None:
            selected_stat += f"""
      <div class="stat">
        <div class="stat-label">RMSE (selected estimate)</div>
        <div class="stat-value">{selected["effort_rmse_fit"]:.4f}</div>
      </div>"""
    return f"""
    <div class="stat-row">
      <div class="stat">
        <div class="stat-label">Base parameters</div>
        <div class="stat-value">{n_base}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Samples</div>
        <div class="stat-value">{result.get("num samples", 0)}</div>
      </div>
      <div class="stat">
        <div class="stat-label">{rmse_label}</div>
        <div class="stat-value">{rmse_norm:.4f}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Correlation</div>
        <div class="stat-value">{correlation:.4f}</div>
      </div>
      <div class="stat">
        <div class="stat-label">Condition number</div>
        <div class="stat-value">{cond_str}</div>
      </div>{selected_stat}
    </div>
    """


def _selected_label(selected: Dict[str, Any]) -> str:
    """``physical_fit`` / ``none (requested physical_fit: rejected)``."""
    from figaroh.identification.selection import stage_label

    return stage_label(selected)


def _selected_per_joint_table(selected: Optional[Dict[str, Any]]) -> str:
    """Per-joint RMSE of the selected estimate (empty for the default fit)."""
    per_joint = (selected or {}).get("effort_rmse_fit_per_joint")
    if not per_joint:
        return ""
    rows = "".join(
        f'<tr><td>{_esc(name)}</td><td class="num">{value:.4f}</td></tr>'
        for name, value in per_joint.items()
    )
    return f"""
    <h3>Selected estimate ({_esc(_selected_label(selected))}): RMSE per joint</h3>
    <table class="data">
      <thead><tr><th>Joint</th><th>RMSE</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    """


def _per_joint_section(
    per_joint: Optional[Dict[str, Any]], selected: Optional[Dict[str, Any]] = None
) -> str:
    base = _base_per_joint_table(per_joint)
    if not isinstance(selected, dict):
        return base
    return "<h3>Base fit residuals</h3>" + base + _selected_per_joint_table(selected)


def _base_per_joint_table(per_joint: Optional[Dict[str, Any]]) -> str:
    if not per_joint or not per_joint.get("joint_names"):
        return '<p class="muted">Per-joint residuals unavailable.</p>'

    names = per_joint["joint_names"]
    rows = []
    for i, name in enumerate(names):

        def _at(key):
            arr = per_joint.get(key, [])
            return arr[i] if i < len(arr) else float("nan")

        rows.append(
            "<tr>"
            f"<td>{_esc(name)}</td>"
            f"<td class=\"num\">{_at('mean'):.4f}</td>"
            f"<td class=\"num\">{_at('std'):.4f}</td>"
            f"<td class=\"num\">{_at('rmse'):.4f}</td>"
            f"<td class=\"num\">{_at('max_abs'):.4f}</td>"
            "</tr>"
        )

    return f"""
    <table class="data">
      <thead>
        <tr><th>Joint</th><th>Mean</th><th>Std</th><th>RMSE</th>
            <th>Max</th></tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
    """


def _validation_section(validation: Optional[Dict[str, Any]]) -> str:
    if validation is None:
        return (
            '<p class="muted">No separate validation data provided. '
            "Set validation_data_file in the identification config to "
            "a held-out trajectory (a genuinely different dataset, not "
            "a split of the training data) to test generalization.</p>"
        )

    warning_html = ""
    if validation.get("validation_source") == "identification_data_fallback":
        warning_html = (
            '<p class="warning">⚠ No separate validation data was '
            "provided — falling back to identification data. These "
            "metrics are <strong>not</strong> an independent "
            "generalization test.</p>"
        )

    improvement = validation.get("improvement_pct", 0.0)
    arrow = "↓" if improvement > 0 else "↑"
    rows = (
        "<tr>"
        "<td>Torque RMSE</td>"
        f"<td class=\"num\">{validation['rmse_nominal']:.4f}</td>"
        f"<td class=\"num\">{validation['rmse_identified']:.4f}</td>"
        f'<td class="num">{improvement:.1f}% {arrow}</td>'
        "</tr>"
        "<tr>"
        "<td>Torque max |error|</td>"
        f"<td class=\"num\">{validation['max_nominal']:.4f}</td>"
        f"<td class=\"num\">{validation['max_identified']:.4f}</td>"
        '<td class="num">—</td>'
        "</tr>"
    )

    n_val = validation.get("n_val_samples", 0)
    val_corr = validation.get(
        "correlation_normalised", validation.get("correlation", float("nan"))
    )
    joint_rows = ""
    for name, m in validation.get("per_joint", {}).items():
        css = "" if m["predictive"] else ' class="tier-poor"'
        verdict = (
            "yes"
            if m["predictive"]
            else "<strong>no</strong> — not better than a constant"
        )
        joint_rows += (
            f"<tr{css}><td>{_esc(name)}</td><td>{_esc(m['unit'])}</td>"
            f'<td class="num">{m["rmse_identified"]:.4g}</td>'
            f'<td class="num">{m["rmse_nominal"]:.4g}</td>'
            f'<td class="num">{m["std_measured"]:.4g}</td>'
            f'<td class="num">{m["r2"]:.3f}</td>'
            f"<td>{verdict}</td></tr>"
        )
    per_joint_table = (
        '<p class="muted">Per joint, in its own unit. A joint is predictive '
        "when its RMSE is below the std of its measured effort.</p>"
        '<table class="data"><thead><tr><th>Joint</th><th>Unit</th>'
        "<th>RMSE identified</th><th>RMSE nominal</th><th>Std measured</th>"
        "<th>R²</th><th>Predictive</th></tr></thead><tbody>"
        + joint_rows
        + "</tbody></table>"
        if joint_rows
        else ""
    )
    set_label = (
        "identification set (fallback)"
        if validation.get("validation_source") == "identification_data_fallback"
        else "held-out set"
    )
    return f"""
    {warning_html}
    <p class="muted">{set_label}, n={n_val}
      &middot; correlation (per-joint normalised) {val_corr:.4f}
      &middot; pooled values mix joints and units</p>
    <table class="data">
      <thead>
        <tr><th>Metric</th><th>Nominal</th><th>Identified</th>
            <th>Improvement</th></tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
    {per_joint_table}
    """


def _consistency_section(result: Dict[str, Any]) -> str:
    pc = result.get("physical consistency")
    recon = result.get("reconstruction")
    selected = result.get("selected")
    plaus = (result.get("physical_fit") or {}).get("mass_plausibility")
    if pc is None and recon is None and not isinstance(selected, dict) and not plaus:
        return (
            '<p class="muted">Physical-consistency projection and '
            "full-parameter reconstruction were not enabled for this "
            "run.</p>"
        )

    parts = []
    if pc is not None:
        pc_status = _esc(pc.get("status", "unknown"))
        parts.append(
            '<div class="stat">'
            '<div class="stat-label">Physical consistency</div>'
            f'<div class="stat-value">{pc_status}</div>'
            "</div>"
        )
    if recon is not None:
        recon_status = _esc(recon.get("status", "unknown"))
        parts.append(
            '<div class="stat">'
            '<div class="stat-label">Reconstruction</div>'
            f'<div class="stat-value">{recon_status}</div>'
            "</div>"
        )
    html = f'<div class="stat-row">{"".join(parts)}</div>'
    if pc is not None:
        html += (
            '<p class="muted">The physical-consistency block projects the '
            "reconstructed fit; it is reported only and cannot be selected "
            "as the estimate.</p>"
        )
    if isinstance(selected, dict):
        html += _selected_block(selected)
    if plaus:
        html += _mass_plausibility_block(plaus)
    return html


def _mass_plausibility_block(plaus: Dict[str, Any]) -> str:
    """Physical-fit masses against the nominal ones, per link (#237)."""

    def _num(x, fmt):
        return "n/a" if x is None else format(x, fmt)

    bad = set(plaus.get("implausible_links", []))
    rows = "".join(
        "<tr>"
        f"<td>{_esc(link)}</td>"
        f'<td class="num">{_num(v["mass"], ".4g")}</td>'
        f'<td class="num">{_num(v["nominal_mass"], ".4g")}</td>'
        f'<td class="num">{_num(v["ratio"], ".3g")}</td>'
        f"<td>{_esc(v['bound'] + ' bound' if v['bound'] else '')}"
        f"{' implausible' if link in bad else ''}</td>"
        "</tr>"
        for link, v in plaus.get("per_link", {}).items()
    )
    lo, hi = plaus["window"]
    source = (
        "configured mass_ratio_bounds"
        if plaus.get("window_source") == "mass_ratio_bounds"
        else "default window; set physical_fit.mass_ratio_bounds to constrain"
    )
    return (
        f'<h3>Mass plausibility</h3><p class="muted">Physical-fit mass over '
        f"nominal mass; window {lo:g}&ndash;{hi:g} ({_esc(source)}). Reported "
        "only: it does not change acceptance.</p>"
        '<table class="data"><thead><tr><th>Link</th><th>Mass</th>'
        "<th>Nominal</th><th>Ratio</th><th>Note</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _selected_block(selected: Dict[str, Any]) -> str:
    """Selected stage, the reason and the per-link feasibility table."""
    rows = "".join(
        "<tr>"
        f"<td>{_esc(link)}</td>"
        f'<td class="num">{v["mass"]:.4g}</td>'
        f'<td class="num">{v["min_eig"]:.3g}</td>'
        f"<td>{'feasible' if v['ok'] else 'infeasible'}</td>"
        "</tr>"
        for link, v in selected.get("feasibility", {}).items()
    )
    table = (
        '<table class="data"><thead><tr><th>Link</th><th>Mass</th>'
        "<th>Min pseudo-inertia eigenvalue</th><th>Status</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        if rows
        else ""
    )
    return (
        f"<p>Reported estimate: <b>{_esc(_selected_label(selected))}</b>"
        f" &middot; {_esc(str(selected.get('reason', '')))}</p>{table}"
    )


def generate_identification_report(
    identifier, output_path: Optional[str] = None, title: Optional[str] = None
) -> str:
    """Render a self-contained HTML diagnostic report for an
    identification run.

    Reuses the metrics already computed by
    ``BaseIdentification.print_quality_report()`` — no new computation
    is performed here, only presentation.

    Args:
        identifier: A ``BaseIdentification`` instance after ``solve()``
            has been called (i.e. ``result`` is populated).
        output_path: If given, the HTML is also written to this path.
        title: Optional report title. Defaults to the robot's class name.

    Returns:
        The rendered HTML document as a string.

    Raises:
        AttributeError: If ``identifier`` has not been solved yet.
    """
    result = getattr(identifier, "result", None)
    if result is None:
        raise AttributeError("No identification results available. Run solve() first.")

    base_names = result.get("base parameters names", [])
    std_relative_raw = getattr(identifier, "std_relative", None)
    std_relative: List[float] = (
        list(std_relative_raw) if std_relative_raw is not None else []
    )
    phi_base = getattr(identifier, "phi_base", None)
    correlation = getattr(identifier, "correlation", float("nan"))
    validation = result.get("validation_metrics")

    std_dev_abs: List[float] = []
    if std_relative is not None and phi_base is not None:
        for i in range(len(std_relative)):
            sp = std_relative[i]
            val = phi_base[i] if i < len(phi_base) else float("nan")
            std_dev_abs.append(
                abs(sp / 100.0 * val) if not math.isnan(sp) else float("nan")
            )

    per_joint = None
    if hasattr(identifier, "_compute_per_joint_stats"):
        per_joint = identifier._compute_per_joint_stats()

    insights = _build_insights(result, std_relative, base_names, validation)

    provenance = getattr(identifier, "_run_provenance", None)
    report_title = title or (
        f"{_run_title(provenance, type(identifier).__name__)} "
        "— Identification Quality Report"
    )
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    from figaroh.tools.provenance import collect_splits
    from figaroh.tools.stages import stages_as_dicts

    stage_records = stages_as_dicts(identifier)
    splits = collect_splits(identifier)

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
    <div class="card">{_summary_section(result, correlation)}</div>
  </section>

  <section>
    <h2>Stages and data</h2>
    <div class="card">{_stages_section(stage_records, splits)}</div>
  </section>

  <section>
    <h2>Insights</h2>
    {_insights_section(insights)}
  </section>

  <section>
    <h2>Per-joint torque residuals</h2>
    <div class="card">{_per_joint_section(per_joint, result.get("selected"))}</div>
  </section>

  <section>
    <h2>Validation</h2>
    <div class="card">{_validation_section(validation)}</div>
  </section>

  <section>
    <h2>Before / after</h2>
    <div class="card">{_series_panel_section(
        validation, "identification", "series-panel"
    )}</div>
  </section>

  <section>
    <h2>Base-parameter uncertainty</h2>
    <div class="card">{_param_uncertainty_section(
        base_names,
        std_dev_abs,
        std_relative or [],
        list(phi_base) if phi_base is not None else None,
    )}</div>
  </section>

  <section>
    <h2>Physical consistency / reconstruction</h2>
    <div class="card">{_consistency_section(result)}</div>
  </section>

  <footer>Generated by figaroh.tools.identification_report</footer>
</div>
</body>
</html>
"""

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(doc)

    return doc
