"""Self-contained interactive HTML report generators (zero external CDN dependencies)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from errcluster.analyzer import render_markdown_summary
from errcluster.compare import render_comparison_markdown
from errcluster.models import AnalysisReport, ComparisonReport
from errcluster.taxonomy import MODE_LABELS

_PALETTE = [
    "#2563eb",
    "#e11d48",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#dc2626",
    "#4f46e5",
    "#65a30d",
    "#db2777",
]

_BASE_CSS = """
:root {
  --bg: #0f1117;
  --surface: #171a23;
  --surface-2: #1f2430;
  --border: #2a3142;
  --text: #e6ebf5;
  --muted: #9aa4b8;
  --accent: #3b82f6;
  --accent-soft: rgba(59, 130, 246, 0.16);
  --good: #10b981;
  --warn: #f59e0b;
  --bad: #ef4444;
  --critical: #f43f5e;
  --diff-del-bg: rgba(239, 68, 68, 0.18);
  --diff-add-bg: rgba(16, 185, 129, 0.18);
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
[data-theme="light"] {
  --bg: #f4f6fa;
  --surface: #ffffff;
  --surface-2: #f0f3f8;
  --border: #d8e0ec;
  --text: #151b26;
  --muted: #5a6578;
  --accent: #2563eb;
  --accent-soft: rgba(37, 99, 235, 0.1);
  --diff-del-bg: rgba(220, 38, 38, 0.13);
  --diff-add-bg: rgba(5, 150, 105, 0.13);
  --shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
.container { max-width: 1320px; margin: 0 auto; padding: 24px 20px 64px; }
header {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 16px; margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
}
.brand { display: flex; flex-direction: column; gap: 4px; }
.brand h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
.brand-badge {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
  background: var(--accent-soft); color: var(--accent); padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--accent);
}
.subtitle { color: var(--muted); font-size: 0.9rem; margin: 0; }
.header-actions { display: flex; flex-wrap: wrap; gap: 8px; }
button, .btn {
  font: inherit; font-size: 0.85rem; padding: 7px 13px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--surface); color: var(--text);
  cursor: pointer; transition: border-color 0.15s, background 0.15s;
}
button:hover { border-color: var(--accent); background: var(--surface-2); }
button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
button.primary:hover { filter: brightness(1.08); }
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 14px; margin-bottom: 22px;
}
.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px; box-shadow: var(--shadow);
}
.kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.kpi-value { font-size: 1.75rem; font-weight: 700; margin-top: 4px; letter-spacing: -0.02em; }
.kpi-sub { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
.grid-2 { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; margin-bottom: 18px; }
.grid-equal { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }
@media (max-width: 960px) { .grid-2, .grid-equal { grid-template-columns: 1fr; } }
.card h2 { margin: 0 0 12px; font-size: 1.02rem; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.muted { color: var(--muted); font-size: 0.85rem; }
svg.plot { width: 100%; height: auto; display: block; background: var(--surface-2); border-radius: 8px; border: 1px solid var(--border); }
.plot-point { cursor: pointer; transition: r 0.15s, opacity 0.15s; }
.plot-point:hover { opacity: 1 !important; }
.tooltip {
  position: fixed; pointer-events: none; z-index: 50; max-width: 320px;
  background: var(--surface); border: 1px solid var(--accent); border-radius: 8px;
  padding: 8px 11px; font-size: 0.8rem; box-shadow: var(--shadow); display: none;
}
.bar-row { display: grid; grid-template-columns: 135px 1fr 56px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 0.85rem; }
.bar-track { height: 10px; background: var(--surface-2); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-num { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.cluster-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
  font-size: 0.78rem; background: var(--surface-2); border: 1px solid var(--border); cursor: pointer;
}
.chip.active { border-color: var(--accent); background: var(--accent-soft); color: var(--accent); font-weight: 600; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.controls {
  display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px;
}
input[type="search"], select {
  font: inherit; font-size: 0.85rem; padding: 7px 11px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
}
input[type="search"] { flex: 1 1 240px; }
.cluster-card {
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
  padding: 13px 15px; margin-bottom: 10px;
}
.cluster-card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
.badge {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem;
  font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
}
.sev-critical { background: rgba(244, 63, 94, 0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.4); }
.sev-high { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.sev-medium { background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid rgba(59,130,246,0.4); }
.sev-low { background: rgba(148, 163, 184, 0.18); color: #94a3b8; border: 1px solid rgba(148,163,184,0.4); }
.status-fixed { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
.status-improved { background: rgba(6, 182, 212, 0.18); color: #22d3ee; border: 1px solid rgba(6,182,212,0.45); }
.status-persistent { background: rgba(148, 163, 184, 0.18); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.45); }
.status-regressed { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.5); }
.status-new { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239,68,68,0.5); }
[data-theme="light"] .sev-critical { color: #be123c; }
[data-theme="light"] .sev-high { color: #b45309; }
[data-theme="light"] .sev-medium { color: #1d4ed8; }
[data-theme="light"] .status-fixed { color: #047857; }
[data-theme="light"] .status-improved { color: #0e7490; }
[data-theme="light"] .status-regressed { color: #b45309; }
[data-theme="light"] .status-new { color: #b91c1c; }
.hint-box {
  margin-top: 8px; padding: 8px 11px; border-left: 3px solid var(--accent);
  background: var(--accent-soft); border-radius: 6px; font-size: 0.84rem;
}
details.failure-item {
  border: 1px solid var(--border); border-radius: 10px; background: var(--surface-2);
  margin-bottom: 10px; overflow: hidden;
}
details.failure-item summary {
  cursor: pointer; list-style: none; padding: 11px 14px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
}
details.failure-item summary::-webkit-details-marker { display: none; }
details.failure-item[open] summary { border-bottom: 1px solid var(--border); background: var(--surface); }
.failure-body { padding: 13px 15px; display: grid; gap: 10px; }
.field-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 3px; }
pre.codebox {
  margin: 0; padding: 10px 12px; border-radius: 8px; background: var(--bg);
  border: 1px solid var(--border); overflow-x: auto; white-space: pre-wrap; word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem;
}
.diff-del { background: var(--diff-del-bg); border-radius: 3px; padding: 0 2px; }
.diff-add { background: var(--diff-add-bg); border-radius: 3px; padding: 0 2px; }
.two-col-pre { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
@media (max-width: 780px) { .two-col-pre { grid-template-columns: 1fr; } }
table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
.cm-table td, .cm-table th { text-align: center; padding: 7px; font-variant-numeric: tabular-nums; }
.toast {
  position: fixed; bottom: 20px; right: 20px; background: var(--accent); color: #fff;
  padding: 10px 16px; border-radius: 8px; font-size: 0.86rem; box-shadow: var(--shadow);
  opacity: 0; transform: translateY(8px); transition: opacity 0.2s, transform 0.2s; z-index: 90;
}
.toast.show { opacity: 1; transform: translateY(0); }
.modal-backdrop {
  position: fixed; inset: 0; background: rgba(0, 0, 0, 0.55); display: none;
  align-items: center; justify-content: center; z-index: 100; padding: 20px;
}
.modal-backdrop.open { display: flex; }
.modal {
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  max-width: 760px; width: 100%; padding: 18px; box-shadow: var(--shadow);
}
.modal textarea {
  width: 100%; min-height: 280px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.82rem; background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px;
}
footer { margin-top: 32px; color: var(--muted); font-size: 0.8rem; text-align: center; }
"""


def _safe_json_for_script(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def _render_confusion_html(report: AnalysisReport) -> str:
    cm = report.confusion
    if not cm:
        return ""
    max_val = max((v for row in cm.matrix for v in row), default=1) or 1
    header_cells = "".join(f"<th>{html.escape(lab)}</th>" for lab in cm.labels)
    rows_html: list[str] = []
    for i, true_lab in enumerate(cm.labels):
        cells: list[str] = [f"<th>{html.escape(true_lab)}</th>"]
        for j, val in enumerate(cm.matrix[i]):
            alpha = 0.08 + 0.72 * (val / max_val) if val > 0 else 0.02
            bg = f"rgba(16, 185, 129, {alpha:.2f})" if i == j else f"rgba(239, 68, 68, {alpha:.2f})"
            if val == 0:
                bg = "transparent"
            cells.append(f'<td style="background:{bg}">{val}</td>')
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    top_rows = "".join(
        f"<tr><td>{html.escape(c['expected'])}</td><td>{html.escape(c['predicted'])}</td><td>{c['count']}</td></tr>"
        for c in cm.top_confusions[:6]
    ) or '<tr><td colspan="3" class="muted">No misclassifications</td></tr>'

    return f"""
    <section class="card" style="margin-bottom:18px">
      <h2>Classification Confusion Matrix <span class="muted">Accuracy {cm.accuracy * 100:.1f}% · Macro F1 {cm.macro_f1:.3f} · Micro F1 {cm.micro_f1:.3f}</span></h2>
      <div class="grid-equal" style="margin-bottom:0">
        <div style="overflow-x:auto">
          <table class="cm-table">
            <thead><tr><th>Expected \\ Pred</th>{header_cells}</tr></thead>
            <tbody>{''.join(rows_html)}</tbody>
          </table>
        </div>
        <div>
          <table>
            <thead><tr><th>Expected</th><th>Predicted</th><th>Count</th></tr></thead>
            <tbody>{top_rows}</tbody>
          </table>
        </div>
      </div>
    </section>
    """


def render_html_report(report: AnalysisReport, title: str | None = None) -> str:
    """Render a zero-CDN interactive HTML report for a single AnalysisReport."""
    report_title = title or f"errcluster — {Path(report.source).name}"
    data_payload = report.to_dict()
    markdown_summary = render_markdown_summary(report)
    confusion_section = _render_confusion_html(report)

    avg_score_str = f"{report.avg_score:.3f}" if report.avg_score is not None else "—"
    lat_str = (
        f"{report.latency_stats['p50_ms']:.0f} / {report.latency_stats['p95_ms']:.0f} ms"
        if report.latency_stats
        else "—"
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(report_title)}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <h1>errcluster <span class="brand-badge">Zero-CDN Report</span></h1>
      <p class="subtitle">Source: <code>{html.escape(Path(report.source).name)}</code> · Backend: <code>{html.escape(report.backend)}</code> · Threshold: {report.threshold}</p>
    </div>
    <div class="header-actions">
      <button id="btn-markdown" class="primary">Copy Markdown Summary</button>
      <button id="btn-export-json">Download JSON</button>
      <button id="btn-theme">Light Mode</button>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="card"><div class="kpi-label">Total Evaluated</div><div class="kpi-value">{report.total_records}</div><div class="kpi-sub">{report.pass_count} passed · {report.failure_count} failed</div></div>
    <div class="card"><div class="kpi-label">Failure Rate</div><div class="kpi-value" style="color:{'var(--bad)' if report.failure_rate > 0.25 else 'var(--warn)' if report.failure_rate > 0.05 else 'var(--good)'}">{report.failure_rate * 100:.1f}%</div><div class="kpi-sub">Pass rate {report.pass_rate * 100:.1f}%</div></div>
    <div class="card"><div class="kpi-label">Auto-K Clusters</div><div class="kpi-value">{report.selected_k}</div><div class="kpi-sub">Silhouette score {report.silhouette_score:.3f}</div></div>
    <div class="card"><div class="kpi-label">Average Score</div><div class="kpi-value">{avg_score_str}</div><div class="kpi-sub">Latency p50/p95: {lat_str}</div></div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>Failure Cluster Map (2D Projection) <span class="muted">Click point or chip to filter</span></h2>
      <svg id="cluster-svg" class="plot" viewBox="0 0 640 340" role="img" aria-label="2D scatter plot of failure clusters"></svg>
      <div id="cluster-chips" class="cluster-chips"></div>
    </div>
    <div class="card">
      <h2>Severity &amp; Failure Mode Distribution</h2>
      <div id="severity-bars" style="margin-bottom:18px"></div>
      <div class="kpi-label" style="margin-bottom:8px">Failure Modes</div>
      <div id="mode-bars"></div>
      <div style="margin-top:16px">
        <div class="kpi-label" style="margin-bottom:6px">Auto-K Silhouette Selection</div>
        <svg id="sil-svg" class="plot" viewBox="0 0 380 110" role="img" aria-label="Silhouette score by K"></svg>
      </div>
    </div>
  </section>

  {confusion_section}

  <section class="card" style="margin-bottom:18px">
    <h2>Cluster Breakdown &amp; Remediation Hints <span class="muted" id="cluster-count-label"></span></h2>
    <div id="cluster-cards"></div>
  </section>

  <section class="card">
    <h2>Failure Explorer <span class="muted" id="failure-count-label"></span></h2>
    <div class="controls">
      <input type="search" id="search-input" placeholder="Search ID, prompt, prediction, expected, evidence...">
      <select id="filter-cluster"><option value="all">All clusters</option></select>
      <select id="filter-mode"><option value="all">All failure modes</option></select>
      <select id="filter-severity">
        <option value="all">All severities</option>
        <option value="critical">Critical</option>
        <option value="high">High</option>
        <option value="medium">Medium</option>
        <option value="low">Low</option>
      </select>
      <select id="filter-model"><option value="all">All models</option></select>
      <label class="muted" style="display:flex;align-items:center;gap:5px;cursor:pointer">
        <input type="checkbox" id="filter-rep"> Reps only
      </label>
      <button id="btn-reset">Reset</button>
    </div>
    <div id="failure-list"></div>
  </section>

  <footer>Generated by <strong>errcluster</strong> — Auto-Failure Clustering &amp; Error Analyst (self-contained, zero external network requests).</footer>
</div>

<div id="tooltip" class="toast" style="display:none"></div>
<div id="hover-tip" class="tooltip"></div>
<div id="md-modal" class="modal-backdrop">
  <div class="modal">
    <h2 style="margin-top:0">Markdown Summary <button id="md-close">Close</button></h2>
    <textarea id="md-text" readonly></textarea>
    <div style="margin-top:10px;display:flex;justify-content:flex-end;gap:8px">
      <button id="md-copy-inner" class="primary">Copy to Clipboard</button>
    </div>
  </div>
</div>

<script>
const REPORT = {_safe_json_for_script(data_payload)};
const MARKDOWN = {_safe_json_for_script(markdown_summary)};
const MODE_LABELS = {_safe_json_for_script(MODE_LABELS)};
const PALETTE = {_safe_json_for_script(_PALETTE)};
const SEV_COLORS = {{ critical: "#f43f5e", high: "#f59e0b", medium: "#3b82f6", low: "#94a3b8" }};

function esc(str) {{
  return String(str ?? "").replace(/[&<>"']/g, ch => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[ch]);
}}
function colorFor(cid) {{ return PALETTE[Math.abs(cid) % PALETTE.length]; }}
function toast(msg) {{
  const el = document.getElementById("tooltip");
  el.style.display = "block";
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => {{ el.classList.remove("show"); }}, 2200);
}}

// Word-level diff highlighting (prediction vs expected)
function wordDiffHtml(expected, prediction) {{
  if (!expected) return {{ expHtml: esc("(none)"), predHtml: esc(prediction || "(empty)") }};
  const eToks = String(expected).split(/(\\s+)/);
  const pToks = String(prediction).split(/(\\s+)/);
  const eSet = new Set(eToks.filter(t => t.trim()).map(t => t.toLowerCase()));
  const pSet = new Set(pToks.filter(t => t.trim()).map(t => t.toLowerCase()));
  const expHtml = eToks.map(t => {{
    if (!t.trim()) return esc(t);
    return pSet.has(t.toLowerCase()) ? esc(t) : `<span class="diff-add">${{esc(t)}}</span>`;
  }}).join("");
  const predHtml = pToks.map(t => {{
    if (!t.trim()) return esc(t);
    return eSet.has(t.toLowerCase()) ? esc(t) : `<span class="diff-del">${{esc(t)}}</span>`;
  }}).join("");
  return {{ expHtml, predHtml }};
}}

function renderBars(containerId, entries, colorFn) {{
  const root = document.getElementById(containerId);
  if (!entries.length) {{
    root.innerHTML = `<div class="muted">No failures recorded.</div>`;
    return;
  }}
  const maxVal = Math.max(...entries.map(e => e.value), 1);
  root.innerHTML = entries.map(e => `
    <div class="bar-row">
      <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${{esc(e.label)}}">${{esc(e.label)}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(e.value / maxVal * 100).toFixed(1)}}%;background:${{colorFn(e)}}"></div></div>
      <div class="bar-num">${{e.value}}</div>
    </div>`).join("");
}}

function renderScatter() {{
  const svg = document.getElementById("cluster-svg");
  const tip = document.getElementById("hover-tip");
  const W = 640, H = 340, P = 34;
  if (!REPORT.failures.length) {{
    svg.innerHTML = `<text x="320" y="170" text-anchor="middle" fill="currentColor" opacity="0.6">No failures to cluster (100% pass rate!)</text>`;
    return;
  }}
  const selectedCluster = document.getElementById("filter-cluster").value;
  const sx = x => P + ((x + 1.1) / 2.2) * (W - 2 * P);
  const sy = y => H - P - ((y + 1.1) / 2.2) * (H - 2 * P);

  let inner = `<line x1="${{P}}" y1="${{H/2}}" x2="${{W-P}}" y2="${{H/2}}" stroke="var(--border)" stroke-dasharray="4 4"/>` +
              `<line x1="${{W/2}}" y1="${{P}}" x2="${{W/2}}" y2="${{H-P}}" stroke="var(--border)" stroke-dasharray="4 4"/>`;

  REPORT.clusters.forEach(c => {{
    const cx = sx(c.centroid.x), cy = sy(c.centroid.y);
    const col = colorFor(c.cluster_id);
    const dim = selectedCluster !== "all" && String(c.cluster_id) !== selectedCluster ? 0.25 : 0.9;
    inner += `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="${{Math.min(44, 14 + c.size * 2.2).toFixed(1)}}" fill="${{col}}" fill-opacity="${{(dim * 0.14).toFixed(2)}}" stroke="${{col}}" stroke-opacity="${{(dim * 0.55).toFixed(2)}}" stroke-dasharray="3 3"/>`;
    inner += `<text x="${{cx.toFixed(1)}}" y="${{(cy - 12).toFixed(1)}}" text-anchor="middle" font-size="11" font-weight="600" fill="${{col}}" opacity="${{dim}}">C${{c.cluster_id}} (${{c.size}})</text>`;
  }});

  REPORT.failures.forEach((f, idx) => {{
    const x = sx(f.x), y = sy(f.y);
    const col = colorFor(f.cluster_id);
    const active = selectedCluster === "all" || String(f.cluster_id) === selectedCluster;
    const r = f.is_representative ? 6.5 : 4.5;
    inner += `<circle class="plot-point" data-idx="${{idx}}" cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{r}}" fill="${{col}}" opacity="${{active ? 0.92 : 0.18}}" stroke="${{f.is_representative ? '#fff' : 'none'}}" stroke-width="1.4"/>`;
  }});

  svg.innerHTML = inner;
  svg.querySelectorAll(".plot-point").forEach(pt => {{
    pt.addEventListener("mouseenter", ev => {{
      const f = REPORT.failures[Number(pt.dataset.idx)];
      tip.style.display = "block";
      tip.innerHTML = `<strong>${{esc(f.id)}}</strong> · C${{f.cluster_id}}<br>${{esc(MODE_LABELS[f.mode] || f.mode)}} (${{esc(f.severity)}})<br><span style="opacity:.8">${{esc(f.prompt.slice(0, 90))}}</span>`;
    }});
    pt.addEventListener("mousemove", ev => {{
      tip.style.left = (ev.clientX + 14) + "px";
      tip.style.top = (ev.clientY + 14) + "px";
    }});
    pt.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
    pt.addEventListener("click", () => {{
      const f = REPORT.failures[Number(pt.dataset.idx)];
      const sel = document.getElementById("filter-cluster");
      sel.value = sel.value === String(f.cluster_id) ? "all" : String(f.cluster_id);
      applyFilters();
    }});
  }});
}}

function renderSilhouetteChart() {{
  const svg = document.getElementById("sil-svg");
  const entries = Object.entries(REPORT.silhouette_by_k || {{}}).map(([k, v]) => [Number(k), Number(v)]).sort((a, b) => a[0] - b[0]);
  if (!entries.length) {{
    svg.innerHTML = `<text x="190" y="58" text-anchor="middle" fill="currentColor" opacity="0.6" font-size="11">Single or zero cluster</text>`;
    return;
  }}
  const W = 380, H = 110, P = 24;
  const maxV = Math.max(0.1, ...entries.map(e => e[1]));
  const minV = Math.min(0, ...entries.map(e => e[1]));
  const span = Math.max(0.05, maxV - minV);
  const bw = (W - 2 * P) / entries.length;
  svg.innerHTML = entries.map(([k, v], i) => {{
    const h = Math.max(4, ((v - minV) / span) * (H - 42));
    const x = P + i * bw + bw * 0.18;
    const y = H - 22 - h;
    const active = k === REPORT.selected_k;
    return `<rect x="${{x.toFixed(1)}}" y="${{y.toFixed(1)}}" width="${{(bw * 0.64).toFixed(1)}}" height="${{h.toFixed(1)}}" rx="3" fill="${{active ? 'var(--accent)' : 'var(--muted)'}}" opacity="${{active ? 0.95 : 0.45}}"/>` +
           `<text x="${{(x + bw * 0.32).toFixed(1)}}" y="${{(y - 3).toFixed(1)}}" text-anchor="middle" font-size="9" fill="currentColor">${{v.toFixed(2)}}</text>` +
           `<text x="${{(x + bw * 0.32).toFixed(1)}}" y="${{H - 7}}" text-anchor="middle" font-size="10" fill="var(--muted)">K=${{k}}</text>`;
  }}).join("");
}}

function renderClusterCards() {{
  document.getElementById("cluster-count-label").textContent = `${{REPORT.clusters.length}} cluster(s)`;
  const root = document.getElementById("cluster-cards");
  if (!REPORT.clusters.length) {{
    root.innerHTML = `<div class="muted">No failure clusters generated.</div>`;
    return;
  }}
  root.innerHTML = REPORT.clusters.map(c => `
    <div class="cluster-card">
      <div class="cluster-card-head">
        <div>
          <span class="dot" style="background:${{colorFor(c.cluster_id)}}"></span>
          <strong> C${{c.cluster_id}} · ${{esc(c.label)}}</strong>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <span class="badge sev-medium">${{c.size}} items (${{(c.share * 100).toFixed(1)}}%)</span>
          <button onclick="focusCluster(${{c.cluster_id}})">Filter Cluster</button>
        </div>
      </div>
      <div class="muted" style="margin-top:6px">
        Top terms: ${{c.top_terms.map(t => `<code>${{esc(t)}}</code>`).join(" ") || "—"}} ·
        Representatives: ${{c.representative_ids.map(id => `<code>${{esc(id)}}</code>`).join(", ") || "—"}}
      </div>
      <div class="hint-box"><strong>Recommended fix:</strong> ${{esc(c.fix_hint)}}</div>
    </div>`).join("");
}}

function focusCluster(cid) {{
  const sel = document.getElementById("filter-cluster");
  sel.value = String(cid);
  applyFilters();
  document.getElementById("search-input").scrollIntoView({{ behavior: "smooth", block: "center" }});
}}

function populateFilters() {{
  const cSel = document.getElementById("filter-cluster");
  REPORT.clusters.forEach(c => {{
    cSel.insertAdjacentHTML("beforeend", `<option value="${{c.cluster_id}}">C${{c.cluster_id}}: ${{esc(c.label)}} (${{c.size}})</option>`);
  }});
  const mSel = document.getElementById("filter-mode");
  Object.keys(REPORT.mode_counts).forEach(m => {{
    mSel.insertAdjacentHTML("beforeend", `<option value="${{esc(m)}}">${{esc(MODE_LABELS[m] || m)}} (${{REPORT.mode_counts[m]}})</option>`);
  }});
  const modSel = document.getElementById("filter-model");
  Object.keys(REPORT.model_breakdown).forEach(m => {{
    modSel.insertAdjacentHTML("beforeend", `<option value="${{esc(m)}}">${{esc(m)}}</option>`);
  }});
}}

function renderChips() {{
  const selected = document.getElementById("filter-cluster").value;
  const root = document.getElementById("cluster-chips");
  const allChip = `<span class="chip ${{selected === 'all' ? 'active' : ''}}" data-cid="all">All (${{REPORT.failure_count}})</span>`;
  const chips = REPORT.clusters.map(c =>
    `<span class="chip ${{selected === String(c.cluster_id) ? 'active' : ''}}" data-cid="${{c.cluster_id}}"><span class="dot" style="background:${{colorFor(c.cluster_id)}}"></span>C${{c.cluster_id}} (${{c.size}})</span>`
  ).join("");
  root.innerHTML = allChip + chips;
  root.querySelectorAll(".chip").forEach(el => {{
    el.addEventListener("click", () => {{
      document.getElementById("filter-cluster").value = el.dataset.cid;
      applyFilters();
    }});
  }});
}}

function applyFilters() {{
  const q = document.getElementById("search-input").value.trim().toLowerCase();
  const cid = document.getElementById("filter-cluster").value;
  const mode = document.getElementById("filter-mode").value;
  const sev = document.getElementById("filter-severity").value;
  const model = document.getElementById("filter-model").value;
  const repOnly = document.getElementById("filter-rep").checked;

  const items = REPORT.failures.filter(f => {{
    if (cid !== "all" && String(f.cluster_id) !== cid) return false;
    if (mode !== "all" && f.mode !== mode) return false;
    if (sev !== "all" && f.severity !== sev) return false;
    if (model !== "all" && f.model !== model) return false;
    if (repOnly && !f.is_representative) return false;
    if (q) {{
      const hay = `${{f.id}} ${{f.prompt}} ${{f.prediction}} ${{f.expected}} ${{f.cluster_label}} ${{(f.evidence || []).join(" ")}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  document.getElementById("failure-count-label").textContent = `Showing ${{items.length}} of ${{REPORT.failure_count}} failures`;
  const list = document.getElementById("failure-list");
  if (!items.length) {{
    list.innerHTML = `<div class="muted" style="padding:12px">No failures match the current filters.</div>`;
  }} else {{
    list.innerHTML = items.map(f => {{
      const diff = wordDiffHtml(f.expected, f.prediction);
      const ev = (f.evidence || []).map(e => `<code>${{esc(e)}}</code>`).join(" ") || "—";
      const scoreTxt = f.score !== null && f.score !== undefined ? `score ${{Number(f.score).toFixed(2)}}` : "";
      const latTxt = f.latency_ms !== null && f.latency_ms !== undefined ? `${{Math.round(f.latency_ms)}}ms` : "";
      return `<details class="failure-item">
        <summary>
          <span class="dot" style="background:${{colorFor(f.cluster_id)}}"></span>
          <strong>${{esc(f.id)}}</strong>
          <span class="badge sev-${{esc(f.severity)}}">${{esc(f.severity)}}</span>
          <span class="badge sev-medium">${{esc(MODE_LABELS[f.mode] || f.mode)}}</span>
          ${{f.is_representative ? '<span class="badge status-improved">REP</span>' : ''}}
          <span class="muted">${{esc(f.model)}} ${{scoreTxt}} ${{latTxt}}</span>
          <span class="muted" style="margin-left:auto;max-width:44%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${{esc(f.prompt)}}</span>
        </summary>
        <div class="failure-body">
          <div><div class="field-label">Prompt / Input</div><pre class="codebox">${{esc(f.prompt)}}</pre></div>
          <div class="two-col-pre">
            <div><div class="field-label">Prediction (highlighted tokens absent from expected)</div><pre class="codebox">${{diff.predHtml}}</pre></div>
            <div><div class="field-label">Expected (highlighted tokens missing from prediction)</div><pre class="codebox">${{diff.expHtml}}</pre></div>
          </div>
          <div class="muted">Cluster: <strong>C${{f.cluster_id}} (${{esc(f.cluster_label)}})</strong> · Confidence: ${{f.mode_confidence}} · Evidence: ${{ev}}</div>
          <div class="hint-box"><strong>Fix hint:</strong> ${{esc(f.fix_hint)}}</div>
        </div>
      </details>`;
    }}).join("");
  }}
  renderChips();
  renderScatter();
}}

// Init
populateFilters();
renderBars("severity-bars", ["critical","high","medium","low"].filter(s => REPORT.severity_counts[s]).map(s => ({{ label: s.toUpperCase(), value: REPORT.severity_counts[s], key: s }})), e => SEV_COLORS[e.key]);
renderBars("mode-bars", Object.entries(REPORT.mode_counts).map(([k, v]) => ({{ label: MODE_LABELS[k] || k, value: v, key: k }})), () => "var(--accent)");
renderSilhouetteChart();
renderClusterCards();
applyFilters();

["search-input","filter-cluster","filter-mode","filter-severity","filter-model","filter-rep"].forEach(id => {{
  document.getElementById(id).addEventListener("input", applyFilters);
  document.getElementById(id).addEventListener("change", applyFilters);
}});
document.getElementById("btn-reset").addEventListener("click", () => {{
  document.getElementById("search-input").value = "";
  document.getElementById("filter-cluster").value = "all";
  document.getElementById("filter-mode").value = "all";
  document.getElementById("filter-severity").value = "all";
  document.getElementById("filter-model").value = "all";
  document.getElementById("filter-rep").checked = false;
  applyFilters();
}});
document.getElementById("btn-theme").addEventListener("click", ev => {{
  const root = document.documentElement;
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  ev.target.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
}});
document.getElementById("btn-export-json").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify(REPORT, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "errcluster_report.json";
  a.click();
  URL.revokeObjectURL(a.href);
  toast("Downloaded errcluster_report.json");
}});
function copyMarkdown() {{
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(MARKDOWN).then(() => toast("Markdown summary copied!")).catch(() => openMdModal());
  }} else {{
    openMdModal();
  }}
}}
function openMdModal() {{
  document.getElementById("md-text").value = MARKDOWN;
  document.getElementById("md-modal").classList.add("open");
}}
document.getElementById("btn-markdown").addEventListener("click", openMdModal);
document.getElementById("md-close").addEventListener("click", () => document.getElementById("md-modal").classList.remove("open"));
document.getElementById("md-copy-inner").addEventListener("click", () => {{
  const ta = document.getElementById("md-text");
  ta.select();
  try {{ document.execCommand("copy"); toast("Markdown summary copied!"); }} catch {{ copyMarkdown(); }}
}});
</script>
</body>
</html>
"""


def render_comparison_html(comp: ComparisonReport, title: str | None = None) -> str:
    """Render a zero-CDN interactive HTML report comparing baseline vs candidate runs."""
    report_title = title or "errcluster — Run Comparison"
    payload = comp.to_dict()
    markdown = render_comparison_markdown(comp)
    pr_delta = comp.pass_rate_delta * 100
    pr_sign = "+" if pr_delta >= 0 else ""
    f_sign = "+" if comp.failure_delta >= 0 else ""

    mode_rows = ""
    for mode, stats in comp.mode_deltas.items():
        d = stats["delta"]
        cls = "status-fixed" if d < 0 else "status-new" if d > 0 else "status-persistent"
        ds = f"+{d}" if d > 0 else str(d)
        mode_rows += (
            f"<tr><td>{html.escape(MODE_LABELS.get(mode, mode))}</td>"
            f"<td>{stats['baseline']}</td><td>{stats['candidate']}</td>"
            f'<td><span class="badge {cls}">{ds}</span></td></tr>'
        )

    diff_cards = ""
    for cd in comp.cluster_diffs:
        ds = f"+{cd.delta_count}" if cd.delta_count > 0 else str(cd.delta_count)
        ids_note = []
        if cd.fixed_ids:
            ids_note.append(f"Fixed: {', '.join(cd.fixed_ids[:6])}")
        if cd.regressed_ids:
            ids_note.append(f"Regressed: {', '.join(cd.regressed_ids[:6])}")
        diff_cards += f"""
        <div class="cluster-card">
          <div class="cluster-card-head">
            <div><span class="badge status-{html.escape(cd.status)}">{html.escape(cd.status)}</span> <strong>{html.escape(cd.label)}</strong></div>
            <div class="muted">Baseline {cd.baseline_count} → Candidate {cd.candidate_count} (<strong>{ds}</strong>) · Sim {cd.similarity:.2f}</div>
          </div>
          <div class="muted" style="margin-top:6px">{html.escape(' | '.join(ids_note) or 'Cluster-level shift')}</div>
          <div class="hint-box"><strong>Guidance:</strong> {html.escape(cd.fix_hint)}</div>
        </div>"""

    # Build quick lookup for individual fixed/regressed case previews
    base_map = {r.record.id: r for r in comp.baseline_report.failures}
    cand_map = {r.record.id: r for r in comp.candidate_report.failures}
    fixed_preview = "".join(
        f"<tr><td><code>{html.escape(rid)}</code></td><td>{html.escape(base_map[rid].taxonomy.mode if rid in base_map else '—')}</td><td>{html.escape(base_map[rid].record.prompt[:90] if rid in base_map else '')}</td></tr>"
        for rid in comp.fixed_ids[:25]
    ) or '<tr><td colspan="3" class="muted">No fixed cases</td></tr>'
    reg_preview = "".join(
        f"<tr><td><code>{html.escape(rid)}</code></td><td>{html.escape(cand_map[rid].taxonomy.mode if rid in cand_map else '—')}</td><td>{html.escape(cand_map[rid].record.prompt[:90] if rid in cand_map else '')}</td></tr>"
        for rid in comp.regressed_ids[:25]
    ) or '<tr><td colspan="3" class="muted">No regressions!</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(report_title)}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <h1>errcluster Compare <span class="brand-badge">Run Diff</span></h1>
      <p class="subtitle">Baseline: <code>{html.escape(Path(comp.baseline_source).name)}</code> → Candidate: <code>{html.escape(Path(comp.candidate_source).name)}</code></p>
    </div>
    <div class="header-actions">
      <button id="btn-markdown" class="primary">Copy Markdown Diff</button>
      <button id="btn-export-json">Download JSON</button>
      <button id="btn-theme">Light Mode</button>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="card"><div class="kpi-label">Pass Rate Delta</div><div class="kpi-value" style="color:{'var(--good)' if comp.pass_rate_delta >= 0 else 'var(--bad)'}">{pr_sign}{pr_delta:.1f} pp</div><div class="kpi-sub">{comp.baseline_pass_rate * 100:.1f}% → {comp.candidate_pass_rate * 100:.1f}%</div></div>
    <div class="card"><div class="kpi-label">Failure Count Delta</div><div class="kpi-value" style="color:{'var(--good)' if comp.failure_delta <= 0 else 'var(--bad)'}">{f_sign}{comp.failure_delta}</div><div class="kpi-sub">{comp.baseline_failures} → {comp.candidate_failures}</div></div>
    <div class="card"><div class="kpi-label">Fixed Cases</div><div class="kpi-value" style="color:var(--good)">{len(comp.fixed_ids)}</div><div class="kpi-sub">Shared IDs: {comp.shared_ids}</div></div>
    <div class="card"><div class="kpi-label">Regressed Cases</div><div class="kpi-value" style="color:{'var(--bad)' if comp.regressed_ids else 'var(--good)'}">{len(comp.regressed_ids)}</div><div class="kpi-sub">Persistent: {len(comp.persistent_failure_ids)}</div></div>
  </section>

  <section class="card" style="margin-bottom:18px">
    <h2>Failure Mode Shift</h2>
    <table>
      <thead><tr><th>Failure Mode</th><th>Baseline</th><th>Candidate</th><th>Delta</th></tr></thead>
      <tbody>{mode_rows or '<tr><td colspan="4" class="muted">No failures in either run</td></tr>'}</tbody>
    </table>
  </section>

  <section class="card" style="margin-bottom:18px">
    <h2>Cluster-Level Diff (Fixed vs Regressed)</h2>
    {diff_cards or '<div class="muted">No failure clusters to compare.</div>'}
  </section>

  <section class="grid-equal">
    <div class="card">
      <h2>Fixed Cases ({len(comp.fixed_ids)})</h2>
      <table><thead><tr><th>ID</th><th>Previous Mode</th><th>Prompt</th></tr></thead><tbody>{fixed_preview}</tbody></table>
    </div>
    <div class="card">
      <h2>Regressed Cases ({len(comp.regressed_ids)})</h2>
      <table><thead><tr><th>ID</th><th>New Mode</th><th>Prompt</th></tr></thead><tbody>{reg_preview}</tbody></table>
    </div>
  </section>

  <footer>Generated by <strong>errcluster compare</strong> — zero external dependencies.</footer>
</div>

<div id="md-modal" class="modal-backdrop">
  <div class="modal">
    <h2 style="margin-top:0">Markdown Comparison <button id="md-close">Close</button></h2>
    <textarea id="md-text" readonly></textarea>
    <div style="margin-top:10px;display:flex;justify-content:flex-end">
      <button id="md-copy-inner" class="primary">Copy to Clipboard</button>
    </div>
  </div>
</div>

<script>
const COMP = {_safe_json_for_script(payload)};
const MARKDOWN = {_safe_json_for_script(markdown)};
document.getElementById("btn-theme").addEventListener("click", ev => {{
  const root = document.documentElement;
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  ev.target.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
}});
document.getElementById("btn-export-json").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify(COMP, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "errcluster_comparison.json";
  a.click();
  URL.revokeObjectURL(a.href);
}});
document.getElementById("btn-markdown").addEventListener("click", () => {{
  document.getElementById("md-text").value = MARKDOWN;
  document.getElementById("md-modal").classList.add("open");
}});
document.getElementById("md-close").addEventListener("click", () => document.getElementById("md-modal").classList.remove("open"));
document.getElementById("md-copy-inner").addEventListener("click", () => {{
  document.getElementById("md-text").select();
  try {{ document.execCommand("copy"); }} catch {{}}
}});
</script>
</body>
</html>
"""
