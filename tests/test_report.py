"""Tests for self-contained zero-CDN interactive HTML report generation."""

from __future__ import annotations

from errcluster.analyzer import analyze_records, render_markdown_summary
from errcluster.compare import compare_records
from errcluster.demo import (
    generate_classifier_rows,
    generate_comparison_pair,
    generate_llm_eval_records,
)
from errcluster.loader import normalize_record
from errcluster.report import render_comparison_html, render_html_report


def _no_external_cdn(html_text: str) -> None:
    lowered = html_text.lower()
    assert "https://cdn" not in lowered
    assert "http://cdn" not in lowered
    assert "fonts.googleapis.com" not in lowered
    assert "unpkg.com" not in lowered
    assert "jsdelivr.net" not in lowered
    assert "<script src=" not in lowered
    assert "<link rel=\"stylesheet\"" not in lowered


def test_html_report_is_self_contained_and_interactive() -> None:
    records = [normalize_record(r) for r in generate_llm_eval_records()]
    report = analyze_records(records, source="llm_eval_failures.jsonl", backend="pure")
    html_out = render_html_report(report)

    _no_external_cdn(html_out)
    assert 'id="cluster-svg"' in html_out
    assert 'id="sil-svg"' in html_out
    assert 'id="severity-bars"' in html_out
    assert 'id="search-input"' in html_out
    assert 'id="filter-cluster"' in html_out
    assert 'id="filter-mode"' in html_out
    assert 'id="btn-theme"' in html_out
    assert 'id="btn-markdown"' in html_out
    assert "wordDiffHtml" in html_out

    md = render_markdown_summary(report)
    assert "Failure Clusters" in md
    assert "Failure Modes" in md


def test_html_report_includes_confusion_matrix_for_classifier() -> None:
    rows = [normalize_record(r) for r in generate_classifier_rows()]
    report = analyze_records(rows, source="classifier_eval.csv", backend="pure")
    assert report.confusion is not None
    html_out = render_html_report(report)
    _no_external_cdn(html_out)
    assert "Classification Confusion Matrix" in html_out
    assert "Macro F1" in html_out


def test_comparison_html_is_self_contained() -> None:
    base_raw, cand_raw = generate_comparison_pair()
    base = [normalize_record(r) for r in base_raw]
    cand = [normalize_record(r) for r in cand_raw]
    comp = compare_records(base, cand, backend="pure")
    html_out = render_comparison_html(comp)
    _no_external_cdn(html_out)
    assert "Cluster-Level Diff" in html_out
    assert "Failure Mode Shift" in html_out
    assert "Fixed Cases" in html_out
    assert "Regressed Cases" in html_out


def test_all_passing_report_renders_cleanly() -> None:
    records = [
        normalize_record({"id": "1", "prompt": "hi", "prediction": "hello", "expected": "hello", "passed": True}),
        normalize_record({"id": "2", "prompt": "bye", "prediction": "goodbye", "expected": "goodbye", "passed": True}),
    ]
    report = analyze_records(records, backend="pure")
    assert report.failure_count == 0
    assert report.selected_k == 0
    html_out = render_html_report(report)
    _no_external_cdn(html_out)
    assert "0.0%" in html_out
