"""Tests for confusion matrix metrics, latency stats, and run-to-run comparison."""

from __future__ import annotations

import pytest

from errcluster.compare import compare_records, render_comparison_markdown
from errcluster.metrics import compute_confusion_matrix, compute_latency_stats, percentile
from errcluster.models import EvalRecord


def test_percentile_and_latency_stats() -> None:
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
    records = [
        EvalRecord("1", "p", "a", "a", passed=True, latency_ms=100),
        EvalRecord("2", "p", "a", "a", passed=True, latency_ms=200),
        EvalRecord("3", "p", "a", "a", passed=True, latency_ms=300),
        EvalRecord("4", "p", "a", "a", passed=True, latency_ms=400),
    ]
    stats = compute_latency_stats(records)
    assert stats["count"] == 4.0
    assert stats["mean_ms"] == pytest.approx(250.0)
    assert stats["p50_ms"] == pytest.approx(250.0)
    assert stats["p95_ms"] == pytest.approx(385.0)


def test_confusion_matrix_computation() -> None:
    records = [
        EvalRecord("1", "dup charge", "billing", "billing", passed=True),
        EvalRecord("2", "vat invoice", "billing", "billing", passed=True),
        EvalRecord("3", "double billed", "refund", "billing", passed=False),
        EvalRecord("4", "money back", "refund", "refund", passed=True),
        EvalRecord("5", "cancel charge", "billing", "refund", passed=False),
        EvalRecord("6", "api timeout", "technical", "technical", passed=True),
    ]
    cm = compute_confusion_matrix(records)
    assert cm is not None
    assert cm.labels == ["billing", "refund", "technical"]
    assert cm.accuracy == pytest.approx(4 / 6)
    assert cm.micro_f1 == pytest.approx(4 / 6)
    assert 0.0 <= cm.macro_f1 <= 1.0
    assert len(cm.top_confusions) == 2


def test_compare_identifies_fixed_and_regressed_clusters() -> None:
    baseline = [
        EvalRecord("j1", "Return JSON for user", "```json\n{\"a\":1}\n```", "{\"a\":1}", score=0.0, passed=False),
        EvalRecord("j2", "Return JSON for order", "```json\n{\"b\":2}\n```", "{\"b\":2}", score=0.0, passed=False),
        EvalRecord("r1", "Parental leave?", "Not mentioned in the context.", "16 weeks", score=0.0, passed=False),
        EvalRecord("ok1", "Compute 10+5", "15", "15", score=1.0, passed=True),
        EvalRecord("ok2", "Compute 20+5", "25", "25", score=1.0, passed=True),
    ]
    candidate = [
        EvalRecord("j1", "Return JSON for user", "{\"a\":1}", "{\"a\":1}", score=1.0, passed=True),
        EvalRecord("j2", "Return JSON for order", "{\"b\":2}", "{\"b\":2}", score=1.0, passed=True),
        EvalRecord("r1", "Parental leave?", "Not mentioned in the context.", "16 weeks", score=0.0, passed=False),
        EvalRecord("ok1", "Compute 10+5", "16", "15", score=0.0, passed=False),
        EvalRecord("ok2", "Compute 20+5", "25", "25", score=1.0, passed=True),
    ]
    comp = compare_records(baseline, candidate, backend="pure")
    assert comp.fixed_ids == ["j1", "j2"]
    assert comp.regressed_ids == ["ok1"]
    assert comp.persistent_failure_ids == ["r1"]
    assert comp.pass_rate_delta == pytest.approx(0.2)
    assert any(cd.status in {"fixed", "improved"} for cd in comp.cluster_diffs)
    assert any(cd.status in {"new", "regressed"} for cd in comp.cluster_diffs)

    md = render_comparison_markdown(comp)
    assert "## errcluster Run Comparison" in md
    assert "Fixed cases:** 2" in md
    assert "Regressed cases:** 1" in md
