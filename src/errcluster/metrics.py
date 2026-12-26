"""Evaluation metrics, latency percentiles, and classification confusion matrix."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from errcluster.models import ConfusionSummary, EvalRecord


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile for a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def compute_latency_stats(records: list[EvalRecord]) -> dict[str, float]:
    """Compute latency summary statistics (count, mean, min, p50, p95, max)."""
    vals = [r.latency_ms for r in records if r.latency_ms is not None and r.latency_ms >= 0]
    if not vals:
        return {}
    return {
        "count": float(len(vals)),
        "mean_ms": sum(vals) / len(vals),
        "min_ms": min(vals),
        "p50_ms": percentile(vals, 50),
        "p95_ms": percentile(vals, 95),
        "max_ms": max(vals),
    }


def _is_classification_dataset(records: list[EvalRecord]) -> bool:
    """Heuristic check: records carry short discrete expected and predicted labels."""
    labeled = [r for r in records if r.expected.strip() and r.prediction.strip()]
    if len(labeled) < 3:
        return False
    # Most expected values must be short single-line discrete labels
    short_exp = [
        r
        for r in labeled
        if "\n" not in r.expected.strip()
        and "\n" not in r.prediction.strip()
        and len(r.expected.strip()) <= 40
        and len(r.prediction.strip()) <= 40
        and len(r.expected.strip().split()) <= 4
        and len(r.prediction.strip().split()) <= 4
    ]
    if len(short_exp) / len(labeled) < 0.85:
        return False

    # Avoid treating unique free-form answers/numbers as classes
    exp_labels = {r.expected.strip().lower() for r in short_exp}
    pred_labels = {r.prediction.strip().lower() for r in short_exp}
    union_labels = exp_labels | pred_labels
    if len(exp_labels) < 2 or len(union_labels) > 30:
        return False
    if len(exp_labels) > max(4, len(short_exp) * 0.6):
        return False
    return True


def compute_confusion_matrix(
    records: list[EvalRecord],
    force: bool = False,
) -> ConfusionSummary | None:
    """Compute a classification confusion matrix when discrete class labels are present."""
    if not force and not _is_classification_dataset(records):
        return None

    pairs = [
        (r.expected.strip(), r.prediction.strip())
        for r in records
        if r.expected.strip() and r.prediction.strip()
    ]
    if not pairs:
        return None

    labels = sorted({lab for pair in pairs for lab in pair})
    idx_map = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    matrix = [[0] * n for _ in range(n)]
    pair_counts: Counter[tuple[str, str]] = Counter()

    correct = 0
    for true_lab, pred_lab in pairs:
        matrix[idx_map[true_lab]][idx_map[pred_lab]] += 1
        if true_lab == pred_lab:
            correct += 1
        else:
            pair_counts[(true_lab, pred_lab)] += 1

    total = len(pairs)
    accuracy = correct / total if total else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for i, lab in enumerate(labels):
        tp = matrix[i][i]
        fn = sum(matrix[i]) - tp
        fp = sum(matrix[r][i] for r in range(n)) - tp
        support = sum(matrix[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lab] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    macro_p = sum(precisions) / len(precisions) if precisions else 0.0
    macro_r = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    micro_f1 = accuracy  # For single-label multiclass classification, micro-F1 == accuracy

    top_confusions: list[dict[str, Any]] = [
        {"expected": t, "predicted": p, "count": cnt}
        for (t, p), cnt in pair_counts.most_common(10)
    ]

    return ConfusionSummary(
        labels=labels,
        matrix=matrix,
        accuracy=accuracy,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        per_class=per_class,
        top_confusions=top_confusions,
    )


def compute_model_breakdown(
    records: list[EvalRecord],
    threshold: float = 0.5,
) -> dict[str, dict[str, float | int]]:
    """Aggregate pass/fail counts, average score, and latency per model name."""
    grouped: dict[str, list[EvalRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.model or "default", []).append(rec)

    breakdown: dict[str, dict[str, float | int]] = {}
    for model_name in sorted(grouped.keys()):
        items = grouped[model_name]
        fails = sum(1 for r in items if r.is_failure(threshold))
        total = len(items)
        scores = [r.score for r in items if r.score is not None]
        lats = [r.latency_ms for r in items if r.latency_ms is not None]
        breakdown[model_name] = {
            "total": total,
            "failures": fails,
            "passes": total - fails,
            "pass_rate": round((total - fails) / total, 4) if total else 0.0,
            "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
        }
    return breakdown
