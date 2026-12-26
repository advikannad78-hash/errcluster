"""Core data models for errcluster."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalRecord:
    """Normalized representation of a single ML or LLM evaluation record."""

    id: str
    prompt: str
    prediction: str
    expected: str = ""
    score: float | None = None
    passed: bool | None = None
    latency_ms: float | None = None
    model: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_failure(self, threshold: float = 0.5) -> bool:
        """Determine whether this record counts as a failure."""
        if self.passed is not None:
            return not self.passed
        if self.score is not None:
            return self.score < threshold
        if self.expected:
            return self.prediction.strip().lower() != self.expected.strip().lower()
        return False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FailureTaxonomyResult:
    """Root-cause classification and remediation guidance for one failure."""

    mode: str
    confidence: float
    severity: str  # critical | high | medium | low
    evidence: list[str] = field(default_factory=list)
    fix_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class FailureRecord:
    """A failing EvalRecord enriched with cluster, coordinates, and root-cause analysis."""

    record: EvalRecord
    cluster_id: int
    cluster_label: str
    distance_to_centroid: float
    x: float
    y: float
    taxonomy: FailureTaxonomyResult
    is_representative: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.record.id,
            "prompt": self.record.prompt,
            "prediction": self.record.prediction,
            "expected": self.record.expected,
            "score": self.record.score,
            "passed": self.record.passed,
            "latency_ms": self.record.latency_ms,
            "model": self.record.model,
            "metadata": self.record.metadata,
            "cluster_id": self.cluster_id,
            "cluster_label": self.cluster_label,
            "distance_to_centroid": round(self.distance_to_centroid, 4),
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "is_representative": self.is_representative,
            "mode": self.taxonomy.mode,
            "mode_confidence": round(self.taxonomy.confidence, 3),
            "severity": self.taxonomy.severity,
            "evidence": self.taxonomy.evidence,
            "fix_hint": self.taxonomy.fix_hint,
        }


@dataclass(slots=True)
class ClusterPoint:
    """2D summary coordinate for a cluster centroid."""

    x: float
    y: float


@dataclass(slots=True)
class ClusterInfo:
    """Summary metrics, distinctive terms, and representative examples for a cluster."""

    cluster_id: int
    label: str
    size: int
    share: float
    dominant_mode: str
    mode_counts: dict[str, int]
    severity_counts: dict[str, int]
    avg_score: float | None
    avg_latency_ms: float | None
    top_terms: list[str]
    representative_ids: list[str]
    fix_hint: str
    centroid: ClusterPoint
    models: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "size": self.size,
            "share": round(self.share, 4),
            "dominant_mode": self.dominant_mode,
            "mode_counts": self.mode_counts,
            "severity_counts": self.severity_counts,
            "avg_score": round(self.avg_score, 4) if self.avg_score is not None else None,
            "avg_latency_ms": (
                round(self.avg_latency_ms, 2) if self.avg_latency_ms is not None else None
            ),
            "top_terms": self.top_terms,
            "representative_ids": self.representative_ids,
            "fix_hint": self.fix_hint,
            "centroid": {"x": round(self.centroid.x, 4), "y": round(self.centroid.y, 4)},
            "models": self.models,
        }


@dataclass(slots=True)
class ConfusionSummary:
    """Classification confusion matrix and macro/micro metrics."""

    labels: list[str]
    matrix: list[list[int]]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    micro_f1: float
    per_class: dict[str, dict[str, float | int]]
    top_confusions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "matrix": self.matrix,
            "accuracy": round(self.accuracy, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "micro_f1": round(self.micro_f1, 4),
            "per_class": self.per_class,
            "top_confusions": self.top_confusions,
        }


@dataclass(slots=True)
class AnalysisReport:
    """Complete output of an errcluster analysis run."""

    source: str
    backend: str
    total_records: int
    failure_count: int
    pass_count: int
    pass_rate: float
    failure_rate: float
    selected_k: int
    silhouette_score: float
    silhouette_by_k: dict[int, float]
    avg_score: float | None
    latency_stats: dict[str, float]
    severity_counts: dict[str, int]
    mode_counts: dict[str, int]
    model_breakdown: dict[str, dict[str, float | int]]
    clusters: list[ClusterInfo]
    failures: list[FailureRecord]
    confusion: ConfusionSummary | None = None
    threshold: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "backend": self.backend,
            "total_records": self.total_records,
            "failure_count": self.failure_count,
            "pass_count": self.pass_count,
            "pass_rate": round(self.pass_rate, 4),
            "failure_rate": round(self.failure_rate, 4),
            "threshold": self.threshold,
            "selected_k": self.selected_k,
            "silhouette_score": round(self.silhouette_score, 4),
            "silhouette_by_k": {str(k): round(v, 4) for k, v in self.silhouette_by_k.items()},
            "avg_score": round(self.avg_score, 4) if self.avg_score is not None else None,
            "latency_stats": {k: round(v, 2) for k, v in self.latency_stats.items()},
            "severity_counts": self.severity_counts,
            "mode_counts": self.mode_counts,
            "model_breakdown": self.model_breakdown,
            "clusters": [c.to_dict() for c in self.clusters],
            "failures": [f.to_dict() for f in self.failures],
            "confusion": self.confusion.to_dict() if self.confusion else None,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class ClusterDiff:
    """Comparison status for a single failure cluster between baseline and candidate."""

    status: str  # fixed | improved | regressed | persistent | new
    label: str
    dominant_mode: str
    baseline_cluster_id: int | None
    candidate_cluster_id: int | None
    baseline_count: int
    candidate_count: int
    delta_count: int
    similarity: float
    fixed_ids: list[str] = field(default_factory=list)
    regressed_ids: list[str] = field(default_factory=list)
    persistent_ids: list[str] = field(default_factory=list)
    fix_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ComparisonReport:
    """Diff between baseline and candidate eval runs."""

    baseline_source: str
    candidate_source: str
    baseline_total: int
    candidate_total: int
    shared_ids: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_failures: int
    candidate_failures: int
    failure_delta: int
    baseline_avg_score: float | None
    candidate_avg_score: float | None
    score_delta: float | None
    fixed_ids: list[str]
    regressed_ids: list[str]
    persistent_failure_ids: list[str]
    new_passing_ids: list[str]
    mode_deltas: dict[str, dict[str, int]]
    cluster_diffs: list[ClusterDiff]
    baseline_report: AnalysisReport
    candidate_report: AnalysisReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_source": self.baseline_source,
            "candidate_source": self.candidate_source,
            "baseline_total": self.baseline_total,
            "candidate_total": self.candidate_total,
            "shared_ids": self.shared_ids,
            "baseline_pass_rate": round(self.baseline_pass_rate, 4),
            "candidate_pass_rate": round(self.candidate_pass_rate, 4),
            "pass_rate_delta": round(self.pass_rate_delta, 4),
            "baseline_failures": self.baseline_failures,
            "candidate_failures": self.candidate_failures,
            "failure_delta": self.failure_delta,
            "baseline_avg_score": (
                round(self.baseline_avg_score, 4) if self.baseline_avg_score is not None else None
            ),
            "candidate_avg_score": (
                round(self.candidate_avg_score, 4) if self.candidate_avg_score is not None else None
            ),
            "score_delta": round(self.score_delta, 4) if self.score_delta is not None else None,
            "fixed_ids": self.fixed_ids,
            "regressed_ids": self.regressed_ids,
            "persistent_failure_ids": self.persistent_failure_ids,
            "new_passing_ids": self.new_passing_ids,
            "mode_deltas": self.mode_deltas,
            "cluster_diffs": [cd.to_dict() for cd in self.cluster_diffs],
            "baseline_summary": {
                "selected_k": self.baseline_report.selected_k,
                "silhouette_score": round(self.baseline_report.silhouette_score, 4),
                "severity_counts": self.baseline_report.severity_counts,
                "mode_counts": self.baseline_report.mode_counts,
            },
            "candidate_summary": {
                "selected_k": self.candidate_report.selected_k,
                "silhouette_score": round(self.candidate_report.silhouette_score, 4),
                "severity_counts": self.candidate_report.severity_counts,
                "mode_counts": self.candidate_report.mode_counts,
            },
        }
