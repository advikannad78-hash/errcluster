"""High-level analysis orchestration and Markdown summary rendering."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from errcluster.clustering import cluster_texts_sklearn, cluster_vectors
from errcluster.labeling import (
    build_cluster_label,
    dominant_key,
    extract_distinctive_terms,
    select_representatives,
)
from errcluster.loader import load_eval_records
from errcluster.metrics import (
    compute_confusion_matrix,
    compute_latency_stats,
    compute_model_breakdown,
)
from errcluster.models import (
    AnalysisReport,
    ClusterInfo,
    ClusterPoint,
    EvalRecord,
    FailureRecord,
)
from errcluster.taxonomy import FIX_HINTS, MODE_LABELS, classify_failure
from errcluster.vectorize import build_tfidf_vectors, resolve_backend


def _build_failure_text(record: EvalRecord, mode: str) -> str:
    """Combine failure fields into a clustering document weighted toward root cause."""
    mode_phrase = mode.replace("_", " ")
    parts = [
        mode_phrase,
        mode_phrase,
        record.prompt,
        record.prediction,
    ]
    if record.expected:
        parts.append(record.expected)
    return "\n".join(p for p in parts if p)


def analyze_records(
    records: list[EvalRecord],
    *,
    source: str = "<memory>",
    threshold: float = 0.5,
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 8,
    backend: str = "auto",
    seed: int = 42,
    max_representatives: int = 3,
    force_confusion: bool = False,
) -> AnalysisReport:
    """Run full failure clustering, taxonomy classification, labeling, and metrics."""
    active_backend = resolve_backend(backend)
    total = len(records)
    failing_records = [r for r in records if r.is_failure(threshold)]
    failure_count = len(failing_records)
    pass_count = total - failure_count
    pass_rate = (pass_count / total) if total else 0.0
    failure_rate = (failure_count / total) if total else 0.0

    scores = [r.score for r in records if r.score is not None]
    avg_score = (sum(scores) / len(scores)) if scores else None
    latency_stats = compute_latency_stats(records)
    model_breakdown = compute_model_breakdown(records, threshold=threshold)
    confusion = compute_confusion_matrix(records, force=force_confusion)

    if not failing_records:
        return AnalysisReport(
            source=source,
            backend=active_backend,
            total_records=total,
            failure_count=0,
            pass_count=pass_count,
            pass_rate=pass_rate,
            failure_rate=0.0,
            selected_k=0,
            silhouette_score=0.0,
            silhouette_by_k={},
            avg_score=avg_score,
            latency_stats=latency_stats,
            severity_counts={},
            mode_counts={},
            model_breakdown=model_breakdown,
            clusters=[],
            failures=[],
            confusion=confusion,
            threshold=threshold,
            metadata={"seed": seed},
        )

    # 1. Classify root-cause failure modes
    taxonomies = [classify_failure(rec) for rec in failing_records]
    docs = [_build_failure_text(rec, tax.mode) for rec, tax in zip(failing_records, taxonomies, strict=True)]

    # 2. Vectorize & cluster (auto-K silhouette selection unless k is fixed)
    if active_backend == "sklearn":
        cluster_res, _, _ = cluster_texts_sklearn(
            docs, k=k, k_min=k_min, k_max=k_max, seed=seed
        )
    else:
        tfidf_res = build_tfidf_vectors(docs)
        cluster_res = cluster_vectors(
            tfidf_res.vectors, k=k, k_min=k_min, k_max=k_max, seed=seed, backend="pure"
        )

    # 3. Extract distinctive labels from raw record text (without injected mode token)
    raw_docs = [
        "\n".join(p for p in (rec.prompt, rec.prediction, rec.expected) if p)
        for rec in failing_records
    ]
    raw_tfidf = build_tfidf_vectors(raw_docs)
    terms_by_cluster = extract_distinctive_terms(
        raw_tfidf.vectors, cluster_res.labels, cluster_res.selected_k, top_n=5
    )
    record_ids = [r.id for r in failing_records]

    clusters: list[ClusterInfo] = []
    label_by_cluster: dict[int, str] = {}
    rep_id_set: set[str] = set()

    for cid in range(cluster_res.selected_k):
        member_indices = [i for i, lab in enumerate(cluster_res.labels) if lab == cid]
        size = len(member_indices)
        mode_counter = Counter(taxonomies[i].mode for i in member_indices)
        sev_counter = Counter(taxonomies[i].severity for i in member_indices)
        model_counter = Counter(failing_records[i].model for i in member_indices)

        dom_mode = dominant_key(mode_counter)
        top_terms = terms_by_cluster.get(cid, [])
        c_label = build_cluster_label(dom_mode, top_terms, cid)
        label_by_cluster[cid] = c_label

        rep_ids = select_representatives(
            cluster_res.labels,
            cluster_res.centroid_distances,
            record_ids,
            cid,
            max_examples=max_representatives,
        )
        rep_id_set.update(rep_ids)

        c_scores = [failing_records[i].score for i in member_indices if failing_records[i].score is not None]
        c_lats = [
            failing_records[i].latency_ms
            for i in member_indices
            if failing_records[i].latency_ms is not None
        ]
        cx, cy = cluster_res.centroid_coords_2d[cid]

        clusters.append(
            ClusterInfo(
                cluster_id=cid,
                label=c_label,
                size=size,
                share=size / failure_count,
                dominant_mode=dom_mode,
                mode_counts=dict(sorted(mode_counter.items(), key=lambda item: (-item[1], item[0]))),
                severity_counts=dict(sev_counter),
                avg_score=(sum(c_scores) / len(c_scores)) if c_scores else None,
                avg_latency_ms=(sum(c_lats) / len(c_lats)) if c_lats else None,
                top_terms=top_terms,
                representative_ids=rep_ids,
                fix_hint=FIX_HINTS.get(dom_mode, FIX_HINTS["unknown"]),
                centroid=ClusterPoint(x=cx, y=cy),
                models=dict(model_counter),
            )
        )

    failures: list[FailureRecord] = []
    for idx, rec in enumerate(failing_records):
        cid = cluster_res.labels[idx]
        x, y = cluster_res.coords_2d[idx]
        failures.append(
            FailureRecord(
                record=rec,
                cluster_id=cid,
                cluster_label=label_by_cluster[cid],
                distance_to_centroid=cluster_res.centroid_distances[idx],
                x=x,
                y=y,
                taxonomy=taxonomies[idx],
                is_representative=rec.id in rep_id_set,
            )
        )

    severity_order = ("critical", "high", "medium", "low")
    raw_sev = Counter(f.taxonomy.severity for f in failures)
    severity_counts = {s: raw_sev[s] for s in severity_order if raw_sev[s] > 0}
    raw_modes = Counter(f.taxonomy.mode for f in failures)
    mode_counts = dict(sorted(raw_modes.items(), key=lambda item: (-item[1], item[0])))

    return AnalysisReport(
        source=source,
        backend=cluster_res.backend,
        total_records=total,
        failure_count=failure_count,
        pass_count=pass_count,
        pass_rate=pass_rate,
        failure_rate=failure_rate,
        selected_k=cluster_res.selected_k,
        silhouette_score=cluster_res.silhouette,
        silhouette_by_k=cluster_res.silhouette_by_k,
        avg_score=avg_score,
        latency_stats=latency_stats,
        severity_counts=severity_counts,
        mode_counts=mode_counts,
        model_breakdown=model_breakdown,
        clusters=clusters,
        failures=failures,
        confusion=confusion,
        threshold=threshold,
        metadata={
            "seed": seed,
            "k_min": k_min,
            "k_max": k_max,
            "fixed_k": k,
        },
    )


def analyze_file(
    path: str | Path,
    *,
    fmt: str | None = None,
    **kwargs: Any,
) -> AnalysisReport:
    """Load an eval file and run full failure clustering analysis."""
    records = load_eval_records(path, fmt=fmt)
    return analyze_records(records, source=str(path), **kwargs)


def render_markdown_summary(report: AnalysisReport, max_clusters: int = 10) -> str:
    """Generate a concise GitHub-ready Markdown summary of an AnalysisReport."""
    lines = [
        f"## errcluster Analysis Summary — `{Path(report.source).name}`",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total records | {report.total_records} |",
        f"| Passing | {report.pass_count} ({report.pass_rate * 100:.1f}%) |",
        f"| Failing | {report.failure_count} ({report.failure_rate * 100:.1f}%) |",
        f"| Clusters (K) | {report.selected_k} (silhouette: {report.silhouette_score:.3f}) |",
        f"| Backend | `{report.backend}` |",
    ]
    if report.avg_score is not None:
        lines.append(f"| Average score | {report.avg_score:.3f} |")
    if report.latency_stats:
        lines.append(
            f"| Latency p50 / p95 | {report.latency_stats['p50_ms']:.0f} ms / {report.latency_stats['p95_ms']:.0f} ms |"
        )
    lines.append("")

    if report.severity_counts:
        sev_str = ", ".join(f"**{k}**: {v}" for k, v in report.severity_counts.items())
        lines.append(f"**Severity distribution:** {sev_str}")
        lines.append("")

    if report.mode_counts:
        lines.extend(["### Failure Modes", "", "| Mode | Count | Share |", "| --- | ---: | ---: |"])
        for mode, count in report.mode_counts.items():
            share = (count / report.failure_count * 100) if report.failure_count else 0.0
            lines.append(f"| {MODE_LABELS.get(mode, mode)} | {count} | {share:.1f}% |")
        lines.append("")

    if report.clusters:
        lines.extend(
            [
                "### Failure Clusters",
                "",
                "| # | Cluster | Mode | Count | Share | Recommended Fix |",
                "| ---: | --- | --- | ---: | ---: | --- |",
            ]
        )
        for c in report.clusters[:max_clusters]:
            lines.append(
                f"| {c.cluster_id} | {c.label} | `{c.dominant_mode}` | {c.size} | "
                f"{c.share * 100:.1f}% | {c.fix_hint} |"
            )
        lines.append("")

    if report.confusion:
        lines.extend(
            [
                "### Classification Metrics",
                "",
                f"- **Accuracy:** {report.confusion.accuracy * 100:.1f}%",
                f"- **Macro F1:** {report.confusion.macro_f1:.3f} "
                f"(Precision: {report.confusion.macro_precision:.3f}, Recall: {report.confusion.macro_recall:.3f})",
            ]
        )
        if report.confusion.top_confusions:
            top = ", ".join(
                f"`{item['expected']} -> {item['predicted']}` ({item['count']})"
                for item in report.confusion.top_confusions[:5]
            )
            lines.append(f"- **Top confusions:** {top}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
