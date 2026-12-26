"""Compare two evaluation runs to identify fixed, improved, regressed, and persistent clusters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from errcluster.analyzer import analyze_records
from errcluster.loader import load_eval_records
from errcluster.models import AnalysisReport, ClusterDiff, ComparisonReport, EvalRecord
from errcluster.taxonomy import MODE_LABELS
from errcluster.vectorize import (
    build_tfidf_vectors,
    cosine_similarity,
    mean_centroid,
    transform_with_idf,
)


def _cluster_text(report: AnalysisReport, cluster_id: int) -> str:
    texts = [
        f"{f.taxonomy.mode} {f.record.prompt} {f.record.prediction} {f.record.expected}"
        for f in report.failures
        if f.cluster_id == cluster_id
    ]
    return "\n".join(texts)


def _match_clusters(
    base_report: AnalysisReport,
    cand_report: AnalysisReport,
    fixed_set: set[str],
    regressed_set: set[str],
    persistent_set: set[str],
    sim_threshold: float = 0.25,
) -> list[ClusterDiff]:
    base_clusters = base_report.clusters
    cand_clusters = cand_report.clusters
    if not base_clusters and not cand_clusters:
        return []

    base_texts = [_cluster_text(base_report, c.cluster_id) for c in base_clusters]
    cand_texts = [_cluster_text(cand_report, c.cluster_id) for c in cand_clusters]
    base_ids_map = {
        c.cluster_id: {f.record.id for f in base_report.failures if f.cluster_id == c.cluster_id}
        for c in base_clusters
    }
    cand_ids_map = {
        c.cluster_id: {f.record.id for f in cand_report.failures if f.cluster_id == c.cluster_id}
        for c in cand_clusters
    }

    # Build shared TF-IDF space across both runs' cluster profiles
    all_texts = base_texts + cand_texts
    tfidf = build_tfidf_vectors(all_texts)
    base_vecs = tfidf.vectors[: len(base_clusters)]
    cand_vecs = transform_with_idf(cand_texts, tfidf.idf) if cand_texts else []

    # Score candidate pairs using centroid cosine + Jaccard ID overlap + mode match bonus
    scored_pairs: list[tuple[float, int, int]] = []
    for bi, bc in enumerate(base_clusters):
        b_ids = base_ids_map[bc.cluster_id]
        for ci, cc in enumerate(cand_clusters):
            c_ids = cand_ids_map[cc.cluster_id]
            cos_sim = cosine_similarity(base_vecs[bi], cand_vecs[ci])
            inter = len(b_ids & c_ids)
            union = len(b_ids | c_ids) or 1
            jaccard = inter / union
            mode_bonus = 0.12 if bc.dominant_mode == cc.dominant_mode else 0.0
            score = min(1.0, 0.55 * cos_sim + 0.45 * jaccard + mode_bonus)
            if score >= sim_threshold:
                scored_pairs.append((score, bi, ci))

    scored_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_base: set[int] = set()
    used_cand: set[int] = set()
    diffs: list[ClusterDiff] = []

    for score, bi, ci in scored_pairs:
        if bi in used_base or ci in used_cand:
            continue
        used_base.add(bi)
        used_cand.add(ci)
        bc = base_clusters[bi]
        cc = cand_clusters[ci]
        b_ids = base_ids_map[bc.cluster_id]
        c_ids = cand_ids_map[cc.cluster_id]
        delta = cc.size - bc.size
        if delta < 0:
            status = "improved"
        elif delta > 0:
            status = "regressed"
        else:
            status = "persistent"
        diffs.append(
            ClusterDiff(
                status=status,
                label=cc.label if delta >= 0 else bc.label,
                dominant_mode=cc.dominant_mode if delta >= 0 else bc.dominant_mode,
                baseline_cluster_id=bc.cluster_id,
                candidate_cluster_id=cc.cluster_id,
                baseline_count=bc.size,
                candidate_count=cc.size,
                delta_count=delta,
                similarity=round(score, 3),
                fixed_ids=sorted(b_ids & fixed_set),
                regressed_ids=sorted(c_ids & regressed_set),
                persistent_ids=sorted((b_ids & c_ids) | (c_ids & persistent_set)),
                fix_hint=cc.fix_hint or bc.fix_hint,
            )
        )

    # Unmatched baseline clusters -> fixed (disappeared in candidate!)
    for bi, bc in enumerate(base_clusters):
        if bi in used_base:
            continue
        b_ids = base_ids_map[bc.cluster_id]
        diffs.append(
            ClusterDiff(
                status="fixed",
                label=bc.label,
                dominant_mode=bc.dominant_mode,
                baseline_cluster_id=bc.cluster_id,
                candidate_cluster_id=None,
                baseline_count=bc.size,
                candidate_count=0,
                delta_count=-bc.size,
                similarity=0.0,
                fixed_ids=sorted(b_ids & fixed_set) or sorted(b_ids),
                fix_hint=bc.fix_hint,
            )
        )

    # Unmatched candidate clusters -> new regression cluster
    for ci, cc in enumerate(cand_clusters):
        if ci in used_cand:
            continue
        c_ids = cand_ids_map[cc.cluster_id]
        diffs.append(
            ClusterDiff(
                status="new",
                label=cc.label,
                dominant_mode=cc.dominant_mode,
                baseline_cluster_id=None,
                candidate_cluster_id=cc.cluster_id,
                baseline_count=0,
                candidate_count=cc.size,
                delta_count=cc.size,
                similarity=0.0,
                regressed_ids=sorted(c_ids & regressed_set) or sorted(c_ids),
                fix_hint=cc.fix_hint,
            )
        )

    # Order: new & regressed first (actionable), then persistent, improved, fixed
    priority = {"new": 0, "regressed": 1, "persistent": 2, "improved": 3, "fixed": 4}
    diffs.sort(key=lambda d: (priority.get(d.status, 9), -abs(d.delta_count), d.label))
    return diffs


def compare_records(
    baseline_records: list[EvalRecord],
    candidate_records: list[EvalRecord],
    *,
    baseline_source: str = "baseline",
    candidate_source: str = "candidate",
    threshold: float = 0.5,
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 8,
    backend: str = "auto",
    seed: int = 42,
) -> ComparisonReport:
    """Compare baseline and candidate eval records at both item and cluster levels."""
    base_report = analyze_records(
        baseline_records,
        source=baseline_source,
        threshold=threshold,
        k=k,
        k_min=k_min,
        k_max=k_max,
        backend=backend,
        seed=seed,
    )
    cand_report = analyze_records(
        candidate_records,
        source=candidate_source,
        threshold=threshold,
        k=k,
        k_min=k_min,
        k_max=k_max,
        backend=backend,
        seed=seed,
    )

    base_map = {r.id: r for r in baseline_records}
    cand_map = {r.id: r for r in candidate_records}
    shared_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))

    fixed_ids: list[str] = []
    regressed_ids: list[str] = []
    persistent_ids: list[str] = []
    new_passing_ids: list[str] = []

    for rid in shared_ids:
        b_fail = base_map[rid].is_failure(threshold)
        c_fail = cand_map[rid].is_failure(threshold)
        if b_fail and not c_fail:
            fixed_ids.append(rid)
        elif not b_fail and c_fail:
            regressed_ids.append(rid)
        elif b_fail and c_fail:
            persistent_ids.append(rid)
        else:
            new_passing_ids.append(rid)

    all_modes = sorted(set(base_report.mode_counts.keys()) | set(cand_report.mode_counts.keys()))
    mode_deltas = {
        mode: {
            "baseline": base_report.mode_counts.get(mode, 0),
            "candidate": cand_report.mode_counts.get(mode, 0),
            "delta": cand_report.mode_counts.get(mode, 0) - base_report.mode_counts.get(mode, 0),
        }
        for mode in all_modes
    }

    cluster_diffs = _match_clusters(
        base_report,
        cand_report,
        fixed_set=set(fixed_ids),
        regressed_set=set(regressed_ids),
        persistent_set=set(persistent_ids),
    )

    score_delta = None
    if base_report.avg_score is not None and cand_report.avg_score is not None:
        score_delta = cand_report.avg_score - base_report.avg_score

    # Ensure mean_centroid import stays used if needed later
    _ = mean_centroid

    return ComparisonReport(
        baseline_source=baseline_source,
        candidate_source=candidate_source,
        baseline_total=base_report.total_records,
        candidate_total=cand_report.total_records,
        shared_ids=len(shared_ids),
        baseline_pass_rate=base_report.pass_rate,
        candidate_pass_rate=cand_report.pass_rate,
        pass_rate_delta=cand_report.pass_rate - base_report.pass_rate,
        baseline_failures=base_report.failure_count,
        candidate_failures=cand_report.failure_count,
        failure_delta=cand_report.failure_count - base_report.failure_count,
        baseline_avg_score=base_report.avg_score,
        candidate_avg_score=cand_report.avg_score,
        score_delta=score_delta,
        fixed_ids=fixed_ids,
        regressed_ids=regressed_ids,
        persistent_failure_ids=persistent_ids,
        new_passing_ids=new_passing_ids,
        mode_deltas=mode_deltas,
        cluster_diffs=cluster_diffs,
        baseline_report=base_report,
        candidate_report=cand_report,
    )


def compare_files(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    fmt: str | None = None,
    **kwargs: Any,
) -> ComparisonReport:
    """Load two evaluation files and compare them."""
    base_records = load_eval_records(baseline_path, fmt=fmt)
    cand_records = load_eval_records(candidate_path, fmt=fmt)
    return compare_records(
        base_records,
        cand_records,
        baseline_source=str(baseline_path),
        candidate_source=str(candidate_path),
        **kwargs,
    )


def render_comparison_markdown(comp: ComparisonReport) -> str:
    """Generate a GitHub-ready Markdown diff summary comparing two eval runs."""
    sign = "+" if comp.pass_rate_delta >= 0 else ""
    fsign = "+" if comp.failure_delta >= 0 else ""
    lines = [
        "## errcluster Run Comparison",
        "",
        f"- **Baseline:** `{Path(comp.baseline_source).name}` ({comp.baseline_total} records)",
        f"- **Candidate:** `{Path(comp.candidate_source).name}` ({comp.candidate_total} records)",
        f"- **Shared IDs:** {comp.shared_ids}",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Pass rate | {comp.baseline_pass_rate * 100:.1f}% | {comp.candidate_pass_rate * 100:.1f}% | {sign}{comp.pass_rate_delta * 100:.1f} pp |",
        f"| Failures | {comp.baseline_failures} | {comp.candidate_failures} | {fsign}{comp.failure_delta} |",
    ]
    if comp.baseline_avg_score is not None and comp.candidate_avg_score is not None and comp.score_delta is not None:
        ssign = "+" if comp.score_delta >= 0 else ""
        lines.append(
            f"| Avg score | {comp.baseline_avg_score:.3f} | {comp.candidate_avg_score:.3f} | {ssign}{comp.score_delta:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- **Fixed cases:** {len(comp.fixed_ids)}",
            f"- **Regressed cases:** {len(comp.regressed_ids)}",
            f"- **Persistent failures:** {len(comp.persistent_failure_ids)}",
            "",
        ]
    )

    if comp.mode_deltas:
        lines.extend(["### Mode Deltas", "", "| Failure Mode | Baseline | Candidate | Delta |", "| --- | ---: | ---: | ---: |"])
        for mode, stats in comp.mode_deltas.items():
            d = stats["delta"]
            ds = f"+{d}" if d > 0 else str(d)
            lines.append(
                f"| {MODE_LABELS.get(mode, mode)} | {stats['baseline']} | {stats['candidate']} | {ds} |"
            )
        lines.append("")

    if comp.cluster_diffs:
        lines.extend(
            [
                "### Cluster Diffs",
                "",
                "| Status | Cluster | Baseline | Candidate | Delta | Similarity |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for cd in comp.cluster_diffs:
            ds = f"+{cd.delta_count}" if cd.delta_count > 0 else str(cd.delta_count)
            lines.append(
                f"| **{cd.status.upper()}** | {cd.label} | {cd.baseline_count} | {cd.candidate_count} | {ds} | {cd.similarity:.2f} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"
