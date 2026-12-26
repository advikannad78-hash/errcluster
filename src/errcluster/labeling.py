"""Distinctive c-TF-IDF cluster labeling and representative example selection."""

from __future__ import annotations

import math
from collections import Counter

from errcluster.taxonomy import MODE_LABELS
from errcluster.vectorize import SparseVec


def extract_distinctive_terms(
    vectors: list[SparseVec],
    labels: list[int],
    n_clusters: int,
    top_n: int = 5,
) -> dict[int, list[str]]:
    """Compute distinctive human-readable word terms per cluster via centroid contrast."""
    if n_clusters == 0 or not vectors:
        return {}

    cluster_sums: list[dict[str, float]] = [{} for _ in range(n_clusters)]
    cluster_sizes: list[int] = [0] * n_clusters
    global_sum: dict[str, float] = {}

    for vec, cid in zip(vectors, labels, strict=True):
        cluster_sizes[cid] += 1
        cs = cluster_sums[cid]
        for term, val in vec.items():
            if not term.startswith("w:"):
                continue
            cs[term] = cs.get(term, 0.0) + val
            global_sum[term] = global_sum.get(term, 0.0) + val

    total_docs = max(1, len(vectors))
    result: dict[int, list[str]] = {}

    for cid in range(n_clusters):
        c_size = max(1, cluster_sizes[cid])
        other_size = max(1, total_docs - c_size)
        scores: list[tuple[float, str]] = []
        for term, c_val in cluster_sums[cid].items():
            in_mean = c_val / c_size
            out_mean = (global_sum[term] - c_val) / other_size if total_docs > c_size else 0.0
            clean = term[2:]
            # Slightly prefer concise informative unigrams/bigrams
            specificity = 1.0 + 0.1 * (" " in clean)
            contrast = (in_mean - 0.65 * out_mean) * math.log1p(c_val) * specificity
            if contrast > 0:
                scores.append((contrast, clean))
        scores.sort(key=lambda item: (-item[0], item[1]))

        picked: list[str] = []
        for _, term in scores:
            # Skip near-duplicate sub-terms if phrase already chosen
            if any(term in prev or prev in term for prev in picked):
                continue
            picked.append(term)
            if len(picked) >= top_n:
                break
        result[cid] = picked

    return result


def build_cluster_label(
    dominant_mode: str,
    top_terms: list[str],
    cluster_id: int,
) -> str:
    """Create a concise human-readable cluster title combining mode and distinctive keywords."""
    mode_name = MODE_LABELS.get(dominant_mode, dominant_mode.replace("_", " ").title())
    if top_terms:
        keywords = " / ".join(top_terms[:3])
        return f"{mode_name}: {keywords}"
    return f"{mode_name} (Cluster {cluster_id})"


def select_representatives(
    labels: list[int],
    centroid_distances: list[float],
    record_ids: list[str],
    cluster_id: int,
    max_examples: int = 3,
) -> list[str]:
    """Select the record IDs closest to a cluster's centroid."""
    candidates = [
        (centroid_distances[i], record_ids[i])
        for i, lab in enumerate(labels)
        if lab == cluster_id
    ]
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [rid for _, rid in candidates[:max_examples]]


def dominant_key(counts: Counter[str] | dict[str, int], default: str = "unknown") -> str:
    if not counts:
        return default
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
