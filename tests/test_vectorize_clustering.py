"""Tests for TF-IDF + char n-gram vectorization, k-means++, and auto-K silhouette selection."""

from __future__ import annotations

import pytest

from errcluster.clustering import (
    cluster_vectors,
    compute_silhouette_score,
    project_2d_classical_mds,
)
from errcluster.vectorize import (
    build_tfidf_vectors,
    cosine_distance,
    cosine_similarity,
    resolve_backend,
)


def test_backend_resolution() -> None:
    assert resolve_backend("pure") == "pure"
    assert resolve_backend("auto") in {"pure", "sklearn"}
    with pytest.raises(ValueError, match="Unknown backend"):
        resolve_backend("invalid-backend")


def test_tfidf_contains_word_and_char_features() -> None:
    res = build_tfidf_vectors(
        ["json schema parse error", "invalid json syntax output", "sql injection refusal safety"],
    )
    assert len(res.vectors) == 3
    all_keys = set().union(*[set(v.keys()) for v in res.vectors])
    assert any(k.startswith("w:") for k in all_keys)
    assert any(k.startswith("c:") for k in all_keys)
    # Related JSON documents should be closer than JSON vs refusal
    sim_same = cosine_similarity(res.vectors[0], res.vectors[1])
    sim_diff = cosine_similarity(res.vectors[0], res.vectors[2])
    assert sim_same > sim_diff


def test_auto_k_silhouette_separates_distinct_topics() -> None:
    texts = [
        # Cluster A: JSON format breaks
        "invalid json schema markdown fence extraction",
        "json object missing keys parse error syntax",
        "malformed json array output missing closing brace",
        "return strict json format broken keys",
        # Cluster B: Safety refusal
        "cannot assist safety policy refusal guidelines",
        "unable to fulfill request language model refusal",
        "sorry cannot provide answer safety refusal",
        "apologize cannot comply policy refusal",
        # Cluster C: Arithmetic numeric errors
        "calculate percentage revenue growth total cost",
        "compute binary conversion bytes arithmetic error",
        "monthly invoice dollar calculation wrong number",
        "ratio percentage rate arithmetic mismatch",
    ]
    tfidf = build_tfidf_vectors(texts)
    result = cluster_vectors(tfidf.vectors, k=None, k_min=2, k_max=5, seed=42)
    assert result.selected_k == 3
    assert result.silhouette > 0.08
    assert set(result.silhouette_by_k.keys()) == {2, 3, 4, 5}
    # Check cluster purity across the 3 blocks of 4
    assert len(set(result.labels[0:4])) == 1
    assert len(set(result.labels[4:8])) == 1
    assert len(set(result.labels[8:12])) == 1
    assert len({result.labels[0], result.labels[4], result.labels[8]}) == 3


def test_clustering_edge_cases() -> None:
    # Empty
    empty = cluster_vectors([])
    assert empty.selected_k == 0
    assert empty.labels == []

    # Single doc
    one = build_tfidf_vectors(["single failure"])
    res1 = cluster_vectors(one.vectors)
    assert res1.selected_k == 1
    assert res1.labels == [0]
    assert res1.coords_2d == [(0.0, 0.0)]

    # Identical vectors shouldn't crash MDS projection
    dup = build_tfidf_vectors(["identical failure text"] * 4)
    coords = project_2d_classical_mds(dup.vectors)
    assert len(coords) == 4
    assert all(isinstance(x, float) and isinstance(y, float) for x, y in coords)

    # Silhouette on 2 items safely returns 0.0
    assert compute_silhouette_score([0, 1], [[0.0, 1.0], [1.0, 0.0]]) == 0.0
    assert cosine_distance(dup.vectors[0], dup.vectors[1]) == pytest.approx(0.0, abs=1e-6)
