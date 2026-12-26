"""K-means++ clustering with auto-K silhouette selection and deterministic 2D projection."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from errcluster.vectorize import (
    SparseVec,
    cosine_distance,
    cosine_similarity,
    mean_centroid,
)


@dataclass(slots=True)
class ClusteringResult:
    """Output of failure clustering and 2D projection."""

    labels: list[int]
    centroids: list[SparseVec]
    centroid_distances: list[float]
    selected_k: int
    silhouette: float
    silhouette_by_k: dict[int, float]
    coords_2d: list[tuple[float, float]]
    centroid_coords_2d: list[tuple[float, float]]
    backend: str = "pure"


def _compute_distance_matrix(vectors: list[SparseVec]) -> list[list[float]]:
    n = len(vectors)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        vi = vectors[i]
        for j in range(i + 1, n):
            d = cosine_distance(vi, vectors[j])
            mat[i][j] = d
            mat[j][i] = d
    return mat


def compute_silhouette_score(
    labels: list[int],
    distance_matrix: list[list[float]],
) -> float:
    """Compute mean silhouette score in [-1, 1] from a precomputed distance matrix."""
    n = len(labels)
    if n < 3:
        return 0.0
    clusters: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        clusters.setdefault(lab, []).append(idx)
    if len(clusters) < 2:
        return 0.0

    scores: list[float] = []
    for i in range(n):
        own_label = labels[i]
        own_members = clusters[own_label]
        if len(own_members) <= 1:
            scores.append(0.0)
            continue
        a = sum(distance_matrix[i][j] for j in own_members if j != i) / (len(own_members) - 1)
        b = min(
            sum(distance_matrix[i][j] for j in members) / len(members)
            for lab, members in clusters.items()
            if lab != own_label
        )
        denom = max(a, b)
        scores.append(0.0 if denom == 0.0 else (b - a) / denom)
    return sum(scores) / len(scores)


def _kmeans_pp_init(
    vectors: list[SparseVec],
    k: int,
    rng: random.Random,
) -> list[SparseVec]:
    n = len(vectors)
    first = rng.randrange(n)
    centroids: list[SparseVec] = [dict(vectors[first])]

    for _ in range(1, k):
        weights: list[float] = []
        for vec in vectors:
            min_d = min(cosine_distance(vec, c) for c in centroids)
            weights.append(min_d * min_d)
        total = sum(weights)
        if total <= 1e-12:
            remaining = [i for i in range(n) if vectors[i] not in centroids]
            pick = rng.choice(remaining) if remaining else rng.randrange(n)
        else:
            r = rng.random() * total
            acc = 0.0
            pick = n - 1
            for idx, w in enumerate(weights):
                acc += w
                if acc >= r:
                    pick = idx
                    break
        centroids.append(dict(vectors[pick]))
    return centroids


def _single_kmeans(
    vectors: list[SparseVec],
    k: int,
    seed: int,
    max_iter: int = 30,
) -> tuple[list[int], list[SparseVec], float]:
    n = len(vectors)
    rng = random.Random(seed)
    centroids = _kmeans_pp_init(vectors, k, rng)
    labels = [-1] * n

    for _ in range(max_iter):
        changed = False
        for i, vec in enumerate(vectors):
            best_c = 0
            best_d = cosine_distance(vec, centroids[0])
            for c_idx in range(1, k):
                d = cosine_distance(vec, centroids[c_idx])
                if d < best_d:
                    best_d = d
                    best_c = c_idx
            if labels[i] != best_c:
                labels[i] = best_c
                changed = True

        # Recompute centroids; rescue empty clusters with farthest point
        grouped: list[list[SparseVec]] = [[] for _ in range(k)]
        for i, lab in enumerate(labels):
            grouped[lab].append(vectors[i])

        new_centroids: list[SparseVec] = []
        for c_idx in range(k):
            if grouped[c_idx]:
                new_centroids.append(mean_centroid(grouped[c_idx]))
            else:
                farthest = max(
                    range(n),
                    key=lambda idx: min(cosine_distance(vectors[idx], c) for c in centroids),
                )
                new_centroids.append(dict(vectors[farthest]))
                labels[farthest] = c_idx
                changed = True
        centroids = new_centroids
        if not changed:
            break

    inertia = sum(cosine_distance(vectors[i], centroids[labels[i]]) ** 2 for i in range(n))
    return labels, centroids, inertia


def kmeans_pp_cluster(
    vectors: list[SparseVec],
    k: int,
    n_init: int = 8,
    max_iter: int = 30,
    seed: int = 42,
) -> tuple[list[int], list[SparseVec], float]:
    """Run multi-restart deterministic k-means++ and return best (labels, centroids, inertia)."""
    n = len(vectors)
    if n == 0:
        return [], [], 0.0
    k = max(1, min(k, n))
    if k == 1:
        centroid = mean_centroid(vectors)
        labels = [0] * n
        inertia = sum(cosine_distance(v, centroid) ** 2 for v in vectors)
        return labels, [centroid], inertia

    best_labels: list[int] = []
    best_centroids: list[SparseVec] = []
    best_inertia = float("inf")
    for r in range(n_init):
        labels, centroids, inertia = _single_kmeans(vectors, k, seed=seed + r * 997, max_iter=max_iter)
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids
    return best_labels, best_centroids, best_inertia


def _normalize_coords(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not coords:
        return []
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    max_abs = max(max(abs(x - cx), abs(y - cy)) for x, y in coords)
    if max_abs <= 1e-9:
        # Spread deterministically on a circle if all vectors are identical
        n = len(coords)
        return [
            (0.35 * math.cos(2.0 * math.pi * i / max(1, n)), 0.35 * math.sin(2.0 * math.pi * i / max(1, n)))
            for i in range(n)
        ]
    scale = 1.0 / max_abs
    return [((x - cx) * scale, (y - cy) * scale) for x, y in coords]


def project_2d_classical_mds(
    vectors: list[SparseVec],
    seed: int = 42,
) -> list[tuple[float, float]]:
    """Deterministic 2D projection via double-centered cosine Gram matrix power iteration."""
    n = len(vectors)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        d = cosine_distance(vectors[0], vectors[1])
        half = max(0.25, d) * 0.5
        return [(-half, 0.0), (half, 0.0)]

    # Build cosine similarity Gram matrix S and double-center it
    gram = [[0.0] * n for _ in range(n)]
    for i in range(n):
        gram[i][i] = 1.0
        for j in range(i + 1, n):
            sim = cosine_similarity(vectors[i], vectors[j])
            gram[i][j] = sim
            gram[j][i] = sim

    row_means = [sum(row) / n for row in gram]
    grand_mean = sum(row_means) / n
    centered = [
        [gram[i][j] - row_means[i] - row_means[j] + grand_mean for j in range(n)]
        for i in range(n)
    ]

    def _mat_vec(mat: list[list[float]], v: list[float]) -> list[float]:
        return [sum(row[j] * v[j] for j in range(n)) for row in mat]

    def _normalize(v: list[float]) -> tuple[list[float], float]:
        norm = math.sqrt(sum(x * x for x in v))
        if norm <= 1e-12:
            return [0.0] * n, 0.0
        return [x / norm for x in v], norm

    def _power_iter(mat: list[list[float]], init: list[float], iters: int = 45) -> tuple[float, list[float]]:
        vec, _ = _normalize(init)
        eig = 0.0
        for _ in range(iters):
            nxt = _mat_vec(mat, vec)
            eig = sum(vec[i] * nxt[i] for i in range(n))
            normed, norm = _normalize(nxt)
            if norm <= 1e-12:
                return 0.0, vec
            vec = normed
        return max(0.0, eig), vec

    rng = random.Random(seed)
    init1 = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    eig1, u1 = _power_iter(centered, init1)

    # Deflate matrix for second principal component
    deflated = [
        [centered[i][j] - eig1 * u1[i] * u1[j] for j in range(n)]
        for i in range(n)
    ]
    init2 = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    # Orthogonalize init2 against u1
    dot = sum(init2[i] * u1[i] for i in range(n))
    init2 = [init2[i] - dot * u1[i] for i in range(n)]
    eig2, u2 = _power_iter(deflated, init2)

    s1 = math.sqrt(max(eig1, 1e-6))
    s2 = math.sqrt(max(eig2, 1e-6))
    raw_coords = [(u1[i] * s1, u2[i] * s2) for i in range(n)]
    return _normalize_coords(raw_coords)


def _reindex_by_size(
    labels: list[int],
    centroids: list[SparseVec],
) -> tuple[list[int], list[SparseVec]]:
    """Reorder cluster IDs 0..K-1 from largest cluster to smallest (tie-break by old ID)."""
    counts: dict[int, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    order = sorted(range(len(centroids)), key=lambda cid: (-counts.get(cid, 0), cid))
    remap = {old: new for new, old in enumerate(order)}
    return [remap[lab] for lab in labels], [centroids[old] for old in order]


def cluster_vectors(
    vectors: list[SparseVec],
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 8,
    n_init: int = 8,
    seed: int = 42,
    backend: str = "pure",
) -> ClusteringResult:
    """Cluster normalized sparse TF-IDF vectors with optional auto-K silhouette selection."""
    n = len(vectors)
    if n == 0:
        return ClusteringResult(
            labels=[],
            centroids=[],
            centroid_distances=[],
            selected_k=0,
            silhouette=0.0,
            silhouette_by_k={},
            coords_2d=[],
            centroid_coords_2d=[],
            backend=backend,
        )

    if n == 1:
        return ClusteringResult(
            labels=[0],
            centroids=[dict(vectors[0])],
            centroid_distances=[0.0],
            selected_k=1,
            silhouette=0.0,
            silhouette_by_k={1: 0.0},
            coords_2d=[(0.0, 0.0)],
            centroid_coords_2d=[(0.0, 0.0)],
            backend=backend,
        )

    dist_matrix = _compute_distance_matrix(vectors)

    if k is not None:
        chosen_k = max(1, min(k, n))
        labels, centroids, _ = kmeans_pp_cluster(vectors, chosen_k, n_init=n_init, seed=seed)
        sil = compute_silhouette_score(labels, dist_matrix) if chosen_k >= 2 else 0.0
        sil_by_k = {chosen_k: sil}
    else:
        lo = max(2, min(k_min, n - 1)) if n >= 3 else 1
        hi = max(lo, min(k_max, n - 1)) if n >= 3 else 1
        if lo == 1:
            chosen_k = 1
            labels, centroids, _ = kmeans_pp_cluster(vectors, 1, n_init=1, seed=seed)
            sil = 0.0
            sil_by_k = {1: 0.0}
        else:
            best_sil = -2.0
            best_tuple: tuple[int, list[int], list[SparseVec]] | None = None
            sil_by_k = {}
            for cand_k in range(lo, hi + 1):
                cand_labels, cand_centroids, _ = kmeans_pp_cluster(
                    vectors, cand_k, n_init=n_init, seed=seed + cand_k * 13
                )
                score = compute_silhouette_score(cand_labels, dist_matrix)
                sil_by_k[cand_k] = score
                # Prefer higher silhouette; on near-tie (<0.01), favor slightly simpler K
                if score > best_sil + 1e-4:
                    best_sil = score
                    best_tuple = (cand_k, cand_labels, cand_centroids)
            assert best_tuple is not None
            chosen_k, labels, centroids = best_tuple
            sil = best_sil

    labels, centroids = _reindex_by_size(labels, centroids)
    centroid_distances = [
        cosine_distance(vectors[i], centroids[labels[i]]) for i in range(n)
    ]
    coords_2d = project_2d_classical_mds(vectors, seed=seed)
    centroid_coords_2d: list[tuple[float, float]] = []
    for cid in range(len(centroids)):
        pts = [coords_2d[i] for i, lab in enumerate(labels) if lab == cid]
        if pts:
            centroid_coords_2d.append(
                (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            )
        else:
            centroid_coords_2d.append((0.0, 0.0))

    return ClusteringResult(
        labels=labels,
        centroids=centroids,
        centroid_distances=centroid_distances,
        selected_k=chosen_k,
        silhouette=sil,
        silhouette_by_k=sil_by_k,
        coords_2d=coords_2d,
        centroid_coords_2d=centroid_coords_2d,
        backend=backend,
    )


def cluster_texts_sklearn(
    texts: list[str],
    k: int | None = None,
    k_min: int = 2,
    k_max: int = 8,
    seed: int = 42,
) -> tuple[ClusteringResult, list[SparseVec], dict[str, float]]:
    """Cluster texts using optional scikit-learn KMeans + silhouette + SVD 2D projection.

    Returns `(clustering_result, sparse_vectors, idf)` so downstream labeling &
    comparison work identically across pure and sklearn backends.
    """
    import numpy as np  # type: ignore[import-not-found]
    from sklearn.cluster import KMeans  # type: ignore[import-not-found]
    from sklearn.decomposition import TruncatedSVD  # type: ignore[import-not-found]
    from sklearn.metrics import silhouette_score  # type: ignore[import-not-found]

    from errcluster.vectorize import build_tfidf_vectors, sklearn_tfidf_matrix

    tfidf_res = build_tfidf_vectors(texts)
    n = len(texts)
    if n <= 2:
        return (
            cluster_vectors(tfidf_res.vectors, k=k, k_min=k_min, k_max=k_max, seed=seed, backend="sklearn"),
            tfidf_res.vectors,
            tfidf_res.idf,
        )

    matrix, _ = sklearn_tfidf_matrix(texts)
    if k is not None:
        chosen_k = max(1, min(k, n))
        km = KMeans(n_clusters=chosen_k, n_init=10, random_state=seed).fit(matrix)
        labels = [int(x) for x in km.labels_]
        sil = (
            float(silhouette_score(matrix, labels, metric="cosine"))
            if 1 < chosen_k < n
            else 0.0
        )
        sil_by_k = {chosen_k: sil}
    else:
        lo = max(2, min(k_min, n - 1))
        hi = max(lo, min(k_max, n - 1))
        best_sil = -2.0
        chosen_k = lo
        labels = [0] * n
        sil_by_k = {}
        for cand_k in range(lo, hi + 1):
            km = KMeans(n_clusters=cand_k, n_init=10, random_state=seed + cand_k).fit(matrix)
            cand_labels = [int(x) for x in km.labels_]
            if len(set(cand_labels)) < 2:
                score = 0.0
            else:
                score = float(silhouette_score(matrix, cand_labels, metric="cosine"))
            sil_by_k[cand_k] = score
            if score > best_sil + 1e-4:
                best_sil = score
                chosen_k = cand_k
                labels = cand_labels
        sil = best_sil

    # Build normalized sparse centroids in the shared IDF space
    grouped: list[list[SparseVec]] = [[] for _ in range(chosen_k)]
    for i, lab in enumerate(labels):
        grouped[lab].append(tfidf_res.vectors[i])
    centroids = [mean_centroid(g) for g in grouped]
    labels, centroids = _reindex_by_size(labels, centroids)
    centroid_distances = [
        cosine_distance(tfidf_res.vectors[i], centroids[labels[i]]) for i in range(n)
    ]

    if matrix.shape[1] >= 2 and n >= 3:
        svd = TruncatedSVD(n_components=2, random_state=seed)
        xy = svd.fit_transform(matrix)
        coords_2d = _normalize_coords([(float(row[0]), float(row[1])) for row in np.asarray(xy)])
    else:
        coords_2d = project_2d_classical_mds(tfidf_res.vectors, seed=seed)

    centroid_coords_2d: list[tuple[float, float]] = []
    for cid in range(len(centroids)):
        pts = [coords_2d[i] for i, lab in enumerate(labels) if lab == cid]
        centroid_coords_2d.append(
            (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if pts
            else (0.0, 0.0)
        )

    return (
        ClusteringResult(
            labels=labels,
            centroids=centroids,
            centroid_distances=centroid_distances,
            selected_k=chosen_k,
            silhouette=sil,
            silhouette_by_k=sil_by_k,
            coords_2d=coords_2d,
            centroid_coords_2d=centroid_coords_2d,
            backend="sklearn",
        ),
        tfidf_res.vectors,
        tfidf_res.idf,
    )
