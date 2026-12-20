"""Drift metrics between two embedding snapshots. All pure numpy."""
from __future__ import annotations

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def centroid_shift(a: np.ndarray, b: np.ndarray) -> dict:
    """How far the corpus centre moved, relative to how spread out the baseline is.

    Works on unit vectors. `ratio` is ||mean_b - mean_a|| divided by the mean
    distance of baseline points to their own centre, so it means the same thing
    for any model or dimension: 0.25 = the centre moved a quarter of a typical
    point's distance from it.
    """
    a, b = normalize(a), normalize(b)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    spread = float(np.linalg.norm(a - ma, axis=1).mean())
    dist = float(np.linalg.norm(mb - ma))
    cos = float(ma @ mb / (np.linalg.norm(ma) * np.linalg.norm(mb)))
    return {"ratio": dist / spread if spread > 0 else 0.0, "cosine": cos}


def _sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.maximum(d, 0.0)


def mmd(a: np.ndarray, b: np.ndarray, *, max_n: int = 400, n_perm: int = 200, seed: int = 0) -> dict:
    """Maximum mean discrepancy (RBF kernel, median-heuristic bandwidth) with a permutation p-value.

    Answers "do these two sets look like samples from the same distribution?".
    Sizes are capped at max_n per side (random sample) to keep it O(max_n^2).
    """
    rng = np.random.default_rng(seed)
    a, b = normalize(a), normalize(b)
    if len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    if len(b) > max_n:
        b = b[rng.choice(len(b), max_n, replace=False)]
    z = np.vstack([a, b])
    d = _sq_dists(z, z)
    med = np.median(d[np.triu_indices(len(z), 1)])
    k = np.exp(-d / (med if med > 0 else 1.0))
    n, m = len(a), len(b)

    def stat(idx_a, idx_b):
        kaa = k[np.ix_(idx_a, idx_a)]
        kbb = k[np.ix_(idx_b, idx_b)]
        kab = k[np.ix_(idx_a, idx_b)]
        return ((kaa.sum() - np.trace(kaa)) / (n * (n - 1))
                + (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
                - 2 * kab.mean())

    all_idx = np.arange(n + m)
    observed = stat(all_idx[:n], all_idx[n:])
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(n + m)
        if stat(p[:n], p[n:]) >= observed:
            count += 1
    return {"mmd2": float(observed), "p_value": (count + 1) / (n_perm + 1)}


def self_similarity(a: np.ndarray, b: np.ndarray) -> dict:
    """Cosine between the old and new vector of the same id (same text, re-embedded).

    Near 1.0 when nothing changed. A broad drop means the embedding model or the
    text preprocessing changed, so old index vectors and new query vectors no
    longer live in the same space.
    """
    sims = (normalize(a) * normalize(b)).sum(axis=1)
    return {
        "median": float(np.median(sims)),
        "p05": float(np.percentile(sims, 5)),
        "share_below_0_9": float((sims < 0.9).mean()),
        "values": sims,
    }


def knn(x: np.ndarray, k: int) -> np.ndarray:
    x = normalize(x)
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1)[:, :k]


def neighbour_overlap(a: np.ndarray, b: np.ndarray, *, k: int = 10, max_n: int = 2000, seed: int = 0) -> dict:
    """Share of each item's top-k neighbours that stay the same between snapshots.

    This is what retrieval quality depends on: a query that found these k
    documents before should find mostly the same ones now. Rows of a and b must
    be the same ids in the same order.
    """
    n = len(a)
    k = min(k, n - 1)
    if k < 1:
        return {"k": 0, "mean_overlap": 1.0, "churn": 0.0}
    if n > max_n:
        idx = np.random.default_rng(seed).choice(n, max_n, replace=False)
        a, b = a[idx], b[idx]
    na, nb = knn(a, k), knn(b, k)
    overlap = np.array([len(set(x) & set(y)) / k for x, y in zip(na, nb)])
    return {"k": int(k), "mean_overlap": float(overlap.mean()), "churn": float(1 - overlap.mean())}


def norm_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Ratio of mean vector length. Far from 1 means normalisation was switched on or off."""
    return float(np.linalg.norm(b, axis=1).mean() / np.linalg.norm(a, axis=1).mean())
