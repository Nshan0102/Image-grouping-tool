from __future__ import annotations

import logging
from typing import List, Tuple

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    emb = normalize(embeddings)
    sim = np.dot(emb, emb.T)
    dist = 1.0 - sim
    # Numerical noise can make sim slightly >1 or < -1; clip to keep distances non-negative.
    dist = np.clip(dist, 0.0, 2.0)
    return dist


def cluster_embeddings(
    embeddings: List[List[float]],
    method: str,
    threshold: float,
    min_samples: int,
    min_cluster_size: int,
) -> List[int]:
    """Cluster embeddings, return label per sample (-1 for noise)."""
    if len(embeddings) == 0:
        return []
    X = np.asarray(embeddings, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] < 2:
        return [-1 for _ in embeddings]

    if method == "hdbscan":
        try:
            import hdbscan  # type: ignore

            clusterer = hdbscan.HDBSCAN(
                metric="euclidean",
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_epsilon=threshold,
                allow_single_cluster=False,
            )
            labels = clusterer.fit_predict(X)
            logging.info(
                "HDBSCAN produced %d clusters (noise=%d)",
                len(set(l for l in labels if l >= 0)),
                list(labels).count(-1),
            )
            return labels.tolist()
        except Exception as exc:
            logging.warning("HDBSCAN unavailable (%s), falling back to DBSCAN.", exc)

    dist = cosine_distance_matrix(X)
    clusterer = DBSCAN(
        eps=threshold,
        min_samples=min_samples,
        metric="precomputed",
    )
    labels = clusterer.fit_predict(dist)
    logging.info(
        "DBSCAN produced %d clusters (noise=%d)",
        len(set(l for l in labels if l >= 0)),
        list(labels).count(-1),
    )
    return labels.tolist()

