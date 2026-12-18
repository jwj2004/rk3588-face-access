"""余弦相似度 1:N 检索 + 阈值/间隔过滤。"""

from __future__ import annotations

from typing import Any

import numpy as np

from configs.config import MATCH


def cosine_similarity_matrix(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.float32).reshape(1, -1)
    g = np.asarray(gallery, dtype=np.float32)
    if g.ndim == 1:
        g = g.reshape(1, -1)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-10)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-10)
    return (q @ g.T).reshape(-1)


def match_1n(
    feature: np.ndarray,
    gallery_features: list[np.ndarray],
    gallery_meta: list[dict[str, Any]],
    threshold: float | None = None,
    margin: float | None = None,
) -> dict[str, Any]:
    threshold = MATCH["threshold"] if threshold is None else threshold
    margin = MATCH["margin"] if margin is None else margin

    if not gallery_features:
        return {
            "matched": False,
            "reason": "empty_gallery",
            "user_id": None,
            "name": None,
            "score": 0.0,
            "second_score": 0.0,
        }

    gallery = np.stack([np.asarray(f, dtype=np.float32).reshape(-1) for f in gallery_features], axis=0)
    scores = cosine_similarity_matrix(feature, gallery)
    order = np.argsort(-scores)
    top1 = int(order[0])
    top2 = int(order[1]) if len(order) > 1 else top1
    s1 = float(scores[top1])
    s2 = float(scores[top2]) if len(order) > 1 else -1.0

    ok = s1 >= threshold and (len(order) == 1 or (s1 - s2) >= margin)
    meta = gallery_meta[top1]
    return {
        "matched": bool(ok),
        "reason": None if ok else ("low_score" if s1 < threshold else "small_margin"),
        "user_id": meta.get("user_id") if ok else None,
        "name": meta.get("name") if ok else None,
        "score": s1,
        "second_score": s2,
        "candidate": meta.get("name"),
    }
