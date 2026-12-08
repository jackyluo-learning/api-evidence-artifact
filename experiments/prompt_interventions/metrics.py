"""Prespecified metrics on the SAME frozen attention-output vector pair.

Float64 reduction avoids avoidable cancellation in near-identical FP32 vectors;
it does not change or improve the precision of the original model forward pass.
"""
from __future__ import annotations

import numpy as np


def vector_metrics(current, reference) -> dict[str, float | None]:
    x = np.asarray(current, dtype=np.float64).reshape(-1)
    a = np.asarray(reference, dtype=np.float64).reshape(-1)
    if x.shape != a.shape or x.size < 2 or not (np.isfinite(x).all() and np.isfinite(a).all()):
        raise ValueError("Expected matching finite vectors")
    nx, na = np.linalg.norm(x), np.linalg.norm(a)
    if nx == 0 or na == 0:
        raise ValueError("Cosine and reference-relative distances require nonzero vectors")
    xc, ac = x - x.mean(), a - a.mean()
    centered_norm = np.linalg.norm(xc) * np.linalg.norm(ac)
    d2 = float(np.linalg.norm(x - a) / na)
    d1 = float(np.abs(x - a).sum() / np.abs(a).sum())
    return {
        "cosine_fp64": float(np.dot(x, a) / (nx * na)),
        "pearson": float(np.dot(xc, ac) / centered_norm) if centered_norm > 0 else None,
        "relative_l2": d2,
        "relative_l1": d1,
        "relative_l2_similarity": 1.0 / (1.0 + d2),
        "relative_l1_similarity": 1.0 / (1.0 + d1),
        "reference_l2_norm": float(na),
        "current_l2_norm": float(nx),
        "norm_ratio": float(nx / na),
    }
