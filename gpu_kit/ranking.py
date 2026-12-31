"""Shared by the CPU baselines and the portable BioPathNet scorer. Only requires NumPy."""
from __future__ import annotations

import numpy as np


def query_metrics(scores: np.ndarray, positives: np.ndarray) -> dict:
    """Input is one disease's eligible list after removing prior known positives.

    MRR filters the other targets. Recall and AP use the whole list, grouping equal scores.
    """
    scores, positives = np.asarray(scores), np.asarray(positives)
    if scores.ndim != 1 or scores.shape != positives.shape or positives.dtype != bool:
        raise ValueError("expected a score vector and a Boolean mask with the same shape")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if not positives.any():
        raise ValueError("at least one positive required")
    target = scores[positives]
    neg_ge = (~positives).sum() - np.searchsorted(np.sort(scores[~positives]), target)
    pos_ge = len(target) - np.searchsorted(np.sort(target), target)
    end = neg_ge + pos_ge
    ranks = 1 + neg_ge
    return {"ranks": ranks, "mrr": float(np.mean(1.0 / ranks)), "ap": float(np.mean(pos_ge / end)),
            "recall@20": float(np.mean(end <= 20)), "recall@100": float(np.mean(end <= 100))}


def summarize(queries: list[dict]) -> dict:
    if not queries:
        raise ValueError("empty evaluation")
    ranks = np.concatenate([q["ranks"] for q in queries])
    means = {key: float(np.mean([q[key] for q in queries])) for key in ("mrr", "ap", "recall@20", "recall@100")}
    return {"diseases": len(queries), "pairs": len(ranks), "macro_mrr": means.pop("mrr"),
            "pair_mrr": float(np.mean(1.0 / ranks)), **means,
            **{f"hits@{k}": float(np.mean(ranks <= k)) for k in (1, 10, 100)}}
