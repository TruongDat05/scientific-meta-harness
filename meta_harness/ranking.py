"""Deterministic SEARCH ranking, quality improvement, and Pareto selection.

Freeze uses the same total order as SEARCH, including every tie-break.
"""

from __future__ import annotations

def rank_key(candidate: dict) -> tuple:
    """Deterministic total order tuple for a ranked candidate dict."""
    metrics = candidate["metrics"]
    p95 = metrics.get("context_stats", {}).get("p95", 0.0)
    mean = metrics.get("context_stats", {}).get("mean", 0.0)
    return (
        -float(metrics["macro_f1"]),
        -float(metrics["accuracy"]),
        float(mean),
        float(p95),
        candidate["source_sha256"],
        candidate["candidate_id"],
    )


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """Return candidates sorted by the frozen total order, with rank assigned."""
    eligible = [
        candidate for candidate in candidates
        if candidate.get("eligible") and candidate.get("metrics") is not None
    ]
    ordered = sorted(eligible, key=rank_key)
    for rank, candidate in enumerate(ordered, start=1):
        candidate["rank"] = rank
    return ordered


PARETO_AXES = [
    ("macro_f1", max),
    ("accuracy", max),
    ("mean_context_chars", min),
    ("p95_context_chars", min),
]


def _dominates(other: dict, candidate: dict) -> bool:
    """Require no worse values on every axis and a strict gain on one."""
    strictly_better = False
    for axis, direction in PARETO_AXES:
        current, alternative = candidate[axis], other[axis]
        if direction is max:
            if alternative < current:
                return False
            if alternative > current:
                strictly_better = True
        else:
            if alternative > current:
                return False
            if alternative < current:
                strictly_better = True
    return strictly_better


def pareto_frontier(candidates: list[dict]) -> list[dict]:
    """Non-dominated subset along the four Pareto axes."""
    frontier = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            if _dominates(other, cand):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(key=lambda c: (-c["macro_f1"], c["mean_context_chars"], c["candidate_id"]))
    return frontier


def improves_quality(best: dict | None, candidate: dict) -> bool:
    """Macro-F1 improvement, or Accuracy improvement at equal Macro-F1."""
    if best is None:
        return True
    best_metrics = best["metrics"]
    metrics = candidate["metrics"]
    if metrics["macro_f1"] > best_metrics["macro_f1"]:
        return True
    return (metrics["macro_f1"] == best_metrics["macro_f1"]
            and metrics["accuracy"] > best_metrics["accuracy"])


def ranked_pareto_frontier(ranking: list[dict]) -> list[dict]:
    """Project ranked metrics onto the four Pareto axes."""
    points = []
    for candidate in ranking:
        metrics = candidate.get("metrics")
        if not isinstance(metrics, dict) or "macro_f1" not in metrics:
            continue
        points.append(
            {
                "candidate_id": candidate["candidate_id"],
                "macro_f1": metrics["macro_f1"],
                "accuracy": metrics["accuracy"],
                "mean_context_chars": metrics["context_stats"]["mean"],
                "p95_context_chars": metrics["context_stats"]["p95"],
            }
        )
    return pareto_frontier(points)

