"""Metrics, run loop, paired bootstrap and latency summaries.

Follows docs/experimental_protocol.md ("Evaluation") and docs/interfaces.md
("Ranking and scoring", "Run artifacts").
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.dataset import Case, relevant_ids


# ---- Metrics (binary relevance) ---------------------------------------------
def ndcg_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(ranked_ids[:k])
              if m in relevant_ids)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_ids), k)))
    return dcg / ideal


def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def validate_ranking(ranked, candidates) -> list[int]:
    """Every candidate exactly once; real ints only (no bools). Raises on violation."""
    if not isinstance(ranked, list):
        raise ValueError("ranking must be a list")
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in ranked):
        raise ValueError("ranking must contain integers only")
    ranked = [int(x) for x in ranked]
    if len(ranked) != len(candidates) or len(set(ranked)) != len(ranked):
        raise ValueError("ranking has duplicates or omissions")
    if set(ranked) != set(candidates):
        raise ValueError("ranking contains unknown ids or omits candidates")
    return ranked


# ---- Run loop ----------------------------------------------------------------
def run_model(ranker, cases: list[Case], model_id: str, labels: dict, k: int = 10):
    """Rank every case with ``ranker`` and score it. Non-LLM models only: any
    invalid output raises (protocol: halt on non-LLM invalid outputs).

    Rankers with a ``set_case(split, user_id)`` method get case context bound first
    (used by the random ranker). Returns (metrics_df, rankings_list).
    """
    rows, rankings = [], []
    for c in cases:
        if hasattr(ranker, "set_case"):
            ranker.set_case(c.split, c.user_id)
        t0 = perf_counter()
        ranked = ranker.rank(c.history_copy(), c.candidates_copy())
        elapsed = perf_counter() - t0
        ranked = validate_ranking(ranked, c.candidates)
        rel = relevant_ids(labels, c.user_id)
        rows.append({
            "split": c.split, "user_id": c.user_id, "model": model_id,
            "history_size": c.history_size,
            f"ndcg_at_{k}": ndcg_at_k(ranked, rel, k),
            f"recall_at_{k}": recall_at_k(ranked, rel, k),
            "inference_time_seconds": elapsed, "valid_response": True,
        })
        rankings.append({
            "split": c.split, "user_id": c.user_id, "model": model_id,
            "history_size": c.history_size, "ranked_ids": ranked,
            "valid_response": True, "fallback_source": None,
        })
    return pd.DataFrame(rows), rankings


def check_complete(metrics: pd.DataFrame) -> None:
    """No duplicate result keys (split, user_id, model, history_size)."""
    key = ["split", "user_id", "model", "history_size"]
    if metrics.duplicated(key).any():
        raise ValueError("Duplicate result keys in metrics.")


def write_run_artifacts(run_dir, metrics: pd.DataFrame, rankings: list[dict]) -> None:
    """Write metrics.csv (lowercase booleans) and rankings.jsonl to results/<run_id>/."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_complete(metrics)
    m = metrics.copy()
    m["valid_response"] = m["valid_response"].map({True: "true", False: "false"})
    m.to_csv(run_dir / "metrics.csv", index=False)
    with open(run_dir / "rankings.jsonl", "w", encoding="utf-8") as f:
        for r in rankings:
            f.write(json.dumps(r) + "\n")


# ---- Aggregation --------------------------------------------------------------
def common_cohort(metrics: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Keep only (user, history_size) cases that every listed model has scored."""
    sub = metrics[metrics["model"].isin(models)]
    n = sub.groupby(["split", "user_id", "history_size"])["model"].nunique()
    keep = n[n == len(models)].index
    idx = sub.set_index(["split", "user_id", "history_size"]).index.isin(keep)
    return sub[idx]


def summarize(metrics: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Mean NDCG@k / Recall@k per model and history size, with cohort sizes."""
    cols = {f"ndcg_at_{k}": "mean", f"recall_at_{k}": "mean", "user_id": "nunique"}
    out = (metrics.groupby(["model", "history_size"]).agg(cols)
           .rename(columns={"user_id": "n_users"}).reset_index())
    return out


def latency_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Serial wall-clock latency per model and history size: mean, median, p95."""
    g = metrics.groupby(["model", "history_size"])["inference_time_seconds"]
    return g.agg(mean="mean", median="median",
                 p95=lambda s: float(np.quantile(s, 0.95, method="linear"))).reset_index()


# ---- Paired bootstrap -----------------------------------------------------------
def paired_bootstrap_ci(diffs, seed: int, n_boot: int = 2000, alpha: float = 0.05):
    """95% percentile interval of the mean paired difference.

    ``diffs`` must already be ordered by ascending user id. A fresh
    ``Generator(PCG64(seed))`` is used per comparison; ``n_boot`` resamples of
    cohort size with replacement; linear-interpolated quantiles.
    """
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2], method="linear")
    return float(diffs.mean()), float(lo), float(hi)


def compare_models(metrics: pd.DataFrame, model_a: str, model_b: str,
                   metric: str = "ndcg_at_10", history_size: int | None = None,
                   seed: int = 42) -> dict:
    """Paired mean difference (a - b) with bootstrap CI over users.

    ``history_size=None`` gives the pooled comparison: differences are averaged
    within user across history sizes first.
    """
    sub = common_cohort(metrics, [model_a, model_b])
    if history_size is not None:
        sub = sub[sub["history_size"] == history_size]
    wide = sub.pivot_table(index=["user_id", "history_size"], columns="model",
                           values=metric)
    wide["diff"] = wide[model_a] - wide[model_b]
    per_user = wide["diff"].groupby(level="user_id").mean().sort_index()
    mean, lo, hi = paired_bootstrap_ci(per_user.values, seed)
    return {"a": model_a, "b": model_b, "metric": metric,
            "history_size": history_size if history_size is not None else "pooled",
            "n_users": len(per_user), "mean_diff": mean, "ci_low": lo, "ci_high": hi}
