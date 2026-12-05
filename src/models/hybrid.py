"""Rank fusion and user-grouped validation weight selection."""

from collections import Counter
from math import fsum
from time import perf_counter

from src.dataset import relevant_ids
from src.evaluation import ndcg_at_k, validate_ranking
from src.preprocessing import hash_sort


WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
HYBRIDS = ("hybrid", "hybrid_static")


def fuse_rankings(cf_ids, jev_ids, weight):
    """Fuse complete parent permutations using quarter-step integer scores."""
    if weight not in WEIGHT_GRID:
        raise ValueError("Fusion weight must be on the quarter-step grid.")
    if jev_ids is None:
        return list(cf_ids)
    jev_ids = validate_ranking(jev_ids, cf_ids)
    jev_positions = {movie: rank for rank, movie in enumerate(jev_ids)}
    quarters = int(4 * weight)
    scores = {
        movie: (4 - quarters) * rank + quarters * jev_positions[movie]
        for rank, movie in enumerate(cf_ids)
    }
    return sorted(scores, key=lambda movie: (scores[movie], movie))


def fit_weights(parents, labels, user_ids, history_sizes, seed, folds):
    """Return OOF schedules and diagnostics, plus the full-validation refit."""
    if not 2 <= folds <= len(user_ids):
        raise ValueError("Insufficient validation users for cross-validation.")
    order = hash_sort(user_ids, "fusion-fold", "validation", seed=seed)
    fold_by_user = {user: i % folds for i, user in enumerate(order)}
    scores = {}
    for user in order:
        relevant = relevant_ids(labels, user)
        for size in history_sizes:
            cf, jev = parents["validation", user, size]
            scores[user, size] = {
                weight: ndcg_at_k(fuse_rankings(cf, jev, weight), relevant, 10)
                for weight in WEIGHT_GRID
            }

    def select(users):
        curves = {
            size: {
                weight: fsum(scores[user, size][weight] for user in users) / len(users)
                for weight in WEIGHT_GRID
            }
            for size in history_sizes
        }
        pooled = {
            weight: fsum(curve[weight] for curve in curves.values()) / len(curves)
            for weight in WEIGHT_GRID
        }
        return {
            "adaptive": {size: max(WEIGHT_GRID, key=curve.__getitem__)
                         for size, curve in curves.items()},
            "static": max(WEIGHT_GRID, key=pooled.__getitem__),
            "ndcg_at_10_curves": {"by_history": curves, "pooled": pooled},
        }

    fold_results = []
    oof = {}
    for fold in range(folds):
        held_out = [user for user in order if fold_by_user[user] == fold]
        fit = select([user for user in order if fold_by_user[user] != fold])
        fold_results.append({"fold": fold, "held_out_users": held_out, **fit})
        oof.update(dict.fromkeys(held_out, fit))

    stability = {
        "adaptive": {size: dict(Counter(fit["adaptive"][size] for fit in fold_results))
                     for size in history_sizes},
        "static": dict(Counter(fit["static"] for fit in fold_results)),
    }
    return oof, {
        "folds": fold_results,
        "selection_counts": stability,
        "refit": select(order),
        "out_of_fold_grid_ndcg_at_10": {
            size: {weight: fsum(scores[user, size][weight] for user in order) / len(order)
                   for weight in WEIGHT_GRID}
            for size in history_sizes
        },
    }


def hybrid_results(rankings, timings, parents, models, schedule):
    """Derive both hybrids from parent results and record local fusion timing."""
    parent_times = {
        (row["split"], row["user_id"], row["history_size"], row["model"]):
        row["inference_time_seconds"] for row in timings
    }
    costs = []
    for (split, user, size), (cf, jev) in parents.items():
        fit = schedule[user]
        for model in models:
            weight = fit["adaptive"][size] if model == "hybrid" else fit["static"]
            start = perf_counter()
            ranked = fuse_rankings(cf, jev, weight)
            elapsed = perf_counter() - start
            key = dict(split=split, user_id=user, history_size=size, model=model)
            rankings.append({
                **key, "ranked_ids": ranked, "jev_weight": weight,
                "valid_response": jev is not None,
                "fallback_source": "cf" if jev is None else None,
            })
            serial = (parent_times[split, user, size, "cf"]
                      + parent_times[split, user, size, "llm"] + elapsed)
            timings.append({**key, "inference_time_seconds": serial})
            costs.append({**key, "fusion_time_seconds": elapsed})
    return costs
