"""Access layer for the processed CSVs in data/processed/ (see docs/interfaces.md).

Models only ever see ``Case`` objects (history + candidates). Labels are loaded
separately and used by evaluation only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.preprocessing import HISTORY_SIZES, POS_THRESHOLD, hash_sort

PROCESSED = Path("data/processed")


@dataclass
class Case:
    split: str
    user_id: int
    history_size: int
    history: list[dict]          # chronological [{"movie_id": int, "rating": float}]
    candidates: list[int]        # file (candidate_order) order

    def history_copy(self) -> list[dict]:
        return [dict(r) for r in self.history]

    def candidates_copy(self) -> list[int]:
        return list(self.candidates)


def _read(split: str, name: str, processed_dir) -> pd.DataFrame:
    return pd.read_csv(Path(processed_dir) / f"{split}_{name}.csv")


def load_movies(processed_dir=PROCESSED) -> pd.DataFrame:
    return pd.read_csv(Path(processed_dir) / "movies.csv")


def load_train_ratings(processed_dir=PROCESSED) -> pd.DataFrame:
    return pd.read_csv(Path(processed_dir) / "train_ratings.csv")


def cohort_user_ids(split: str, processed_dir=PROCESSED) -> list[int]:
    """Cohort users in ascending user-id order (the file order)."""
    return sorted(int(u) for u in _read(split, "histories", processed_dir)["user_id"].unique())


def cohort_order(split: str, seed: int = 42, processed_dir=PROCESSED) -> list[int]:
    """Cohort users in seeded cohort-hash order (first n = pilot users)."""
    return hash_sort(cohort_user_ids(split, processed_dir), "cohort", split, seed=seed)


def pilot_user_ids(split: str = "validation", n: int = 30, seed: int = 42,
                   processed_dir=PROCESSED) -> list[int]:
    return cohort_order(split, seed, processed_dir)[:n]


def build_cases(split: str, history_size: int, user_ids=None,
                processed_dir=PROCESSED) -> list[Case]:
    """One Case per user: first ``history_size`` ratings + the shared candidate pool."""
    if history_size not in HISTORY_SIZES:
        raise ValueError(f"history_size must be one of {HISTORY_SIZES}")
    hist = _read(split, "histories", processed_dir)
    cand = _read(split, "candidates", processed_dir)
    hist_by = {int(u): g.sort_values("history_position") for u, g in hist.groupby("user_id")}
    cand_by = {int(u): [int(m) for m in g["movie_id"]] for u, g in cand.groupby("user_id")}
    users = sorted(hist_by) if user_ids is None else [int(u) for u in user_ids]
    cases = []
    for u in users:
        g = hist_by[u]
        g = g[g["history_position"] <= history_size]
        history = [{"movie_id": int(m), "rating": float(r)}
                   for m, r in zip(g["movie_id"], g["rating"])]
        cases.append(Case(split, u, history_size, history, cand_by[u]))
    return cases


def load_labels(split: str, processed_dir=PROCESSED) -> dict[int, dict[int, float]]:
    """EVALUATOR ONLY: {user_id: {movie_id: rating}}."""
    lab = _read(split, "labels", processed_dir)
    out: dict[int, dict[int, float]] = {}
    for u, m, r in zip(lab["user_id"], lab["movie_id"], lab["rating"]):
        out.setdefault(int(u), {})[int(m)] = float(r)
    return out


def relevant_ids(labels: dict[int, dict[int, float]], user_id: int) -> set[int]:
    return {m for m, r in labels[user_id].items() if r >= POS_THRESHOLD}
