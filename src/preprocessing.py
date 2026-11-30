"""Preprocessing for the MovieLens 10M near-cold-start benchmark.

Implements docs/experimental_protocol.md ("Data and cohorts") and writes the
CSVs described in docs/interfaces.md into data/processed/.

Hash rule: sort by the raw SHA-256 digest of the UTF-8 text
``seed|stage|part1|part2|...``; ties break by ascending numeric ID.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---- Protocol constants (keep in sync with configs/experiment.json) ---------
SEED = 42
TRAIN_PCT, VAL_PCT = 70, 15          # remaining 15% is test
RESERVED = 20                        # first 20 ratings of each held-out user
HISTORY_SIZES = (3, 5, 10, 20)
N_POS, N_NEG = 10, 20                # candidates per user
POS_THRESHOLD = 4.0                  # rating >= 4 is relevant
COHORT_SIZES = {"validation": 100, "test": 500}
SPLITS = ("validation", "test")


# ---- Hashing ----------------------------------------------------------------
def _fmt(part) -> str:
    """Base-10 integers without leading zeros; everything else as str."""
    if isinstance(part, (int, np.integer)) and not isinstance(part, bool):
        return str(int(part))
    return str(part)


def hkey(stage: str, *parts, seed: int = SEED) -> bytes:
    text = "|".join([_fmt(seed), stage, *[_fmt(p) for p in parts]])
    return hashlib.sha256(text.encode("utf-8")).digest()


def hash_sort(ids, stage: str, *prefix, seed: int = SEED) -> list[int]:
    """Sort numeric ids by hash(stage, *prefix, id); ties by ascending id.

    The id is always the LAST hashed part, e.g.
    hash_sort(movies, "positive", split, user_id) hashes
    ``seed|positive|split|user_id|movie_id``.
    """
    ids = [int(i) for i in ids]
    return sorted(ids, key=lambda i: (hkey(stage, *prefix, i, seed=seed), i))


# ---- Loading and cleaning ---------------------------------------------------
# Supported raw layouts, checked in order. The project uses MovieLens 10M
# (ratings.dat + movies.dat, "::" separated; the Kaggle mirror
# amirmotefaker/movielens-10m-dataset-latest-version has the same files).
RAW_LAYOUTS = [
    ("ratings.dat", "movies.dat", "dat"),   # MovieLens 10M (GroupLens / Kaggle mirror)
    ("ratings.csv", "movies.csv", "csv"),   # CSV fallback
    ("rating.csv", "movie.csv", "csv"),     # CSV fallback (Kaggle 20M naming)
]
_UNIX_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _to_unix_seconds(col: pd.Series) -> pd.Series:
    """Timestamps -> integer Unix seconds. Kaggle's 20M file stores them as
    'YYYY-MM-DD HH:MM:SS' strings (UTC); GroupLens files store integers."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().all():
        return num.astype("int64")
    try:
        dt = pd.to_datetime(col, format="%Y-%m-%d %H:%M:%S", utc=True)
    except (ValueError, TypeError):
        dt = pd.to_datetime(col, utc=True)
    return ((dt - _UNIX_EPOCH) // pd.Timedelta(seconds=1)).astype("int64")


def _read_ratings_csv(path: Path) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(
        path, usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": "int64", "movieId": "int64", "rating": "float64",
               "timestamp": "string"},
        chunksize=2_000_000,
    ):
        chunk["timestamp"] = _to_unix_seconds(chunk["timestamp"])
        chunks.append(chunk.rename(columns={"userId": "user_id", "movieId": "movie_id"}))
    return pd.concat(chunks, ignore_index=True)


def _read_movies_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            m = pd.read_csv(path, usecols=["movieId", "title", "genres"], encoding=enc,
                            dtype={"movieId": "int64"})
            return m.rename(columns={"movieId": "movie_id"})
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def _read_dat(ratings_path: Path, movies_path: Path):
    # MovieLens 10M ("::" separated; UTF-8 per the GroupLens README).
    ratings = pd.read_csv(
        ratings_path, sep=":", header=None, usecols=[0, 2, 4, 6],
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": "int64", "movie_id": "int64",
               "rating": "float64", "timestamp": "int64"})
    movies = None
    for enc in ("utf-8", "latin-1"):
        try:
            movies = pd.read_csv(movies_path, sep="::", engine="python", header=None,
                                 names=["movie_id", "title", "genres"], encoding=enc,
                                 dtype={"movie_id": "int64"})
            break
        except UnicodeDecodeError:
            continue
    return ratings, movies


def _find(raw_dir: Path, name: str) -> Path | None:
    """File directly in raw_dir, else anywhere below it (e.g. an unzipped ml-10M100K/ folder)."""
    direct = raw_dir / name
    if direct.exists():
        return direct
    hits = sorted(raw_dir.rglob(name))
    return hits[0] if hits else None


def load_raw(raw_dir: str | Path = "data/raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens ratings/movies from ``raw_dir`` (see RAW_LAYOUTS).

    Returns (ratings[user_id, movie_id, rating, timestamp(unix s)],
             movies[movie_id, title, genres]).
    """
    raw_dir = Path(raw_dir)
    for r_name, m_name, kind in RAW_LAYOUTS:
        r_path, m_path = _find(raw_dir, r_name), _find(raw_dir, m_name)
        if r_path is not None and m_path is not None:
            if kind == "csv":
                return _read_ratings_csv(r_path), _read_movies_csv(m_path)
            return _read_dat(r_path, m_path)
    raise FileNotFoundError(
        f"No MovieLens files found in {raw_dir}. Download MovieLens 20M from Kaggle "
        "(grouplens/movielens-20m-dataset) and place rating.csv and movie.csv in "
        "data/raw/ (the notebook has an optional kagglehub download cell)."
    )


def clean_and_sort(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Reject duplicates / missing metadata, then sort by (user, timestamp, movie)."""
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Duplicate user-movie ratings found.")
    if movies["movie_id"].duplicated().any():
        raise ValueError("Duplicate movie ids in movies file.")
    if movies[["title", "genres"]].isna().any().any():
        raise ValueError("Missing title/genres metadata.")
    missing = set(ratings["movie_id"].unique()) - set(movies["movie_id"])
    if missing:
        raise ValueError(f"{len(missing)} rated movies have no metadata.")
    return (ratings.sort_values(["user_id", "timestamp", "movie_id"])
            .reset_index(drop=True))


# ---- Splitting --------------------------------------------------------------
def split_users(ratings: pd.DataFrame, seed: int = SEED) -> dict[str, list[int]]:
    """Hash-order users; first floor(70% N) train, next floor(15% N) val, rest test."""
    ordered = hash_sort(ratings["user_id"].unique(), "split", seed=seed)
    n = len(ordered)
    n_train, n_val = n * TRAIN_PCT // 100, n * VAL_PCT // 100  # integer floor
    return {
        "train": ordered[:n_train],
        "validation": ordered[n_train:n_train + n_val],
        "test": ordered[n_train + n_val:],
    }


# ---- Held-out cohorts, histories, candidates --------------------------------
def build_holdout(ratings: pd.DataFrame, user_ids, catalog: set[int], split: str,
                  cohort_size: int, seed: int = SEED) -> dict:
    """Build histories, candidates and labels for one held-out split."""
    held = ratings[ratings["user_id"].isin(set(user_ids))].copy()
    held["history_position"] = held.groupby("user_id").cumcount() + 1

    history = held[held["history_position"] <= RESERVED]
    # Later ratings: not part of the reserved history (a movie cannot be rated
    # twice, so this also excludes every history movie) and inside the CF catalog.
    later = held[(held["history_position"] > RESERVED) & held["movie_id"].isin(catalog)]

    is_pos = later["rating"] >= POS_THRESHOLD
    counts = pd.DataFrame({
        "n_pos": later[is_pos].groupby("user_id").size(),
        "n_neg": later[~is_pos].groupby("user_id").size(),
    }).fillna(0)
    full_history = history.groupby("user_id").size()
    full_history = set(full_history[full_history == RESERVED].index)
    eligible = [int(u) for u in counts.index[(counts["n_pos"] >= N_POS)
                                             & (counts["n_neg"] >= N_NEG)]
                if u in full_history]

    cohort = hash_sort(eligible, "cohort", split, seed=seed)[:cohort_size]
    cohort_set = set(cohort)

    cand_rows, label_rows = [], []
    sub = later[later["user_id"].isin(cohort_set)]
    for uid, g in sub.groupby("user_id", sort=True):
        uid = int(uid)
        rating_of = {int(m): float(r) for m, r in zip(g["movie_id"], g["rating"])}
        pos = [m for m, r in rating_of.items() if r >= POS_THRESHOLD]
        neg = [m for m, r in rating_of.items() if r < POS_THRESHOLD]
        chosen = (hash_sort(pos, "positive", split, uid, seed=seed)[:N_POS]
                  + hash_sort(neg, "negative", split, uid, seed=seed)[:N_NEG])
        for m in hash_sort(chosen, "candidate_order", split, uid, seed=seed):
            cand_rows.append((uid, m))
            label_rows.append((uid, m, rating_of[m]))

    histories = (history[history["user_id"].isin(cohort_set)]
                 [["user_id", "movie_id", "rating", "history_position"]]
                 .sort_values(["user_id", "history_position"]).reset_index(drop=True))
    return {
        "histories": histories,
        "candidates": pd.DataFrame(cand_rows, columns=["user_id", "movie_id"]),
        "labels": pd.DataFrame(label_rows, columns=["user_id", "movie_id", "rating"]),
        "n_users": len(set(user_ids)),
        "n_eligible": len(eligible),
        "cohort": cohort,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_processed(raw_dir="data/raw", out_dir="data/processed", seed: int = SEED,
                    cohort_sizes: dict | None = None) -> dict:
    """Run the whole data pipeline and write the shared CSVs. Returns a summary."""
    cohort_sizes = cohort_sizes or COHORT_SIZES
    ratings, movies = load_raw(raw_dir)
    ratings = clean_and_sort(ratings, movies)

    users = split_users(ratings, seed)
    train = ratings[ratings["user_id"].isin(set(users["train"]))]
    catalog = set(train["movie_id"].unique())

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    movies.sort_values("movie_id")[["movie_id", "title", "genres"]] \
          .to_csv(out / "movies.csv", index=False, encoding="utf-8")
    train[["user_id", "movie_id", "rating", "timestamp"]] \
        .to_csv(out / "train_ratings.csv", index=False, encoding="utf-8")

    summary = {
        "seed": seed,
        "n_ratings": int(len(ratings)), "n_users": int(ratings["user_id"].nunique()),
        "n_movies": int(movies["movie_id"].nunique()),
        "n_train_users": len(users["train"]), "n_train_ratings": int(len(train)),
        "catalog_size": len(catalog),
    }
    cohorts = {}
    for split in SPLITS:
        res = build_holdout(ratings, users[split], catalog, split,
                            cohort_sizes[split], seed)
        for name in ("histories", "candidates", "labels"):
            res[name].to_csv(out / f"{split}_{name}.csv", index=False, encoding="utf-8")
        summary[f"n_{split}_users"] = res["n_users"]
        summary[f"n_{split}_eligible"] = res["n_eligible"]
        summary[f"n_{split}_cohort"] = len(res["cohort"])
        cohorts[split] = sorted(res["cohort"])

    manifest = dict(summary)
    manifest["cohort_sizes"] = cohort_sizes
    manifest["cohort_user_ids"] = cohorts
    manifest["file_sha256"] = {p.name: _sha256_file(p) for p in sorted(out.glob("*.csv"))}
    with open(out / "preprocessing_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return summary


# ---- Validation of the written files ----------------------------------------
def validate_processed(out_dir="data/processed") -> None:
    """Raise AssertionError if the processed CSVs violate the protocol."""
    out = Path(out_dir)
    movies = pd.read_csv(out / "movies.csv")
    train = pd.read_csv(out / "train_ratings.csv")
    catalog = set(train["movie_id"])
    train_users = set(train["user_id"])
    assert movies["movie_id"].is_unique and movies["movie_id"].is_monotonic_increasing
    assert not train.duplicated(["user_id", "movie_id"]).any()

    seen_users = set()
    for split in SPLITS:
        h = pd.read_csv(out / f"{split}_histories.csv")
        c = pd.read_csv(out / f"{split}_candidates.csv")
        l = pd.read_csv(out / f"{split}_labels.csv")
        users = set(h["user_id"])
        assert users == set(c["user_id"]) == set(l["user_id"]), f"{split}: user mismatch"
        assert not users & train_users, f"{split}: leaks into train"
        assert not users & seen_users, "validation/test overlap"
        seen_users |= users
        assert list(h["user_id"]) == sorted(h["user_id"])
        assert list(c["user_id"]) == sorted(c["user_id"])
        assert (c[["user_id", "movie_id"]].values == l[["user_id", "movie_id"]].values).all()
        assert not c.duplicated().any()
        for uid, g in h.groupby("user_id"):
            assert list(g["history_position"]) == list(range(1, RESERVED + 1)), uid
        hist_movies = h.groupby("user_id")["movie_id"].apply(set)
        for uid, g in l.groupby("user_id"):
            assert len(g) == N_POS + N_NEG, f"{split} user {uid}: {len(g)} candidates"
            assert int((g["rating"] >= POS_THRESHOLD).sum()) == N_POS
            assert not set(g["movie_id"]) & hist_movies[uid], "candidate in history"
            assert set(g["movie_id"]) <= catalog, "candidate outside CF catalog"
    print("validate_processed: all checks passed")
