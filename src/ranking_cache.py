
"""Persistent, content-addressed ranking cache."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3

from pathlib import Path

from src.evaluation import validate_ranking


CACHE_VERSION = 1


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def fingerprint(value):
    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def case_key(case, model_id, model_fingerprint):
    return fingerprint({
        "cache_version": CACHE_VERSION,
        "model": model_id,
        "model_fingerprint": model_fingerprint,
        "split": case.split,
        "user_id": case.user_id,
        "history_size": case.history_size,
        "history": case.history,
        "candidates": case.candidates,
    })


def validate_entry(entry, case, model_id):
    expected = {
        "split": case.split,
        "user_id": case.user_id,
        "model": model_id,
        "history_size": case.history_size,
    }

    ranking = entry["ranking"]
    timing = entry["timing"]
    attempts = entry["attempts"]

    for row in [ranking, timing, *attempts]:
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError("Cached result key mismatch.")

    validate_ranking(
        ranking["ranked_ids"],
        case.candidates,
    )

    elapsed = timing["inference_time_seconds"]

    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
        or not math.isfinite(elapsed)
        or elapsed < 0
    ):
        raise ValueError("Invalid cached latency.")

    valid = ranking["valid_response"]
    fallback = ranking["fallback_source"]

    if type(valid) is not bool:
        raise ValueError("Invalid cached validity flag.")

    if model_id == "llm":
        expected_fallback = None if valid else "popularity"

        if fallback != expected_fallback:
            raise ValueError("Invalid cached fallback.")

        if not attempts:
            raise ValueError("Missing LLM attempts.")

        if [a["attempt"] for a in attempts] != list(
            range(1, len(attempts) + 1)
        ):
            raise ValueError("Invalid attempt numbering.")

        allowed = {
            "valid",
            "invalid_json",
            "invalid_ranking",
            "timeout",
            "provider_error",
        }

        statuses = [a["status"] for a in attempts]

        if any(s not in allowed for s in statuses):
            raise ValueError("Invalid attempt status.")

        if valid != (statuses[-1] == "valid"):
            raise ValueError("Inconsistent attempt outcome.")

        if "valid" in statuses[:-1]:
            raise ValueError("Unexpected attempts after success.")

    else:
        if not valid or fallback is not None or attempts:
            raise ValueError("Invalid baseline metadata.")

    return ranking, timing, attempts


class RankingCache:

    def __init__(self, path, *, read_only=False):
        path = Path(path)
        if read_only:
            self.connection = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30,
            )
            return
        path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(
            path,
            timeout=30,
        )

        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS rankings (
                cache_key TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.connection.commit()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.connection.close()

    def get(self, case, model_id, model_fingerprint):
        key = case_key(
            case,
            model_id,
            model_fingerprint,
        )

        row = self.connection.execute(
            "SELECT payload FROM rankings WHERE cache_key = ?",
            (key,),
        ).fetchone()

        if row is None:
            return None

        entry = json.loads(row[0])

        return validate_entry(entry, case, model_id)

    def put(
        self,
        case,
        model_id,
        model_fingerprint,
        ranking,
        timing,
        attempts,
    ):
        key = case_key(
            case,
            model_id,
            model_fingerprint,
        )

        entry = {
            "ranking": ranking,
            "timing": timing,
            "attempts": attempts,
        }

        validate_entry(entry, case, model_id)

        with self.connection:
            self.connection.execute(
                """
                INSERT INTO rankings (cache_key, payload)
                VALUES (?, ?)
                ON CONFLICT(cache_key) DO NOTHING
                """,
                (key, canonical_json(entry)),
            )

    def count(self):
        return self.connection.execute(
            "SELECT COUNT(*) FROM rankings"
        ).fetchone()[0]
