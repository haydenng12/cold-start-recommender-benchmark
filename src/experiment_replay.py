"""Verify and replay the standalone portion of a completed experiment."""

import csv
import json
from collections import defaultdict

import pandas as pd

from src.ranking_cache import canonical_json


def replay_fingerprints(run_dir, current):
    saved = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if saved["status"] != "complete":
        raise ValueError("Replay requires a completed run.")
    for field in ("phase", "split", "cohort_ids", "history_sizes", "input_hashes", "llm"):
        if canonical_json(saved[field]) != canonical_json(current[field]):
            raise ValueError(f"Replay manifest differs in {field}.")
    for field, value in current["config"].items():
        if saved["config"].get(field) != value:
            raise ValueError(f"Replay config differs in {field}.")
    if "cf" in current and saved["cf"] != current["cf"]:
        raise ValueError("Replay CF model or settings differ.")
    # The historical runner and analysis may differ. Verify the inputs and
    # source used to build cases, and generate rankings.
    source_files = ["src/dataset.py", "src/preprocessing.py"]
    ranker_files = {"cf": "collaborative", "llm": "llm_ranker",
                    "popularity": "popularity", "random": "random_ranker"}
    source_files.extend(f"src/models/{ranker_files[m]}.py" for m in current["models"])
    if "llm" in current["models"]:
        source_files.append("src/models/popularity.py")
    for path in source_files:
        if saved["source_hashes"].get(path) != current["source_hashes"][path]:
            raise ValueError(f"Replay source differs in {path}.")
    return {model: saved["cache"]["model_fingerprints"][model] for model in current["models"]}


def verify_saved_results(run_dir, rankings, attempts, metrics):
    models = set(metrics["model"])
    key_fields = ["split", "user_id", "model", "history_size"]

    def compare_jsonl(name, actual, fields):
        def key(row):
            return tuple(row[field] for field in fields)

        with (run_dir / name).open(encoding="utf-8") as file:
            expected = [row for row in map(json.loads, file) if row["model"] in models]
        if sorted(expected, key=key) != sorted(actual, key=key):
            raise ValueError(f"Replay differs from {name}.")

    compare_jsonl("rankings.jsonl", rankings, key_fields)
    compare_jsonl("llm_attempts.jsonl", attempts, [*key_fields, "attempt"])
    saved = pd.read_csv(run_dir / "metrics.csv")
    saved = saved.loc[saved["model"].isin(models), metrics.columns]
    pd.testing.assert_frame_equal(
        saved.sort_values(key_fields).reset_index(drop=True),
        metrics.sort_values(key_fields).reset_index(drop=True),
        rtol=1e-12, atol=1e-15,
    )
    return {"exact_ranking_rows": len(rankings), "exact_attempt_rows": len(attempts),
            "metric_rows": len(metrics)}


def saved_entries(run_dir):
    """Read historical rankings, timings and attempts for explicit fallback."""
    def rows(name):
        with (run_dir / name).open(encoding="utf-8") as file:
            return list(map(json.loads, file))

    def key(row):
        return row["split"], int(row["user_id"]), row["model"], int(row["history_size"])

    rankings = rows("rankings.jsonl")
    logs = defaultdict(list)
    for row in rows("llm_attempts.jsonl"):
        logs[key(row)].append(row)
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as file:
        timings = {key(row): float(row["inference_time_seconds"]) for row in csv.DictReader(file)}
    return {
        key(row): {
            "ranking": row,
            "timing": {**{field: row[field] for field in ("split", "user_id", "model", "history_size")},
                       "inference_time_seconds": timings[key(row)]},
            "attempts": logs[key(row)],
        }
        for row in rankings
    }
