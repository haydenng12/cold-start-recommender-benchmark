
"""Experiment orchestration for cold-start recommendation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys

from datetime import datetime, timezone
from getpass import getpass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import os
import pandas as pd
from tqdm import tqdm

from src.dataset import (
    build_cases,
    cohort_order,
    load_movies,
    load_train_ratings,
    load_labels,
    relevant_ids,
)

from src.evaluation import (
    validate_ranking,
    ndcg_at_k,
    recall_at_k,
    write_run_artifacts,
    summarize,
    latency_summary,
)

from src.models.random_ranker import RandomRanker
from src.models.popularity import PopularityRanker
from src.models.llm_ranker import (
    JevRanker,
    SCORE_PROMPT,
    RUBRIC,
    USD_PER_MILLION,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.json"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SUPPORTED_MODELS = ("random", "popularity", "llm")


# --------------------------------------------------
# Configuration and case selection
# --------------------------------------------------

def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def select_cases(config, phase):
    split = "validation"

    if phase == "smoke":
        n_users = 1
        history_sizes = [config["pilot_history_size"]]

    elif phase == "pilot":
        n_users = config["pilot_users"]
        history_sizes = [config["pilot_history_size"]]

    elif phase == "validation":
        n_users = config["validation_users"]
        history_sizes = config["history_sizes"]

    else:
        raise ValueError(f"Unsupported phase: {phase}")

    user_ids = cohort_order(
        split,
        seed=config["seed"],
        processed_dir=PROCESSED,
    )[:n_users]

    if len(user_ids) != n_users:
        raise ValueError("Insufficient eligible users.")

    cases = []

    for history_size in history_sizes:
        cases.extend(
            build_cases(
                split,
                history_size,
                user_ids=user_ids,
                processed_dir=PROCESSED,
            )
        )

    expected = {
        (split, user_id, size)
        for user_id in user_ids
        for size in history_sizes
    }

    actual = {
        (c.split, c.user_id, c.history_size)
        for c in cases
    }

    if actual != expected or len(cases) != len(expected):
        raise ValueError("Missing or duplicate evaluation cases.")

    for c in cases:
        if len(c.history) != c.history_size:
            raise ValueError("Incorrect history length.")

        if len(c.candidates) != config["candidate_size"]:
            raise ValueError("Incorrect candidate count.")

        if len(set(c.candidates)) != len(c.candidates):
            raise ValueError("Duplicate candidates.")

        history_ids = {r["movie_id"] for r in c.history}

        if len(history_ids) != len(c.history):
            raise ValueError("Duplicate history movies.")

        if history_ids.intersection(c.candidates):
            raise ValueError("History and candidates overlap.")

    return split, user_ids, history_sizes, cases


# --------------------------------------------------
# Reproducibility metadata
# --------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_info():
    def run_git(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=ROOT,
            text=True,
        ).strip()

    return {
        "commit": run_git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(
            run_git("status", "--porcelain")
        ),
    }


def build_manifest(
    config, phase, split, user_ids, history_sizes, models
):
    input_files = [
        "movies.csv",
        "train_ratings.csv",
        f"{split}_histories.csv",
        f"{split}_candidates.csv",
        f"{split}_labels.csv",
    ]

    return {
        "phase": phase,
        "split": split,
        "config": config,
        "models": list(models),
        "cohort_ids": user_ids,
        "history_sizes": history_sizes,
        "input_hashes": {
            name: sha256_file(PROCESSED / name)
            for name in input_files
        },
        "git": git_info(),
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in sorted((ROOT / "src").rglob("*.py"))
        },
        "python": sys.version,
        "dependencies": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "typesafe-sdk",
            ]
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "llm": {
            **config["llm"],
            "prompt": SCORE_PROMPT,
            "rubric": RUBRIC,
            "decoding": "provider defaults",
            "pricing_usd_per_million": USD_PER_MILLION,
        },
    }


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


# --------------------------------------------------
# Ranking execution
# --------------------------------------------------

def execute_ranker(ranker, case, model_id):
    if hasattr(ranker, "set_case"):
        ranker.set_case(case.split, case.user_id)

    history = case.history_copy()
    candidates = case.candidates_copy()

    start = perf_counter()
    ranked = ranker.rank(history, candidates)
    elapsed = perf_counter() - start

    ranked = validate_ranking(ranked, case.candidates)

    key = {
        "split": case.split,
        "user_id": case.user_id,
        "model": model_id,
        "history_size": case.history_size,
    }

    valid_response = True
    fallback_source = None
    attempts = []

    if model_id == "llm":
        valid_response = ranker.valid_response
        fallback_source = ranker.fallback_source

        if type(valid_response) is not bool:
            raise ValueError("Missing LLM validity flag.")

        expected_fallback = (
            None if valid_response else "popularity"
        )

        if fallback_source != expected_fallback:
            raise ValueError("Inconsistent LLM fallback.")

        attempts = [
            {**key, **attempt}
            for attempt in ranker.attempts
        ]

    ranking = {
        **key,
        "ranked_ids": ranked,
        "valid_response": valid_response,
        "fallback_source": fallback_source,
    }

    timing = {
        **key,
        "inference_time_seconds": elapsed,
    }

    return ranking, timing, attempts


def result_key(row):
    return (
        row["split"],
        row["user_id"],
        row["model"],
        row["history_size"],
    )


def validate_complete(rows, cases, models):
    expected = {
        (c.split, c.user_id, model, c.history_size)
        for c in cases
        for model in models
    }

    actual = [result_key(row) for row in rows]

    if len(actual) != len(set(actual)):
        raise ValueError("Duplicate result keys.")

    if set(actual) != expected:
        raise ValueError("Missing or unexpected results.")


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(rankings, timings, labels, k):
    timing_map = {
        result_key(row): row["inference_time_seconds"]
        for row in timings
    }

    rows = []

    for ranking in rankings:
        key = result_key(ranking)
        ranked = ranking["ranked_ids"]
        user_id = ranking["user_id"]

        relevant = relevant_ids(labels, user_id)

        if set(ranked) != set(labels[user_id]):
            raise ValueError("Candidate and label mismatch.")

        rows.append({
            "split": ranking["split"],
            "user_id": user_id,
            "model": ranking["model"],
            "history_size": ranking["history_size"],
            f"ndcg_at_{k}": ndcg_at_k(ranked, relevant, k),
            f"recall_at_{k}": recall_at_k(ranked, relevant, k),
            "inference_time_seconds": timing_map[key],
            "valid_response": ranking["valid_response"],
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def run_experiment(phase, models):
    config = load_config()

    split, user_ids, history_sizes, cases = select_cases(
        config, phase
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_dir = RESULTS / f"{phase}-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest = build_manifest(
        config, phase, split, user_ids, history_sizes, models
    )

    manifest["status"] = "running"
    write_json(run_dir / "run_manifest.json", manifest)

    print(f"Phase: {phase}")
    print(f"Users: {len(user_ids)}")
    print(f"History sizes: {history_sizes}")
    print(f"Cases per model: {len(cases)}")
    print(f"Models: {models}")
    print(f"Output: {run_dir}")

    movies = load_movies(PROCESSED)
    train = load_train_ratings(PROCESSED)

    popularity = PopularityRanker().fit(train)
    del train

    rankers = {
        "random": RandomRanker(seed=config["seed"]),
        "popularity": popularity,
    }

    rankings = []
    timings = []
    attempts = []
    jev = None

    try:
        if "llm" in models:
            settings = config["llm"]

            jev = JevRanker(
                movies=movies,
                popularity_ranker=popularity,
                model=settings["model_id"],
                timeout=settings["timeout_seconds"],
                max_attempts=settings["max_attempts"],
                api_key=(
                    os.getenv("TYPESAFE_API_KEY")
                    or getpass("TypeSafe API key: ")
                ),
            )

            rankers["llm"] = jev

        with tqdm(
            total=len(cases) * len(models),
            desc="Generating rankings",
        ) as progress:

            for case in cases:
                for model_id in models:
                    ranking, timing, logs = execute_ranker(
                        rankers[model_id],
                        case,
                        model_id,
                    )

                    rankings.append(ranking)
                    timings.append(timing)
                    attempts.extend(logs)

                    progress.update(1)

        validate_complete(rankings, cases, models)
        validate_complete(timings, cases, models)

        # Labels are loaded only after inference.
        labels = load_labels(split, PROCESSED)

        for user_id in user_ids:
            if len(relevant_ids(labels, user_id)) != (
                config["positive_candidates"]
            ):
                raise ValueError("Incorrect positive label count.")

        metrics = evaluate(
            rankings,
            timings,
            labels,
            config["evaluation_k"],
        )

        validate_complete(
            metrics.to_dict("records"), cases, models
        )

        write_run_artifacts(run_dir, metrics, rankings)

        write_jsonl(
            run_dir / "llm_attempts.jsonl",
            attempts,
        )

        summary = summarize(metrics, config["evaluation_k"])
        latency = latency_summary(metrics)

        summary.to_csv(run_dir / "summary.csv", index=False)
        latency.to_csv(run_dir / "latency.csv", index=False)

        resolved_models = sorted({
            a["resolved_model"]
            for a in attempts
            if a.get("resolved_model") is not None
        })

        if any(
            model != config["llm"]["model_id"]
            for model in resolved_models
        ):
            raise ValueError("Unexpected resolved LLM model.")

        manifest["resolved_llm_models"] = resolved_models
        manifest["status"] = "complete"

        write_json(run_dir / "run_manifest.json", manifest)

        print("\nRanking performance:")
        print(summary.to_string(index=False))

        print("\nInference latency (seconds):")
        print(latency.to_string(index=False))

        if "llm" in models:
            llm_rows = metrics[metrics["model"] == "llm"]

            print("\nLLM valid response rate:")
            print(llm_rows["valid_response"].mean())

            costs = [
                a["cost_usd"]
                for a in attempts
                if a.get("cost_usd") is not None
            ]

            print(f"Known API cost: ${sum(costs):.6f}")
            print(f"Cost coverage: {len(costs)}/{len(attempts)}")

        print(f"\nResults saved to {run_dir}")

    except BaseException:
        manifest["status"] = "incomplete"

        write_json(run_dir / "run_manifest.json", manifest)

        write_jsonl(
            run_dir / "partial_rankings.jsonl",
            rankings,
        )

        write_jsonl(
            run_dir / "partial_timings.jsonl",
            timings,
        )

        write_jsonl(
            run_dir / "llm_attempts.jsonl",
            attempts,
        )

        raise

    finally:
        if jev is not None:
            jev.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["smoke", "pilot", "validation"],
        required=True,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(SUPPORTED_MODELS),
    )

    args = parser.parse_args()

    if len(args.models) != len(set(args.models)):
        parser.error("Duplicate model IDs.")

    run_experiment(args.phase, args.models)


if __name__ == "__main__":
    main()
