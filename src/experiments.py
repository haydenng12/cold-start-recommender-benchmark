
"""Experiment orchestration for cold-start recommendation."""

from __future__ import annotations

from src.ranking_cache import RankingCache, fingerprint, validate_entry
from src.experiment_report import write_research_outputs
from src.experiment_replay import replay_fingerprints, saved_entries, verify_saved_results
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

import joblib
from src.models.collaborative import CollaborativeFilteringRanker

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
CACHE_PATH = ROOT / ".cache" / "rankings.sqlite3"

SUPPORTED_MODELS = ("random", "popularity", "cf", "llm")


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

    elif phase == "test":
        split = "test"
        n_users = config["test_users"]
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

def load_cf_model(config):
    model_path = ROOT / config["cf"]["model_path"]
    model = joblib.load(model_path)

    if not isinstance(model, CollaborativeFilteringRanker):
        raise TypeError("Unexpected CF model type.")

    if not model.is_fitted:
        raise ValueError("CF model has not been fitted.")

    if model.fold_in_regularization != config["cf"]["fold_in_l2"]:
        raise ValueError("CF fold-in regularization mismatch.")

    return model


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
            path.relative_to(ROOT).as_posix(): sha256_file(path)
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

def model_fingerprints(manifest):
    shared = {
        "input_hashes": manifest["input_hashes"],
        "source_hashes": manifest["source_hashes"],
        "dependencies": manifest["dependencies"],
        "python": manifest["python"],
        "hardware": manifest["hardware"],
        "seed": manifest["config"]["seed"],
    }

    return {
        model: fingerprint({
            **shared,
            "model": model,
            "llm_settings": (
                manifest["llm"] if model == "llm" else None
            ),
            "cf_settings": (
                manifest["cf"] if model == "cf" else None
            ),
        })
        for model in manifest["models"]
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

def run_experiment(phase, models, *, cache_only=False, replay_from=None,
                   allow_api=False, use_saved_on_miss=False):
    cache_only = cache_only or replay_from is not None
    config = load_config()

    split, user_ids, history_sizes, cases = select_cases(
        config, phase
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_dir = RESULTS / f"{phase}-{timestamp}"
    manifest = build_manifest(
        config, phase, split, user_ids, history_sizes, models
    )

    if "cf" in models:
        model_path = ROOT / config["cf"]["model_path"]

        manifest["cf"] = {
            **config["cf"],
            "model_sha256": sha256_file(model_path),
        }

    fingerprints = model_fingerprints(manifest)
    if replay_from is not None:
        fingerprints = replay_fingerprints(replay_from, manifest)
        manifest["replay_from"] = str(replay_from.resolve())
    manifest["cache_only"] = cache_only
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest["status"] = "running"
    write_json(run_dir / "run_manifest.json", manifest)

    print(f"Phase: {phase}")
    print(f"Users: {len(user_ids)}")
    print(f"History sizes: {history_sizes}")
    print(f"Cases per model: {len(cases)}")
    print(f"Models: {models}")
    print(f"Output: {run_dir}")

    rankings = []
    timings = []
    attempts = []
    jev = None
    cache = None

    cache_hits = 0
    cache_misses = 0
    new_attempts = []
    artifact_hits = {}
    artifacts = None

    def init_jev(popularity):
        if not allow_api:
            raise ValueError("Jev cache miss. Use --replay-from for a saved run or --allow-api for live requests.")
        settings = config["llm"]
        return JevRanker(
            movies=load_movies(PROCESSED),
            popularity_ranker=popularity,
            model=settings["model_id"],
            timeout=settings["timeout_seconds"],
            max_attempts=settings["max_attempts"],
            api_key=(
                os.getenv("TYPESAFE_API_KEY")
                or getpass("TypeSafe API key: ")
            ),
        )

    try:
        cache = RankingCache(CACHE_PATH, read_only=cache_only)
        rankers = {}
        if not cache_only:
            train = load_train_ratings(PROCESSED)
            popularity = PopularityRanker().fit(train)
            training_catalog = set(train["movie_id"].unique())
            del train
            rankers = {
                "random": RandomRanker(seed=config["seed"]),
                "popularity": popularity,
            }
            if "cf" in models:
                rankers["cf"] = load_cf_model(config)
                if set(rankers["cf"].movie_factors) != training_catalog:
                    raise ValueError("CF training catalog mismatch.")

        with tqdm(
            total=len(cases) * len(models),
            desc="Generating rankings",
        ) as progress:

            for case in cases:
                for model_id in models:
                    model_fp = fingerprints[model_id]

                    cached = cache.get(
                        case, model_id, model_fp
                    )

                    if cached is not None:
                        ranking, timing, logs = cached
                        cache_hits += 1
                    elif use_saved_on_miss:
                        if artifacts is None:
                            artifacts = saved_entries(replay_from)
                        key = (case.split, case.user_id, model_id, case.history_size)
                        ranking, timing, logs = validate_entry(artifacts[key], case, model_id)
                        artifact_hits[model_id] = artifact_hits.get(model_id, 0) + 1
                        cache_misses += 1
                    else:
                        if cache_only:
                            raise ValueError(f"Cache miss for {model_id}, {case.split} user "
                                             f"{case.user_id}, history {case.history_size}.")
                        if model_id == "llm" and jev is None:
                            jev = init_jev(popularity)
                            rankers["llm"] = jev
                        ranking, timing, logs = execute_ranker(
                            rankers[model_id],
                            case,
                            model_id,
                        )

                        cache.put(
                            case,
                            model_id,
                            model_fp,
                            ranking,
                            timing,
                            logs,
                        )

                        cache_misses += 1
                        new_attempts.extend(logs)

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

        if replay_from is not None:
            manifest["replay_verification"] = verify_saved_results(
                replay_from, rankings, attempts, metrics,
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
        manifest["cache"] = {
            "hits": cache_hits,
            "misses": cache_misses,
            "model_fingerprints": fingerprints,
            "saved_artifact_rows_by_model": artifact_hits,
            "new_api_attempts": len(new_attempts),
            "new_known_api_cost_usd": sum(
                a["cost_usd"]
                for a in new_attempts
                if a.get("cost_usd") is not None
            ),
        }
        if phase in {"validation", "test"}:
            write_research_outputs(run_dir, metrics, attempts, config)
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

        print(f"\nCache hits: {cache_hits}")
        print(f"Cache misses: {cache_misses}")
        if artifact_hits:
            print(f"Saved artifact rows used: {artifact_hits}")
        print(f"New API attempts: {len(new_attempts)}")
        print(
            f"New known API cost: "
            f"${manifest['cache']['new_known_api_cost_usd']:.6f}"
        )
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
        if cache is not None:
            cache.close()
        
        if jev is not None:
            jev.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["smoke", "pilot", "validation", "test"],
        required=True,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(SUPPORTED_MODELS),
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cache-only", action="store_true", help="Require current cache keys; never call the API.")
    mode.add_argument("--replay-from", type=Path, help="Replay a completed run directory using its saved cache keys.")
    mode.add_argument("--allow-api", action="store_true", help="Permit live Jev requests on cache misses.")
    parser.add_argument("--use-saved-on-miss", action="store_true",
                        help="With --replay-from, use saved run artifacts for missing cache entries.")
    args = parser.parse_args()
    if args.use_saved_on_miss and args.replay_from is None:
        parser.error("--use-saved-on-miss requires --replay-from.")

    if len(args.models) != len(set(args.models)):
        parser.error("Duplicate model IDs.")

    run_experiment(args.phase, args.models, cache_only=args.cache_only,
                   replay_from=args.replay_from, allow_api=args.allow_api,
                   use_saved_on_miss=args.use_saved_on_miss)


if __name__ == "__main__":
    main()
