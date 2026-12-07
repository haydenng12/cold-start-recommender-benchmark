"""Extend the frozen test replay using only local rankers and saved Jev results."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src import experiments as exp
from src.dataset import build_cases, load_labels, load_train_ratings
from src.experiment_replay import replay_fingerprints, saved_entries, verify_saved_results
from src.experiment_report import write_research_outputs
from src.preprocessing import build_holdout, clean_and_sort, load_raw, split_users
from src.ranking_cache import RankingCache, validate_entry


def expand(raw_dir, replay, output, total_users):
    saved = json.loads((replay / "run_manifest.json").read_text(encoding="utf-8"))
    config = exp.load_config()
    original = saved["cohort_ids"]
    sizes = config["history_sizes"]
    models = exp.SUPPORTED_MODELS
    if total_users <= len(original) or set(models) != set(saved["models"]):
        raise ValueError("Expected a larger cohort and a replay containing all four models.")
    current = exp.build_manifest(config, "test", "test", original, sizes, models)
    current["cf"] = {
        **config["cf"],
        "model_sha256": exp.sha256_file(exp.ROOT / config["cf"]["model_path"]),
    }
    fingerprints = replay_fingerprints(replay, current)

    train = load_train_ratings(exp.PROCESSED)
    catalog = set(train["movie_id"])
    raw_ratings, movies = load_raw(raw_dir)
    ratings = clean_and_sort(raw_ratings, movies)
    del raw_ratings
    users = split_users(ratings, config["seed"])
    pd.testing.assert_frame_equal(
        train,
        ratings.loc[ratings["user_id"].isin(users["train"]), train.columns].reset_index(drop=True),
        check_dtype=False,
    )
    extension = build_holdout(ratings, users["test"], catalog, "test", total_users, config["seed"])
    del ratings
    cohort = extension["cohort"]
    if len(cohort) != total_users or cohort[:len(original)] != original:
        raise ValueError("Expanded eligibility order does not preserve the replay cohort.")
    for name in ("histories", "candidates", "labels"):
        previous = pd.read_csv(exp.PROCESSED / f"test_{name}.csv")
        rebuilt = extension[name]
        pd.testing.assert_frame_equal(
            previous, rebuilt.loc[rebuilt["user_id"].isin(original)].reset_index(drop=True),
            check_dtype=False,
        )

    entries = saved_entries(replay)
    cases = [case for size in sizes for case in build_cases("test", size, original, exp.PROCESSED)]
    originals = [
        validate_entry(entries[(case.split, case.user_id, model, case.history_size)], case, model)
        for case in cases for model in models
    ]
    old_rankings, old_timings, old_logs = map(list, zip(*originals))
    old_attempts = [row for logs in old_logs for row in logs]
    old_metrics = exp.evaluate(old_rankings, old_timings, load_labels("test", exp.PROCESSED),
                               config["evaluation_k"])
    verification = verify_saved_results(replay, old_rankings, old_attempts, old_metrics)

    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    for name in ("histories", "candidates", "labels"):
        extension[name].to_csv(inputs / f"test_{name}.csv", index=False)
    new_ids = cohort[len(original):]
    new_cases = [case for size in sizes for case in build_cases("test", size, new_ids, inputs)]
    rankers = {
        "random": exp.RandomRanker(seed=config["seed"]),
        "popularity": exp.PopularityRanker().fit(train),
        "cf": exp.load_cf_model(config),
    }
    del train
    if set(rankers["cf"].movie_factors) != catalog:
        raise ValueError("CF training catalog mismatch.")
    new_rankings, new_timings, new_attempts = [], [], []
    missing_jev = 0
    cache = RankingCache(exp.CACHE_PATH, read_only=True)
    try:
        for case in new_cases:
            for model in models:
                entry = cache.get(case, model, fingerprints[model])
                if entry is None:
                    if model == "llm":
                        missing_jev += 1
                        continue
                    entry = exp.execute_ranker(rankers[model], case, model)
                ranking, timing, logs = entry
                new_rankings.append(ranking)
                new_timings.append(timing)
                new_attempts.extend(logs)
    finally:
        cache.close()

    labels = load_labels("test", inputs)
    if any(len(exp.relevant_ids(labels, uid)) != config["positive_candidates"] for uid in cohort):
        raise ValueError("Incorrect positive label count.")
    new_metrics = exp.evaluate(new_rankings, new_timings, labels, config["evaluation_k"])
    complete_models = list(rankers) if missing_jev else list(models)
    exp.validate_complete(
        new_metrics.loc[new_metrics["model"].isin(complete_models)].to_dict("records"),
        new_cases, complete_models,
    )
    for name, metrics, rankings, attempts in (
        ("aggregate", pd.concat([old_metrics, new_metrics], ignore_index=True),
         old_rankings + new_rankings, old_attempts + new_attempts),
        ("replication", new_metrics, new_rankings, new_attempts),
    ):
        directory = output / name
        directory.mkdir()
        exp.write_run_artifacts(directory, metrics, rankings)
        exp.write_jsonl(directory / "llm_attempts.jsonl", attempts)
        comparable = metrics.loc[metrics["model"].isin(complete_models)]
        exp.summarize(comparable, config["evaluation_k"]).to_csv(directory / "summary.csv", index=False)
        write_research_outputs(directory, comparable, attempts if not missing_jev else [], config)

    current.update(
        status="offline_complete" if not missing_jev else "partial_missing_jev",
        replay_from=str(replay.resolve()),
        replay_verification=verification,
        cohort_ids=cohort,
        replication_ids=new_ids,
        eligible_users=extension["n_eligible"],
        missing_jev_cases=missing_jev,
        new_api_attempts=0,
        new_api_cost_usd=0,
        comparable_models=complete_models,
        expanded_input_hashes={path.name: exp.sha256_file(path) for path in inputs.glob("*.csv")},
    )
    exp.write_json(output / "run_manifest.json", current)
    print(f"{len(cohort)} users, {len(new_ids)} replication users, {missing_jev} missing Jev cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-users", type=int, default=3500)
    args = parser.parse_args()
    expand(args.raw_dir, args.replay, args.output, args.total_users)
