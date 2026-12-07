
"""Complete the expanded Jev evaluation with resumable caching."""

from time import sleep
import argparse
import json
import os
import shutil
from pathlib import Path

from tqdm import tqdm

from src import experiments as exp
from src.dataset import build_cases, load_movies, load_train_ratings, load_labels
from src.experiment_replay import saved_entries, replay_fingerprints
from src.experiment_report import write_research_outputs
from src.ranking_cache import RankingCache, validate_entry


SOURCE = exp.RESULTS / "test-expansion-3500"
ORIGINAL = exp.RESULTS / "test-20261205T215506004016Z"
OUTPUT = exp.RESULTS / "test-expansion-3500-complete"
LEDGER = SOURCE / "completion_budget.json"


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard:
    """Persistent, conservative local spending guard."""

    def __init__(self, limit):
        self.limit = limit
        self.data = (
            json.loads(LEDGER.read_text(encoding="utf-8"))
            if LEDGER.exists()
            else {"spent": 0.0, "requests": 0, "pending": 0.0}
        )

    def save(self):
        temp = LEDGER.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.data, indent=2),
            encoding="utf-8",
        )
        for attempt in range(10):
            try:
                temp.replace(LEDGER)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.1 * (attempt + 1))

    def reserve(self):
        # Conservative estimated allowance per API attempt.
        reserve = 0.001

        if self.data["pending"]:
            raise BudgetExceeded(
                "Unresolved API charge. Reconcile provider usage first."
            )

        if self.data["spent"] + reserve > self.limit:
            raise BudgetExceeded("Local spending threshold reached.")

        self.data["pending"] = reserve
        self.data["requests"] += 1
        self.save()

    def settle(self, cost):
        if cost is None:
            raise BudgetExceeded(
                "Unknown API charge. Reconcile provider usage first."
            )

        self.data["spent"] += float(cost)
        self.data["pending"] = 0.0
        self.save()


class GuardedClient:
    def __init__(self, client, guard):
        self.client = client
        self.guard = guard

    def system_one(self, *args, **kwargs):
        self.guard.reserve()

        response = self.client.system_one(*args, **kwargs)

        usage = exp.JevRanker._usage_fields(response)
        self.guard.settle(usage["cost_usd"])

        if usage["resolved_model"] != "jev-1.14.0":
            raise RuntimeError("Unexpected resolved model.")

        return response

    def close(self):
        self.client.close()


def complete(allow_api, budget):
    manifest = json.loads(
        (SOURCE / "run_manifest.json").read_text(encoding="utf-8")
    )
    config = exp.load_config()
    inputs = SOURCE / "inputs"

    if config != manifest["config"]:
        raise ValueError("Experiment configuration changed.")

    for name, digest in manifest["expanded_input_hashes"].items():
        if exp.sha256_file(inputs / name) != digest:
            raise ValueError(f"Changed input: {name}")

    original = json.loads(
        (ORIGINAL / "run_manifest.json").read_text(encoding="utf-8")
    )

    current = exp.build_manifest(
        config, "test", "test",
        original["cohort_ids"],
        config["history_sizes"],
        exp.SUPPORTED_MODELS,
    )

    current["cf"] = {
        **config["cf"],
        "model_sha256": exp.sha256_file(
            exp.ROOT / config["cf"]["model_path"]
        ),
    }

    fingerprints = replay_fingerprints(ORIGINAL, current)
    fp = fingerprints["llm"]

    cases = [
        case
        for size in config["history_sizes"]
        for case in build_cases(
            "test", size, manifest["cohort_ids"], inputs
        )
    ]

    existing = saved_entries(SOURCE / "aggregate")
    guard = BudgetGuard(budget)

    with RankingCache(exp.CACHE_PATH) as cache:
        missing = []

        for case in cases:
            key = exp.result_key({
                "split": case.split,
                "user_id": case.user_id,
                "model": "llm",
                "history_size": case.history_size,
            })

            if key in existing:
                validate_entry(existing[key], case, "llm")
            elif cache.get(case, "llm", fp) is None:
                missing.append(case)

        print(f"Total Jev cases: {len(cases):,}")
        print(f"Already available: {len(cases) - len(missing):,}")
        print(f"Missing Jev cases: {len(missing):,}")
        print(f"Recorded new spending: ${guard.data['spent']:.6f}")
        print(f"Local spending threshold: ${budget:.2f}")
        print(f"Estimated remaining cost: ${len(missing) * 0.000289:.4f}")

        if not allow_api:
            print("Dry run complete. No API requests made.")
            return

        if guard.data["pending"]:
            raise BudgetExceeded("Unresolved previous API charge.")

        if missing:
            api_key = os.getenv("TYPESAFE_API_KEY")
            if not api_key:
                raise RuntimeError("Missing TYPESAFE_API_KEY.")

            train = load_train_ratings(exp.PROCESSED)
            popularity = exp.PopularityRanker().fit(train)
            del train

            settings = config["llm"]

            ranker = exp.JevRanker(
                movies=load_movies(exp.PROCESSED),
                popularity_ranker=popularity,
                model=settings["model_id"],
                timeout=settings["timeout_seconds"],
                max_attempts=settings["max_attempts"],
                api_key=api_key,
            )

            ranker.client = GuardedClient(ranker.client, guard)

            try:
                for case in tqdm(missing, desc="Completing Jev"):
                    ranking, timing, attempts = exp.execute_ranker(
                        ranker, case, "llm"
                    )

                    cache.put(
                        case, "llm", fp,
                        ranking, timing, attempts,
                    )
            finally:
                ranker.close()

        # Combine saved baseline results and completed Jev results.
        rankings, timings, attempts = [], [], []

        for case in cases:
            for model in exp.SUPPORTED_MODELS:
                key = (
                    case.split, case.user_id,
                    model, case.history_size,
                )

                if key in existing:
                    entry = validate_entry(
                        existing[key], case, model
                    )
                elif model == "llm":
                    entry = cache.get(case, model, fp)
                else:
                    raise ValueError(f"Missing baseline: {key}")

                if entry is None:
                    raise ValueError(f"Missing ranking: {key}")

                ranking, timing, logs = entry
                rankings.append(ranking)
                timings.append(timing)
                attempts.extend(logs)

    exp.validate_complete(rankings, cases, exp.SUPPORTED_MODELS)
    exp.validate_complete(timings, cases, exp.SUPPORTED_MODELS)

    labels = load_labels("test", inputs)
    metrics = exp.evaluate(
        rankings, timings, labels, config["evaluation_k"]
    )

    exp.validate_complete(
        metrics.to_dict("records"), cases, exp.SUPPORTED_MODELS
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(inputs, OUTPUT / "inputs", dirs_exist_ok=True)

    for name, ids in (
        ("aggregate", manifest["cohort_ids"]),
        ("replication", manifest["replication_ids"]),
    ):
        directory = OUTPUT / name
        directory.mkdir(exist_ok=True)
        ids = set(ids)

        subset = metrics.loc[metrics["user_id"].isin(ids)]
        subset_rankings = [
            row for row in rankings if row["user_id"] in ids
        ]
        subset_attempts = [
            row for row in attempts if row["user_id"] in ids
        ]

        exp.write_run_artifacts(
            directory, subset, subset_rankings
        )
        exp.write_jsonl(
            directory / "llm_attempts.jsonl", subset_attempts
        )
        exp.summarize(
            subset, config["evaluation_k"]
        ).to_csv(directory / "summary.csv", index=False)

        write_research_outputs(
            directory, subset, subset_attempts, config
        )

        print(f"\n{name.upper()}")
        print(exp.summarize(
            subset, config["evaluation_k"]
        ).to_string(index=False))

    manifest.update(
        status="complete",
        missing_jev_cases=0,
        comparable_models=list(exp.SUPPORTED_MODELS),
        new_api_attempts=guard.data["requests"],
        new_api_cost_usd=guard.data["spent"],
        completion_source_sha256=exp.sha256_file(Path(__file__)),
        resolved_llm_models=sorted({
        row["resolved_model"]
            for row in attempts
            if row.get("resolved_model")
        }),
    )

    exp.write_json(OUTPUT / "run_manifest.json", manifest)

    print(f"\nRecorded new spending: ${guard.data['spent']:.6f}")
    print(f"Results saved to: {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-api", action="store_true")
    parser.add_argument("--budget", type=float, default=4.0)
    args = parser.parse_args()

    if not 0 < args.budget <= 4.0:
        parser.error("Budget must be positive and at most $4.")

    complete(args.allow_api, args.budget)
