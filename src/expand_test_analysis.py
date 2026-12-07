"""Compute the offline exploratory comparisons for an expanded test run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import build_cases, load_labels, relevant_ids
from src.evaluation import compare_models
from src.experiments import load_cf_model, sha256_file, ROOT
from src.exploratory_analysis import METRICS, MODELS, summarize_ablation


def analyze(run):
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    inputs = run / "inputs"
    for name, digest in manifest["expanded_input_hashes"].items():
        if sha256_file(inputs / name) != digest:
            raise ValueError(f"Changed expanded test input: {name}")
    if sha256_file(ROOT / config["cf"]["model_path"]) != manifest["cf"]["model_sha256"]:
        raise ValueError("Changed CF model artifact.")

    cf = load_cf_model(config)
    labels = load_labels("test", inputs)
    aggregate = run / "aggregate"
    with (aggregate / "rankings.jsonl").open(encoding="utf-8") as file:
        full = {(row["user_id"], row["history_size"]): row["ranked_ids"]
                for row in map(json.loads, file) if row["model"] == "cf"}
    rows = []
    for size in manifest["history_sizes"]:
        for case in build_cases("test", size, manifest["cohort_ids"], inputs):
            uid = case.user_id
            ranked = cf.rank(case.history, case.candidates)
            if ranked != full[uid, size]:
                raise ValueError(f"Full CF ranking parity failed for user {uid}, history {size}.")
            _, factors = cf.fold_in(case.history)
            bias = sorted(case.candidates, key=lambda movie: (-cf.movie_biases[movie], movie))
            dot = sorted(case.candidates,
                         key=lambda movie: (-np.dot(cf.movie_factors[movie], factors), movie))
            relevant = relevant_ids(labels, uid)
            for variant, ranking in zip(MODELS, (ranked, bias, dot)):
                rows.append(dict(user_id=uid, history_size=size, variant=variant,
                                 **{name: score(ranking, relevant) for name, score in METRICS.items()}))

    ablation = pd.DataFrame(rows)
    for name, user_ids in (("aggregate", manifest["cohort_ids"]),
                           ("replication", manifest["replication_ids"])):
        directory = run / name
        subset = ablation.loc[ablation["user_id"].isin(user_ids)]
        summarize_ablation(subset, config["seed"], config["bootstrap"]["replicates"]).to_csv(
            directory / "cf_ablation.csv", index=False,
        )
        metrics = pd.read_csv(directory / "metrics.csv")
        comparisons = [
            compare_models(metrics, "cf", baseline, metric, size, config["seed"])
            for baseline in ("popularity", "random")
            for metric in METRICS
            for size in (*manifest["history_sizes"], None)
        ]
        pd.DataFrame(comparisons).to_csv(directory / "cf_baseline_comparisons.csv", index=False)
    print(f"Verified {len(full)} full CF rankings and exported paired exploratory analyses.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)
