import json

import pandas as pd
import pytest

from src import experiments
from src.dataset import Case
from src.models.hybrid import fit_weights, fuse_rankings
from src.preprocessing import hash_sort


def test_fusion_endpoints_ties_and_fallback():
    cf = [5, 2, 1]
    jev = [1, 2, 5]
    assert fuse_rankings(cf, jev, 0) == cf
    assert fuse_rankings(cf, jev, 1) == jev
    assert fuse_rankings(cf, jev, 0.5) == [1, 2, 5]
    assert fuse_rankings(cf, None, 1) == cf
    with pytest.raises(ValueError):
        fuse_rankings(cf, [1, 1, 5], 0.5)


def test_fold_selection_excludes_all_histories_of_held_out_users():
    users = list(range(100))
    sizes = [3, 5, 10, 20]
    order = hash_sort(users, "fusion-fold", "validation", seed=42)
    first_fold = set(order[::5])
    jev_users = first_fold | set([user for user in order if user not in first_fold][:31])
    labels = {user: {1: 5 if user in jev_users else 0,
                     2: 0 if user in jev_users else 5} for user in users}
    parents = {
        ("validation", user, size): ([2, 1], [1, 2] if size == 3 else [2, 1])
        for user in users for size in sizes
    }
    schedule, report = fit_weights(parents, labels, users, sizes, 42, 5)
    assert set(schedule) == set(users)
    assert all(len(fold["held_out_users"]) == 20 for fold in report["folds"])
    assert set(report["folds"][0]["held_out_users"]) == first_fold
    fit = schedule[next(iter(first_fold))]
    assert fit["adaptive"] == dict.fromkeys(sizes, 0.0)
    assert fit["static"] == 0
    assert report["refit"]["adaptive"][3] == 0.5
    assert report["selection_counts"]["adaptive"][20] == {0.0: 5}
    assert fit_weights(parents, labels, users[::-1], sizes, 42, 5)[1] == report


def test_runner_freezes_before_test_and_reuses_parent_rankings(tmp_path, monkeypatch):
    config = experiments.load_config()
    config.update(history_sizes=[3, 5], validation_users=5, test_users=2,
                  candidate_size=2, positive_candidates=1)
    config["bootstrap"]["replicates"] = 10
    config["cf"]["model_path"] = "cf.joblib"
    (tmp_path / "cf.joblib").write_text("model")
    for name in ["movies.csv", "train_ratings.csv", *(
        f"{split}_{kind}.csv" for split in ("validation", "test")
        for kind in ("histories", "candidates", "labels")
    )]:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    monkeypatch.setattr(experiments, "PROCESSED", tmp_path)
    monkeypatch.setattr(experiments, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(experiments, "CACHE_PATH", tmp_path / "cache.sqlite")
    monkeypatch.setattr(experiments, "load_config", lambda: config)
    monkeypatch.setattr(experiments, "git_info", lambda: {})
    monkeypatch.setattr(experiments, "load_movies", lambda *_: pd.DataFrame())
    train = pd.DataFrame({"movie_id": [1, 2], "rating": [4, 5]})
    monkeypatch.setattr(experiments, "load_train_ratings", lambda *_: train)
    monkeypatch.setattr(experiments, "load_labels",
                        lambda *_: {user: {1: 5, 2: 1} for user in range(7)})
    monkeypatch.setattr(experiments, "cohort_order",
                        lambda split, *_, **__: list(range(5) if split == "validation" else range(5, 7)))
    monkeypatch.setattr(experiments, "build_cases", lambda split, size, user_ids, **_: [
        Case(split, user, size, [{"movie_id": 10 + i} for i in range(size)], [1, 2])
        for user in user_ids
    ])

    class Parent:
        movie_factors = {1: [], 2: []}
        valid_response = False
        fallback_source = "popularity"
        attempts = [{"attempt": 1, "status": "invalid_ranking"}]

        def rank(self, history, candidates):
            return [2, 1]

        def close(self):
            pass

    monkeypatch.setattr(experiments, "load_cf_model", lambda _: Parent())
    monkeypatch.setattr(experiments, "JevRanker", lambda **_: Parent())
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    models = ["cf", "llm", "hybrid", "hybrid_static"]
    experiments.run_experiment("validation", models)
    manifest_path = next((tmp_path / "results").glob("validation-*/run_manifest.json"))
    validation = json.loads(manifest_path.read_text())
    assert validation["cache"]["new_api_attempts"] == 10
    assert validation["hybrid"]["frozen_weights"] == {"adaptive": {"3": 0, "5": 0}, "static": 0}
    experiments.run_experiment("validation", models, cache_only=True)

    with pytest.raises(ValueError, match="--weights-from"):
        experiments.run_experiment("test", models)
    experiments.run_experiment("test", models, weights_from=manifest_path)
    test_manifest = next((tmp_path / "results").glob("test-*/run_manifest.json"))
    report = json.loads(test_manifest.read_text())
    assert report["cache"]["new_api_attempts"] == 4
    comparisons = pd.read_csv(test_manifest.parent / "paired_comparisons.csv")
    assert set(comparisons["n_users"]) == {2}
    assert (comparisons["mean_diff"] == 0).all()
    rankings = list(map(json.loads, (test_manifest.parent / "rankings.jsonl").read_text().splitlines()))
    assert all(row["fallback_source"] == "cf" for row in rankings if row["model"] in models[2:])
