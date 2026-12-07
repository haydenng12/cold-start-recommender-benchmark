import pandas as pd
import pytest

from src import experiments
from src.experiment_report import quality_comparisons


def test_test_phase_uses_held_out_cohort(monkeypatch):
    config = experiments.load_config()
    config["test_users"] = 1
    monkeypatch.setattr(experiments, "cohort_order",
                        lambda split, **kwargs: [42] if split == "test" else [])
    monkeypatch.setattr(experiments, "build_cases", lambda split, size, **kwargs: [
        experiments_test_case(split, size),
    ])
    split, users, sizes, cases = experiments.select_cases(config, "test")
    assert (split, users, sizes) == ("test", [42], [3, 5, 10, 20])
    assert len(cases) == 4


def experiments_test_case(split, size):
    from src.dataset import Case

    return Case(split, 42, size, [{"movie_id": i} for i in range(size)], list(range(20, 50)))


def test_bootstrap_pairs_history_changes_within_users():
    config = experiments.load_config()
    rows = []
    for model in ("cf", "llm"):
        for user in (1, 2):
            for size in config["history_sizes"]:
                score = (0.125 * user if model == "llm" else 0.25 * user)
                if size == 20:
                    score += 0.25 if model == "llm" else 0.125
                rows.append(dict(user_id=user, model=model, history_size=size,
                                 ndcg_at_10=score, recall_at_10=score))
    metrics = pd.DataFrame(rows)
    rq1, rq2 = quality_comparisons(metrics, config)
    assert len(rq1) == 10
    assert rq1.loc[rq1["history_size"] == "pooled", "mean_diff"].tolist() == [-0.15625] * 2
    assert rq2[["mean_diff", "ci_low", "ci_high"]].to_numpy().tolist() == [[0.125] * 3] * 2
    with pytest.raises(ValueError, match="complete user trajectories"):
        quality_comparisons(metrics.iloc[:-1], config)
