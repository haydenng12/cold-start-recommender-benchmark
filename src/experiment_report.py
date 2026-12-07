"""Research question outputs for validation and held-out test."""

import pandas as pd

from src.evaluation import latency_summary, paired_bootstrap_ci, summarize


def quality_comparisons(metrics, config):
    sizes = config["history_sizes"]
    seed = config["seed"]
    settings = config["bootstrap"]
    rq1, rq2 = [], []
    for metric in (f"ndcg_at_{config['evaluation_k']}", f"recall_at_{config['evaluation_k']}"):
        paired = metrics[metrics["model"].isin(["llm", "cf"])].pivot(
            index="user_id", columns=["model", "history_size"], values=metric,
        ).sort_index()
        if paired.empty or paired.isna().any().any():
            raise ValueError("Paired comparisons require complete user trajectories.")
        jev, cf = paired["llm"][sizes], paired["cf"][sizes]
        gaps = jev - cf

        def interval(values):
            mean, lo, hi = paired_bootstrap_ci(
                values, seed, n_boot=settings["replicates"],
                alpha=1 - settings["confidence_level"],
            )
            return dict(n_users=len(values), mean_diff=mean, ci_low=lo, ci_high=hi)

        for size in sizes:
            rq1.append(dict(metric=metric, history_size=size, jev_mean=jev[size].mean(),
                            cf_mean=cf[size].mean(), **interval(gaps[size])))
        rq1.append(dict(metric=metric, history_size="pooled", jev_mean=jev.mean(axis=1).mean(),
                        cf_mean=cf.mean(axis=1).mean(), **interval(gaps.mean(axis=1))))
        start, end = 3, 20
        jev_gain, cf_gain = jev[end] - jev[start], cf[end] - cf[start]
        rq2.append(dict(metric=metric, from_history=start, to_history=end,
                        jev_gain=jev_gain.mean(), cf_gain=cf_gain.mean(),
                        **interval(jev_gain - cf_gain)))
    return pd.DataFrame(rq1), pd.DataFrame(rq2)


def operational_summary(metrics, attempts):
    pooled = metrics.assign(history_size="pooled")
    latency = latency_summary(pd.concat([metrics, pooled], ignore_index=True))
    rows = []
    for size, group in pd.concat([metrics, pooled], ignore_index=True).groupby("history_size"):
        jev = group[group["model"] == "llm"]
        if jev.empty:
            continue
        logs = [row for row in attempts if size == "pooled" or row["history_size"] == size]
        first = [row for row in logs if row["attempt"] == 1]
        if len(first) != len(jev):
            raise ValueError("Expected one first Jev attempt per case.")
        row = dict(history_size=size, cases=len(jev), attempts=len(logs),
                   first_failure_rate=sum(a["status"] != "valid" for a in first) / len(first),
                   fallback_rate=1 - jev["valid_response"].mean())
        for name in ("input_tokens", "output_tokens", "cost_usd"):
            known = [a[name] for a in logs if a.get(name) is not None]
            row[f"known_{name}"] = sum(known) if known else None
            row[f"{name}_reported_attempts"] = len(known)
        rows.append(row)
    return latency, pd.DataFrame(rows)


def write_research_outputs(run_dir, metrics, attempts, config):
    if {"llm", "cf"}.issubset(metrics["model"]):
        rq1, rq2 = quality_comparisons(metrics, config)
        rq1.to_csv(run_dir / "rq1_quality.csv", index=False)
        rq2.to_csv(run_dir / "rq2_history_gain.csv", index=False)
    latency, costs = operational_summary(metrics, attempts)
    latency.to_csv(run_dir / "rq3_latency.csv", index=False)
    if not costs.empty:
        costs.to_csv(run_dir / "rq3_api_usage.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    quality = summarize(metrics, config["evaluation_k"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    names = {"llm": "Jev", "cf": "CF", "random": "Random", "popularity": "Popularity"}
    for axis, metric in zip(axes, ("ndcg", "recall")):
        k = config["evaluation_k"]
        for model, rows in quality.groupby("model"):
            axis.plot(rows["history_size"], rows[f"{metric}_at_{k}"],
                      marker="o", label=names[model])
        axis.set(xlabel="Observed ratings", ylabel=f"{metric.upper() if metric == 'ndcg' else 'Recall'}@{k}",
                 xticks=config["history_sizes"])
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.savefig(run_dir / "rq1_rq2_quality.png", dpi=160)
    plt.close(fig)
