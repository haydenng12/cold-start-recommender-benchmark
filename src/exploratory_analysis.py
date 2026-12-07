"""Post-hoc exploratory analysis of saved MovieLens test results."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

from src.dataset import build_cases, load_labels, load_movies, relevant_ids
from src.evaluation import (
    check_complete, ndcg_at_k, paired_bootstrap_ci, recall_at_k, validate_ranking,
)
from src.models.collaborative import CollaborativeFilteringRanker

matplotlib.use("Agg")
from matplotlib import pyplot as plt

RUN = Path("results/test-20261205T215506004016Z")
METRICS = {"ndcg_at_10": ndcg_at_k, "recall_at_10": recall_at_k}
MODELS = ["Full CF", "Movie bias only", "Personalized dot product only"]
TOL = 1e-12
CASE_HISTORY = 5
KEY = ["user_id", "history_size"]


def verify_hash(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 differs from replay manifest: {path}")


def compute(run):
    expanded = (run.parent / "inputs").is_dir()

    manifest_path = (
        run.parent / "run_manifest.json"
        if expanded else run / "run_manifest.json"
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    inputs = (
        run.parent / "inputs"
        if expanded else Path("data/processed")
    )

    if expanded and run.name == "replication":
        manifest["cohort_ids"] = manifest["replication_ids"]

    if (manifest["status"], manifest["phase"], manifest["split"],
            manifest["config"]["evaluation_k"], manifest.get("resolved_llm_models")) != (
                "complete", "test", "test", 10, ["jev-1.14.0"]):
        raise ValueError("Expected a complete Jev 1.14.0 test run at cutoff 10.")
    for name, digest in manifest["input_hashes"].items():
        verify_hash(Path("data/processed") / name, digest)

    if expanded:
        for name, digest in manifest["expanded_input_hashes"].items():
            verify_hash(inputs / name, digest)

    for name in ("src/dataset.py", "src/preprocessing.py", "src/models/collaborative.py"):
        verify_hash(Path(name), manifest["source_hashes"][name])
    cf_spec = manifest["cf"]
    model_path = Path(cf_spec["model_path"])
    verify_hash(model_path, cf_spec["model_sha256"])
    cf = joblib.load(model_path)
    if (not isinstance(cf, CollaborativeFilteringRanker) or not cf.is_fitted
            or cf.fold_in_regularization != cf_spec["fold_in_l2"]):
        raise ValueError("CF artifact or fold-in settings differ from replay.")

    cases = {(case.user_id, case.history_size): case
             for h in manifest["history_sizes"]
             for case in build_cases("test", h, manifest["cohort_ids"], inputs)}
    labels = load_labels("test", inputs)
    metrics = pd.read_csv(run / "metrics.csv")
    saved = metrics.loc[metrics.model.isin(["cf", "llm"])].copy()
    check_complete(saved)
    saved = saved.set_index([*KEY, "model"])
    rankings = {}
    with (run / "rankings.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            if row["model"] in ("cf", "llm"):
                key = tuple(row[field] for field in [*KEY, "model"])
                if key in rankings or row["split"] != "test":
                    raise ValueError(f"Duplicate or non-test ranking: {key}")
                rankings[key] = row
    expected = {(u, h, model) for u, h in cases for model in ("cf", "llm")}
    if (rankings.keys() != expected or not saved.index.is_unique
            or set(saved.index) != expected or set(saved.split) != {"test"}):
        raise ValueError("Saved results do not exactly cover the reconstructed cases.")

    paired, ablation = [], []
    for (u, h), case in cases.items():
        rel = relevant_ids(labels, u)
        if set(labels[u]) != set(case.candidates) or len(case.history) != h:
            raise ValueError(f"Labels or history differ for {(u, h)}.")
        observed = {}
        for model in ("cf", "llm"):
            key = (u, h, model)
            row = rankings[key]
            ranked = validate_ranking(row["ranked_ids"], case.candidates)
            observed[model] = {name: score(ranked, rel) for name, score in METRICS.items()}
            for name, value in observed[model].items():
                if not np.isclose(value, saved.loc[key, name], rtol=0, atol=TOL):
                    raise ValueError(f"Saved {name} differs for {key}.")
            if row["valid_response"] != saved.loc[key, "valid_response"]:
                raise ValueError(f"Saved validity differs for {key}.")
        full = cf.rank(case.history, case.candidates)
        if full != rankings[u, h, "cf"]["ranked_ids"]:
            raise ValueError(f"Full CF ranking parity failed for {(u, h)}.")
        _, factors = cf.fold_in(case.history)
        bias = sorted(case.candidates, key=lambda m: (-cf.movie_biases[m], m))
        dot = sorted(case.candidates, key=lambda m: (-np.dot(cf.movie_factors[m], factors), m))
        for model, ranked in zip(MODELS, (full, bias, dot)):
            ablation.append({"user_id": u, "history_size": h, "variant": model,
                             **{name: score(ranked, rel) for name, score in METRICS.items()}})
        for name in METRICS:
            jev, baseline = observed["llm"][name], observed["cf"][name]
            paired.append({"user_id": u, "history_size": h, "metric": name,
                           "jev": jev, "cf": baseline, "difference": jev - baseline,
                           "jev_valid": rankings[u, h, "llm"]["valid_response"]})
    return manifest, cases, labels, rankings, pd.DataFrame(paired), pd.DataFrame(ablation)


def history_scopes(frame):
    yield from frame.groupby("history_size")
    yield "pooled", frame


def summarize_pairs(paired, seed, n_boot):
    rows = []
    for metric, frame in paired.groupby("metric"):
        for history, group in history_scopes(frame):
            diffs = group.groupby("user_id").difference.mean().sort_index()
            mean, lo, hi = paired_bootstrap_ci(diffs, seed, n_boot)
            counts = {"jev_wins": int((diffs > TOL).sum()),
                      "ties": int((diffs.abs() <= TOL).sum()),
                      "cf_wins": int((diffs < -TOL).sum())}
            rows.append({"metric": metric, "history_size": history, "n_users": len(diffs),
                         **counts, **{f"{k}_pct": 100 * v / len(diffs) for k, v in counts.items()},
                         "mean_difference": mean, "ci_low": lo, "ci_high": hi,
                         "tie_tolerance": TOL})
    return pd.DataFrame(rows)


def summarize_ablation(ablation, seed, n_boot):
    rows = []
    for history, group in history_scopes(ablation):
        for metric in METRICS:
            wide = group.groupby(["user_id", "variant"])[metric].mean().unstack().sort_index()
            for variant in MODELS:
                mean, lo, hi = paired_bootstrap_ci(wide[variant] - wide[MODELS[0]], seed, n_boot)
                rows.append({"history_size": history, "metric": metric, "variant": variant,
                             "n_users": len(wide), "mean": wide[variant].mean(),
                             "difference_vs_full": mean, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def export_cases(out, paired, cases, labels, rankings):
    pool = paired.loc[(paired.history_size == CASE_HISTORY) &
                      (paired.metric == "ndcg_at_10") & paired.jev_valid].copy()
    movies = load_movies().set_index("movie_id")
    if not movies.index.is_unique:
        raise ValueError("Movie metadata contains duplicate IDs.")
    selected, histories, candidates, top = [], [], [], []
    for direction, sign in (("Jev", 1), ("CF", -1)):
        eligible = pool.loc[sign * pool.difference > TOL].copy()
        if len(eligible) < 2:
            raise ValueError(f"Fewer than two eligible cases for {direction}.")
        median = eligible.difference.median()
        eligible["distance"] = (eligible.difference - median).abs()
        for row in eligible.sort_values(["distance", "user_id"]).head(2).itertuples():
            u, h = row.user_id, row.history_size
            context = {"user_id": u, "history_size": h, "winner": direction}
            selected.append({**context, "jev_ndcg": row.jev, "cf_ndcg": row.cf,
                             "jev_minus_cf": row.difference, "direction_median": median,
                             "eligible_in_direction": len(eligible)})
            case = cases[u, h]
            relevant = relevant_ids(labels, u)
            for pos, record in enumerate(case.history, 1):
                histories.append({**context, "history_position": pos, **record,
                                  **movies.loc[record["movie_id"]].to_dict()})
            by_id = {}
            for pos, m in enumerate(case.candidates, 1):
                detail = {**context, "movie_id": m, **movies.loc[m].to_dict(),
                          "actual_rating": labels[u][m], "relevant": m in relevant}
                by_id[m] = detail
                candidates.append({**detail, "candidate_order": pos})
            for model, label in (("llm", "Jev"), ("cf", "CF")):
                for rank, m in enumerate(rankings[u, h, model]["ranked_ids"][:10], 1):
                    top.append({**by_id[m], "model": label, "rank": rank})
    for name, rows in (("selected", selected), ("histories", histories),
                       ("candidates", candidates), ("top10", top)):
        pd.DataFrame(rows).to_csv(out / f"cases_{name}.csv", index=False)
    return selected


def plot(out, pairs, ablation):
    labels = {"ndcg_at_10": "NDCG@10", "recall_at_10": "Recall@10"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (metric, group) in zip(axes, pairs.groupby("metric")):
        x = group.history_size.astype(str)
        bottom = np.zeros(len(x))
        for name, label, color in (("jev_wins", "Jev wins", "#247a80"),
                                   ("ties", "Tie", "#bfc3c7"), ("cf_wins", "CF wins", "#b75933")):
            height = group[f"{name}_pct"].to_numpy()
            ax.bar(x, height, bottom=bottom, label=label, color=color)
            bottom += height
        ax.set(title=labels[metric], xlabel="History size", ylabel="Users (%)", ylim=(0, 100))
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.suptitle("Paired Jev vs. CF outcomes (post-hoc exploratory)")
    fig.savefig(out / "paired_outcomes.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (metric, group) in zip(axes, ablation.groupby("metric")):
        for variant, color in zip(MODELS, ("#243f66", "#b75933", "#247a80")):
            part = group.loc[group.variant == variant]
            history = part.loc[part.history_size != "pooled"]
            ax.plot(history.history_size, history["mean"], marker="o", color=color, label=variant)
        ax.set(title=labels[metric], xlabel="History size", ylabel="Mean score",
               xticks=history.history_size.tolist())
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.suptitle("CF inference-time ablation (post-hoc exploratory)")
    fig.savefig(out / "cf_ablation.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    manifest, cases, labels, rankings, paired, ablation = compute(args.run)
    config = manifest["config"]
    seed, n_boot = config["seed"], config["bootstrap"]["replicates"]
    pairs = summarize_pairs(paired, seed, n_boot)
    variants = summarize_ablation(ablation, seed, n_boot)
    args.out.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(args.out / "paired_summary.csv", index=False)
    paired.to_csv(args.out / "paired_user_history.csv", index=False)
    variants.to_csv(args.out / "cf_ablation.csv", index=False)
    selected = export_cases(args.out, paired, cases, labels, rankings)
    plot(args.out, pairs, variants)
    metadata = {
        "analysis": "post-hoc exploratory", "source_run": str(args.run),
        "full_cf_exact_rankings": len(cases), "verified_saved_metric_values": len(paired) * 2,
        "jev_fallback_cases_included": int((~paired.jev_valid).sum() // len(METRICS)),
        "tie_absolute_tolerance": TOL,
        "pooled": "Average history-size results within user before classifying or bootstrapping.",
        "bootstrap": {"seed": seed, "replicates": n_boot, "unit": "user",
                      "interval": "95% percentile, pointwise, unadjusted"},
        "cf_ablation": "Fit frozen; both full and dot-product use standard ridge fold-in. "
                       "Bias-only uses learned movie bias. Equal scores sort by ascending movie ID.",
        "case_selection": "At history 5, among valid Jev responses, split by sign of nonzero "
                          "NDCG@10 difference (> absolute tolerance). Select two nearest each "
                          "direction's median signed margin, breaking equal distances by user ID.",
        "selected_users": [x["user_id"] for x in selected],
    }
    (args.out / "verification.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
