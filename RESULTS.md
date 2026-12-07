# Results Index

## Final Experiment

The primary experiment evaluates Random, Popularity, Collaborative Filtering (CF), and Jev 1.14.0 on 3,500 MovieLens test users at history sizes of 3, 5, 10, and 20 ratings.

The aggregate cohort includes the original 500 test users and an additional 3,000 users. The additional users are also analyzed separately as a replication cohort.

### Primary Results

| Results | Aggregate (3,500 users) | Replication (3,000 users) |
|---|---|---|
| Overall performance | [Summary](results/test-expansion-3500-complete/aggregate/summary.csv) | [Summary](results/test-expansion-3500-complete/replication/summary.csv) |
| Quality visualization | [Figure](results/test-expansion-3500-complete/aggregate/rq1_rq2_quality.png) | [Figure](results/test-expansion-3500-complete/replication/rq1_rq2_quality.png) |
| RQ1: Jev vs. CF | [Results](results/test-expansion-3500-complete/aggregate/rq1_quality.csv) | [Results](results/test-expansion-3500-complete/replication/rq1_quality.csv) |
| RQ2: History-dependent gains | [Results](results/test-expansion-3500-complete/aggregate/rq2_history_gain.csv) | [Results](results/test-expansion-3500-complete/replication/rq2_history_gain.csv) |
| RQ3: Inference latency | [Results](results/test-expansion-3500-complete/aggregate/rq3_latency.csv) | [Results](results/test-expansion-3500-complete/replication/rq3_latency.csv) |
| RQ3: API usage and cost | [Results](results/test-expansion-3500-complete/aggregate/rq3_api_usage.csv) | [Results](results/test-expansion-3500-complete/replication/rq3_api_usage.csv) |
| User-level metrics | [Metrics](results/test-expansion-3500-complete/aggregate/metrics.csv) | [Metrics](results/test-expansion-3500-complete/replication/metrics.csv) |
| Candidate rankings | [Rankings](results/test-expansion-3500-complete/aggregate/rankings.jsonl) | [Rankings](results/test-expansion-3500-complete/replication/rankings.jsonl) |

### Post-hoc Exploratory Analyses

| Analysis | Aggregate results | Replication results |
|---|---|---|
| Paired win/tie/loss outcomes | [CSV](results/test-expansion-3500-complete/aggregate/exploratory/paired_summary.csv) | [CSV](results/test-expansion-3500-complete/replication/exploratory/paired_summary.csv) |
| Paired outcomes visualization | [Figure](results/test-expansion-3500-complete/aggregate/exploratory/paired_outcomes.png) | [Figure](results/test-expansion-3500-complete/replication/exploratory/paired_outcomes.png) |
| CF ablation | [CSV](results/test-expansion-3500-complete/aggregate/exploratory/cf_ablation.csv) | [CSV](results/test-expansion-3500-complete/replication/exploratory/cf_ablation.csv) |
| CF ablation visualization | [Figure](results/test-expansion-3500-complete/aggregate/exploratory/cf_ablation.png) | [Figure](results/test-expansion-3500-complete/replication/exploratory/cf_ablation.png) |
| CF baseline comparisons | [CSV](results/test-expansion-3500-complete/aggregate/cf_baseline_comparisons.csv) | [CSV](results/test-expansion-3500-complete/replication/cf_baseline_comparisons.csv) |
| Qualitative case selection | [CSV](results/test-expansion-3500-complete/aggregate/exploratory/cases_selected.csv) | [CSV](results/test-expansion-3500-complete/replication/exploratory/cases_selected.csv) |
| Case recommendation rankings | [CSV](results/test-expansion-3500-complete/aggregate/exploratory/cases_top10.csv) | [CSV](results/test-expansion-3500-complete/replication/exploratory/cases_top10.csv) |

## Main Findings

- CF outperforms Jev on both evaluation metrics at every tested history size.
- Jev improves significantly more than CF as user history increases.
- Jev's NDCG win rate against CF increases from 28.9% to 37.6% between 3 and 20 observed ratings.
- CF ablations suggest that learned movie biases account for much of its strong cold-start performance.
- Jev has approximately 175 times higher mean inference latency than CF under the measured experimental conditions, excluding CF training.
- All 14,000 Jev test requests succeeded without fallback.
- The separate 3,000-user replication cohort supports the primary findings.

## Reproducibility

- [Final experiment manifest](results/test-expansion-3500-complete/run_manifest.json)
- [Aggregate exploratory verification](results/test-expansion-3500-complete/aggregate/exploratory/verification.json)
- [Replication exploratory verification](results/test-expansion-3500-complete/replication/exploratory/verification.json)
- [Frozen experiment configuration](configs/experiment.json)
- [Experimental protocol](docs/experimental_protocol.md)
- [Original 500-user experiment](results/test-20261205T215506004016Z/)

The frozen configuration records the original 500-user test cohort. The expansion manifest records the final 3,500-user cohort and replication IDs.

All 14,000 aggregate CF rankings were reproduced exactly, and 56,000 saved CF and Jev metric values were verified. All 40 automated tests passed.

Confidence intervals use 2,000 user-level bootstrap replicates with seed 42. Intervals are pointwise and unadjusted for multiple comparisons. Exploratory analyses are post-hoc.

## Budget

| Item | Recorded cost |
|---|---:|
| Original test evaluation | $0.578008 |
| Additional 3,000-user evaluation | $3.467412 |
| Total final test evaluation | $4.045420 |
| Previous validation, pilot, and smoke evaluations | $0.147875 |
| Total recorded research expenditure | $4.193295 |
| Estimated remaining budget | $0.806705 |

Costs reflect recorded API usage rather than an independently audited account-wide billing statement.

## Historical Results

The original 500-user experiment and offline expansion are retained for provenance. Use the completed 3,500-user experiment for the paper's primary results.

## Final Results

The final experiment evaluates all four models across 3,500 test
users, including a separate 3,000-user replication cohort.

See [RESULTS.md](RESULTS.md) for experimental results, figures,
confidence intervals, exploratory analyses, and reproducibility details.