# Experimental protocol

Compare collaborative filtering (CF) with Jev Score on MovieLens 10M, using random and popularity as baselines. Use the [config](../configs/experiment.json) and [interfaces](interfaces.md).

- RQ1 asks how recommendation quality differs between CF and Jev across sparse histories.
- RQ2 asks how much each model improves from 3 to 20 ratings and whether their improvements differ.
- RQ3 asks what latency and API cost each approach incurs at inference.

## Data and cohorts

1. Parse `ratings.dat` and `movies.dat` using `::`. Reject duplicate user–movie ratings or missing metadata. Sort each user’s ratings by `(timestamp, movie_id)`.
2. Order user IDs by the hash rule below (`split`, user ID). Assign the first floor(70% × N) to train, the next floor(15% × N) to validation, and the rest to test. Train CF and compute popularity using training users only. The CF catalog contains all movies rated by training users.
3. For each held-out user, reserve the first 20 ratings. Reveal prefixes of 3, 5, 10, and 20. From later ratings, exclude history movies and movies outside the CF catalog. Sample 10 movies rated ≥ 4 and 20 rated < 4, without replacement. Rank each pool by hash (`positive` or `negative`, split, user ID, movie ID), take the required prefix, then hash-sort the combined set (`candidate_order`, split, user ID, movie ID). Reuse that order across models and history sizes. Keep labels evaluator-only.
4. Hash-sort eligible user IDs (`cohort`, split, user ID). Use the first 100 validation and 500 test users. The pilot uses the first 30 validation users at history size 5 with popularity, CF, and LLM.

Hash-sort by the raw SHA-256 digest of UTF-8 text `seed|stage|part1|part2|...`, then ascending numeric ID for ties. Use base-10 integers without leading zeros and split names `validation` and `test`.

**Audit.** Seed 42 yielded 4,948 eligible validation users and 4,976 eligible test users. Keep the 10/20 mix. The planned cohorts require 2,400 LLM rankings plus retries. Check pilot latency and cost before fixing cohort sizes. If reducing either cohort, take a shorter prefix of its seeded order. The study concerns movies users eventually rated and favors users with longer, more varied histories. The sparsest condition is three ratings.

## Models

- **Popularity.** Sort by descending count of training ratings ≥ 4, then ascending movie ID.
- **CF.** Fit regularized rating matrix factorization on training data. For each held-out prefix, freeze the global mean μ, movie biases bᵢ and vectors qᵢ. Fit the user intercept a and vector p by ridge regression with rows [1, qᵢᵀ], targets rᵢ − μ − bᵢ, and penalty λ(a² + ‖p‖²). Skip history movies outside the training catalog. With no usable history, set a and p to zero. Rank by descending μ + bᵢ + a + qᵢᵀp, then ascending movie ID. Jess tunes training settings and starts with fold-in λ = 1.
- **LLM.** Use Jev Score as a pretrained decision-oriented language model without fine-tuning. Include observed movie IDs, ratings, titles and genres in chronological order and candidate IDs, titles and genres in shared order. Request a predicted rating for each candidate using the ordered MovieLens rating rubric in a single batched API request. Validate that each candidate receives exactly one finite numeric score in [0, 9]. Convert raw scores to predicted ratings using rating = 0.5 + 0.5 × score. Rank by descending predicted rating, then ascending movie ID. Select Jev Score based on the comparative validation pilot against Choice and Noul.  See the [retry and fallback rules](interfaces.md).
- **Random.** Hash-sort candidates (`random_rank`, split, user ID, movie ID) and reuse the order across history sizes.

## Evaluation

- Compute binary NDCG@10 and Recall@10 per user and average over the common cohort, including fallbacks. DCG sums 1/log₂(rank + 1) for relevant hits through rank 10. NDCG divides by ideal DCG. Recall divides hits by the number of relevant candidates. Both return zero for an empty relevant set.
- For Jev minus CF (RQ1), report per-history paired 95% percentile intervals. Sort users, bootstrap their paired differences with replacement (2,000 draws of cohort size, NumPy `Generator(PCG64(seed))` per comparison, linear quantiles). For pooled comparisons, average differences within user first. For RQ2, compute each user's (Jev at 20 − Jev at 3) − (CF at 20 − CF at 3), then bootstrap users with the same settings. Positive values favor greater improvement by Jev. Intervals are pointwise.
- Report cohort sizes and serial wall-clock latency (mean, median, p95), excluding training, initialization and scoring. Include retries and fallback work. Report first-attempt failure and final fallback rates, plus tokens and costs where available.
- Freeze cohort sizes, CF settings, LLM model/version, prompt, decoding, and timeout before test. The pilot selected Jev Score. Treat validation as development evidence and test as held-out evaluation.


## Final Test Cohort Expansion

The original test cohort of 500 users was expanded to 3,500
eligible test users without changing model parameters, candidate
construction, history sizes, or evaluation metrics.

The original 500 users were preserved. The additional 3,000
users were also evaluated separately as a replication cohort.

The expansion was conducted after the original test evaluation.
The frozen configuration retains the original cohort size of 500.
The final experiment manifest records the expanded cohort membership.

Post-hoc exploratory analyses include paired user-level outcomes,
CF scoring-component ablations, and systematically selected
qualitative cases. Confidence intervals are pointwise and
unadjusted for multiple comparisons.