# Experimental protocol

Compare popularity, collaborative filtering (CF), pretrained LLM ranking, and their CF–LLM hybrid on MovieLens 10M. Compare CF with LLM across history sizes, hybrid with each parent, and ranking latency and cost across methods. Random and semantic embeddings are optional. Use the [config](../configs/experiment.json) and [interfaces](interfaces.md).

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
- **Hybrids.** For rank r among n candidates, normalize as (n - r)/(n - 1). Sort by descending weighted sum of CF and Jev rank scores, then ascending movie ID. Use equivalent integer scores on the grid 0, 0.25, 0.5, 0.75, 1. Reuse parent rankings. If Jev falls back, use CF at every weight.
- **Weight selection.** Hash-sort the 100 validation users using stage `fusion-fold` and split `validation`, then assign users round-robin to five folds. Keep all four history sizes for each user together. For each fold, maximize mean NDCG@10 on the other four folds, separately per history size for the adaptive hybrid and pooled across histories for the static diagnostic. Favor the smaller Jev weight on ties. Report out-of-fold metrics, weight performance curves and selection counts. Refit both schedules on all 100 validation users and freeze them in the completed validation manifest before opening the 500-user test cohort.
- **Random.** If included, hash-sort candidates (`random_rank`, split, user ID, movie ID) and reuse the order across history sizes.

## Evaluation

- Compute binary NDCG@10 and Recall@10 per user and average over the common cohort, including fallbacks. DCG sums 1/log₂(rank + 1) for relevant hits through rank 10. NDCG divides by ideal DCG. Recall divides hits by the number of relevant candidates. Both return zero for an empty relevant set.
- For LLM versus CF and hybrid versus each parent, report per-history paired 95% percentile intervals. Sort users, bootstrap their paired differences with replacement (2,000 draws of cohort size, NumPy `Generator(PCG64(seed))` per comparison, linear quantiles). For pooled comparisons, average differences within user first.
- Report cohort sizes and serial wall-clock latency (mean, median, p95), excluding training, initialization and scoring. Include retries and fallback work. Hybrid end-to-end time sums CF, LLM and fusion time. Report first-attempt failure and final fallback rates, plus tokens and costs where available.
- Keep the CF artifact, Jev settings, source code and fitted weights fixed for test. Compare adaptive with static, both hybrids with each parent, and Jev with CF. Bootstrap intervals condition on the fitted fold weights for validation and on the frozen weights for test.
