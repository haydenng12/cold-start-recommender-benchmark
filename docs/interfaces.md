# Shared interfaces

Use UTF-8 CSVs with headers in `data/processed/`. In file names, `<split>` is `validation` or `test`.

| File | Columns in order |
| --- | --- |
| `movies.csv` | `movie_id,title,genres` |
| `train_ratings.csv` | `user_id,movie_id,rating,timestamp` |
| `<split>_histories.csv` | `user_id,movie_id,rating,history_position` |
| `<split>_candidates.csv` | `user_id,movie_id` |
| `<split>_labels.csv` | `user_id,movie_id,rating` |

Use unique movie IDs or user–movie pairs as appropriate. IDs, Unix-second timestamps and 1-based history positions are integers. Ratings are numeric. Keep source titles and pipe-delimited genres. Sort movies by ID and all other files by user ID. Within user, sort training rows by timestamp then movie ID, histories by position, and candidates and labels by the [protocol’s candidate order](experimental_protocol.md). Only evaluation loads labels.

## Ranking and scoring

```python
def rank(self, user_history: list[dict], candidate_movies: list[int]) -> list[int]: ...
def ndcg_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 10) -> float: ...
def recall_at_k(ranked_ids: list[int], relevant_ids: set[int], k: int = 10) -> float: ...
```

Pass a chronological list of `{"movie_id": int, "rating": float}` records plus candidate IDs in file order. The runner selects the cohort and history prefix. Initialize model artifacts separately and bind case context for adapters that need it. Preserve inputs. Return every candidate ID exactly once, best first.

For Jev Score output, require one finite numeric score in [0, 9] for every candidate ID, excluding booleans, omissions, duplicates and unknown IDs. Convert scores to predicted MovieLens ratings using rating = 0.5 + 0.5 × score. Sort by descending predicted rating, then ascending movie ID. Validate that the resulting ranking is a complete permutation of the candidate IDs. Retry once with the same request and settings after invalid output, timeout or retryable provider error. If both attempts fail, score standalone LLM using popularity and hybrid using CF. Set valid_response=false and record the fallback. A valid retry sets it to true. Halt on permanent provider errors, invalid inputs, invalid non-LLM outputs or invalid fallback rankings.

## Run artifacts

Write to `results/<run_id>/`. The common result key is `split,user_id,model,history_size`. Model IDs are `popularity`, `cf`, `llm`, `hybrid` (adaptive), `hybrid_static` (diagnostic), `random`, and `embeddings`.

- `metrics.csv` adds `ndcg_at_10,recall_at_10,inference_time_seconds,valid_response`. Write lowercase booleans and use the configured cutoff in metric column names.
- `rankings.jsonl` adds `ranked_ids`, boolean `valid_response`, and `fallback_source` (null, `"popularity"`, or `"cf"`).
- `llm_attempts.jsonl` adds `attempt,status,elapsed_seconds,input_tokens,output_tokens,cost_usd`. Number attempts from 1. Status is `valid`, `invalid_json`, `invalid_ranking`, `timeout`, or `provider_error`. Use null for unavailable usage and cost.
- `run_manifest.json` records the resolved config, phase, input hashes, cohort IDs, code and dependency versions, hardware, CF settings, and LLM model, prompt, decoding and timeout settings.

Write one metric and ranking per key. Validate cached permutations before reuse and match the input data, case, model settings and artifacts. Carry the cached validity flag into fusion. Check for missing or duplicate cases before reporting.

- Hybrid validation rankings and metrics are out-of-fold. `hybrid_cv.json` contains held-out user IDs, selected weights, fold training curves, the fixed-grid validation curve and the full-validation refit. The validation manifest stores frozen weights and the test manifest records their source manifest hash.
- `paired_comparisons.csv` gives paired user-bootstrap intervals by history size and pooled over histories. For hybrids, `latency.csv` estimates serial latency by adding recorded parent times, including retries and fallback, to local fusion time. `fusion_latency.csv` gives per-case fusion time. Hybrids incur zero additional API attempts.
