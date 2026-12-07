# Post-hoc exploratory MovieLens test analyses

These analyses use replay `test-20261205T215506004016Z` and 500 test users, each with histories of 3, 5, 10, and 20 ratings. Every user was evaluated on the same 30 candidates across history lengths, with 10 relevant movies rated at least 4 stars. The analysis used the saved Jev rankings and the existing trained CF artifact. There were zero Jev fallback cases, zero new API calls, and no retraining.

## Paired Jev versus CF outcomes

| Metric | History | Jev wins | Ties | CF wins |
|---|---:|---:|---:|---:|
| NDCG@10 | 3 | 29.0% | 0.0% | 71.0% |
| NDCG@10 | 5 | 29.6% | 0.4% | 70.0% |
| NDCG@10 | 10 | 30.0% | 0.2% | 69.8% |
| NDCG@10 | 20 | 33.6% | 0.0% | 66.4% |
| NDCG@10 | Pooled | 28.4% | 0.0% | 71.6% |
| Recall@10 | 3 | 20.0% | 17.8% | 62.2% |
| Recall@10 | 5 | 19.2% | 21.6% | 59.2% |
| Recall@10 | 10 | 21.6% | 20.0% | 58.4% |
| Recall@10 | 20 | 24.0% | 21.8% | 54.2% |
| Recall@10 | Pooled | 21.8% | 7.4% | 70.8% |

A tie is an absolute Jev-minus-CF difference of at most 10⁻¹². Pooled outcomes average differences within each user across the four history lengths before classification. CF led on both metrics at every history length. The mean NDCG gap narrowed from −0.115 at three ratings to −0.065 at twenty ratings. Pooled mean differences were −0.096 NDCG (95% interval [−0.111, −0.082]) and −0.090 Recall ([−0.103, −0.078]). Intervals use 2,000 paired user bootstrap replicates with seed 42 and are pointwise and unadjusted.

## CF inference-time ablation

| Variant | Pooled NDCG@10 | Pooled Recall@10 |
|---|---:|---:|
| Full CF | 0.578 | 0.542 |
| Movie bias only | 0.572 | 0.540 |
| Personalized dot product only | 0.432 | 0.419 |

The bias-only ranking retained most of full CF’s aggregate quality on these candidates. Its pooled NDCG difference versus full CF was −0.006 (95% interval [−0.016, 0.003]). The corresponding dot-product-only difference was −0.146 ([−0.159, −0.134]). Full CF and dot-product-only used the same standard fold-in, which conditions on learned movie biases when estimating the user vector. Removing the movie-bias term at scoring time isolates a component of this fitted ranker. The result does not establish equivalence or predict how independently trained variants would perform. All 2,000 full CF candidate permutations matched the replay exactly.

## Contrasting five-rating cases

Among valid Jev responses at history size five, take the two users closest to the median nonzero signed NDCG margin in each direction, breaking equal distances by ascending user ID.

| User | Jev NDCG@10 | CF NDCG@10 | Relevant in Jev top 10 | Relevant in CF top 10 |
|---|---:|---:|---:|---:|
| 42368 | 0.619 | 0.527 | 6 | 4 |
| 52010 | 0.691 | 0.603 | 6 | 5 |
| 17045 | 0.482 | 0.652 | 4 | 6 |
| 70888 | 0.429 | 0.600 | 4 | 7 |

For user 70888, both models placed *The Princess Bride* first. CF still retrieved three more relevant movies in its top ten. The exported histories, complete candidate pools and top-ten lists support descriptive comparisons of ranking behavior. Selection was conditional on the observed winner, so the examples illustrate contrasting outcomes and do not establish what caused them or how frequently a pattern occurs.

All results are exploratory because the analyses were designed after the primary test results were examined. The candidate pools have a fixed relevance balance and are smaller than the full movie catalog, which limits generalization.
