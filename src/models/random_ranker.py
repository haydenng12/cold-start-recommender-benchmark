"""Optional random baseline: seeded hash order, reused across history sizes."""
from __future__ import annotations

from src.preprocessing import SEED, hash_sort


class RandomRanker:
    """Hash-sorts candidates by (random_rank, split, user_id, movie_id).

    Needs case context, so the runner calls ``set_case(split, user_id)`` first.
    """

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self._split: str | None = None
        self._user_id: int | None = None

    def set_case(self, split: str, user_id: int) -> None:
        self._split, self._user_id = split, int(user_id)

    def rank(self, user_history: list[dict], candidate_movies: list[int]) -> list[int]:
        if self._split is None:
            raise RuntimeError("Call set_case(split, user_id) before rank().")
        return hash_sort(candidate_movies, "random_rank", self._split,
                         self._user_id, seed=self.seed)
