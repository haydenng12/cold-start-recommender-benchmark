
"""Jev Score recommender for near-cold-start movie recommendation."""

from __future__ import annotations

import math
from collections import Counter
from time import perf_counter, sleep

import pandas as pd
from typesafe_sdk import (
    Score,
    TypeSafeClient,
    TypeSafeError,
    RetryPolicy,
)

from src.evaluation import validate_ranking


DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_TIMEOUT = 30
DEFAULT_MAX_ATTEMPTS = 2

USD_PER_MILLION = {
    "jev-1.14.0": (0.042, 0.0),
}

SCORE_PROMPT = (
    "Predict this user's rating for candidate movie ID {movie_id} "
    "based on the observed ratings and the ordered MovieLens rubric."
)

RUBRIC = [
    "0.5 stars, strongly disliked",
    "1.0 stars, disliked a great deal",
    "1.5 stars, disliked",
    "2.0 stars, below average",
    "2.5 stars, slightly below average",
    "3.0 stars, moderately liked",
    "3.5 stars, liked",
    "4.0 stars, liked a lot",
    "4.5 stars, loved",
    "5.0 stars, favorite",
]


class InvalidScores(ValueError):
    """Raised when Jev returns invalid candidate scores."""


class JevRanker:

    def __init__(
        self,
        movies: pd.DataFrame,
        popularity_ranker,
        model: str = DEFAULT_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        api_key: str | None = None,
    ):
        if not movies["movie_id"].is_unique:
            raise ValueError("Duplicate movie IDs.")

        if movies[["title", "genres"]].isna().any().any():
            raise ValueError("Missing movie metadata.")

        if max_attempts < 1:
            raise ValueError("max_attempts must be positive.")

        self.movies = movies.set_index("movie_id")[
            ["title", "genres"]
        ].to_dict("index")

        self.popularity_ranker = popularity_ranker
        self.model = model
        self.timeout = timeout
        self.max_attempts = max_attempts

        self.client = TypeSafeClient(
            api_key=api_key,
            model=model,
            timeout=timeout,
            retry=RetryPolicy(max_retries=0),
        )

        self._reset()

    def _reset(self):
        self.valid_response = None
        self.fallback_source = None
        self.attempts = []
        self.scores = {}
        self.tie_statistics = {}
        self.inference_time_seconds = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.client.close()

    def _validate_inputs(self, history, candidates):
        if not candidates:
            raise ValueError("Empty candidate set.")

        if any(type(mid) is not int for mid in candidates):
            raise ValueError("Candidate IDs must be integers.")

        if len(set(candidates)) != len(candidates):
            raise ValueError("Duplicate candidates.")

        history_ids = set()

        for record in history:
            mid = record["movie_id"]
            rating = record["rating"]

            if type(mid) is not int or mid not in self.movies:
                raise ValueError(f"Invalid history movie: {mid}")

            if mid in history_ids:
                raise ValueError("Duplicate history movie.")

            if (
                isinstance(rating, bool)
                or not isinstance(rating, (int, float))
                or not math.isfinite(rating)
                or not 0.5 <= rating <= 5.0
            ):
                raise ValueError("Invalid history rating.")

            history_ids.add(mid)

        for mid in candidates:
            if mid not in self.movies:
                raise ValueError(f"Unknown candidate: {mid}")

            if mid in history_ids:
                raise ValueError("History and candidates overlap.")

    def _build_request(self, history, candidates):
        state = {
            "observed_ratings": [
                {
                    "movie_id": record["movie_id"],
                    "rating": float(record["rating"]),
                    **self.movies[record["movie_id"]],
                }
                for record in history
            ],
            "candidate_movies": [
                {
                    "movie_id": mid,
                    **self.movies[mid],
                }
                for mid in candidates
            ],
        }

        questions = {
            str(mid): Score(
                instructions=SCORE_PROMPT.format(movie_id=mid),
                criteria=RUBRIC,
            )
            for mid in candidates
        }

        return state, questions

    @staticmethod
    def _extract_scores(response, candidates):
        try:
            raw = {
                key: answer.score
                for key, answer in response.scores.items()
            }
        except (AttributeError, TypeError, KeyError) as exc:
            raise InvalidScores("Malformed score response.") from exc

        expected = {str(mid) for mid in candidates}

        if set(raw) != expected:
            raise InvalidScores("Candidate IDs do not match.")

        for value in raw.values():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 9
            ):
                raise InvalidScores("Invalid raw score.")

        # Convert the zero-based rubric score to MovieLens stars.
        return {
            mid: 0.5 + 0.5 * raw[str(mid)]
            for mid in candidates
        }

    @staticmethod
    def _usage_fields(response):
        model = getattr(response, "model", None)
        usage = getattr(response, "usage", None)

        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)

        rates = USD_PER_MILLION.get(model)
        cost = None

        if rates is not None:
            tokens = (input_tokens, output_tokens)

            if all(
                n is not None or rate == 0
                for n, rate in zip(tokens, rates)
            ):
                cost = sum(
                    (n or 0) * rate
                    for n, rate in zip(tokens, rates)
                ) / 1e6

        return {
            "resolved_model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost,
        }

    @staticmethod
    def _tie_stats(ranked, scores, k=10):
        counts = Counter(scores.values())

        return {
            "unique_scores": len(counts),
            "tied_candidate_fraction": (
                sum(n for n in counts.values() if n > 1)
                / len(ranked)
            ),
            "tie_at_k": (
                scores[ranked[k - 1]] == scores[ranked[k]]
                if len(ranked) > k else None
            ),
        }

    def rank(
        self,
        user_history: list[dict],
        candidate_movies: list[int],
    ) -> list[int]:

        self._reset()
        self._validate_inputs(user_history, candidate_movies)

        started = perf_counter()

        state, questions = self._build_request(
            user_history,
            candidate_movies,
        )

        for attempt in range(1, self.max_attempts + 1):
            start = perf_counter()
            response = None
            error_type = None
            http_status = None
            retry_delay = 1

            try:
                response = self.client.system_one(
                    state=state,
                    questions=questions,
                )

            except TypeSafeError as exc:
                http_status = getattr(exc, "status", None)
                error_type = type(exc).__name__

                # Permanent client errors should halt the experiment.
                if (
                    isinstance(http_status, int)
                    and 400 <= http_status < 500
                    and http_status not in (408, 429)
                ):
                    raise RuntimeError(
                        f"TypeSafe HTTP {http_status}"
                    ) from exc

                status = (
                    "timeout"
                    if "timeout" in error_type.lower()
                    or http_status == 408
                    else "provider_error"
                )

                headers = getattr(exc, "headers", None) or {}
                retry_after = str(headers.get("Retry-After", ""))

                if retry_after.isdecimal():
                    retry_delay = max(
                        retry_delay, int(retry_after)
                    )

            else:
                try:
                    scores = self._extract_scores(
                        response,
                        candidate_movies,
                    )
                except InvalidScores as exc:
                    status = "invalid_ranking"
                    error_type = type(exc).__name__
                else:
                    status = "valid"

            self.attempts.append({
                "attempt": attempt,
                "status": status,
                "error_type": error_type,
                "http_status": http_status,
                "elapsed_seconds": perf_counter() - start,
                **self._usage_fields(response),
            })

            if status == "valid":
                ranked = sorted(
                    candidate_movies,
                    key=lambda mid: (-scores[mid], mid),
                )

                ranked = validate_ranking(
                    ranked, candidate_movies
                )

                self.scores = scores
                self.valid_response = True
                self.tie_statistics = self._tie_stats(
                    ranked, scores
                )
                self.inference_time_seconds = (
                    perf_counter() - started
                )

                return ranked

            if attempt < self.max_attempts:
                sleep(retry_delay)

        # Both attempts failed: use the popularity baseline.
        ranked = self.popularity_ranker.rank(
            [dict(record) for record in user_history],
            list(candidate_movies),
        )

        ranked = validate_ranking(
            ranked, candidate_movies
        )

        self.valid_response = False
        self.fallback_source = "popularity"
        self.inference_time_seconds = perf_counter() - started

        return ranked
