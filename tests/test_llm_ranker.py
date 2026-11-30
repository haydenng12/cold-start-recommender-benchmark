
"""Unit tests for JevRanker. No live API requests."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import src.models.llm_ranker as llm
from src.models.llm_ranker import JevRanker
from src.models.popularity import PopularityRanker


HISTORY = [{"movie_id": 1, "rating": 4.5}]
CANDIDATES = [4, 2, 3]


# --------------------------------------------------
# Fixtures and mock responses
# --------------------------------------------------

@pytest.fixture
def movies():
    return pd.DataFrame({
        "movie_id": [1, 2, 3, 4],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D"],
        "genres": ["Action", "Comedy", "Drama", "Horror"],
    })


@pytest.fixture
def popularity():
    train = pd.DataFrame({
        "movie_id": [2, 2, 3, 4],
        "rating": [5.0, 4.0, 4.0, 2.0],
    })

    return PopularityRanker().fit(train)


@pytest.fixture
def ranker(movies, popularity, monkeypatch):
    client = MagicMock()

    monkeypatch.setattr(
        llm, "TypeSafeClient",
        lambda **kwargs: client,
    )

    # Eliminate retry delays during testing.
    monkeypatch.setattr(llm, "sleep", lambda _: None)

    with JevRanker(
        movies=movies,
        popularity_ranker=popularity,
        api_key="fake-test-key",
    ) as instance:
        yield instance


def make_response(scores):
    return SimpleNamespace(
        scores={
            str(mid): SimpleNamespace(score=value)
            for mid, value in scores.items()
        },
        model="jev-1.14.0",
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=100,
        ),
    )


# --------------------------------------------------
# Successful ranking
# --------------------------------------------------

def test_correct_ranking(ranker):
    ranker.client.system_one.return_value = make_response({
        2: 4.0,
        3: 8.0,
        4: 6.0,
    })

    ranked = ranker.rank(HISTORY, CANDIDATES)

    assert ranked == [3, 4, 2]
    assert ranker.valid_response is True
    assert ranker.fallback_source is None
    assert len(ranker.attempts) == 1
    assert ranker.attempts[0]["status"] == "valid"


def test_score_conversion(ranker):
    ranker.client.system_one.return_value = make_response({
        2: 0.0,
        3: 9.0,
        4: 5.5,
    })

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.scores == {
        2: 0.5,
        3: 5.0,
        4: 3.25,
    }


def test_deterministic_tie_breaking(ranker):
    ranker.client.system_one.return_value = make_response({
        2: 6.0,
        3: 6.0,
        4: 6.0,
    })

    ranked = ranker.rank(HISTORY, CANDIDATES)

    assert ranked == [2, 3, 4]
    assert ranker.tie_statistics["unique_scores"] == 1
    assert ranker.tie_statistics["tied_candidate_fraction"] == 1.0


def test_usage_tracking(ranker):
    ranker.client.system_one.return_value = make_response({
        2: 4.0,
        3: 8.0,
        4: 6.0,
    })

    ranker.rank(HISTORY, CANDIDATES)

    attempt = ranker.attempts[0]

    assert attempt["input_tokens"] == 1000
    assert attempt["output_tokens"] == 100
    assert attempt["resolved_model"] == "jev-1.14.0"
    assert attempt["cost_usd"] == pytest.approx(0.000042)
    assert ranker.inference_time_seconds >= 0


# --------------------------------------------------
# Invalid inputs
# --------------------------------------------------

@pytest.mark.parametrize("candidates", [
    [],
    [2, 2, 3],
    [2, 3, 999],
    [1, 2, 3],
    [True, 2, 3],
    [2.0, 3, 4],
])
def test_invalid_candidates(ranker, candidates):
    with pytest.raises(ValueError):
        ranker.rank(HISTORY, candidates)

    ranker.client.system_one.assert_not_called()


@pytest.mark.parametrize("rating", [
    -1,
    0,
    6,
    float("nan"),
    float("inf"),
    True,
    "4.5",
])
def test_invalid_history_rating(ranker, rating):
    history = [{"movie_id": 1, "rating": rating}]

    with pytest.raises(ValueError):
        ranker.rank(history, CANDIDATES)

    ranker.client.system_one.assert_not_called()


def test_duplicate_history(ranker):
    history = HISTORY + HISTORY

    with pytest.raises(ValueError):
        ranker.rank(history, CANDIDATES)

    ranker.client.system_one.assert_not_called()


# --------------------------------------------------
# Invalid API responses
# --------------------------------------------------

@pytest.mark.parametrize("scores", [
    {2: 4.0, 3: 8.0},                  # Missing ID
    {2: 4.0, 3: 8.0, 999: 6.0},       # Unknown ID
    {2: -1.0, 3: 8.0, 4: 6.0},        # Below range
    {2: 10.0, 3: 8.0, 4: 6.0},        # Above range
    {2: float("nan"), 3: 8.0, 4: 6.0},
    {2: float("inf"), 3: 8.0, 4: 6.0},
    {2: True, 3: 8.0, 4: 6.0},
    {2: "4.0", 3: 8.0, 4: 6.0},
])
def test_invalid_scores_trigger_fallback(ranker, scores):
    ranker.client.system_one.return_value = make_response(scores)

    ranked = ranker.rank(HISTORY, CANDIDATES)

    assert ranked == [2, 3, 4]
    assert ranker.valid_response is False
    assert ranker.fallback_source == "popularity"
    assert ranker.client.system_one.call_count == 2

    assert [a["status"] for a in ranker.attempts] == [
        "invalid_ranking",
        "invalid_ranking",
    ]


def test_malformed_response(ranker):
    ranker.client.system_one.return_value = SimpleNamespace()

    ranked = ranker.rank(HISTORY, CANDIDATES)

    assert ranked == [2, 3, 4]
    assert ranker.valid_response is False
    assert ranker.fallback_source == "popularity"


# --------------------------------------------------
# Retry behavior
# --------------------------------------------------

def test_successful_retry(ranker):
    ranker.client.system_one.side_effect = [
        make_response({2: 4.0}),
        make_response({2: 4.0, 3: 8.0, 4: 6.0}),
    ]

    ranked = ranker.rank(HISTORY, CANDIDATES)

    assert ranked == [3, 4, 2]
    assert ranker.valid_response is True
    assert ranker.fallback_source is None

    assert [a["status"] for a in ranker.attempts] == [
        "invalid_ranking",
        "valid",
    ]

    calls = ranker.client.system_one.call_args_list
    assert calls[0] == calls[1]


# --------------------------------------------------
# Provider errors
# --------------------------------------------------

class MockProviderError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.headers = headers or {}


def test_provider_error_retry(ranker, monkeypatch):
    monkeypatch.setattr(llm, "TypeSafeError", MockProviderError)

    ranker.client.system_one.side_effect = [
        MockProviderError(503),
        make_response({2: 4.0, 3: 8.0, 4: 6.0}),
    ]

    assert ranker.rank(HISTORY, CANDIDATES) == [3, 4, 2]
    assert ranker.valid_response is True

    assert [a["status"] for a in ranker.attempts] == [
        "provider_error",
        "valid",
    ]


def test_timeout_fallback(ranker, monkeypatch):
    monkeypatch.setattr(llm, "TypeSafeError", MockProviderError)

    ranker.client.system_one.side_effect = MockProviderError(408)

    assert ranker.rank(HISTORY, CANDIDATES) == [2, 3, 4]
    assert ranker.valid_response is False
    assert ranker.fallback_source == "popularity"

    assert [a["status"] for a in ranker.attempts] == [
        "timeout",
        "timeout",
    ]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_error_halts(ranker, monkeypatch, status):
    monkeypatch.setattr(llm, "TypeSafeError", MockProviderError)

    ranker.client.system_one.side_effect = MockProviderError(status)

    with pytest.raises(RuntimeError):
        ranker.rank(HISTORY, CANDIDATES)

    assert ranker.client.system_one.call_count == 1
    assert ranker.fallback_source is None


def test_rate_limit_retry(ranker, monkeypatch):
    monkeypatch.setattr(llm, "TypeSafeError", MockProviderError)

    delays = []
    monkeypatch.setattr(llm, "sleep", delays.append)

    ranker.client.system_one.side_effect = [
        MockProviderError(429, {"Retry-After": "3"}),
        make_response({2: 4.0, 3: 8.0, 4: 6.0}),
    ]

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.valid_response is True
    assert delays == [3]


# --------------------------------------------------
# Input preservation and state management
# --------------------------------------------------

def test_inputs_not_modified(ranker):
    history = deepcopy(HISTORY)
    candidates = deepcopy(CANDIDATES)

    ranker.client.system_one.return_value = make_response({
        2: 4.0,
        3: 8.0,
        4: 6.0,
    })

    ranker.rank(history, candidates)

    assert history == HISTORY
    assert candidates == CANDIDATES


def test_state_reset_between_users(ranker):
    ranker.client.system_one.return_value = make_response({
        2: 4.0,
        3: 8.0,
        4: 6.0,
    })

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.valid_response is True
    assert ranker.scores

    ranker.client.system_one.return_value = make_response({})

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.valid_response is False
    assert ranker.fallback_source == "popularity"
    assert ranker.scores == {}
    assert ranker.tie_statistics == {}
    assert len(ranker.attempts) == 2


def test_state_reset_after_fallback(ranker):
    ranker.client.system_one.return_value = make_response({})

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.valid_response is False

    ranker.client.system_one.return_value = make_response({
        2: 4.0,
        3: 8.0,
        4: 6.0,
    })

    ranker.rank(HISTORY, CANDIDATES)

    assert ranker.valid_response is True
    assert ranker.fallback_source is None
    assert len(ranker.attempts) == 1
    assert len(ranker.scores) == 3
