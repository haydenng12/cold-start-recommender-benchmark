
"""Collaborative filtering using regularized matrix factorization.

Global movie factors are trained using training users only.
Unseen users are handled through ridge-regression fold-in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class CollaborativeFilteringRanker:
    """Matrix factorization ranker with user fold-in."""

    def __init__(
        self,
        n_factors: int = 32,
        learning_rate: float = 0.005,
        regularization: float = 0.02,
        epochs: int = 25,
        fold_in_regularization: float = 1.0,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.epochs = epochs
        self.fold_in_regularization = fold_in_regularization
        self.seed = seed

        self.is_fitted = False

        # Learned global parameters
        self.global_mean = 0.0
        self.movie_biases = {}
        self.movie_factors = {}
        self.training_rmse = []

    def fit(self, train_ratings: pd.DataFrame):
        """Train global matrix factorization parameters using SGD."""

        required = {"user_id", "movie_id", "rating"}
        if not required.issubset(train_ratings.columns):
            raise ValueError(f"Missing columns: {required - set(train_ratings.columns)}")

        if train_ratings.empty:
            raise ValueError("Training data cannot be empty.")

        if train_ratings.duplicated(["user_id", "movie_id"]).any():
            raise ValueError("Duplicate user-movie ratings found.")

        if not np.isfinite(train_ratings["rating"]).all():
            raise ValueError("Ratings must be finite.")

        df = train_ratings[["user_id", "movie_id", "rating"]].copy()

        # Convert external IDs into contiguous matrix indices.
        user_ids = sorted(df["user_id"].unique())
        movie_ids = sorted(df["movie_id"].unique())

        user_to_idx = {uid: i for i, uid in enumerate(user_ids)}
        movie_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

        users = df["user_id"].map(user_to_idx).to_numpy(dtype=np.int64)
        movies = df["movie_id"].map(movie_to_idx).to_numpy(dtype=np.int64)
        ratings = df["rating"].to_numpy(dtype=np.float64)

        n_users = len(user_ids)
        n_movies = len(movie_ids)

        self.global_mean = float(ratings.mean())

        # Initialize parameters.
        rng = np.random.default_rng(self.seed)

        user_biases = np.zeros(n_users)
        movie_biases = np.zeros(n_movies)

        user_factors = rng.normal(
            0, 0.05, (n_users, self.n_factors)
        )
        movie_factors = rng.normal(
            0, 0.05, (n_movies, self.n_factors)
        )

        # Stochastic gradient descent.
        self.training_rmse = []

        for epoch in range(self.epochs):
            order = rng.permutation(len(ratings))

            for idx in order:
                u = users[idx]
                i = movies[idx]
                actual = ratings[idx]

                # Current prediction and error.
                prediction = (
                    self.global_mean
                    + user_biases[u]
                    + movie_biases[i]
                    + np.dot(user_factors[u], movie_factors[i])
                )

                error = actual - prediction

                # Preserve old vectors for simultaneous updates.
                p_old = user_factors[u].copy()
                q_old = movie_factors[i].copy()

                # Update biases.
                user_biases[u] += self.learning_rate * (
                    error - self.regularization * user_biases[u]
                )

                movie_biases[i] += self.learning_rate * (
                    error - self.regularization * movie_biases[i]
                )

                # Update latent factors.
                user_factors[u] += self.learning_rate * (
                    error * q_old
                    - self.regularization * p_old
                )

                movie_factors[i] += self.learning_rate * (
                    error * p_old
                    - self.regularization * q_old
                )

            # Record training RMSE after each epoch.
            predictions = (
                self.global_mean
                + user_biases[users]
                + movie_biases[movies]
                + np.sum(user_factors[users] * movie_factors[movies], axis=1)
            )

            rmse = float(np.sqrt(np.mean((ratings - predictions) ** 2)))
            self.training_rmse.append(rmse)

        # Store movie parameters using original movie IDs.
        self.movie_biases = {
            int(mid): float(movie_biases[idx])
            for mid, idx in movie_to_idx.items()
        }

        self.movie_factors = {
            int(mid): movie_factors[idx].copy()
            for mid, idx in movie_to_idx.items()
        }

        self.is_fitted = True

        return self

    def fold_in(self, user_history: list[dict]):
        """Estimate an unseen user's bias and latent factors using ridge regression.

        Returns:
            (user_bias, user_factors)
        """

        if not self.is_fitted:
            raise RuntimeError("Call fit() before fold_in().")

        usable = [
            record for record in user_history
            if int(record["movie_id"]) in self.movie_factors
        ]

        # No usable history: use global movie estimates.
        if not usable:
            return 0.0, np.zeros(self.n_factors)

        # Construct the regression matrix.
        X = []
        y = []

        for record in usable:
            movie_id = int(record["movie_id"])
            rating = float(record["rating"])

            row = np.concatenate((
                [1.0],
                self.movie_factors[movie_id]
            ))

            target = (
                rating
                - self.global_mean
                - self.movie_biases[movie_id]
            )

            X.append(row)
            y.append(target)

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # Ridge regression:
        # theta = (X.T X + lambda I)^-1 X.T y
        # Penalty applies to both user bias and latent factors.
        identity = np.eye(self.n_factors + 1)

        theta = np.linalg.solve(
            X.T @ X + self.fold_in_regularization * identity,
            X.T @ y
        )

        user_bias = float(theta[0])
        user_factors = theta[1:]

        return user_bias, user_factors

    def predict(
        self,
        user_history: list[dict],
        movie_ids: list[int]
    ) -> dict[int, float]:
        """Predict ratings for candidate movies."""

        if not self.is_fitted:
            raise RuntimeError("Call fit() before predict().")

        user_bias, user_factors = self.fold_in(user_history)

        predictions = {}

        for movie_id in movie_ids:
            movie_id = int(movie_id)

            if movie_id not in self.movie_factors:
                raise ValueError(
                    f"Movie {movie_id} is outside the training catalog."
                )

            score = (
                self.global_mean
                + self.movie_biases[movie_id]
                + user_bias
                + np.dot(self.movie_factors[movie_id], user_factors)
            )

            predictions[movie_id] = float(score)

        return predictions

    def rank(
        self,
        user_history: list[dict],
        candidate_movies: list[int]
    ) -> list[int]:
        """Return every candidate, sorted by predicted rating."""

        predictions = self.predict(user_history, candidate_movies)

        return sorted(
            predictions,
            key=lambda movie_id: (
                -predictions[movie_id],
                movie_id
            )
        )
