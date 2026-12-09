"""
Matrix factorization recommendations using Truncated SVD.

Fits latent user and item factors on observed ratings only. Predictions for a
known user use that user's factor vector. New-user session ratings are folded
in with least squares on the rated item factors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


@dataclass
class MFModel:
    """Fitted matrix-factorization state."""

    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_id_to_index: dict
    movie_id_to_index: dict
    user_means: np.ndarray
    global_mean: float
    user_factors: np.ndarray
    item_factors: np.ndarray
    n_components: int
    random_state: int


def fit_matrix_factorization(
    ratings: pd.DataFrame,
    n_components: int = 40,
    random_state: int = 42,
) -> MFModel:
    """
    Fit Truncated SVD on a user-mean-centered user-item matrix.

    Only the provided ratings are used. Call this on training-period ratings
    during chronological evaluation to avoid leakage from future ratings.
    """

    required = {"userId", "movieId", "rating"}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings is missing columns: {sorted(missing)}")

    if ratings.empty:
        raise ValueError("ratings must not be empty")

    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(ratings["movieId"].unique())

    n_components = int(
        min(n_components, len(user_ids) - 1, len(movie_ids) - 1)
    )
    if n_components < 1:
        raise ValueError(
            "Not enough users/movies to fit matrix factorization."
        )

    user_id_to_index = {
        int(user_id): index for index, user_id in enumerate(user_ids)
    }
    movie_id_to_index = {
        int(movie_id): index for index, movie_id in enumerate(movie_ids)
    }

    user_mean_map = ratings.groupby("userId")["rating"].mean()
    user_means = np.array(
        [float(user_mean_map.loc[user_id]) for user_id in user_ids],
        dtype=float,
    )
    global_mean = float(ratings["rating"].mean())

    rows = ratings["userId"].map(user_id_to_index).to_numpy()
    cols = ratings["movieId"].map(movie_id_to_index).to_numpy()
    centered = (
        ratings["rating"].to_numpy(dtype=float)
        - user_means[rows]
    )

    matrix = csr_matrix(
        (centered, (rows, cols)),
        shape=(len(user_ids), len(movie_ids)),
    )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
    )
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_.T

    return MFModel(
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_id_to_index=user_id_to_index,
        movie_id_to_index=movie_id_to_index,
        user_means=user_means,
        global_mean=global_mean,
        user_factors=user_factors,
        item_factors=item_factors,
        n_components=n_components,
        random_state=random_state,
    )


def _fold_in_user(
    model: MFModel,
    user_ratings: dict,
) -> tuple[np.ndarray, float]:
    """Estimate a latent user vector from an explicit rating dictionary."""

    rated_indices = []
    rated_values = []

    for movie_id, rating in user_ratings.items():
        movie_id = int(movie_id)
        if movie_id not in model.movie_id_to_index:
            continue
        rated_indices.append(model.movie_id_to_index[movie_id])
        rated_values.append(float(rating))

    if not rated_indices:
        return (
            np.zeros(model.n_components, dtype=float),
            model.global_mean,
        )

    values = np.asarray(rated_values, dtype=float)
    user_mean = float(values.mean())
    item_factors = model.item_factors[np.asarray(rated_indices)]
    centered = values - user_mean

    user_vector, *_ = np.linalg.lstsq(
        item_factors,
        centered,
        rcond=None,
    )
    return user_vector.astype(float), user_mean


def score_movies_for_user(
    model: MFModel,
    user_id: int | None = None,
    user_ratings: dict | None = None,
) -> pd.Series:
    """
    Score all known movies for a training user or a new rating profile.

    Provide either user_id (must appear in the fitted model) or user_ratings.
    """

    if user_id is not None and int(user_id) in model.user_id_to_index:
        index = model.user_id_to_index[int(user_id)]
        user_vector = model.user_factors[index]
        user_mean = float(model.user_means[index])
    elif user_ratings is not None:
        user_vector, user_mean = _fold_in_user(model, user_ratings)
    else:
        raise ValueError(
            "Provide a fitted user_id or a user_ratings dictionary."
        )

    scores = user_mean + model.item_factors @ user_vector
    return pd.Series(
        scores,
        index=model.movie_ids.astype(int),
        name="mf_score",
    )


def recommend_mf_movies(
    model: MFModel,
    movies: pd.DataFrame,
    user_id: int | None = None,
    user_ratings: dict | None = None,
    exclude_movie_ids: set | list | None = None,
    k: int = 10,
) -> pd.DataFrame:
    """
    Return the top-k matrix-factorization recommendations.

    Excludes movies already rated by the user when user_ratings or
    exclude_movie_ids are provided.
    """

    scores = score_movies_for_user(
        model=model,
        user_id=user_id,
        user_ratings=user_ratings,
    )

    excluded = set()
    if exclude_movie_ids is not None:
        excluded.update(int(movie_id) for movie_id in exclude_movie_ids)
    if user_ratings is not None:
        excluded.update(int(movie_id) for movie_id in user_ratings.keys())

    if excluded:
        keep_index = [movie_id for movie_id in scores.index if movie_id not in excluded]
        scores = scores.loc[keep_index]

    ranked = scores.sort_values(ascending=False).head(k)

    recommendations = (
        ranked.rename("mf_score")
        .reset_index()
        .rename(columns={"index": "movieId"})
    )

    movie_columns = [
        column
        for column in ["movieId", "title", "genres"]
        if column in movies.columns
    ]

    recommendations = recommendations.merge(
        movies[movie_columns],
        on="movieId",
        how="left",
    )
    recommendations["recommendation_source"] = "Matrix Factorization"
    return recommendations.reset_index(drop=True)
