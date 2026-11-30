"""
Chronological evaluation helpers for popularity, item-item CF, and MF.

Splits and metrics follow docs/target_and_leakage.md:
relevant holdout items are ratings >= 4.0, and models train on earlier ratings only.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .collaborative import build_user_item_matrix
from .matrix_factorization import (
    fit_matrix_factorization,
    recommend_mf_movies,
)

RELEVANCE_THRESHOLD = 4.0
DEFAULT_K = 10
RANDOM_SEED = 42


def chronological_user_split(
    ratings: pd.DataFrame,
    test_fraction: float = 0.2,
    min_ratings: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's earlier ratings to train and later ratings to test."""

    ordered = ratings.sort_values(
        ["userId", "timestamp", "movieId"]
    ).copy()

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ordered.groupby("userId", sort=False):
        if len(group) < min_ratings:
            continue

        test_count = max(1, int(len(group) * test_fraction))
        train_count = len(group) - test_count
        if train_count < 1:
            continue

        train_parts.append(group.iloc[:train_count])
        test_parts.append(group.iloc[train_count:])

    if not train_parts:
        raise ValueError("No users met the minimum rating requirement.")

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def precision_at_k(recommended_ids, relevant_ids, k: int = DEFAULT_K) -> float:
    if k <= 0:
        return 0.0
    recommended = list(recommended_ids)[:k]
    if not recommended:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(movie_id in relevant for movie_id in recommended)
    return hits / k


def recall_at_k(recommended_ids, relevant_ids, k: int = DEFAULT_K) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return np.nan
    recommended = list(recommended_ids)[:k]
    hits = sum(movie_id in relevant for movie_id in recommended)
    return hits / len(relevant)


def ndcg_at_k(recommended_ids, relevant_ids, k: int = DEFAULT_K) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return np.nan

    recommended = list(recommended_ids)[:k]
    dcg = 0.0
    for rank, movie_id in enumerate(recommended, start=1):
        if movie_id in relevant:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def relevant_movies_from_ratings(
    user_ratings: pd.DataFrame,
    threshold: float = RELEVANCE_THRESHOLD,
) -> list[int]:
    return (
        user_ratings.loc[user_ratings["rating"] >= threshold, "movieId"]
        .astype(int)
        .tolist()
    )


def build_popularity_table(train_ratings: pd.DataFrame) -> pd.DataFrame:
    """Train-only popularity scores from rating count and mean."""

    stats = (
        train_ratings.groupby("movieId")["rating"]
        .agg(rating_count="count", rating_mean="mean")
        .reset_index()
    )
    global_mean = float(train_ratings["rating"].mean())
    m = 10
    v = stats["rating_count"]
    stats["weighted_rating"] = (
        (v / (v + m)) * stats["rating_mean"]
        + (m / (v + m)) * global_mean
    )
    return stats.sort_values(
        ["weighted_rating", "rating_count", "movieId"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def recommend_popular_movies(
    popularity_table: pd.DataFrame,
    exclude_movie_ids: set | list | None = None,
    k: int = DEFAULT_K,
) -> list[int]:
    excluded = set(int(movie_id) for movie_id in (exclude_movie_ids or []))
    ranked = popularity_table[
        ~popularity_table["movieId"].isin(excluded)
    ]
    return ranked["movieId"].astype(int).head(k).tolist()


def fit_item_item_cf(
    train_ratings: pd.DataFrame,
    min_common_users: int = 5,
) -> dict:
    """
    Fit a cosine item-item model once for offline evaluation.

    Uses the transpose of the user-mean-centered rating matrix so similarities
    are computed in one batch instead of per-target Pearson scans.
    """

    matrix = build_user_item_matrix(train_ratings)
    user_means = matrix.mean(axis=1)
    centered = matrix.sub(user_means, axis=0)
    item_vectors = centered.fillna(0.0).T

    similarity = cosine_similarity(item_vectors.to_numpy(dtype=float))
    common = (
        matrix.notna().astype(int).T
        @ matrix.notna().astype(int)
    ).to_numpy()

    similarity = np.where(common >= min_common_users, similarity, 0.0)
    np.fill_diagonal(similarity, 0.0)

    movie_ids = item_vectors.index.astype(int).to_numpy()
    movie_id_to_index = {
        int(movie_id): index for index, movie_id in enumerate(movie_ids)
    }

    return {
        "movie_ids": movie_ids,
        "movie_id_to_index": movie_id_to_index,
        "similarity": similarity.astype(float),
        "baseline": 3.5,
    }


def recommend_item_cf_movies(
    item_cf_model: dict,
    user_ratings: dict,
    k: int = DEFAULT_K,
) -> list[int]:
    """Score catalog movies with item-item CF and return Top-k IDs."""

    movie_ids = item_cf_model["movie_ids"]
    index_map = item_cf_model["movie_id_to_index"]
    similarity = item_cf_model["similarity"]
    baseline = float(item_cf_model["baseline"])

    numerator = np.zeros(len(movie_ids), dtype=float)
    denominator = np.zeros(len(movie_ids), dtype=float)

    rated_indices = []
    for movie_id, rating in user_ratings.items():
        movie_id = int(movie_id)
        if movie_id not in index_map:
            continue
        idx = index_map[movie_id]
        rated_indices.append(idx)
        preference = float(rating) - baseline
        weights = np.clip(similarity[idx], a_min=0.0, a_max=None)
        numerator += weights * preference
        denominator += weights

    if not rated_indices:
        return []

    scores = numerator / (denominator + 0.5)
    scores[np.asarray(rated_indices, dtype=int)] = -np.inf

    top_indices = np.argpartition(-scores, range(min(k, len(scores))))[:k]
    top_indices = top_indices[np.argsort(-scores[top_indices])]
    return [int(movie_ids[index]) for index in top_indices]


def evaluate_user_recommendations(
    recommended_ids,
    relevant_ids,
    k: int = DEFAULT_K,
) -> dict:
    recommended_ids = list(recommended_ids)[:k]
    relevant_ids = list(relevant_ids)
    return {
        "precision": precision_at_k(recommended_ids, relevant_ids, k=k),
        "recall": recall_at_k(recommended_ids, relevant_ids, k=k),
        "ndcg": ndcg_at_k(recommended_ids, relevant_ids, k=k),
        "hit": float(
            len(set(recommended_ids) & set(relevant_ids)) > 0
        ),
        "n_recommended": len(recommended_ids),
        "n_relevant": len(relevant_ids),
    }


def evaluate_methods_chronological(
    movies: pd.DataFrame,
    train_ratings: pd.DataFrame,
    test_ratings: pd.DataFrame,
    k: int = DEFAULT_K,
    n_mf_components: int = 40,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Compare popularity, item-item CF, and matrix factorization on one split.
    """

    popularity_table = build_popularity_table(train_ratings)
    item_cf_model = fit_item_item_cf(train_ratings)
    mf_model = fit_matrix_factorization(
        train_ratings,
        n_components=n_mf_components,
        random_state=random_state,
    )

    rows: list[dict] = []

    train_by_user = {
        int(user_id): group
        for user_id, group in train_ratings.groupby("userId")
    }
    test_by_user = {
        int(user_id): group
        for user_id, group in test_ratings.groupby("userId")
    }

    for user_id, user_test in test_by_user.items():
        if user_id not in train_by_user:
            continue

        user_train = train_by_user[user_id]
        relevant_ids = relevant_movies_from_ratings(user_test)
        if not relevant_ids:
            continue

        exclude_ids = set(user_train["movieId"].astype(int))
        user_rating_map = (
            user_train.set_index("movieId")["rating"].astype(float).to_dict()
        )

        method_recommendations = {
            "Popularity": recommend_popular_movies(
                popularity_table,
                exclude_movie_ids=exclude_ids,
                k=k,
            ),
            "ItemCF": recommend_item_cf_movies(
                item_cf_model,
                user_ratings=user_rating_map,
                k=k,
            ),
            "MatrixFactorization": recommend_mf_movies(
                model=mf_model,
                movies=movies,
                user_id=user_id,
                exclude_movie_ids=exclude_ids,
                k=k,
            )["movieId"].astype(int).tolist(),
        }

        for method_name, recommended_ids in method_recommendations.items():
            metrics = evaluate_user_recommendations(
                recommended_ids,
                relevant_ids,
                k=k,
            )
            rows.append(
                {
                    "userId": user_id,
                    "method": method_name,
                    "recommended_ids": recommended_ids,
                    "relevant_ids": relevant_ids,
                    "train_rating_count": int(len(user_train)),
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


def summarize_method_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """Average ranking metrics by method."""

    summary = (
        results.groupby("method", sort=False)
        .agg(
            users=("userId", "nunique"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            ndcg=("ndcg", "mean"),
            hit_rate=("hit", "mean"),
        )
        .reset_index()
    )
    return summary.rename(
        columns={
            "precision": "Precision@10",
            "recall": "Recall@10",
            "ndcg": "NDCG@10",
            "hit_rate": "HitRate@10",
        }
    )
