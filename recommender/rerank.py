"""
Re-rank recommendation candidates by relevance, novelty, and variety.

Used by the Streamlit controls so users can change the Top-10 mix without
refitting collaborative or matrix-factorization models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _normalize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    min_value = np.nanmin(values)
    max_value = np.nanmax(values)
    if not np.isfinite(min_value) or not np.isfinite(max_value):
        return np.zeros(len(values), dtype=float)
    if max_value <= min_value:
        return np.zeros(len(values), dtype=float)
    return (values - min_value) / (max_value - min_value)


def _genre_set(genres_value) -> set[str]:
    text = str(genres_value or "")
    if not text or text == "(no genres listed)":
        return set()
    return {part for part in text.split("|") if part}


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def novelty_from_popularity(
    movie_ids,
    popularity_probability: pd.Series,
) -> np.ndarray:
    """Higher score = less frequently rated in the training/catalog sample."""

    scores = []
    for movie_id in movie_ids:
        probability = float(
            popularity_probability.get(int(movie_id), 0.0)
        )
        probability = max(probability, 1e-12)
        scores.append(-np.log2(probability))
    return _normalize_scores(np.asarray(scores, dtype=float))


def rerank_by_preferences(
    candidates: pd.DataFrame,
    popularity_probability: pd.Series,
    relevance_weight: float = 82.0,
    novelty_weight: float = 48.0,
    variety_weight: float = 64.0,
    k: int = 10,
    relevance_column: str = "recommendation_score",
) -> pd.DataFrame:
    """
    Greedy re-ranking of a relevance-ordered candidate pool.

    score = w_rel * relevance + w_nov * novelty - w_var * similarity_to_selected
    """

    if candidates is None or candidates.empty:
        return candidates.copy() if candidates is not None else pd.DataFrame()

    weights = np.array(
        [
            max(float(relevance_weight), 0.0),
            max(float(novelty_weight), 0.0),
            max(float(variety_weight), 0.0),
        ],
        dtype=float,
    )
    if weights.sum() <= 0:
        weights = np.array([1.0, 0.0, 0.0], dtype=float)
    weights = weights / weights.sum()
    w_rel, w_nov, w_var = weights.tolist()

    pool = candidates.copy().reset_index(drop=True)
    if relevance_column not in pool.columns:
        raise ValueError(
            f"candidates must include '{relevance_column}' for re-ranking."
        )

    relevance = _normalize_scores(
        pool[relevance_column].to_numpy(dtype=float)
    )
    novelty = novelty_from_popularity(
        pool["movieId"].tolist(),
        popularity_probability,
    )
    genre_sets = [_genre_set(value) for value in pool["genres"].tolist()]

    selected_indices: list[int] = []
    remaining = set(range(len(pool)))

    while remaining and len(selected_indices) < k:
        best_index = None
        best_score = -np.inf
        best_tie = None

        for index in remaining:
            if selected_indices:
                max_sim = max(
                    _jaccard_similarity(genre_sets[index], genre_sets[chosen])
                    for chosen in selected_indices
                )
            else:
                max_sim = 0.0

            score = (
                w_rel * relevance[index]
                + w_nov * novelty[index]
                - w_var * max_sim
            )
            tie = (
                score,
                relevance[index],
                novelty[index],
                -int(pool.loc[index, "movieId"]),
            )
            if best_index is None or tie > best_tie:
                best_index = index
                best_score = score
                best_tie = tie

        selected_indices.append(best_index)
        remaining.remove(best_index)

        pool.loc[best_index, "novelty_score"] = float(novelty[best_index])
        pool.loc[best_index, "tradeoff_score"] = float(best_score)

    ranked = pool.loc[selected_indices].copy().reset_index(drop=True)
    ranked["relevance_weight"] = w_rel
    ranked["novelty_weight"] = w_nov
    ranked["variety_weight"] = w_var
    return ranked
