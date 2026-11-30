"""Reusable recommendation algorithms for the MovieLens Streamlit app."""

from .evaluation import (
    chronological_user_split,
    evaluate_methods_chronological,
    summarize_method_metrics,
)
from .matrix_factorization import (
    fit_matrix_factorization,
    recommend_mf_movies,
    score_movies_for_user,
)

__all__ = [
    "chronological_user_split",
    "evaluate_methods_chronological",
    "fit_matrix_factorization",
    "recommend_mf_movies",
    "score_movies_for_user",
    "summarize_method_metrics",
]
