"""Reusable recommendation algorithms for the MovieLens Streamlit app."""

from .evaluation import (
    chronological_user_split,
    evaluate_methods_chronological,
    summarize_method_metrics,
)
from .explanations import build_explanation, load_tags
from .matrix_factorization import (
    fit_matrix_factorization,
    recommend_mf_movies,
    score_movies_for_user,
)
from .rerank import rerank_by_preferences

__all__ = [
    "build_explanation",
    "chronological_user_split",
    "evaluate_methods_chronological",
    "fit_matrix_factorization",
    "load_tags",
    "recommend_mf_movies",
    "rerank_by_preferences",
    "score_movies_for_user",
    "summarize_method_metrics",
]
