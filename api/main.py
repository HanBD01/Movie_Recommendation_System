"""
FastAPI backend for the React frontend.

Uses the same recommender modules as app_v2.py:
data_loader, content, collaborative, hybrid, explanations.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from recommender.collaborative import build_user_item_matrix
from recommender.content import build_user_profile
from recommender.data_loader import (
    AVAILABLE_GENRES,
    build_movie_features,
    load_movie_data,
)
from recommender.explanations import build_explanation, load_tags
from recommender.hybrid import recommend_hybrid_movies

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


class RecommendRequest(BaseModel):
    selected_genres: list[str] = Field(default_factory=list)
    user_ratings: dict[str, float] = Field(default_factory=dict)
    relevance: float = Field(default=82, ge=5, le=100)
    novelty: float = Field(default=48, ge=5, le=100)
    variety: float = Field(default=64, ge=5, le=100)
    k: int = Field(default=10, ge=1, le=30)


app = FastAPI(
    title="Movie Recommendation System API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _load_bundle() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    movies, ratings = load_movie_data()
    tags = load_tags()
    movie_features = build_movie_features(movies=movies, ratings=ratings, m=10)
    return movies, ratings, movie_features, tags


@lru_cache(maxsize=1)
def _load_user_item_matrix() -> pd.DataFrame:
    _, ratings, _, _ = _load_bundle()
    return build_user_item_matrix(ratings)


def _parse_year(title: str) -> int | None:
    match = YEAR_PATTERN.search(title)
    return int(match.group(1)) if match else None


def _normalize_ratings(raw: dict[str, float]) -> dict[int, float]:
    normalized: dict[int, float] = {}
    for key, value in raw.items():
        try:
            movie_id = int(key)
        except (TypeError, ValueError):
            continue
        normalized[movie_id] = float(value)
    return normalized


def _map_tuner_to_hybrid(relevance: float, novelty: float) -> tuple[float, float]:
    """
    Map UI tuner weights onto the Streamlit hybrid knobs.

    Higher relevance -> more personalization (lower gamma, higher beta).
    Higher novelty -> less pure popularity pressure (lower gamma).
    """

    relevance_n = relevance / 100.0
    novelty_n = novelty / 100.0
    gamma = float(max(0.2, min(0.9, 0.85 - 0.35 * relevance_n - 0.25 * novelty_n)))
    beta = float(max(0.05, min(0.45, 0.1 + 0.35 * relevance_n)))
    return gamma, beta


def _poster_placeholder(movie_id: int) -> str:
    # Decorative placeholder; MovieLens has no poster URLs in-repo.
    return ""


def _serialize_movie(
    row: pd.Series,
    *,
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    user_ratings: dict[int, float],
    selected_genres: list[str],
    relevance: float,
    novelty: float,
    variety: float,
) -> dict[str, Any]:
    explanation = build_explanation(
        recommended_movie=row,
        user_ratings=user_ratings,
        movies=movies,
        tags=tags,
        selected_genres=selected_genres,
    )

    title = str(row["title"])
    genres = [
        genre
        for genre in str(row.get("genres", "")).split("|")
        if genre and genre != "(no genres listed)"
    ]

    genre_similarity = float(row.get("genre_similarity", 0.0) or 0.0)
    normalized_rating = float(row.get("normalized_rating", 0.0) or 0.0)
    mix_score = float(row.get("mix_score", row.get("recommendation_score", 0.0)) or 0.0)
    novelty_score = float(row.get("novelty_score", max(0.0, 1.0 - normalized_rating)))
    variety_score = float(row.get("variety_score", genre_similarity))

    tag_signals = explanation.get("tag_signals", {})
    tags_list = tag_signals.get("shared_with_liked_movies") or tag_signals.get(
        "movie_tags", []
    )

    rating_signals = [
        {
            "movieId": int(signal["movieId"]),
            "title": str(signal["title"]),
            "rating": float(signal["rating"]),
            "sharedGenres": list(signal.get("shared_genres", [])),
        }
        for signal in explanation.get("rating_signals", [])
    ]

    reason = explanation["sentences"][0] if explanation.get("sentences") else (
        "Personalized hybrid recommendation."
    )

    cf_raw = row.get("cf_score")
    cf_score = None if pd.isna(cf_raw) else float(cf_raw)

    return {
        "id": int(row["movieId"]),
        "title": title,
        "year": _parse_year(title),
        "runtime": "MovieLens",
        "genres": genres,
        "match": round(100 * max(0.0, min(1.0, genre_similarity * 0.6 + mix_score * 0.4))),
        "novelty": round(100 * max(0.0, min(1.0, novelty_score))),
        "variety": round(100 * max(0.0, min(1.0, variety_score))),
        "rating": round(float(row.get("rating_mean", normalized_rating * 5)), 1)
        if "rating_mean" in row.index and pd.notna(row.get("rating_mean"))
        else round(2.5 + 2.5 * normalized_rating, 1),
        "score": round(100 * max(0.0, min(1.0, mix_score))),
        "image": _poster_placeholder(int(row["movieId"])),
        "accent": (
            "Popularity fallback pick"
            if row.get("recommendation_source") == "Popularity Fallback"
            else "Personalized hybrid pick"
        ),
        "reason": reason,
        "tags": list(tags_list)[:5],
        "source": str(row.get("recommendation_source", "Hybrid")),
        "genreSimilarity": genre_similarity,
        "cfScore": cf_score,
        "normalizedRating": normalized_rating,
        "explanationSentences": list(explanation.get("sentences", [])),
        "ratingSignals": rating_signals,
        "tuner": {
            "relevance": relevance,
            "novelty": novelty,
            "variety": variety,
        },
    }


@app.get("/health")
def health() -> dict[str, str]:
    _load_bundle()
    return {"status": "ok"}


@app.get("/genres")
def genres() -> list[str]:
    return list(AVAILABLE_GENRES)


@app.get("/movies/search")
def movies_search(q: str = Query(min_length=1), limit: int = Query(default=12, ge=1, le=40)):
    movies, _, _, _ = _load_bundle()
    query = q.strip()
    if not query:
        return []

    matched = movies[
        movies["title"].str.contains(query, case=False, na=False, regex=False)
    ].head(limit)

    results = []
    for _, row in matched.iterrows():
        genre_list = [
            genre
            for genre in str(row["genres"]).split("|")
            if genre and genre != "(no genres listed)"
        ]
        results.append(
            {
                "movieId": int(row["movieId"]),
                "title": str(row["title"]),
                "genres": genre_list,
            }
        )
    return results


@app.post("/recommend")
def recommend(payload: RecommendRequest):
    movies, _, movie_features, tags = _load_bundle()
    user_item_matrix = _load_user_item_matrix()
    user_ratings = _normalize_ratings(payload.user_ratings)

    selected_genres = [
        genre for genre in payload.selected_genres if genre in AVAILABLE_GENRES
    ]

    user_profile = build_user_profile(
        selected_genres=selected_genres,
        user_ratings=user_ratings,
        movie_features=movie_features,
        available_genres=AVAILABLE_GENRES,
    )

    gamma, beta = _map_tuner_to_hybrid(payload.relevance, payload.novelty)
    pool_size = max(payload.k * 4, 30)

    try:
        recommendations = recommend_hybrid_movies(
            user_profile=user_profile,
            user_ratings=user_ratings,
            movie_features=movie_features,
            available_genres=AVAILABLE_GENRES,
            user_item_matrix=user_item_matrix,
            similarity_cache={},
            gamma=gamma,
            beta=beta,
            k=pool_size,
        )
    except Exception as exc:  # noqa: BLE001 - surface model failures cleanly
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if recommendations.empty:
        return []

    # Novelty: prefer lower normalized popularity.
    recommendations = recommendations.copy()
    recommendations["novelty_score"] = (
        1.0 - recommendations["normalized_rating"].fillna(0.0)
    ).clip(0.0, 1.0)

    # Variety: reward genre similarity while mixing away from pure popularity.
    recommendations["variety_score"] = (
        0.65 * recommendations["genre_similarity"].fillna(0.0)
        + 0.35 * recommendations["novelty_score"]
    ).clip(0.0, 1.0)

    relevance_w = payload.relevance
    novelty_w = payload.novelty
    variety_w = payload.variety
    total_w = max(relevance_w + novelty_w + variety_w, 1.0)

    recommendations["mix_score"] = (
        (
            relevance_w * recommendations["recommendation_score"].fillna(0.0)
            + novelty_w * recommendations["novelty_score"]
            + variety_w * recommendations["variety_score"]
        )
        / total_w
    ).clip(0.0, 1.0)

    ranked = recommendations.sort_values(
        ["mix_score", "movieId"],
        ascending=[False, True],
    ).head(payload.k)

    return [
        _serialize_movie(
            row,
            movies=movies,
            tags=tags,
            user_ratings=user_ratings,
            selected_genres=selected_genres,
            relevance=payload.relevance,
            novelty=payload.novelty,
            variety=payload.variety,
        )
        for _, row in ranked.iterrows()
    ]
