"""
Build recommendation explanations from user ratings and MovieLens tags.
"""

from __future__ import annotations

import pandas as pd

from .data_loader import AVAILABLE_GENRES, DATA_DIR


def load_tags(path=None) -> pd.DataFrame:
    """Load MovieLens tags for explanation support."""

    tag_path = path or (DATA_DIR / "tags.csv")
    return pd.read_csv(tag_path)


def _movie_genre_set(movie_row: pd.Series) -> set[str]:
    genres = str(movie_row.get("genres", "") or "")
    if not genres or genres == "(no genres listed)":
        return set()
    return {genre for genre in genres.split("|") if genre}


def influential_ratings(
    recommended_movie: pd.Series,
    user_ratings: dict,
    movies: pd.DataFrame,
    top_n: int = 3,
    liked_threshold: float = 4.0,
) -> list[dict]:
    """
    Find the user's ratings that most support a recommendation.

    Preference goes to liked movies (rating >= liked_threshold) that share
    genres with the recommended title.
    """

    if not user_ratings:
        return []

    recommended_genres = _movie_genre_set(recommended_movie)
    movie_lookup = movies.set_index("movieId")

    scored = []
    for movie_id, rating in user_ratings.items():
        movie_id = int(movie_id)
        if movie_id not in movie_lookup.index:
            continue

        rated_movie = movie_lookup.loc[movie_id]
        rated_genres = _movie_genre_set(rated_movie)
        shared = recommended_genres & rated_genres
        liked_bonus = 1.0 if float(rating) >= liked_threshold else 0.0
        score = (len(shared) * 2.0) + liked_bonus + (float(rating) / 5.0)

        if not shared and float(rating) < liked_threshold:
            continue

        scored.append(
            {
                "movieId": movie_id,
                "title": str(rated_movie["title"]),
                "rating": float(rating),
                "shared_genres": sorted(shared),
                "score": score,
            }
        )

    scored.sort(
        key=lambda item: (
            item["score"],
            item["rating"],
            item["title"],
        ),
        reverse=True,
    )
    return scored[:top_n]


def influential_tags(
    recommended_movie_id: int,
    user_ratings: dict,
    tags: pd.DataFrame,
    liked_threshold: float = 4.0,
    top_n: int = 5,
) -> dict:
    """
    Collect tags on the recommended movie and tags shared with liked movies.
    """

    recommended_movie_id = int(recommended_movie_id)
    movie_tags = (
        tags.loc[tags["movieId"] == recommended_movie_id, "tag"]
        .astype(str)
        .str.strip()
    )
    movie_tag_list = (
        movie_tags[movie_tags != ""]
        .value_counts()
        .head(top_n)
        .index.tolist()
    )

    liked_movie_ids = [
        int(movie_id)
        for movie_id, rating in user_ratings.items()
        if float(rating) >= liked_threshold
    ]

    shared_tags: list[str] = []
    if liked_movie_ids and not movie_tags.empty:
        liked_tags = set(
            tags.loc[tags["movieId"].isin(liked_movie_ids), "tag"]
            .astype(str)
            .str.strip()
            .tolist()
        )
        recommended_tag_set = set(movie_tags.str.strip().tolist())
        shared_tags = sorted(
            tag for tag in (liked_tags & recommended_tag_set) if tag
        )[:top_n]

    return {
        "movie_tags": movie_tag_list,
        "shared_with_liked_movies": shared_tags,
    }


def build_explanation(
    recommended_movie: pd.Series,
    user_ratings: dict,
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    selected_genres: list[str] | None = None,
) -> dict:
    """Assemble rating, tag, and genre explanation signals for one movie."""

    selected_genres = selected_genres or []
    movie_genres = _movie_genre_set(recommended_movie)
    matched_genres = [
        genre for genre in selected_genres if genre in movie_genres
    ]

    rating_signals = influential_ratings(
        recommended_movie=recommended_movie,
        user_ratings=user_ratings,
        movies=movies,
    )
    tag_signals = influential_tags(
        recommended_movie_id=int(recommended_movie["movieId"]),
        user_ratings=user_ratings,
        tags=tags,
    )

    sentences = []
    for signal in rating_signals:
        shared = signal["shared_genres"]
        if shared:
            sentences.append(
                f"Because you rated {signal['title']} "
                f"{signal['rating']:.1f} stars and it shares "
                f"{', '.join(shared)}."
            )
        else:
            sentences.append(
                f"Because you rated {signal['title']} "
                f"{signal['rating']:.1f} stars."
            )

    if tag_signals["shared_with_liked_movies"]:
        sentences.append(
            "Shared tags with movies you liked: "
            + ", ".join(tag_signals["shared_with_liked_movies"])
            + "."
        )
    elif tag_signals["movie_tags"]:
        sentences.append(
            "MovieLens tags on this title: "
            + ", ".join(tag_signals["movie_tags"])
            + "."
        )

    if matched_genres:
        sentences.append(
            "Matches your selected genres: "
            + ", ".join(matched_genres)
            + "."
        )

    if not sentences:
        sentences.append(
            "Not enough overlapping ratings or tags were available, "
            "so this pick relies mainly on genre/popularity signals."
        )

    return {
        "matched_genres": matched_genres,
        "rating_signals": rating_signals,
        "tag_signals": tag_signals,
        "sentences": sentences,
    }
