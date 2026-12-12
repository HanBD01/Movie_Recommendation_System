
import streamlit as st
import pandas as pd

from recommender.data_loader import (
    load_movie_data,
    build_movie_features,
    AVAILABLE_GENRES
)

from recommender.content import build_user_profile
from recommender.collaborative import build_user_item_matrix
from recommender.evaluation import movie_popularity_probability
from recommender.explanations import build_explanation, load_tags
from recommender.hybrid import recommend_hybrid_movies
from recommender.rerank import rerank_by_preferences

DEFAULT_RELEVANCE = 82
DEFAULT_NOVELTY = 48
DEFAULT_VARIETY = 64
CANDIDATE_POOL_SIZE = 60


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write(
    "Discover personalized movie recommendations "
    "based on your favorite genres and movie ratings."
)


# --------------------------------------------------
# 2. Data loading
# --------------------------------------------------

@st.cache_data
def load_data():
    movies, ratings = load_movie_data()
    tags = load_tags()

    movie_features = build_movie_features(
        movies=movies,
        ratings=ratings,
        m=10
    )
    popularity_probability = movie_popularity_probability(ratings)

    return movies, ratings, movie_features, tags, popularity_probability


@st.cache_resource
def load_cf_matrix():
    _, ratings = load_movie_data()
    return build_user_item_matrix(ratings)


movies, ratings, movie_features, tags, popularity_probability = load_data()
user_item_matrix = load_cf_matrix()


# --------------------------------------------------
# 3. User session state
# --------------------------------------------------

if "user_ratings" not in st.session_state:
    st.session_state.user_ratings = {}

if "similarity_cache" not in st.session_state:
    st.session_state.similarity_cache = {}

if "candidate_pool" not in st.session_state:
    st.session_state.candidate_pool = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "relevance_weight" not in st.session_state:
    st.session_state.relevance_weight = DEFAULT_RELEVANCE

if "novelty_weight" not in st.session_state:
    st.session_state.novelty_weight = DEFAULT_NOVELTY

if "variety_weight" not in st.session_state:
    st.session_state.variety_weight = DEFAULT_VARIETY


# --------------------------------------------------
# 4. Favorite genre selection
# --------------------------------------------------

st.subheader("1. Select Your Favorite Genres")

def clear_recommendations():
    st.session_state.candidate_pool = None
    st.session_state.recommendations = None


selected_genres = st.multiselect(
    "Choose your favorite movie genres.",
    options=AVAILABLE_GENRES,
    default=["Action", "Sci-Fi"],
    on_change=clear_recommendations
)


# --------------------------------------------------
# 5. Movie search and rating
# --------------------------------------------------

st.subheader("2. Rate Movies")

search_keyword = st.text_input(
    "Search for a movie to rate.",
    placeholder="e.g., Matrix, Toy Story, Titanic"
)

if search_keyword.strip():

    matched_movies = movies[
        movies["title"].str.contains(
            search_keyword.strip(),
            case=False,
            na=False,
            regex=False
        )
    ].copy()

    if matched_movies.empty:
        st.info("No movies found.")

    else:
        selected_movie_id = st.selectbox(
            "Select a movie.",
            options=matched_movies["movieId"].tolist(),
            format_func=lambda movie_id: (
                matched_movies.loc[
                    matched_movies["movieId"] == movie_id,
                    "title"
                ].iloc[0]
            )
        )

        current_rating = st.session_state.user_ratings.get(
            selected_movie_id, 3.5
        )

        rating = st.select_slider(
            "Select your rating.",
            options=[
                0.5, 1.0, 1.5, 2.0, 2.5,
                3.0, 3.5, 4.0, 4.5, 5.0
            ],
            value=current_rating
        )

        if st.button("Save Rating"):
            st.session_state.user_ratings[
                selected_movie_id
            ] = rating

            clear_recommendations()

            st.success("Your rating has been saved.")


# --------------------------------------------------
# 6. Rated movie list
# --------------------------------------------------

st.subheader("3. My Rated Movies")

if not st.session_state.user_ratings:

    st.info("You haven't rated any movies yet.")

else:

    rated_df = pd.DataFrame([
        {
            "movieId": movie_id,
            "rating": rating
        }
        for movie_id, rating
        in st.session_state.user_ratings.items()
    ])

    rated_df = rated_df.merge(
        movies[["movieId", "title"]],
        on="movieId",
        how="left"
    )

    st.dataframe(
        rated_df[
            ["title", "rating"]
        ].rename(columns={
            "title": "Movie",
            "rating": "My Rating"
        }),
        hide_index=True,
        use_container_width=True
    )

    remove_movie_id = st.selectbox(
        "Select a movie to remove",
        options=list(st.session_state.user_ratings.keys()),
        format_func=lambda movie_id: (
            movies.loc[
                movies["movieId"] == movie_id,
                "title"
            ].iloc[0]
        )
    )

    if st.button("Remove Rating"):
        del st.session_state.user_ratings[remove_movie_id]
        clear_recommendations()
        st.rerun()


# --------------------------------------------------
# 7. Tune relevance / novelty / variety
# --------------------------------------------------

st.subheader("4. Tune Your Recommendations")
st.caption(
    "Adjust the mix, then generate or refresh recommendations. "
    "Relevance follows your taste, novelty favors less common titles, "
    "and variety spreads genres across the Top-10."
)

tuner_col1, tuner_col2, tuner_col3, tuner_reset = st.columns([3, 3, 3, 1])

with tuner_col1:
    relevance_weight = st.slider(
        "Relevance",
        min_value=5,
        max_value=100,
        help="Match my taste",
        key="relevance_weight",
    )

with tuner_col2:
    novelty_weight = st.slider(
        "Novelty",
        min_value=5,
        max_value=100,
        help="Show more hidden gems",
        key="novelty_weight",
    )

with tuner_col3:
    variety_weight = st.slider(
        "Variety",
        min_value=5,
        max_value=100,
        help="Mix genres in the Top-10",
        key="variety_weight",
    )

with tuner_reset:
    st.write("")
    st.write("")
    if st.button("Reset", use_container_width=True):
        st.session_state.relevance_weight = DEFAULT_RELEVANCE
        st.session_state.novelty_weight = DEFAULT_NOVELTY
        st.session_state.variety_weight = DEFAULT_VARIETY
        st.rerun()


def apply_tradeoff_rerank(candidate_pool: pd.DataFrame) -> pd.DataFrame:
    return rerank_by_preferences(
        candidates=candidate_pool,
        popularity_probability=popularity_probability,
        relevance_weight=relevance_weight,
        novelty_weight=novelty_weight,
        variety_weight=variety_weight,
        k=10,
    )


# --------------------------------------------------
# 8. Hybrid movie recommendations
# --------------------------------------------------

st.subheader("5. Personalized Movie Recommendations")

generate_col, refresh_col = st.columns([3, 2])

with generate_col:
    generate_clicked = st.button(
        "Get Recommendations",
        type="primary",
        use_container_width=True,
    )

with refresh_col:
    refresh_clicked = st.button(
        "Apply Slider Mix to Current Pool",
        use_container_width=True,
        disabled=st.session_state.candidate_pool is None,
    )

if generate_clicked:
    user_profile = build_user_profile(
        selected_genres=selected_genres,
        user_ratings=st.session_state.user_ratings,
        movie_features=movie_features,
        available_genres=AVAILABLE_GENRES
    )

    with st.spinner("Generating your recommendations..."):
        candidate_pool = recommend_hybrid_movies(
            user_profile=user_profile,
            user_ratings=st.session_state.user_ratings,
            movie_features=movie_features,
            available_genres=AVAILABLE_GENRES,
            user_item_matrix=user_item_matrix,
            similarity_cache=st.session_state.similarity_cache,
            gamma=0.8,
            beta=0.2,
            k=CANDIDATE_POOL_SIZE,
        )
        st.session_state.candidate_pool = candidate_pool
        st.session_state.recommendations = apply_tradeoff_rerank(
            candidate_pool
        )

if refresh_clicked and st.session_state.candidate_pool is not None:
    st.session_state.recommendations = apply_tradeoff_rerank(
        st.session_state.candidate_pool
    )


# --------------------------------------------------
# 9. Display Recommendation Cards
# --------------------------------------------------

if st.session_state.recommendations is not None:

    recommendations = st.session_state.recommendations

    if recommendations.empty:
        st.warning("No recommendations are available.")

    else:
        st.success(
            f"Showing {len(recommendations)} recommendations "
            f"from a pool of "
            f"{0 if st.session_state.candidate_pool is None else len(st.session_state.candidate_pool)} "
            "candidates."
        )
        st.caption(
            "Current mix — "
            f"relevance {relevance_weight}, "
            f"novelty {novelty_weight}, "
            f"variety {variety_weight}. "
            "Use Apply Slider Mix after moving the sliders."
        )

        st.subheader("Top 10 Recommended Movies")

        col1, col2 = st.columns(2)

        for i, (_, movie) in enumerate(
            recommendations.iterrows()
        ):

            column = col1 if i % 2 == 0 else col2

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"### {i + 1}. {movie['title']}"
                    )

                    genre_text = movie["genres"].replace(
                        "|", " · "
                    )

                    st.caption(genre_text)

                    score = float(
                        movie.get(
                            "tradeoff_score",
                            movie["recommendation_score"],
                        )
                    )
                    display_score = min(max(score, 0.0), 1.0)

                    st.write(
                        f"**Tradeoff Score: {score:.4f}**"
                    )

                    st.progress(display_score)

                    if "novelty_score" in movie and pd.notna(
                        movie["novelty_score"]
                    ):
                        st.caption(
                            "Novelty signal: "
                            f"{float(movie['novelty_score']):.3f}"
                        )

                    source = movie[
                        "recommendation_source"
                    ]

                    if source == "Hybrid":
                        st.caption(
                            "Recommendation Method: Hybrid + tradeoff re-rank"
                        )
                    else:
                        st.caption(
                            "Recommendation Method: Popularity Fallback + tradeoff re-rank"
                        )

                    with st.expander("Why This Movie?"):

                        explanation = build_explanation(
                            recommended_movie=movie,
                            user_ratings=st.session_state.user_ratings,
                            movies=movies,
                            tags=tags,
                            selected_genres=selected_genres,
                        )

                        if source == "Popularity Fallback":
                            st.write(
                                "This movie was added by popularity "
                                "fallback because there were not enough "
                                "personalized candidates."
                            )

                        st.markdown("**What influenced this pick**")
                        for sentence in explanation["sentences"]:
                            st.write(f"- {sentence}")

                        if explanation["rating_signals"]:
                            st.markdown("**Ratings that supported this pick**")
                            for signal in explanation["rating_signals"]:
                                shared = signal["shared_genres"]
                                shared_text = (
                                    ", ".join(shared) if shared else "general taste"
                                )
                                st.write(
                                    f"- {signal['title']}: "
                                    f"{signal['rating']:.1f} stars "
                                    f"({shared_text})"
                                )

                        tag_signals = explanation["tag_signals"]
                        if tag_signals["shared_with_liked_movies"]:
                            st.markdown("**Tags shared with movies you liked**")
                            st.write(
                                ", ".join(
                                    tag_signals["shared_with_liked_movies"]
                                )
                            )
                        elif tag_signals["movie_tags"]:
                            st.markdown("**Tags on this movie**")
                            st.write(", ".join(tag_signals["movie_tags"]))
                        else:
                            st.caption(
                                "No MovieLens tags were available for this title."
                            )

                        if source != "Popularity Fallback":
                            st.write(
                                "Genre Similarity: "
                                f"{movie['genre_similarity']:.4f}"
                            )

                            if pd.notna(movie["cf_score"]):
                                st.write(
                                    "Collaborative Filtering Score: "
                                    f"{movie['cf_score']:.4f}"
                                )
                            else:
                                st.write(
                                    "No collaborative filtering score "
                                    "was available for this movie."
                                )

                        st.write(
                            "Normalized Weighted Rating: "
                            f"{movie['normalized_rating']:.4f}"
                        )
                        st.write(
                            "Relevance weight / Novelty weight / Variety weight: "
                            f"{relevance_weight} / {novelty_weight} / {variety_weight}"
                        )
