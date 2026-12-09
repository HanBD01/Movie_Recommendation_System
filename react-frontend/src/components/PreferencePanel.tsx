import { useEffect, useState } from "react";
import type { SearchMovie } from "../types/movie";
import { searchMovies } from "../services/api";
import { Icon } from "./Icon";

type PreferencePanelProps = {
  open: boolean;
  availableGenres: string[];
  selectedGenres: string[];
  userRatings: Record<number, number>;
  movieTitles: Record<number, string>;
  onClose: () => void;
  onToggleGenre: (genre: string) => void;
  onSaveRating: (movieId: number, title: string, rating: number) => void;
  onRemoveRating: (movieId: number) => void;
};

const RATING_OPTIONS = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];

export function PreferencePanel({
  open,
  availableGenres,
  selectedGenres,
  userRatings,
  movieTitles,
  onClose,
  onToggleGenre,
  onSaveRating,
  onRemoveRating,
}: PreferencePanelProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchMovie[]>([]);
  const [selectedMovie, setSelectedMovie] = useState<SearchMovie | null>(null);
  const [rating, setRating] = useState(3.5);
  const [searchError, setSearchError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || query.trim().length < 2) {
      setResults([]);
      return;
    }

    const handle = window.setTimeout(() => {
      searchMovies(query.trim())
        .then((movies) => {
          setResults(movies);
          setSearchError(null);
        })
        .catch(() => {
          setResults([]);
          setSearchError("Search requires the Python API to be running.");
        });
    }, 250);

    return () => window.clearTimeout(handle);
  }, [open, query]);

  if (!open) {
    return null;
  }

  return (
    <div className="preference-overlay" role="dialog" aria-modal="true">
      <div className="preference-panel">
        <div className="preference-header">
          <div>
            <p className="eyebrow blue">Taste profile</p>
            <h2>Refine your preferences</h2>
          </div>
          <button className="reset-button" type="button" onClick={onClose}>
            Close
          </button>
        </div>

        <section>
          <h3>Favorite genres</h3>
          <div className="genre-filters preference-genres">
            {availableGenres.map((genre) => (
              <button
                key={genre}
                type="button"
                className={selectedGenres.includes(genre) ? "active" : ""}
                onClick={() => onToggleGenre(genre)}
              >
                {genre}
              </button>
            ))}
          </div>
        </section>

        <section>
          <h3>Rate a movie</h3>
          <label className="search-field">
            <Icon name="search" size={16} />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search MovieLens titles…"
              aria-label="Search movies"
            />
          </label>
          {searchError && <p className="preference-note">{searchError}</p>}
          {results.length > 0 && (
            <div className="search-results">
              {results.map((movie) => (
                <button
                  key={movie.movieId}
                  type="button"
                  className={
                    selectedMovie?.movieId === movie.movieId ? "active" : ""
                  }
                  onClick={() => {
                    setSelectedMovie(movie);
                    setRating(userRatings[movie.movieId] ?? 3.5);
                  }}
                >
                  <strong>{movie.title}</strong>
                  <span>{movie.genres.join(" · ")}</span>
                </button>
              ))}
            </div>
          )}

          {selectedMovie && (
            <div className="rating-row">
              <div>
                <strong>{selectedMovie.title}</strong>
                <p>Rating</p>
              </div>
              <select
                aria-label="Movie rating"
                value={rating}
                onChange={(event) => setRating(Number(event.target.value))}
              >
                {RATING_OPTIONS.map((value) => (
                  <option key={value} value={value}>
                    {value.toFixed(1)}
                  </option>
                ))}
              </select>
              <button
                className="primary-button compact"
                type="button"
                onClick={() => {
                  onSaveRating(
                    selectedMovie.movieId,
                    selectedMovie.title,
                    rating,
                  );
                }}
              >
                Save rating
              </button>
            </div>
          )}
        </section>

        <section>
          <h3>Your ratings</h3>
          {Object.keys(userRatings).length === 0 ? (
            <p className="preference-note">No ratings yet.</p>
          ) : (
            <ul className="rated-list">
              {Object.entries(userRatings).map(([id, value]) => {
                const movieId = Number(id);
                return (
                  <li key={movieId}>
                    <span>
                      {movieTitles[movieId] ?? `Movie ${movieId}`} —{" "}
                      {value.toFixed(1)}
                    </span>
                    <button
                      type="button"
                      className="text-button"
                      onClick={() => onRemoveRating(movieId)}
                    >
                      Remove
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
