import { useEffect, useMemo, useState } from "react";
import { GenreFilters } from "./components/GenreFilters";
import { Intro } from "./components/Intro";
import { MovieGrid } from "./components/MovieGrid";
import { PreferencePanel } from "./components/PreferencePanel";
import { RecommendationTuner } from "./components/RecommendationTuner";
import { Sidebar } from "./components/Sidebar";
import { Topbar } from "./components/Topbar";
import { WhyPanel } from "./components/WhyPanel";
import { Icon } from "./components/Icon";
import { defaultGenres, mockMovies } from "./data/mockMovies";
import { usePreferences } from "./hooks/usePreferences";
import { useSavedMovies } from "./hooks/useSavedMovies";
import {
  checkHealth,
  fetchGenres,
  fetchRecommendations,
} from "./services/api";
import type { MovieRecommendation, TunerValues } from "./types/movie";

const DEFAULT_TUNER: TunerValues = {
  relevance: 82,
  novelty: 48,
  variety: 64,
};

function App() {
  const [tuner, setTuner] = useState<TunerValues>(DEFAULT_TUNER);
  const [genreFilter, setGenreFilter] = useState("All");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [profileOpen, setProfileOpen] = useState(false);
  const [preferenceOpen, setPreferenceOpen] = useState(false);
  const [movies, setMovies] = useState<MovieRecommendation[]>(mockMovies);
  const [availableGenres, setAvailableGenres] = useState<string[]>(
    defaultGenres.filter((genre) => genre !== "All"),
  );
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const {
    selectedGenres,
    userRatings,
    movieTitles,
    toggleGenre,
    saveRating,
    removeRating,
  } = usePreferences();
  const { savedIds, toggleSaved } = useSavedMovies();

  useEffect(() => {
    checkHealth()
      .then(() => setApiOnline(true))
      .catch(() => setApiOnline(false));

    fetchGenres()
      .then((genres) => {
        if (genres.length) {
          setAvailableGenres(genres);
        }
      })
      .catch(() => {
        /* keep defaults when API is offline */
      });
  }, []);

  useEffect(() => {
    if (apiOnline === false) {
      setMovies(mockMovies);
      setSelectedId(mockMovies[0]?.id ?? null);
      return;
    }

    if (apiOnline !== true) {
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    const handle = window.setTimeout(() => {
      fetchRecommendations({
        selectedGenres,
        userRatings,
        relevance: tuner.relevance,
        novelty: tuner.novelty,
        variety: tuner.variety,
        k: 12,
      })
        .then((results) => {
          if (cancelled) {
            return;
          }
          setMovies(results);
          setSelectedId((current) => {
            if (current && results.some((movie) => movie.id === current)) {
              return current;
            }
            return results[0]?.id ?? null;
          });
        })
        .catch((err: Error) => {
          if (cancelled) {
            return;
          }
          setError(err.message || "Failed to load recommendations.");
          setMovies(mockMovies);
        })
        .finally(() => {
          if (!cancelled) {
            setLoading(false);
          }
        });
    }, 280);

    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [apiOnline, selectedGenres, userRatings, tuner]);

  const filterOptions = useMemo(
    () => ["All", ...availableGenres],
    [availableGenres],
  );

  const rankedMovies = useMemo(() => {
    return movies.filter(
      (movie) => genreFilter === "All" || movie.genres.includes(genreFilter),
    );
  }, [movies, genreFilter]);

  const activeMovie =
    rankedMovies.find((movie) => movie.id === selectedId) ??
    rankedMovies[0] ??
    null;

  const surpriseMe = () => {
    const candidates = rankedMovies.filter((movie) => movie.id !== selectedId);
    const pool = candidates.length > 0 ? candidates : rankedMovies;
    const pick = pool[Math.floor(Math.random() * pool.length)];

    if (pick) {
      setSelectedId(pick.id);
      document.getElementById(`movie-${pick.id}`)?.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        open={profileOpen}
        selectedGenres={selectedGenres}
        ratingCount={Object.keys(userRatings).length}
        savedCount={savedIds.length}
        onRefineTaste={() => setPreferenceOpen(true)}
      />

      <main>
        <Topbar
          ratingCount={Object.keys(userRatings).length}
          apiOnline={apiOnline}
          onToggleMenu={() => setProfileOpen((current) => !current)}
          onSurprise={surpriseMe}
        />

        <section className="content">
          <Intro />

          <RecommendationTuner
            values={tuner}
            onChange={setTuner}
            onReset={() => setTuner(DEFAULT_TUNER)}
          />

          <div className="results-heading">
            <div>
              <h2>Your picks</h2>
              <span>
                {loading
                  ? "Updating recommendations…"
                  : `${rankedMovies.length} movies ranked for this mix`}
              </span>
            </div>
            <GenreFilters
              genres={filterOptions}
              selected={genreFilter}
              onSelect={setGenreFilter}
            />
          </div>

          {error && <p className="inline-error">{error}</p>}

          <div className="movie-layout">
            <MovieGrid
              movies={rankedMovies}
              selectedId={activeMovie?.id ?? null}
              savedIds={savedIds}
              onSelect={setSelectedId}
              onToggleSaved={toggleSaved}
            />
            <WhyPanel movie={activeMovie} />
          </div>

          {rankedMovies.length === 0 && (
            <div className="empty-state">
              <Icon name="clapper" size={28} />
              <h3>No picks in this genre yet</h3>
              <p>Try another genre or choose All to see the full list.</p>
            </div>
          )}
        </section>
      </main>

      <PreferencePanel
        open={preferenceOpen}
        availableGenres={availableGenres}
        selectedGenres={selectedGenres}
        userRatings={userRatings}
        movieTitles={movieTitles}
        onClose={() => setPreferenceOpen(false)}
        onToggleGenre={toggleGenre}
        onSaveRating={saveRating}
        onRemoveRating={removeRating}
      />
    </div>
  );
}

export default App;
