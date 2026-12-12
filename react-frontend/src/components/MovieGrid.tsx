import type { MovieRecommendation } from "../types/movie";
import { MovieCard } from "./MovieCard";

type MovieGridProps = {
  movies: MovieRecommendation[];
  selectedId: number | null;
  savedIds: number[];
  onSelect: (id: number) => void;
  onToggleSaved: (id: number) => void;
};

export function MovieGrid({
  movies,
  selectedId,
  savedIds,
  onSelect,
  onToggleSaved,
}: MovieGridProps) {
  return (
    <div className="movie-grid">
      {movies.map((movie, index) => (
        <MovieCard
          key={movie.id}
          movie={movie}
          rank={index + 1}
          selected={selectedId === movie.id}
          saved={savedIds.includes(movie.id)}
          onSelect={onSelect}
          onToggleSaved={onToggleSaved}
        />
      ))}
    </div>
  );
}
