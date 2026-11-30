import type { CSSProperties } from "react";
import type { MovieRecommendation } from "../types/movie";
import { Icon } from "./Icon";

type MovieCardProps = {
  movie: MovieRecommendation;
  rank: number;
  selected: boolean;
  saved: boolean;
  onSelect: (id: number) => void;
  onToggleSaved: (id: number) => void;
};

function posterStyle(movie: MovieRecommendation): CSSProperties | undefined {
  if (movie.image) {
    return undefined;
  }

  const hue = (movie.id * 47) % 360;
  return {
    background: `linear-gradient(145deg, hsl(${hue} 42% 28%), hsl(${(hue + 40) % 360} 48% 16%))`,
  };
}

export function MovieCard({
  movie,
  rank,
  selected,
  saved,
  onSelect,
  onToggleSaved,
}: MovieCardProps) {
  return (
    <article
      className={`movie-card ${selected ? "selected" : ""}`}
      id={`movie-${movie.id}`}
    >
      <button
        aria-label={`Show why ${movie.title} was recommended`}
        className="card-select-button"
        onClick={() => onSelect(movie.id)}
        type="button"
      />
      <div className="poster-wrap" style={posterStyle(movie)}>
        {movie.image ? (
          <img alt="" className="poster" src={movie.image} />
        ) : (
          <div className="poster poster-fallback" aria-hidden="true" />
        )}
        <div className="poster-shade" />
        <span className="rank">#{rank}</span>
        <button
          aria-label={saved ? "Remove from watch later" : "Save for later"}
          className={`save-button ${saved ? "saved" : ""}`}
          onClick={(event) => {
            event.stopPropagation();
            onToggleSaved(movie.id);
          }}
          type="button"
        >
          <Icon name={saved ? "check" : "bookmark"} size={17} />
        </button>
        <div className="poster-content">
          <span className="match-pill">{Math.round(movie.score)}% match</span>
          <h3>{movie.title}</h3>
          <p>
            {movie.year ?? "Year n/a"} <span>•</span> {movie.runtime}
          </p>
        </div>
      </div>
      <div className="card-body">
        <div className="movie-meta">
          <span>
            <Icon name="star" size={14} /> {movie.rating.toFixed(1)}
          </span>
          <span>{movie.genres.join(" · ")}</span>
        </div>
        <p className="movie-accent">{movie.accent}</p>
        <div className="reason">
          <Icon name="sparkles" size={15} />
          <span>{movie.reason}</span>
        </div>
      </div>
    </article>
  );
}
