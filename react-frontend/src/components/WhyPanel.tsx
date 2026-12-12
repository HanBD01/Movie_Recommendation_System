import type { CSSProperties } from "react";
import type { MovieRecommendation } from "../types/movie";
import { Icon } from "./Icon";

type WhyPanelProps = {
  movie: MovieRecommendation | null;
};

export function WhyPanel({ movie }: WhyPanelProps) {
  if (!movie) {
    return (
      <aside className="why-panel">
        <div className="why-top">
          <span className="why-icon">
            <Icon name="info" size={18} />
          </span>
          <div>
            <p className="eyebrow">Why this pick?</p>
            <h3>Select a movie</h3>
          </div>
        </div>
        <p className="why-copy">
          Choose a recommendation card to see which ratings and tags influenced
          that result.
        </p>
      </aside>
    );
  }

  const primaryReason =
    movie.explanationSentences[0] ??
    movie.reason ??
    "Personalized hybrid recommendation.";

  return (
    <aside className="why-panel">
      <div className="why-top">
        <span className="why-icon">
          <Icon name="info" size={18} />
        </span>
        <div>
          <p className="eyebrow">Why this pick?</p>
          <h3>{movie.title}</h3>
        </div>
      </div>
      <p className="why-copy">
        This recommendation combines your ratings with MovieLens tags and taste
        patterns from similar viewers via the same hybrid engine used by the
        Streamlit app.
      </p>
      <div className="signal-list">
        <div>
          <span>Relevance signal</span>
          <strong>{Math.round(movie.match)}%</strong>
          <i style={{ "--signal": `${movie.match}%` } as CSSProperties} />
          <small>{primaryReason}</small>
        </div>
        <div>
          <span>Novelty signal</span>
          <strong>{Math.round(movie.novelty)}%</strong>
          <i style={{ "--signal": `${movie.novelty}%` } as CSSProperties} />
          <small>
            Lower catalog exposure / popularity pressure for this title.
          </small>
        </div>
        <div>
          <span>Variety signal</span>
          <strong>{Math.round(movie.variety)}%</strong>
          <i style={{ "--signal": `${movie.variety}%` } as CSSProperties} />
          <small>How this title diversifies genres relative to your mix.</small>
        </div>
      </div>

      {movie.ratingSignals.length > 0 && (
        <div className="why-tags">
          <span>Ratings that supported this pick</span>
          <div>
            {movie.ratingSignals.map((signal) => (
              <b key={signal.movieId}>
                {signal.title} ({signal.rating.toFixed(1)})
              </b>
            ))}
          </div>
        </div>
      )}

      {movie.tags.length > 0 && (
        <div className="why-tags">
          <span>Influential tags</span>
          <div>
            {movie.tags.map((tag) => (
              <b key={tag}>{tag}</b>
            ))}
          </div>
        </div>
      )}

      {movie.explanationSentences.length > 1 && (
        <div className="why-tags">
          <span>More detail</span>
          <ul className="why-sentence-list">
            {movie.explanationSentences.map((sentence) => (
              <li key={sentence}>{sentence}</li>
            ))}
          </ul>
        </div>
      )}

      <button className="primary-button" type="button">
        <Icon name="play" size={17} />
        Source: {movie.source}
      </button>
      <p className="transparency-note">
        Based only on ratings you provided for this session. Popularity is
        balanced with novelty and variety using your tuner settings.
      </p>
    </aside>
  );
}
