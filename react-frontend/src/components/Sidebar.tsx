import { Icon } from "./Icon";

type SidebarProps = {
  open: boolean;
  selectedGenres: string[];
  ratingCount: number;
  savedCount: number;
  onRefineTaste: () => void;
};

export function Sidebar({
  open,
  selectedGenres,
  ratingCount,
  savedCount,
  onRefineTaste,
}: SidebarProps) {
  const tasteLabel =
    selectedGenres.length > 0
      ? selectedGenres.slice(0, 3).join(" · ")
      : "Add genres to personalize";

  return (
    <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
      <div className="brand">
        <span className="brand-mark">
          <Icon name="clapper" size={22} />
        </span>
        <span>Movie Recommendation System</span>
      </div>

      <nav className="nav-list" aria-label="Main navigation">
        <button className="nav-item active" type="button">
          <Icon name="compass" />
          Discover
        </button>
        <button className="nav-item" type="button" onClick={onRefineTaste}>
          <Icon name="heart" />
          My ratings
          <span className="nav-count">{ratingCount}</span>
        </button>
        <button className="nav-item" type="button">
          <Icon name="clock" />
          Watch later
          {savedCount > 0 && <span className="nav-count">{savedCount}</span>}
        </button>
      </nav>

      <div className="taste-card">
        <div className="taste-icon">
          <Icon name="sparkles" size={18} />
        </div>
        <p className="eyebrow">Your taste profile</p>
        <h3>{selectedGenres.length ? "Personalized explorer" : "Getting started"}</h3>
        <p>
          {selectedGenres.length
            ? "Recommendations use your selected genres and movie ratings through the shared hybrid recommender."
            : "Choose favorite genres and rate a few movies to unlock stronger personalized picks."}
        </p>
        <div className="taste-tags">
          {(selectedGenres.length ? selectedGenres : ["Action", "Sci-Fi"]).map(
            (genre) => (
              <span key={genre}>{genre}</span>
            ),
          )}
        </div>
        <button className="text-button" type="button" onClick={onRefineTaste}>
          Refine your taste <span>→</span>
        </button>
        <p className="taste-summary">{tasteLabel}</p>
      </div>

      <button className="nav-item settings-link" type="button">
        <Icon name="settings" />
        Settings
      </button>

      <button className="profile" type="button" onClick={onRefineTaste}>
        <span className="avatar">MR</span>
        <span>
          <strong>Session viewer</strong>
          <small>{ratingCount} ratings</small>
        </span>
        <span className="profile-more">•••</span>
      </button>
    </aside>
  );
}
