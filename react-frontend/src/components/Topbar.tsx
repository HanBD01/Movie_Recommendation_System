import { Icon } from "./Icon";

type TopbarProps = {
  ratingCount: number;
  apiOnline: boolean | null;
  onToggleMenu: () => void;
  onSurprise: () => void;
};

export function Topbar({
  ratingCount,
  apiOnline,
  onToggleMenu,
  onSurprise,
}: TopbarProps) {
  const statusLabel =
    apiOnline === null
      ? "Connecting to recommender…"
      : apiOnline
        ? `Recommendations tuned from ${ratingCount} ratings`
        : "API offline — showing local preview picks";

  return (
    <header className="topbar">
      <button
        aria-label="Toggle profile and navigation"
        className="mobile-menu"
        onClick={onToggleMenu}
        type="button"
      >
        <Icon name="sliders" />
      </button>
      <div className="topbar-copy">
        <span className={`live-dot ${apiOnline ? "" : "offline"}`} />
        <span>{statusLabel}</span>
      </div>
      <button className="surprise-button" onClick={onSurprise} type="button">
        <Icon name="sparkles" size={17} />
        Surprise me
      </button>
    </header>
  );
}
