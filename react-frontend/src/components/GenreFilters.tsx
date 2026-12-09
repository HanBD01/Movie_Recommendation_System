type GenreFiltersProps = {
  genres: string[];
  selected: string;
  onSelect: (genre: string) => void;
};

export function GenreFilters({
  genres,
  selected,
  onSelect,
}: GenreFiltersProps) {
  return (
    <div className="genre-filters" aria-label="Filter by genre">
      {genres.map((item) => (
        <button
          className={selected === item ? "active" : ""}
          key={item}
          onClick={() => onSelect(item)}
          type="button"
        >
          {item}
        </button>
      ))}
    </div>
  );
}
