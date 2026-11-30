import { useCallback, useState } from "react";

export function usePreferences() {
  const [selectedGenres, setSelectedGenres] = useState<string[]>([
    "Action",
    "Sci-Fi",
  ]);
  const [userRatings, setUserRatings] = useState<Record<number, number>>({});
  const [movieTitles, setMovieTitles] = useState<Record<number, string>>({});

  const toggleGenre = useCallback((genre: string) => {
    setSelectedGenres((current) =>
      current.includes(genre)
        ? current.filter((item) => item !== genre)
        : [...current, genre],
    );
  }, []);

  const saveRating = useCallback(
    (movieId: number, title: string, rating: number) => {
      setUserRatings((current) => ({ ...current, [movieId]: rating }));
      setMovieTitles((current) => ({ ...current, [movieId]: title }));
    },
    [],
  );

  const removeRating = useCallback((movieId: number) => {
    setUserRatings((current) => {
      const next = { ...current };
      delete next[movieId];
      return next;
    });
  }, []);

  return {
    selectedGenres,
    userRatings,
    movieTitles,
    toggleGenre,
    saveRating,
    removeRating,
  };
}
