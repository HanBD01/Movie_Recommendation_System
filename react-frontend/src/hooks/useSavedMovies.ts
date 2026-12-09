import { useCallback, useState } from "react";

export function useSavedMovies(initial: number[] = []) {
  const [savedIds, setSavedIds] = useState<number[]>(initial);

  const toggleSaved = useCallback((id: number) => {
    setSavedIds((current) =>
      current.includes(id)
        ? current.filter((movieId) => movieId !== id)
        : [...current, id],
    );
  }, []);

  return { savedIds, toggleSaved };
}
