import type {
  MovieRecommendation,
  RecommendRequest,
  SearchMovie,
} from "../types/movie";

const API_BASE = import.meta.env.VITE_API_URL ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed (${response.status})`);
  }

  return response.json() as Promise<T>;
}

export function fetchGenres(): Promise<string[]> {
  return request<string[]>("/genres");
}

export function searchMovies(query: string): Promise<SearchMovie[]> {
  const params = new URLSearchParams({ q: query });
  return request<SearchMovie[]>(`/movies/search?${params.toString()}`);
}

export function fetchRecommendations(
  body: RecommendRequest,
): Promise<MovieRecommendation[]> {
  return request<MovieRecommendation[]>("/recommend", {
    method: "POST",
    body: JSON.stringify({
      selected_genres: body.selectedGenres,
      user_ratings: Object.fromEntries(
        Object.entries(body.userRatings).map(([id, rating]) => [
          String(id),
          rating,
        ]),
      ),
      relevance: body.relevance,
      novelty: body.novelty,
      variety: body.variety,
      k: body.k ?? 10,
    }),
  });
}

export function checkHealth(): Promise<{ status: string }> {
  return request<{ status: string }>("/health");
}
