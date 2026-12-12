export type IconName =
  | "clapper"
  | "compass"
  | "heart"
  | "clock"
  | "settings"
  | "sparkles"
  | "sliders"
  | "star"
  | "bookmark"
  | "play"
  | "info"
  | "plus"
  | "check"
  | "search";

export type MovieRecommendation = {
  id: number;
  title: string;
  year: number | null;
  runtime: string;
  genres: string[];
  match: number;
  novelty: number;
  variety: number;
  rating: number;
  score: number;
  image: string;
  accent: string;
  reason: string;
  tags: string[];
  source: string;
  genreSimilarity: number;
  cfScore: number | null;
  normalizedRating: number;
  explanationSentences: string[];
  ratingSignals: Array<{
    movieId: number;
    title: string;
    rating: number;
    sharedGenres: string[];
  }>;
};

export type SearchMovie = {
  movieId: number;
  title: string;
  genres: string[];
};

export type RecommendRequest = {
  selectedGenres: string[];
  userRatings: Record<number, number>;
  relevance: number;
  novelty: number;
  variety: number;
  k?: number;
};

export type TunerValues = {
  relevance: number;
  novelty: number;
  variety: number;
};
