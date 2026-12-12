# MovieLens Data Dictionary

## Source and access

| Field | Detail |
|---|---|
| Dataset | MovieLens Latest Small |
| Provider | GroupLens Research, University of Minnesota |
| Download page | https://grouplens.org/datasets/movielens/ |
| Archive used | `ml-latest-small.zip` |
| Files used in this project | `movies.csv`, `ratings.csv`, `tags.csv`, `links.csv` |
| Access date (local copy verified) | 2026-11-30 |
| Catalog link check date (course materials) | 2026-09-22 |

## Usage terms

MovieLens datasets are provided by GroupLens for research and education. Users must follow the current GroupLens / MovieLens terms published with the dataset. In practice this means:

- Do not redistribute the raw files in a way that violates the provider’s license.
- Cite GroupLens / MovieLens when reporting results.
- Do not present the data as a complete record of all movie viewers or commercial streaming behavior.

Review the current terms before any public redistribution:
https://grouplens.org/datasets/movielens/

## How to download or refresh the data

From the project root:

```bash
python scripts/download_movielens.py
```

The script downloads `ml-latest-small.zip` from GroupLens (if needed), extracts the CSVs into `data/`, and prints row counts for a quick sanity check. If the CSVs are already present, it verifies them without re-downloading unless `--force` is passed.

## File inventory

| File | Rows (verified 2026-11-30) | Role in this project |
|---|---:|---|
| `data/movies.csv` | 9,742 | Movie metadata and genres |
| `data/ratings.csv` | 100,836 | Explicit user–movie ratings and timestamps |
| `data/tags.csv` | 3,683 | Free-text user tags on movies |
| `data/links.csv` | 9,742 | External IDs (IMDb, TMDb) |

Observed rating time range in the local copy: **1996-03-29** to **2018-09-24** (UTC, from Unix timestamps).

## Variable dictionary

### `movies.csv`

| Variable | Type | Description | Notes / limits |
|---|---|---|---|
| `movieId` | integer | MovieLens movie identifier | Primary key for movies; stable within this dataset version |
| `title` | string | Movie title, usually including release year in parentheses | Year parsing from the title string can fail for unusual titles |
| `genres` | string | Pipe-separated genre labels | Example: `Action\|Sci-Fi`. `(no genres listed)` appears for some movies |

### `ratings.csv`

| Variable | Type | Description | Notes / limits |
|---|---|---|---|
| `userId` | integer | Anonymized MovieLens user identifier | Not a real-world identity; only 610 users in Latest Small |
| `movieId` | integer | Movie rated by the user | Foreign key to `movies.movieId` |
| `rating` | float | Explicit rating | Half-star scale from 0.5 to 5.0 |
| `timestamp` | integer | Seconds since Unix epoch (UTC) | Used for chronological train/test splits |

### `tags.csv`

| Variable | Type | Description | Notes / limits |
|---|---|---|---|
| `userId` | integer | User who applied the tag | Only 58 users contributed tags in this extract |
| `movieId` | integer | Tagged movie | Foreign key to `movies.movieId` |
| `tag` | string | Free-text tag | Sparse, subjective, inconsistent spelling/casing |
| `timestamp` | integer | Seconds since Unix epoch (UTC) | Tag timing can differ from rating timing |

### `links.csv`

| Variable | Type | Description | Notes / limits |
|---|---|---|---|
| `movieId` | integer | MovieLens movie identifier | Aligns with `movies.csv` |
| `imdbId` | integer | IMDb title id without the `tt` prefix | Useful for external metadata joins |
| `tmdbId` | float / nullable | TMDb movie id | 8 missing values in the local copy |

## Known limits

- **Small sample:** 610 users and about 100k ratings. Results do not generalize to all movie platforms.
- **Self-selection bias:** Users who rate on MovieLens are not a random sample of moviegoers.
- **Popularity skew:** A minority of titles receive most ratings.
- **Sparse tags:** Tags cover only a subset of users and movies and should not be treated as complete content metadata.
- **No demographics:** Age, gender, location, and other sensitive attributes are not included; fairness analysis by demographic group is not possible from these files alone.
- **Temporal drift:** Preferences and catalog composition change after 2018-09-24 in this extract.
- **Cold start:** New users and rarely rated movies have weak collaborative signal.
- **Offline labels ≠ satisfaction:** High ratings in a holdout set are only a proxy for relevance, not proof of user satisfaction with recommendations.

## Project usage note

The core `recommender/` modules use `movies.csv` and `ratings.csv` for recommendation and evaluation. `tags.csv` and `links.csv` are retained for exploratory analysis, recommendation explanations, and external metadata linking.
