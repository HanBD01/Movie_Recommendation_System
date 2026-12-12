# Final Report: Movie Recommendations for New and Existing Users

## Question

Can a recommender provide relevant and varied movies without showing only popular titles or failing for new users?

## Data

- **Source:** MovieLens Latest Small (GroupLens)
- **Local files:** `data/movies.csv`, `ratings.csv`, `tags.csv`, `links.csv`
- **Access / terms / variables:** [`data_dictionary.md`](data_dictionary.md)
- **Download/verify:** `python scripts/download_movielens.py`
- **Scale:** 9,742 movies, 100,836 ratings, 610 users, rating window 1996-03-29 to 2018-09-24

## Methods compared

| Method | Role | Why appropriate |
|---|---|---|
| Popularity | Simple baseline | Honest non-personalized comparison |
| Item-item CF | Neighborhood personalization | Uses movies similar to ones the user liked |
| Matrix Factorization (Truncated SVD) | Stronger latent-factor method | Captures shared preference dimensions in sparse data |

Content-based and hybrid scoring were explored in earlier experiments. The final offline comparison focuses on popularity, item-item CF, and MF. Item-item CF uses mean-centered cosine similarity for offline evaluation; a separate Pearson correlation implementation with shrinkage is included in the recommendation package.

## Fair test plan

- Per-user chronological split (approximately 70/15/15); fit on training ratings only
- Relevant item = holdout rating ≥ 4.0
- Validation-only tuning for MF `n_components` ∈ {20, 40, 60}
- Selected setting: **40 components**
- Seed: **42** ([`reproducibility.md`](reproducibility.md))
- Leakage rules: [`target_and_leakage.md`](target_and_leakage.md)

## Main results

### Final test (notebook 07)

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0281 | 0.0303 | 0.0407 | 0.1948 |
| Item-Item CF | 0.0119 | 0.0167 | 0.0164 | 0.1086 |
| Matrix Factorization | **0.0421** | **0.0504** | **0.0576** | **0.2810** |

### Beyond accuracy (notebook 07)

These results use a separate exploratory chronological 80/20 split.

| Model | Novelty@10 | Diversity@10 | Catalog Coverage |
|---|---:|---:|---:|
| Popularity | 9.41 | 0.74 | 0.005 |
| Item-Item CF | **12.36** | 0.77 | **0.165** |
| Matrix Factorization | 9.50 | **0.79** | 0.059 |

### Low-history users (≤ 20 training ratings)

This analysis uses the same exploratory 80/20 split and includes 66 users.

MF remained strongest among the three methods on Precision/Recall/NDCG for thin-history users, but absolute scores stayed low.

## Interactive tool

The React/FastAPI interface is designed to support:

1. Genre preference selection
2. Movie search and rating
3. Relevance / novelty / variety sliders that re-rank a recommendation candidate pool
4. Top-10 recommendations after the selected tradeoff
5. **Why This Movie?** explanations citing specific ratings and MovieLens tags

The re-ranking module can adjust the Top-10 without refitting the models. Novelty prefers less-common titles, and variety penalizes genre overlap inside the list. The application integration should be confirmed by the interface maintainer.

Run:

```bash
python scripts/download_movielens.py
python -m pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

In a second terminal:

```bash
cd react-frontend
npm install
npm run dev
```

Open `http://localhost:5173`. These application commands are retained from the existing README and should be confirmed by the interface maintainer.

## Ethics and limits

See [`ethics_and_limits.md`](ethics_and_limits.md).

Key points:

- Per-user chronological splits do not enforce a shared global time cutoff
- Offline metrics are not user satisfaction
- Popularity loops can hide niche titles
- MovieLens omits demographics and underrepresents non-raters
- Tag explanations are sparse and unavailable for many movies

## Answer to the question

**Partly.** Matrix factorization improves relevance over popularity and item-item CF on chronological holdouts, including a low-history user slice. It does **not** remove popularity concentration: catalog coverage and novelty remain limited compared with neighborhood CF. A practical system needs an explicit tradeoff among relevance, novelty, and coverage rather than optimizing NDCG alone.

## Demo materials

Live/oral demonstration steps: [`demo_checklist.md`](demo_checklist.md)
