# Reproducibility and Fair Tuning

## Recorded seeds

| Setting | Value | Where used |
|---|---:|---|
| `RANDOM_SEED` | 42 | `recommender/evaluation.py`, MF Truncated SVD, notebooks 03, 05–07 |
| NumPy seed | 42 | Notebook setup cells call `np.random.seed(RANDOM_SEED)` |
| MF `random_state` | 42 | `fit_matrix_factorization(..., random_state=42)` |

Chronological splits sort by `userId`, `timestamp`, then `movieId`, so the train/validation/test membership is deterministic even without randomness.

## Fair test protocol

1. Split each user chronologically into **train**, **validation**, and **final test** (approximately 70/15/15).
2. Fit models on **train** ratings only.
3. Choose settings such as MF latent dimensionality on **validation** only.
4. Freeze the chosen settings.
5. Report the final comparison on **test** after freezing the settings.

Notebook 07 also reports exploratory results from a separate 80/20 split with 40 SVD components. These include novelty, diversity, catalog coverage, and results for users with 20 or fewer training ratings.

Do not re-tune after inspecting the final test metrics. Earlier exploratory experiments in `08_model_evaluation.ipynb` that inspected test results before tuning should be treated as exploratory, not as the final untouched estimate.

## Default tuning grid

| Method | Tuned on validation | Candidates | Selection rule |
|---|---|---|---|
| Matrix Factorization | `n_components` | 20, 40, 60 | Highest validation NDCG@10 |
| Popularity | none | train-only weighted rating | Fixed baseline |
| Item-item CF | none in this pass | cosine item similarity, min 5 common raters | Fixed for comparison |

## How to rerun

```bash
python scripts/download_movielens.py
python -m jupyter nbconvert --to notebook --execute notebooks/07_model_evaluation_final.ipynb
```

Or open `notebooks/07_model_evaluation_final.ipynb` and run all cells.
