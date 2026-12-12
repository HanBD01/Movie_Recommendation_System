# CINEMATCH – Movie Recommendation System

## Slides

[CineMatch presentation slides](docs/CineMatch.pdf)

## Project Video

[Watch the CINEMATCH project video on YouTube](https://youtu.be/kZnk3_MX54U)

## Project Overview

CINEMATCH is a movie recommendation project using Python and the MovieLens dataset, with a React frontend and FastAPI backend. We compare three recommendation methods to see whether personalization improves ranking performance while considering novelty, diversity, and popularity bias.

## Dataset

The project uses MovieLens Latest Small from GroupLens.

| Statistic | Value |
|---|---:|
| Movies | 9,742 |
| Users | 610 |
| Ratings | 100,836 |
| Tags | 3,683 |
| Genres used for modeling | 18 |
| Rating scale | 0.5–5.0 |

The dataset includes `movies.csv`, `ratings.csv`, `tags.csv`, and `links.csv`. See [Data Dictionary](docs/data_dictionary.md) for the source, usage terms, and variable definitions.

## Project Structure

```text
movie_recommendation_v1/
├── data/               # MovieLens CSV files and processed data
├── notebooks/          # Data analysis, models, and evaluation
├── recommender/        # Python recommendation modules
├── docs/               # Project documentation
├── scripts/            # Data download script
├── api/                # FastAPI backend
├── react-frontend/     # React frontend
├── results/            # Evaluation results
├── requirements.txt
├── environment.yml
└── README.md
```

## Notebooks

| Notebook | Description |
|---|---|
| `01_data_understanding.ipynb` | Dataset structure and data quality checks |
| `02_eda.ipynb` | Exploratory data analysis |
| `03_preprocessing.ipynb` | Chronological splitting and training-only movie statistics |
| `04_popularity_based.ipynb` | Popularity-based recommendation |
| `05_item_item_cf.ipynb` | Item-item collaborative filtering |
| `06_svd.ipynb` | Truncated SVD and new-user fold-in |
| `07_model_evaluation.ipynb` | Validation tuning, final test, and exploratory evaluation |

Notebook 08 records earlier content-based and hybrid experiments. The main work from the original notebooks 10–13 is covered by notebooks 06 and 07. These original notebooks are not required to reproduce the main evaluation.

## Recommendation Methods

- **Popularity:** Ranks movies by weighted ratings, taking both average rating and rating count into account.
- **Item-item collaborative filtering:** Uses similarities between movie rating patterns. Offline evaluation uses mean-centered cosine similarity with at least five common raters. The package also includes a separate Pearson correlation implementation with shrinkage.
- **Matrix factorization (SVD):** Uses Truncated SVD on a user-mean-centered rating matrix. The model supports existing users and rating-based fold-in for new users.

## Model Evaluation

The final comparison uses a per-user chronological train/validation/test split of approximately 70/15/15. All models use the same training split. A held-out rating of 4.0 or higher is considered relevant. Recommendations are evaluated at Top-10.

The random seed is 42. SVD components are selected from 20, 40, and 60 using validation NDCG@10. The selected value is 40.

### Final Test Results

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0281 | 0.0303 | 0.0407 | 0.1948 |
| Item-item CF | 0.0119 | 0.0167 | 0.0164 | 0.1086 |
| SVD | **0.0421** | **0.0504** | **0.0576** | **0.2810** |

The final evaluation includes 580 users with at least one relevant test movie. SVD achieved the highest values across the four ranking metrics.

### Beyond-Accuracy Evaluation

A separate exploratory chronological 80/20 split is used for novelty, diversity, catalog coverage, and popularity bias.

| Model | Novelty@10 | Diversity@10 | Catalog Coverage |
|---|---:|---:|---:|
| Popularity | 9.4132 | 0.7429 | 0.53% |
| Item-item CF | **12.3617** | 0.7713 | **16.53%** |
| SVD | 9.4957 | **0.7947** | 5.85% |

Item-item CF achieved the highest novelty and catalog coverage. SVD achieved the highest genre diversity in this experiment.

### Users With Limited Rating Histories

The exploratory 80/20 split also includes a separate evaluation of 66 users with 20 or fewer training ratings.

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0197 | 0.0538 | 0.0444 | 0.1515 |
| Item-item CF | 0.0121 | 0.0409 | 0.0324 | 0.1061 |
| SVD | **0.0273** | **0.0884** | **0.0697** | **0.1818** |

SVD performed best in this group, although the scores remained low. This is not an evaluation of completely new users.

## Recommendation Package

| File | Description |
|---|---|
| `data_loader.py` | Data loading and movie features |
| `content.py` | Genre profiles and content-based recommendations |
| `collaborative.py` | Item-item collaborative filtering |
| `matrix_factorization.py` | SVD training and recommendation |
| `evaluation.py` | Data splitting, model comparison, and metrics |
| `rerank.py` | Relevance, novelty, and variety re-ranking |
| `explanations.py` | Supporting information from ratings, genres, and tags |
| `__init__.py` | Package initialization |

## Installation and Setup

From the project root, create a Python environment and install dependencies:

```bash
conda create -n movie_recommendation python=3.11 -y
conda activate movie_recommendation
python -m pip install -r requirements.txt
```

Download or verify the dataset:

```bash
python scripts/download_movielens.py
```

Use `--force` to replace existing data files if needed. Open the notebooks in VS Code or Jupyter and run notebooks 01–07 in order. The processed datasets and evaluation summaries are saved in `data/processed/` and `results/`.

## Web Application

The React/FastAPI interface is designed to let users select genres, rate movies, receive Top-10 recommendations, adjust relevance, novelty, and variety, and view supporting ratings or tags. The re-ranking module can reorder candidates without refitting the models.

The existing application setup is listed below; the interface maintainer should confirm the commands and dependencies.

Terminal 1 — Backend:

```bash
uvicorn api.main:app --reload --port 8000
```

Terminal 2 — Frontend:

```bash
cd react-frontend
npm install
npm run dev
```

Open `http://localhost:5173`. See [Frontend README](react-frontend/README.md) for additional details.

## Project Documentation

- [Data Dictionary](docs/data_dictionary.md)
- [Prediction Target and Leakage Rules](docs/target_and_leakage.md)
- [Reproducibility](docs/reproducibility.md)
- [Ethics and Limits](docs/ethics_and_limits.md)
- [Final Report](docs/final_report.md)
- [Demo Checklist](docs/demo_checklist.md)

## Limitations

- MovieLens has sparse ratings, limited tag coverage, and no demographic information.
- The per-user chronological split does not enforce a shared global time cutoff.
- Users with few or no ratings may receive less personalized recommendations.
- Earlier hybrid experiments remain exploratory because test results were inspected before some tuning decisions.
- Recommendation explanations provide supporting information, not direct model contribution analysis.
- Offline metrics do not measure actual user satisfaction.

## Conclusion

SVD performed best in the ranking evaluation, while item-item CF provided higher novelty and broader catalog coverage. The results suggest that ranking accuracy should be considered alongside novelty, diversity, and popularity bias.
