# Movie Recommendation System

A personalized movie recommendation application built with **Python**, **MovieLens**, and **Streamlit**. The system combines content-based genre matching, item-based collaborative filtering, and popularity-aware movie scoring. Users can choose favorite genres, rate movies, and receive personalized Top-10 recommendations.

## Project Overview

This project covers the development of a recommendation system from initial dataset analysis to an interactive web application:

1. Explore MovieLens metadata and rating patterns.
2. Prepare movie features and weighted ratings.
3. Implement Content-Based Filtering using genre preferences.
4. Integrate explicit user ratings into personalized genre profiles.
5. Implement Item-Based Collaborative Filtering (CF) using Pearson correlation.
6. Implement Matrix Factorization with Truncated SVD on chronological training ratings.
7. Combine signals into a popularity-aware hybrid recommender.
8. Evaluate models using chronological splits and ranking metrics.
9. Deploy the recommender through an English-language Streamlit interface.

### Dataset

| Statistic | Value |
|---|---:|
| Movies (`movies.csv`) | 9,742 |
| Rating records (`ratings.csv`) | 100,836 |
| Users | 610 |
| Tags (`tags.csv`) | 3,683 |
| Genres used for modeling | 18 |

The project uses **MovieLens Latest Small** from GroupLens. The application reads the locally stored `data/movies.csv` and `data/ratings.csv` files. `tags.csv` and `links.csv` are included for exploration and explanation work.

Full variable definitions, source details, access date, usage terms, and known limits are in [`docs/data_dictionary.md`](docs/data_dictionary.md).

#### Download or refresh the data

If the CSVs are missing, or you want to refresh them from GroupLens:

```bash
python scripts/download_movielens.py
```

Use `--force` to replace existing files. The script verifies row counts and prints the rating timestamp range after extraction.

## Project Structure

```text
movie_recommendation_v1/
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   ├── tags.csv
│   └── links.csv
├── docs/
│   ├── data_dictionary.md
│   ├── target_and_leakage.md
│   ├── reproducibility.md
│   ├── ethics_and_limits.md
│   ├── final_report.md
│   └── demo_checklist.md
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_content_based.ipynb
│   ├── 05_user_feedback.ipynb
│   ├── 06_collaborative_filtering.ipynb
│   ├── 07_hybrid_recommendation.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── 09_streamlit_preparation.ipynb
├── recommender/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── content.py
│   ├── collaborative.py
│   ├── matrix_factorization.py
│   ├── evaluation.py
│   ├── explanations.py
│   ├── rerank.py
│   └── hybrid.py
├── scripts/
│   └── download_movielens.py
└── app_v2.py
```

- **`data/`** stores the original MovieLens CSV files.
- **`docs/`** stores the data dictionary and related project documentation.
- **`notebooks/`** documents data exploration, algorithm development, experiments, and evaluation.
- **`recommender/`** contains reusable Python modules for the application, including matrix factorization.
- **`scripts/`** contains repeatable data download and verification helpers.
- **`app_v2.py`** is the current English-language Streamlit application.

## Notebook Development Process

| Notebook | Purpose | Main Work |
|---|---|---|
| `01_data_understanding.ipynb` | Data understanding | Load data; inspect columns, movie/user identifiers, genres, and missing values. |
| `02_eda.ipynb` | Exploratory data analysis | Analyze rating distributions, ratings per user/movie, popular titles, genre distributions, sparsity, rating time range, and tags. |
| `03_preprocessing.ipynb` | Data preprocessing | One-hot encode genres, calculate rating statistics, apply weighted rating and Min-Max normalization. |
| `04_content_based.ipynb` | Content-Based Filtering | Construct genre profiles, calculate cosine similarity, and rank candidate movies. |
| `05_user_feedback.ipynb` | User feedback | Update genre preferences using the user's movie ratings relative to a fixed 3.5 baseline. |
| `06_collaborative_filtering.ipynb` | Item-Based Collaborative Filtering | Build user-item matrices, calculate Pearson similarities with shrinkage, and produce CF scores. |
| `07_hybrid_recommendation.ipynb` | Hybrid recommendation | Combine content and CF scores, handle unavailable CF signals, and generate Top-10 recommendations. |
| `08_model_evaluation.ipynb` | Evaluation and optimization | Compare models, test user-profile strategies, tune popularity weighting, and evaluate fallback coverage. |
| `09_streamlit_preparation.ipynb` | Application preparation | Verify that data-loading and recommendation modules work outside the exploratory notebooks. |
| `10_matrix_factorization.ipynb` | Matrix factorization | Fit Truncated SVD on earlier ratings, recommend for known users, and fold in new-user rating profiles. |
| `11_method_comparison.ipynb` | Method comparison | Chronologically compare popularity, item-item CF, and matrix factorization with ranking metrics. |
| `12_beyond_accuracy.ipynb` | Beyond-accuracy metrics | Report novelty, diversity, catalog coverage, popularity bias, and cold-start ranking results. |
| `13_validation_tuning.ipynb` | Validation-only tuning | Tune MF dimensionality on validation, freeze settings, and report an untouched final test comparison. |

### 01 — Data Understanding

The initial notebook investigates the dataset structure and verifies the relationships among `userId`, `movieId`, movie titles, genres, and ratings. This establishes the foundation for later preprocessing.

### 02 — Exploratory Data Analysis

EDA examines user rating activity, movie rating counts, popular titles, genre frequencies, sparsity, the rating timestamp range, and tag coverage. These findings motivate more robust movie quality scores, similarity adjustments, and careful use of sparse tag metadata.

### 03 — Data Preprocessing

Movie genres are converted into an 18-dimensional one-hot representation. A weighted rating incorporates both a movie's average rating and the amount of available rating evidence:

\[
WR = \frac{v}{v+m}R + \frac{m}{v+m}C
\]

Where:

- \(v\): number of ratings for the movie;
- \(R\): mean rating of the movie;
- \(C\): global mean rating;
- \(m=10\): rating-count adjustment parameter.

Weighted ratings are normalized using Min-Max scaling.

### 04 — Content-Based Recommendation

The content-based model computes cosine similarity \(G\) between the user genre profile and the movie genre vector, then combines it with the movie's normalized weighted rating \(P\):

\[
S_{\text{content}} = 0.7G + 0.3P
\]

Movies already rated by the user are excluded.

### 05 — User Feedback Integration

The user's explicit ratings contribute to the genre profile. A fixed rating baseline of 3.5 is used:

\[
\text{Preference} = \text{Rating} - 3.5
\]

Ratings above the baseline create positive preference signals; ratings below the baseline create negative signals. Each rating's contribution is distributed across the rated movie's genres.

### 06 — Collaborative Filtering

Item-Based CF uses historical movie rating co-occurrence and Pearson correlation calculated over users who rated both items.

| Setting | Value |
|---|---|
| Similarity | Pearson correlation |
| Minimum common raters | 10 |
| Shrinkage | \(n/(n+20)\) |
| Minimum positive similarity support | 2 |
| Preference rating baseline | 3.5 |
| Score denominator smoothing | 0.5 |

Similarity caching avoids repeated item-to-item computations.

### 07 — Hybrid Recommendation

The original hybrid model combines content scoring with a CF adjustment:

\[
S_{\text{hybrid}} =
\operatorname{clip}\left(S_{\text{content}} + 0.2\frac{CF}{1.5},\,0,\,1\right)
\]

Missing CF scores contribute a neutral adjustment of zero.

### 08 — Model Evaluation and Optimization

The notebook compares **Popularity**, **Content-Based**, **Collaborative Filtering**, and **Hybrid** approaches using:

- **Precision@10:** relevant recommendations divided by 10;
- **Recall@10:** fraction of held-out relevant movies retrieved;
- **NDCG@10:** ranking quality, emphasizing relevant items near the top;
- **Hit Rate@10:** fraction of users with at least one relevant recommendation;
- **Full-List Coverage@10:** fraction of users receiving all 10 recommendations.

Evaluation uses a per-user chronological training/test split. Further experiments use an inner chronological training/validation split. Relevant movies are those rated **4.0 or higher** in the held-out portion.

The formal target definition, allowed prediction-time information, and leakage checklist are documented in [`docs/target_and_leakage.md`](docs/target_and_leakage.md).

#### Chronological comparison: Popularity vs Item-CF vs Matrix Factorization

`notebooks/11_method_comparison.ipynb` compares the three required method families on a per-user chronological holdout (relevant = rating ≥ 4.0):

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0428 | 0.0330 | 0.0551 | 0.2690 |
| Item-Item CF | 0.0149 | 0.0170 | 0.0188 | 0.1252 |
| Matrix Factorization | **0.0672** | **0.0628** | **0.0875** | **0.3858** |

Evaluated users with at least one relevant test movie: 591. All models used training-period ratings only.

#### Beyond-accuracy and cold-start results

`notebooks/12_beyond_accuracy.ipynb` adds catalog coverage, novelty, diversity, popularity bias, and a low-history user slice:

| Model | Novelty@10 | Diversity@10 | Catalog Coverage | Unique Movies |
|---|---:|---:|---:|---:|
| Popularity | 9.4132 | 0.7429 | 0.0053 | 52 |
| Item-Item CF | **12.3617** | 0.7713 | **0.1653** | **1610** |
| Matrix Factorization | 9.4957 | **0.7947** | 0.0585 | 570 |

Cold-start users with ≤ 20 training ratings (66 users):

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0197 | 0.0538 | 0.0444 | 0.1515 |
| Item-Item CF | 0.0121 | 0.0409 | 0.0324 | 0.1061 |
| Matrix Factorization | **0.0273** | **0.0884** | **0.0697** | **0.1818** |

Interpretation: popularity and MF concentrate on better-known titles, while item-item CF covers more of the catalog at the cost of ranking quality. MF remains strongest for thin-history users in this split.

#### Validation-only tuning and recorded seeds

`notebooks/13_validation_tuning.ipynb` and [`docs/reproducibility.md`](docs/reproducibility.md) freeze the fair protocol:

- Recorded seed: `RANDOM_SEED = 42`
- Chronological train / validation / test split
- MF `n_components` chosen on validation only from `{20, 40, 60}`
- Selected setting: **`n_components = 40`** (best validation NDCG@10)
- Final untouched test comparison after freezing that setting:

| Model | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.0281 | 0.0303 | 0.0407 | 0.1948 |
| Item-Item CF | 0.0119 | 0.0167 | 0.0164 | 0.1086 |
| Matrix Factorization | **0.0421** | **0.0504** | **0.0576** | **0.2810** |

Earlier exploratory tuning in `08_model_evaluation.ipynb` that inspected test results before choosing settings should still be treated as exploratory.

The project also evaluates:

- A fixed **3.5 rating baseline** against **User Mean Centering**;
- Popularity weighting \(\gamma\) from 0.0 to 1.0;
- CF contribution to ranking quality;
- Popularity Fallback for users with insufficient personalized candidates.

On the inner Validation set, \(\gamma=0.8\) yielded the highest **NDCG@10** among the tested popularity weights.

#### Original Test Results

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | **0.04443** | **0.03236** | **0.05550** |
| Content-Based | 0.01943 | 0.01477 | 0.02436 |
| Collaborative Filtering | 0.01385 | 0.01059 | 0.01479 |
| Hybrid | 0.02264 | 0.01662 | 0.02846 |
| Hybrid + Fallback | 0.02432 | 0.01791 | 0.03068 |

#### Improved Model Validation Results

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Content-Based | 0.01754 | 0.02176 | 0.02662 |
| Popularity-Aware Content | 0.03693 | 0.04111 | 0.05061 |
| Popularity-Aware Hybrid | 0.03929 | 0.04310 | 0.05108 |
| **Improved Hybrid + Fallback** | **0.04098** | **0.04396** | **0.05260** |

For **Improved Hybrid + Fallback**, the full Validation metrics were:

| Metric | Value |
|---|---:|
| Precision@10 | 0.040978 |
| Recall@10 | 0.043964 |
| NDCG@10 | 0.052600 |
| Hit Rate@10 | 0.259696 |
| Full-List Coverage@10 | 100% |
| Evaluated users | 593 |

**Interpretation:** The popularity-aware strategy improved Validation ranking metrics. Adding CF provided a small average NDCG@10 improvement over Popularity-Aware Content (approximately **0.000474**). Fallback provided a complete recommendation list for all evaluated users.

**Evaluation caveat:** Test results were examined before some later model-development decisions. Therefore, improved-model Validation results should be described as **exploratory**, not as an entirely independent final estimate of generalization performance. In addition, the application's new-user profile includes directly selected genres, which differs from the historical-user profiles used during offline evaluation.

### 09 — Streamlit Preparation

This notebook tests whether the independent `recommender` modules can load data, generate genre profiles, compute item similarities and CF scores, generate hybrid recommendations, and handle cold-start cases.

## The `recommender` Package

The `recommender` directory separates the recommendation engine from the UI. Its modules can be imported into notebooks or the Streamlit application.

### `data_loader.py` — Data Loading and Feature Engineering

**Functions:** `load_movie_data()`, `build_movie_features()`

- Reads `movies.csv` and `ratings.csv`.
- Calculates per-movie rating counts and means.
- Produces weighted and normalized movie ratings.
- Builds one-hot genre features.

### `content.py` — Content-Based Recommendation

**Functions:** `build_user_profile()`, `recommend_content_movies()`

- Builds user profiles from chosen genres and explicit movie ratings.
- Calculates genre cosine similarity.
- Combines content and popularity signals.
- Uses popularity fallback if too few movies match the user profile.

### `collaborative.py` — Collaborative Filtering

**Functions:** `build_user_item_matrix()`, `calculate_item_similarities()`, `calculate_cf_scores()`

- Builds a user-item rating matrix.
- Computes common-rater Pearson similarities with shrinkage.
- Aggregates rating-adjusted CF scores.
- Supports similarity caching.

### `matrix_factorization.py` — Matrix Factorization

**Functions:** `fit_matrix_factorization()`, `score_movies_for_user()`, `recommend_mf_movies()`

- Builds a user-mean-centered user-item matrix from training ratings only.
- Fits Truncated SVD latent factors for users and movies.
- Scores catalog movies for known users or fold-in rating profiles.
- Excludes already-rated movies from Top-k lists.

Matrix factorization is appropriate here because it captures shared preference dimensions across sparse co-rating patterns that neighborhood CF may miss, while remaining stronger than a pure popularity list for personalization.

### `hybrid.py` — Hybrid Recommendation

**Function:** `recommend_hybrid_movies()`

- Computes genre and popularity-aware scores.
- Incorporates CF scores where available.
- Excludes movies previously rated by the user.
- Fills incomplete recommendation lists using popularity-ranked movies.

The deployed scoring configuration is:

\[
S_{\text{improved}} =
\operatorname{clip}\left(0.14G + 0.86P + 0.2\frac{CF}{1.5},\,0,\,1\right)
\]

Where \(G\) is genre similarity and \(P\) is normalized weighted rating. The score combines popularity-aware content with a CF adjustment. The fallback ranks remaining candidates by weighted rating when fewer than 10 valid personalized candidates are available.

### `__init__.py` — Package Initialization

Organizes the recommendation functions as a Python package, allowing imports such as:

```python
from recommender.hybrid import recommend_hybrid_movies
```

## The Streamlit Application (`app_v2.py`)

`app_v2.py` provides the interactive **English-language** user interface. It calls the modules in `recommender/` to calculate and display recommendations.

### Main Features

1. **Select Your Favorite Genres** — Choose from 18 movie genres.
2. **Rate Movies** — Search by title and assign ratings from 0.5 to 5.0 in 0.5-point steps.
3. **My Rated Movies** — View or delete ratings recorded in the current session.
4. **Personalized Movie Recommendations** — Generate a Top-10 recommendation list.
5. **Relevance / novelty / variety sliders** — Re-rank a hybrid candidate pool so users can trade off taste match, hidden gems, and genre spread.
6. **Recommendation Cards** — Display movie titles, genres, scores, recommendation sources, and explanations via **Why This Movie?**
7. **Rating and tag explanations** — Cite specific session ratings and MovieLens tags that support each pick when available.
8. **Session State** — Store ratings, candidate pools, recommendation results, and CF similarity cache during the session.

The current application does not include persistent user accounts or permanent storage of individual users' submitted ratings. Movie poster integration has not been completed.

## System Architecture

```text
MovieLens Dataset (movies.csv, ratings.csv)
                       |
                       v
                 data_loader.py
                       |
                       v
                 Movie Features
                       |
           +-----------+-----------+
           |                       |
           v                       v
       content.py          collaborative.py
           |                       |
           v                       v
    Genre Similarity         Item-Based CF
    + Popularity Score           Score
           |                       |
           +-----------+-----------+
                       |
                       v
                   hybrid.py
                       |
                       v
            Hybrid Recommendation
                       |
                       v
              Popularity Fallback
                       |
                       v
                    app_v2.py
                       |
                       v
             Personalized Top-10
             Movie Recommendations
```

The **notebooks** document the development process, **`recommender/`** provides the algorithm implementation, and **`app_v2.py`** connects that implementation to user interactions.

## Installation and Running the Application

### Prerequisites

- Conda or a Python 3.11+ virtual environment
- Network access the first time you download MovieLens Latest Small
- The MovieLens CSV files under `data/` (see download step below)

### 1. Create the Conda Environment

```bash
conda create -n movie_recommendation python=3.11 -y
conda activate movie_recommendation
```

### 2. Install Dependencies

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter ipykernel streamlit plotly
```

### 3. Download or Verify the Dataset

```bash
python scripts/download_movielens.py
```

See [`docs/data_dictionary.md`](docs/data_dictionary.md) for the variable dictionary, usage terms, and known limits.

### 4. Register the Notebook Kernel (Optional)

```bash
python -m ipykernel install --user --name movie_recommendation --display-name "Python (movie_recommendation)"
```

### 5. Run the English-Language Application

Open a terminal in the root project directory:

```bash
python -m streamlit run app_v2.py
```

Streamlit opens a local browser page for the application.

### 6. Run the React Frontend (Optional)

The React UI lives in `react-frontend/` and calls a FastAPI layer in `api/` that uses the **same** `recommender/` package as Streamlit.

Terminal 1 — API:

```bash
uvicorn api.main:app --reload --port 8000
```

Terminal 2 — React:

```bash
cd react-frontend
npm install
npm run dev
```

Open `http://localhost:5173`. See [`react-frontend/README.md`](react-frontend/README.md) for the component layout.

## Final Report and Demo

- **Final report:** [`docs/final_report.md`](docs/final_report.md)
- **Oral / live demo checklist:** [`docs/demo_checklist.md`](docs/demo_checklist.md)
- **Reproducibility / seeds:** [`docs/reproducibility.md`](docs/reproducibility.md) (`RANDOM_SEED = 42`)

### Quick setup recap

```bash
cd Movie_Recommendation_System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_movielens.py
python -m streamlit run app_v2.py
```

## Privacy, Bias, and Limits

Full discussion: [`docs/ethics_and_limits.md`](docs/ethics_and_limits.md).

- **Privacy:** MovieLens IDs are anonymized; the app stores demo ratings only in session state.
- **Who is missing:** The sample is 610 self-selected MovieLens raters through 2018, with no demographics and sparse tags.
- **Popularity feedback:** Popularity and MF concentrate on better-known titles; repeating those picks can make popular movies even more visible.
- **Misuse risks:** Treating offline NDCG as proof of satisfaction, or using low coverage to justify dropping niche titles.
- **Unsupported claims:** The evidence does not show real-world satisfaction, demographic fairness, or that cold start is solved.

### Technical limitations and future improvements

- **Evaluation design:** Older hybrid tuning in `08_model_evaluation.ipynb` inspected test results before some choices and remains exploratory. The MF comparison in notebook 13 uses validation-only tuning with an untouched final test.
- **CF benefit:** Neighborhood CF covers more of the catalog but underperforms MF and popularity on ranking metrics in this split.
- **Popularity influence:** Hybrid scoring still weights normalized weighted ratings heavily.
- **Cold start:** Popularity fallback fills thin lists; it does not create strong personalization for new users.
- **User persistence:** Ratings stay in Streamlit session state only.
- **Movie posters:** Poster retrieval is not implemented.

## Conclusion

This project implements an end-to-end personalized movie recommendation workflow: MovieLens data exploration and preprocessing, popularity / item-item CF / matrix-factorization comparison, beyond-accuracy evaluation, ethics review, and an interactive Streamlit application with rating- and tag-based explanations.

Offline, matrix factorization provides the strongest chronological ranking results among the three required methods, while item-item CF surfaces more of the catalog. The app demonstrates preference input and explains which ratings or tags support each recommendation. Full narrative summary: [`docs/final_report.md`](docs/final_report.md).
