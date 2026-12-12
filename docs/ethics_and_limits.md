# Privacy, Bias, Missing Populations, Misuse, and Unsupported Claims

This section ties ethical limits to the MovieLens Latest Small data and to the offline results in `notebooks/07_model_evaluation_final.ipynb`.

## Privacy

- MovieLens user IDs are anonymized integers. The project does not collect names, emails, or account credentials.
- Demo ratings are intended to be session-only. Storage and deletion behavior in the React/FastAPI application should be confirmed before making privacy claims.
- Do not paste private viewing histories from commercial streaming accounts into the demo and treat them as shareable research data.
- `links.csv` can connect MovieLens IDs to IMDb/TMDb pages. Use that only for metadata enrichment, not to re-identify people.

## Who may be missing from the data

MovieLens Latest Small is a convenience sample of people who chose to rate movies on MovieLens:

- Only **610 users** and about **100k ratings**, ending in **2018-09-24** in this extract.
- No demographics (age, gender, location, language, income) are available, so group fairness by identity cannot be checked from these files alone.
- Users who never rate, rate privately, or use other platforms are absent.
- Tag activity is even thinner: **58 tagging users** and **1,572 tagged movies**, so tag-based explanations over-represent highly engaged raters.
- Non-English and less globally distributed titles can be underrepresented relative to mainstream U.S./English catalog items that attract more ratings.

## Bias and popularity feedback loops

Offline results show a popularity tradeoff. NDCG@10 is from the final 70/15/15 split; catalog coverage and novelty are from the separate exploratory 80/20 split.

| Method | Ranking quality (NDCG@10, final test) | Catalog coverage | Novelty@10 |
|---|---:|---:|---:|
| Popularity | 0.0407 | 0.0053 | 9.41 |
| Item-item CF | 0.0164 | **0.1653** | **12.36** |
| Matrix Factorization | **0.0576** | 0.0585 | 9.50 |

- Popularity and MF recommend from a smaller, better-known set of titles. Repeating those recommendations in a live product can make popular items even more visible.
- Item-item CF covers more of the catalog but ranks relevant holdout movies worse in this split.
- Weighted-rating features and the hybrid popularity weight (`gamma`) in earlier experiments can favor well-known titles.
- Low-history users (≤ 20 training ratings) still do best with MF here, but absolute scores remain low, so thin profiles are not “solved.”

## Possible misuse

- Presenting offline Precision/Recall/NDCG as proof that users will enjoy the app.
- Using the system to justify removing niche titles because they rarely appear in Top-10 lists.
- Scraping or republishing MovieLens files outside GroupLens terms.
- Inferring sensitive traits from genre/tag preferences and acting on those inferences.
- Treating session ratings collected in a classroom demo as production personal data without consent rules.

## Conclusions the evidence does not support

The current evidence does **not** support claims that:

1. The recommender maximizes real user satisfaction or watch time.
2. Matrix factorization is universally best for every user group or platform.
3. High novelty or coverage alone means recommendations are better for users.
4. The system is fair across demographic groups (those labels are unavailable).
5. Popularity fallback “solves” cold start rather than temporarily substituting popular titles.
6. Tag explanations are available or reliable for most users and movies.
7. Earlier exploratory tuning in `08_model_evaluation.ipynb` is an untouched final test estimate.

## Practical guardrails used in this project

- Chronological splits and validation-only tuning for the final MF setting (`docs/reproducibility.md`).
- Explicit relevance definition and leakage rules (`docs/target_and_leakage.md`).
- Beyond-accuracy reporting for novelty, diversity, coverage, and low-history users.
- App explanations should cite ratings/tags that were actually available as inputs, not invented marketing copy.
