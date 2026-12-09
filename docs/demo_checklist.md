# Oral / Live Demo Checklist

Total target time: **8–10 minutes**.

## Before the demo

- [ ] Activate the project environment
- [ ] Run `python scripts/download_movielens.py` once if needed
- [ ] Start the app: `python -m streamlit run app_v2.py`
- [ ] Confirm `http://localhost:8501` loads
- [ ] Keep notebooks 11–13 and `docs/final_report.md` ready for metric screenshots

## Suggested live script

### 1. Question (30–45 sec)

- State the question: relevant and varied recommendations without only popular titles, including new/thin users.
- Point to MovieLens Latest Small as the data source.

### 2. Data and fairness (1 min)

- Show `docs/data_dictionary.md` briefly (source, access date, limits).
- Mention chronological train/validation/test and seed `42`.
- Say relevant label = rating ≥ 4.0.

### 3. Methods (1 min)

- Popularity = baseline
- Item-item CF = neighborhood personalization
- Matrix factorization = latent factors
- One sentence each on why these three, not a large model zoo

### 4. Offline results (2 min)

- Show final-test table from notebook 13 or the README summary: MF wins ranking metrics
- Show beyond-accuracy table: Item-CF wins coverage/novelty; popularity/MF concentrate on known titles
- Show cold-start slice: MF still best, but scores remain modest

### 5. Live app walkthrough (3–4 min)

1. Select genres (for example Action, Sci-Fi)
2. Rate 3–5 movies the audience knows (include at least one 5-star and one lower rating)
3. Click **Get Recommendations**
4. Move **Novelty** or **Variety** up, click **Apply Slider Mix to Current Pool**, and show the Top-10 change
5. Open **Why This Movie?** on two cards:
   - Point out a cited rating (“Because you rated …”)
   - Point out tags when present, or note sparsity when absent
6. Optional: clear ratings / use fewer ratings to show thin-profile behavior and fallback language

### 6. Ethics and limits (1 min)

- Offline ≠ satisfaction
- Popularity feedback loops
- Who is missing from MovieLens
- Claims the evidence does not support

### 7. Close (30 sec)

- Answer: MF helps relevance, but variety/coverage need explicit tradeoffs
- Point to `docs/final_report.md` for the written summary

## Backup if the app fails

- Walk through saved outputs in notebooks 11–13
- Show explanation smoke-test examples from `recommender/explanations.py` behavior described in the final report
- Still cover question, methods, metrics, and ethics

## Recording tips

- Capture terminal startup + browser window
- Zoom the Why This Movie expander so ratings/tags are readable
- Avoid retuning models live; use frozen seed/settings only
