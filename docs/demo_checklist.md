# Oral / Live Demo Checklist

Total target time: **8–10 minutes**.

## Before the demo

- [ ] Activate the project environment
- [ ] Run `python scripts/download_movielens.py` once if needed
- [ ] Start the FastAPI backend: `uvicorn api.main:app --reload --port 8000`
- [ ] In a second terminal, enter `react-frontend/`, run `npm install` if needed, then `npm run dev`
- [ ] Confirm `http://localhost:5173` loads
- [ ] Confirm startup commands, button labels, and demo behavior with the interface maintainer
- [ ] Keep `notebooks/07_model_evaluation_final.ipynb` and `docs/final_report.md` ready for metric screenshots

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

- Show final-test table from notebook 07 or the README summary: MF wins ranking metrics
- Show beyond-accuracy table: Item-CF wins coverage/novelty; popularity/MF concentrate on known titles
- Show low-history user results (20 or fewer training ratings): MF still best, but scores remain modest

### 5. Live app walkthrough (3–4 min)

1. Select genres (for example Action, Sci-Fi)
2. Rate 3–5 movies the audience knows (include at least one 5-star and one lower rating)
3. Generate recommendations
4. Increase novelty or variety and show how the Top-10 changes
5. Open **Why This Movie?** on two cards:
   - Point out a rating or genre match used as supporting information
   - Point out tags when present, or note sparsity when absent
6. Optional: clear ratings / use fewer ratings to show thin-profile behavior if supported

### 6. Ethics and limits (1 min)

- Offline ≠ satisfaction
- Popularity feedback loops
- Who is missing from MovieLens
- Claims the evidence does not support

### 7. Close (30 sec)

- Answer: MF helps relevance, but variety/coverage need explicit tradeoffs
- Point to `docs/final_report.md` for the written summary

## Backup if the app fails

- Walk through saved outputs in `notebooks/07_model_evaluation_final.ipynb`
- Show available explanation examples from `recommender/explanations.py`
- Still cover question, methods, metrics, and ethics

## Recording tips

- Capture terminal startup + browser window
- Zoom the Why This Movie expander so ratings/tags are readable
- Avoid retuning models live; use frozen seed/settings only
