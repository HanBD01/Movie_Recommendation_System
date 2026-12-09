# Movie Recommendation System — React Frontend

Interactive React UI for the Movie Recommendation System. It talks to the FastAPI layer in `/api`, which calls the same `recommender/` package used by `app_v2.py`.

## Run

From the repo root, start the Python API:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --reload --port 8000
```

In a second terminal:

```powershell
cd react-frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Layout

```text
src/
  components/   reusable UI pieces
  hooks/        preference + saved-movie state
  services/     API client
  types/        shared TypeScript types
  data/         offline mock fallback
  App.tsx       screen composition
  index.css     UI styles
```
