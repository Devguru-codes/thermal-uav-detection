# Project notes for Claude

Thermal UAV person and vehicle detection: research (training and scoring on Kaggle) plus a FastAPI backend that serves the chosen model. Start with [README.md](README.md).

- **Compute:** training, evaluation and data preparation run on Kaggle only. The backend may run locally for development and tests.
- **Secrets:** never print or commit the Kaggle token. Backend secrets and settings live in `backend/.env` (git-ignored); every setting is listed in `backend/.env.example` and [docs/backend.md](docs/backend.md), and `backend/tests/test_docs.py` fails if one is missing.
- **Backend:** code in `backend/app/`, API reference in [docs/backend.md](docs/backend.md), speed in [docs/backend_benchmarks.md](docs/backend_benchmarks.md). Run `pytest` and `ruff check .` from `backend/` before committing.
- **Frontend:** built by someone else against [docs/backend.md](docs/backend.md). Suggested frontend features are logged in [docs/frontend.md](docs/frontend.md); add new frontend ideas there, not to the backend docs. `frontend/` is only a basic test page.
- **Research:** code in `research/`, results in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), plan in [docs/ROADMAP.md](docs/ROADMAP.md). BIRDSAI TestReal is scored once, at the end (`FINAL = True`); never use it for decisions.
- **Weights:** not in git. `python models/download.py` fetches them from GitHub releases with SHA-256 checks.
