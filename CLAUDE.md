# Project notes for Claude

@AGENTS.md

Claude-specific additions to AGENTS.md above:

- **Compute:** training, evaluation and data preparation run on Kaggle only. The backend may run locally (CPU or the local GPU) for development, tests and benchmarks on short clips.
- **Frontend ideas:** log new frontend feature suggestions in [docs/frontend.md](docs/frontend.md) under "Suggested features", not in the backend docs.
- **Kaggle:** use the Kaggle CLI with the token file from `KAGGLE_API_TOKEN`; never print it. Record each pushed run in `research/kaggle/queue.txt`.
