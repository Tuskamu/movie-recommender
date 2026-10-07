# Movie Recommender System

Real-time movie recommendation API built on the MovieLens dataset.

**Stack:** PyTorch (Matrix Factorization) · FastAPI · Redis · Docker

## Roadmap

- [ ] **Phase 1 — Model layer:** memory-efficient data pipeline and Matrix Factorization in PyTorch
- [ ] **Phase 2 — API layer:** async FastAPI endpoints for serving recommendations
- [ ] **Phase 3 — Caching:** Redis cache for popular queries with graceful cache-miss fallback
- [ ] **Phase 4 — Containerization:** one-command startup via `docker compose`

## Project Structure

```
├── configs/          # hyperparameters & paths
├── data/             # raw & processed MovieLens data (not tracked)
├── artifacts/        # trained weights & ID mappings (not tracked)
├── scripts/          # entrypoints: download, preprocess, train
├── src/recommender/
│   ├── data/         # preprocessing & Dataset
│   ├── models/       # Matrix Factorization module
│   ├── training/     # training loop & metrics
│   ├── inference/    # model loading & top-K retrieval
│   ├── api/          # FastAPI app & routes
│   └── cache/        # Redis client
└── tests/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[train,api,dev]"
```

## Data

This project uses the [MovieLens](https://grouplens.org/datasets/movielens/) dataset by GroupLens Research.
The data is not redistributed in this repository, per the MovieLens usage license.
