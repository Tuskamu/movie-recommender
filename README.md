# Movie Recommender System

Real-time movie recommendation API built on the MovieLens dataset.

**Stack:** PyTorch (Matrix Factorization) · FastAPI · Redis · Docker

## Results (MovieLens 32M, time-based split)

| metric (held-out test set)  | baseline           | model                       |
|-----------------------------|--------------------|-----------------------------|
| RMSE                        | 1.0070 (predict μ) | **0.8114** (−19.4%)         |
| NDCG@10                     | 0.0781 (popularity)| **0.1369** (+75%)           |
| Training time per epoch     | 191 s (dense Adam) | **19.8 s** (9.6× faster)    |

Key findings (details and all runs in [`docs/experiments.md`](docs/experiments.md)):

- **Time-based split, warm users only.** Train/val/test are split by timestamp (80/10/10),
  so the model always predicts the future. ~85–90% of val/test ratings come from users or
  movies unseen in train (cold start) and are excluded from MF evaluation.
- **Profiling the training loop.** Per-step cost barely depended on batch size; it scaled with
  embedding table size because dense Adam updated all 14.4M parameters every step.
  Sparse embeddings + `SparseAdam` cut the per-step cost by 44%; combined with a larger batch,
  an epoch went from 191 s to 19.8 s, and the final model was also more accurate.
- **Low RMSE ≠ good recommendations.** The RMSE-trained model lost to a plain popularity
  baseline on top-10 ranking (NDCG 0.032 vs. 0.078): it learned "would they like it if they
  watched it", not "would they watch it", and recommended obscure movies (median 81 ratings).
  Adding a popularity prior, `score = p_u·q_i + b_i + α·log(1 + n_i)` with α tuned on val,
  beats both.
- **Hyperparameters chosen on val only;** the test set was evaluated once.

## Roadmap

- [x] **Phase 1 — Model layer:** memory-efficient data pipeline and Matrix Factorization in PyTorch
- [ ] **Phase 2 — API layer:** async FastAPI endpoints for serving recommendations
- [ ] **Phase 3 — Caching:** Redis cache for popular queries with graceful cache-miss fallback
- [ ] **Phase 4 — Containerization:** one-command startup via `docker compose`

## Project Structure

```
├── data/             # raw & processed MovieLens data (not tracked)
├── artifacts/        # trained checkpoints (not tracked)
├── docs/             # experiment log
├── scripts/          # dataset download
├── src/recommender/
│   ├── data/         # preprocessing, memory-mapped Dataset, user→items index
│   ├── models/       # Matrix Factorization module
│   ├── training/     # trainer, RMSE & ranking evaluation, metrics
│   ├── inference/    # top-K recommendation (MF, popularity, blend)
│   ├── api/          # FastAPI app & routes (Phase 2)
│   └── cache/        # Redis client (Phase 3)
└── tests/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[train,api,dev]"
```

## Usage

```bash
# 1. Download and preprocess (use ml-latest-small for quick debugging)
python scripts/download_data.py ml-32m
python -m recommender.data.preprocessing ml-32m

# 2. Train (final configuration)
python -m recommender.training.trainer ml-32m --reg 0.03 --epochs 50 --batch_size 8192 --sparse

# 3. Evaluate: RMSE on val/test, alpha sweep on val, top-10 ranking on test
python -m recommender.training.evaluate artifacts/mf_ml-32m_reg0.03_batch_size8192_sparseTrue_lr0.001.pt
```

## Data

This project uses the [MovieLens](https://grouplens.org/datasets/movielens/) dataset by GroupLens Research.
The data is not redistributed in this repository, per the MovieLens usage license.
