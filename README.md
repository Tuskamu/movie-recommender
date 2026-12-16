# Movie Recommender System

[![CI](https://github.com/Tuskamu/movie-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/Tuskamu/movie-recommender/actions/workflows/ci.yml)

Real-time movie recommendation API built on the MovieLens dataset.

**Stack:** PyTorch (Matrix Factorization) · FastAPI · Redis · Docker

## Results (MovieLens 32M, time-based split)

| metric (held-out test set)  | baseline           | model                       |
|-----------------------------|--------------------|-----------------------------|
| RMSE                        | 1.0070 (predict μ) | **0.8114** (−19.4%)         |
| NDCG@10                     | 0.0781 (popularity)| **0.1369** (+75%)           |
| Training time per epoch     | 191 s (dense Adam) | **19.8 s** (9.6× faster)    |
| API throughput (CPU, 32 concurrent) | 539 req/s (`async def`, 1 worker) | **1,290 req/s** (`def`, 4 workers) |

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
- **Measure the load generator, too.** The first load test topped out at ~280 req/s for every
  server configuration: the single-process client was the bottleneck. With a multi-process
  client, `async def` with PyTorch inside blocked the event loop (`/health` p50 53 ms under
  load), a sync `def` endpoint fixed it (19 ms), and uvicorn workers gave real parallelism
  past the GIL (4.4 ms, 1,290 req/s). PyTorch is pinned to 1 intra-op thread per request
  to avoid oversubscribing the cores.
- **A cache must not be a single point of failure.** With Redis frozen, every request paid two
  timeouts and throughput fell from 1,025 to 230 req/s, worse than no cache at all. A circuit
  breaker (skip Redis for 5 s after a failure) brought it back to 1,186 req/s.
- **Measure whether the cache pays off.** Under Zipf traffic the warm cache hits 70%, yet
  throughput only matches the no-cache server: a Redis round trip costs about as much as the
  1 ms model call. It still frees CPU (`/health` p50 3.6 ms vs 13.6 ms under load).
- **CPU-only image.** The API image installs the CPU build of PyTorch (931 MB layer vs 4 GB
  for the CUDA build); the code itself is under 1 MB. The model bundle is mounted at runtime,
  so a new model needs no rebuild and no MovieLens-derived data ends up in the image.

## Roadmap

- [x] **Phase 1 — Model layer:** memory-efficient data pipeline and Matrix Factorization in PyTorch
- [x] **Phase 2 — API layer:** FastAPI service with cold-start fallback, load-tested
- [x] **Phase 3 — Caching:** Redis cache-aside with circuit breaker and model-only fallback
- [x] **Phase 4 — Containerization:** `docker compose` (API + Redis), healthchecks, CI

## Quickstart (Docker)

Needs Docker and the serving bundle in `artifacts/serving` (see [Usage](#usage), steps 1–4).

```bash
docker compose up --build
```

Then open http://127.0.0.1:8000/docs. Redis runs as a bounded LRU cache (256 MB, no
persistence) that only the API can reach; stopping it (`docker compose stop redis`) leaves the
API serving from the model.

## Project Structure

```
├── data/             # raw & processed MovieLens data (not tracked)
├── artifacts/        # trained checkpoints and the serving bundle (not tracked)
├── docs/             # experiment log
├── scripts/          # dataset download, API load test
├── src/recommender/
│   ├── data/         # preprocessing, memory-mapped Dataset, user→items index
│   ├── models/       # Matrix Factorization module
│   ├── training/     # trainer, RMSE & ranking evaluation, metrics
│   ├── inference/    # top-K recommendation, model loading, Recommender service
│   ├── api/          # FastAPI app, routes, schemas, dependencies
│   └── cache/        # Redis cache-aside, fail-fast client, circuit breaker
├── tests/            # pytest: API (fake recommender), cache (fake Redis), metrics, UserItems
├── Dockerfile        # API image: CPU-only PyTorch, non-root, bundle mounted at runtime
├── compose.yaml      # API + Redis
└── .github/workflows # CI: ruff, pytest, docker build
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

# 4. Export the serving bundle (model + ID maps + seen items + titles) to artifacts/serving
python -m recommender.training.export artifacts/mf_ml-32m_reg0.03_batch_size8192_sparseTrue_lr0.001.pt --alpha 0.2
```

### Serving

```bash
uvicorn recommender.api.main:app --workers 4
```

| endpoint                           | description                                                  |
|------------------------------------|--------------------------------------------------------------|
| `GET /health`                      | model name and size                                          |
| `GET /recommendations/{user_id}?k=10` | top-k unseen movies; unknown users get popular movies (`source: "popularity"`) |

Interactive docs at http://127.0.0.1:8000/docs. Settings come from environment variables
or `.env`: `ARTIFACTS_DIR`, `DEVICE`, `TORCH_THREADS`, `CACHE_ENABLED`, `REDIS_URL`,
`REDIS_TIMEOUT_SECONDS`, `CACHE_TTL_SECONDS`, `CACHE_COOLDOWN_SECONDS`.

Redis for local development:

```bash
docker run -d --name redis -p 6379:6379 redis:7
```

The API starts and serves without Redis; recommendations then come straight from the model.

```bash
pytest                          # unit + API tests (no model bundle needed)
python scripts/bench_api.py --zipf 1.0   # load test with skewed traffic, prints hit rate
```

## Future work

- Train for ranking directly (BPR loss with negative sampling) instead of correcting an
  RMSE model with a popularity prior.
- Export the model to ONNX and drop PyTorch from the serving image (most of its size).

## Data

This project uses the [MovieLens](https://grouplens.org/datasets/movielens/) dataset by GroupLens Research.
The data is not redistributed in this repository, per the MovieLens usage license.
