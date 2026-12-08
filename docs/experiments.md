# Experiments

All runs: matrix factorization (dim 64), global time-based split (val 10%, test 10%),
warm rows only, `seed=42`. Metric: RMSE on the val split unless stated otherwise.

## 1. λ sweep on ml-latest-small (dense Adam, lr=1e-3, batch 1024)

Baseline (predict μ): val RMSE 1.2740

| λ    | best val RMSE | best epoch | note         |
|------|---------------|------------|--------------|
| 1e-4 | 1.0482        | 8          | overfitting  |
| 1e-2 | ~1.047        | ~10        | overfitting  |
| 0.1  | 0.9765        | 35         | best         |
| 0.3  | 0.9772        | 29         | tie with 0.1 |
| 1    | 1.0451        | 59         | underfitting |

- Val has only 710 rows → ~±0.03 noise; 0.1 and 0.3 are indistinguishable.
- 545k parameters vs 80k training rows → heavy overfitting without strong regularization.
- Used as a debugging dataset only; real tuning is done on ml-32m.

## 2. Training speed on ml-32m (1 epoch, λ=0.1, lr=1e-3)

| optimizer          | batch | steps  | epoch time | val RMSE after 1 epoch |
|--------------------|-------|--------|------------|------------------------|
| dense Adam         | 1024  | 25,000 | 191.0 s    | 0.8518                 |
| dense Adam         | 8192  | 3,125  | 30.3 s     | 0.8589                 |
| SparseAdam         | 1024  | 25,000 | 108.8 s    | 0.8617                 |
| SparseAdam         | 8192  | 3,125  | **19.8 s** | 0.8670                 |

Cost model fitted from the two batch sizes: `time ≈ a · steps + S`

| optimizer  | a (fixed cost per step) | S (per-epoch, row-proportional) |
|------------|-------------------------|---------------------------------|
| dense Adam | ~7.3 ms                 | ~7 s                            |
| SparseAdam | ~4.1 ms                 | ~7 s                            |

- S matches the separately measured data-loading time (~6 s/epoch) → the mmap Dataset is not the bottleneck.
- Per-step cost barely depends on batch size → it scales with **embedding table size**, not rows.
  Dense Adam updates all 14.4M parameters (plus its moment buffers) every step even though a
  batch touches only a few thousand rows. Sparse gradients + SparseAdam remove this (−44% per step).
- Overall: 191 s → 19.8 s per epoch (**9.6× faster**).
- Larger batch = fewer updates per epoch; with Adam each step moves params by ~lr, so after one
  epoch the small batch is further along. This says nothing about final quality (see §3).

## 3. Dense vs sparse to convergence (ml-32m, λ=0.1, lr=1e-3, batch 8192, patience 2)

| optimizer  | best val RMSE | best epoch | stopped | epoch time | total time |
|------------|---------------|------------|---------|------------|------------|
| dense Adam | 0.8381        | 8          | 10      | ~33 s      | ~5.5 min   |
| SparseAdam | **0.8347**    | 24         | 26      | ~20 s      | ~9 min     |

- Val has 480,908 rows → ~±0.001 noise, so the 0.0034 gap is real.
- Dense leads early but plateaus around epoch 6; sparse passes it at epoch 10 (~3.3 min).
- Hypothesis (not proven): dense Adam keeps moving rows absent from the batch with stale momentum,
  which helps early but adds noise near convergence. SparseAdam ("lazy" Adam) only updates rows
  that appear in the batch.
- **Decision: SparseAdam + batch 8192.**

## 4. λ and lr on ml-32m (SparseAdam, batch 8192)

Baseline (predict μ): val RMSE 1.0266

| λ     | lr   | best val RMSE | best epoch | train RMSE | note                        |
|-------|------|---------------|------------|------------|-----------------------------|
| 0.1   | 1e-3 | 0.8347        | 24         | 0.797      | underfitting                |
| 0.1   | 3e-3 | 0.8384        | 8          | 0.802      | 3× faster, worse plateau    |
| 0.03  | 1e-3 | 0.8073        | 16         | 0.692      | flat plateau                |
| 0.01  | 1e-3 | 0.8062        | 8          | 0.678      | val rises after epoch 8     |
| 0.003 | 1e-3 | 0.8094        | 5          | 0.694      | overfitting starts early    |

- Full U-curve observed. Minimum lies between λ=0.01 and 0.03.
- Optimal λ is much smaller than on ml-latest-small: 25.6M rows vs 14.4M parameters,
  so the data itself regularizes the model.
- Higher lr converges faster but settles at a worse point by oscillating around the minimum.
  A learning-rate schedule could combine both; not needed at ~20 s/epoch.

**Final choice: λ=0.03, lr=1e-3, SparseAdam, batch 8192.**
0.01 and 0.03 are within noise 0.0011. By the one-standard-error rule I pick the more
regularized model. It sits in the middle of the flat region, away from the overfitting side
, and its val curve plateaus instead of turning up.

Val RMSE 0.8073 → **21.4% better than the μ baseline.**

## 5. Test set (final, evaluated once)

Checkpoint: `mf_ml-32m_reg0.03_batch_size8192_sparseTrue_lr0.001.pt`
(`python -m recommender.training.evaluate <checkpoint>`)

| split | rows    | μ baseline RMSE | model RMSE | improvement |
|-------|---------|-----------------|------------|-------------|
| val   | 480,908 | 1.0266          | 0.8073     | 21.4%       |
| test  | 312,952 | 1.0070          | **0.8114** | **19.4%**   |

- Sanity checks: μ restored from the checkpoint buffer (3.532); val RMSE reproduces the
  training log exactly (0.8073).
- Test is 0.0041 worse than val (noise ~±0.001): expected from selecting λ on val and from
  the test period lying further in the future. The gap is small, so no sign of overfitting
  to the val split.
- No hyperparameters were changed after looking at the test score.

## 6. Top-K ranking (ml-32m, K=10)

Setup: for each user, score all 50,977 movies, drop movies already seen
(val: train; test: train + val), take the top 10. A movie is *relevant* if the user rated it
>= 4.0 in the evaluated split; only users with at least one relevant movie are evaluated
(val: 6,428 users, test: 4,310 users). Metrics are averaged per user.

### 6.1 Pure MF loses to popularity

The RMSE-trained model ranks by `p_u·q_i + b_i` (μ and b_u don't change a user's ranking).

| method     | precision@10 | recall@10 | NDCG@10 | median #train ratings of recommended |
|------------|--------------|-----------|---------|--------------------------------------|
| MF         | 0.0277       | 0.0160    | 0.0320  | 81                                   |
| popularity | 0.0654       | 0.0298    | 0.0781  | 56,734                               |

Diagnosis: MF was trained only on movies users *chose to watch*, so it estimates
"would they like it, given they watch it" but not "would they watch it at all". It ranks
obscure movies with a few high ratings at the top (median 81 ratings vs. 56,734 for popularity).
Known result for RMSE-optimized models on top-N tasks (Cremonesi, Koren & Turrin, RecSys 2010).

### 6.2 Blending MF with a popularity prior

`score = p_u·q_i + b_i + α · log(1 + n_i)`, where `n_i` = #train ratings of movie i.
Motivation: P(watch and like) ≈ P(watch) · P(like | watch); in log space the product becomes a
sum, with popularity as a rough proxy for P(watch). α is chosen on **val**, then test is
evaluated once with that α.

Val sweep:

| α          | precision@10 | recall@10 | NDCG@10    | median #ratings |
|------------|--------------|-----------|------------|-----------------|
| 0 (MF)     | 0.0344       | 0.0211    | 0.0404     | 95              |
| 0.05       | 0.0831       | 0.0454    | 0.0971     | 2,338           |
| 0.1        | 0.1062       | 0.0556    | 0.1247     | 20,980          |
| **0.2**    | **0.1113**   | **0.0563**| **0.1304** | 34,414          |
| 0.5        | 0.1012       | 0.0484    | 0.1183     | 50,196          |
| 1          | 0.0905       | 0.0429    | 0.1064     | 53,953          |
| 2          | 0.0804       | 0.0369    | 0.0953     | 56,734          |
| popularity | 0.0622       | 0.0282    | 0.0744     | 59,287          |

- Every α >= 0.05 beats popularity: MF adds real personalization once the "will they watch"
  signal is supplied.
- NDCG peaks at α=0.2 and falls toward popularity as α grows.

Test (evaluated once, α=0.2 fixed from val):

| method          | precision@10 | recall@10 | NDCG@10    |
|-----------------|--------------|-----------|------------|
| MF              | 0.0277       | 0.0160    | 0.0320     |
| popularity      | 0.0654       | 0.0298    | 0.0781     |
| **MF + pop**    | **0.1137**   | **0.0628**| **0.1369** |

**MF + popularity prior: NDCG@10 +75% over popularity, 4.3× over pure MF.**

ml-latest-small has only ~20 evaluable users, so its ranking numbers are noise and not reported.

Future work: train directly for ranking (BPR loss with negative sampling) instead of
correcting an RMSE model with a prior.

## 7. Serving: async blocking, threads and workers (CPU, 16 logical cores)

Load test: `scripts/bench_api.py`, 32 concurrent `/recommendations` requests (k=10, random
users) for 10 s, with `/health` probed every 50 ms from a separate process. Idle `/health` is
~2.5 ms in every run.

**First attempt was measuring the client, not the server.** The original script generated load
and probed `/health` from a single Python process and event loop. Every server configuration
landed at ~240-290 req/s, including 4 workers. With the server fixed, moving the load to 4
client processes more than doubled throughput (297 -> 665 req/s) and the "loaded" `/health`
latency of ~100 ms turned out to be the client's own event loop. Early conclusions drawn from
it ("`def` is slower than `async def`") were wrong.

With the corrected multi-process client (`torch.set_num_threads(1)` in all rows):

| endpoint    | uvicorn workers | `/health` p50 under load | rec p99 | throughput  |
|-------------|-----------------|--------------------------|---------|-------------|
| `async def` | 1               | 52.7 ms                  | 92 ms   | 539 req/s   |
| `def`       | 1               | 18.8 ms                  | 86 ms   | 665 req/s   |
| `def`       | 4               | **4.4 ms**               | 78 ms   | **1,290 req/s** |

- `async def` runs the ~1 ms of PyTorch scoring on the event loop, so `/health` queues behind
  it. A sync `def` endpoint runs in the threadpool and keeps the loop responsive.
- Threads do not give parallel Python (GIL), so a single worker stays close to one core.
  `--workers` gives each process its own interpreter and GIL. The client shares the same
  machine, so 1,290 req/s is a lower bound.
- PyTorch defaulted to 10 intra-op threads per call; with 40 threadpool threads that
  oversubscribes 16 cores. For a ~1 ms matmul one thread per request is enough
  (`TORCH_THREADS`, default 1).
- Sanity check (Little's law): 665 req/s x 44.5 ms ≈ 30 in flight, against 32 sent.

Decision: sync `def` endpoint, `torch_threads=1`, scale with uvicorn workers.

## 8. Redis cache: fault tolerance and hit rate (CPU, 4 workers, 32 concurrent)

Cache-aside in front of the model: key `rec:{model}:user:{id}:{k}`, all unknown users share
`rec:{model}:popular:{k}`, TTL 1 h. The model name in the key means a new model never serves
the previous model's lists.

**Fault tolerance.** `docker pause redis` freezes Redis: connections stay open but nothing
answers, the worst case for a client.

| Redis           | client                          | rec p50 | throughput  |
|-----------------|---------------------------------|---------|-------------|
| down (stopped)  | redis-py defaults (10 retries)  | -       | 13 s for one get + set |
| paused          | 50 ms timeout, no retries       | 138 ms  | 230 req/s   |
| paused          | + circuit breaker (5 s cooldown)| 23 ms   | 1,186 req/s |
| healthy         | -                               | 29 ms   | 1,025 req/s |

- Catching the exception is not enough. Without a breaker every request pays two timeouts,
  so a frozen cache made the API 5x slower than having no cache at all
  (Little's law: 32 / 0.138 s ≈ 232 req/s, as measured).
- With the breaker a failed call skips Redis for 5 s and requests go straight to the model.
  Throughput returns to the no-cache level, and the log gets one line per cooldown instead of
  one per request.

**Does the cache help?** Users drawn uniformly or from a Zipf distribution
(P(rank r) ∝ 1/r), hit rate from Redis's `keyspace_hits` / `keyspace_misses`:

| traffic            | cache             | hit rate | rec p50 | throughput  | `/health` p50 |
|--------------------|-------------------|----------|---------|-------------|---------------|
| uniform            | on, empty         | 17.4%    | 28.6 ms | 1,094 req/s | 5.3 ms        |
| Zipf s=1           | on, empty         | 61.2%    | 21.6 ms | 1,187 req/s | 3.8 ms        |
| Zipf s=1           | on, warm          | 70.1%    | 18.8 ms | 1,399 req/s | 3.6 ms        |
| Zipf s=1           | off               | -        | 14.7 ms | 1,416 req/s | 13.6 ms       |

- Uniform traffic still hits 17%: ~15% of requested IDs are unknown users, and they all share
  the one popularity key.
- **At 70% hits the cache only breaks even on throughput.** With cost per request
  `t_get + (1 - h)(t_model + t_set)` against `t_model`, the break-even hit rate is
  `(t_get + t_set) / (t_model + t_set)`. A Redis round trip plus JSON in Python costs about
  as much as the ~1 ms model call, which puts break-even near 2/3, where we measured.
- What the cache does buy at this model size is CPU: a hit waits on a socket instead of
  scoring 51k movies, so `/health` under load stays at 3.6 ms instead of 13.6 ms.
- The win grows with model cost: for a 50 ms model, the same 70% hit rate would remove about
  70% of the compute.

Decision: keep the cache on (safe behind the breaker, saves CPU), and say plainly that for a
1 ms matrix-factorization model it is not a throughput optimization.
