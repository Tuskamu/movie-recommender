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
