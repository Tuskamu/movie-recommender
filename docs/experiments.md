# Experiments

## λ sweep (ml-latest-small, dense Adam, lr=1e-3, batch 1024)
Baseline (predict μ): val RMSE 1.2740

| λ    | best val RMSE | epoch | note          |
|------|---------------|-------|---------------|
| 1e-4 | 1.0482        | 8     | overfitting   |
| 1e-2 | ~1.047        | ~10   | overfitting   |
| 0.1  | 0.9765        | 35    | best          |
| 0.3  | 0.9772        | 29    | tie with 0.1  |
| 1    | 1.0451        | 59    | underfitting  |

Val has 710 rows → ±0.03 noise; 0.1 and 0.3 indistinguishable.

## Training speed (ml-32m, 1 epoch, dense Adam, λ=0.1)
| batch | steps  | time   | val RMSE |
|-------|--------|--------|----------|
| 1024  | 25,000 | 191.0s | ?        |
| 8192  | 3,125  | 30.3s  | 0.8589   |

Fit: ~7.3 ms fixed cost per step + ~7 s data loading per epoch.
Hypothesis: dense Adam updates all 14.4M params each step. Next: sparse embeddings + SparseAdam.

	      batch 1024         |      batch 8192
dense	191,0 s, val 0,8518  |	 30,3 s, val 0,8589
sparse	108,8 s, val 0,8617	 |   19,8 s, val 0,8670

Fit: ~4.1 ms fixed cost per step + ~7 s data loading per epoch. SparseAdam optimizer contributed to around %56 time efficiency. 