# Experiments behind the v2 models

This note records how the v2 settings in `run_all.m` were chosen. **Every choice used engine-grouped 5-fold cross-validation on the 100 training engines. The official test set was evaluated once, at the end, in `run_all.m`.** The raw logs are in `results/model_search_log/`; the script is `experiments/run_model_search.m`. The README retells the same tables; this file is the slightly more complete log, plus a clearly labelled note on a parallel experimental run that was **not** shipped.

## Protocol (shipped search)

- Folds: `mod(unit - 1, 5) + 1`, so an engine is never on both sides of a split.
- Validation queries: for each held-out engine of life `L`, the rows at 20%, 25%, ..., 95% of `L` (16 per engine, **1,600 queries**). This mimics the truncated test engines.
- Metric: RMSE against the capped target `min(RUL, 125)`.
- Differences below about 0.3 RMSE are within noise at this sample size. Treat them as ties.

## Stage 1 — inputs (screen: GBT depth 3 × 150 trees, kNN k = 40, ridge λ = 100)

From `results/model_search_log/features.txt`:

| Input set | cols | GBT | kNN | Ridge |
|---|---:|---:|---:|---:|
| v1: 15-cycle mean + std + slope + cycle | 43 | 12.71 | 16.57 | 19.87 |
| 15-cycle mean + cycle | 15 | 12.44 | 13.05 | 19.89 |
| windows 5/15/30, mean + std + slope + cycle | 127 | 12.86 | 16.67 | 19.37 |
| windows 5/15/30, mean only + cycle | 43 | 12.64 | 13.85 | 19.34 |
| EWMA α = 0.05 + cycle | 15 | 12.91 | 13.79 | 20.74 |
| EWMA α = 0.10 + cycle | 15 | 12.29 | 12.86 | 19.99 |
| **EWMA α = 0.15 + cycle (chosen)** | 15 | **12.12** | **12.79** | 19.74 |
| EWMA α = 0.20 + cycle | 15 | 12.18 | 12.86 | 19.63 |
| EWMA α = 0.10, no cycle count | 14 | 15.89 | 16.25 | 20.03 |
| EWMA 0.10 + EWMA 0.30 + cycle | 29 | 12.26 | 13.27 | 19.63 |
| EWMA 0.10 + EWMA 0.03 + cycle | 29 | 12.46 | 14.12 | 18.47 |
| EWMA 0.10 + 15-cycle std + cycle | 29 | 12.60 | 16.88 | 20.08 |
| EWMA 0.10 + 30-cycle slope + cycle | 29 | 12.45 | 13.02 | 19.88 |

Chosen: EWMA α = 0.15 + cycle (lowest GBT among the EWMA + cycle rows). The gaps among the good rows (12.1–12.5) are small. Clear findings: short-window std/slope features hurt kNN, extra windows do not help, and the cycle number is essential (GBT 15.89 without it).

## Stage 2 — model settings (on the chosen 15 inputs)

From `models_*.txt`:

| Model | Grid | Best | CV RMSE |
|---|---|---|---:|
| Ridge | λ ∈ {10, 100, 1000, 3000} | λ = 1000 | 19.63 |
| kNN | k ∈ {10, 20, 40, 80, 120} | k = 80 (12.77); k = 40 is 12.79 | 12.77 |
| GBT | (depth, trees, lr) ∈ {(3,300,.05), (4,300,.05), (3,400,.1), (5,200,.05), (2,300,.1)} | (4, 300, 0.05) | 11.89 |
| Kernel ridge (800 random Fourier features in this grid) | γ ∈ {0.03, 0.1, 0.3} × λ ∈ {0.3, 1, 3, 10} | γ = 0.1, λ = 3 (11.82); γ = 0.1, λ = 1 is 11.86 | 11.82 |
| MLP (1 seed in this grid, 60 epochs, early stopping on `mod(unit,6)==0`) | hidden ∈ {32, 64, 128} × wd ∈ {1e-3, 3e-3} | 64 hidden, wd = 1e-3 | 11.97 |

Ridge stays near 20: it is limited by being linear. The shipped kernel ridge then uses **1,500** features (set after this grid); the ensemble-stage CV for KRR is 11.78.

## Stage 3 — RUL cap

Target `min(RUL, cap)`; CV error always measured against RUL capped at 125, so this comparison is biased towards 125 and is only a sanity check (`cap.txt`):

| Cap | 110 | 115 | 120 | **125** | 130 | 140 |
|---|---:|---:|---:|---:|---:|---:|
| GBT | 13.44 | 12.48 | 11.94 | **11.89** | 12.24 | 13.72 |
| KRR | 13.41 | 12.41 | 11.89 | **11.82** | 12.15 | 13.54 |

125, the usual C-MAPSS value, stays.

## Stage 4 — ensemble

Out-of-fold predictions of the four final models (kernel ridge now with 1,500 features; MLP averaged over 3 seeds), from `ensemble.txt`:

| | kNN | GBT | MLP | KRR | Equal-weight | **CV-weighted** |
|---|---:|---:|---:|---:|---:|---:|
| CV RMSE | 12.77 | 11.87 | 11.88 | 11.78 | 11.59 | **11.48** |

Weights (non-negative, sum to 1, grid step 0.05): kNN 0.00, GBT 0.40, MLP 0.25, KRR 0.35. The 11.48 is slightly optimistic because the weights were fitted on the same out-of-fold predictions. The official test evaluation is the clean number: ensemble RMSE **12.91**, NASA score **232.8**.

## Honest caveats (shipped pipeline)

- The stage-1 screen uses fixed settings, so the ranking of near-equal input sets is partly noise.
- Grids are small; one 5-fold split.
- MATLAB and Octave draw different random numbers for the same seed, so the MLP, kernel ridge, and ensemble will differ slightly in MATLAB. All figures here are from GNU Octave 9.4.

---

## Appendix: a parallel experimental run (not shipped)

A second, independent search ran at the same time as the shipped one, in a private working copy. It is **not** the code in this repository and **not** the numbers in `results/metrics.txt` or the README. It is recorded here so the two sets of figures are not mixed up.

**What differed.** Inputs were the 15-cycle rolling **means** plus the cycle number (no EWMA; 15 columns). Models were written slightly differently: kNN (k = 80), RBF kernel ridge via a **Nyström** approximation (800 landmarks, γ = 0.1, λ = 1), a **tanh** MLP (32 hidden units, Adam, 3 seeds, epoch count chosen by grouped CV, up to 120), and boosted trees (depth 4, 400 trees, learning rate 0.05, no row subsample). Ensemble weights were also fitted on out-of-fold predictions: kNN 0.10, kernel 0.10, MLP 0.55, GBT 0.25.

**Its engine-grouped CV RMSE** (same 1,600-query protocol, capped target): ridge on the original 43 inputs 19.66; kNN on 43 inputs 16.47; kNN on the 15 mean+cycle inputs 12.81; kernel ridge 11.96; MLP 11.80; boosted trees 12.22; ensemble **11.65**.

**Its official test numbers** (evaluated once, after those CV choices): kNN 13.46 / NASA 265.6; kernel ridge 12.99 / 239.0; MLP 12.34 / 225.3; boosted trees 12.82 / 223.3; ensemble **12.35 / 217.4**.

**Why it was not shipped.** Under the agreed rule (choose on training-set CV, then test once), the shipped ensemble is slightly better (CV 11.48 vs 11.65). The lower test RMSE in the parallel run is within noise of that and was not used as a reason to swap the code. The two searches agree on the important points: drop the noisy std/slope columns, keep the cycle count, and use a small non-linear ensemble. The shipped pipeline uses EWMA features, random-Fourier kernel ridge, a ReLU MLP with early stopping, and gradient-boosted trees with a deterministic 50% subsample, as implemented in `src/` and selected by `experiments/run_model_search.m`.
