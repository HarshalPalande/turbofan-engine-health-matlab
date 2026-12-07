# Turbofan Engine Health Monitoring & RUL Prediction

A MATLAB pipeline for **condition monitoring** and **remaining-useful-life (RUL) prediction** on the NASA C-MAPSS FD001 turbofan data. It builds a health indicator, raises a fault-onset alarm when an engine leaves its healthy baseline, and predicts how many operating cycles are left. All models are written from scratch with **base MATLAB functions only** (no toolboxes), so the same code runs in GNU Octave. Two generations are kept side by side: **v1** (ridge regression and k-nearest neighbours on rolling-window features) and **v2** (smoothed-sensor features; gradient-boosted trees, a small neural network, RBF kernel ridge, and a cross-validation-weighted ensemble of them). On the 100 official test engines, v2 brings RMSE from **17.01 to 12.91** cycles and the NASA score from **446.5 to 232.8**; every v2 choice was made on training engines only (see [Model search](#model-search-how-v2-was-chosen)).

This repository was developed and **tested with GNU Octave 9.4**. The sources are written for MATLAB R2016b or newer as well; that environment has not been run here.

A function-by-function walkthrough (signatures, formulas, and data shapes) is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The model-search log, including a short note on a parallel experimental run that was not shipped, is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Motivation

A modern engine is full of sensors, but a maintenance team still has to answer two practical questions: *has this unit started to degrade?* and *how long can it keep running?* Doing that from raw time series — rather than from a fixed schedule — is the idea behind condition monitoring and predictive maintenance. C-MAPSS is a public, well-documented stand-in for that problem: each simulated turbofan starts healthy, develops a fault at an unknown point, and degrades until failure. The work here is a complete, explainable baseline: clean the signals, compare each engine to its own early life, summarise the recent window, detect departure from baseline, and predict RUL with models you can derive on paper.

## Dataset

NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation), subset **FD001**: one operating condition, one fault mode (HPC degradation).

| File | Content | Size on this run |
|---|---|---|
| `train_FD001.txt` | 100 engines run to failure | 20,631 rows × 26 columns |
| `test_FD001.txt` | 100 engines cut off before failure | 13,096 rows × 26 columns |
| `RUL_FD001.txt` | true RUL at the last recorded cycle of each test engine | 100 × 1 |

Each train/test row is one engine at one cycle. The 26 columns are:

1. unit id
2. cycle (operating time)
3–5. operational settings (loaded, then unused: they do not vary in a useful way on FD001)
6–26. sensors s1–s21

**Source.** NASA Prognostics Center of Excellence data repository. `download_data.sh` fetches the unmodified text files from a public GitHub mirror into `data/` (the raw files are git-ignored).

**Citation.** A. Saxena, K. Goebel, D. Simon, and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” in *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*, Denver, CO, 2008.

## Architecture and how it works

### 1. High-level architecture

```mermaid
flowchart TB
  subgraph repo["Repository"]
    DL["download_data.sh"]
    RA["run_all.m  —  pipeline entry point"]
    SRC["src/  —  26 helpers, no file I/O"]
    EXP["experiments/  —  run_model_search.m, CV only"]
    DATA["data/  —  raw FD001, git-ignored"]
    RES["results/  —  metrics, CSV, plots, search logs"]
  end
  DL -->|"train, test, RUL text files"| DATA
  DATA --> RA
  DATA --> EXP
  RA --> SRC
  EXP --> SRC
  RA --> RES
  EXP --> RES
```

`run_all.m` adds `src/` to the path, reads `data/`, calls the helpers, and writes `results/`. Helpers never call `run_all` and never write files. `experiments/run_model_search.m` is a second entry point: it uses the same helpers, touches only training data, and writes the logs in `results/model_search_log/`. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### 2. End-to-end data flow

Shapes below are from a full FD001 run.

```mermaid
flowchart TD
  RAW["train 20,631 x 26<br/>test 13,096 x 26<br/>RUL 100 x 1"]
  RAW --> LOAD["load_cmapss<br/>unit, cycle, sensors n x 21"]
  LOAD --> DROP["find_constant_sensors<br/>14 sensors kept, 7 dropped"]
  DROP --> LAB["add_rul on train only<br/>yTr = min(rul, 125)<br/>20,631 x 1"]
  DROP --> NORM["baseline_normalize, nBase = 20<br/>XnTr 20,631 x 14<br/>XnTe 13,096 x 14, training scale"]
  NORM --> FEAT["rolling_features, w = 15<br/>F = mean, std, slope<br/>20,631 x 42 and 13,096 x 42"]
  FEAT --> XMAT["v1: X = [F, cycle]<br/>20,631 x 43 and 13,096 x 43"]
  NORM --> FEAT2["v2: make_features, EWMA alpha = 0.15<br/>[smoothed sensors, cycle]<br/>20,631 x 15 and 13,096 x 15"]
  FEAT2 --> ENS["fit_ensemble: kNN, GBT, MLP, KRR<br/>weights from out-of-fold CV predictions"]
  FEAT --> HI["health indicator<br/>ridge on rolling means"]
  HI --> ALARM["detect_fault_onset<br/>30-cycle HI baseline, 3-sigma, 5 in a row"]
  XMAT --> CV["5-fold CV by engine<br/>lambda = 3000, k = 80"]
  XMAT --> Q["last cycle of each test engine<br/>v1 Xq 100 x 43, v2 100 x 15"]
  CV --> Q
  ENS --> Q
  LAB --> Q
  Q --> OUT["RMSE, NASA score, plots, CSV"]
  ALARM --> OUT
```

On this run the kept sensors were `[2 3 4 7 8 9 11 12 13 14 15 17 20 21]`; the dropped ones were `[1 5 6 10 16 18 19]`.

### 3. Components, inputs and outputs

The v1 helpers do not call each other; every arrow into them starts at `run_all.m`. The v2 helpers are layered: `make_features` calls `ewma_features`, and `fit_ensemble` / `predict_ensemble` call the four model fitters (the GBT fitter in turn uses `bin_features` and `tree_predict`).

```mermaid
flowchart TB
  RA["run_all.m"]
  RA --> LC["load_cmapss(filePath)<br/>→ unit, cycle, settings, sensors"]
  RA --> FC["find_constant_sensors(sensors, tol=0.01)<br/>→ keep, 1 x 21 logical"]
  RA --> AR["add_rul(unit, cycle, extraRul)<br/>→ rul, n x 1"]
  RA --> BN["baseline_normalize(unit, cycle, X, nBase, scale)<br/>→ Xn, scale"]
  RA --> RF["rolling_features(unit, cycle, X, w)<br/>→ F, n x 3p"]
  RA --> RL["rolling_features_loop — same I/O, timing only"]
  RA --> MF["make_features(unit, cycle, Xn, alpha)<br/>→ F, n x (p+1): EWMA sensors + cycle"]
  MF --> EW["ewma_features(unit, X, alpha)<br/>→ E, n x p"]
  RA --> FE["fit_ensemble(X, y, unit, cfg)<br/>→ model with knn, gbt, mlp, krr"]
  FE --> GB["fit_gbt / predict_gbt<br/>(bin_features, tree_predict)"]
  FE --> ML["fit_mlp / predict_mlp"]
  FE --> KR["fit_rff / predict_rff"]
  RA --> PE["predict_ensemble(model, X, rulCap)<br/>→ n x 4: kNN, GBT, MLP, KRR"]
  RA --> BW["best_weights(P, y)<br/>→ w 4 x 1, CV RMSE"]
  RA --> FR["fit_ridge(X, y, lambda)<br/>→ model.mu, .sd, .b0, .b"]
  RA --> PR["predict_ridge(model, X)<br/>→ yhat"]
  RA --> KN["knn_predict(Xtrain, ytrain, Xquery, k)<br/>→ yhat"]
  RA --> DF["detect_fault_onset(unit, cycle, hi, nBase, nSigma, nConsec)<br/>→ onset, max(unit) x 1"]
  RA --> PS["prctile_simple(x, pct) — IQR of warning time"]
  RA --> CR["calc_rmse(yhat, y)"]
  RA --> NS["nasa_score(rulPred, rulTrue)"]
```

`add_rul` is used only on the training set. Test labels at the last cycle come from `RUL_FD001.txt`. The health-indicator fit uses `fit_ridge` and `predict_ridge` on the rolling means only, with `lambda = 1`. Fault onset is called as `detect_fault_onset(..., 30, 3, 5)` — that 30 is **not** the same as `N_BASE = 20` used in normalisation.

### 4. Sequence of one `run_all` run

```mermaid
sequenceDiagram
  participant U as User
  participant R as run_all.m
  participant S as src/ helpers
  participant D as data/
  participant O as results/

  U->>R: run_all
  R->>D: load train_FD001, test_FD001, RUL_FD001
  R->>S: load_cmapss (train, then test)
  R->>S: find_constant_sensors(sTr)
  R->>S: add_rul(uTr, cTr) and cap at 125
  R->>S: baseline_normalize on train (learns scale)
  R->>S: baseline_normalize on test (reuses scale)
  R->>S: rolling_features on train, best of 3 timings
  R->>S: rolling_features_loop on train, best of 3 timings
  R->>S: rolling_features on test
  R->>S: fit_ridge + predict_ridge for the health indicator
  R->>S: detect_fault_onset on train and test
  R->>S: prctile_simple for the training warning IQR
  loop 5 engine-grouped folds and each lambda / k
    R->>S: fit_ridge or knn_predict on held-out query rows
  end
  R->>S: make_features on train and test (EWMA + cycle)
  loop 5 engine-grouped folds
    R->>S: fit_ensemble on 4 folds, predict_ensemble on held-out queries
  end
  R->>S: best_weights on the out-of-fold predictions
  R->>S: refit ridge, kNN and fit_ensemble on all training rows
  R->>S: predict on the last cycle of each test engine
  R->>S: calc_rmse and nasa_score
  R->>O: metrics.txt, test_predictions.csv, four PNG plots
```

v1 ridge test predictions are clipped to `[0, 125]`; v1 kNN predictions are left unclipped; the “average” model is the mean of those two. All v2 predictions are clipped to `[0, 125]`.

### 5. Fault-onset alarm and grouped CV

**Fault-onset alarm** (`detect_fault_onset`, one engine at a time):

```mermaid
flowchart TD
  A["Take this engine's health-indicator series"] --> B["Baseline = mean and std of HI on cycles 1 to 30"]
  B --> C["Threshold = mean - 3 x std"]
  C --> D["Walk forward in cycle order"]
  D --> E{"HI below threshold?"}
  E -->|yes| F["streak = streak + 1"]
  E -->|no| G["streak = 0"]
  F --> H{"streak = 5?"}
  G --> D
  H -->|no| D
  H -->|yes| I["onset = cycle where this streak began<br/>stop for this engine"]
  D --> J{"end of series, never 5 in a row?"}
  J -->|yes| K["onset = NaN"]
```

The five-cycle streak is there so a single noisy dip does not raise an alarm. On the recorded run, onset was detected for 100/100 training engines (median 119 cycles of warning before failure; this figure is in-sample because the HI was fitted on those engines). On test engines, by the last recorded cycle an alarm had been raised for **25/25** engines with true RUL ≤ 30, and for **14/33** engines with true RUL > 100. The detector flags *departure from the healthy baseline*, which in this data starts well before failure — it is an early-degradation flag, not a “failure is imminent” alarm.

**v1 RUL training and engine-grouped cross-validation** (v2 uses the same folds with 16 query points per engine; see below):

```mermaid
flowchart TD
  A["yTr = min(true RUL, 125)<br/>XTr = 43 features including cycle"] --> B["fold = mod(unit - 1, 5) + 1<br/>each engine in exactly one fold"]
  B --> C["For fold f = 1..5"]
  C --> D["Train on all engines whose fold is not f"]
  D --> E["For each held-out engine of life L<br/>query rows at 30, 45, 60, 75, 90% of L"]
  E --> F["For each lambda: fit_ridge, add squared error"]
  E --> G["For each k: knn_predict, add squared error"]
  F --> C
  G --> C
  C --> H["Pick lambda and k with the lowest CV RMSE"]
  H --> I["Refit ridge on all training rows<br/>kNN uses all training rows at prediction time"]
  I --> J["Predict at the last cycle of each of the 100 test engines"]
  J --> K["RMSE and NASA score vs RUL_FD001"]
```

Queries at fractions of life mimic the official test engines, which are also truncated rather than run to failure. Splitting by *row* instead of by *engine* would leak: nearby cycles of the same engine are almost the same example.

### 6. The prefix-sum rolling-window trick

A naive loop rebuilds every window from scratch, which costs **O(n·w·p)** time (`rolling_features_loop.m`). The production version (`rolling_features.m`) builds cumulative sums once, then reads any window in **O(1)**.

```mermaid
flowchart LR
  X["Sensor series x_1 .. x_n<br/>already sorted by engine, cycle"] --> C["Prefix sums, with a leading 0<br/>C_x, C_x², C_t, C_t², C_t·x"]
  C --> W["For row i, window start =<br/>max(i-w+1, first row of this engine)"]
  W --> S["Window sum S = C(i+1) - C(start)"]
  S --> M["mean = S_x / n_w"]
  S --> D["std = sqrt(S_x²/n_w - mean²)"]
  S --> P["slope = (n_w S_tx - S_t S_x) / (n_w S_tt - S_t²)"]
```

If the denominator of the slope is zero (a one-point window, at the first cycle of an engine), the slope is set to 0. Windows never cross from one engine into another. Time is **O(n·p)**; extra memory is **O(n·p)** for the cumulative arrays.

On the run in `results/metrics.txt`, the loop took **17.944 s** and the vectorised version **0.0176 s** (**1,021×**), with a maximum absolute difference of **1.83e-6** (floating-point rounding). Earlier complete runs on the same machine were 1,023×, 1,052×, 1,108×, 1,173× and 1,189×. Timings vary by machine.

kNN prediction is **O(q·N·d)** for `q` queries, `N` training rows and `d` features; queries are processed in chunks of 200 so the distance matrix stays at most 200 × N.

### 7. Improved models (v2): features and ensemble

```mermaid
flowchart TD
  XN["XnTr / XnTe<br/>baseline-normalised sensors, n x 14"] --> EW["ewma_features, alpha = 0.15<br/>E_i = alpha x_i + (1 - alpha) E_i-1<br/>restarts at each engine's first row"]
  C["cycle number"] --> CAT
  EW --> CAT["make_features: [E, cycle]<br/>n x 15"]
  CAT --> KNN["kNN, k = 80"]
  CAT --> GBT["gradient-boosted trees<br/>300 trees, depth 4, lr 0.05"]
  CAT --> MLP["MLP 15-64-1, Adam<br/>average of 3 seeds"]
  CAT --> KRR["RBF kernel ridge<br/>1,500 random Fourier features"]
  KNN --> P["P: n x 4 predictions, clipped to 0..125"]
  GBT --> P
  MLP --> P
  KRR --> P
  P --> W["weights w from out-of-fold CV predictions<br/>w >= 0, sum = 1, grid step 0.05"]
  W --> OUT["ensemble RUL = P x w"]
```

**Why the new inputs help.** In v1 each model saw 43 columns: for each of 14 sensors a 15-cycle mean, standard deviation and slope, plus the cycle number. The standard deviation and slope of a short window are mostly noise on this data, and they swamp distance-based models such as kNN (kNN CV RMSE 16.6 with them, 12.8 without). An exponentially weighted moving average (EWMA) is a smooth, one-number-per-sensor summary of "where is this sensor now, with recent cycles counting most". With `alpha = 0.15` the weight on a cycle `j` steps back is `0.15 × 0.85^j`, so the effective memory is about 6–7 cycles. The cycle number, which v1 already had, matters a lot: removing it from the v2 inputs raises the GBT CV RMSE from 12.3 to 15.9 (feature screen below). It is a legitimate input, because a truncated test engine's current age is known.

**Why non-linear models.** Sensor drift is not linear in remaining life: it is nearly flat early on and accelerates near failure. Ridge regression cannot bend, and stays near 20 RMSE whatever the features. The three non-linear learners reach the same ballpark (CV 11.8–11.9) by different routes, and their errors are partly independent, so averaging them helps a little more (equal weights 11.59; CV-weighted 11.48).

**The four v2 models**

| Model | What it is | Key settings | Where |
|---|---|---|---|
| kNN | mean target of the 80 nearest training rows (standardised inputs) | k = 80 | `knn_predict.m` |
| Gradient-boosted trees (GBT) | 300 depth-4 trees, each fitted to the residuals of the sum so far | learning rate 0.05, 50% row subsample, 32 quantile bins | `fit_gbt.m`, `predict_gbt.m` |
| Neural network (MLP) | 15 inputs → 64 ReLU units → 1 output, trained with Adam; mean of 3 seeds | weight decay 1e-3, ≤ 60 epochs, early stopping on held-out engines | `fit_mlp.m`, `predict_mlp.m` |
| Kernel ridge (KRR) | ridge regression on 1,500 random Fourier features, which approximates an RBF-kernel ridge model | gamma 0.1, lambda 3 | `fit_rff.m`, `predict_rff.m` |

### 8. How the from-scratch gradient-boosted trees work

```mermaid
flowchart TD
  A["bin every feature into 32 quantile bins<br/>(once, before boosting)"] --> B["prediction = mean of y"]
  B --> C["for tree t = 1 .. 300"]
  C --> D["residual r = y - current prediction<br/>take a rotating 50% of the rows"]
  D --> E["grow a depth-4 tree level by level"]
  E --> F["for each node and feature:<br/>per-bin sums of r by accumarray<br/>cumulative sums give every split's left / right totals"]
  F --> G["best split = largest SL^2/nL + SR^2/nR - S^2/n<br/>(each side keeps at least 20 rows)"]
  G --> H["leaf value = mean residual in the leaf, times 0.05"]
  H --> I["add the tree's output to the prediction"]
  I --> C
```

For squared error, fitting residuals is gradient descent in function space. Binning makes a split search a handful of `accumarray` calls instead of sorting rows. Each tree is stored as three small arrays (split feature, split bin, leaf values), so prediction is a loop over trees, each a loop over four levels. There are no random numbers: the row subsample is a deterministic rotating pattern.

### 9. How the neural network is trained

```mermaid
flowchart LR
  X["15 standardised inputs"] --> H["hidden layer<br/>64 units, ReLU"]
  H --> O["output<br/>RUL / 100"]
  O --> L["loss: mean squared error<br/>+ weight decay"]
  L --> G["gradients by hand-written backprop"]
  G --> A["Adam update<br/>mini-batches of 256 rows"]
  A --> V{"error on held-out engines<br/>lower than best so far?"}
  V -->|yes| S["keep these weights"]
  V -->|no| N["keep training"]
  S --> N
  N --> X
```

Every sixth training engine is held out of the network's training and used only to decide which epoch's weights to keep (early stopping). That is grouped by engine for the same reason as the CV: adjacent cycles of one engine are near-duplicates. The three seeds change the initial weights and the mini-batch order; their predictions are averaged.

### 10. Model search: how v2 was chosen

```mermaid
flowchart TD
  S1["Stage 1: features<br/>13 input sets, screened with GBT, kNN, ridge"] --> S2["Stage 2: tune each model family<br/>ridge, kNN, GBT, KRR, MLP grids"]
  S2 --> S3["Stage 3: RUL cap<br/>110 to 140"]
  S3 --> S4["Stage 4: ensemble<br/>out-of-fold predictions, CV weights"]
  S4 --> R["constants copied into run_all.m"]
  R --> T["run_all.m: fit on all 100 training engines<br/>evaluate the test set once"]
  TR["training engines only<br/>5 folds grouped by engine<br/>16 query points per engine"] --> S1
  TR --> S2
  TR --> S3
  TR --> S4
```

## Model search: how v2 was chosen

Everything here is in `experiments/run_model_search.m`; the raw logs are in `results/model_search_log/`, and a write-up is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). **Test data is never used for any choice.** The metric is the pooled RMSE over 1,600 held-out query rows (100 engines × 16 points, from 20% to 95% of each engine's life, in 5 folds grouped by engine), measured against RUL capped at 125. The original v1 CV used 5 points per engine (500 queries); under that protocol ridge scored 19.97 and kNN 16.58, and under the denser protocol 19.66 and 16.47, so the two protocols agree.

**Stage 1 — which inputs?** (quick screen with fixed settings: GBT depth 3 × 150 trees, kNN k = 40, ridge λ = 100; CV RMSE)

| Input set | Columns | GBT | kNN | Ridge |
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

The rule was "lowest GBT CV among the EWMA + cycle rows". The gaps among the good rows (12.1–12.5) are small and partly noise; the clear findings are that std/slope features hurt kNN, that longer or multiple windows do not help, and that the cycle number is essential.

**Stage 2 — tuning each model** (CV RMSE with the chosen inputs)

| Model | Grid searched | Best | CV RMSE |
|---|---|---|---:|
| Ridge | λ ∈ {10, 100, 1000, 3000} | λ = 1000 | 19.63 |
| kNN | k ∈ {10, 20, 40, 80, 120} | k = 80 | 12.77 |
| GBT | (depth, trees, lr) ∈ {(3,300,.05), (4,300,.05), (3,400,.1), (5,200,.05), (2,300,.1)} | (4, 300, 0.05) | 11.89 |
| Kernel ridge | γ ∈ {0.03, 0.1, 0.3} × λ ∈ {0.3, 1, 3, 10}, 800 features | γ = 0.1, λ = 3 | 11.82 |
| MLP | hidden ∈ {32, 64, 128} × weight decay ∈ {1e-3, 3e-3}, 1 seed | 64, 1e-3 | 11.97 |

Ridge stays near 20 however it is tuned: it is limited by being linear, not by the regularisation.

**Stage 3 — RUL cap** (target `min(RUL, cap)`; CV error is always measured against RUL capped at 125, so this comparison is biased towards 125 and is only a rough sanity check):

| Cap | 110 | 115 | 120 | **125** | 130 | 140 |
|---|---:|---:|---:|---:|---:|---:|
| GBT | 13.44 | 12.48 | 11.94 | **11.89** | 12.24 | 13.72 |
| KRR | 13.41 | 12.41 | 11.89 | **11.82** | 12.15 | 13.54 |

125 (the standard value in the C-MAPSS literature) stays.

**Stage 4 — ensemble** (out-of-fold predictions of the four final models, kernel ridge now with 1,500 features):

| | kNN | GBT | MLP (3 seeds) | KRR | Equal-weight average | CV-weighted ensemble |
|---|---:|---:|---:|---:|---:|---:|
| CV RMSE | 12.77 | 11.87 | 11.88 | 11.78 | 11.59 | **11.48** |

The weight search (non-negative, sum to 1, grid step 0.05) gave kNN 0.00, GBT 0.40, MLP 0.25, KRR 0.35. The weights were fitted on the same out-of-fold predictions that give the 11.48, so that figure is slightly optimistic; the test set is the clean check.

## Method, in short

1. **Cleaning** — rows sorted by engine and cycle; sensors with training std ≤ 0.01 are dropped.
2. **Per-engine baseline normalisation** — each kept sensor minus that engine’s mean over its first 20 cycles, divided by a global scale learned on training data only.
3. **Features** — v1: trailing 15-cycle mean, standard deviation and least-squares slope (42 features) plus the cycle number. v2: exponentially smoothed sensors (EWMA, α = 0.15; 14 features) plus the cycle number.
4. **Health indicator** — ridge (λ = 1) maps rolling means to 1 on the first 30 cycles and 0 on the last 30 cycles before failure, then is applied to every cycle.
5. **Fault-onset alarm** — HI below (early-life mean − 3σ) for 5 consecutive cycles.
6. **RUL target** — piecewise linear, capped at 125 cycles.
7. **Models** — v1: closed-form ridge and kNN, plus their average. v2: kNN, gradient-boosted trees, a one-hidden-layer neural network and RBF kernel ridge (random Fourier features), combined by CV-chosen weights. All hyperparameters come from 5-fold **engine-grouped** CV on the training engines.
8. **Evaluation** — official test set, last cycle of each of the 100 test engines: RMSE and the NASA score

\[
s=\sum_{d<0}(e^{-d/13}-1)+\sum_{d\ge 0}(e^{d/10}-1),\quad d=\hat{y}-y.
\]

Late predictions (\(d>0\)) cost more than early ones.

## Results

Figures and numbers below are from `run_all.m` running in GNU Octave 9.4, as recorded in [`results/metrics.txt`](results/metrics.txt).

**Test set, 100 engines (official `RUL_FD001.txt`), each model trained on all 100 training engines and evaluated once at the last recorded cycle of every test engine:**

| Model | RMSE | RMSE (true RUL capped at 125) | NASA score |
|---|---:|---:|---:|
| Constant baseline (mean of the training target) | 43.07 | 41.94 | 33,629.2 |
| v1 ridge regression (λ = 3000) | 18.71 | 17.42 | 604.8 |
| v1 kNN regression (k = 80) | 17.01 | 15.85 | 446.5 |
| v1 ridge + kNN average | 17.26 | 15.99 | 457.5 |
| kNN on v2 features | 13.65 | 12.54 | 271.5 |
| Gradient-boosted trees | 13.36 | 12.24 | 241.9 |
| Neural network (MLP, 3 seeds) | 12.79 | 11.58 | 232.0 |
| Kernel ridge (RBF) | 13.44 | 12.23 | 266.0 |
| Equal-weight ensemble | 12.92 | 11.72 | 235.1 |
| **CV-weighted ensemble (final v2 model)** | **12.91** | **11.70** | **232.8** |

The final model is the ensemble because it had the best **cross-validation** score, not because of the test column. On the test set the MLP alone is marginally lower (12.79 vs 12.91); with only 100 test engines, differences of this size between the four non-linear models are within noise. The real gain is v1 → v2: RMSE 17.01 → 12.91 (−24%), NASA score 446.5 → 232.8 (−48%), with every v2 model clearly ahead of every v1 model.

**Cross-validation RMSE** (training engines only, capped target, 1,600 query rows): v1 ridge 19.66, v1 kNN 16.47; v2 kNN 12.77, GBT 11.87, MLP 11.88, KRR 11.78, equal-weight ensemble 11.59, CV-weighted ensemble 11.48. The CV and test numbers tell the same story, so the v2 gain is not an artefact of tuning on one split. Test RMSE is somewhat higher than CV RMSE (12.9 vs 11.5) partly because test RMSE is measured against the true, uncapped RUL (against RUL capped at 125 the ensemble scores 11.70).

**Limits of these numbers.** One dataset (FD001), one test set of 100 engines, one run: no confidence intervals were computed. The NASA score is dominated by a few large late predictions, so it is noisy. Octave and MATLAB draw different random numbers for the same seed, so the MLP and KRR results will differ slightly (not systematically) if you run the code in MATLAB.

**Health indicator and fault onset:**

- Training engines: onset detected in 100/100, median at 42% of life, giving a median of 119 cycles of warning before failure (IQR 92–142). This is in-sample, because the HI was fitted on these engines.
- Test engines (out of sample): by the last recorded cycle an alarm had been raised for 25/25 engines with true RUL ≤ 30, and for 14/33 engines with true RUL > 100. Treat this as an early-degradation flag, not as “failure is imminent.”

**Plots**

Raw sensor trends for three training engines (s2, s3, s4, s7, s11, s12). Several channels rise or fall only late in life, which is why the RUL cap and the early-life baseline matter:

![Sensor trends](results/sensor_trends.png)

Health indicator for training engines 1–10, aligned at failure. Black triangles mark the detected onset:

![Health indicator](results/health_indicator.png)

Official test set: predicted vs true RUL (final ensemble on the left; v1 ridge, v1 kNN and the ensemble on the right, engines sorted by true RUL):

![RUL predictions](results/rul_predictions.png)

Test RMSE of every model:

![Model comparison](results/model_comparison.png)

Per-engine predictions are in [`results/test_predictions.csv`](results/test_predictions.csv).

## How to run

MATLAB R2016b or newer (no toolboxes), or GNU Octave 6 or newer. Tested with GNU Octave 9.4.

```bash
./download_data.sh          # puts the three FD001 files in data/
```

```matlab
cd matlab-engine-health
run_all
```

From a shell with Octave: `octave --no-gui --eval run_all`. A full run takes about 2 minutes in GNU Octave 9.4 on an 8-core machine (about 18 s of that is the deliberately slow loop used for the timing check; the v2 cross-validation plus final fit took 46 s on a lightly loaded machine, and 95 s while other jobs were running). The run is repeatable in Octave: v1 uses no random numbers, and the MLP and kernel ridge use fixed seeds. MATLAB and Octave draw different random numbers for the same seed, so the MLP, kernel ridge, and therefore the ensemble, can differ slightly if you run the code in MATLAB; all numbers in this README are from Octave 9.4.

To repeat the model search (about 15 minutes in Octave; it only reads training data and rewrites `results/model_search_log/`):

```matlab
cd experiments
run_model_search          % or set the environment variable SEARCH_STAGE to features, models, cap or ensemble
```

The values it selects are written into the settings block at the top of `run_all.m`.

## Repository structure

```
matlab-engine-health/
├── run_all.m                  entry point
├── download_data.sh           fetches C-MAPSS FD001 into data/
├── LICENSE                    MIT, Harshal Palande, 2026
├── README.md
├── docs/
│   ├── ARCHITECTURE.md        function-level walkthrough
│   └── EXPERIMENTS.md         search log (shipped pipeline) and a parallel run
├── src/
│   ├── load_cmapss.m
│   ├── add_rul.m
│   ├── find_constant_sensors.m
│   ├── baseline_normalize.m
│   ├── rolling_features.m
│   ├── rolling_features_loop.m
│   ├── fit_ridge.m
│   ├── predict_ridge.m
│   ├── knn_predict.m
│   ├── ewma_features.m        v2: exponential smoothing per engine
│   ├── make_features.m        v2: [EWMA sensors, cycle]
│   ├── fit_gbt.m              v2: gradient-boosted trees
│   ├── predict_gbt.m
│   ├── bin_features.m
│   ├── tree_predict.m
│   ├── fit_mlp.m              v2: one-hidden-layer network, Adam
│   ├── predict_mlp.m
│   ├── fit_rff.m              v2: RBF kernel ridge via random features
│   ├── predict_rff.m
│   ├── fit_ensemble.m         v2: trains kNN, GBT, MLP, KRR together
│   ├── predict_ensemble.m
│   ├── best_weights.m         v2: CV ensemble weights
│   ├── detect_fault_onset.m
│   ├── nasa_score.m
│   ├── calc_rmse.m
│   └── prctile_simple.m
├── experiments/               model search (training data only)
│   ├── run_model_search.m     entry point; features, models, cap, ensemble stages
│   ├── setup_data.m, make_cv_queries.m, cv_rmse.m
│   └── log_line.m, read_best.m, load_best_cfg.m, delete_if_exists.m
├── data/                      raw files (git-ignored; re-download with the script)
└── results/                   metrics.txt, test_predictions.csv, plots, model_search_log/
```

## Limitations and future work

- **FD001 only.** One operating condition and one fault mode. FD002 and FD004 have six operating conditions and would need condition-wise normalisation; FD003 has a second fault mode.
- **No sequence model.** The v2 models see one smoothed snapshot per engine plus its age, not the raw sequence. An LSTM or 1-D CNN over the last 30–50 cycles is the natural next step; no comparison with published numbers is claimed here.
- **Small test set.** 100 test engines make differences of a few tenths of an RMSE point between the v2 models statistically meaningless; only the v1 → v2 gap is clearly real.
- **Cycle count as a feature.** It helps a lot (GBT CV 15.9 without it vs 12.3 with it). It is available for truncated engines in practice, but it assumes all engines are measured from the same start of life.
- **Search was modest.** Grids are small, models use one fixed 5-fold split, and the weights are fitted on the same out-of-fold predictions that report the ensemble CV score.
- **Hand-set alarm.** The 3σ threshold and the 5-cycle persistence rule were chosen, not cross-validated.
- **MATLAB itself not run here.** The code uses only base functions and is written to be compatible with MATLAB R2016b+, but all recorded numbers come from GNU Octave 9.4. Seeded random numbers differ between MATLAB and Octave.

## License

[MIT](LICENSE) © 2026 Harshal Palande.

## Acknowledgements

The C-MAPSS data set was published by the NASA Prognostics Center of Excellence. The problem definition, the piecewise-linear RUL cap, and the asymmetric scoring function follow Saxena et al. (2008) and the PHM08 / C-MAPSS benchmark literature. This repository is an independent implementation and is not affiliated with NASA.
