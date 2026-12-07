# Architecture and how the code works

This note walks through every file in this repository in the order `run_all.m` uses it. Function names, arguments and formulas are taken from the `.m` files themselves. A shorter version of the diagrams is in the [README](../README.md#architecture--how-it-works).

The pipeline was run end to end in **GNU Octave 9.4**. The MATLAB sources use only base functions so they should also run in MATLAB R2016b or newer; that environment has not been tested here. Seeded random numbers (`rand` / `randn` vs `rng`) differ between MATLAB and Octave, so the MLP, the kernel-ridge random features, and the ensemble will not match these numbers exactly in MATLAB.

The repository holds two generations of the RUL model. **v1** (ridge and kNN on rolling-window features) is documented in sections 1–4. **v2** (smoothed-sensor features; gradient-boosted trees, a neural network, kernel ridge and a weighted ensemble) is documented in section 6, and its selection procedure (`experiments/run_model_search.m`) in section 7. [docs/EXPERIMENTS.md](EXPERIMENTS.md) restates the search-log numbers and notes a parallel experimental run that was not shipped.

## 1. High-level layout

```mermaid
flowchart TB
  subgraph root["matlab-engine-health/"]
    DL["download_data.sh<br/>fetches the three FD001 text files"]
    RA["run_all.m<br/>orchestrates the whole pipeline"]
    subgraph srcdir["src/"]
      HELPERS["26 helper functions<br/>load, clean, features, v1 and v2 models, metrics"]
    end
    subgraph expdir["experiments/"]
      EXP["run_model_search.m<br/>CV-only selection of v2 settings"]
    end
    subgraph datadir["data/  (git-ignored)"]
      RAW["train_FD001.txt<br/>test_FD001.txt<br/>RUL_FD001.txt"]
    end
    subgraph resdir["results/"]
      OUT["metrics.txt<br/>test_predictions.csv<br/>sensor_trends.png<br/>health_indicator.png<br/>rul_predictions.png<br/>model_comparison.png<br/>model_search_log/"]
    end
  end
  DL --> RAW
  RA --> HELPERS
  RAW --> RA
  RAW --> EXP
  EXP --> HELPERS
  RA --> OUT
  EXP --> OUT
```

`run_all.m` is the entry point for the full pipeline. It adds `src/` to the path, reads `data/`, and writes `results/`. `experiments/run_model_search.m` is a second entry point that only reads training data and writes `results/model_search_log/`. Helpers never write files and never call `run_all`.

## 2. Data flow and shapes

All counts below are for FD001, as printed by a full run of `run_all.m`.

```mermaid
flowchart TD
  A["train_FD001.txt<br/>20,631 rows x 26 columns"] --> L1["load_cmapss"]
  B["test_FD001.txt<br/>13,096 rows x 26 columns"] --> L2["load_cmapss"]
  C["RUL_FD001.txt<br/>100 x 1 official RUL"] --> YT["rulTestTrue  100 x 1"]

  L1 --> T1["uTr, cTr  20,631 x 1<br/>sTr  20,631 x 21"]
  L2 --> T2["uTe, cTe  13,096 x 1<br/>sTe  13,096 x 21"]

  T1 --> K["find_constant_sensors(sTr)<br/>keep 14 sensors<br/>drop s1,s5,s6,s10,s16,s18,s19"]
  K --> S1["sTr(:,keep)  20,631 x 14"]
  K --> S2["sTe(:,keep)  13,096 x 14"]

  T1 --> RUL["add_rul(uTr, cTr)<br/>rulTr, then yTr = min(rulTr, 125)<br/>20,631 x 1"]

  S1 --> N1["baseline_normalize<br/>nBase = 20, learns scale<br/>XnTr  20,631 x 14"]
  S2 --> N2["baseline_normalize<br/>reuses training scale<br/>XnTe  13,096 x 14"]
  N1 --> N2

  N1 --> F1["rolling_features  w = 15<br/>FTr  20,631 x 42<br/>mean, std, slope of 14 sensors"]
  N2 --> F2["rolling_features  w = 15<br/>FTe  13,096 x 42"]

  F1 --> X1["XTr = [FTr, cTr]  20,631 x 43"]
  F2 --> X2["XTe = [FTe, cTe]  13,096 x 43"]

  F1 --> HI["fit_ridge on rolling means<br/>of early/late cycles, lambda = 1<br/>hiTr 20,631 x 1, hiTe 13,096 x 1"]
  HI --> ON["detect_fault_onset<br/>nBase=30, 3-sigma, 5 cycles<br/>onset vector, one entry per engine"]

  X1 --> CV["5-fold engine-grouped CV<br/>picks lambda = 3000, k = 80"]
  X1 --> FIT["fit final ridge and kNN on all training rows"]
  X2 --> LAST["last cycle of each test engine<br/>Xq  100 x 43"]
  FIT --> LAST
  LAST --> PRED["predRidge, predKnn, predAvg  100 x 1"]

  N1 --> V2F["make_features, alpha = 0.15<br/>F2Tr  20,631 x 15"]
  N2 --> V2T["make_features<br/>F2Te  13,096 x 15"]
  V2F --> V2CV["out-of-fold CV predictions<br/>1,600 queries x 4 models, then best_weights"]
  V2F --> V2FIT["fit_ensemble on all training rows"]
  V2T --> V2LAST["last cycle of each test engine<br/>100 x 15"]
  V2FIT --> V2PRED["predict_ensemble  100 x 4<br/>times weights = predEns  100 x 1"]
  V2CV --> V2PRED
  V2LAST --> V2PRED
  V2PRED --> MET
  YT --> MET["calc_rmse, nasa_score<br/>metrics.txt, plots, CSV"]
  PRED --> MET
```

Settings (3 columns) are loaded by `load_cmapss` and then ignored: FD001 has a single operating condition, so they do not vary in a useful way.

## 3. Module diagram and call graph

`run_all.m` calls the v1 helpers directly, and they do not call each other. The v2 helpers call one another as described at the end of this section.

```mermaid
flowchart TB
  RA["run_all.m"]

  RA --> LC["load_cmapss(filePath)<br/>out: unit, cycle, settings, sensors"]
  RA --> FC["find_constant_sensors(sensors, tol=0.01)<br/>out: keep  1 x 21 logical"]
  RA --> AR["add_rul(unit, cycle, extraRul)<br/>out: rul  n x 1"]
  RA --> BN["baseline_normalize(unit, cycle, X, nBase, scale)<br/>out: Xn, scale"]
  RA --> RF["rolling_features(unit, cycle, X, w)<br/>out: F  n x 3p"]
  RA --> RL["rolling_features_loop(...)<br/>same output, used only for timing"]
  RA --> FR["fit_ridge(X, y, lambda)<br/>out: model with mu, sd, b0, b"]
  RA --> PR["predict_ridge(model, X)<br/>out: yhat"]
  RA --> KN["knn_predict(Xtrain, ytrain, Xquery, k)<br/>out: yhat"]
  RA --> DF["detect_fault_onset(unit, cycle, hi, nBase, nSigma, nConsec)<br/>out: onset  max(unit) x 1"]
  RA --> PS["prctile_simple(x, pct)<br/>out: percentile"]
  RA --> CR["calc_rmse(yhat, y)<br/>out: scalar"]
  RA --> NS["nasa_score(rulPred, rulTrue)<br/>out: scalar"]
```

The v2 helpers are layered (see section 6): `make_features` → `ewma_features`; `fit_ensemble` → `fit_gbt` (→ `bin_features`, `tree_predict`), `fit_mlp`, `fit_rff`; `predict_ensemble` → `knn_predict`, `predict_gbt`, `predict_mlp`, `predict_rff`.

## 4. Function-by-function walkthrough

Constants set at the top of `run_all.m`:

| Name | Value | Role |
|---|---|---|
| `RUL_CAP` | 125 | piecewise-linear training target; also the clip applied to v1 ridge and all v2 test predictions |
| `N_BASE` | 20 | cycles used as each engine's healthy baseline in `baseline_normalize` |
| `WIN` | 15 | trailing window length for rolling features |
| `LAMBDAS` | `[0.1 1 10 100 1000 3000 10000 30000]` | ridge grid for CV |
| `KS` | `[10 20 40 80 120 160 240]` | kNN grid for CV |
| `N_FOLDS` | 5 | engine-grouped cross-validation |
| `ALPHA` | 0.15 | EWMA smoothing factor for the v2 features |
| `cfg` | struct | v2 model settings: kNN `k`, GBT depth/trees/learning rate, MLP hidden units/weight decay/epochs/seeds, kernel-ridge gamma/lambda/feature count. Chosen by `experiments/run_model_search.m` |

Note that fault-onset detection uses a **different** early-life window: `detect_fault_onset(..., 30, 3, 5)` takes the first 30 cycles of the health indicator, not `N_BASE = 20`.

### `load_cmapss(filePath)`

- **Purpose.** Read one C-MAPSS text file and split it into columns.
- **Input.** Path to `train_FD00x.txt` or `test_FD00x.txt`. Errors if the file is missing (tells you to run `download_data.sh`).
- **Output.** `unit`, `cycle` (each `n x 1`), `settings` (`n x 3`, columns 3–5), `sensors` (`n x 21`, columns 6–26, which are s1–s21).
- **Key step.** `sortrows(raw, [1 2])` so each engine is a contiguous, time-ordered block. Later window code depends on that.

### `find_constant_sensors(sensors, tol)`

- **Purpose.** Drop sensors that do not vary.
- **Input.** Training sensor matrix (`n x 21`). Default `tol = 0.01`.
- **Output.** Logical row `keep` (`1 x 21`). A sensor is kept if `std(sensors(:,j)) > tol`.
- **On FD001.** 14 sensors kept: `[2 3 4 7 8 9 11 12 13 14 15 17 20 21]`. Seven dropped: `[1 5 6 10 16 18 19]` (flat, or only flipping between two rounding levels).

### `add_rul(unit, cycle, extraRul)`

- **Purpose.** Remaining useful life at every row.
- **Formula.** `lastCycle = max cycle of that engine`, then `rul = lastCycle(unit) - cycle + extraRul(unit)`.
- **Training.** `extraRul` is omitted, so it is zero: engines run to failure and RUL is 0 at the last cycle.
- **Test.** `run_all.m` does **not** call `add_rul` on the test set. Official labels at the last test cycle come from `RUL_FD001.txt`.

`run_all.m` then builds the training target `yTr = min(rulTr, RUL_CAP)` with `RUL_CAP = 125`. Early in life the sensors barely move, so asking the model for an exact RUL there is guesswork; the cap makes the target flat until degradation is visible.

### `baseline_normalize(unit, cycle, X, nBase, scale)`

- **Purpose.** Turn each sensor into “drift from this engine’s own healthy start”, then scale the channels so they are comparable.
- **Inputs.** `X` is already restricted to the kept sensors. `nBase = 20`. On training, `scale` is omitted and learned. On test, the training `scale` is passed in so there is no test-set leakage.
- **Outputs.** `Xn` (same size as `X`) and `scale` (`1 x p`).
- **Formula.** For each engine \(u\) and sensor \(j\),

\[
\text{base}_{u,j} = \text{mean of } X_{i,j} \text{ over cycles } 1\ldots 20 \text{ of engine } u
\]

\[
D_{i,j} = X_{i,j} - \text{base}_{u(i),j}, \qquad Xn_{i,j} = D_{i,j} / \text{scale}_j
\]

`scale` is the training-set standard deviation of \(D\), with a floor of `eps`. Only early cycles go into the baseline, so the same method is valid on truncated test engines.

### `rolling_features(unit, cycle, X, w)` and `rolling_features_loop(...)`

- **Purpose.** For every row and every sensor, compute the trailing-window **mean**, **population standard deviation** and **least-squares slope** against cycle number, using only past data of that engine (window length `w = 15`, or fewer points at the start of an engine).
- **Output.** `F = [mu, sd, slope]`, size `n x 3p` (42 columns when `p = 14`).
- **Vectorised method.** Prefix (cumulative) sums. After padding a leading zero row so that `C(k+1)` is the sum of the first `k` rows:

\[
S_x = C_x(i+1) - C_x(\text{winStart}), \quad \mu = S_x / n_w
\]

\[
\text{sd} = \sqrt{\max(S_{xx}/n_w - \mu^2,\; 0)}
\]

\[
\text{slope} = (n_w S_{tx} - S_t S_x) / (n_w S_{tt} - S_t^2)
\]

When the denominator is 0 (a one-point window), the slope is set to 0. Windows never cross engine boundaries: `winStart = max(i-w+1, first row of this engine)`.
- **Complexity.** Vectorised: **O(n·p)** time and **O(n·p)** extra memory. The naive loop version is **O(n·w·p)** and is used only to check correctness and to time the speed-up.
- **Measured (results/metrics.txt).** Loop 17.944 s, vectorised 0.0176 s, **1,021×**, maximum absolute difference **1.83e-6**.

After this, `run_all.m` sets `XTr = [FTr, cTr]` and `XTe = [FTe, cTe]` (43 columns).

### Health indicator (built in `run_all.m` with `fit_ridge` / `predict_ridge`)

- Takes only the rolling **means** (`FTr(:, 1:p)`).
- Training rows: first 30 cycles of an engine (`cTr <= 30`) labelled `1` (healthy), and rows with `rulTr < 30` labelled `0` (near failure).
- Fits `fit_ridge(..., lambda = 1)` and predicts an HI for every train and test cycle.
- HI near 1 means “looks like early life”; HI falling toward 0 (or below) means “looks like end of life”.

### `detect_fault_onset(unit, cycle, hi, nBase, nSigma, nConsec)`

- **Purpose.** First cycle at which the health indicator leaves its early-life band and stays there.
- **Called as** `detect_fault_onset(..., 30, 3, 5)`.
- **Per engine:** baseline mean and std of HI on cycles `<= 30`. Threshold is `mean - 3*std`. A cycle is “below” if `HI < threshold`. An alarm fires when that is true for **5 consecutive** cycles; `onset(u)` is the cycle where that streak began. If it never happens, `onset(u)` is `NaN`.
- **Why the streak.** A single noisy cycle should not raise an alarm.

### `fit_ridge(X, y, lambda)` and `predict_ridge(model, X)`

- **Purpose.** Closed-form ridge regression, no toolboxes.
- **Fit.** Standardise columns of `X` to `Z = (X - mu) ./ sd`. Then

\[
b_0 = \overline{y}, \qquad b = (Z^\top Z + \lambda I)^{-1} Z^\top (y - b_0)
\]

Stored in `model.mu`, `model.sd`, `model.b0`, `model.b`.
- **Predict.** `yhat = b0 + Z * b` with the same `mu` and `sd`.

### `knn_predict(Xtrain, ytrain, Xquery, k)`

- **Purpose.** k-nearest-neighbour regression.
- **Distance.** Euclidean, after standardising with the **training** mean and std. Implemented as \(\|q\|^2 + \|t\|^2 - 2 q\cdot t\).
- **Prediction.** Mean of the `k` nearest training targets.
- **Memory.** Queries are processed in chunks of 200, so the distance matrix is at most `200 x nTrain`.

### Cross-validation (in `run_all.m`)

Folds are `fold = mod(unit - 1, 5) + 1`, so a given engine is never in both sides of a fold. For each held-out engine of life `L`, query rows are taken at `round([0.3 0.45 0.6 0.75 0.9] * L)`, which mimics the truncated official test engines. The score is RMSE on the **capped** target `yTr`. The run recorded in `results/metrics.txt` selected **lambda = 3000** (CV RMSE 19.97) and **k = 80** (CV RMSE 16.58).

The final ridge model is then refit on all training rows. Test predictions are made at the **last recorded cycle** of each of the 100 test engines (`Xq` is `100 x 43`). Ridge predictions are clipped to `[0, 125]`; kNN predictions are left unclipped; the average is the mean of those two.

### `calc_rmse(yhat, y)`

\[
\mathrm{RMSE} = \sqrt{\mathrm{mean}(( \hat y - y )^2)}
\]

### `nasa_score(rulPred, rulTrue)`

Asymmetric PHM08 / C-MAPSS score, lower is better. With \(d = \hat y - y\):

\[
s = \sum_{d<0}\big(e^{-d/13}-1\big) + \sum_{d\ge 0}\big(e^{d/10}-1\big)
\]

Late predictions (\(d > 0\)) are penalised more, because calling failure too late is the dangerous error.

### `prctile_simple(x, pct)`

Linear interpolation on the sorted sample, so the Statistics Toolbox is not required. Used only to print the IQR of training warning time.

## 5. Sequence of one `run_all` execution

See the sequence diagram in the README. After evaluation, `run_all.m` writes `results/metrics.txt`, `results/test_predictions.csv`, and four PNG plots (`sensor_trends.png` of raw s2, s3, s4, s7, s11, s12 for training engines 1–3; `health_indicator.png` for training engines 1–10; `rul_predictions.png` of test predicted vs true RUL for the final ensemble; `model_comparison.png`, a bar chart of test RMSE by model). The steps are: load and clean, normalise, v1 features, health indicator and alarm, v1 CV (ridge, kNN), v2 CV and ensemble weights, final fits, test evaluation, files.

## 6. The v2 models in detail

### Why v2 exists

The v1 models used 43 inputs (14 sensors × mean, standard deviation, slope over 15 cycles, plus cycle number). Testing on training engines only showed that (a) the short-window standard deviation and slope columns are mostly noise and ruin distance-based models, (b) ridge regression cannot follow the non-linear degradation curve, and (c) the cycle number is a very strong input. v2 therefore uses 15 inputs and non-linear models. The evidence is in section 7.

### `ewma_features(unit, X, alpha)` and `make_features(unit, cycle, Xn, alpha)`

- **Purpose.** `make_features` returns `[EWMA of every normalised sensor, cycle]`, size `n x (p + 1)` = `n x 15`.
- **EWMA formula.** Within each engine, \(E_1 = x_1\) and \(E_i = \alpha x_i + (1-\alpha) E_{i-1}\). With `alpha = 0.15` the weight of the observation `j` cycles back is \(0.15 \cdot 0.85^j\), i.e. an effective memory of about 6–7 cycles.
- **Implementation.** MATLAB's `filter` with an initial state of \((1-\alpha) x_1\) so the series starts at \(x_1\); one call per engine (100 calls, each on a `len x 14` block).
- **Causal.** Only past cycles of the same engine are used, so a truncated test engine is treated exactly like a training engine at the same age.

### `fit_gbt(X, y, nTrees, depth, lr, subsample, minLeaf)` / `predict_gbt(model, X)`

- **Idea.** Boosting: start from the mean of `y`; at each of `nTrees` rounds, fit a small tree to the current residuals \(r = y - \hat y\) and add `lr` times its output. For squared error, residuals are the negative gradient, so each round is a gradient-descent step in function space.
- **Binning.** Each feature is cut once into 32 quantile bins (`bin_features`; edges from the training data). A split is then "bin ≤ b".
- **Split search** (`grow_tree`, level by level). For each node and feature, `accumarray` sums the residuals and counts the rows per bin; `cumsum` gives left-side totals \(S_L, n_L\) for every threshold; the right side is the node total minus the left. The gain is \(S_L^2/n_L + S_R^2/n_R - S^2/n\) (reduction in squared error). The best (feature, bin) per node wins; splits that leave fewer than `minLeaf` = 20 rows on a side are not allowed. A node with no valid split passes every row left (so the tree stays a complete binary tree of fixed depth).
- **Leaves.** Mean residual of the rows that end up in the leaf, times `lr`.
- **Storage.** Per tree: `feat` and `thr` for the `2^depth - 1` internal nodes, `leaf` for the `2^depth` leaves. `tree_predict` walks all rows down one tree in `depth` vectorised steps.
- **Subsampling.** Each tree sees 50% of the rows, picked by a rotating stride pattern (no random numbers).
- **Final settings.** 300 trees, depth 4, `lr` 0.05.

### `fit_mlp(X, y, valRows, nHidden, maxEpochs, lr, wd, seed)` / `predict_mlp(model, X)`

- **Network.** `yhat = relu(Z W1 + b1) W2 + b2` with `Z` the standardised inputs, 64 hidden units, scalar output; the target is `y / 100`.
- **Loss and gradients.** Mean squared error plus `wd` times the squared weights. Backpropagation is written out: `e = yhat - t`; `dW2 = H' e`, `dH = (e W2') .* (H > 0)`, `dW1 = Z' dH` (all scaled by 2/batch).
- **Optimiser.** Adam (β1 = 0.9, β2 = 0.999, learning rate 0.003) on mini-batches of 256 rows, at most 60 epochs.
- **Early stopping.** `valRows` marks the rows of a few held-out engines (`mod(unit, 6) == 0` in `fit_ensemble`). After each epoch the error on those rows is measured, and the best weights are kept. Because the hold-out is by engine, the stopping point is not tuned on rows of engines the network trained on.
- **Seeds.** `fit_ensemble` trains 3 networks with seeds 1, 2, 3 and `predict_ensemble` averages them. The seeds use `rand('state')`/`randn('state')` in Octave and `rng` in MATLAB.

### `fit_rff(X, y, nFeat, gamma, lambda, seed)` / `predict_rff(model, X)`

- **Idea.** Kernel ridge regression with the RBF kernel \(k(a,b) = e^{-\gamma\|a-b\|^2}\) needs an `n x n` matrix (20,631² doubles ≈ 3.4 GB). Random Fourier features (Rahimi & Recht) give an explicit map \(\phi(x) = \sqrt{2/D}\cos(xW + c)\) with \(W \sim \mathcal N(0, 2\gamma)\), \(c \sim U(0, 2\pi)\) such that \(\phi(a)\cdot\phi(b) \approx k(a,b)\).
- **Fit.** Standardise `X`, map to `D = 1500` features, then solve ridge in closed form: \(b = (\Phi^\top\Phi + \lambda I)^{-1}\Phi^\top (y - \bar y)\). That is a 1500 × 1500 solve.
- **Settings.** `gamma = 0.1`, `lambda = 3`.

### `fit_ensemble(X, y, unit, cfg)`, `predict_ensemble(model, X, rulCap)`, `best_weights(P, y)`

- `fit_ensemble` returns a struct `model` with `knn` (training data and k), `gbt`, `mlp` (cell of 3 networks) and `krr`.
- `predict_ensemble` returns an `n x 4` matrix `P = [kNN, GBT, MLP, KRR]`, each column clipped to `[0, rulCap]`.
- `best_weights` searches non-negative weights that sum to 1, in steps of 0.05, minimising the RMSE of `P w` against the target. It is applied to **out-of-fold** predictions, i.e. each query row was predicted by models that had not seen its engine.
- **Result on this data.** kNN 0.00, GBT 0.40, MLP 0.25, KRR 0.35. kNN gets zero weight because it is the weakest of the four and highly correlated with the others.

### v2 evaluation flow inside `run_all.m`

1. `make_features` on train and test.
2. For each of 5 engine-grouped folds: `fit_ensemble` on the 4 training folds, `predict_ensemble` at the 16 query points per held-out engine → out-of-fold matrix `oof` (1,600 × 4).
3. CV RMSE per model, equal-weight average, and `best_weights` on `oof`. The v1 ridge and kNN are scored on the same 1,600 rows for a like-for-like comparison.
4. `fit_ensemble` on **all** 100 training engines, `predict_ensemble` at the last cycle of each test engine, final prediction `P * w`.
5. RMSE and NASA score against `RUL_FD001.txt` for every model, once.

## 7. Model search (`experiments/run_model_search.m`)

The script chooses every v2 setting without looking at the test set. It reads only training data, uses the same engine-grouped folds as `run_all.m` (`fold = mod(unit - 1, 5) + 1`), and scores each candidate by pooled RMSE on the 1,600 query rows (100 engines × 16 points between 20% and 95% of life) against RUL capped at 125.

| Stage | Question | What is compared | Outcome |
|---|---|---|---|
| `features` | which inputs? | 13 input sets (rolling windows 5/15/30 with and without std and slope, EWMA with α = 0.05–0.20, EWMA with extras, with and without the cycle count), screened with GBT, kNN and ridge | EWMA α = 0.15 + cycle (15 inputs) |
| `models` | which settings per model? | ridge λ; kNN k; GBT depth/trees/rate; kernel-ridge γ and λ; MLP hidden units and weight decay | see the README tables |
| `cap` | which RUL cap? | 110, 115, 120, 125, 130, 140 | 125 (the comparison is biased towards 125 because errors are measured against RUL capped at 125) |
| `ensemble` | how to combine? | out-of-fold predictions of the four models | weights 0 / 0.40 / 0.25 / 0.35, CV 11.48 |

Helper files in `experiments/`: `setup_data.m` (a script that loads and normalises data and builds the folds), `make_cv_queries.m` (query rows), `cv_rmse.m` (generic engine-grouped CV for any `fitpred(Xtrain, ytrain, unitTrain, Xquery)` function), `log_line.m`, `read_best.m`, `load_best_cfg.m`, `delete_if_exists.m`. Set the environment variable `SEARCH_STAGE` to `features`, `models`, `cap` or `ensemble` to run one stage (later stages read the earlier stages' choices from `results/model_search_log/best_*.txt`); `SEARCH_MODEL` limits the `models` stage to one family. Logs are written to `results/model_search_log/`.

**Honest caveats.** The stage-1 screen uses fixed settings for the three screening models, so the ranking of near-equal input sets (within about 0.3 RMSE) is partly noise. The ensemble weights are fitted on the same out-of-fold predictions that give the ensemble CV figure, which makes that one figure mildly optimistic; the single official test evaluation is the clean number.
