# Architecture and how the code works

This note walks through every file in this repository in the order `run_all.m` uses it. Function names, arguments and formulas are taken from the `.m` files themselves. A shorter version of the diagrams is in the [README](../README.md#architecture--how-it-works).

The pipeline was run end to end in **GNU Octave 9.4**. The MATLAB sources use only base functions so they should also run in MATLAB R2016b or newer; that environment has not been tested here.

## 1. High-level layout

```mermaid
flowchart TB
  subgraph root["matlab-engine-health/"]
    DL["download_data.sh<br/>fetches the three FD001 text files"]
    RA["run_all.m<br/>orchestrates the whole pipeline"]
    subgraph srcdir["src/"]
      HELPERS["14 helper functions<br/>load, clean, features, models, metrics"]
    end
    subgraph datadir["data/  (git-ignored)"]
      RAW["train_FD001.txt<br/>test_FD001.txt<br/>RUL_FD001.txt"]
    end
    subgraph resdir["results/"]
      OUT["metrics.txt<br/>test_predictions.csv<br/>sensor_trends.png<br/>health_indicator.png<br/>rul_predictions.png"]
    end
  end
  DL --> RAW
  RA --> HELPERS
  RAW --> RA
  RA --> OUT
```

`run_all.m` is the only entry point. It adds `src/` to the path, reads `data/`, and writes `results/`. Helpers never write files and never call `run_all`.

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
  YT --> MET["calc_rmse, nasa_score<br/>metrics.txt, plots, CSV"]
  PRED --> MET
```

Settings (3 columns) are loaded by `load_cmapss` and then ignored: FD001 has a single operating condition, so they do not vary in a useful way.

## 3. Module diagram and call graph

Only `run_all.m` calls the helpers. Helpers do not call each other.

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

## 4. Function-by-function walkthrough

Constants set at the top of `run_all.m`:

| Name | Value | Role |
|---|---|---|
| `RUL_CAP` | 125 | piecewise-linear training target, and clip applied to ridge test predictions |
| `N_BASE` | 20 | cycles used as each engine's healthy baseline in `baseline_normalize` |
| `WIN` | 15 | trailing window length for rolling features |
| `LAMBDAS` | `[0.1 1 10 100 1000 3000 10000 30000]` | ridge grid for CV |
| `KS` | `[10 20 40 80 120 160 240]` | kNN grid for CV |
| `N_FOLDS` | 5 | engine-grouped cross-validation |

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
- **Measured (results/metrics.txt).** Loop 19.012 s, vectorised 0.0186 s, **1,023×**, maximum absolute difference **1.83e-6**.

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

See the sequence diagram in the README. After evaluation, `run_all.m` writes `results/metrics.txt`, `results/test_predictions.csv`, and three PNG plots (`sensor_trends.png` of raw s2, s3, s4, s7, s11, s12 for training engines 1–3; `health_indicator.png` for training engines 1–10; `rul_predictions.png` of test predicted vs true RUL).
