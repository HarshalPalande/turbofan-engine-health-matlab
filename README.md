# Turbofan Engine Health Monitoring & RUL Prediction

A MATLAB pipeline for **condition monitoring** and **remaining-useful-life (RUL) prediction** on the NASA C-MAPSS FD001 turbofan data. It builds a health indicator, raises a fault-onset alarm when an engine leaves its healthy baseline, and predicts how many operating cycles are left. All models (ridge regression and k-nearest neighbours) are written from scratch with **base MATLAB functions only**, so the same code runs in GNU Octave.

This repository was developed and **tested with GNU Octave 9.4**. The sources are written for MATLAB R2016b or newer as well; that environment has not been run here.

A function-by-function walkthrough (signatures, formulas, and data shapes) is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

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
    RA["run_all.m  —  only entry point"]
    SRC["src/  —  14 helpers, no file I/O"]
    DATA["data/  —  raw FD001, git-ignored"]
    RES["results/  —  metrics, CSV, plots"]
  end
  DL -->|"train, test, RUL text files"| DATA
  DATA --> RA
  RA --> SRC
  RA --> RES
```

`run_all.m` adds `src/` to the path, reads `data/`, calls the helpers, and writes `results/`. Helpers never call `run_all` and never write files. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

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
  FEAT --> XMAT["X = [F, cycle]<br/>20,631 x 43 and 13,096 x 43"]
  FEAT --> HI["health indicator<br/>ridge on rolling means"]
  HI --> ALARM["detect_fault_onset<br/>30-cycle HI baseline, 3-sigma, 5 in a row"]
  XMAT --> CV["5-fold CV by engine<br/>lambda = 3000, k = 80"]
  XMAT --> Q["last cycle of each test engine<br/>Xq 100 x 43"]
  CV --> Q
  LAB --> Q
  Q --> OUT["RMSE, NASA score, plots, CSV"]
  ALARM --> OUT
```

On this run the kept sensors were `[2 3 4 7 8 9 11 12 13 14 15 17 20 21]`; the dropped ones were `[1 5 6 10 16 18 19]`.

### 3. Components, inputs and outputs

Helpers do not call each other. Every arrow starts at `run_all.m`.

```mermaid
flowchart TB
  RA["run_all.m"]
  RA --> LC["load_cmapss(filePath)<br/>→ unit, cycle, settings, sensors"]
  RA --> FC["find_constant_sensors(sensors, tol=0.01)<br/>→ keep, 1 x 21 logical"]
  RA --> AR["add_rul(unit, cycle, extraRul)<br/>→ rul, n x 1"]
  RA --> BN["baseline_normalize(unit, cycle, X, nBase, scale)<br/>→ Xn, scale"]
  RA --> RF["rolling_features(unit, cycle, X, w)<br/>→ F, n x 3p"]
  RA --> RL["rolling_features_loop — same I/O, timing only"]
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
  R->>S: refit ridge on all training rows, kNN on all training rows
  R->>S: predict on the last cycle of each test engine
  R->>S: calc_rmse and nasa_score
  R->>O: metrics.txt, test_predictions.csv, three PNG plots
```

Ridge test predictions are clipped to `[0, 125]`. kNN predictions are left unclipped. The “average” model is the mean of those two.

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

**RUL training and engine-grouped cross-validation:**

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

On the run in `results/metrics.txt`, the loop took **19.012 s** and the vectorised version **0.0186 s** (**1,023×**), with a maximum absolute difference of **1.83e-6** (floating-point rounding). Earlier complete runs on the same machine were 1,173× and 1,189×. Timings vary by machine.

kNN prediction is **O(q·N·d)** for `q` queries, `N` training rows and `d` features; queries are processed in chunks of 200 so the distance matrix stays at most 200 × N.

## Method, in short

1. **Cleaning** — rows sorted by engine and cycle; sensors with training std ≤ 0.01 are dropped.
2. **Per-engine baseline normalisation** — each kept sensor minus that engine’s mean over its first 20 cycles, divided by a global scale learned on training data only.
3. **Rolling time-series features** — trailing 15-cycle mean, standard deviation and least-squares slope (42 features) plus the cycle number.
4. **Health indicator** — ridge (λ = 1) maps rolling means to 1 on the first 30 cycles and 0 on the last 30 cycles before failure, then is applied to every cycle.
5. **Fault-onset alarm** — HI below (early-life mean − 3σ) for 5 consecutive cycles.
6. **RUL target** — piecewise linear, capped at 125 cycles.
7. **Models** — closed-form ridge and kNN, plus their average; hyperparameters from 5-fold **engine-grouped** CV.
8. **Evaluation** — official test set, last cycle of each of the 100 test engines: RMSE and the NASA score

\[
s=\sum_{d<0}(e^{-d/13}-1)+\sum_{d\ge 0}(e^{d/10}-1),\quad d=\hat{y}-y.
\]

Late predictions (\(d>0\)) cost more than early ones.

## Results

Figures and numbers below are from `run_all.m` running in GNU Octave 9.4, as recorded in [`results/metrics.txt`](results/metrics.txt).

**Test set, 100 engines (official `RUL_FD001.txt`):**

| Model | RMSE | RMSE (true RUL capped at 125) | NASA score |
|---|---:|---:|---:|
| Constant baseline (mean of the training target) | 43.07 | 41.94 | 33,629.2 |
| Ridge regression (λ = 3000) | 18.71 | 17.42 | 604.8 |
| **kNN regression (k = 80)** | **17.01** | **15.85** | **446.5** |
| Ridge + kNN average | 17.26 | 15.99 | 457.5 |

Cross-validation RMSE on the capped target: ridge 19.97, kNN 16.58.

**Health indicator and fault onset:**

- Training engines: onset detected in 100/100, median at 42% of life, giving a median of 119 cycles of warning before failure (IQR 92–142). This is in-sample, because the HI was fitted on these engines.
- Test engines (out of sample): by the last recorded cycle an alarm had been raised for 25/25 engines with true RUL ≤ 30, and for 14/33 engines with true RUL > 100. Treat this as an early-degradation flag, not as “failure is imminent.”

**Plots**

Raw sensor trends for three training engines (s2, s3, s4, s7, s11, s12). Several channels rise or fall only late in life, which is why the RUL cap and the early-life baseline matter:

![Sensor trends](results/sensor_trends.png)

Health indicator for training engines 1–10, aligned at failure. Black triangles mark the detected onset:

![Health indicator](results/health_indicator.png)

Official test set: predicted vs true RUL (average model on the left; ridge and kNN on the right, engines sorted by true RUL):

![RUL predictions](results/rul_predictions.png)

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

From a shell with Octave: `octave --no-gui --eval run_all`. A full run takes about a minute, mostly the deliberately slow loop used for the timing check. The run is deterministic: no random numbers are used.

## Repository structure

```
matlab-engine-health/
├── run_all.m                  entry point
├── download_data.sh           fetches C-MAPSS FD001 into data/
├── LICENSE                    MIT, Harshal Palande, 2026
├── README.md
├── docs/
│   └── ARCHITECTURE.md        function-level walkthrough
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
│   ├── detect_fault_onset.m
│   ├── nasa_score.m
│   ├── calc_rmse.m
│   └── prctile_simple.m
├── data/                      raw files (git-ignored; re-download with the script)
└── results/                   metrics.txt, test_predictions.csv, plots
```

## Limitations and future work

- **FD001 only.** One operating condition and one fault mode. FD002 and FD004 have six operating conditions and would need condition-wise normalisation; FD003 has a second fault mode.
- **Simple models on purpose.** Published deep-learning models on FD001 (LSTM, CNN, and hybrids) report lower RMSE. A natural next step is to keep this feature pipeline as the baseline and add a sequence model.
- **Hand-set alarm.** The 3σ threshold and the 5-cycle persistence rule were chosen, not cross-validated.
- **MATLAB itself not run here.** The code uses only base functions and is written to be compatible with MATLAB R2016b+, but all recorded numbers come from GNU Octave 9.4.

## License

[MIT](LICENSE) © 2026 Harshal Palande.

## Acknowledgements

The C-MAPSS data set was published by the NASA Prognostics Center of Excellence. The problem definition, the piecewise-linear RUL cap, and the asymmetric scoring function follow Saxena et al. (2008) and the PHM08 / C-MAPSS benchmark literature. This repository is an independent implementation and is not affiliated with NASA.
