%RUN_ALL Turbofan engine health monitoring and RUL prediction on NASA C-MAPSS FD001.
%   Runs the whole pipeline end to end:
%     1. load and clean data, drop constant sensors
%     2. per-engine baseline normalisation
%     3. vectorised rolling-window time-series features (+ loop timing check)
%     4. health indicator and fault-onset detection
%     5. original RUL models (ridge, kNN) with engine-grouped CV
%     6. improved models: smoothed-sensor features, kNN, gradient-boosted trees,
%        neural network, kernel ridge, and a CV-weighted ensemble
%     7. evaluation on the official test set (RMSE, NASA score) and plots
%   The settings of step 6 were chosen by experiments/run_model_search.m using
%   cross-validation on the training engines only (see README, "Model search").
%   Works in MATLAB (R2016b+) and GNU Octave using base functions only.
%   Usage:  run_all          (from this folder, after ./download_data.sh)

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
addpath(fullfile(here, 'src'));
dataDir = fullfile(here, 'data');
outDir  = fullfile(here, 'results');
if exist(outDir, 'dir') ~= 7, mkdir(outDir); end
isOctave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if isOctave, envName = 'GNU Octave'; else, envName = 'MATLAB'; end
set(0, 'defaultfigurevisible', 'off');

% ---------------- settings ----------------
RUL_CAP  = 125;   % piecewise-linear target: RUL is flat at 125 in early life
N_BASE   = 20;    % cycles used as each engine's healthy baseline
WIN      = 15;    % rolling window length (cycles)
LAMBDAS  = [0.1 1 10 100 1000 3000 10000 30000];
KS       = [10 20 40 80 120 160 240];
N_FOLDS  = 5;
% settings for the improved models (picked by experiments/run_model_search.m, CV only)
ALPHA = 0.15;                                      % EWMA smoothing factor
cfg.k = 80;                                        % kNN
cfg.gbtDepth = 4;  cfg.gbtTrees = 300;  cfg.gbtLr = 0.05;   % gradient-boosted trees
cfg.mlpHidden = 64;  cfg.mlpWd = 1e-3;  cfg.mlpEpochs = 60;  cfg.mlpSeeds = 3;   % neural network
cfg.rffGamma = 0.1;  cfg.rffLambda = 3;  cfg.rffDim = 1500;  % kernel ridge (RBF, random features)
MODEL_NAMES = {'kNN', 'GBT', 'MLP', 'KRR'};

fprintf('=== Turbofan engine health monitoring / RUL (C-MAPSS FD001) ===\n');

% ---------------- 1. load and clean ----------------
[uTr, cTr, ~, sTr] = load_cmapss(fullfile(dataDir, 'train_FD001.txt'));
[uTe, cTe, ~, sTe] = load_cmapss(fullfile(dataDir, 'test_FD001.txt'));
rulTestTrue = load(fullfile(dataDir, 'RUL_FD001.txt'));
rulTestTrue = rulTestTrue(:);
fprintf('Train: %d rows, %d engines | Test: %d rows, %d engines\n', ...
        numel(uTr), max(uTr), numel(uTe), max(uTe));
if any(isnan(sTr(:))) || any(isnan(sTe(:)))
    error('Unexpected missing values in sensor data.');
end

keep = find_constant_sensors(sTr);
sensorIdx = find(keep);
fprintf('Kept %d of 21 sensors: %s\n', numel(sensorIdx), mat2str(sensorIdx));
fprintf('Dropped (constant): %s\n', mat2str(find(~keep)));

rulTr = add_rul(uTr, cTr);                         % run-to-failure
yTr   = min(rulTr, RUL_CAP);                       % capped training target

% ---------------- 2. per-engine baseline normalisation ----------------
[XnTr, scale] = baseline_normalize(uTr, cTr, sTr(:, keep), N_BASE);
XnTe          = baseline_normalize(uTe, cTe, sTe(:, keep), N_BASE, scale);

% ---------------- 3. rolling features + timing ----------------
tVec = inf; tLoop = inf;
for rep = 1:3                                      % best of 3 runs
    t0 = tic; FTr = rolling_features(uTr, cTr, XnTr, WIN); tVec = min(tVec, toc(t0));
end
for rep = 1:3
    t0 = tic; FLoop = rolling_features_loop(uTr, cTr, XnTr, WIN); tLoop = min(tLoop, toc(t0));
end
maxDiff = max(abs(FTr(:) - FLoop(:)));
fprintf('Rolling features (%d rows x %d features): loop %.3f s, vectorised %.4f s, speed-up %.0fx, max abs diff %.2e\n', ...
        size(FTr, 1), size(FTr, 2), tLoop, tVec, tLoop / tVec, maxDiff);
FTe = rolling_features(uTe, cTe, XnTe, WIN);

p = numel(sensorIdx);
XTr = [FTr, cTr];                                  % model inputs
XTe = [FTe, cTe];

% ---------------- 4. health indicator + fault onset ----------------
% Linear HI: map rolling-mean drift to 1 (healthy, first 30 cycles) and
% 0 (failed, last 30 cycles), then apply to every cycle.
healthy = cTr <= 30;
failed  = rulTr < 30;
hiRows  = healthy | failed;
hiModel = fit_ridge(FTr(hiRows, 1:p), double(healthy(hiRows)), 1);
hiTr = predict_ridge(hiModel, FTr(:, 1:p));
hiTe = predict_ridge(hiModel, FTe(:, 1:p));

onsetTr = detect_fault_onset(uTr, cTr, hiTr, 30, 3, 5);
lifeTr  = accumarray(uTr, cTr, [], @max);
detected = ~isnan(onsetTr);
leadTr  = lifeTr(detected) - onsetTr(detected);    % cycles of warning before failure
fprintf('Fault onset (train, 100 engines): detected %d/100, median onset at %.0f%% of life, median warning %.0f cycles (IQR %.0f-%.0f)\n', ...
        sum(detected), 100 * median(onsetTr(detected) ./ lifeTr(detected)), ...
        median(leadTr), prctile_simple(leadTr, 25), prctile_simple(leadTr, 75));

% Out-of-sample check on test engines: alarm raised by the last recorded cycle?
onsetTe = detect_fault_onset(uTe, cTe, hiTe, 30, 3, 5);
flagTe  = ~isnan(onsetTe);
nearEnd = rulTestTrue <= 30;
farEnd  = rulTestTrue > 100;
fprintf('Fault onset (test): alarm raised for %d/%d engines with true RUL <= 30, and %d/%d engines with true RUL > 100\n', ...
        sum(flagTe & nearEnd), sum(nearEnd), sum(flagTe & farEnd), sum(farEnd));

% ---------------- 5. original RUL models (v1) with engine-grouped CV ----------------
% Folds split by engine (no engine in both train and validation). Validation
% queries are taken at fixed fractions of each held-out engine's life, which
% mimics the truncated test engines. Fully deterministic.
fold  = mod(uTr - 1, N_FOLDS) + 1;
fracs = [0.3 0.45 0.6 0.75 0.9];
cvRidge = zeros(numel(LAMBDAS), 1);
cvKnn   = zeros(numel(KS), 1);
for f = 1:N_FOLDS
    trn = fold ~= f;
    q = false(size(uTr));
    for u = unique(uTr(fold == f))'
        L = lifeTr(u);
        q(uTr == u & ismember(cTr, max(1, round(fracs * L)))) = true;
    end
    for a = 1:numel(LAMBDAS)
        m = fit_ridge(XTr(trn, :), yTr(trn), LAMBDAS(a));
        cvRidge(a) = cvRidge(a) + sum((predict_ridge(m, XTr(q, :)) - yTr(q)).^2);
    end
    for a = 1:numel(KS)
        yk = knn_predict(XTr(trn, :), yTr(trn), XTr(q, :), KS(a));
        cvKnn(a) = cvKnn(a) + sum((yk - yTr(q)).^2);
    end
end
nQ = numel(fracs) * max(uTr);
cvRidge = sqrt(cvRidge / nQ);
cvKnn   = sqrt(cvKnn / nQ);
[bestRidgeCv, ia] = min(cvRidge); lambda = LAMBDAS(ia);
[bestKnnCv,   ik] = min(cvKnn);   kBest  = KS(ik);
fprintf('CV RMSE (capped target): ridge best %.2f at lambda=%g | kNN best %.2f at k=%d\n', ...
        bestRidgeCv, lambda, bestKnnCv, kBest);

% ---------------- 6. improved models (v2) ----------------
% New inputs: exponentially smoothed sensors + cycle count (15 columns instead of 43).
% Four models are trained on them; their out-of-fold CV predictions decide the
% ensemble weights (non-negative, sum to 1). Denser CV than step 5: 16 query
% points per engine, from 20% to 95% of its life.
tStart = tic;
F2Tr = make_features(uTr, cTr, XnTr, ALPHA);
F2Te = make_features(uTe, cTe, XnTe, ALPHA);
foldQ = false(size(uTr));  oof = nan(numel(uTr), 4);
fracs2 = 0.2:0.05:0.95;
qRows = cell(N_FOLDS, 1);
for f = 1:N_FOLDS
    q = false(size(uTr));
    for u = unique(uTr(fold == f))'
        q(uTr == u & ismember(cTr, max(1, round(fracs2 * lifeTr(u))))) = true;
    end
    qRows{f} = q;  foldQ = foldQ | q;
    trn = fold ~= f;
    mdl = fit_ensemble(F2Tr(trn, :), yTr(trn), uTr(trn), cfg);
    oof(q, :) = predict_ensemble(mdl, F2Tr(q, :), RUL_CAP);
    fprintf('  CV fold %d/%d done\n', f, N_FOLDS);
end
yq = yTr(foldQ);
cv2 = zeros(1, 4);
for j = 1:4, cv2(j) = calc_rmse(oof(foldQ, j), yq); end
cvAvg = calc_rmse(mean(oof(foldQ, :), 2), yq);
[wEns, cvEns] = best_weights(oof(foldQ, :), yq);
% original models scored on the same dense CV, for a like-for-like comparison
se1 = 0; se2 = 0;
for f = 1:N_FOLDS
    trn = fold ~= f;  q = qRows{f};
    se1 = se1 + sum((predict_ridge(fit_ridge(XTr(trn, :), yTr(trn), lambda), XTr(q, :)) - yTr(q)).^2);
    se2 = se2 + sum((knn_predict(XTr(trn, :), yTr(trn), XTr(q, :), kBest) - yTr(q)).^2);
end
cvRidgeDense = sqrt(se1 / sum(foldQ));  cvKnnDense = sqrt(se2 / sum(foldQ));
fprintf('CV RMSE, dense protocol (%d queries): ridge v1 %.2f | kNN v1 %.2f\n', sum(foldQ), cvRidgeDense, cvKnnDense);
fprintf('CV RMSE, v2 models: kNN %.2f | GBT %.2f | MLP %.2f | KRR %.2f | equal avg %.2f | weighted ensemble %.2f\n', ...
        cv2, cvAvg, cvEns);
fprintf('Ensemble weights: kNN %.2f, GBT %.2f, MLP %.2f, KRR %.2f\n', wEns);

% ---------------- 7. final models, official test evaluation ----------------
isLast = [uTe(2:end) ~= uTe(1:end-1); true];       % last cycle of each test engine
Xq = XTe(isLast, :);

ridgeModel = fit_ridge(XTr, yTr, lambda);
predRidge  = min(max(predict_ridge(ridgeModel, Xq), 0), RUL_CAP);
predKnn    = knn_predict(XTr, yTr, Xq, kBest);
predAvg    = (predRidge + predKnn) / 2;
predConst  = repmat(mean(yTr), size(rulTestTrue));  % naive baseline

finalModel = fit_ensemble(F2Tr, yTr, uTr, cfg);     % trained on all 100 training engines
P2 = predict_ensemble(finalModel, F2Te(isLast, :), RUL_CAP);
predEns = P2 * wEns;
predEq  = mean(P2, 2);
trainSeconds = toc(tStart);

names = {'Constant baseline', 'Ridge regression (v1)', 'kNN regression (v1)', 'Ridge + kNN average (v1)', ...
         'kNN (v2 features)', 'Gradient-boosted trees', 'Neural network (MLP)', 'Kernel ridge (RBF)', ...
         'Equal-weight ensemble', 'CV-weighted ensemble'};
preds = {predConst, predRidge, predKnn, predAvg, P2(:, 1), P2(:, 2), P2(:, 3), P2(:, 4), predEq, predEns};
capTrue = min(rulTestTrue, RUL_CAP);
fprintf('\nTest set (100 engines, official RUL_FD001):\n');
fprintf('%-26s %12s %16s %12s\n', 'Model', 'RMSE', 'RMSE(cap 125)', 'NASA score');
res = zeros(numel(preds), 3);
for m = 1:numel(preds)
    res(m, :) = [calc_rmse(preds{m}, rulTestTrue), calc_rmse(preds{m}, capTrue), ...
                 nasa_score(preds{m}, rulTestTrue)];
    fprintf('%-26s %12.2f %16.2f %12.1f\n', names{m}, res(m, 1), res(m, 2), res(m, 3));
end
fprintf('v2 pipeline (CV + final fit) took %.0f s on %s\n', trainSeconds, envName);

% ---------------- save results ----------------
fid = fopen(fullfile(outDir, 'metrics.txt'), 'w');
fprintf(fid, 'C-MAPSS FD001 results (generated by run_all.m, %s)\n', envName);
fprintf(fid, 'Kept sensors: %s\n', mat2str(sensorIdx));
fprintf(fid, 'Rolling features: loop %.3f s, vectorised %.4f s, speed-up %.0fx, max abs diff %.2e\n', tLoop, tVec, tLoop / tVec, maxDiff);
fprintf(fid, 'Fault onset (train): detected %d/100, median warning %.0f cycles\n', sum(detected), median(leadTr));
fprintf(fid, 'Fault onset (test): alarm %d/%d with RUL<=30, %d/%d with RUL>100\n', ...
        sum(flagTe & nearEnd), sum(nearEnd), sum(flagTe & farEnd), sum(farEnd));
fprintf(fid, 'CV (v1 protocol, 5 query points/engine): ridge lambda=%g RMSE %.2f | kNN k=%d RMSE %.2f\n', lambda, bestRidgeCv, kBest, bestKnnCv);
fprintf(fid, 'CV (dense protocol, 16 query points/engine): ridge v1 %.2f | kNN v1 %.2f | kNN v2 %.2f | GBT %.2f | MLP %.2f | KRR %.2f | equal avg %.2f | weighted %.2f\n', ...
        cvRidgeDense, cvKnnDense, cv2, cvAvg, cvEns);
fprintf(fid, 'Ensemble weights: kNN %.2f, GBT %.2f, MLP %.2f, KRR %.2f\n', wEns);
fprintf(fid, 'v2 settings: EWMA alpha %g, kNN k=%d, GBT depth %d x %d trees lr %g, MLP %d hidden wd %g x%d seeds, KRR gamma %g lambda %g dim %d\n', ...
        ALPHA, cfg.k, cfg.gbtDepth, cfg.gbtTrees, cfg.gbtLr, cfg.mlpHidden, cfg.mlpWd, cfg.mlpSeeds, cfg.rffGamma, cfg.rffLambda, cfg.rffDim);
fprintf(fid, 'v2 pipeline (CV + final fit) runtime: %.0f s\n', trainSeconds);
fprintf(fid, '%-26s %8s %14s %11s\n', 'Model', 'RMSE', 'RMSE(cap125)', 'NASA');
for m = 1:numel(preds)
    fprintf(fid, '%-26s %8.2f %14.2f %11.1f\n', names{m}, res(m, 1), res(m, 2), res(m, 3));
end
fclose(fid);

fid = fopen(fullfile(outDir, 'test_predictions.csv'), 'w');
fprintf(fid, 'unit,true_rul,ridge,knn,average,knn_v2,gbt,mlp,krr,ensemble\n');
fprintf(fid, '%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n', ...
        [(1:numel(rulTestTrue))', rulTestTrue, predRidge, predKnn, predAvg, P2, predEns]');
fclose(fid);

% ---------------- plots ----------------
showUnits = [1 2 3];
sensNames = {'s2', 's3', 's4', 's7', 's11', 's12'};
sensCols  = [2 3 4 7 11 12];
fh = figure('Position', [100 100 1100 650]);
for k = 1:numel(sensCols)
    subplot(2, 3, k); hold on;
    for u = showUnits
        r = uTr == u;
        plot(cTr(r), sTr(r, sensCols(k)));
    end
    title(['Sensor ' sensNames{k}]); xlabel('Cycle'); grid on;
end
print(fh, fullfile(outDir, 'sensor_trends.png'), '-dpng', '-r90'); close(fh);

fh = figure('Position', [100 100 900 500]); hold on;
for u = 1:10
    r = uTr == u;
    plot(cTr(r) - lifeTr(u), hiTr(r));
    if ~isnan(onsetTr(u))
        plot(onsetTr(u) - lifeTr(u), hiTr(r & cTr == onsetTr(u)), 'kv', 'MarkerFaceColor', 'k');
    end
end
xlabel('Cycles relative to failure'); ylabel('Health indicator (1 = healthy)');
title('Health indicator, training engines 1-10 (triangles = detected fault onset)'); grid on;
print(fh, fullfile(outDir, 'health_indicator.png'), '-dpng', '-r90'); close(fh);

fh = figure('Position', [100 100 1100 450]);
subplot(1, 2, 1);
plot(rulTestTrue, predEns, 'o'); hold on; plot([0 150], [0 150], 'k--');
xlabel('True RUL'); ylabel('Predicted RUL'); title('Test set: predicted vs true (CV-weighted ensemble)'); grid on;
subplot(1, 2, 2);
[~, ord] = sort(rulTestTrue);
plot(rulTestTrue(ord), 'k-', 'LineWidth', 1.5); hold on;
plot(predRidge(ord), '.-'); plot(predKnn(ord), '.-'); plot(predEns(ord), '.-', 'LineWidth', 1);
legend('True', 'Ridge (v1)', 'kNN (v1)', 'Ensemble (v2)', 'Location', 'northwest');
xlabel('Test engines sorted by true RUL'); ylabel('RUL (cycles)'); grid on;
print(fh, fullfile(outDir, 'rul_predictions.png'), '-dpng', '-r90'); close(fh);

fh = figure('Position', [100 100 1000 450]);
sel = [2 3 5 6 7 8 10];
bar(res(sel, 1)); set(gca, 'XTick', 1:numel(sel), 'XTickLabel', ...
    {'Ridge v1', 'kNN v1', 'kNN v2', 'GBT', 'MLP', 'KRR', 'Ensemble'});
for i = 1:numel(sel), text(i, res(sel(i), 1) + 0.3, sprintf('%.1f', res(sel(i), 1)), 'HorizontalAlignment', 'center'); end
ylabel('Test RMSE (cycles, lower is better)'); title('Test RMSE by model (100 NASA test engines)'); grid on;
print(fh, fullfile(outDir, 'model_comparison.png'), '-dpng', '-r90'); close(fh);

fprintf('\nSaved metrics, predictions and plots to %s\n', outDir);
