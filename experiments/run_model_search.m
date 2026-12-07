%RUN_MODEL_SEARCH Honest model/feature selection for the RUL project (training data only).
%   Every choice below is made with engine-grouped 5-fold cross-validation on the
%   100 TRAINING engines. The test set is never touched here (run_all.m evaluates
%   it once, at the end, with the settings this script picked).
%
%   Stages (set the environment variable SEARCH_STAGE to run just one, otherwise all):
%     features   which inputs help?                  -> results/model_search_log/features.txt
%     models     tune each model family              -> .../models_<name>.txt (SEARCH_MODEL=ridge|knn|gbt|rff|mlp)
%     cap        which RUL cap for the target?       -> .../cap.txt
%     ensemble   CV-weighted combination             -> .../ensemble.txt
%   Metric: CV RMSE against min(true RUL, 125), pooled over 16 query points per engine.
%   Runs in MATLAB and GNU Octave (base functions only). Takes ~15-20 min in Octave.
clear; close all;
addpath(fileparts(mfilename('fullpath')));
setup_data;
logDir = fullfile(root, 'results', 'model_search_log');
if exist(logDir, 'dir') ~= 7, mkdir(logDir); end
stage = getenv('SEARCH_STAGE');  if isempty(stage), stage = 'all'; end
only  = getenv('SEARCH_MODEL');  % optional: one model family in stage 'models'
ALPHA_FILE = fullfile(logDir, 'best_alpha.txt');
p = size(XnTr, 2);

% ---- helpers (log to screen and file) ----
logf = @(file, varargin) log_line(fullfile(logDir, file), varargin{:});

% fit/predict wrappers: (Xtrain, ytrain, unitTrain, Xquery) -> prediction
fp_ridge = @(lam) @(Xa, ya, ua, Xq) predict_ridge(fit_ridge(Xa, ya, lam), Xq);
fp_knn   = @(k)   @(Xa, ya, ua, Xq) knn_predict(Xa, ya, Xq, k);
fp_gbt   = @(d, nt, lr) @(Xa, ya, ua, Xq) predict_gbt(fit_gbt(Xa, ya, nt, d, lr, 0.5, 20), Xq);
fp_rff   = @(g, lam) @(Xa, ya, ua, Xq) predict_rff(fit_rff(Xa, ya, 800, g, lam, 1), Xq);
fp_mlp   = @(H, wd) @(Xa, ya, ua, Xq) predict_mlp(fit_mlp(Xa, ya, mod(ua, 6) == 0, H, 60, 0.003, wd, 1), Xq);

y125 = min(rulTr, 125);

%% ---------------- stage 1: feature sets ----------------
if any(strcmp(stage, {'all', 'features'}))
    R5 = rolling_features(uTr, cTr, XnTr, 5);   R15 = rolling_features(uTr, cTr, XnTr, 15);
    R30 = rolling_features(uTr, cTr, XnTr, 30);
    E = @(a) ewma_features(uTr, XnTr, a);
    sets = {
        'old: 15-cycle mean+std+slope + cycle',  [R15, cTr];
        '15-cycle mean + cycle',                 [R15(:, 1:p), cTr];
        'windows 5/15/30 mean+std+slope + cycle',[R5, R15, R30, cTr];
        'windows 5/15/30 mean only + cycle',     [R5(:, 1:p), R15(:, 1:p), R30(:, 1:p), cTr];
        'EWMA a=0.05 + cycle',                   [E(0.05), cTr];
        'EWMA a=0.10 + cycle',                   [E(0.10), cTr];
        'EWMA a=0.15 + cycle',                   [E(0.15), cTr];
        'EWMA a=0.20 + cycle',                   [E(0.20), cTr];
        'EWMA a=0.10 (no cycle count)',          E(0.10);
        'EWMA 0.10 + EWMA 0.30 + cycle',         [E(0.10), E(0.30), cTr];
        'EWMA 0.10 + EWMA 0.03 + cycle',         [E(0.10), E(0.03), cTr];
        'EWMA 0.10 + 15-cycle std + cycle',      [E(0.10), R15(:, p+1:2*p), cTr];
        'EWMA 0.10 + 30-cycle slope + cycle',    [E(0.10), R30(:, 2*p+1:3*p), cTr];
    };
    delete_if_exists(fullfile(logDir, 'features.txt'));
    logf('features.txt', '%-40s %4s %8s %8s %8s\n', 'Feature set (screen: GBT d3/150, kNN k=40, ridge l=100)', 'p', 'GBT', 'kNN', 'ridge');
    gbtScore = zeros(size(sets, 1), 1);
    for i = 1:size(sets, 1)
        X = sets{i, 2};
        rg = cv_rmse(fp_gbt(3, 150, 0.1), X, y125, yRef, fold, Q, uTr);
        rk = cv_rmse(fp_knn(40), X, y125, yRef, fold, Q, uTr);
        rr = cv_rmse(fp_ridge(100), X, y125, yRef, fold, Q, uTr);
        gbtScore(i) = rg;
        logf('features.txt', '%-40s %4d %8.2f %8.2f %8.2f\n', sets{i, 1}, size(X, 2), rg, rk, rr);
    end
    % The pipeline's make_features uses EWMA + cycle, so pick the best alpha among those rows.
    alphas = [0.05 0.10 0.15 0.20];  rows = 5:8;
    [~, ib] = min(gbtScore(rows));
    fid = fopen(ALPHA_FILE, 'w'); fprintf(fid, '%g\n', alphas(ib)); fclose(fid);
    logf('features.txt', 'Selected: EWMA alpha = %g (lowest GBT CV among the EWMA+cycle rows)\n', alphas(ib));
end

alpha = str2double(strtrim(fileread(ALPHA_FILE)));
X = make_features(uTr, cTr, XnTr, alpha);

%% ---------------- stage 2: tune each model family ----------------
if any(strcmp(stage, {'all', 'models'}))
    fams = {'ridge', 'knn', 'gbt', 'rff', 'mlp'};
    if ~isempty(only), fams = {only}; end
    for fi = 1:numel(fams)
        fam = fams{fi};  file = ['models_' fam '.txt'];
        switch fam
            case 'ridge', grid = num2cell([10 100 1000 3000]');          mk = @(c) fp_ridge(c);
            case 'knn',   grid = num2cell([10 20 40 80 120]');           mk = @(c) fp_knn(c);
            case 'gbt',   grid = {[3 300 0.05], [4 300 0.05], [3 400 0.1], [5 200 0.05], [2 300 0.1]}';
                          mk = @(c) fp_gbt(c(1), c(2), c(3));
            case 'rff',   [gg, ll] = meshgrid([0.03 0.1 0.3], [0.3 1 3 10]);
                          grid = num2cell([gg(:) ll(:)], 2);             mk = @(c) fp_rff(c(1), c(2));
            case 'mlp',   [hh, ww] = meshgrid([32 64 128], [1e-3 3e-3]);
                          grid = num2cell([hh(:) ww(:)], 2);             mk = @(c) fp_mlp(c(1), c(2));
        end
        delete_if_exists(fullfile(logDir, file));
        best.err = inf;
        for i = 1:numel(grid)
            c = grid{i};  t0 = tic;
            r = cv_rmse(mk(c), X, y125, yRef, fold, Q, uTr);
            logf(file, '%-6s config %-22s CV RMSE %6.2f  (%.0f s)\n', fam, mat2str(c), r, toc(t0));
            if r < best.err, best.err = r; best.cfg = c; end
        end
        logf(file, 'Selected %s: %s (CV %.2f)\n', fam, mat2str(best.cfg), best.err);
        fid = fopen(fullfile(logDir, ['best_' fam '.txt']), 'w'); fprintf(fid, '%s\n', mat2str(best.cfg)); fclose(fid);
    end
end

%% ---------------- stage 3: RUL cap ----------------
if any(strcmp(stage, {'all', 'cap'}))
    g = read_best(logDir, 'gbt');  r = read_best(logDir, 'rff');
    caps = [110 115 120 125 130 140];  res = zeros(numel(caps), 2);
    delete_if_exists(fullfile(logDir, 'cap.txt'));
    logf('cap.txt', 'Training-target cap (CV error always vs RUL capped at 125); models: GBT %s, KRR %s\n', mat2str(g), mat2str(r));
    for i = 1:numel(caps)
        yc = min(rulTr, caps(i));
        res(i, 1) = cv_rmse(fp_gbt(g(1), g(2), g(3)), X, yc, yRef, fold, Q, uTr);
        res(i, 2) = cv_rmse(fp_rff(r(1), r(2)), X, yc, yRef, fold, Q, uTr);
        logf('cap.txt', 'cap %3d: GBT %.2f  KRR %.2f\n', caps(i), res(i, 1), res(i, 2));
    end
    [~, ib] = min(sum(res, 2));
    logf('cap.txt', 'Selected cap = %d (lowest GBT+KRR sum)\n', caps(ib));
    fid = fopen(fullfile(logDir, 'best_cap.txt'), 'w'); fprintf(fid, '%d\n', caps(ib)); fclose(fid);
end

%% ---------------- stage 4: ensemble ----------------
if any(strcmp(stage, {'all', 'ensemble'}))
    cap = str2double(strtrim(fileread(fullfile(logDir, 'best_cap.txt'))));
    cfg = load_best_cfg(logDir);
    delete_if_exists(fullfile(logDir, 'ensemble.txt'));
    yc = min(rulTr, cap);
    oof = nan(numel(yc), 4);
    for f = 1:N_FOLDS
        trn = fold ~= f;  q = Q{f};
        m = fit_ensemble(X(trn, :), yc(trn), uTr(trn), cfg);
        oof(q, :) = predict_ensemble(m, X(q, :), cap);
    end
    names = {'kNN', 'GBT', 'MLP', 'KRR'};
    qa = Q{1} | Q{2} | Q{3} | Q{4} | Q{5};   % all query rows
    for j = 1:4
        logf('ensemble.txt', '%-4s CV RMSE %.2f\n', names{j}, calc_rmse(oof(qa, j), yRef(qa)));
    end
    logf('ensemble.txt', 'Equal-weight average CV RMSE %.2f\n', calc_rmse(mean(oof(qa, :), 2), yRef(qa)));
    [w, e] = best_weights(oof(qa, :), yRef(qa));
    logf('ensemble.txt', 'CV-weighted ensemble: weights kNN %.2f GBT %.2f MLP %.2f KRR %.2f -> CV RMSE %.2f\n', w, e);
end

