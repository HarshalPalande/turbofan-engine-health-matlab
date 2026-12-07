% Shared setup for the experiment scripts (a script, not a function):
% loads data, per-engine normalisation, engine-grouped folds and CV query rows.
here = fileparts(mfilename('fullpath'));  root = fileparts(here);
addpath(fullfile(root, 'src'));  addpath(here);
[uTr, cTr, ~, sTr] = load_cmapss(fullfile(root, 'data', 'train_FD001.txt'));
[uTe, cTe, ~, sTe] = load_cmapss(fullfile(root, 'data', 'test_FD001.txt'));
rulTestTrue = load(fullfile(root, 'data', 'RUL_FD001.txt'));  rulTestTrue = rulTestTrue(:);
keep   = find_constant_sensors(sTr);
rulTr  = add_rul(uTr, cTr);
lifeTr = accumarray(uTr, cTr, [], @max);
[XnTr, scale] = baseline_normalize(uTr, cTr, sTr(:, keep), 20);
XnTe   = baseline_normalize(uTe, cTe, sTe(:, keep), 20, scale);
N_FOLDS = 5;
fold   = mod(uTr - 1, N_FOLDS) + 1;
% Denser than run_all's original CV: 16 query points per engine (20%..95% of life).
Q      = make_cv_queries(fold, uTr, cTr, lifeTr, 0.2:0.05:0.95);
yRef   = min(rulTr, 125);        % all CV errors are measured against RUL capped at 125
