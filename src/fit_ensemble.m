function model = fit_ensemble(X, y, unit, cfg)
%FIT_ENSEMBLE Train the four improved RUL models on the same inputs.
%   Returns a struct with: kNN (stores the training set), gradient-boosted trees,
%   a small neural network (average of cfg.mlpSeeds runs) and RBF kernel ridge.
%   unit = engine id of each row; it is used to hold out whole engines for the
%   neural network's early stopping.
    model.knn.X = X;  model.knn.y = y;  model.knn.k = cfg.k;
    model.gbt = fit_gbt(X, y, cfg.gbtTrees, cfg.gbtDepth, cfg.gbtLr, 0.5, 20);
    valRows = mod(unit, 6) == 0;                     % every 6th engine = early-stopping set
    for s = 1:cfg.mlpSeeds
        model.mlp{s} = fit_mlp(X, y, valRows, cfg.mlpHidden, cfg.mlpEpochs, 0.003, cfg.mlpWd, s);
    end
    model.krr = fit_rff(X, y, cfg.rffDim, cfg.rffGamma, cfg.rffLambda, 1);
end
