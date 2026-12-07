function P = predict_ensemble(model, X, rulCap)
%PREDICT_ENSEMBLE Predictions of the four models, one column each: [kNN GBT MLP KRR].
%   Every prediction is clipped to the range [0, rulCap].
    P = zeros(size(X, 1), 4);
    P(:, 1) = knn_predict(model.knn.X, model.knn.y, X, model.knn.k);
    P(:, 2) = predict_gbt(model.gbt, X);
    pm = 0;
    for s = 1:numel(model.mlp), pm = pm + predict_mlp(model.mlp{s}, X); end
    P(:, 3) = pm / numel(model.mlp);
    P(:, 4) = predict_rff(model.krr, X);
    P = min(max(P, 0), rulCap);
end
