function yhat = predict_gbt(model, X)
%PREDICT_GBT Sum the shrunken tree outputs on top of the base value.
    Xb = bin_features(X, model.edges);
    yhat = repmat(model.b0, size(X, 1), 1);
    for t = 1:size(model.feat, 2)
        yhat = yhat + tree_predict(Xb, model.feat(:, t), model.thr(:, t), model.leaf(:, t), model.depth);
    end
end
