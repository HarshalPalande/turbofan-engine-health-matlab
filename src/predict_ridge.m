function yhat = predict_ridge(model, X)
%PREDICT_RIDGE Apply a model returned by fit_ridge.
    Z = (X - model.mu) ./ model.sd;
    yhat = model.b0 + Z * model.b;
end
