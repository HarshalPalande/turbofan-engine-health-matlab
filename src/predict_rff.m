function yhat = predict_rff(model, X)
%PREDICT_RFF Apply a model from fit_rff.
    Phi = sqrt(2 / size(model.W, 2)) * cos(((X - model.mu) ./ model.sd) * model.W + model.c);
    yhat = model.b0 + Phi * model.b;
end
