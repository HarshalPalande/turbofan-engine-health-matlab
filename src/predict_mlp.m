function yhat = predict_mlp(model, X)
%PREDICT_MLP Forward pass of the network from fit_mlp.
    Z = (X - model.mu) ./ model.sd;
    yhat = 100 * (max(Z * model.W1 + model.b1, 0) * model.W2 + model.b2);
end
