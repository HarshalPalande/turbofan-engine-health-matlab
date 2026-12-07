function model = fit_ridge(X, y, lambda)
%FIT_RIDGE Ridge regression in closed form (no toolboxes).
%   Standardises features, then solves (Z'Z + lambda*I) b = Z'(y - mean(y)).
    model.mu = mean(X, 1);
    model.sd = std(X, 0, 1);
    model.sd(model.sd < eps) = 1;
    Z = (X - model.mu) ./ model.sd;
    model.b0 = mean(y);
    p = size(Z, 2);
    model.b = (Z' * Z + lambda * eye(p)) \ (Z' * (y - model.b0));
end
