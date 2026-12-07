function model = fit_rff(X, y, nFeat, gamma, lambda, seed)
%FIT_RFF Kernel ridge regression with an RBF kernel, via random Fourier features.
%   Exact kernel ridge needs an n x n matrix (20k x 20k = 3 GB). Random Fourier
%   features (Rahimi & Recht) approximate k(a,b)=exp(-gamma*|a-b|^2) with
%   phi(x) = sqrt(2/D)*cos(x*W + c), W ~ N(0, 2*gamma), c ~ U(0, 2*pi), so an
%   ordinary ridge regression on phi(x) behaves like kernel ridge.
    if exist('OCTAVE_VERSION', 'builtin'), rand('state', seed); randn('state', seed); else, rng(seed); end
    p = size(X, 2);
    model.mu = mean(X, 1);  model.sd = std(X, 0, 1);  model.sd(model.sd < eps) = 1;
    model.W = randn(p, nFeat) * sqrt(2 * gamma);
    model.c = rand(1, nFeat) * 2 * pi;
    Phi = sqrt(2 / nFeat) * cos(((X - model.mu) ./ model.sd) * model.W + model.c);
    model.b0 = mean(y);
    model.b = (Phi' * Phi + lambda * eye(nFeat)) \ (Phi' * (y - model.b0));
end
