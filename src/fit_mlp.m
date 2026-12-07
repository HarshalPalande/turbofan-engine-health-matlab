function model = fit_mlp(X, y, valRows, nHidden, maxEpochs, lr, wd, seed)
%FIT_MLP One-hidden-layer neural network (ReLU) trained with Adam, no toolboxes.
%   Loss: mean squared error on y/100.  Forward: yhat = relu(Z*W1 + b1)*W2 + b2.
%   Early stopping: valRows marks rows of a few engines held out of training;
%   the weights with the lowest error on those rows are kept (so no test data
%   and no same-engine rows are ever used to decide when to stop).
%   wd is a small L2 weight penalty. Mini-batches of 256 rows.
    if exist('OCTAVE_VERSION', 'builtin'), rand('state', seed); randn('state', seed); else, rng(seed); end
    model.mu = mean(X(~valRows, :), 1);
    model.sd = std(X(~valRows, :), 0, 1);  model.sd(model.sd < eps) = 1;
    Z  = (X - model.mu) ./ model.sd;
    t  = y / 100;
    Ztr = Z(~valRows, :);  ttr = t(~valRows);
    Zva = Z(valRows, :);   tva = t(valRows);
    p = size(Z, 2);
    W1 = randn(p, nHidden) * sqrt(2 / p);  b1 = zeros(1, nHidden);
    W2 = randn(nHidden, 1) * sqrt(1 / nHidden);  b2 = mean(ttr);
    P = {W1, b1, W2, b2};
    M = cellfun(@(a) zeros(size(a)), P, 'UniformOutput', false);   % Adam 1st moment
    V = M;                                                          % Adam 2nd moment
    n = size(Ztr, 1);  bs = 256;  step = 0;
    bestErr = inf;  best = P;
    for ep = 1:maxEpochs
        order = randperm(n);
        for s = 1:bs:n
            idx = order(s:min(s + bs - 1, n));
            Zb = Ztr(idx, :);  tb = ttr(idx);
            H = max(Zb * P{1} + P{2}, 0);                    % hidden activations
            e = (H * P{3} + P{4}) - tb;                      % residual
            g3 = H' * e * (2 / numel(idx)) + wd * P{3};
            g4 = sum(e) * (2 / numel(idx));
            dH = (e * P{3}') .* (H > 0) * (2 / numel(idx));
            g1 = Zb' * dH + wd * P{1};
            g2 = sum(dH, 1);
            G = {g1, g2, g3, g4};
            step = step + 1;
            for k = 1:4                                       % Adam update
                M{k} = 0.9 * M{k} + 0.1 * G{k};
                V{k} = 0.999 * V{k} + 0.001 * G{k}.^2;
                mh = M{k} / (1 - 0.9^step);  vh = V{k} / (1 - 0.999^step);
                P{k} = P{k} - lr * mh ./ (sqrt(vh) + 1e-8);
            end
        end
        err = mean(((max(Zva * P{1} + P{2}, 0) * P{3} + P{4}) - tva).^2);
        if err < bestErr, bestErr = err; best = P; model.bestEpoch = ep; end
    end
    model.W1 = best{1};  model.b1 = best{2};  model.W2 = best{3};  model.b2 = best{4};
end
