function E = ewma_features(unit, X, alpha)
%EWMA_FEATURES Exponentially weighted moving average of each sensor, per engine.
%   E(i) = alpha*X(i) + (1-alpha)*E(i-1), restarting at the first row of every
%   engine. Small alpha = heavy smoothing (long memory), large alpha = short memory.
%   Uses only past data, so it is valid for truncated test engines.
    E = zeros(size(X));
    for u = unique(unit)'
        r = find(unit == u);
        E(r, :) = filter(alpha, [1, -(1 - alpha)], X(r, :), (1 - alpha) * X(r(1), :), 1);
    end
end
