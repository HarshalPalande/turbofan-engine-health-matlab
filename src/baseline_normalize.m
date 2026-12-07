function [Xn, scale] = baseline_normalize(unit, cycle, X, nBase, scale)
%BASELINE_NORMALIZE Per-engine normalisation against each engine's own early life.
%   Every engine starts with a different amount of manufacturing variation and
%   initial wear. Subtracting the mean of the engine's first nBase cycles turns
%   each sensor into "drift from this engine's healthy baseline". Dividing by a
%   global scale (learned on training data only) puts sensors on one scale.
%   Uses only early cycles, so it is causal and valid for truncated test engines.
    isBase = cycle <= nBase;
    nU = max(unit);
    p = size(X, 2);
    base = zeros(nU, p);
    for j = 1:p          % loop over ~14 sensors only; rows are handled by accumarray
        base(:, j) = accumarray(unit(isBase), X(isBase, j), [nU 1], @mean);
    end
    D = X - base(unit, :);               % drift from healthy baseline
    if nargin < 5 || isempty(scale)
        scale = std(D, 0, 1);            % learned on training data
        scale(scale < eps) = 1;
    end
    Xn = D ./ scale;
end
