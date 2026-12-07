function v = prctile_simple(x, pct)
%PRCTILE_SIMPLE Percentile by linear interpolation (avoids Statistics Toolbox).
    x = sort(x(:));
    n = numel(x);
    pos = 1 + (n - 1) * pct / 100;
    lo = floor(pos); hi = ceil(pos);
    v = x(lo) + (pos - lo) * (x(hi) - x(lo));
end
