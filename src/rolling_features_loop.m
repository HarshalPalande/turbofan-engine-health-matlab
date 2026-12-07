function F = rolling_features_loop(unit, cycle, X, w)
%ROLLING_FEATURES_LOOP Naive reference version of rolling_features.
%   Recomputes every window from scratch: O(n*w*p) time. Used only to check
%   correctness and to measure the speed-up of the vectorised version.
    [n, p] = size(X);
    F = zeros(n, 3 * p);
    for i = 1:n
        s = i;
        while s > 1 && unit(s - 1) == unit(i) && (i - s + 1) < w
            s = s - 1;                       % walk back to the window start
        end
        t = cycle(s:i);
        m = numel(t);
        for j = 1:p
            x = X(s:i, j);
            mu = sum(x) / m;
            F(i, j)     = mu;
            F(i, p + j) = sqrt(sum((x - mu).^2) / m);
            if m > 1
                tc = t - mean(t);
                F(i, 2*p + j) = sum(tc .* (x - mu)) / sum(tc.^2);
            end
        end
    end
end
