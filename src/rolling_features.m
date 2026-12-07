function F = rolling_features(unit, cycle, X, w)
%ROLLING_FEATURES Vectorised trailing-window mean, std and slope per engine.
%   For every row i and sensor j, uses rows from max(engineStart, i-w+1) to i
%   (past data only). Output F = [mean, std, slope], size n x 3p.
%
%   Method: prefix sums. With C = cumsum(x), the sum over a window is
%   C(end) - C(start-1), so each window costs O(1) instead of O(w).
%   Time  O(n*p)   versus O(n*w*p) for the naive loop (rolling_features_loop).
%   Space O(n*p)   for the cumulative-sum arrays.
%   Requires rows sorted by (unit, cycle).
    n   = size(X, 1);
    idx = (1:n)';
    isStart  = [true; unit(2:end) ~= unit(1:end-1)];
    startIdx = cummax(idx .* isStart);          % first row of each row's engine
    winStart = max(idx - w + 1, startIdx);      % first row of each window
    nw = idx - winStart + 1;                    % points in each window

    t  = cycle;                                 % time axis for the slope
    Z  = zeros(1, size(X, 2));
    Cx  = [Z; cumsum(X, 1)];
    Cxx = [Z; cumsum(X.^2, 1)];
    Ctx = [Z; cumsum(t .* X, 1)];
    Ct  = [0; cumsum(t)];
    Ctt = [0; cumsum(t.^2)];

    Sx  = Cx(idx + 1, :)  - Cx(winStart, :);
    Sxx = Cxx(idx + 1, :) - Cxx(winStart, :);
    Stx = Ctx(idx + 1, :) - Ctx(winStart, :);
    St  = Ct(idx + 1)  - Ct(winStart);
    Stt = Ctt(idx + 1) - Ctt(winStart);

    mu  = Sx ./ nw;
    sd  = sqrt(max(Sxx ./ nw - mu.^2, 0));       % population std
    den = nw .* Stt - St.^2;                     % zero when window has 1 point
    slope = (nw .* Stx - St .* Sx) ./ den;       % least-squares slope
    slope(den == 0, :) = 0;

    F = [mu, sd, slope];
end
