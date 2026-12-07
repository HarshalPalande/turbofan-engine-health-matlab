function [w, err] = best_weights(P, y)
%BEST_WEIGHTS Non-negative weights summing to 1 that minimise the RMSE of P*w vs y.
%   Brute-force grid in steps of 0.05 (only 4 models, so it is tiny and cannot
%   produce the negative or wild weights a free least-squares fit might).
    m = size(P, 2);
    step = 0.05;  g = 0:step:1;
    err = inf;  w = ones(m, 1) / m;
    if m == 4
        for a = g
            for b = g(g <= 1 - a + 1e-9)
                for c = g(g <= 1 - a - b + 1e-9)
                    cand = [a; b; c; 1 - a - b - c];
                    e = sqrt(mean((P * cand - y).^2));
                    if e < err, err = e; w = cand; end
                end
            end
        end
    else
        error('best_weights is written for 4 models.');
    end
end
