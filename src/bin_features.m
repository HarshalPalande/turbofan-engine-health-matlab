function Xb = bin_features(X, edges)
%BIN_FEATURES Convert each column to a bin index 1..size(edges,1)+1 using quantile edges.
    [n, p] = size(X);
    Xb = zeros(n, p);
    for j = 1:p
        Xb(:, j) = 1 + sum(X(:, j) > edges(:, j)', 2);
    end
end
