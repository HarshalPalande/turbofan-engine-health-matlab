function model = fit_gbt(X, y, nTrees, depth, lr, subsample, minLeaf)
%FIT_GBT Gradient-boosted regression trees, written from scratch (squared loss).
%   Each tree is a small complete binary tree of fixed depth fitted to the
%   current residuals; its predictions are added with a learning rate (shrinkage).
%   Speed trick: every feature is first cut into 32 quantile bins, so finding
%   the best split needs only per-bin sums of the residuals (accumarray).
%   Deterministic: row subsampling uses a fixed stride pattern, not random numbers.
    if nargin < 7, minLeaf = 20; end
    nb = 32;
    [n, p] = size(X);
    q = ((1:nb-1) / nb)';
    edges = zeros(nb - 1, p);
    for j = 1:p
        s = sort(X(:, j));
        edges(:, j) = s(max(1, round(q * n)));
    end
    Xb = bin_features(X, edges);
    model.edges = edges;  model.depth = depth;  model.lr = lr;
    model.b0 = mean(y);
    model.feat = zeros(2^depth - 1, nTrees);   % split feature of each internal node
    model.thr  = zeros(2^depth - 1, nTrees);   % split bin: go left if bin <= thr
    model.leaf = zeros(2^depth, nTrees);
    pred = repmat(model.b0, n, 1);
    nSub = round(subsample * n);
    for t = 1:nTrees
        off = mod((t - 1) * 7919, n);                       % rotating deterministic subsample
        rows = mod(off + round(linspace(1, n, nSub)) - 1, n) + 1;
        r = y - pred;                                       % residuals = negative gradient
        [ft, th, lf] = grow_tree(Xb(rows, :), r(rows), depth, nb, minLeaf);
        model.feat(:, t) = ft;  model.thr(:, t) = th;  model.leaf(:, t) = lf * lr;
        pred = pred + tree_predict(Xb, ft, th, lf * lr, depth);
    end
end

function [feat, thr, leaf] = grow_tree(Xb, r, depth, nb, minLeaf)
    [n, p] = size(Xb);
    feat = ones(2^depth - 1, 1);  thr = repmat(nb, 2^depth - 1, 1);   % default: no split
    node = ones(n, 1);                                       % current node id within level
    for lvl = 1:depth
        nNodes = 2^(lvl - 1);
        bestGain = zeros(nNodes, 1);  bestF = ones(nNodes, 1);  bestT = repmat(nb, nNodes, 1);
        tot = accumarray(node, r, [nNodes 1]);   cnt = accumarray(node, 1, [nNodes 1]);
        for j = 1:p
            key = (node - 1) * nb + double(Xb(:, j));
            S = reshape(accumarray(key, r, [nNodes * nb 1]), nb, nNodes);   % bin sums
            C = reshape(accumarray(key, 1, [nNodes * nb 1]), nb, nNodes);   % bin counts
            SL = cumsum(S, 1);  CL = cumsum(C, 1);
            SR = tot' - SL;     CR = cnt' - CL;
            gain = SL.^2 ./ max(CL, 1) + SR.^2 ./ max(CR, 1) - (tot.^2 ./ max(cnt, 1))';
            gain(CL < minLeaf | CR < minLeaf) = -inf;
            [g, tb] = max(gain, [], 1);
            better = g' > bestGain;
            bestGain(better) = g(better)';  bestF(better) = j;  bestT(better) = tb(better)';
        end
        ids = nNodes:(2 * nNodes - 1);
        feat(ids) = bestF;  thr(ids) = bestT;
        goRight = double(Xb(sub2ind([n p], (1:n)', bestF(node)))) > bestT(node);
        node = 2 * node - 1 + goRight;
    end
    leafSum = accumarray(node, r, [2^depth 1]);  leafCnt = accumarray(node, 1, [2^depth 1]);
    leaf = leafSum ./ max(leafCnt, 1);
end
