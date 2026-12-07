function out = tree_predict(Xb, feat, thr, leaf, depth)
%TREE_PREDICT Walk every row down one complete binary tree built by fit_gbt.
    n = size(Xb, 1);
    node = ones(n, 1);
    for lvl = 1:depth
        id = 2^(lvl - 1) - 1 + node;                % internal node index
        goRight = double(Xb(sub2ind(size(Xb), (1:n)', feat(id)))) > thr(id);
        node = 2 * node - 1 + goRight;
    end
    out = leaf(node);
end
