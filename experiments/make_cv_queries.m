function Q = make_cv_queries(fold, u, c, life, fracs)
%MAKE_CV_QUERIES Validation rows per fold: held-out engines at fixed fractions of their life.
%   Mimics the test set, where each engine is cut off at an arbitrary point.
    nFolds = max(fold);
    Q = cell(nFolds, 1);
    for f = 1:nFolds
        q = false(size(u));
        for e = unique(u(fold == f))'
            q(u == e & ismember(c, max(1, round(fracs * life(e))))) = true;
        end
        Q{f} = q;
    end
end
