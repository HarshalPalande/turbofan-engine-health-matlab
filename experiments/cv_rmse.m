function [r, oof] = cv_rmse(fitpred, X, y, yRef, fold, Q, u)
%CV_RMSE Engine-grouped cross-validation RMSE of any model.
%   fitpred(Xtrain, ytrain, unitTrain, Xquery) must return predictions for Xquery.
%   Returns the pooled RMSE against yRef on the held-out query rows and the
%   out-of-fold predictions (NaN where a row was not a query).
    se = 0;  n = 0;  oof = nan(size(y));
    for f = 1:numel(Q)
        trn = fold ~= f;  q = Q{f};
        p = fitpred(X(trn, :), y(trn), u(trn), X(q, :));
        oof(q) = p;
        se = se + sum((p - yRef(q)).^2);  n = n + sum(q);
    end
    r = sqrt(se / n);
end
