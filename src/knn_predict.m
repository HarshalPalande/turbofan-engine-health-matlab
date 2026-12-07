function yhat = knn_predict(Xtrain, ytrain, Xquery, k)
%KNN_PREDICT k-nearest-neighbour regression (Euclidean, standardised inputs).
%   Distances use ||q||^2 + ||t||^2 - 2 q.t, computed in chunks of queries so
%   memory stays at chunk x nTrain.
    mu = mean(Xtrain, 1);
    sd = std(Xtrain, 0, 1);
    sd(sd < eps) = 1;
    T = (Xtrain - mu) ./ sd;
    Q = (Xquery - mu) ./ sd;
    tt = sum(T.^2, 2)';
    nq = size(Q, 1);
    yhat = zeros(nq, 1);
    chunk = 200;
    for s = 1:chunk:nq
        e = min(s + chunk - 1, nq);
        D = sum(Q(s:e, :).^2, 2) + tt - 2 * Q(s:e, :) * T';
        [~, order] = sort(D, 2);
        nn = order(:, 1:k);
        yhat(s:e) = mean(ytrain(nn), 2);
    end
end
