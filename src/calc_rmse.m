function r = calc_rmse(yhat, y)
%CALC_RMSE Root mean squared error.
    r = sqrt(mean((yhat(:) - y(:)).^2));
end
