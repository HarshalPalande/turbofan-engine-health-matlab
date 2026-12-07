function s = nasa_score(rulPred, rulTrue)
%NASA_SCORE Asymmetric scoring function from the PHM08 / C-MAPSS benchmark.
%   d = predicted - true. Late predictions (d > 0) are penalised more than
%   early ones, because predicting failure too late is the dangerous error.
%   Lower is better.
    d = rulPred(:) - rulTrue(:);
    s = sum(exp(-d(d < 0) / 13) - 1) + sum(exp(d(d >= 0) / 10) - 1);
end
