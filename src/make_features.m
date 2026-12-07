function F = make_features(unit, cycle, Xn, alpha)
%MAKE_FEATURES Model inputs for the improved models: smoothed sensors + cycle count.
%   F = [EWMA of every normalised sensor (14 columns), cycle number].
%   The EWMA (see ewma_features) is a noise-free summary of "where is each sensor
%   now", and the cycle number tells the model how long the engine has been running.
    F = [ewma_features(unit, Xn, alpha), cycle];
end
