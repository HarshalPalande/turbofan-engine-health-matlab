function keep = find_constant_sensors(sensors, tol)
%FIND_CONSTANT_SENSORS Logical mask of sensors that actually vary.
%   In FD001 (one operating condition) seven sensors are flat or only flip
%   between two rounding levels, so they carry no degradation information.
%   A sensor is kept if its standard deviation over the training set exceeds tol.
    if nargin < 2
        tol = 0.01;
    end
    keep = std(sensors, 0, 1) > tol;
end
