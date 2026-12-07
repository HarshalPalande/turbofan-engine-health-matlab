function [unit, cycle, settings, sensors] = load_cmapss(filePath)
%LOAD_CMAPSS Read one C-MAPSS text file (train_FD00x.txt or test_FD00x.txt).
%   Each row is one engine at one operating cycle. The 26 columns are:
%   1 unit id, 2 cycle, 3-5 operational settings, 6-26 sensor readings s1..s21.
%   Rows are sorted by (unit, cycle) so later steps can rely on that order.
    if exist(filePath, 'file') ~= 2
        error('load_cmapss:missing', ...
              'Data file not found: %s (run download_data.sh first).', filePath);
    end
    raw = load(filePath);              % whitespace-separated numbers
    raw = sortrows(raw, [1 2]);        % make sure each engine is contiguous
    unit     = raw(:, 1);
    cycle    = raw(:, 2);
    settings = raw(:, 3:5);
    sensors  = raw(:, 6:26);
end
