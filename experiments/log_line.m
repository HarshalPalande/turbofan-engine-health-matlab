function log_line(file, varargin)
%LOG_LINE Print a formatted line and append it to a log file.
    s = sprintf(varargin{:});
    fprintf('%s', s);
    fid = fopen(file, 'a'); fprintf(fid, '%s', s); fclose(fid);
end
