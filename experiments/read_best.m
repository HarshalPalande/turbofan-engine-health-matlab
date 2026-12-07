function cfg = read_best(logDir, name)
%READ_BEST Read the setting a search stage saved as text, e.g. [4 300 0.05] or 80.
    cfg = str2num(fileread(fullfile(logDir, ['best_' name '.txt']))); %#ok<ST2NM>
end
