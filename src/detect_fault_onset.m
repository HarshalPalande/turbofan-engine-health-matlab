function onset = detect_fault_onset(unit, cycle, hi, nBase, nSigma, nConsec)
%DETECT_FAULT_ONSET First cycle where the health indicator leaves its baseline.
%   For each engine: baseline = mean and std of HI over the first nBase cycles.
%   Alarm when HI < mean - nSigma*std for nConsec consecutive cycles (the
%   persistence rule suppresses one-off noise). onset(u) = NaN if never.
    units = unique(unit)';
    onset = nan(max(unit), 1);
    for u = units
        r  = unit == u;
        h  = hi(r);
        c  = cycle(r);
        b  = h(c <= nBase);
        thr = mean(b) - nSigma * std(b);
        below = h < thr;
        streak = 0;
        for i = 1:numel(h)
            if below(i)
                streak = streak + 1;
            else
                streak = 0;
            end
            if streak >= nConsec
                onset(u) = c(i - nConsec + 1);
                break;
            end
        end
    end
end
