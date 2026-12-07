function rul = add_rul(unit, cycle, extraRul)
%ADD_RUL Remaining useful life for every row.
%   Training engines run to failure, so RUL = last cycle - current cycle.
%   Test engines are cut off early; extraRul(u) is the official true RUL at
%   the last recorded cycle of test engine u (from RUL_FD001.txt).
    if nargin < 3
        extraRul = zeros(max(unit), 1);
    end
    lastCycle = accumarray(unit, cycle, [], @max);   % last cycle per engine
    rul = lastCycle(unit) - cycle + extraRul(unit);
end
