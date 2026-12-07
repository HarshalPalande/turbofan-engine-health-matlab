function delete_if_exists(file)
%DELETE_IF_EXISTS Remove an old log file so a re-run starts clean.
    if exist(file, 'file') == 2, delete(file); end
end
