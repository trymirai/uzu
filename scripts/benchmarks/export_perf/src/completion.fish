function __export_perf_complete
    set --local found (env _EXPORT_PERF_COMPLETE=complete_fish _TYPER_COMPLETE_ARGS=(commandline -cp) export_perf)
    or __fish_complete_path (commandline -ct)
    string join \n -- $found
end

complete --command export_perf --no-files --keep-order --arguments "(__export_perf_complete)"
