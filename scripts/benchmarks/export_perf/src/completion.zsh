#compdef export_perf

_export_perf() {
  eval "$(env _TYPER_COMPLETE_ARGS="${words[1,$CURRENT]}" _EXPORT_PERF_COMPLETE=complete_zsh export_perf)"
}

# Loaded from the function path, this file is the first completion itself; sourced, it only registers.
if [[ $zsh_eval_context[-1] == loadautofunc ]]; then
  _export_perf "$@"
else
  compdef _export_perf export_perf
fi
