#compdef prun

_prun() {
  local -i i=2 cargo=0
  while (( i < CURRENT )); do
    case $words[i] in
      --on|--user|--workspace|--start-timeout|-e|--env) (( i += 2 )); continue ;;
      --on=*|--user=*|--workspace=*|--no-workspace|--start-timeout=*|--no-start-timeout|--background|-b|--env=*) ;;
      --) (( i += 1 )); break ;;
      cargo) cargo=1 ;;
      *) break ;;
    esac
    (( i += 1 ))
  done
  if (( i <= CURRENT )) && [[ $words[i-1] == -- ]]; then
    if (( ! cargo )); then
      while (( i < CURRENT )) && [[ $words[i] =~ '^[a-zA-Z_][a-zA-Z0-9_]*=' ]]; do
        (( i += 1 ))
      done
    fi
    shift "$(( i - 1 ))" words
    (( CURRENT -= i - 1 ))
    if (( cargo )); then
      words=(cargo "${words[@]}")
      (( CURRENT += 1 ))
    fi
    _normal
  else
    eval "$(env _TYPER_COMPLETE_ARGS="${words[1,$CURRENT]}" _PRUN_COMPLETE=complete_zsh prun)"
  fi
}

if [[ $zsh_eval_context[-1] == loadautofunc ]]; then
  _prun "$@"
else
  compdef _prun prun
fi
