function __prun_complete
    set --local tokens (commandline -opc)[2..]
    set --local prefix
    while set --query tokens[1]
        switch $tokens[1]
            case --on --user --workspace --start-timeout -e --env
                set --query tokens[2]; or break
                set --erase tokens[1..2]
                continue
            case '--on=*' '--user=*' '--workspace=*' --no-workspace '--start-timeout=*' --no-start-timeout --background -b '--env=*'
            case --
                set --erase tokens[1]
                set --local command $prefix (string escape -- $tokens) (commandline -ct)
                complete -C "$command"
                return
            case cargo
                set prefix cargo
            case '*'
                break
        end
        set --erase tokens[1]
    end
    env _PRUN_COMPLETE=complete_fish _TYPER_COMPLETE_ARGS=(commandline -cp) prun
    or __fish_complete_path (commandline -ct)
end

complete --command prun --no-files --keep-order --arguments "(__prun_complete)"
