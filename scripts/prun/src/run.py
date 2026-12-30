import getpass
from collections.abc import Iterator
from dataclasses import dataclass
from os.path import normpath
from pathlib import Path
from typing import Annotated, Literal

import typer
from prun.complete import (
    Files,
    OrderedZshComplete,
    Prefix,
    SingleCallFishComplete,
    complete_pools,
    complete_queues,
    completes,
)
from prun.source import root
from prun.workspace import component, default_name
from typer._click.core import Command, Context
from typer._click.exceptions import UsageError
from typer._click.shell_completion import (
    CompletionItem,
    ShellComplete,
    _resolve_context,
    _resolve_incomplete,
    add_completion_class,
)
from typer.core import TyperGroup, TyperOption


class PrunGroup(TyperGroup):
    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        # Allow "workspace list --on HOST" as well as "--on HOST workspace list".
        # Nothing after -- belongs to prun, including Cargo's own --workspace.
        global_options = {flag: param for param in self.params for flag in param.opts}
        options, command = [], []
        tokens = iter(args)
        for arg in tokens:
            flag, equal, _ = arg.partition("=")
            if arg == "--":
                if not command or command[0] == "cargo":
                    ctx.meta["command"] = list(tokens)
                else:
                    command.extend([arg, *tokens])
                break
            if flag not in global_options:
                command.append(arg)
                continue
            options.append(arg)
            if not equal and not global_options[flag].is_flag:
                if (value := next(tokens, None)) is None:
                    # Keep completion of an unfinished --on at the root context.
                    return super().parse_args(ctx, options)
                options.append(value)
        return super().parse_args(ctx, options + command)


class PrunCompletion(ShellComplete):
    def get_completions(self, args: list[str], incomplete: str) -> list[CompletionItem]:
        # Keep --on= attached to each queue candidate in both shells. Pass the
        # flag through PrunGroup so it also works after a subcommand.
        if "--" not in args and incomplete.startswith("--") and "=" in incomplete:
            flag, _, value = incomplete.partition("=")
            items = super().get_completions([*args, flag], value)
            return [CompletionItem(f"{flag}={item.value}", help=item.help) for item in items]

        ctx = _resolve_context(self.cli, self.ctx_args, self.prog_name, args)
        obj, incomplete = _resolve_incomplete(ctx, args, incomplete)
        items = obj.shell_complete(ctx, incomplete)
        if isinstance(obj, TyperOption) or "--" in args:
            return items

        # Typer normally offers only flags belonging to the current command.
        root = ctx.find_root()
        if not incomplete and obj is ctx.command:
            items.extend(obj.shell_complete(ctx, "--"))
        if ctx.info_name == "status":
            if not root.params.get("on") and not ctx.params.get("targets") and "--on".startswith(incomplete):
                items.append(CompletionItem("--on", help="Prefect pool or POOL/QUEUE glob."))
            return items
        if ctx is not root and (not incomplete or incomplete.startswith("-")):
            flags = Command.shell_complete(root.command, root, incomplete or "--")
            items.extend(item for item in flags if item.value not in ("--background", "-b", "--help"))

        if "--".startswith(incomplete):
            if ctx.info_name == "cargo":
                items.insert(0, CompletionItem("--", help="Start Cargo arguments."))
            elif ctx is root and root.params.get("on"):
                items.insert(0, CompletionItem("--", help="Start the command."))

        excluded = set()
        if root.params.get("background"):
            excluded.update(("workspace", "cp", "cargo", "status", "--start-timeout"))
        if root.params.get("start_timeout") is not None:
            excluded.update(("--no-start-timeout", "--background", "-b"))
        if root.params.get("no_start_timeout"):
            excluded.add("--start-timeout")
        if root.params.get("no_workspace"):
            excluded.update(("workspace", "--workspace"))
        if root.params.get("workspace") or ctx.info_name in ("workspace", "list", "remove"):
            excluded.add("--no-workspace")
        if ctx.info_name == "remove" and ctx.params.get("name"):
            excluded.add("--workspace")
        return [item for item in items if item.value not in excluded]


class PrunZshComplete(OrderedZshComplete, PrunCompletion):
    pass


class PrunFishComplete(SingleCallFishComplete, PrunCompletion):
    pass


add_completion_class(PrunZshComplete, "zsh")
add_completion_class(PrunFishComplete, "fish")


app = typer.Typer(
    cls=PrunGroup,
    add_completion=False,
    pretty_exceptions_show_locals=False,
    invoke_without_command=True,
    no_args_is_help=True,
    subcommand_metavar="-- COMMAND [ARGS]... | COMMAND [OPTIONS]",
)
workspaces = typer.Typer(no_args_is_help=True)
app.add_typer(workspaces, name="workspace", help="Manage persistent workspaces on the selected worker.")


def show_completion(shell: Literal["zsh", "fish"] | None) -> None:
    if shell is not None:
        typer.echo(Path(__file__).with_name(f"completion.{shell}").read_text(), nl=False)
        raise typer.Exit


def checked(name: str) -> str:
    try:
        return component(name)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


@dataclass
class Options:
    on: str | None
    user: str
    workspace: str | None
    no_workspace: bool
    start_timeout: int | None

    def name(self) -> str | None:
        if self.no_workspace:
            return None
        return self.workspace or default_name(root())

    def host(self) -> str:
        from prun import fleet

        pool, _, queue = (self.on or "").partition("/")
        if not pool or not queue or "/" in queue:
            raise typer.BadParameter("Expected POOL/QUEUE", param_hint="--on")
        if queue not in fleet.queues(pool):
            raise typer.BadParameter(f"No online worker serves {self.on}", param_hint="--on")
        return f"{pool}/{queue}"


@app.callback()
def prun(
    ctx: typer.Context,
    on: Annotated[
        str | None,
        typer.Option(
            "--on",
            metavar="POOL/QUEUE",
            help="Prefect work pool and queue. Use a host queue to return to the same machine.",
            autocompletion=completes(complete_queues, prefix=""),
        ),
    ] = None,
    user: Annotated[str | None, typer.Option(help="Workspace owner. Defaults to the local username.")] = None,
    workspace: Annotated[
        str | None, typer.Option(help="Workspace name. Defaults to the repo path under HOME joined with --.")
    ] = None,
    no_workspace: Annotated[bool, typer.Option("--no-workspace", help="Use a disposable directory.")] = False,
    start_timeout: Annotated[
        int | None,
        typer.Option(
            min=1,
            metavar="SECONDS",
            help="Cancel if the Prefect flow hasn't started in time. Defaults to 60 seconds in the foreground.",
        ),
    ] = None,
    no_start_timeout: Annotated[
        bool, typer.Option("--no-start-timeout", help="Wait indefinitely for Prefect to start the flow.")
    ] = False,
    background: Annotated[
        bool, typer.Option("--background", "-b", help="Exit once scheduled, without a start timeout.")
    ] = False,
    _show_completion: Annotated[
        Literal["zsh", "fish"] | None,
        typer.Option("--show-completion", callback=show_completion, is_eager=True, help="Print shell completions."),
    ] = None,
) -> None:
    """Run a command in this directory on the fleet with prun --on POOL/QUEUE -- COMMAND [ARGS]...

    Uses the Nix dev shell. Prefix the command with NAME=VALUE to set variables.
    Output is streamed through Prefect. There is no stdin or TTY. Ctrl-C cancels the run.
    """
    if workspace is not None and no_workspace:
        raise UsageError("--workspace and --no-workspace are mutually exclusive", ctx)
    if start_timeout is not None:
        if no_start_timeout:
            raise UsageError("--start-timeout and --no-start-timeout are mutually exclusive", ctx)
        if background:
            raise UsageError("--start-timeout cannot be used with --background", ctx)
    elif not no_start_timeout and not background:
        start_timeout = 60
    options = ctx.obj = Options(
        on,
        checked(getpass.getuser() if user is None else user),
        checked(workspace) if workspace is not None else None,
        no_workspace,
        start_timeout,
    )
    if ctx.invoked_subcommand:
        if background:
            raise UsageError("--background requires -- COMMAND", ctx)
        if no_workspace and ctx.invoked_subcommand == "workspace":
            raise UsageError("Workspace management requires a workspace", ctx)
        return
    if not (command := ctx.meta.get("command")):
        raise UsageError("Expected -- COMMAND [ARGS]... or a subcommand", ctx)

    from prun.flow import run

    raise typer.Exit(
        run(options.host(), command, background, options.user, options.name(), start_timeout=start_timeout)
    )


def complete_status(ctx: typer.Context, text: str) -> Iterator[str]:
    from prun import fleet

    previous = ctx.find_root().params.get("on") or next(iter(ctx.params.get("targets") or []), None)
    if previous:
        pool = previous.partition("/")[0]
        for queue in fleet.registered_queues(pool):
            yield f"{pool}/{queue}" if "/" in text or pool.startswith(text) else queue
    else:
        yield from complete_pools(text, fleet.registered_queues)


@app.command()
def status(
    ctx: typer.Context,
    targets: Annotated[
        list[str] | None,
        typer.Argument(metavar="POOL[/QUEUE]", autocompletion=completes(complete_status)),
    ] = None,
) -> None:
    """Show queue backlogs and what is running on the hosts that serve them.

    Give a pool or queue globs in one pool, positionally or with --on.
    For example, prun status 'macs-fleet/bench-*' '!macs-fleet/bench-m1'.
    Waiting counts scheduled runs due now. Active counts pending, running, and cancelling runs
    submitted to that queue. Idle shows idle hosts out of online hosts serving it.
    A host can be busy on another queue.
    """
    from prun.status import show

    options: Options = ctx.obj
    selectors = ([options.on] if options.on is not None else []) + (targets or [])
    if not selectors:
        raise UsageError("Expected POOL or POOL/QUEUE", ctx)
    show(selectors)


@workspaces.command("list")
def list_workspaces(ctx: typer.Context) -> None:
    """List this user's workspaces and their disk usage."""
    from prun.flow import pool_storage, submit, workspace_flow

    options: Options = ctx.obj
    host = options.host()
    raise typer.Exit(
        submit(host, pool_storage(host), workspace_flow, options.user, None, start_timeout=options.start_timeout)
    )


@workspaces.command("remove")
def remove_workspace(ctx: typer.Context, name: Annotated[str | None, typer.Argument()] = None) -> None:
    """Delete NAME, defaulting to the selected workspace, including ignored files."""
    from prun.flow import pool_storage, submit, workspace_flow

    options: Options = ctx.obj
    if name is not None and options.workspace is not None:
        raise UsageError("Specify either NAME or --workspace", ctx)
    selected = checked(name) if name is not None else options.name()
    host = options.host()
    raise typer.Exit(
        submit(host, pool_storage(host), workspace_flow, options.user, selected, start_timeout=options.start_timeout)
    )


def complete_path(ctx: typer.Context, incomplete: str) -> list[str]:
    remote = Prefix("remote:/" if ctx.find_root().params.get("no_workspace") else "remote:")
    source = ctx.params.get("source")
    if incomplete.startswith("remote:") or (source and not source.startswith("remote:")):
        return [remote] if incomplete != remote else []
    return [Files(incomplete), remote]


CopyPath = Annotated[str, typer.Argument(autocompletion=complete_path)]


@app.command()
def cp(ctx: typer.Context, source: CopyPath, destination: CopyPath) -> None:
    """Copy files or directories. Prefix either or both paths with remote:.

    Remote paths are absolute or relative to this directory in the workspace.
    Use remote:. for the current directory.
    """
    from prun.flow import run_copy

    options: Options = ctx.obj
    src, dst = (path.removeprefix("remote:") if path.startswith("remote:") else None for path in (source, destination))
    if (src is None and dst is None) or src == "" or dst == "":
        raise UsageError("Specify remote:PATH for at least one endpoint", ctx)
    relative = any(path is not None and not Path(path).is_absolute() for path in (src, dst))
    if relative and options.no_workspace:
        raise UsageError("Relative remote paths need a workspace", ctx)
    cwd = Path.cwd().relative_to(root()) if relative else Path(".")
    for path in (src, dst):
        if path is not None and ".." in Path(normpath(cwd / path)).parts:
            raise UsageError(f"remote:{path} escapes the workspace", ctx)
    local = Path(source) if src is None else Path(destination) if dst is None else None
    workspace = options.name() if relative else None
    raise typer.Exit(
        run_copy(
            options.host(), options.user, workspace, str(cwd), src, dst, local, start_timeout=options.start_timeout
        )
    )


@app.command(options_metavar="[OPTIONS] -- CARGO_ARGS...", context_settings={"allow_extra_args": True})
def cargo(
    ctx: typer.Context,
    env: Annotated[list[str] | None, typer.Option("--env", "-e", help="Set NAME=VALUE on the worker.")] = None,
) -> None:
    """Build locally and run just the executable remotely. Supports cargo run, test and bench.

    prun --on POOL/QUEUE cargo -- test -p uzu-engine --lib -- test_gelu_f32
    """
    from prun.cargo import cargo as run_cargo

    options: Options = ctx.obj
    if ctx.args or not (args := ctx.meta.get("command")):
        raise UsageError("Expected cargo [OPTIONS] -- CARGO_ARGS...", ctx)
    for value in env or []:
        if "=" not in value or not value.partition("=")[0].isidentifier():
            raise typer.BadParameter("Expected NAME=VALUE", param_hint="--env")
    raise typer.Exit(
        run_cargo(options.host(), options.user, options.name(), env or [], args, start_timeout=options.start_timeout)
    )
