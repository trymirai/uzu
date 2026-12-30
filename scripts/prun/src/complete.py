import os
import re
import shlex
import signal
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import redirect_stdout, suppress

import typer
from typer._completion_classes import FishComplete, ZshComplete

TIMEOUT = 5


# Not an Exception, which network retries would catch.
class Expired(BaseException):
    pass


# Click's CompletionItem(type="file"), in the strings Typer's callbacks are limited to.
class Files(str):
    __slots__ = ()


class Prefix(str):
    """Complete a prefix without adding a space before the rest of the word."""

    __slots__ = ()


class OrderedZshComplete(ZshComplete):
    def complete(self) -> str:
        items = self.get_completions(*self.get_completion_args())
        replies = ["_files"] if any(isinstance(item.value, Files) for item in items) else []
        prefixes = [item.value for item in items if isinstance(item.value, Prefix)]
        if prefixes:
            replies.append(f"compadd -S '' -- {shlex.join(prefixes)}")
        items = [item for item in items if not isinstance(item.value, (Files, Prefix))]
        if items:
            values = [item.value for item in items]
            width = max(map(len, values))
            shown = [f"{item.value:<{width}}  -- {item.help}" if item.help else item.value for item in items]
            rows = "-l " if shown != values else ""
            # -V keeps the order; zsh sorts the group that Typer's own reply makes.
            arrays = f"values=({shlex.join(values)}) shown=({shlex.join(shown)})"
            replies.append(f"local -a {arrays}; compadd -V {shlex.quote(self.prog_name)} {rows}-d shown -a values")
        return "; ".join(replies)


class SingleCallFishComplete(FishComplete):
    def complete(self) -> str:
        items = self.get_completions(*self.get_completion_args())
        candidates = [item for item in items if not isinstance(item.value, Files)]
        reply = "\n".join(f"{item.value}\t{item.help}" if item.help else item.value for item in candidates)
        if len(candidates) < len(items):
            # The script adds the files itself, as after Typer's own is-args.
            typer.echo(reply)
            sys.exit(1)
        return reply


def complete_pools(text: str, names: Callable[[str], Iterable[str]]) -> Iterator[str]:
    from prun import fleet

    work_pool, slash, _ = text.partition("/")
    work_pools = [work_pool] if slash else [name for name in fleet.work_pools() if name.startswith(text)]
    yield from (f"{name}/" for name in work_pools)
    if len(work_pools) == 1:
        yield from (f"{work_pools[0]}/{name}" for name in names(work_pools[0]))


def complete_queues(_: typer.Context, text: str) -> Iterator[str]:
    from prun import fleet

    yield from complete_pools(text, lambda work_pool: sorted(fleet.queues(work_pool)))


def completes(
    candidates: Callable[[typer.Context, str], Iterable[str]], prefix: str = "!?"
) -> Callable[[typer.Context, str], list[str]]:
    def expire(*_: object) -> None:
        raise Expired

    def complete(ctx: typer.Context, incomplete: str) -> list[str]:
        match = re.match(rf"(?:.*,)?(?:{prefix})", incomplete)
        head = match[0] if match else ""
        text = incomplete[len(head) :]
        found = []
        os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
        with open(os.devnull, "w") as silence, redirect_stdout(silence), suppress(Exception, Expired):
            for candidate in candidates(ctx, text):
                if candidate.startswith(text):
                    found.append(type(candidate)(head + candidate))
        signal.setitimer(signal.ITIMER_REAL, 0)
        return found

    return complete
