import fcntl
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def default_name(root: Path) -> str:
    home = Path.home().resolve()
    path = root.relative_to(home) if root.is_relative_to(home) else root

    def encode(part: str) -> str:
        # LLVM ar treats % in output paths as a temporary-name placeholder.
        # Reserve -- for separators while preserving ordinary hyphenated names.
        unsafe = rb"^-|-$|-(?=-)|[^a-zA-Z0-9._-]"
        return re.sub(unsafe, lambda m: b"~" + m[0].hex().encode(), os.fsencode(part)).decode()

    return "--".join(map(encode, path.parts)) or "home"


def component(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or not name.isprintable():
        raise ValueError(f"Invalid prun path component: {name!r}")
    return name


def workspaces(user: str) -> Path:
    directory = Path.home() / ".cache" / "prun" / component(user)
    if directory.is_symlink():
        raise ValueError(f"Refusing symlink at {directory}")
    return directory


def inside(root: Path, path: Path) -> Path:
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{path} escapes the workspace")
    return resolved


@contextmanager
def workdir(user: str, name: str | None, *, create: bool = True) -> Iterator[Path]:
    if name is None:
        with TemporaryDirectory() as temporary:
            yield Path(temporary).resolve()
        return

    directory = workspaces(user) / component(name)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    # Serialize sync, execution, copy and removal on the same worker. A waiter
    # may still hold the old directory after a concurrent workspace remove.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not os.path.samestat(os.fstat(fd), directory.lstat()):
            raise RuntimeError(f"Workspace {name!r} was replaced")
        yield directory.resolve()
    finally:
        os.close(fd)
