import shutil
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from uuid import uuid4

from google.api_core.exceptions import NotFound
from prun.storage import Storage
from prun.workspace import inside


@contextmanager
def transfer(storage: Storage) -> Iterator[str]:
    key = f"store/prun/{uuid4()}"
    try:
        yield key
    finally:
        with suppress(NotFound):
            storage.blob(key).delete()


def remote_path(root: Path | None, cwd: str, name: str) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    if root is None:
        raise ValueError("Relative remote paths need a workspace")
    return inside(root, Path(cwd) / path)


def send(source: Path, stream: BinaryIO) -> None:
    # Preserve the basename and executable bits, and stream directories too.
    source = source.resolve(strict=True)
    if not source.name:
        raise ValueError("Cannot copy the filesystem root")
    with tarfile.open(fileobj=stream, mode="w|") as archive:
        archive.add(source, arcname=source.name)


def receive(stream: BinaryIO, destination: Path) -> None:
    # A failed download must leave any previous file intact. Extract into a
    # fresh directory so the archive cannot follow existing destination links.
    parent = destination if destination.is_dir() else destination.parent
    with TemporaryDirectory(dir=parent) as temporary:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            archive.extractall(temporary, filter="data")
        (entry,) = Path(temporary).iterdir()
        entry.replace(destination / entry.name if destination.is_dir() else destination)


def copy(source: Path, destination: Path) -> None:
    if destination.is_dir():
        destination /= source.name
        if destination.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink: {destination}")
    if source.is_dir():
        if destination.resolve().is_relative_to(source.resolve()):
            raise ValueError("Cannot copy a directory into itself")
        shutil.copytree(source, destination, symlinks=True)
    else:
        shutil.copyfile(source, destination)
        shutil.copystat(source, destination)
