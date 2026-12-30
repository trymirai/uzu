import io
import os
import shutil
import tarfile
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import pytest
from prun import fleet, flow
from prun.run import app
from prun.transfer import copy, receive, remote_path
from prun.workspace import workspaces
from typer.testing import CliRunner


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Exercise client and worker together with a local file standing in for each GCS object."""
    monkeypatch.setenv("HOME", str(tmp_path))
    checkout = tmp_path.resolve() / "local"
    (checkout / "sub").mkdir(parents=True)
    monkeypatch.chdir(checkout / "sub")
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    storage = Mock()

    def blob(key: str) -> Mock:
        assert Path(key).parent == Path("store/prun")
        assert UUID(Path(key).name).version == 4
        file = bucket / Path(key).name

        def open_blob(mode: str, *, if_generation_match: int | None = None):
            if if_generation_match is not None:
                assert file.exists() and if_generation_match == 1
            return file.open(mode)

        return Mock(
            generation=1,
            open=open_blob,
            delete=file.unlink,
            upload_from_string=file.write_bytes,
            upload_from_filename=lambda source: shutil.copyfile(source, file),
            download_to_filename=lambda target: shutil.copyfile(file, target),
        )

    def submit(host, storage, remote, *args, start_timeout) -> int:
        assert host == "p/q"
        assert start_timeout == 60
        state = remote.fn(*args)
        return 0 if state is None or state.is_completed() else int(state.name.split()[1])

    storage.blob.side_effect = blob
    with (
        patch.object(fleet, "queues", return_value={"q"}),
        patch.object(flow, "root", return_value=checkout),
        patch("prun.run.root", return_value=checkout),
        patch.object(flow, "pool_storage", return_value=storage),
        patch.object(flow, "remote_storage", return_value=storage),
        patch.object(flow, "submit", side_effect=submit),
    ):
        yield storage
    assert not list(bucket.iterdir())


def cp(source: str, destination: str) -> None:
    result = CliRunner().invoke(app, ["--on", "p/q", "--user", "me", "--workspace", "repo", "cp", source, destination])
    assert result.exit_code == 0, (result.output, result.exception)


def test_copy(storage: Mock, tmp_path: Path) -> None:
    data = os.urandom(100_000)
    Path("input").write_bytes(data)
    Path("input").chmod(0o755)
    cp("input", "remote:.")
    folder = workspaces("me") / "repo/sub"
    assert (folder / "input").read_bytes() == data
    assert os.access(folder / "input", os.X_OK)
    storage.blob.reset_mock()
    cp("remote:input", "remote:../output")
    storage.blob.assert_not_called()
    cp("remote:../output", "new name")
    assert Path("new name").read_bytes() == data
    cp("remote:input", f"remote:{tmp_path}/absolute")
    cp(f"remote:{tmp_path}/absolute", ".")
    assert Path("absolute").read_bytes() == data
    cp("remote:.", "folder")
    assert Path("folder/input").read_bytes() == data


def test_local_paths_can_leave_checkout(storage: Mock, tmp_path: Path) -> None:
    (tmp_path / "input").write_bytes(b"outside")
    cp("../../input", "remote:in")
    cp("remote:in", "../../output")
    assert (tmp_path / "output").read_bytes() == b"outside"


def test_escape_rejected_before_upload(storage: Mock) -> None:
    result = CliRunner().invoke(app, ["cp", "--on", "p/q", "input", "remote:../../escape"])
    assert result.exit_code == 2 and "escapes the workspace" in result.output
    storage.blob.assert_not_called()


def test_copy_boundaries(tmp_path: Path) -> None:
    workspace = tmp_path.resolve() / "workspace"
    workspace.mkdir()
    (workspace / "escape").symlink_to(tmp_path)
    for path in ["../../file", "../escape/file", "../escape"]:
        with pytest.raises(ValueError, match="escapes"):
            remote_path(workspace, "sub", path)
    with pytest.raises(ValueError):
        copy(tmp_path, workspace)
    with pytest.raises(ValueError):
        copy(tmp_path / "escape", workspace)


def test_failure_cleanup(storage: Mock) -> None:
    Path("input").write_bytes(b"unchanged")
    with patch.object(flow, "submit", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        flow.run_copy("p/q", "me", "repo", "sub", None, "output", Path("input"), start_timeout=60)
    with pytest.raises(tarfile.ReadError):
        receive(io.BytesIO(b""), Path("input"))
    assert Path("input").read_bytes() == b"unchanged"


def test_binary_only(storage: Mock) -> None:
    binary = Path("a program")
    binary.write_text('#!/bin/sh\nprintf "%s|%s|%s" "$0" "$A" "$1" > result\nexit 19\n')
    with patch.object(flow, "context") as context, patch.object(flow, "get_client"), patch.object(flow, "pack") as pack:
        context.return_value.flow_run.id = uuid4()
        assert flow.run_binary("p/q", "me", "repo", binary, ["a b"], ["A=+ $"], start_timeout=60) == 19
        pack.assert_not_called()
    folder = workspaces("me") / "repo/sub"
    path, value, arg = (folder / "result").read_text().split("|")
    assert (value, arg) == ("+ $", "a b")
    assert not Path(path).exists()
    assert not (folder / binary).exists()
