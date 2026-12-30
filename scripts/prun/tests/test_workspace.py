import os
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from prun import fleet, flow
from prun.run import app
from prun.source import pack
from prun.workspace import default_name, workdir, workspaces
from typer.testing import CliRunner


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path.resolve()


def test_persistent_sync(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout = home / "checkout"
    subprocess.run(["git", "init", "--quiet", checkout], check=True)
    (checkout / ".gitignore").write_text("/target/\n*.lock\n")
    nested = checkout / "nested path"
    nested.mkdir()
    (nested / ".gitignore").write_text("build/\n")
    (nested / "data").write_text("same")
    (checkout / "old").write_text("old")
    (checkout / "tracked.lock").write_text("tracked")
    subprocess.run(["git", "-C", checkout, "add", "-f", "tracked.lock"], check=True)
    nix = home / "nix"
    nix.write_text(
        '#!/bin/sh\nset -eu\ntest "$1" = develop\ntest "$2" != "path:$PWD"\ntest "$3" = --command\nshift 3\nexec "$@"\n'
    )
    nix.chmod(0o755)
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    workspace = workspaces("me") / "repo"
    with (
        patch.object(flow, "remote_storage") as storage,
        patch.object(flow, "context"),
        patch.object(flow, "get_client"),
    ):

        def run(script: str) -> None:
            digest, archive = pack(checkout)
            storage.return_value.read_archive.return_value = archive
            command = ["VALUE=a b", "sh", "-ec", script]
            assert flow.command_flow.fn(digest, nested.name, command, "me", "repo").is_completed()

        run('mkdir -p ../target build; echo saved > ../target/cache; touch build/out; echo "$VALUE" > generated')
        assert (workspace / nested.name / "generated").read_text() == "a b\n"
        stable = workspace / nested.name / "data"
        os.utime(stable, (12345, 12345))
        (checkout / "old").unlink()
        (checkout / "new").write_text("new")
        (workspace / "tracked.lock").write_text("changed remotely")
        run('test "$(cat ../target/cache)" = saved; test -f build/out; test ! -f generated')
        assert not (workspace / "old").exists()
        assert (workspace / "new").read_text() == "new"
        assert (workspace / "tracked.lock").read_text() == "tracked"
        assert stable.stat().st_mtime == 12345


def test_workspace_management(home: Path) -> None:
    for user, name in [("me", "one"), ("me", "two"), ("other", "three")]:
        with workdir(user, name) as directory:
            assert directory == home / ".cache/prun" / user / name
            (directory / "target").mkdir()
    with patch.object(flow, "context") as context, patch.object(flow, "get_client") as get_client:
        context.return_value.flow_run.id = uuid4()
        client = get_client.return_value.__enter__.return_value
        assert flow.workspace_flow.fn("me", None).is_completed()
        text = "".join(log.message for call in client.create_logs.call_args_list for log in call.args[0])
        assert [line.split()[1] for line in text.splitlines()] == ["one", "two"]
    assert flow.workspace_flow.fn("me", "one").is_completed()
    assert not (workspaces("me") / "one").exists()
    assert (workspaces("me") / "two/target").is_dir()
    assert (workspaces("other") / "three/target").is_dir()
    (workspaces("me") / "link").symlink_to(workspaces("other"))
    with pytest.raises(OSError):
        flow.workspace_flow.fn("me", "link")
    assert (workspaces("other") / "three/target").is_dir()


def test_workspace_names(home: Path) -> None:
    assert default_name(home / "src/uzu") == "src--uzu"
    assert default_name(home / "src/uzu-review-1") == "src--uzu-review-1"
    paths = ["src/uzu", "src--uzu", "src-/uzu", "src/-uzu", "src---uzu", "src%2Fuzu", "src/the repo", "src/the~20repo"]
    names = {default_name(home / path) for path in paths}
    assert len(names) == len(paths)
    assert all("%" not in name and "/" not in name for name in names)


def test_options(home: Path) -> None:
    checkout = home / "src/uzu"
    with (
        patch("prun.run.root", return_value=checkout),
        patch("prun.run.getpass.getuser", return_value="local"),
        patch.object(fleet, "queues", return_value={"q"}),
        patch.object(flow, "run", return_value=0) as run,
        patch.object(flow, "submit", return_value=0) as submit,
        patch.object(flow, "pool_storage", return_value=Mock()),
    ):

        def invoke(*args: str) -> None:
            result = CliRunner().invoke(app, ["--on", "p/q", *args])
            assert result.exit_code == 0, (result.output, result.exception)

        invoke("--", "pwd")
        run.assert_called_with("p/q", ["pwd"], False, "local", default_name(checkout), start_timeout=60)
        invoke("--no-workspace", "--", "pwd")
        run.assert_called_with("p/q", ["pwd"], False, "local", None, start_timeout=60)
        invoke("workspace", "remove")
        assert submit.call_args.args[2:] == (flow.workspace_flow, "local", default_name(checkout))
        invoke("workspace", "remove", "other", "--start-timeout=15")
        assert submit.call_args.args[2:] == (flow.workspace_flow, "local", "other")
        assert submit.call_args.kwargs["start_timeout"] == 15
        invoke("--user", "other", "workspace", "list", "--no-start-timeout")
        assert submit.call_args.args[2:] == (flow.workspace_flow, "other", None)
        assert submit.call_args.kwargs["start_timeout"] is None


@pytest.mark.parametrize(
    "args",
    [
        ["--workspace", "..", "--", "pwd"],
        ["--user", "/tmp", "--", "pwd"],
        ["--workspace", "a", "--no-workspace", "--", "pwd"],
        ["--start-timeout", "0", "--", "pwd"],
        ["--start-timeout", "-1", "--", "pwd"],
        ["--start-timeout", "30", "--no-start-timeout", "--", "pwd"],
        ["--background", "--start-timeout=10", "--", "pwd"],
        ["--no-workspace", "workspace", "remove"],
        ["workspace", "remove", "../other"],
        ["--workspace", "one", "workspace", "remove", "two"],
        ["cp", "a", "b"],
        ["cp", "remote:", "b"],
        ["--no-workspace", "cp", "a", "remote:b"],
        ["-b", "cp", "remote:a", "b"],
        ["-b", "cargo", "--", "run"],
        ["cargo", "test"],
        ["cargo", "run", "--", "arg"],
        ["cargo", "--"],
    ],
)
def test_usage_errors(args: list[str]) -> None:
    with patch.object(fleet, "queues", return_value={"q"}), patch.object(flow, "pool_storage") as storage:
        assert CliRunner().invoke(app, ["--on", "p/q", *args]).exit_code == 2
        storage.assert_not_called()
