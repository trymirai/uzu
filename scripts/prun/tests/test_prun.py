import os
import subprocess
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from prefect.client.schemas.objects import FlowRun, WorkPoolStorageConfiguration
from prefect.exceptions import Abort
from prefect.states import Completed, Crashed, Pending, Running, Scheduled
from prun import fleet, flow
from prun.complete import complete_queues
from prun.run import app
from prun.source import pack
from typer.testing import CliRunner


def test_queues() -> None:
    pool = uuid4()
    with patch("prun.fleet.get_client") as get_client:
        client = get_client.return_value.__enter__.return_value
        client.read_work_pools.return_value = [SimpleNamespace(name="macs")]
        client.request.return_value.json.return_value = [
            {"name": "one", "work_pool_id": pool, "status": "ONLINE", "tags": ["tag:queue-host-one", "tag:queue-all"]},
            {"name": "two", "work_pool_id": pool, "status": "OFFLINE", "tags": ["tag:queue-host-two"]},
        ]
        assert list(complete_queues(Mock(), "ma")) == ["macs/", "macs/all", "macs/host-one"]


def test_command_arguments() -> None:
    command = ["NAME=a b", "echo", "--on", "--help", "--start-timeout", "--", "", "$HOME", "a;b"]
    with patch.object(fleet, "queues", return_value={"q"}), patch.object(flow, "run", return_value=23) as run:
        result = CliRunner().invoke(app, ["--on", "p/q", "--user", "me", "--workspace", "repo", "--", *command])
    assert result.exit_code == 23
    run.assert_called_once_with("p/q", command, False, "me", "repo", start_timeout=60)


@pytest.mark.parametrize(
    "flags, timeout",
    [(["--start-timeout", "12"], 12), (["--no-start-timeout"], None), (["-b"], None)],
)
def test_start_timeout_flags(flags: list[str], timeout: int | None) -> None:
    with patch.object(fleet, "queues", return_value={"q"}), patch.object(flow, "run", return_value=0) as run:
        result = CliRunner().invoke(app, ["--on", "p/q", "--no-workspace", *flags, "--", "pwd"])
    assert result.exit_code == 0
    assert run.call_args.kwargs["start_timeout"] == timeout


@pytest.mark.parametrize("args", [["p", "--", "pwd"], ["p/q", "pwd"], ["p/q", "--"], ["p/offline", "--", "pwd"]])
def test_invalid_command(args: list[str]) -> None:
    with patch.object(fleet, "queues", return_value={"q"}), patch.object(flow, "run") as run:
        assert CliRunner().invoke(app, ["--on", *args]).exit_code == 2
    run.assert_not_called()


def test_remote_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    checkout = tmp_path / "repo"
    subprocess.run(["git", "init", "--quiet", checkout], check=True)
    directory = checkout / "nested path"
    directory.mkdir()
    (directory / "data").write_text("original")
    digest, archive = pack(checkout)

    # Only stub the dev shell. Restore the NAR, execute env and relay the actual subprocess's pipes.
    nix = tmp_path / "nix"
    nix.write_text(
        '#!/bin/sh\nset -eu\ntest "$1" = develop\ntest "$2" = "path:$(dirname "$PWD")"\n'
        'test "$3" = --command\nshift 3\nexec "$@"\n'
    )
    nix.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    run_id = uuid4()
    with (
        patch.object(flow, "Storage") as storage,
        patch.object(flow, "FlowRunContext") as context,
        patch.object(flow, "get_client") as get_client,
    ):
        storage.return_value.read_archive.return_value = archive
        context.get.return_value.flow_run.id = run_id
        client = get_client.return_value.__enter__.return_value
        command = ["V= + edit", "sh", "-c", 'printf %s "$V" >> data; cat data; printf "error\\n" >&2; exit 37']
        state = flow.command_flow.fn(digest, directory.name, command, "me", None)
        storage.return_value.read_archive.assert_called_once_with(digest)
        storage.return_value.blob.assert_not_called()

    assert state.is_failed()
    assert (directory / "data").read_text() == "original"
    logs = [log for call in client.create_logs.call_args_list for log in call.args[0]]
    assert all(log.flow_run_id == run_id and log.level == flow.OUTPUT for log in logs)
    client.read_flow_run.side_effect = [SimpleNamespace(state=Running()), SimpleNamespace(state=state)]
    client.read_logs.side_effect = [[logs[0]], [], logs[1:], []]
    with patch.object(flow.time, "sleep"):
        assert flow.watch(client, run_id, 60) == 37
    assert capsys.readouterr() == ("original + edit", "error\n")
    assert [call.kwargs["offset"] for call in client.read_logs.call_args_list] == [0, 1, 1, len(logs)]


@pytest.mark.parametrize("redirect", ["", ">/dev/null 2>&1"])
def test_launcher_exit_stops_command(tmp_path: Path, redirect: str) -> None:
    # A spawned process sees EOF on its parent sentinel when the launcher dies.
    sentinel, launcher = Pipe(duplex=False)
    client = Mock()
    client.create_logs.side_effect = lambda logs: launcher.close()
    with (
        sentinel,
        launcher,
        patch.object(flow, "parent_process", return_value=SimpleNamespace(sentinel=sentinel.fileno())),
        pytest.raises(Abort, match="launcher exited"),
    ):
        flow.execute(client, uuid4(), tmp_path, ["sh", "-c", f"echo $$; exec sleep 5 {redirect}"])
    pid = int(client.create_logs.call_args.args[0][0].message)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_command_exit_with_inherited_pipes(tmp_path: Path) -> None:
    client = Mock()
    command = ["sh", "-c", "(sleep 2; echo leaked) & printf done; exit 37"]
    assert flow.execute(client, uuid4(), tmp_path, command) == 37
    assert "".join(log.message for call in client.create_logs.call_args_list for log in call.args[0]) == "done"


def test_corrupt_archive_rejected() -> None:
    with patch.object(flow, "remote_storage") as storage:
        storage.return_value.read_archive.return_value = b"corrupt"
        with pytest.raises(RuntimeError, match="Source archive hash mismatch"):
            flow.command_flow.fn("hash", ".", ["pwd"], "me", "repo")
        storage.return_value.blob.assert_not_called()


@pytest.mark.parametrize("waiting", [Scheduled(), Scheduled(name="Late"), Pending()])
def test_start_timeout(waiting, capsys: pytest.CaptureFixture) -> None:
    run_id = uuid4()
    client = Mock()
    client.read_flow_run.return_value.state = waiting
    with patch.object(flow, "time") as clock:
        clock.monotonic.side_effect = [100, 100, 101.75, 102]
        assert flow.watch(client, run_id, 2) == 124
        assert [call.args[0] for call in clock.sleep.call_args_list] == [1, 0.25]
    client.set_flow_run_state.assert_called_once()
    cancelled, state = client.set_flow_run_state.call_args.args
    assert cancelled == run_id and state.is_cancelling()
    assert "did not start within 2s" in capsys.readouterr().err
    client.read_logs.assert_not_called()


@pytest.mark.parametrize(
    "timeout,states,code",
    [
        (1, [Scheduled(), Running(), Running(), Completed()], 0),
        (1, [Scheduled(), Completed()], 0),
        (1, [Scheduled(), Crashed(message="worker lost")], 1),
        (None, [Scheduled(), Scheduled(name="Late"), Pending(), Completed()], 0),
    ],
)
def test_watch_past_deadline(timeout: int | None, states, code: int) -> None:
    client = Mock()
    client.read_flow_run.side_effect = [SimpleNamespace(state=state) for state in states]
    client.read_logs.return_value = []
    with patch.object(flow, "time") as clock:
        clock.monotonic.side_effect = lambda: clock.sleep.call_count * 120
        assert flow.watch(client, uuid4(), timeout) == code
    client.set_flow_run_state.assert_not_called()


@pytest.mark.parametrize("mode", ["background", "interrupt", "upload_failure"])
def test_submission(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "nested"
    directory.mkdir()
    monkeypatch.chdir(directory)
    steps = WorkPoolStorageConfiguration(
        bundle_execution_step={"execute": {"bucket": "test"}},
        bundle_upload_step={"upload": {"bucket": "test"}},
    )
    with (
        patch.object(flow, "root", return_value=tmp_path),
        patch.object(flow, "pack", return_value=("hash", b"archive")),
        patch.object(flow, "storage_block"),
        patch.object(flow, "Storage") as storage,
        patch.object(flow, "get_client") as get_client,
        patch("prun.bundle.configuration", return_value=steps),
        patch("prun.bundle.create_bundle_for_flow_run", return_value={"bundle": "payload"}),
        patch.object(flow, "watch", side_effect=KeyboardInterrupt) as watch,
    ):
        storage.return_value.block = None
        client = get_client.return_value.__enter__.return_value
        run = client.create_flow_run.return_value = FlowRun(flow_id=uuid4())
        if mode == "upload_failure":
            storage.return_value.write_bundle.side_effect = OSError("failed upload")
            with pytest.raises(OSError, match="failed upload"):
                flow.run("p/q", ["pwd"], True, "me", "repo", start_timeout=None)
            storage.return_value.blob.assert_not_called()
            client.delete_flow_run.assert_called_once_with(run.id)
            client.set_flow_run_state.assert_not_called()
            return
        background = mode == "background"
        code = flow.run("p/q", ["pwd"], background, "me", "repo", start_timeout=None if background else 60)
        request = client.create_flow_run.call_args.kwargs
        assert (request["work_pool_name"], request["work_queue_name"]) == ("p", "q")
        assert request["parameters"] == {
            "nar_hash": "hash",
            "cwd": "nested",
            "command": ["pwd"],
            "user": "me",
            "workspace": "repo",
        }
        assert request["state"].is_pending()
        storage.return_value.write_archive.assert_called_once_with("hash", b"archive")
        storage.return_value.blob.assert_not_called()
        bucket, key, bundle = storage.return_value.write_bundle.call_args.args
        assert (bucket, bundle) == ("test", "payload")
        assert key in request["job_variables"]["command"]
        client.delete_flow_run.assert_not_called()
        states = [(call.args[0], call.args[1].name) for call in client.set_flow_run_state.call_args_list]
        if mode == "background":
            assert code == 0
            watch.assert_not_called()
            assert states == [(run.id, "Scheduled")]
        else:
            assert code == 130
            watch.assert_called_once_with(client, run.id, 60)
            assert states == [(run.id, "Scheduled"), (run.id, "Cancelling")]
