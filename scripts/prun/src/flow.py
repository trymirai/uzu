import hashlib
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from codecs import getincrementaldecoder
from contextlib import nullcontext, suppress
from datetime import UTC, datetime
from multiprocessing import parent_process
from pathlib import Path
from selectors import EVENT_READ, BaseSelector, DefaultSelector
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import UUID

from prefect import Flow, flow
from prefect.client.orchestration import SyncPrefectClient, get_client
from prefect.client.schemas.actions import LogCreate
from prefect.client.schemas.filters import LogFilter, LogFilterFlowRunId, LogFilterLevel
from prefect.context import FlowRunContext
from prefect.exceptions import Abort
from prefect.states import Cancelling, Completed, Failed, State
from prefect.utilities.urls import url_for
from prefect_gcp.cloud_storage import GcsBucket
from prun.bundle import Bundle, storage_block
from prun.nix_path_hack import add_nix_to_path
from prun.source import pack, root
from prun.storage import Storage
from prun.transfer import copy, receive, remote_path, send, transfer
from prun.workspace import component, inside, workdir, workspaces

# Only command output at this level, so late arrivals from Prefect's batched logger can't shift our offset.
OUTPUT = logging.INFO + 1


def relay(client: SyncPrefectClient, run_id: UUID, pipes: BaseSelector, timeout: float) -> bool:
    """Send both pipes in chunks, including partial lines, before the run becomes final."""
    ready = pipes.select(timeout)
    logs = []
    for key, _ in ready:
        if key.data is None:
            raise Abort("Prefect bundle launcher exited")
        name, decoder = key.data
        chunk = os.read(key.fd, 16384)
        if not chunk:
            pipes.unregister(key.fd)
        if text := decoder.decode(chunk, final=not chunk):
            logs.append(
                LogCreate(
                    name=f"prun.{name}",
                    level=OUTPUT,
                    message=text,
                    timestamp=datetime.now(UTC),
                    flow_run_id=run_id,
                )
            )
    if logs:
        client.create_logs(logs)
    return bool(ready)


def execute(client: SyncPrefectClient, run_id: UUID, cwd: Path, command: list[str]) -> int:
    with (
        DefaultSelector() as pipes,
        subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, process_group=0
        ) as process,
    ):
        try:
            # Prefect can cancel the bundle launcher and leave its spawned flow alive.
            # Its sentinel wakes us even if the command is silent or closed both pipes.
            if parent := parent_process():
                pipes.register(parent.sentinel, EVENT_READ)
            for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
                assert stream is not None
                decoder = getincrementaldecoder("utf-8")(errors="replace")
                pipes.register(stream, EVENT_READ, (name, decoder))

            while (code := process.poll()) is None:
                relay(client, run_id, pipes, 0.25)
        finally:
            # Descendants may still hold the pipes open after the command exits.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        while relay(client, run_id, pipes, 0):
            pass
        return code if code >= 0 else 128 - code


def context() -> FlowRunContext:
    current = FlowRunContext.get()
    assert current is not None and current.flow_run is not None
    return current


def remote_storage() -> Storage:
    return Storage(cast(GcsBucket, context().result_store.result_storage))


def command_state(directory: Path, command: list[str]) -> State:
    with get_client(sync_client=True) as client:
        code = execute(client, context().flow_run.id, directory, command)
    if code:
        return Failed(name=f"Exit {code}", message=f"Command exited with status {code}")
    return Completed()


# Enter Nix using only the clean NAR, never the workspace's potentially huge target/.
# The sender is already Git-filtered. Protect ignored files only on the receiver,
# and compare contents so restoring the NAR doesn't invalidate incremental builds.
SYNC = """
rsync -rlpc --delete-after --filter=':r- .gitignore' --exclude=.git --exclude=.jj --exclude=.direnv "$1/" ./
mkdir -p -- "$2"
cd -- "$2"
shift 2
exec env "$@"
"""


@flow(name="prun", persist_result=False)
def command_flow(nar_hash: str, cwd: str, command: list[str], user: str, workspace: str | None) -> State:
    add_nix_to_path()
    archive = remote_storage().read_archive(nar_hash)
    if hashlib.sha256(archive).hexdigest() != nar_hash:
        raise RuntimeError("Source archive hash mismatch")
    with TemporaryDirectory() as temporary:
        checkout = Path(temporary).resolve() / "source"
        subprocess.run(["nix-store", "--restore", checkout], input=archive, check=True)
        develop = ["nix", "develop", f"path:{checkout}", "--command"]
        if workspace is None:
            directory = inside(checkout, Path(cwd))
            directory.mkdir(parents=True, exist_ok=True)
            return command_state(directory, [*develop, "env", *command])
        with workdir(user, workspace) as directory:
            return command_state(directory, [*develop, "bash", "-ec", SYNC, "prun", str(checkout), cwd, *command])


@flow(name="prun-workspace", persist_result=False)
def workspace_flow(user: str, remove: str | None) -> State:
    if remove is not None:
        with workdir(user, remove, create=False) as directory:
            shutil.rmtree(directory)
        return Completed()

    parent = workspaces(user)
    if not parent.exists():
        return Completed()
    names = sorted(entry.name for entry in parent.iterdir() if not entry.is_symlink() and entry.is_dir())
    return command_state(parent, ["du", "-sh", "--", *names]) if names else Completed()


@flow(name="prun-cp", persist_result=False)
def copy_flow(
    user: str,
    workspace: str | None,
    cwd: str,
    source: str | None,
    destination: str | None,
    key: str | None,
    generation: int | None = None,
) -> None:
    # An absent endpoint is local to the client, and never sent to the worker.
    writing = destination is not None and not Path(destination).is_absolute()
    directory = workdir(user, workspace, create=writing) if workspace else nullcontext(None)
    with directory as checkout:
        if writing and checkout is not None:
            inside(checkout, Path(cwd)).mkdir(parents=True, exist_ok=True)
        if source is None:
            assert destination is not None and key is not None
            with remote_storage().blob(key).open("rb") as stream:
                receive(stream, remote_path(checkout, cwd, destination))
        elif destination is None:
            assert key is not None and generation is not None
            with remote_storage().blob(key).open("wb", if_generation_match=generation) as stream:
                send(remote_path(checkout, cwd, source), stream)
        else:
            copy(remote_path(checkout, cwd, source), remote_path(checkout, cwd, destination))


@flow(name="prun-cargo", persist_result=False)
def binary_flow(
    user: str, workspace: str | None, cwd: str, key: str, name: str, args: list[str], env: list[str]
) -> State:
    with TemporaryDirectory() as temporary, workdir(user, workspace) as checkout:
        executable = Path(temporary) / component(name)
        remote_storage().blob(key).download_to_filename(str(executable))
        executable.chmod(0o700)
        directory = inside(checkout, Path(cwd))
        directory.mkdir(parents=True, exist_ok=True)
        return command_state(directory, ["env", *env, str(executable), *args])


def watch(client: SyncPrefectClient, run_id: UUID, start_timeout: int | None) -> int:
    deadline = time.monotonic() + start_timeout if start_timeout is not None else None
    output = LogFilter(flow_run_id=LogFilterFlowRunId(any_=[run_id]), level=LogFilterLevel(ge_=OUTPUT, le_=OUTPUT))
    offset = 0
    while True:
        state = client.read_flow_run(run_id).state
        if state is None or state.is_scheduled() or state.is_pending():
            remaining = deadline - time.monotonic() if deadline is not None else 1
            if remaining <= 0:
                message = f"Prefect flow did not start within {start_timeout}s"
                client.set_flow_run_state(run_id, Cancelling(message=message))
                print(f"prun: {message}, cancelling", file=sys.stderr)
                return 124
            time.sleep(min(1, remaining))
            continue
        deadline = None
        while page := client.read_logs(log_filter=output, offset=offset):
            for log in page:
                stream = sys.stdout if log.name == "prun.stdout" else sys.stderr
                stream.write(log.message)
                stream.flush()
            offset += len(page)
        if state.is_final():
            if state.is_completed():
                return 0
            if state.is_failed() and state.name and state.name.startswith("Exit "):
                return int(state.name.removeprefix("Exit "))
            print(f"prun: {state.name}: {state.message or ''}", file=sys.stderr)
            return 1
        time.sleep(1)


def pool_storage(host: str) -> Storage:
    return Storage(storage_block(host.partition("/")[0]))


def run(
    host: str, command: list[str], background: bool, user: str, workspace: str | None, *, start_timeout: int | None
) -> int:
    checkout = root()
    cwd = Path.cwd().relative_to(checkout)
    nar_hash, archive = pack(checkout)
    storage = pool_storage(host)
    # Other queued runs can share this archive. Leave its removal to the store lifecycle.
    storage.write_archive(nar_hash, archive)
    return submit(
        host,
        storage,
        command_flow,
        nar_hash,
        str(cwd),
        command,
        user,
        workspace,
        background=background,
        start_timeout=start_timeout,
    )


def run_copy(
    host: str,
    user: str,
    workspace: str | None,
    cwd: str,
    src: str | None,
    dst: str | None,
    local: Path | None,
    *,
    start_timeout: int | None,
) -> int:
    storage = pool_storage(host)
    if local is None:
        return submit(host, storage, copy_flow, user, workspace, cwd, src, dst, None, start_timeout=start_timeout)
    with transfer(storage) as key:
        blob = storage.blob(key)
        if src is None:
            with blob.open("wb") as stream:
                send(local, stream)
        else:
            # Reserve the download. If the client cancels and deletes it, a late
            # worker upload must fail instead of recreating an orphaned object.
            blob.upload_from_string(b"")
        code = submit(
            host, storage, copy_flow, user, workspace, cwd, src, dst, key, blob.generation, start_timeout=start_timeout
        )
        if code == 0 and dst is None:
            with storage.blob(key).open("rb") as stream:
                receive(stream, local)
        return code


def run_binary(
    host: str,
    user: str,
    workspace: str | None,
    binary: Path,
    args: list[str],
    env: list[str],
    *,
    start_timeout: int | None,
) -> int:
    cwd = Path.cwd().relative_to(root())
    storage = pool_storage(host)
    with transfer(storage) as key:
        storage.blob(key).upload_from_filename(str(binary))
        return submit(
            host,
            storage,
            binary_flow,
            user,
            workspace,
            str(cwd),
            key,
            binary.name,
            args,
            env,
            start_timeout=start_timeout,
        )


def submit(
    host: str, storage: Storage, flow: Flow, *arguments: Any, start_timeout: int | None, background: bool = False
) -> int:
    with get_client(sync_client=True) as client:
        bundle = Bundle(client, host, storage, flow, *arguments)
        run_id = bundle.id
        try:
            bundle.schedule()
        except BaseException:
            client.delete_flow_run(run_id)
            raise
        try:
            print(f"prun: {host} {url_for('flow-run', obj_id=run_id) or run_id}", file=sys.stderr)
            return 0 if background else watch(client, run_id, start_timeout)
        except KeyboardInterrupt:
            client.set_flow_run_state(run_id, Cancelling())
            return 130
