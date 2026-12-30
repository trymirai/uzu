from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from prefect.client.schemas.objects import FlowRun, WorkPool, WorkQueue, WorkQueueStatus
from prefect.exceptions import ObjectNotFound
from prefect.states import StateType
from prun import status
from prun.run import app
from typer.testing import CliRunner

FLOW = uuid4()


def run(queue: str, state: StateType, name: str, worker: str | None = None, **times) -> FlowRun:
    return FlowRun(
        flow_id=FLOW,
        name=name,
        work_queue_name=queue,
        state_type=state,
        state_name=state.value.title(),
        labels={"prefect.worker.name": worker} if worker else {},
        **times,
    )


@pytest.fixture
def client():
    pool = WorkPool(name="pool", type="process")

    def worker(name: str, *queues: str, online: bool = True) -> dict:
        return {
            "work_pool_id": pool.id,
            "name": f"{name}-worker",
            "status": "ONLINE" if online else "OFFLINE",
            "tags": [f"tag:queue-{q}" for q in (*queues, f"host-{name}")] + ["tag:chip-m5", "tag:ram-64gb"],
        }

    with patch.object(status, "get_client") as get_client:
        client = get_client.return_value.__enter__.return_value
        client.read_work_pool.return_value = pool
        client.request.return_value.json.return_value = [
            worker("one", "bench-one", "shared"),
            worker("two", "bench-two", "shared"),
            worker("old", "shared", online=False),
        ]
        client.read_work_queues.return_value = [
            WorkQueue(name=name, work_pool_id=pool.id, status=state)
            for name, state in [
                ("bench-one", WorkQueueStatus.NOT_READY),
                ("bench-two", WorkQueueStatus.READY),
                ("shared", WorkQueueStatus.READY),
                ("paused", WorkQueueStatus.PAUSED),
            ]
        ]
        client.read_flow_runs.return_value = []
        client.read_flows.return_value = [SimpleNamespace(id=FLOW, name="example")]
        yield client


def invoke(*args: str) -> str:
    result = CliRunner().invoke(app, list(args), env={"COLUMNS": "180"})
    assert result.exit_code == 0, (result.output, result.exception)
    return " ".join(result.stdout.split())


def test_status_across_queues(client: Mock) -> None:
    now = datetime.now(UTC)
    client.read_flow_runs.return_value = [
        run("shared", StateType.RUNNING, "build [test]", "one-worker", start_time=now - timedelta(minutes=5)),
        run("shared", StateType.RUNNING, "old job", "old-worker"),
        run("bench-one", StateType.SCHEDULED, "late", next_scheduled_start_time=now - timedelta(minutes=1)),
        run("bench-one", StateType.SCHEDULED, "future", next_scheduled_start_time=now + timedelta(days=1)),
    ]
    output = invoke("status", "pool/bench-*")
    assert "bench-one NOT_READY 1 0 0/1 one" in output
    assert "bench-two READY 0 0 1/1 two" in output
    assert "one m5 64gb Running 5m shared example / build [test]" in output
    assert "two m5 64gb idle" in output
    assert "old job" not in output and "paused" not in output
    filters = client.read_flow_runs.call_args.kwargs
    assert filters["work_pool_filter"].id.any_ == [client.read_work_pool.return_value.id]
    assert set(filters["flow_run_filter"].state.type.any_) == {
        StateType.SCHEDULED,
        StateType.PENDING,
        StateType.RUNNING,
        StateType.CANCELLING,
    }
    assert client.request.call_args.args == ("POST", "/work_pools/{work_pool_name}/workers/filter")
    client.create_flow_run.assert_not_called()


def test_pool_status(client: Mock) -> None:
    client.read_flow_runs.return_value = [
        run("shared", StateType.RUNNING, "old job", "old-worker"),
        run("bench-two", StateType.CANCELLING, "stopping", "two-worker"),
    ]
    output = invoke("--on", "pool", "status")
    assert "paused PAUSED 0 0 - -" in output
    assert "host-one UNKNOWN 0 0 1/1 one" in output
    assert "shared READY 0 1 1/2 one, two" in output
    assert "old-worker (offline)" in output
    assert "host-old" not in output
    assert output.count("example / stopping") == 1
    assert "two m5 64gb Cancelling" in output


def test_pending_does_not_guess_a_worker(client: Mock) -> None:
    client.read_flow_runs.return_value = [run("shared", StateType.PENDING, "starting")]
    output = invoke("status", "--on", "pool/bench-one")
    assert "one m5 64gb unknown" in output
    assert "? Pending - shared example / starting" in output
    assert "two" not in output


def test_worker_without_queue_tags(client: Mock) -> None:
    client.request.return_value.json.return_value = [
        {"name": "untagged", "work_pool_id": client.read_work_pool.return_value.id, "status": "ONLINE"}
    ]
    assert "untagged idle" in invoke("status", "pool")
    assert "untagged" not in invoke("status", "pool/shared")
    client.read_flow_runs.return_value = [run("shared", StateType.RUNNING, "test", "untagged")]
    assert "untagged Running" in invoke("status", "pool/shared")


def test_all_pages_of_backlog(client: Mock) -> None:
    queued = [run("bench-one", StateType.SCHEDULED, str(i)) for i in range(101)]
    client.read_flow_runs.side_effect = lambda offset, limit, **_: queued[offset : offset + limit]
    assert "bench-one NOT_READY 101 0 1/1" in invoke("status", "pool/bench-one")
    assert client.read_flow_runs.call_count == 2
    client.read_flows.assert_not_called()


@pytest.mark.parametrize(
    "targets",
    [
        ["pool/bench-{one,two}", "!pool/bench-two"],
        ["pool/bench-*,!bench-t*"],
        ["pool", "bench-[o]??"],
        ["pool/bench-one,pool/bench-two", "!bench-two"],
    ],
)
def test_patterns(client: Mock, targets: list[str]) -> None:
    output = invoke("status", *targets)
    assert "bench-one" in output
    assert "bench-two" not in output


@pytest.mark.parametrize(
    "targets",
    [[], ["/queue"], ["*/queue"], ["pool/a/b"], ["pool/bench-*", "other/shared"], ["pool/no*"], ["pool/*", "!xyz"]],
)
def test_invalid_status(client: Mock, targets: list[str]) -> None:
    result = CliRunner().invoke(app, ["status", *targets])
    assert result.exit_code == 2, (result.output, result.exception)
    client.read_flow_runs.assert_not_called()


def test_missing_pool(client: Mock) -> None:
    client.read_work_pool.side_effect = ObjectNotFound(Exception())
    result = CliRunner().invoke(app, ["status", "missing"])
    assert result.exit_code == 2 and "No such work pool" in result.output
