from collections import Counter, defaultdict
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from uuid import UUID

import typer
from prefect.client.orchestration import SyncPrefectClient, get_client
from prefect.client.schemas.filters import (
    FlowFilter,
    FlowFilterId,
    FlowRunFilter,
    FlowRunFilterState,
    FlowRunFilterStateType,
    WorkPoolFilter,
    WorkPoolFilterId,
)
from prefect.client.schemas.objects import FlowRun, WorkQueue
from prefect.exceptions import ObjectNotFound
from prefect.states import StateType
from prefect.utilities.urls import url_for
from prun.fleet import TaggedWorker, pages, read_workers
from prun.patterns import select, split
from rich.console import Console
from rich.table import Column, Table
from rich.text import Text


def selectors(targets: list[str]) -> tuple[str, list[str]]:
    pool, _, first = targets[0].partition("/")
    if not pool or pool.startswith("!") or any(c in pool for c in "*?["):
        raise typer.BadParameter("Expected a work pool name, optionally followed by /QUEUE")
    patterns = []
    for value in split(([first] if first else []) + targets[1:]):
        exclude = value.startswith("!")
        queue = value.removeprefix("!").removeprefix(f"{pool}/")
        if not queue or "/" in queue:
            raise typer.BadParameter(f"Expected a queue in {pool}, got {value!r}")
        patterns.append(("!" if exclude else "") + queue)
    return pool, patterns or ["*"]


def activity(client: SyncPrefectClient, pool_id: UUID, now: datetime) -> tuple[Counter[str], list[FlowRun]]:
    # A worker can be busy on any of its queues, even when only one was requested.
    states = [StateType.SCHEDULED, StateType.PENDING, StateType.RUNNING, StateType.CANCELLING]
    runs = pages(
        client.read_flow_runs,
        work_pool_filter=WorkPoolFilter(id=WorkPoolFilterId(any_=[pool_id])),
        flow_run_filter=FlowRunFilter(state=FlowRunFilterState(type=FlowRunFilterStateType(any_=states))),
    )
    waiting: Counter[str] = Counter()
    active = []
    for run in runs:
        if run.state_type == StateType.SCHEDULED:
            due = run.next_scheduled_start_time or run.expected_start_time
            if run.work_queue_name and (due is None or due <= now):
                waiting[run.work_queue_name] += 1
        else:
            active.append(run)
    return waiting, active


def host(worker: TaggedWorker) -> str:
    return next(iter(worker.values("queue-host")), worker.name)


def age(since: datetime | None, now: datetime) -> str:
    if since is None:
        return "-"
    seconds = max(0, int((now - since).total_seconds()))
    for unit, size in [("d", 86400), ("h", 3600), ("m", 60)]:
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def tables(
    queues: dict[str, WorkQueue],
    workers: list[TaggedWorker],
    selected: list[str],
    waiting: Counter[str],
    active: list[FlowRun],
    flows: dict[UUID, str],
    now: datetime,
) -> tuple[Table, Table]:
    serving: dict[str, list[TaggedWorker]] = defaultdict(list)
    by_worker: dict[str, list[FlowRun]] = {worker.name: [] for worker in workers}
    for worker in workers:
        for queue in worker.values("queue"):
            serving[queue].append(worker)

    by_queue = Counter(run.work_queue_name for run in active)
    # A pool listing can include workers without queue tags. Only associate
    # them with a particular queue when a run actually identifies the worker.
    if set(selected) == queues.keys() | serving.keys():
        visible = set(by_worker)
    else:
        visible = {w.name for queue in selected for w in serving[queue]}
    uncertain: set[str] = set()
    unassigned = []
    for run in active:
        worker_name = run.labels.get("prefect.worker.name")
        if isinstance(worker_name, str) and worker_name in by_worker:
            by_worker[worker_name].append(run)
            if run.work_queue_name in selected:
                visible.add(worker_name)
            continue
        # A pending run may not yet have a label. A named worker that's offline
        # doesn't block the other workers on its queue.
        possible = {w.name for w in serving[run.work_queue_name]} if run.work_queue_name and not worker_name else set()
        uncertain.update(possible)
        if run.work_queue_name in selected or possible & visible:
            unassigned.append(run)

    summary = Table("Queue", "Status", "Waiting", "Active", "Idle", "Hosts", box=None, pad_edge=False)
    for name in selected:
        queue = queues.get(name)
        status = queue.status.value if queue and queue.status else "UNKNOWN"
        if queue and queue.is_paused:
            status = "PAUSED"
        hosts = serving[name]
        idle = sum(not by_worker[w.name] and w.name not in uncertain for w in hosts)
        summary.add_row(
            name,
            status,
            str(waiting[name]),
            str(by_queue[name]),
            f"{idle}/{len(hosts)}" if hosts else "-",
            ", ".join(map(host, hosts)) or "-",
        )

    details = Table(
        Column("Host", overflow="fold"),
        "Chip",
        "RAM",
        "State",
        "For",
        "Queue",
        Column("Flow / Run", overflow="fold"),
        box=None,
        pad_edge=False,
    )

    def add_run(name: str, chip: str, ram: str, run: FlowRun) -> None:
        url = url_for("flow-run", obj_id=run.id)
        title = Text(f"{flows.get(run.flow_id, '?')} / {run.name}", style=f"link {url}" if url else "")
        details.add_row(
            name, chip, ram, run.state_name, age(run.start_time or run.created, now), run.work_queue_name, title
        )

    for worker in workers:
        if worker.name not in visible:
            continue
        runs = by_worker[worker.name]
        chip = ", ".join(worker.values("chip"))
        ram = ", ".join(worker.values("ram"))
        if not runs:
            state = Text("unknown", "yellow") if worker.name in uncertain else Text("idle", "green")
            details.add_row(host(worker), chip, ram, state)
        for run in runs:
            add_run(host(worker), chip, ram, run)
    for run in unassigned:
        name = run.labels.get("prefect.worker.name")
        add_run(f"{name} (offline)" if name else "?", "", "", run)
    return summary, details


def show(targets: list[str]) -> None:
    name, patterns = selectors(targets)
    with get_client(sync_client=True) as client:
        try:
            pool = client.read_work_pool(name)
        except ObjectNotFound as error:
            raise typer.BadParameter(f"No such work pool: {name}") from error
        workers = sorted(read_workers(client, name), key=host)
        queues = {q.name: q for q in pages(client.read_work_queues, work_pool_name=name)}
        names = sorted(queues.keys() | {q for worker in workers for q in worker.values("queue")})
        selected, unused = select(patterns, lambda pattern: [q for q in names if fnmatchcase(q, pattern)])
        if unused:
            raise typer.BadParameter(f"{', '.join(unused)} excludes no queues")
        if not selected:
            raise typer.BadParameter(f"No queues in {name} match {', '.join(patterns)}")
        now = datetime.now(UTC)
        waiting, active = activity(client, pool.id, now)
        ids = {run.flow_id for run in active}
        flows = {}
        if ids:
            query = FlowFilter(id=FlowFilterId(any_=list(ids)))
            flows = {flow.id: flow.name for flow in pages(client.read_flows, flow_filter=query)}
    summary, details = tables(queues, workers, selected, waiting, active, flows, now)
    console = Console(markup=False, highlight=False)
    console.print(name + (" (paused)" if pool.is_paused else ""), style="bold")
    console.print(summary)
    if details.row_count:
        console.print()
        console.print(details)
