from collections.abc import Callable, Iterator
from typing import Any

from prefect.client.orchestration import SyncPrefectClient, get_client
from prefect.client.schemas.objects import Worker, WorkerStatus
from pydantic import Field


def configured() -> bool:
    try:
        with get_client(sync_client=True):
            return True
    except ValueError:
        return False


def work_pools() -> list[str]:
    with get_client(sync_client=True) as client:
        return sorted(work_pool.name for work_pool in pages(client.read_work_pools))


class TaggedWorker(Worker):
    """A worker with the tags that the fleet's server reports and the client drops."""

    tags: list[str] = Field(default_factory=list)

    def values(self, kind: str) -> list[str]:
        prefix = f"tag:{kind}-"
        return [tag.removeprefix(prefix) for tag in self.tags if tag.startswith(prefix)]


def pages[T](read: Callable[..., list[T]], **filters: Any) -> Iterator[T]:
    offset = 0
    while True:
        page = read(limit=100, offset=offset, **filters)
        yield from page
        if len(page) < 100:
            return
        offset += len(page)


def read_workers(client: SyncPrefectClient, work_pool: str) -> list[TaggedWorker]:
    def read(**params: int) -> list[dict]:
        path = "/work_pools/{work_pool_name}/workers/filter"
        return client.request("POST", path, path_params={"work_pool_name": work_pool}, json=params).json()

    workers = map(TaggedWorker.model_validate, pages(read))
    return [worker for worker in workers if worker.status == WorkerStatus.ONLINE]


def workers(work_pool: str) -> list[TaggedWorker]:
    with get_client(sync_client=True) as client:
        return read_workers(client, work_pool)


def queues(work_pool: str) -> set[str]:
    return {name for worker in workers(work_pool) for name in worker.values("queue")}


def registered_queues(work_pool: str) -> list[str]:
    """Include queues with no online worker in status completions."""
    with get_client(sync_client=True) as client:
        return sorted(queue.name for queue in pages(client.read_work_queues, work_pool_name=work_pool))
