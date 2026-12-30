from benchman.device import Hardware
from prun.fleet import workers


def queues(work_pool: str) -> dict[str, Hardware]:
    """The queues that online workers serve, from the workers' tags."""
    served: dict[str, Hardware] = {}
    for worker in workers(work_pool):
        ram, chips = worker.values("ram"), worker.values("chip")
        if len(ram) != 1 or len(chips) != 1:
            raise RuntimeError(f"Worker {worker.name} needs one tag:ram-<N>gb and one tag:chip-<chip>")
        memory = int(ram[0].removesuffix("gb")) * 2**30
        for name in worker.values("queue"):
            queue = served.get(name, Hardware(memory, frozenset()))
            served[name] = Hardware(min(queue.memory, memory), queue.chips | {chips[0]})
    return served
