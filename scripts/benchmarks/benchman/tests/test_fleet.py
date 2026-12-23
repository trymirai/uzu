from unittest.mock import patch
from uuid import uuid4

import pytest
from benchman.device import Hardware
from benchman.fleet import queues


def discover(workers: dict[str, list[str]]) -> dict[str, Hardware]:
    pool = uuid4()
    with patch("benchman.fleet.get_client") as get_client:
        client = get_client.return_value.__enter__.return_value
        client.request.return_value.json.return_value = [
            {"name": name, "work_pool_id": pool, "status": "ONLINE", "tags": tags} for name, tags in workers.items()
        ]
        return queues("macs-fleet")


def test_online_worker_without_queues_does_not_break_discovery() -> None:
    assert discover(
        {
            "m1-001": ["tag:chip-m1", "tag:ram-8gb"],
            "m6-001": ["tag:chip-m6", "tag:ram-32gb", "tag:queue-bench-m6"],
        }
    ) == {"bench-m6": Hardware(32 * 2**30, frozenset({"m6"}))}


def test_online_worker_still_requires_hardware_tags() -> None:
    with pytest.raises(RuntimeError, match="m1-001"):
        discover({"m1-001": ["tag:chip-m1"]})
