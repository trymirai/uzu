import sys
from functools import cache
from threading import Lock
from typing import Any
from uuid import uuid4

import cloudpickle
from prefect import Flow
from prefect.bundles import convert_step_to_command, create_bundle_for_flow_run
from prefect.client.orchestration import SyncPrefectClient, get_client
from prefect.client.schemas.objects import WorkPoolStorageConfiguration
from prefect.results import resolve_result_storage
from prefect.states import Pending, Scheduled
from prefect.utilities.callables import get_call_parameters
from prefect.utilities.processutils import command_to_string
from prefect_gcp.cloud_storage import GcsBucket
from prun.prefect_bundle_quiet_hack import quieten_bundle_dependencies
from prun.storage import Storage


@cache
def configuration(work_pool: str) -> WorkPoolStorageConfiguration:
    with get_client(sync_client=True) as client:
        return client.read_work_pool(work_pool).storage_configuration


def storage_block(work_pool: str) -> GcsBucket:
    storage_id = configuration(work_pool).default_result_storage_block_id
    if storage_id is None:
        raise RuntimeError(f"Work pool {work_pool!r} has no default result storage")
    block = resolve_result_storage(storage_id)
    if not isinstance(block, GcsBucket):
        raise TypeError(f"Work pool {work_pool!r} needs Google Cloud Storage")
    return block


bundling = Lock()


class Bundle:
    """A pending flow run. No worker can take it until its inputs and bundle are stored."""

    def __init__(self, client: SyncPrefectClient, host: str, storage: Storage, flow: Flow, *arguments: Any) -> None:
        work_pool, _, work_queue = host.partition("/")
        steps = configuration(work_pool)
        if not steps.bundle_execution_step or not steps.bundle_upload_step:
            raise RuntimeError(f"Work pool {work_pool!r} has no bundle storage")
        (upload,) = steps.bundle_upload_step.values()
        self.bucket = upload["bucket"]
        self.key = str(uuid4())
        self.client = client
        self.storage = storage
        self.flow = flow
        execute = convert_step_to_command(steps.bundle_execution_step, self.key)
        self.run = client.create_flow_run(
            flow,
            parameters=flow.serialize_parameters(get_call_parameters(flow, arguments, {})),
            state=Pending(),
            job_variables={"command": command_to_string(execute)},
            work_pool_name=work_pool,
            work_queue_name=work_queue,
        )
        self.id = self.run.id

    def schedule(self) -> None:
        remote = self.flow.with_options(result_storage=self.storage.block)
        # Prefect registers the flow's modules by value only while it makes a bundle. The end of one
        # concurrent serialization could leave another with references to modules the worker doesn't have.
        with bundling:
            cloudpickle.register_pickle_by_value(sys.modules["prun"])
            quieten_bundle_dependencies()
            bundle = create_bundle_for_flow_run(flow=remote, flow_run=self.run)["bundle"]
        # Write where the pool's upload step would, without starting that step's process.
        self.storage.write_bundle(self.bucket, self.key, bundle)
        self.client.set_flow_run_state(self.id, Scheduled())
