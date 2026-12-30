import json
from pathlib import PurePosixPath
from typing import Any

import zstandard
from google.auth.transport.requests import Request
from google.cloud.storage import Blob, Client
from prefect_gcp.cloud_storage import GcsBucket
from requests.adapters import HTTPAdapter

# The bucket lifecycle rule covers the store/ subtree of this prefix.
POOL_FOLDER = "benchman/v1"


class Storage:
    """Source archives and flow bundles in a Prefect work pool's storage."""

    def __init__(self, block: GcsBucket, folder: str = POOL_FOLDER, threads: int = 1) -> None:
        credentials = block.gcp_credentials.get_credentials_from_service_account()
        # Before threads use them: each would get an access token of its own.
        credentials.refresh(Request())
        client = Client(credentials=credentials, project=block.gcp_credentials.project)
        # A connection for each thread; measured, they use one more.
        client._http.mount("https://", HTTPAdapter(pool_maxsize=threads + 1))
        self.block = block
        self.bucket = client.bucket(block.bucket)
        self.root = str(PurePosixPath(block.bucket_folder) / folder)

    def blob(self, path: str) -> Blob:
        return self.bucket.blob(f"{self.root}/{path}")

    def write_bundle(self, bucket: str, key: str, bundle: Any) -> None:
        """Stores a flow run's bundle as a Google Cloud Storage upload step of its work pool would."""
        self.bucket.client.bucket(bucket).blob(key).upload_from_string(json.dumps(bundle))

    def write_archive(self, nar_hash: str, archive: bytes) -> None:
        compressed = zstandard.ZstdCompressor(level=10).compress(archive)
        self.blob(f"store/{nar_hash}.nar.zst").upload_from_string(compressed)

    def read_archive(self, nar_hash: str) -> bytes:
        return zstandard.ZstdDecompressor().decompress(self.blob(f"store/{nar_hash}.nar.zst").download_as_bytes())
