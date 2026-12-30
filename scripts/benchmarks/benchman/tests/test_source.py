import subprocess
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from benchman.source import nix32, unpack
from benchman.storage import Storage
from hypothesis import given
from hypothesis import strategies as st
from prun.source import pack
from prun.storage import Storage as PoolStorage
from prun.transfer import transfer
from store import assert_alive, delete, git_tree


@pytest.mark.anyio
async def test_unpacks_into_store_once(tmp_path: Path) -> None:
    root = git_tree(tmp_path, {".gitignore": "ignored\n", "ignored": "", "unique": str(uuid.uuid4())})
    nar_hash, archive = pack(root)
    downloads = []

    async def download() -> bytes:
        downloads.append(nar_hash)
        return archive

    async with unpack(nar_hash, download) as path:
        assert sorted(child.name for child in path.iterdir()) == [".gitignore", "unique"]
        assert (path / "unique").read_text() == (root / "unique").read_text()
        async with unpack(nar_hash, download) as again:
            assert again == path
        assert downloads == [nar_hash]
        await assert_alive(path)
    await delete(path)


@given(st.binary(min_size=32, max_size=32))
def test_nix32_matches_nix(data: bytes) -> None:
    command = ["nix", "hash", "convert", "--hash-algo", "sha256", "--from", "base16", "--to", "nix32", data.hex()]
    assert nix32(data) == subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def test_prun_and_benchman_share_sources_but_isolate_transfers() -> None:
    objects: dict[str, bytes] = {}

    def blob(path: str) -> Mock:
        return Mock(
            upload_from_string=lambda data: objects.update({path: data}),
            download_as_bytes=lambda: objects[path],
            delete=lambda: objects.pop(path),
        )

    block = Mock(bucket_folder="pool")
    with patch("prun.storage.Client") as client:
        client.return_value.bucket.return_value.blob.side_effect = blob
        benchman, prun = Storage(block), PoolStorage(block)
    prun.write_archive("digest", b"source")
    assert benchman.read_archive("digest") == b"source"
    benchman.write_archive("digest", b"source")
    with transfer(prun) as first, transfer(prun) as second:
        for key in (first, second):
            assert Path(key).parent == Path("store/prun")
            assert uuid.UUID(Path(key).name).version == 4
            prun.blob(key).upload_from_string(b"executable")
        assert first != second
        assert len(objects) == 3
        benchman.bucket.list_blobs.return_value = [SimpleNamespace(name=path) for path in objects]
        assert benchman.sources("") == ["digest"]
    assert list(objects) == [f"{benchman.root}/store/digest.nar.zst"]
    assert prun.read_archive("digest") == b"source"
