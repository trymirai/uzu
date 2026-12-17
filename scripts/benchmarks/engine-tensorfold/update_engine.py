#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = ["packaging>=26.3"]
# ///

import json
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_engines import parse_args, update_sources


def update(*, dry_run=False):
    source = update_sources("tensorfold", dry_run=dry_run)["tensorfold"]
    tag = source["rev"]
    archive = f"tensorfold-{tag.removeprefix('v')}-macos-arm64.tar.gz"
    url = f"https://github.com/{source['owner']}/{source['repo']}/releases/download/{tag}/{archive}"
    with urlopen(f"{url}.sha256", timeout=30) as response:
        digest, filename = response.read().decode().split()
    if filename != archive:
        raise ValueError(f"{archive}: checksum is for {filename}")
    print(f"tensorfold tokenizer: {archive}", flush=True)
    if not dry_run:
        pin = {"url": url, "sha256": digest}
        Path(__file__).with_name("qwen4-tokenizer.json").write_text(json.dumps(pin, indent=2) + "\n")


if __name__ == "__main__":
    update(dry_run=parse_args().dry_run)
