#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_models import catalog, fetch, mlx_qwen4_has_mtp, mlx_qwen4_models, upstream, write_catalog

SAMPLING = ("temp", "top_k", "top_p")


def update():
    source = upstream("mlxserve", "src/host/cli/cli.zig").split("pub const aliases =", 1)[1].split("\n};", 1)[0]
    sidecars = upstream("mlxserve", "src/sdk/spec/mtp/source.zig").split("sidecar_rel_paths =", 1)[1].split("};", 1)[0]
    sidecars = set(re.findall(r'"([^"]+)"', sidecars))
    models = {}
    for line in source.splitlines():
        match = re.search(r'\.repo = "([^"]+)"', line)
        if not match or ".gguf_file =" in line:
            continue
        with fetch(f"https://huggingface.co/api/models/{match[1]}") as response:
            info = json.load(response)
        if info.get("pipeline_tag") in (None, "text-generation", "image-text-to-text"):
            models[match[1]] = any(file["rfilename"] in sidecars for file in info["siblings"])

    # The Qwen4 plugin also loads MLX-community packs directly, with their head embedded in the target.
    def speculation(config):
        model = config["model"]
        head = mlx_qwen4_has_mtp(model) if model in mlx_qwen4_models() else models[model]
        return {"specdec": head or "draft_model" in config}

    write_catalog(
        Path(__file__).resolve().parent,
        catalog(models) | mlx_qwen4_models(),
        speculation=speculation,
        pin_revisions=True,
    )


if __name__ == "__main__":
    update()
