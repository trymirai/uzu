#!/usr/bin/env python3

import json
import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_models import catalog, fetch, gguf_catalog, gguf_has_mtp, hub_revision, upstream, write_catalog

SAMPLING = ("temp", "top_k", "top_p", "min_p")


@cache
def architecture(repository):
    with fetch(
        f"https://huggingface.co/api/models/{repository}/revision/{hub_revision(repository)}?expand=gguf"
    ) as response:
        return json.load(response)["gguf"]["architecture"]


def update():
    data = json.loads(upstream("magnitude", "inference/catalog/models.json"))
    supported = {
        arch for family in data["families"] if family["status"] == "supported" for arch in family["architectures"]
    }
    draft_methods = {}
    draft_ids = []
    for model in data["models"]:
        spec = model.get("speculativeDecoding") or {}
        draft = spec.get("draft") or {}
        if draft.get("type") == "file" and draft.get("repository") and draft.get("path"):
            draft_id = f"{draft['repository']}:{draft['path']}"
            draft_ids.append(draft_id)
            if spec.get("method"):
                draft_methods[draft_id] = spec["method"]

    models = (
        gguf_catalog("unsloth", "LiquidAI")
        | catalog(
            f"{source['repository']}:{variant['format']}"
            for model in data["models"]
            for source in model["sources"]
            for variant in source["variants"]
        )
        | catalog(draft_ids)
    )

    def speculation(config):
        repository = config["model"].partition(":")[0]
        arch = architecture(repository)
        if arch not in supported:
            raise ValueError(f"{repository}: Magnitude does not support the {arch} architecture")
        if "draft_model" in config:
            method = draft_methods.get(config["draft_model"])
            return {"specdec": True, **({"speculative_method": method} if method else {})}
        return {"specdec": gguf_has_mtp(config["model"])}

    write_catalog(
        Path(__file__).resolve().parent,
        models,
        speculation=speculation,
        pin_revisions=True,
    )


if __name__ == "__main__":
    update()
