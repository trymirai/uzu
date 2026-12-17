#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_models import hub_catalog, hub_files, hub_revision, write_catalog

# top_k must be 1 to 32.
SAMPLING = ("temp", "top_k", "top_p")


def update():
    write_catalog(
        Path(__file__).resolve().parent,
        hub_catalog("lmstudio-community", "z-lab", "incoai", "nace-ai"),
        speculation=lambda config: {
            "specdec": "draft_model" in config
            or "mtp.safetensors" in hub_files(config["model"], hub_revision(config["model"]))
        },
        pin_revisions=True,
    )


if __name__ == "__main__":
    update()
