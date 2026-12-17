#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_models import hub_catalog, mlx_qwen4_has_mtp, mlx_qwen4_models, write_catalog

SAMPLING = ("temp", "top_k", "top_p", "min_p")


def update():
    write_catalog(
        Path(__file__).resolve().parent,
        hub_catalog("mlx-community", "LiquidAI", "z-lab", "incoai"),
        speculation=lambda config: {
            "specdec": "draft_model" in config
            or (config["model"] in mlx_qwen4_models() and mlx_qwen4_has_mtp(config["model"]))
        },
        pin_revisions=True,
    )


if __name__ == "__main__":
    update()
