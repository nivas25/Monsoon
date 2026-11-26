"""Detached V3 training on the persistent monsoon volume.

    python -m modal run --detach training/modal_train_v3.py --which both

Checkpoints land in /vol/v3/ and are committed after every epoch.
"""

from __future__ import annotations

import json

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4", "netCDF4==1.7.2")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu124")
    .add_local_python_source("model", "training")
)

vol = modal.Volume.from_name("monsoon-film-unet-vol", create_if_missing=True)
app = modal.App("india-film-unet-v3", image=image)

_GPU = ["H100", "A100-80GB", "A100-40GB", "L40S", "A10G"]


def _run(which: str, out_dir: str, final_name: str, epochs: int, split: str) -> dict:
    from training.train_v3 import run_training

    summary = run_training(
        which=which,
        nc_path="/vol/data/india_climate_train.nc",
        stats_path="/vol/data/stats.json",
        out_dir=out_dir,
        epochs=epochs,
        batch_size=64,
        device="cuda",
        commit=vol.commit,
        split=split,
        final_path=f"/vol/v3/{final_name}",
    )
    vol.commit()
    summary["history"] = summary.get("history", [])[-3:]
    return summary


@app.function(gpu=_GPU, timeout=14400, retries=1, volumes={"/vol": vol})
def train_direct(split: str = "v3_fold0") -> dict:
    tag = "fold0" if split == "v3_fold0" else "fold1"
    return _run("direct", f"/vol/v3/direct_{tag}", f"direct_v3_{tag}.pt", 50, split)


@app.function(gpu=_GPU, timeout=14400, retries=1, volumes={"/vol": vol})
def train_ar(split: str = "v3_fold0") -> dict:
    tag = "fold0" if split == "v3_fold0" else "fold1"
    return _run("ar", f"/vol/v3/ar_{tag}", f"ar_v3_{tag}.pt", 55, split)


@app.local_entrypoint()
def main(which: str = "both", split: str = "v3_fold0") -> None:
    # One writer at a time. Two containers committing the same volume can clash.
    if which in ("direct", "both"):
        print(json.dumps(train_direct.remote(split), default=str))
    if which in ("ar", "both"):
        print(json.dumps(train_ar.remote(split), default=str))
    if which not in ("direct", "ar", "both"):
        raise SystemExit(f"unknown which={which}")
