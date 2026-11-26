"""Detached DirectRegimeNet training. Checkpoints go to /vol/v2/direct/.

    python -m modal run --detach training/modal_train_direct.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4", "netCDF4==1.7.2")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu124")
    .add_local_python_source("model", "training")
)

vol = modal.Volume.from_name("monsoon-film-unet-vol", create_if_missing=True)
app = modal.App("india-direct-regime", image=image)


@app.function(
    gpu=["H100", "A100-80GB", "A100-40GB", "L40S", "A10G"],
    timeout=7200,
    retries=2,
    volumes={"/vol": vol},
)
def train_remote() -> dict:
    from training.train_direct import run_training

    summary = run_training(
        nc_path="/vol/data/india_climate_train.nc",
        stats_path="/vol/data/stats.json",
        out_dir="/vol/v2/direct",
        epochs=45,
        batch_size=64,
        device="cuda",
        commit=vol.commit,
    )
    vol.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(train_remote.remote(), indent=2))
