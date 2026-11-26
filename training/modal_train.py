"""Disconnect-safe IndiaFiLM-UNet training on Modal.

Data lives on the volume `monsoon-film-unet-vol` at /vol/data.
Every epoch writes latest_seed{N}.pt, best_seed{N}.pt, and a metrics jsonl line,
then commits the volume. Launch with:

    python -m modal run --detach training/modal_train.py --seed 42
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4", "netCDF4==1.7.2")
    .pip_install("torch==2.4.1", index_url="https://download.pytorch.org/whl/cu124")
    .add_local_python_source("model", "training")
)

vol = modal.Volume.from_name("monsoon-film-unet-vol", create_if_missing=True)
app = modal.App("india-film-unet", image=image)

GPU_FALLBACK = ["H100", "A100-80GB", "A100-40GB", "L40S", "A10G"]


@app.function(
    gpu=GPU_FALLBACK,
    timeout=7200,
    retries=2,
    volumes={"/vol": vol},
)
def train_remote(seed: int = 42) -> dict:
    from training.train import run_training

    def _commit() -> None:
        vol.commit()

    summary = run_training(
        nc_path="/vol/data/india_climate_train.nc",
        stats_path="/vol/data/stats.json",
        out_dir="/vol",
        seed=int(seed),
        device="cuda",
        epochs=45,
        batch_size=64,
        val_windows=256,
        commit=_commit,
    )
    _commit()
    summary.pop("history", None)
    return summary


@app.local_entrypoint()
def main(seed: int = 42) -> None:
    summary = train_remote.remote(seed)
    print(json.dumps(summary, indent=2))
