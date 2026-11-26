"""Folds 1 and 2 of the verified V1 autoregressive net and DirectRegimeNet.

Fold 0 weights are not touched. Each job writes only under /vol/v2/folds/.

    python -m modal run --detach training/modal_train_folds.py --which ar --fold 1
    python -m modal run --detach training/modal_train_folds.py --which direct --fold 1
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
app = modal.App("india-v2-folds", image=image)


@app.function(
    gpu=["H100", "A100-80GB", "A100-40GB", "L40S", "A10G"],
    timeout=7200,
    retries=2,
    volumes={"/vol": vol},
)
def train_ar(fold: int) -> dict:
    from training.train import run_training

    summary = run_training(
        nc_path="/vol/data/india_climate_train.nc",
        stats_path="/vol/data/stats.json",
        out_dir=f"/vol/v2/folds/ar{int(fold)}",
        seed=42,
        device="cuda",
        epochs=45,
        batch_size=64,
        commit=vol.commit,
        fold=int(fold),
    )
    vol.commit()
    summary.pop("history", None)
    return summary


@app.function(
    gpu=["H100", "A100-80GB", "A100-40GB", "L40S", "A10G"],
    timeout=7200,
    retries=2,
    volumes={"/vol": vol},
)
def train_direct_fold(fold: int) -> dict:
    from training.train_direct import run_training

    summary = run_training(
        nc_path="/vol/data/india_climate_train.nc",
        stats_path="/vol/data/stats.json",
        out_dir=f"/vol/v2/folds/direct{int(fold)}",
        epochs=45,
        batch_size=64,
        device="cuda",
        commit=vol.commit,
        fold=int(fold),
    )
    vol.commit()
    return summary


@app.local_entrypoint()
def main(which: str = "ar", fold: int = 1) -> None:
    if which == "ar":
        print(json.dumps(train_ar.remote(int(fold)), default=str))
    elif which == "direct":
        print(json.dumps(train_direct_fold.remote(int(fold)), default=str))
    else:
        raise SystemExit(f"which must be ar or direct, got {which}")
