"""45-epoch curriculum for IndiaFiLM-UNet.

Stage 1, epochs 1-15: 4-day rollout, cosine lr 1e-3 -> 4e-4, grad clip 1.0.
Stage 2, epochs 16-45: 8-day rollout, cosine lr 2.5e-4 -> 1e-5, grad clip 0.5.
AdamW weight decay is 1e-4. Batch size is 64. Validation each epoch uses 256
windows and an 8-day rollout so ss1, ss4, and ss8 are always logged.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.film_unet import MODEL_NAME, IndiaFiLMUNet
from model.losses import IndiaFiLMLoss
from training.dataset import WindowDataset, load_bundle
from training.metrics import monitor_t0, predict_rollouts, score_predictions

ROOT = Path(__file__).resolve().parents[1]

STAGES = (
    {"start": 1, "end": 15, "k": 4, "lr0": 1e-3, "lr1": 4e-4, "clip": 1.0},
    {"start": 16, "end": 45, "k": 8, "lr0": 2.5e-4, "lr1": 1e-5, "clip": 0.5},
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stage_for(epoch: int) -> dict:
    for stage in STAGES:
        if stage["start"] <= epoch <= stage["end"]:
            return stage
    raise ValueError(f"epoch {epoch} is outside 1..45")


def cosine_lr(epoch: int, stage: dict) -> float:
    n = stage["end"] - stage["start"] + 1
    if n <= 1:
        return float(stage["lr0"])
    progress = (epoch - stage["start"]) / (n - 1)
    return float(stage["lr1"] + 0.5 * (stage["lr0"] - stage["lr1"]) * (1.0 + math.cos(math.pi * progress)))


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _atomic_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _checkpoint(model: IndiaFiLMUNet, epoch: int, seed: int, metrics: dict, best_score: float) -> dict:
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {
        "model_name": MODEL_NAME,
        "state_dict": cpu_state,
        "epoch": int(epoch),
        "seed": int(seed),
        "score": float(metrics.get("score", float("nan"))),
        "best_score": float(best_score),
        "val_metrics": _jsonable(metrics),
    }


def _install(model: IndiaFiLMUNet, bundle: dict) -> None:
    model.install_anchors(
        torch.from_numpy(bundle["mean"]),
        torch.from_numpy(bundle["std"]),
        torch.from_numpy(bundle["anom_std"]),
        torch.from_numpy(bundle["log_tp_anom_std"]),
        torch.from_numpy(bundle["clim_weights"]),
        torch.from_numpy(bundle["clim_log_tp_weights"]),
        torch.from_numpy(bundle["static"]),
    )


def _lead(metrics: dict, day: str, key: str, default=float("nan")):
    lead = metrics.get("leads", {}).get(day, {})
    return lead.get(key, default)


def run_training(
    nc_path: str,
    stats_path: str,
    out_dir: str,
    seed: int = 42,
    device: str = "cuda",
    epochs: int = 45,
    batch_size: int = 64,
    val_windows: int = 256,
    commit=None,
    fold: int = 0,
) -> dict:
    set_seed(seed)
    out = Path(out_dir)
    ckpt_dir = out / "checkpoints"
    run_dir = out / "runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / f"latest_seed{seed}.pt"
    best_path = ckpt_dir / f"best_seed{seed}.pt"
    metrics_path = run_dir / f"metrics_seed{seed}.jsonl"

    print("loading bundle", flush=True)
    bundle = load_bundle(nc_path, stats_path, fold=fold)
    print(
        f"fold {fold} train_t0 {len(bundle['train_t0'])} val_t0 {len(bundle['val_t0'])} "
        f"anom_std_t2m {float(bundle['anom_std'][0, 0].mean()):.3f}",
        flush=True,
    )
    model = IndiaFiLMUNet()
    _install(model, bundle)
    start_epoch = 0
    best_score = -1e9
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", best_score))
        print(f"resumed from epoch {start_epoch} best_score {best_score:.4f}", flush=True)
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        best_score = max(best_score, float(best_ckpt.get("score", -1e9)))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    criterion = IndiaFiLMLoss(torch.from_numpy(np.asarray(bundle["std"], dtype=np.float32))).to(device)

    dataset = WindowDataset(bundle, bundle["train_t0"], k=8, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    val_idx = monitor_t0(bundle["val_t0"], val_windows)
    history = []

    if start_epoch >= epochs:
        return {"seed": seed, "best_score": best_score, "best_epoch": start_epoch, "history": history, "status": "already_done"}

    opt = None
    opt_stage = None
    for epoch in range(start_epoch + 1, epochs + 1):
        stage = stage_for(epoch)
        if opt_stage != stage["start"]:
            opt = torch.optim.AdamW(model.parameters(), lr=stage["lr0"], weight_decay=1e-4)
            opt_stage = stage["start"]
        lr = cosine_lr(epoch, stage)
        for group in opt.param_groups:
            group["lr"] = lr
        dataset.set_epoch(epoch)
        model.train()
        total = 0.0
        n_batches = 0
        for x, y, sc in loader:
            x = x.to(device)
            y = y.to(device)
            sc = sc.to(device)
            k = int(stage["k"])
            opt.zero_grad(set_to_none=True)
            pred = model.rollout(x, sc, steps=k)
            losses = criterion(pred, y[:, :k])
            loss = losses["loss"]
            if not torch.isfinite(loss):
                _atomic_save(latest_path, _checkpoint(model, epoch - 1, seed, {"score": best_score}, best_score))
                if commit:
                    commit()
                raise RuntimeError(f"non-finite loss at epoch {epoch} batch {n_batches}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage["clip"]))
            opt.step()
            total += float(loss.detach())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)

        metrics = score_predictions(
            predict_rollouts(model, bundle, val_idx, steps=8, device=device, batch=16),
            bundle,
            val_idx,
            leads=(1, 4, 8),
        )
        score = float(metrics["score"])
        row = {
            "epoch": epoch,
            "seed": seed,
            "stage_k": int(stage["k"]),
            "lr": lr,
            "loss": mean_loss,
            "score": score,
            "ss1": _lead(metrics, "1", "ss_mean"),
            "ss4": _lead(metrics, "4", "ss_mean"),
            "ss8": _lead(metrics, "8", "ss_mean"),
            "ss4_ch": _lead(metrics, "4", "ss"),
            "ss8_ch": _lead(metrics, "8", "ss"),
            "csi10": [_lead(metrics, d, "csi10") for d in ("1", "4", "8")],
            "csi25": [_lead(metrics, d, "csi25") for d in ("1", "4", "8")],
            "grad_ratio": [_lead(metrics, d, "grad_ratio") for d in ("1", "4", "8")],
            "std_ratio": [_lead(metrics, d, "std_ratio") for d in ("1", "4", "8")],
        }
        history.append(row)
        improved = np.isfinite(score) and score > best_score
        if improved:
            best_score = score
        payload = _checkpoint(model, epoch, seed, metrics, best_score)
        _atomic_save(latest_path, payload)
        if improved:
            _atomic_save(best_path, payload)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(row)) + "\n")
        if commit:
            commit()
        print(
            f"epoch {epoch} loss {mean_loss:.4f} ss1 {row['ss1']:.3f} ss4 {row['ss4']:.3f} "
            f"ss8 {row['ss8']:.3f} csi10 {row['csi10'][0]:.3f}/{row['csi10'][1]:.3f}/{row['csi10'][2]:.3f} "
            f"grad {row['grad_ratio'][0]:.2f}/{row['grad_ratio'][1]:.2f}/{row['grad_ratio'][2]:.2f} "
            f"score {score:.4f} lr {lr:.2e}",
            flush=True,
        )

    return {
        "seed": seed,
        "best_score": best_score,
        "best_epoch": int(torch.load(best_path, map_location="cpu", weights_only=False).get("epoch", -1)) if best_path.exists() else -1,
        "history": history,
        "status": "done",
        "latest": str(latest_path),
        "best": str(best_path),
    }


def smoke_one_batch(device: str = "cpu") -> None:
    """One real training step. Confirms the loss graph before a GPU job."""
    bundle = load_bundle()
    model = IndiaFiLMUNet()
    _install(model, bundle)
    model.to(device).train()
    ds = WindowDataset(bundle, bundle["train_t0"][:8], k=4, seed=0)
    x, y, sc = ds[0]
    x = x.unsqueeze(0).to(device)
    y = y.unsqueeze(0).to(device)
    sc = sc.unsqueeze(0).to(device)
    criterion = IndiaFiLMLoss(torch.from_numpy(bundle["std"])).to(device)
    pred = model.rollout(x, sc, steps=4)
    losses = criterion(pred, y)
    losses["loss"].backward()
    grad = float(model.head.weight.grad.abs().sum())
    print(
        f"smoke loss {float(losses['loss'].detach()):.4f} head_grad {grad:.6f} "
        f"pred_finite {bool(torch.isfinite(pred).all())} tp_min {float(pred[:, :, 1].min()):.3f}"
    )
    if not torch.isfinite(losses["loss"]) or grad <= 0:
        raise RuntimeError("smoke batch did not produce a finite loss and a head gradient")
