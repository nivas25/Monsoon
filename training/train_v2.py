"""50-epoch EMA curriculum for IndiaFiLM-UNet V2. Does not touch V1 checkpoints.

Stage 1, epochs 1-15: 4-day rollout, cosine 1e-3 -> 4e-4, clip 1.
Stage 2, epochs 16-50: 8-day rollout, cosine 2.5e-4 -> 1e-5, clip 0.5.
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

from model.film_unet_v2 import MODEL_NAME, IndiaFiLMUNetV2
from model.losses import IndiaFiLMV2Loss
from training.dataset import WindowDataset, load_bundle
from training.metrics import monitor_t0, predict_rollouts, score_predictions

STAGES = (
    {"start": 1, "end": 15, "k": 4, "lr0": 1e-3, "lr1": 4e-4, "clip": 1.0},
    {"start": 16, "end": 50, "k": 8, "lr0": 2.5e-4, "lr1": 1e-5, "clip": 0.5},
)


def _stage(epoch: int) -> dict:
    for stage in STAGES:
        if stage["start"] <= epoch <= stage["end"]:
            return stage
    raise ValueError(f"epoch {epoch} is outside 1..50")


def _cosine(epoch: int, stage: dict) -> float:
    n = stage["end"] - stage["start"] + 1
    if n <= 1:
        return float(stage["lr0"])
    progress = (epoch - stage["start"]) / (n - 1)
    return float(stage["lr1"] + 0.5 * (stage["lr0"] - stage["lr1"]) * (1.0 + math.cos(math.pi * progress)))


class _EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def cpu_state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def _atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _install(model: IndiaFiLMUNetV2, bundle: dict) -> None:
    model.install_anchors(
        torch.from_numpy(bundle["mean"]),
        torch.from_numpy(bundle["std"]),
        torch.from_numpy(bundle["anom_std"]),
        torch.from_numpy(bundle["log_tp_anom_std"]),
        torch.from_numpy(bundle["clim_weights"]),
        torch.from_numpy(bundle["clim_log_tp_weights"]),
        torch.from_numpy(bundle["static"]),
    )


def run_training(
    nc_path: str,
    stats_path: str,
    out_dir: str,
    epochs: int = 50,
    batch_size: int = 64,
    val_windows: int = 256,
    device: str = "cuda",
    commit=None,
) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best_fold0.pt"
    latest_path = out / "latest_fold0.pt"
    metrics_path = out / "metrics_fold0.jsonl"

    bundle = load_bundle(nc_path, stats_path)
    model = IndiaFiLMUNetV2()
    _install(model, bundle)
    start = 0
    best_score = -1e9
    saved_ema = None
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["raw_state"])
        start = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", best_score))
        saved_ema = ckpt.get("ema_state")
        print(f"resumed from epoch {start} best {best_score:.4f}", flush=True)
    if best_path.exists():
        best_score = max(best_score, float(torch.load(best_path, map_location="cpu", weights_only=False).get("score", -1e9)))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    ema = _EMA(model, 0.995)
    if saved_ema is not None:
        ema.shadow = {k: v.to(device) for k, v in saved_ema.items()}
    criterion = IndiaFiLMV2Loss(torch.from_numpy(np.asarray(bundle["std"], dtype=np.float32))).to(device)
    dataset = WindowDataset(bundle, bundle["train_t0"], k=8, seed=42)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    val_idx = monitor_t0(bundle["val_t0"], val_windows)
    if start >= epochs:
        return {"status": "already_done", "best_score": best_score}

    opt = None
    opt_stage = None
    for epoch in range(start + 1, epochs + 1):
        stage = _stage(epoch)
        if opt_stage != stage["start"]:
            opt = torch.optim.AdamW(model.parameters(), lr=stage["lr0"], weight_decay=1e-4)
            opt_stage = stage["start"]
        lr = _cosine(epoch, stage)
        for group in opt.param_groups:
            group["lr"] = lr
        dataset.set_epoch(epoch)
        model.train()
        total = 0.0
        n_batches = 0
        for x, y, sc in loader:
            x, y, sc = x.to(device), y.to(device), sc.to(device)
            k = int(stage["k"])
            opt.zero_grad(set_to_none=True)
            pred = model.rollout(x, sc, steps=k)
            loss = criterion(pred, y[:, :k])["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} batch {n_batches}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage["clip"]))
            opt.step()
            ema.update(model)
            total += float(loss.detach())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)

        eval_model = IndiaFiLMUNetV2().to(device)
        eval_model.load_state_dict({k: v.to(device) for k, v in ema.shadow.items()})
        metrics = score_predictions(
            predict_rollouts(eval_model, bundle, val_idx, steps=8, device=device, batch=8),
            bundle,
            val_idx,
            leads=(1, 4, 8),
        )
        del eval_model
        score = float(metrics["score"])
        row = {
            "epoch": epoch,
            "stage_k": int(stage["k"]),
            "loss": mean_loss,
            "lr": lr,
            "score": score,
            "ss1": metrics["leads"]["1"]["ss_mean"],
            "ss4": metrics["leads"]["4"]["ss_mean"],
            "ss8": metrics["leads"]["8"]["ss_mean"],
            "csi10": [metrics["leads"][d]["csi10"] for d in ("1", "4", "8")],
            "csi25": [metrics["leads"][d]["csi25"] for d in ("1", "4", "8")],
            "grad_ratio": [metrics["leads"][d]["grad_ratio"] for d in ("1", "4", "8")],
            "std_ratio": [metrics["leads"][d]["std_ratio"] for d in ("1", "4", "8")],
        }
        improved = np.isfinite(score) and score > best_score
        if improved:
            best_score = score
        payload = {
            "model_name": MODEL_NAME,
            "epoch": epoch,
            "score": score,
            "best_score": best_score,
            "raw_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema_state": ema.cpu_state(),
            "state_dict": ema.cpu_state(),
            "val_metrics": row,
        }
        _atomic(latest_path, payload)
        if improved:
            _atomic(best_path, payload)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if commit:
            commit()
        print(
            f"epoch {epoch} loss {mean_loss:.4f} ss1 {row['ss1']:.3f} ss4 {row['ss4']:.3f} "
            f"ss8 {row['ss8']:.3f} csi10 {row['csi10'][0]:.3f}/{row['csi10'][1]:.3f}/{row['csi10'][2]:.3f} "
            f"score {score:.4f} lr {lr:.2e}",
            flush=True,
        )
    return {"status": "done", "best_score": best_score, "best": str(best_path)}
