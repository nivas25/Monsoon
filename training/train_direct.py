"""45-epoch EMA training for DirectRegimeNet. Does not touch V1 checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.direct_regime_net import MODEL_NAME, DirectRegimeNet
from model.losses import DirectRegimeLoss
from training.dataset import WindowDataset, load_bundle
from training.metrics import monitor_t0, score_predictions


def _cosine(epoch: int, epochs: int, lr0: float, lr1: float) -> float:
    if epochs <= 1:
        return lr0
    p = (epoch - 1) / (epochs - 1)
    return lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * p))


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


def _install(model: DirectRegimeNet, bundle: dict) -> None:
    model.install_anchors(
        torch.from_numpy(bundle["mean"]),
        torch.from_numpy(bundle["std"]),
        torch.from_numpy(bundle["anom_std"]),
        torch.from_numpy(bundle["log_tp_anom_std"]),
        torch.from_numpy(bundle["clim_weights"]),
        torch.from_numpy(bundle["clim_log_tp_weights"]),
        torch.from_numpy(bundle["static"]),
    )


@torch.no_grad()
def _predict(model, bundle, t0, device, batch=16) -> np.ndarray:
    model.eval()
    data = bundle["data"]
    outs = []
    for i in range(0, len(t0), batch):
        sl = t0[i : i + batch]
        xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
        sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
        y = model.predict(torch.from_numpy(xs).to(device), torch.from_numpy(sc).to(device), steps=10)
        outs.append(y.detach().float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def run_training(
    nc_path: str,
    stats_path: str,
    out_dir: str,
    epochs: int = 45,
    batch_size: int = 64,
    val_windows: int = 256,
    device: str = "cuda",
    commit=None,
    fold: int = 0,
) -> dict:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / f"best_fold{int(fold)}.pt"
    latest_path = out / f"latest_fold{int(fold)}.pt"
    metrics_path = out / f"metrics_fold{int(fold)}.jsonl"

    bundle = load_bundle(nc_path, stats_path, fold=int(fold))
    print(
        f"fold {fold} train_t0 {len(bundle['train_t0'])} val_t0 {len(bundle['val_t0'])}",
        flush=True,
    )
    model = DirectRegimeNet()
    _install(model, bundle)
    start = 0
    best_score = -1e9
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["raw_state"])
        start = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", best_score))
        print(f"resumed from epoch {start} best {best_score:.4f}", flush=True)
    if best_path.exists():
        best_score = max(best_score, float(torch.load(best_path, map_location="cpu", weights_only=False).get("score", -1e9)))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    ema = _EMA(model, 0.995)
    if latest_path.exists() and "ema_state" in torch.load(latest_path, map_location="cpu", weights_only=False):
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)["ema_state"]
        ema.shadow = {k: v.to(device) for k, v in saved.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    criterion = DirectRegimeLoss(torch.from_numpy(np.asarray(bundle["std"], dtype=np.float32))).to(device)
    dataset = WindowDataset(bundle, bundle["train_t0"], k=10, seed=0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_idx = monitor_t0(bundle["val_t0"], val_windows)
    if start >= epochs:
        return {"status": "already_done", "best_score": best_score}

    for epoch in range(start + 1, epochs + 1):
        lr = _cosine(epoch, epochs, 1e-3, 1e-5)
        for group in opt.param_groups:
            group["lr"] = lr
        dataset.set_epoch(epoch)
        model.train()
        total = 0.0
        n_batches = 0
        for x, y, sc in loader:
            x, y, sc = x.to(device), y.to(device), sc.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model.predict(x, sc, steps=10)
            loss = criterion(pred, y)["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            total += float(loss.detach())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)

        eval_model = DirectRegimeNet().to(device)
        eval_model.load_state_dict({k: v.to(device) for k, v in ema.shadow.items()})
        metrics = score_predictions(_predict(eval_model, bundle, val_idx, device), bundle, val_idx, leads=(1, 4, 8))
        del eval_model
        score = float(metrics["score"])
        row = {
            "epoch": epoch,
            "loss": mean_loss,
            "lr": lr,
            "score": score,
            "ss1": metrics["leads"]["1"]["ss_mean"],
            "ss4": metrics["leads"]["4"]["ss_mean"],
            "ss8": metrics["leads"]["8"]["ss_mean"],
            "csi10": [metrics["leads"][d]["csi10"] for d in ("1", "4", "8")],
            "csi25": [metrics["leads"][d]["csi25"] for d in ("1", "4", "8")],
            "grad_ratio": [metrics["leads"][d]["grad_ratio"] for d in ("1", "4", "8")],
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
