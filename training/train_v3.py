"""Fold training for DirectRegimeNetV3 and IndiaFiLMUNetV3.

Direct: 50 epochs, batch 64, AdamW 1e-3 to 1e-5, weight decay 2e-4, clip 1.0.
Autoregressive stage 1 is epochs 1-15 at a 4-day rollout. Stage 2 is epochs
16-55 at an 8-day rollout. EMA decay is 0.995. The saved state_dict is the EMA.
Extreme-regime days are drawn at 1.7x. Commit runs after every epoch when the
caller passes one.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from model.direct_regime_net import DirectRegimeNetV3
from model.film_unet_v3 import MODEL_NAME as AR_NAME
from model.film_unet_v3 import IndiaFiLMUNetV3
from model.losses import MetricAlignedV3Loss
from training.dataset import WindowDataset, load_bundle
from training.metrics import monitor_t0, predict_rollouts, score_predictions
from training.regimes import training_weights

# Day-8 skill on the published fusion audit: v10 is the wind channel below the
# six-channel mean. u10 and tcwv are not. tp already has its own rain weights.
CHANNEL_WEIGHTS = (1.0, 1.0, 1.0, 1.15, 1.0, 1.0)

AR_STAGES = (
    {"start": 1, "end": 15, "k": 4, "lr0": 1e-3, "lr1": 4e-4, "clip": 1.0, "wd": 1e-4},
    {"start": 16, "end": 55, "k": 8, "lr0": 2.5e-4, "lr1": 1e-5, "clip": 0.5, "wd": 1e-4},
)


def _cosine(epoch: int, start: int, end: int, lr0: float, lr1: float) -> float:
    n = end - start + 1
    if n <= 1:
        return float(lr0)
    progress = (epoch - start) / (n - 1)
    return float(lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * progress)))


class _EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            slot = self.shadow[k]
            if torch.is_floating_point(v):
                slot.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                slot.copy_(v)

    def state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def _atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _install(model, bundle: dict) -> None:
    model.install_anchors(
        torch.from_numpy(bundle["mean"]),
        torch.from_numpy(bundle["std"]),
        torch.from_numpy(bundle["anom_std"]),
        torch.from_numpy(bundle["log_tp_anom_std"]),
        torch.from_numpy(bundle["clim_weights"]),
        torch.from_numpy(bundle["clim_log_tp_weights"]),
        torch.from_numpy(bundle["static"]),
    )


def _loader(bundle: dict, k: int, batch_size: int, seed: int) -> DataLoader:
    dataset = WindowDataset(bundle, bundle["train_t0"], k=k, seed=seed, direct_index=True)
    weights = training_weights(bundle, bundle["train_t0"])
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)
    extreme = float((weights > 1.0).mean())
    print(f"extreme-regime fraction {extreme:.3f} on {len(weights)} days", flush=True)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=False)


def _score_model(model, bundle, val_idx, device, steps: int) -> dict:
    pred = predict_rollouts(model, bundle, val_idx, steps=steps, device=device, batch=16)
    return score_predictions(pred, bundle, val_idx, leads=(1, 4, 8))


def _lead(metrics: dict, day: str, key: str):
    return metrics.get("leads", {}).get(day, {}).get(key, float("nan"))


def run_training(
    which: str,
    nc_path: str,
    stats_path: str,
    out_dir: str,
    epochs: int | None = None,
    batch_size: int = 64,
    val_windows: int = 256,
    device: str = "cuda",
    commit=None,
    split: str = "v3_fold0",
    final_path: str | None = None,
) -> dict:
    which = str(which)
    if which not in ("direct", "ar"):
        raise ValueError(which)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best.pt"
    latest_path = out / "latest.pt"
    metrics_path = out / "metrics.jsonl"
    if epochs is None:
        epochs = 50 if which == "direct" else 55

    bundle = load_bundle(nc_path, stats_path, split=split)
    print(
        f"{which} split {split} train_t0 {len(bundle['train_t0'])} val_t0 {len(bundle['val_t0'])}",
        flush=True,
    )
    model = DirectRegimeNetV3() if which == "direct" else IndiaFiLMUNetV3()
    _install(model, bundle)
    name = "DirectRegimeNet-V3" if which == "direct" else AR_NAME
    print(f"{name} parameters {model.n_parameters()}", flush=True)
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
    if latest_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        if "ema_state" in saved:
            ema.shadow = {k: v.to(device) for k, v in saved["ema_state"].items()}
    weights = torch.tensor(CHANNEL_WEIGHTS, dtype=torch.float32)
    schedule = "direct" if which == "direct" else "auto"
    criterion = MetricAlignedV3Loss(torch.from_numpy(np.asarray(bundle["std"], dtype=np.float32)), schedule=schedule, channel_weights=weights).to(device)
    val_idx = monitor_t0(bundle["val_t0"], val_windows)
    if start >= epochs:
        return {"status": "already_done", "best_score": best_score, "which": which}

    opt = None
    opt_stage = None
    dataset_k = 10 if which == "direct" else 8
    loader = _loader(bundle, dataset_k, batch_size, seed=0)
    history = []
    for epoch in range(start + 1, epochs + 1):
        if which == "direct":
            stage = {"start": 1, "end": epochs, "k": 10, "lr0": 1e-3, "lr1": 1e-5, "clip": 1.0, "wd": 2e-4}
        else:
            stage = next(row for row in AR_STAGES if row["start"] <= epoch <= row["end"])
        if opt_stage != stage["start"]:
            opt = torch.optim.AdamW(model.parameters(), lr=stage["lr0"], weight_decay=float(stage["wd"]))
            opt_stage = stage["start"]
        lr = _cosine(epoch, stage["start"], stage["end"], stage["lr0"], stage["lr1"])
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        total = 0.0
        n_batches = 0
        k = int(stage["k"])
        for x, y, sc in loader:
            x, y, sc = x.to(device), y.to(device), sc.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model.predict(x, sc, steps=k) if which == "direct" else model.rollout(x, sc, steps=k)
            loss = criterion(pred, y[:, :k])["loss"]
            if not torch.isfinite(loss):
                _atomic(latest_path, {"epoch": epoch - 1, "best_score": best_score, "raw_state": {key: v.detach().cpu() for key, v in model.state_dict().items()}, "ema_state": ema.state()})
                if commit:
                    commit()
                raise RuntimeError(f"non-finite loss at epoch {epoch} batch {n_batches}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(stage["clip"]))
            opt.step()
            ema.update(model)
            total += float(loss.detach())
            n_batches += 1
        mean_loss = total / max(n_batches, 1)

        eval_model = DirectRegimeNetV3() if which == "direct" else IndiaFiLMUNetV3()
        eval_model.load_state_dict(ema.state())
        eval_model.to(device).eval()
        if which == "direct":
            pred = []
            data = bundle["data"]
            with torch.no_grad():
                for i in range(0, len(val_idx), 16):
                    sl = val_idx[i : i + 16]
                    xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
                    sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
                    y = eval_model.predict(torch.from_numpy(xs).to(device), torch.from_numpy(sc).to(device), steps=8)
                    pred.append(y.detach().float().cpu().numpy())
            metrics = score_predictions(np.concatenate(pred, axis=0), bundle, val_idx, leads=(1, 4, 8))
        else:
            metrics = _score_model(eval_model, bundle, val_idx, device, steps=8)
        del eval_model
        score = float(metrics["score"])
        row = {
            "epoch": epoch,
            "which": which,
            "k": k,
            "loss": mean_loss,
            "lr": lr,
            "score": score,
            "ss1": _lead(metrics, "1", "ss_mean"),
            "ss4": _lead(metrics, "4", "ss_mean"),
            "ss8": _lead(metrics, "8", "ss_mean"),
            "csi10": [_lead(metrics, d, "csi10") for d in ("1", "4", "8")],
            "csi25": [_lead(metrics, d, "csi25") for d in ("1", "4", "8")],
            "grad_ratio": [_lead(metrics, d, "grad_ratio") for d in ("1", "4", "8")],
        }
        improved = np.isfinite(score) and score > best_score
        if improved:
            best_score = score
        payload = {
            "model_name": name,
            "which": which,
            "split": split,
            "epoch": epoch,
            "score": score,
            "best_score": best_score,
            "raw_state": {key: v.detach().cpu() for key, v in model.state_dict().items()},
            "ema_state": ema.state(),
            "state_dict": ema.state(),
            "val_metrics": row,
            "channel_weights": list(CHANNEL_WEIGHTS),
        }
        _atomic(latest_path, payload)
        if improved:
            _atomic(best_path, payload)
            if final_path:
                Path(final_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(best_path, final_path)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if commit:
            commit()
        history.append(row)
        print(
            f"epoch {epoch} loss {mean_loss:.4f} ss1 {row['ss1']:.3f} ss4 {row['ss4']:.3f} "
            f"ss8 {row['ss8']:.3f} csi10 {row['csi10'][0]:.3f}/{row['csi10'][1]:.3f}/{row['csi10'][2]:.3f} "
            f"grad {row['grad_ratio'][0]:.2f}/{row['grad_ratio'][1]:.2f}/{row['grad_ratio'][2]:.2f} "
            f"score {score:.4f} lr {lr:.2e}",
            flush=True,
        )
    if final_path and best_path.exists() and not Path(final_path).exists():
        shutil.copyfile(best_path, final_path)
        if commit:
            commit()
    return {"status": "done", "which": which, "best_score": best_score, "best": str(best_path), "history": history}


def smoke(device: str = "cpu") -> None:
    """One backward on each V3 model. Confirms the graph before a GPU job."""
    bundle = load_bundle(split="v3_fold0")
    weights = torch.tensor(CHANNEL_WEIGHTS, dtype=torch.float32)
    for which, steps, schedule in (("direct", 2, "direct"), ("ar", 2, "stage4")):
        model = DirectRegimeNetV3() if which == "direct" else IndiaFiLMUNetV3()
        _install(model, bundle)
        model.to(device).train()
        ds = WindowDataset(bundle, bundle["train_t0"][:4], k=steps, seed=0, direct_index=True)
        x, y, sc = ds[0]
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)
        sc = sc.unsqueeze(0).to(device)
        criterion = MetricAlignedV3Loss(torch.from_numpy(bundle["std"]), schedule=schedule, channel_weights=weights).to(device)
        pred = model.predict(x, sc, steps=steps) if which == "direct" else model.rollout(x, sc, steps=steps)
        loss = criterion(pred, y)["loss"]
        loss.backward()
        grad = float(sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None))
        print(f"smoke {which} params {model.n_parameters()} loss {float(loss.detach()):.4f} grad {grad:.4f} finite {bool(torch.isfinite(pred).all())}", flush=True)
        if not torch.isfinite(loss) or grad <= 0 or not torch.isfinite(pred).all():
            raise RuntimeError(f"smoke failed for {which}")
        zero = torch.zeros(1, 6, 32, 36, device=device)
        model.eval()
        with torch.no_grad():
            base = model(x, sc, steps=2, perturbation=None)
            null = model(x, sc, steps=2, perturbation=zero)
        if not torch.equal(base, null):
            raise RuntimeError(f"null shock is not bitwise for {which}")
        print(f"smoke {which} null max {float((base - null).abs().max())}", flush=True)
