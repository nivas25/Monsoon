"""Latitude-weighted skill against persistence and the 6-harmonic anchor.

Skill uses the same latitude weights as monsoon_r1.scoring.rmse_lat:
cos(lat) normalised to mean 1, then RMSE pooled over windows.
"""

from __future__ import annotations

import numpy as np
import torch

from model.climatology import physical_climate

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")


def lat_weights(lat: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(lat.astype(np.float64)))
    return w / w.mean()


def _rmse(pred: np.ndarray, true: np.ndarray, wlat: np.ndarray) -> np.ndarray:
    """pred, true [N, 6, H, W] -> RMSE [6]."""
    err = pred.astype(np.float64) - true.astype(np.float64)
    w = wlat.reshape(1, 1, -1, 1)
    return np.sqrt((err ** 2 * w).mean(axis=(0, 2, 3)))


def _csi(pred: np.ndarray, true: np.ndarray, thr: float) -> float:
    p = pred >= thr
    t = true >= thr
    h = int(np.count_nonzero(p & t))
    den = h + int(np.count_nonzero(~p & t)) + int(np.count_nonzero(p & ~t))
    return float("nan") if den == 0 else float(h / den)


def _grad_ratio(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean spatial-gradient magnitude of pred divided by the same for truth."""

    def mag(a: np.ndarray) -> np.ndarray:
        dx = np.abs(np.diff(a, axis=-1)).mean(axis=(-1, -2))
        dy = np.abs(np.diff(a, axis=-2)).mean(axis=(-1, -2))
        return 0.5 * (dx + dy)

    gp = mag(pred.astype(np.float64))
    gt = mag(true.astype(np.float64))
    return float(np.mean(gp / np.maximum(gt, 1e-6)))


def _std_ratio(pred: np.ndarray, true: np.ndarray) -> float:
    sp = pred.astype(np.float64).std(axis=(-1, -2))
    st = true.astype(np.float64).std(axis=(-1, -2))
    return float(np.mean(sp / np.maximum(st, 1e-6)))


def monitor_t0(t0: np.ndarray, n: int = 256) -> np.ndarray:
    t0 = np.asarray(t0)
    if len(t0) <= n:
        return t0
    idx = np.linspace(0, len(t0) - 1, n).astype(np.int64)
    return t0[idx]


@torch.no_grad()
def predict_rollouts(model, bundle: dict, t0: np.ndarray, steps: int, device: str, batch: int = 16) -> np.ndarray:
    model.eval()
    data = bundle["data"]
    outs = []
    for i in range(0, len(t0), batch):
        sl = t0[i : i + batch]
        xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
        sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
        y = model.rollout(torch.from_numpy(xs).to(device), torch.from_numpy(sc).to(device), steps=steps)
        outs.append(y.detach().float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def score_predictions(pred: np.ndarray, bundle: dict, t0: np.ndarray, leads=(1, 4, 8)) -> dict:
    """pred [N, steps, 6, H, W] is the forecast for days t0+1 ... ."""
    data = bundle["data"]
    wlat = lat_weights(bundle["lat"])
    std = bundle["std"].astype(np.float64)
    per_lead = {}
    ss_all = []
    csi_all = []
    for lead in leads:
        if pred.shape[1] < lead:
            continue
        idx = t0 + lead
        hat = pred[:, lead - 1]
        true = data[idx]
        pers = data[t0]
        clim = physical_climate(bundle["clim_weights"], bundle["clim_log_tp_weights"], bundle["sin"][idx], bundle["cos"][idx])
        rm = _rmse(hat, true, wlat)
        rp = _rmse(pers, true, wlat)
        rc = _rmse(clim, true, wlat)
        best = np.minimum(rp, rc)
        ss = 1.0 - rm / np.maximum(best, 1e-6)
        c10_m = _csi(hat[:, 1], true[:, 1], 10.0)
        c10_p = _csi(pers[:, 1], true[:, 1], 10.0)
        c10_c = _csi(clim[:, 1], true[:, 1], 10.0)
        c25_m = _csi(hat[:, 1], true[:, 1], 25.0)
        c25_p = _csi(pers[:, 1], true[:, 1], 25.0)
        c25_c = _csi(clim[:, 1], true[:, 1], 25.0)
        ref = np.nanmax([c10_p, c10_c])
        csi_ss = float((c10_m - ref) / (1.0 - ref)) if np.isfinite(ref) and ref < 1 else float("nan")
        per_lead[str(lead)] = {
            "rmse": [float(v) for v in rm],
            "rmse_persist": [float(v) for v in rp],
            "rmse_clim": [float(v) for v in rc],
            "nrmse": [float(v) for v in rm / std],
            "ss": [float(v) for v in ss],
            "ss_mean": float(np.mean(ss)),
            "csi10": c10_m,
            "csi10_persist": c10_p,
            "csi10_clim": c10_c,
            "csi25": c25_m,
            "csi25_persist": c25_p,
            "csi25_clim": c25_c,
            "csi_skill": csi_ss,
            "grad_ratio": _grad_ratio(hat, true),
            "std_ratio": _std_ratio(hat, true),
        }
        ss_all.append(float(np.mean(ss)))
        if np.isfinite(csi_ss):
            csi_all.append(csi_ss)
    mean_ss = float(np.mean(ss_all)) if ss_all else float("nan")
    mean_csi = float(np.mean(csi_all)) if csi_all else float("nan")
    score = mean_ss + 0.25 * mean_csi if np.isfinite(mean_ss) and np.isfinite(mean_csi) else mean_ss
    return {
        "leads": per_lead,
        "mean_ss": mean_ss,
        "mean_csi_skill": mean_csi,
        "score": float(score),
        "channels": list(CHANNELS),
    }
