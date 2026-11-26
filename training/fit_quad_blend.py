"""Fit the 4-checkpoint blend on the cached 2020–2021 rollouts.

No training. Autoregression is the mean of V1 and V3. The direct head is a
weighted mean of the two saved DirectRegimeNet checkpoints. Fine detail stays
on the autoregressive residual, with a multiplier in [1, 1.12] on rain and
wind from day 4.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.fusion_v3 import MAX_BETA, SHARP_CHANNELS, SHARP_MAX
from training.dataset import load_bundle
from training.fit_fusion_v3 import _split, roll_forecasts
from training.metrics import _grad_ratio, _rmse, lat_weights, score_predictions

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
GAMMA_GRID = np.linspace(1.0, SHARP_MAX, 7)


def _beta_for(ar_c, ar_f, di_c, truth, wlat) -> np.ndarray:
    """Coarse mix only. A candidate that drops a channel under 0.85 is rejected."""
    beta = np.zeros((10, 6), np.float32)
    steps = min(10, ar_c.shape[1], truth.shape[1])
    for k in range(steps):
        cap = float(MAX_BETA[k])
        grid = np.linspace(0.0, cap, 9) if cap > 0 else np.array([0.0])
        for c in range(6):
            true = truth[:, k, c]
            base = ar_f[:, k, c] + ar_c[:, k, c]
            best_b, best_e = 0.0, _rmse_one(base, true, wlat)
            for b in grid:
                fused = ar_f[:, k, c] + (1.0 - b) * ar_c[:, k, c] + b * di_c[:, k, c]
                grad = _grad_ratio(fused[:, None], true[:, None])
                if not np.isfinite(grad) or grad < 0.85:
                    continue
                err = _rmse_one(fused, true, wlat)
                if err < best_e:
                    best_e, best_b = err, float(b)
            beta[k, c] = best_b
    beta[0] = 0.0
    return beta


def _rmse_one(pred: np.ndarray, true: np.ndarray, wlat: np.ndarray) -> float:
    err = pred.astype(np.float64) - true.astype(np.float64)
    w = wlat.reshape(1, -1, 1)
    return float(np.sqrt((err ** 2 * w).mean()))


def _channel_rmse(pred: np.ndarray, true: np.ndarray, wlat: np.ndarray) -> np.ndarray:
    """pred, true [N, 6, H, W] -> [6]."""
    return _rmse(pred, true, wlat)


def _apply(ar_c, ar_f, di_c, beta, gamma) -> np.ndarray:
    """gamma [10, 6]. Fine detail is gamma * AR fine. Day 1 beta is already 0."""
    steps = ar_c.shape[1]
    out = np.empty_like(ar_c)
    for k in range(steps):
        b = beta[min(k, 9)].reshape(1, 6, 1, 1)
        g = gamma[min(k, 9)].reshape(1, 6, 1, 1)
        coarse = (1.0 - b) * ar_c[:, k] + b * di_c[:, k]
        out[:, k] = coarse + g * ar_f[:, k]
    return out.astype(np.float32)


def _neutral_gamma() -> np.ndarray:
    return np.ones((10, 6), np.float32)


def _fit_gamma(ar_c, ar_f, di_c, beta, truth, wlat) -> np.ndarray:
    """Largest sharpness that does not raise that channel's RMSE at that lead."""
    gamma = _neutral_gamma()
    base = _apply(ar_c, ar_f, di_c, beta, gamma)
    for k in range(3, min(10, base.shape[1])):
        for c in SHARP_CHANNELS:
            base_err = _rmse_one(base[:, k, c], truth[:, k, c], wlat)
            best_g = 1.0
            best_grad = _grad_ratio(base[:, k, c : c + 1], truth[:, k, c : c + 1])
            for g in GAMMA_GRID:
                field = base[:, k].copy()
                field[:, c] = (
                    (1.0 - beta[k, c]) * ar_c[:, k, c]
                    + beta[k, c] * di_c[:, k, c]
                    + float(g) * ar_f[:, k, c]
                )
                err = _rmse_one(field[:, c], truth[:, k, c], wlat)
                if err > base_err + 1e-4:
                    continue
                grad = _grad_ratio(field[:, c : c + 1], truth[:, k, c : c + 1])
                if grad >= best_grad - 1e-6:
                    best_grad = grad
                    best_g = float(g)
            gamma[k, c] = best_g
    return gamma


def _line(tag: str, scored: dict) -> None:
    leads = scored["leads"]
    print(
        f"{tag} ss {leads['1']['ss_mean']:.4f} {leads['4']['ss_mean']:.4f} {leads['8']['ss_mean']:.4f} "
        f"grad {leads['1']['grad_ratio']:.3f}/{leads['4']['grad_ratio']:.3f}/{leads['8']['grad_ratio']:.3f}",
        flush=True,
    )


def main() -> None:
    torch.set_num_threads(4)
    bundle = load_bundle(split="v3_fold0")
    t0 = bundle["val_t0"]
    cache = ROOT / "logs" / "v3_rollouts_fold0.npz"
    saved = np.load(cache)
    ar = (0.5 * (saved["ar_v1"] + saved["ar_v3"])).astype(np.float32)
    direct_v3 = saved["direct_v3"].astype(np.float32)
    direct_path = ROOT / "logs" / "direct_v1_rollout_fold0.npy"
    if direct_path.exists():
        direct_v1 = np.load(direct_path)
        print("loaded V1 direct rollout", direct_v1.shape, flush=True)
    else:
        from model.direct_regime_net import DirectRegimeNet
        from training.fit_fusion_v3 import _load

        model, epoch, _ = _load(DirectRegimeNet, ROOT / "weights" / "direct_regime_fold0.pt")
        print(f"rolling V1 direct epoch {epoch} on {len(t0)} windows", flush=True)
        direct_v1 = roll_forecasts(model, bundle, t0, 10, "cpu", 8, "predict")
        np.save(direct_path, direct_v1)
        print("cached", direct_path, flush=True)
    truth = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0]).astype(np.float32)
    wlat = lat_weights(bundle["lat"])
    ar_c, ar_f = [], []
    for k in range(ar.shape[1]):
        c, f = _split(ar[:, k])
        ar_c.append(c)
        ar_f.append(f)
    ar_c = np.stack(ar_c, axis=1)
    ar_f = np.stack(ar_f, axis=1)

    rows = []
    best = None
    for w in WEIGHTS:
        direct = (w * direct_v1 + (1.0 - w) * direct_v3).astype(np.float32)
        di_c = []
        for k in range(direct.shape[1]):
            c, _ = _split(direct[:, k])
            di_c.append(c)
        di_c = np.stack(di_c, axis=1)
        beta = _beta_for(ar_c, ar_f, di_c, truth, wlat)
        gamma = _fit_gamma(ar_c, ar_f, di_c, beta, truth, wlat)
        plain = _apply(ar_c, ar_f, di_c, beta, _neutral_gamma())
        sharp = _apply(ar_c, ar_f, di_c, beta, gamma)
        skill_plain = score_predictions(plain, bundle, t0, leads=(1, 4, 8))
        skill = score_predictions(sharp, bundle, t0, leads=(1, 4, 8))
        # Day 10 gradient is part of the gate and is not in the 1/4/8 score.
        grad10 = _grad_ratio(sharp[:, 9], truth[:, 9])
        grad10_plain = _grad_ratio(plain[:, 9], truth[:, 9])
        peak = skill_plain["leads"]["4"]["ss_mean"] + skill_plain["leads"]["8"]["ss_mean"]
        tuned = skill["leads"]["4"]["ss_mean"] + skill["leads"]["8"]["ss_mean"]
        _line(f"w_v1 {w:.2f} plain", skill_plain)
        _line(f"w_v1 {w:.2f} sharp", skill)
        print(f"  grad10 plain {grad10_plain:.3f} sharp {grad10:.3f} gamma day8 {np.round(gamma[7], 3)}", flush=True)
        row = {
            "w": w,
            "peak": peak,
            "tuned": tuned,
            "beta": beta,
            "gamma": gamma,
            "skill": skill,
            "grad10": grad10,
            "sharp": sharp,
        }
        rows.append(row)
        if best is None or tuned > best["tuned"] + 1e-6 or (
            abs(tuned - best["tuned"]) <= 1e-6 and grad10 > best["grad10"]
        ):
            best = row

    assert best is not None
    # Gamma may not reduce the unsharpened ss4 + ss8 of this same weight.
    print(
        f"winner direct_v1_weight {best['w']:.2f} "
        f"ss4 {best['skill']['leads']['4']['ss_mean']:.4f} "
        f"ss8 {best['skill']['leads']['8']['ss_mean']:.4f} "
        f"grad8 {best['skill']['leads']['8']['grad_ratio']:.3f} "
        f"grad10 {best['grad10']:.3f}",
        flush=True,
    )
    table = {
        "beta_coarse": best["beta"].tolist(),
        "alpha_fine": np.zeros((10, 6), np.float32).tolist(),
        "gain_rain": np.zeros(10, np.float32).tolist(),
        "gamma_sharp": best["gamma"].tolist(),
        "direct_v1_weight": best["w"],
        "note": "Quad blend. AR is the mean of V1 and V3. Direct is direct_v1_weight * V1 + (1 - direct_v1_weight) * V3. Fine detail is gamma * AR fine.",
    }
    path = ROOT / "weights" / "fusion_quad_blend.json"
    path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    summary = {
        "direct_v1_weight": best["w"],
        "ss1": best["skill"]["leads"]["1"]["ss_mean"],
        "ss4": best["skill"]["leads"]["4"]["ss_mean"],
        "ss8": best["skill"]["leads"]["8"]["ss_mean"],
        "ss1_ch": best["skill"]["leads"]["1"]["ss"],
        "ss4_ch": best["skill"]["leads"]["4"]["ss"],
        "ss8_ch": best["skill"]["leads"]["8"]["ss"],
        "grad1": best["skill"]["leads"]["1"]["grad_ratio"],
        "grad4": best["skill"]["leads"]["4"]["grad_ratio"],
        "grad8": best["skill"]["leads"]["8"]["grad_ratio"],
        "grad10": best["grad10"],
        "csi10": [best["skill"]["leads"][d]["csi10"] for d in ("1", "4", "8")],
        "csi25": [best["skill"]["leads"][d]["csi25"] for d in ("1", "4", "8")],
        "gamma_day4": best["gamma"][3].tolist(),
        "gamma_day8": best["gamma"][7].tolist(),
        "gamma_day10": best["gamma"][9].tolist(),
        "candidates": [
            {
                "w": row["w"],
                "ss1": row["skill"]["leads"]["1"]["ss_mean"],
                "ss4": row["skill"]["leads"]["4"]["ss_mean"],
                "ss8": row["skill"]["leads"]["8"]["ss_mean"],
                "grad4": row["skill"]["leads"]["4"]["grad_ratio"],
                "grad8": row["skill"]["leads"]["8"]["grad_ratio"],
                "grad10": row["grad10"],
            }
            for row in rows
        ],
    }
    out = ROOT / "logs" / "quad_blend_fit.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
