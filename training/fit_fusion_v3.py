"""Fit V3 scale-separated fusion weights on 2020–2021.

Day 1 stays pure autoregression. Alpha is 0 through lead index 2 and at most
0.25 after that. Beta stays inside the lead cap. A candidate is kept only when
that channel's gradient ratio is at least 0.85. Rain gain is fit afterwards
and rejected when it cuts precipitation skill by more than 0.002.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.fusion_v3 import MAX_BETA, scale_separated_fuse_v3
from training.dataset import load_bundle
from training.metrics import _csi, _grad_ratio, lat_weights

ROOT = Path(__file__).resolve().parents[1]
ALPHA_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
GAIN_GRID = tuple(float(x) for x in np.linspace(0.0, 0.35, 8))


def _split(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = torch.from_numpy(np.ascontiguousarray(field, dtype=np.float32))
    coarse = torch.nn.functional.interpolate(
        torch.nn.functional.avg_pool2d(t, 4, 4),
        size=(32, 36),
        mode="bilinear",
        align_corners=False,
    ).numpy()
    return coarse, field - coarse


def _rmse(pred: np.ndarray, true: np.ndarray, wlat: np.ndarray) -> float:
    err = pred.astype(np.float64) - true.astype(np.float64)
    w = wlat.reshape(1, -1, 1)
    return float(np.sqrt((err ** 2 * w).mean()))


def fit_scales(ar: np.ndarray, direct: np.ndarray, truth: np.ndarray, wlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ar, direct, truth are [N, 10, 6, 32, 36]."""
    beta = np.zeros((10, 6), np.float32)
    alpha = np.zeros((10, 6), np.float32)
    steps = min(10, ar.shape[1], direct.shape[1], truth.shape[1])
    for k in range(steps):
        cap = float(MAX_BETA[k])
        beta_grid = np.linspace(0.0, cap, 9) if cap > 0 else np.array([0.0])
        alpha_grid = (0.0,) if k <= 2 else ALPHA_GRID
        ar_c, ar_f = _split(ar[:, k])
        di_c, di_f = _split(direct[:, k])
        for c in range(6):
            best = (0.0, 0.0, 1e18)
            true = truth[:, k, c]
            base_grad = _grad_ratio(ar[:, k, c : c + 1], truth[:, k, c : c + 1])
            for b in beta_grid:
                for a in alpha_grid:
                    fused = (1.0 - a) * ar_f[:, c] + a * di_f[:, c] + (1.0 - b) * ar_c[:, c] + b * di_c[:, c]
                    grad = _grad_ratio(fused[:, None], true[:, None])
                    if not np.isfinite(grad) or grad < 0.85:
                        continue
                    err = _rmse(fused, true, wlat)
                    if err < best[2]:
                        best = (float(b), float(a), err)
            if best[2] >= 1e17:
                # No mix cleared the sharpness gate. Stay on the autoregressive field.
                beta[k, c] = 0.0
                alpha[k, c] = 0.0
                print(f"lead {k+1} ch {c} kept AR grad {base_grad:.3f}", flush=True)
            else:
                beta[k, c] = best[0]
                alpha[k, c] = best[1]
    beta[0] = 0.0
    alpha[0] = 0.0
    alpha[:3] = 0.0
    return beta, alpha


def _tp_skill(pred: np.ndarray, true: np.ndarray, pers: np.ndarray, clim: np.ndarray, wlat: np.ndarray) -> tuple[float, float, float]:
    rm = _rmse(pred, true, wlat)
    rp = _rmse(pers, true, wlat)
    rc = _rmse(clim, true, wlat)
    ss = 1.0 - rm / max(min(rp, rc), 1e-6)
    return ss, _csi(pred, true, 10.0), _csi(pred, true, 25.0)


def fit_gain(tp_fused, tp_true, tp_pers, tp_clim, wlat) -> np.ndarray:
    gain = np.zeros(10, np.float32)
    for k in range(1, min(10, tp_fused.shape[1])):
        base_ss, _, _ = _tp_skill(tp_fused[:, k], tp_true[:, k], tp_pers[:, k], tp_clim[:, k], wlat)
        best_g, best_obj = 0.0, -1e9
        for g in GAIN_GRID:
            pred = tp_fused[:, k] + g * np.maximum(tp_fused[:, k] - 4.5, 0.0)
            ss, c10, c25 = _tp_skill(pred, tp_true[:, k], tp_pers[:, k], tp_clim[:, k], wlat)
            if ss < base_ss - 0.002:
                continue
            obj = 0.65 * ss + 0.35 * (0.5 * c10 + 0.5 * c25)
            if obj > best_obj:
                best_obj, best_g = obj, float(g)
        gain[k] = best_g
    return gain


def fuse_numpy(ar, direct, beta, alpha, gain) -> np.ndarray:
    y = scale_separated_fuse_v3(
        torch.from_numpy(np.ascontiguousarray(ar, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(direct, dtype=np.float32)),
        torch.from_numpy(beta.astype(np.float32)),
        torch.from_numpy(alpha.astype(np.float32)),
        torch.from_numpy(gain.astype(np.float32)),
    )
    return y.numpy()


def _load(cls, path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, int(ckpt.get("epoch", -1)), float(ckpt.get("best_score", float("nan")))


@torch.no_grad()
def roll_forecasts(model, bundle, t0, steps: int, device: str, batch: int, method: str) -> np.ndarray:
    data = bundle["data"]
    call = model.rollout if method == "rollout" else model.predict
    outs = []
    for i in range(0, len(t0), batch):
        sl = t0[i : i + batch]
        xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
        sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
        y = call(torch.from_numpy(xs).to(device), torch.from_numpy(sc).to(device), steps=steps)
        outs.append(y.float().cpu().numpy())
        if (i // batch) % 20 == 0:
            print(f"  {method} {min(i + batch, len(t0))}/{len(t0)}", flush=True)
    return np.concatenate(outs, axis=0)


def _climate_cube(bundle, t0, steps: int) -> np.ndarray:
    from model.climatology import physical_climate

    frames = []
    for lead in range(1, steps + 1):
        idx = t0 + lead
        frames.append(
            physical_climate(
                bundle["clim_weights"],
                bundle["clim_log_tp_weights"],
                bundle["sin"][idx],
                bundle["cos"][idx],
            )
        )
    return np.stack(frames, axis=1).astype(np.float32)


def _line(tag: str, scored: dict) -> None:
    leads = scored["leads"]
    print(
        f"{tag} ss {leads['1']['ss_mean']:.4f} {leads['4']['ss_mean']:.4f} {leads['8']['ss_mean']:.4f} "
        f"csi10 {leads['1']['csi10']:.4f}/{leads['4']['csi10']:.4f}/{leads['8']['csi10']:.4f} "
        f"csi25 {leads['1']['csi25']:.4f}/{leads['4']['csi25']:.4f}/{leads['8']['csi25']:.4f} "
        f"score {scored['score']:.4f}",
        flush=True,
    )


def fit_pair(ar, direct, truth, pers, clim, wlat) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    beta, alpha = fit_scales(ar, direct, truth, wlat)
    coarse = fuse_numpy(ar, direct, beta, alpha, np.zeros(10, np.float32))
    gain = fit_gain(coarse[:, :, 1], truth[:, :, 1], pers[:, :, 1], clim[:, :, 1], wlat)
    fused = fuse_numpy(ar, direct, beta, alpha, gain)
    return beta, alpha, gain, fused


def save_table(path: Path, beta, alpha, gain, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "beta_coarse": beta.tolist(),
                "alpha_fine": alpha.tolist(),
                "gain_rain": gain.tolist(),
                "note": note,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {path}", flush=True)


def main() -> None:
    from training.metrics import score_predictions

    device = "cpu"
    torch.set_num_threads(4)
    bundle = load_bundle(split="v3_fold0")
    t0 = bundle["val_t0"]
    steps = 10
    truth = np.stack([bundle["data"][int(t) + 1 : int(t) + 1 + steps] for t in t0]).astype(np.float32)
    pers = np.stack([np.repeat(bundle["data"][int(t)][None], steps, axis=0) for t in t0]).astype(np.float32)
    clim = _climate_cube(bundle, t0, steps)
    wlat = lat_weights(bundle["lat"])

    from model.direct_regime_net import DirectRegimeNetV3
    from model.film_unet import IndiaFiLMUNet
    from model.film_unet_v3 import IndiaFiLMUNetV3

    ar_path = ROOT / "weights" / "ar_v3_fold0.pt"
    di_path = ROOT / "weights" / "direct_v3_fold0.pt"
    v1_path = ROOT / "weights" / "india_film_unet_seed42.pt"
    ar_model, ar_epoch, ar_score = _load(IndiaFiLMUNetV3, ar_path)
    di_model, di_epoch, di_score = _load(DirectRegimeNetV3, di_path)
    v1_model, v1_epoch, _ = _load(IndiaFiLMUNet, v1_path)
    print(
        f"checkpoints ar_v3 epoch {ar_epoch} score {ar_score:.4f} "
        f"direct epoch {di_epoch} score {di_score:.4f} v1 epoch {v1_epoch}",
        flush=True,
    )
    cache = ROOT / "logs" / "v3_rollouts_fold0.npz"
    meta = {"ar_epoch": ar_epoch, "direct_epoch": di_epoch, "v1_epoch": v1_epoch}
    fresh = False
    if cache.exists():
        saved = np.load(cache)
        fresh = all(int(saved[k]) == v for k, v in meta.items())
    if fresh:
        ar = saved["ar_v3"]
        direct = saved["direct_v3"]
        ar_v1 = saved["ar_v1"]
        print("loaded cached rollouts", ar.shape, flush=True)
    else:
        print(f"rolling {len(t0)} windows", flush=True)
        ar = roll_forecasts(ar_model.to(device), bundle, t0, steps, device, 4, "rollout")
        direct = roll_forecasts(di_model.to(device), bundle, t0, steps, device, 8, "predict")
        ar_v1 = roll_forecasts(v1_model.to(device), bundle, t0, steps, device, 4, "rollout")
        np.savez_compressed(cache, ar_v3=ar, direct_v3=direct, ar_v1=ar_v1, **meta)
        print("cached", cache, flush=True)

    blend = 0.5 * (ar_v1 + ar)
    print("fitting V3-AR + Direct-V3", flush=True)
    b_v3, a_v3, g_v3, fused_v3 = fit_pair(ar, direct, truth, pers, clim, wlat)
    print("fitting (V1-AR + V3-AR) / 2 + Direct-V3", flush=True)
    b_bl, a_bl, g_bl, fused_bl = fit_pair(blend, direct, truth, pers, clim, wlat)
    skill_ar = score_predictions(ar, bundle, t0, leads=(1, 4, 8))
    skill_di = score_predictions(direct, bundle, t0, leads=(1, 4, 8))
    skill_v1 = score_predictions(ar_v1, bundle, t0, leads=(1, 4, 8))
    skill_v3 = score_predictions(fused_v3, bundle, t0, leads=(1, 4, 8))
    skill_bl = score_predictions(fused_bl, bundle, t0, leads=(1, 4, 8))
    _line("ar_v3", skill_ar)
    _line("direct_v3", skill_di)
    _line("ar_v1", skill_v1)
    _line("fused_v3", skill_v3)
    _line("fused_blend", skill_bl)
    use_blend = float(skill_bl["score"]) > float(skill_v3["score"])
    winner = "blend" if use_blend else "v3_ar"
    print(f"winner {winner}", flush=True)
    note_v3 = "Fold-0 V3-AR fused with DirectRegimeNetV3. Day-1 weights locked at 0."
    note_bl = "Fold-0 mean of V1-AR and V3-AR fused with DirectRegimeNetV3. Day-1 weights locked at 0."
    save_table(ROOT / "weights" / "fusion_v3_fold0_arv3.json", b_v3, a_v3, g_v3, note_v3)
    save_table(ROOT / "weights" / "fusion_v3_fold0_blend.json", b_bl, a_bl, g_bl, note_bl)
    if use_blend:
        save_table(ROOT / "weights" / "fusion_v3_fold0.json", b_bl, a_bl, g_bl, note_bl)
    else:
        save_table(ROOT / "weights" / "fusion_v3_fold0.json", b_v3, a_v3, g_v3, note_v3)
    summary = {
        "winner": winner,
        "ar_epoch": ar_epoch,
        "direct_epoch": di_epoch,
        "ar_v3": {k: skill_ar["leads"][k]["ss_mean"] for k in ("1", "4", "8")},
        "direct_v3": {k: skill_di["leads"][k]["ss_mean"] for k in ("1", "4", "8")},
        "ar_v1": {k: skill_v1["leads"][k]["ss_mean"] for k in ("1", "4", "8")},
        "fused_v3": {k: skill_v3["leads"][k]["ss_mean"] for k in ("1", "4", "8")},
        "fused_blend": {k: skill_bl["leads"][k]["ss_mean"] for k in ("1", "4", "8")},
        "fused_v3_score": skill_v3["score"],
        "fused_blend_score": skill_bl["score"],
        "beta_v3": b_v3.tolist(),
        "alpha_v3": a_v3.tolist(),
        "gain_v3": g_v3.tolist(),
        "beta_blend": b_bl.tolist(),
        "alpha_blend": a_bl.tolist(),
        "gain_blend": g_bl.tolist(),
    }
    out = ROOT / "logs" / "fusion_v3_fit_fold0.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
