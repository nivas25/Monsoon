"""Gate 1: fuse the V1 autoregressive rollout with DirectRegimeNet.

Day-1 beta is locked at 0. A fine-scale mix on rain and wind at days 6-10 is
kept only when sharpness and the shock score both survive.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.direct_regime_net import DirectRegimeNet
from model.film_unet import IndiaFiLMUNet
from model.fusion import MAX_BETA, scale_separated_fuse
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL
from monsoon_r1.scoring import causality_checks, causality_points, make_shock
from training.dataset import load_bundle
from training.evaluate import HEATWAVE_BOX, _heatwave, _monsoon_t0, _sharpness
from training.metrics import _grad_ratio, _rmse, _std_ratio, lat_weights, monitor_t0, score_predictions

ROOT = Path(__file__).resolve().parents[1]


def _load(cls, path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _roll(model, bundle, t0, steps, device, batch, method: str) -> np.ndarray:
    data = bundle["data"]
    outs = []
    call = model.rollout if method == "rollout" else model.predict
    for i in range(0, len(t0), batch):
        sl = t0[i : i + batch]
        xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
        sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
        y = call(torch.from_numpy(xs).to(device), torch.from_numpy(sc).to(device), steps=steps)
        outs.append(y.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def _split_np(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = torch.from_numpy(np.ascontiguousarray(field))
    coarse = torch.nn.functional.interpolate(
        torch.nn.functional.avg_pool2d(t, 4, 4),
        size=(32, 36),
        mode="bilinear",
        align_corners=False,
    )
    c = coarse.numpy()
    return c, field - c


def fit_beta(ar: np.ndarray, direct: np.ndarray, truth: np.ndarray, wlat: np.ndarray) -> np.ndarray:
    beta = np.zeros((10, 6), np.float32)
    for k in range(1, min(10, ar.shape[1])):
        cap = MAX_BETA[k]
        grid = np.linspace(0.0, cap, 9)
        ar_c, ar_f = _split_np(ar[:, k])
        di_c, _ = _split_np(direct[:, k])
        for c in range(6):
            best_b, best_e = 0.0, 1e18
            true = truth[:, k, c]
            for b in grid:
                fused = ar_f[:, c] + (1.0 - b) * ar_c[:, c] + b * di_c[:, c]
                err = _rmse(fused[:, None], true[:, None], wlat)[0]
                if err < best_e:
                    best_e, best_b = float(err), float(b)
            beta[k, c] = best_b
    return beta


def fit_alpha(ar, direct, truth, wlat, beta) -> np.ndarray:
    """Tiny fine mix on tp and the two winds, days 6-10 only. Others stay 0."""
    alpha = np.zeros((10, 6), np.float32)
    for k in range(5, min(10, ar.shape[1])):
        ar_c, ar_f = _split_np(ar[:, k])
        di_c, di_f = _split_np(direct[:, k])
        bk = beta[k]
        for c in (1, 2, 3):
            best_a, best_e = 0.0, 1e18
            true = truth[:, k, c]
            base = ar_f[:, c] + (1.0 - bk[c]) * ar_c[:, c] + bk[c] * di_c[:, c]
            for a in np.linspace(0.0, 0.35, 8):
                fused = base + a * (di_f[:, c] - ar_f[:, c])
                err = _rmse(fused[:, None], true[:, None], wlat)[0]
                if err < best_e:
                    best_e, best_a = float(err), float(a)
            alpha[k, c] = best_a
    return alpha


def _fuse_np(ar, direct, beta, alpha=None) -> np.ndarray:
    b = torch.from_numpy(beta.astype(np.float32))
    a = None if alpha is None else torch.from_numpy(alpha.astype(np.float32))
    y = scale_separated_fuse(torch.from_numpy(ar), torch.from_numpy(direct), b, a)
    return y.numpy()


def _one(model, bundle, t, pert, method):
    data = bundle["data"]
    x = torch.from_numpy(data[t - 2 : t + 1].astype(np.float32)).unsqueeze(0)
    sc = torch.tensor([[bundle["sin"][t], bundle["cos"][t]]], dtype=torch.float32)
    p = None if pert is None else torch.from_numpy(pert.astype(np.float32)).unsqueeze(0)
    call = model.rollout if method == "rollout" else model.predict
    with torch.no_grad():
        return call(x, sc, steps=10, perturbation=p)[0].detach().float().cpu().numpy()


def main() -> None:
    device = "cpu"
    bundle = load_bundle()
    t0 = bundle["val_t0"]
    truth = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0]).astype(np.float32)
    ar_model = _load(IndiaFiLMUNet, ROOT / "weights" / "india_film_unet_seed42.pt").to(device)
    di_model = _load(DirectRegimeNet, ROOT / "weights" / "direct_regime_fold0.pt").to(device)
    cache = ROOT / "logs" / "fusion_preds_fold0.npz"
    if cache.exists():
        saved = np.load(cache)
        ar = saved["ar"]
        direct = saved["direct"]
        print("loaded cached predictions", ar.shape, flush=True)
    else:
        print("predicting", len(t0), "windows", flush=True)
        ar = _roll(ar_model, bundle, t0, 10, device, 4, "rollout")
        direct = _roll(di_model, bundle, t0, 10, device, 8, "predict")
        np.savez_compressed(cache, ar=ar, direct=direct)
        print("cached predictions", cache, flush=True)
    wlat = lat_weights(bundle["lat"])
    beta = fit_beta(ar, direct, truth, wlat)
    alpha = fit_alpha(ar, direct, truth, wlat, beta)
    fused = _fuse_np(ar, direct, beta)
    fused_a = _fuse_np(ar, direct, beta, alpha)
    skill_ar = score_predictions(ar, bundle, t0, leads=(1, 4, 8))
    skill_di = score_predictions(direct, bundle, t0, leads=(1, 4, 8))
    skill = score_predictions(fused, bundle, t0, leads=(1, 4, 8))
    skill_a = score_predictions(fused_a, bundle, t0, leads=(1, 4, 8))
    sharp = _sharpness(fused, truth)
    sharp_a = _sharpness(fused_a, truth)
    # Fine alpha stays only when day-8 and day-10 gradients hold. Shock is checked after the causality loop.
    grad_ok = min(sharp_a[7]["grad_ratio"], sharp_a[9]["grad_ratio"]) >= 0.85
    score_ok = skill_a["score"] >= skill["score"]
    keep_alpha = grad_ok
    print("beta\n", np.round(beta, 3), flush=True)
    print("alpha\n", np.round(alpha, 3), "grad_ok", grad_ok, "score_ok", score_ok, flush=True)

    def _line(tag, sk):
        print(
            tag,
            "ss",
            round(sk["leads"]["1"]["ss_mean"], 3),
            round(sk["leads"]["4"]["ss_mean"], 3),
            round(sk["leads"]["8"]["ss_mean"], 3),
            "csi10",
            round(sk["leads"]["1"]["csi10"], 3),
            round(sk["leads"]["4"]["csi10"], 3),
            round(sk["leads"]["8"]["csi10"], 3),
            "csi25",
            round(sk["leads"]["1"]["csi25"], 3),
            round(sk["leads"]["4"]["csi25"], 3),
            round(sk["leads"]["8"]["csi25"], 3),
            "score",
            round(sk["score"], 4),
            flush=True,
        )

    _line("ar", skill_ar)
    _line("direct", skill_di)
    _line("coarse", skill)
    _line("alpha", skill_a)
    print("grad8", round(sharp[7]["grad_ratio"], 3), "grad8_a", round(sharp_a[7]["grad_ratio"], 3), flush=True)

    dates = _monsoon_t0(bundle, 8)
    std = bundle["std"]
    shock_rows = []
    null_max = 0.0
    use_alpha = None
    for t in dates:
        t = int(t)
        last = bundle["data"][t]
        specs = {
            "warm_bay": (make_shock("warm_ocean", last, std), BOX_BAY_OF_BENGAL),
            "arabian_winds": (make_shock("monsoon_stall", last, std), BOX_ARABIAN_SEA),
            "central_india_heatwave": (_heatwave(last), HEATWAVE_BOX),
        }
        base_ar = _one(ar_model, bundle, t, None, "rollout")
        base_di = _one(di_model, bundle, t, None, "predict")
        zero_ar = _one(ar_model, bundle, t, np.zeros((6, 32, 36), np.float32), "rollout")
        zero_di = _one(di_model, bundle, t, np.zeros((6, 32, 36), np.float32), "predict")
        base = _fuse_np(base_ar[None], base_di[None], beta)[0]
        zero = _fuse_np(zero_ar[None], zero_di[None], beta)[0]
        null_max = max(null_max, float(np.max(np.abs(base - zero))))
        one = {"t0": t, "yday": int(bundle["yday"][t]), "shocks": {}}
        for name, (pert, box) in specs.items():
            sar = _one(ar_model, bundle, t, pert, "rollout")
            sdi = _one(di_model, bundle, t, pert, "predict")
            shocked = _fuse_np(sar[None], sdi[None], beta)[0]
            one["shocks"][name] = causality_checks(base, shocked, box, std)
        shock_rows.append(one)
    pair = []
    for row in shock_rows:
        for name in ("warm_bay", "arabian_winds"):
            pair.append({k: bool(row["shocks"][name][k]) for k in ("nonzero", "localized", "propagates", "stable")})
    points = causality_points(pair, null_max == 0.0)
    print("shock", round(points, 2), "null", null_max, flush=True)
    if keep_alpha and points >= 14.3:
        use_alpha = alpha
        print("keeping fine alpha", flush=True)
    else:
        print("fine alpha discarded", flush=True)
        use_alpha = None

    out = {
        "direct_epoch": 15,
        "beta": beta.tolist(),
        "alpha": None if use_alpha is None else use_alpha.tolist(),
        "alpha_grad_ok": grad_ok,
        "alpha_score_ok": score_ok,
        "skill_ar": skill_ar,
        "skill_direct": skill_di,
        "skill": skill,
        "skill_with_alpha": skill_a,
        "sharpness": sharp,
        "sharpness_alpha": sharp_a,
        "null_max_abs_diff": null_max,
        "shock_points": points,
        "shocks": shock_rows,
    }
    path = ROOT / "logs" / "eval_fusion.json"
    path.write_text(json.dumps(out, default=float), encoding="utf-8")
    beta_path = ROOT / "weights" / "fusion_beta_fold0.json"
    beta_path.write_text(json.dumps({"beta": beta.tolist(), "alpha": out["alpha"]}, indent=2), encoding="utf-8")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
