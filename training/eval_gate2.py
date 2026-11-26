"""Gate 2: IndiaFiLM-UNet V2 alone, and V2 fused with DirectRegimeNet.

Phase 1 coarse fusion is the bar: ss4 0.098, ss8 0.030, and the day-1/4/8 CSI
from logs/eval_fusion.json. V1 weights are not modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.direct_regime_net import DirectRegimeNet
from model.film_unet_v2 import IndiaFiLMUNetV2
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL
from monsoon_r1.scoring import causality_checks, causality_points, make_shock
from training.dataset import load_bundle
from training.eval_fusion import _fuse_np, _load, _one, _roll, fit_alpha, fit_beta
from training.evaluate import HEATWAVE_BOX, _heatwave, _monsoon_t0, _sharpness
from training.metrics import score_predictions

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = {"ss1": 0.1814, "ss4": 0.0985, "ss8": 0.0303, "csi10": (0.5211, 0.3568, 0.3240), "csi25": (0.3471, 0.1454, 0.0607)}


def _brief(sk: dict) -> dict:
    return {
        "ss1": sk["leads"]["1"]["ss_mean"],
        "ss4": sk["leads"]["4"]["ss_mean"],
        "ss8": sk["leads"]["8"]["ss_mean"],
        "csi10": [sk["leads"][d]["csi10"] for d in ("1", "4", "8")],
        "csi25": [sk["leads"][d]["csi25"] for d in ("1", "4", "8")],
        "score": sk["score"],
    }


def main() -> None:
    ar_path = ROOT / "weights" / "india_film_unet_v2_fold0.pt"
    di_path = ROOT / "weights" / "direct_regime_fold0.pt"
    if not ar_path.exists():
        raise SystemExit(f"missing {ar_path}")
    bundle = load_bundle()
    t0 = bundle["val_t0"]
    truth = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0]).astype(np.float32)
    ar_model = _load(IndiaFiLMUNetV2, ar_path)
    di_model = _load(DirectRegimeNet, di_path)
    print("predicting", len(t0), "windows", flush=True)
    ar = _roll(ar_model, bundle, t0, 10, "cpu", 4, "rollout")
    direct = _roll(di_model, bundle, t0, 10, "cpu", 8, "predict")
    from training.metrics import lat_weights

    beta = fit_beta(ar, direct, truth, lat_weights(bundle["lat"]))
    alpha = fit_alpha(ar, direct, truth, lat_weights(bundle["lat"]), beta)
    fused = _fuse_np(ar, direct, beta)
    skill_ar = score_predictions(ar, bundle, t0, leads=(1, 4, 8))
    skill = score_predictions(fused, bundle, t0, leads=(1, 4, 8))
    sharp = _sharpness(fused, truth)
    print("beta\n", np.round(beta, 3), flush=True)
    print("ar", _brief(skill_ar), flush=True)
    print("fused", _brief(skill), flush=True)
    print("grad", [round(r["grad_ratio"], 3) for r in sharp], flush=True)

    dates = _monsoon_t0(bundle, 8)
    std = bundle["std"]
    shock_rows = []
    null_max = 0.0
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
            shocked = _fuse_np(
                _one(ar_model, bundle, t, pert, "rollout")[None],
                _one(di_model, bundle, t, pert, "predict")[None],
                beta,
            )[0]
            one["shocks"][name] = causality_checks(base, shocked, box, std)
        shock_rows.append(one)
    pair = []
    for row in shock_rows:
        for name in ("warm_bay", "arabian_winds"):
            pair.append({k: bool(row["shocks"][name][k]) for k in ("nonzero", "localized", "propagates", "stable")})
    points = causality_points(pair, null_max == 0.0)
    brief = _brief(skill)
    beats = {
        "ss4": brief["ss4"] > PHASE1["ss4"],
        "ss8": brief["ss8"] > PHASE1["ss8"],
        "csi10": all(a >= b - 1e-4 for a, b in zip(brief["csi10"], PHASE1["csi10"])),
        "csi25": all(a >= b - 1e-4 for a, b in zip(brief["csi25"], PHASE1["csi25"])),
        "shock": points >= 14.3,
        "null": null_max == 0.0,
        "sharp8": sharp[7]["grad_ratio"] >= 0.75,
    }
    print("shock", round(points, 2), "null", null_max, "beats", beats, flush=True)
    out = {
        "beta": beta.tolist(),
        "alpha_searched": alpha.tolist(),
        "skill_ar": skill_ar,
        "skill": skill,
        "sharpness": sharp,
        "null_max_abs_diff": null_max,
        "shock_points": points,
        "shocks": shock_rows,
        "beats_phase1": beats,
        "phase1": PHASE1,
    }
    path = ROOT / "logs" / "eval_gate2.json"
    path.write_text(json.dumps(out, default=float), encoding="utf-8")
    (ROOT / "weights" / "fusion_beta_v2_fold0.json").write_text(
        json.dumps({"beta": beta.tolist(), "alpha": None}, indent=2),
        encoding="utf-8",
    )
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
