"""Three-fold ensemble of the V1 autoregressive net and DirectRegimeNet.

Beta is fit on out-of-fold pairs: each fold is scored only on the years it did
not train on. The shipped average of all three members is then scored on
2020–2021 with that beta. Two of those three members did train on 2020–2021,
so that number is reported separately from the out-of-fold table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from model.direct_regime_net import DirectRegimeNet
from model.ensemble import FoldEnsemble
from model.film_unet import IndiaFiLMUNet
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL
from monsoon_r1.scoring import causality_checks, causality_points, make_shock
from training.dataset import load_bundle
from training.eval_fusion import _fuse_np, _load, _roll, fit_beta
from training.evaluate import HEATWAVE_BOX, _heatwave, _monsoon_t0, _sharpness
from training.metrics import lat_weights, score_predictions

ROOT = Path(__file__).resolve().parents[1]
PATHS = {
    0: ("weights/india_film_unet_seed42.pt", "weights/direct_regime_fold0.pt"),
    1: ("weights/india_film_unet_fold1.pt", "weights/direct_regime_fold1.pt"),
    2: ("weights/india_film_unet_fold2.pt", "weights/direct_regime_fold2.pt"),
}


def _brief(sk: dict) -> dict:
    return {
        "ss1": sk["leads"]["1"]["ss_mean"],
        "ss4": sk["leads"]["4"]["ss_mean"],
        "ss8": sk["leads"]["8"]["ss_mean"],
        "csi10": [sk["leads"][d]["csi10"] for d in ("1", "4", "8")],
        "csi25": [sk["leads"][d]["csi25"] for d in ("1", "4", "8")],
        "score": sk["score"],
    }


def _predict(ar_model, di_model, bundle, t0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ar = _roll(ar_model, bundle, t0, 10, "cpu", 4, "rollout")
    direct = _roll(di_model, bundle, t0, 10, "cpu", 8, "predict")
    truth = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0]).astype(np.float32)
    return ar, direct, truth


def main() -> None:
    bundles = {fold: load_bundle(fold=fold) for fold in PATHS}
    members = {}
    oof_ar, oof_di, oof_truth = [], [], []
    own = {}
    for fold, (ar_name, di_name) in PATHS.items():
        bundle = bundles[fold]
        t0 = bundle["val_t0"]
        print(f"fold {fold} predicting {len(t0)}", flush=True)
        ar_model = _load(IndiaFiLMUNet, ROOT / ar_name)
        di_model = _load(DirectRegimeNet, ROOT / di_name)
        ar, direct, truth = _predict(ar_model, di_model, bundle, t0)
        members[fold] = (ar_model, di_model)
        own[fold] = (ar, direct, truth, t0)
        oof_ar.append(ar)
        oof_di.append(direct)
        oof_truth.append(truth)
    beta = fit_beta(
        np.concatenate(oof_ar),
        np.concatenate(oof_di),
        np.concatenate(oof_truth),
        lat_weights(bundles[0]["lat"]),
    )
    print("beta\n", np.round(beta, 3), flush=True)

    per_fold = {}
    for fold, (ar, direct, truth, t0) in own.items():
        fused = _fuse_np(ar, direct, beta)
        sk = score_predictions(fused, bundles[fold], t0, leads=(1, 4, 8))
        per_fold[str(fold)] = _brief(sk)
        print("oof", fold, per_fold[str(fold)], flush=True)

    # Deployment check: all three members on 2020–2021. Folds 1 and 2 trained on those years.
    b0 = bundles[0]
    t0 = b0["val_t0"]
    ars, directs = [], []
    for fold in PATHS:
        if fold == 0:
            ars.append(own[0][0])
            directs.append(own[0][1])
            continue
        print(f"fold {fold} on 2020-2021", flush=True)
        ar, direct, _ = _predict(members[fold][0], members[fold][1], b0, t0)
        ars.append(ar)
        directs.append(direct)
    ar_mean = np.mean(np.stack(ars), axis=0)
    di_mean = np.mean(np.stack(directs), axis=0)
    fused = _fuse_np(ar_mean, di_mean, beta)
    skill = score_predictions(fused, b0, t0, leads=(1, 4, 8))
    sharp = _sharpness(fused, own[0][2])
    print("deploy_2020", _brief(skill), flush=True)
    print("grad", [round(r["grad_ratio"], 3) for r in sharp], flush=True)

    ens = FoldEnsemble(
        [members[f][0] for f in PATHS],
        [members[f][1] for f in PATHS],
        torch.from_numpy(beta),
    ).eval()
    torch.set_num_threads(4)
    x = torch.from_numpy(b0["data"][int(t0[0]) - 2 : int(t0[0]) + 1].astype(np.float32)).unsqueeze(0)
    sc = torch.tensor([[b0["sin"][int(t0[0])], b0["cos"][int(t0[0])]]], dtype=torch.float32)
    with torch.no_grad():
        ens.rollout(x, sc, steps=10)
        t_start = time.perf_counter()
        ens.rollout(x, sc, steps=10)
        cpu_ms = (time.perf_counter() - t_start) * 1000.0
    print("cpu_ms", round(cpu_ms, 1), flush=True)

    dates = _monsoon_t0(b0, 8)
    std = b0["std"]
    shock_rows = []
    null_max = 0.0
    for t in dates:
        t = int(t)
        last = b0["data"][t]
        xin = torch.from_numpy(b0["data"][t - 2 : t + 1].astype(np.float32)).unsqueeze(0)
        sc = torch.tensor([[b0["sin"][t], b0["cos"][t]]], dtype=torch.float32)
        with torch.no_grad():
            base = ens.rollout(xin, sc, steps=10)[0].numpy()
            zero = ens.rollout(xin, sc, steps=10, perturbation=torch.zeros(1, 6, 32, 36))[0].numpy()
        null_max = max(null_max, float(np.max(np.abs(base - zero))))
        specs = {
            "warm_bay": (make_shock("warm_ocean", last, std), BOX_BAY_OF_BENGAL),
            "arabian_winds": (make_shock("monsoon_stall", last, std), BOX_ARABIAN_SEA),
            "central_india_heatwave": (_heatwave(last), HEATWAVE_BOX),
        }
        one = {"t0": t, "yday": int(b0["yday"][t]), "shocks": {}}
        for name, (pert, box) in specs.items():
            p = torch.from_numpy(pert.astype(np.float32)).unsqueeze(0)
            with torch.no_grad():
                shocked = ens.rollout(xin, sc, steps=10, perturbation=p)[0].numpy()
            one["shocks"][name] = causality_checks(base, shocked, box, std)
        shock_rows.append(one)
    pair = []
    for row in shock_rows:
        for name in ("warm_bay", "arabian_winds"):
            pair.append({k: bool(row["shocks"][name][k]) for k in ("nonzero", "localized", "propagates", "stable")})
    points = causality_points(pair, null_max == 0.0)
    print("shock", round(points, 2), "null", null_max, flush=True)

    out = {
        "beta": beta.tolist(),
        "oof_per_fold": per_fold,
        "deploy_2020_2021": skill,
        "sharpness": sharp,
        "cpu_ms_4threads": cpu_ms,
        "null_max_abs_diff": null_max,
        "shock_points": points,
        "shocks": shock_rows,
        "note": "deploy_2020_2021 averages folds 1 and 2, which trained on 2020-2021, with fold 0, which did not.",
    }
    path = ROOT / "logs" / "eval_ensemble.json"
    path.write_text(json.dumps(out, default=float), encoding="utf-8")
    (ROOT / "weights" / "fusion_beta_ensemble.json").write_text(
        json.dumps({"beta": beta.tolist(), "members": {str(k): list(v) for k, v in PATHS.items()}}, indent=2),
        encoding="utf-8",
    )
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
