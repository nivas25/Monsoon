"""Persistence and climatology scores on the 2020-2021 validation years."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model.climatology import numpy_climate
from training.dataset import load_bundle

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")


def _lat_weights(lat: np.ndarray) -> np.ndarray:
    w = np.cos(np.deg2rad(lat))
    return (w / w.mean()).astype(np.float64)


def rmse_mae(pred: np.ndarray, true: np.ndarray, wlat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pred/true [N,6,H,W] -> rmse [6], mae [6], latitude-weighted."""
    err = pred.astype(np.float64) - true.astype(np.float64)
    w = wlat.reshape(1, 1, -1, 1)
    rmse = np.sqrt((err ** 2 * w).mean(axis=(0, 2, 3)))
    mae = (np.abs(err) * w).mean(axis=(0, 2, 3))
    return rmse, mae


def rain_scores(pred_tp: np.ndarray, true_tp: np.ndarray, thr: float) -> dict:
    """Hit rate (POD), false-alarm ratio, CSI, and F1 at one rain threshold."""
    p = pred_tp >= thr
    t = true_tp >= thr
    h = float(np.count_nonzero(p & t))
    m = float(np.count_nonzero(~p & t))
    f = float(np.count_nonzero(p & ~t))
    pod = h / (h + m) if (h + m) else float("nan")
    far = f / (h + f) if (h + f) else float("nan")
    csi = h / (h + m + f) if (h + m + f) else float("nan")
    f1 = (2 * h) / (2 * h + m + f) if (2 * h + m + f) else float("nan")
    return {"pod": pod, "far": far, "csi": csi, "f1": f1}


def csi(pred_tp: np.ndarray, true_tp: np.ndarray, thr: float) -> float:
    return rain_scores(pred_tp, true_tp, thr)["csi"]


def evaluate(bundle: dict | None = None) -> dict:
    bundle = bundle or load_bundle()
    data = bundle["data"]
    wlat = _lat_weights(bundle["lat"])
    std = bundle["std"].astype(np.float64)
    t0 = bundle["val_t0"]
    out = {"n_windows": int(len(t0)), "channels": list(CHANNELS), "leads": {}}
    for lead in (1, 4, 8):
        true = data[t0 + lead]
        pers = data[t0]
        doy = bundle["yday"][t0 + lead]
        clim = numpy_climate(bundle["harm_w"], bundle["residual"], doy)
        rp, mp = rmse_mae(pers, true, wlat)
        rc, mc = rmse_mae(clim, true, wlat)
        rows = []
        for i, name in enumerate(CHANNELS):
            best = float(min(rp[i], rc[i]))
            rows.append(
                {
                    "channel": name,
                    "persist_rmse": float(rp[i]),
                    "persist_mae": float(mp[i]),
                    "persist_nrmse": float(rp[i] / std[i]),
                    "clim_rmse": float(rc[i]),
                    "clim_mae": float(mc[i]),
                    "clim_nrmse": float(rc[i] / std[i]),
                    "best_rmse": best,
                    "best_source": "persistence" if rp[i] <= rc[i] else "climatology",
                }
            )
        rain = {}
        for name, pred in (("persist", pers[:, 1]), ("clim", clim[:, 1])):
            for thr, tag in ((10.0, "10"), (25.0, "25")):
                scores = rain_scores(pred, true[:, 1], thr)
                rain[f"csi{tag}_{name}"] = scores["csi"]
                rain[f"pod{tag}_{name}"] = scores["pod"]
                rain[f"f1{tag}_{name}"] = scores["f1"]
                rain[f"far{tag}_{name}"] = scores["far"]
        out["leads"][str(lead)] = {"channels": rows, "rain": rain}
    return out


def main() -> None:
    report = evaluate()
    path = Path(__file__).resolve().parents[1] / "logs" / "baselines.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(f"windows {report['n_windows']}")
    for lead, block in report["leads"].items():
        print(f"LEAD {lead}")
        for row in block["channels"]:
            print(
                f"  {row['channel']:5s} pers {row['persist_rmse']:.3f} clim {row['clim_rmse']:.3f} "
                f"best {row['best_source']:12s} nrmse_p {row['persist_nrmse']:.3f} nrmse_c {row['clim_nrmse']:.3f}"
            )
        rain = block["rain"]
        print(
            f"  CSI10 pers {rain['csi10_persist']:.4f} clim {rain['csi10_clim']:.4f} "
            f"CSI25 pers {rain['csi25_persist']:.4f} clim {rain['csi25_clim']:.4f}"
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
