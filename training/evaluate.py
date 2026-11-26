"""2020–2021 validation, heavy rain, sharpness, and the four shock tests.

Run from the repo root after a checkpoint exists:

    python -m training.evaluate --weights weights/india_film_unet_seed42.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model.film_unet import IndiaFiLMUNet
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, LAT, LON, box_mask
from monsoon_r1.scoring import causality_checks, causality_points, make_shock
from training.dataset import load_bundle
from training.metrics import CHANNELS, _csi, _grad_ratio, _std_ratio, predict_rollouts, score_predictions
from training.regimes import REGIME_NAMES, validation_regimes

ROOT = Path(__file__).resolve().parents[1]
HEATWAVE_BOX = (18.0, 26.0, 76.0, 86.0)


def load_film(path: Path) -> IndiaFiLMUNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = IndiaFiLMUNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _rain_row(pred: np.ndarray, true: np.ndarray, thr: float) -> dict:
    p = pred >= thr
    t = true >= thr
    h = int(np.count_nonzero(p & t))
    miss = int(np.count_nonzero(~p & t))
    false = int(np.count_nonzero(p & ~t))
    pod = h / (h + miss) if h + miss else float("nan")
    prec = h / (h + false) if h + false else float("nan")
    f1 = 2 * prec * pod / (prec + pod) if np.isfinite(prec) and np.isfinite(pod) and (prec + pod) else float("nan")
    return {"pod": pod, "csi": _csi(pred, true, thr), "f1": f1, "precision": prec}


def _sharpness(pred: np.ndarray, true: np.ndarray) -> list[dict]:
    rows = []
    for day in range(pred.shape[1]):
        rows.append(
            {
                "day": day + 1,
                "grad_ratio": _grad_ratio(pred[:, day], true[:, day]),
                "std_ratio": _std_ratio(pred[:, day], true[:, day]),
            }
        )
    return rows


def _monsoon_t0(bundle: dict, n: int = 8) -> np.ndarray:
    t0 = bundle["val_t0"]
    yday = bundle["yday"][t0]
    keep = t0[(yday >= 152) & (yday <= 273)]
    if len(keep) == 0:
        return t0[:n]
    if len(keep) <= n:
        return keep
    idx = np.linspace(0, len(keep) - 1, n).astype(np.int64)
    return keep[idx]


def _roll_one(model, bundle, t: int, steps: int, pert: np.ndarray | None) -> np.ndarray:
    data = bundle["data"]
    x = torch.from_numpy(data[t - 2 : t + 1].astype(np.float32)).unsqueeze(0)
    sc = torch.tensor([[bundle["sin"][t], bundle["cos"][t]]], dtype=torch.float32)
    p = None if pert is None else torch.from_numpy(pert.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        out = model.rollout(x, sc, steps=steps, perturbation=p)
    return out[0].float().cpu().numpy()


def _spread(energy: np.ndarray, box) -> float:
    """Energy-weighted mean distance, in grid cells, from the box centre."""
    mask = box_mask(box)
    ii, jj = np.indices(mask.shape)
    cy = float(ii[mask].mean()) if mask.any() else 16.0
    cx = float(jj[mask].mean()) if mask.any() else 18.0
    dist = np.sqrt((ii - cy) ** 2 + (jj - cx) ** 2)
    w = energy.astype(np.float64)
    total = float(w.sum())
    if total <= 0:
        return 0.0
    return float((w * dist).sum() / total)


def _channel_delta(delta: np.ndarray, box) -> dict:
    mask = box_mask(box)
    names = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
    inside = {}
    outside = {}
    for i, name in enumerate(names):
        inside[name] = float(delta[i][mask].mean()) if mask.any() else float("nan")
        outside[name] = float(delta[i][~mask].mean()) if (~mask).any() else float("nan")
    return {"inside": inside, "outside": outside}


def _heatwave(last: np.ndarray) -> np.ndarray:
    """Central India heat: +4 K and 10% less tcwv. Not an official grader box."""
    d = np.zeros_like(last)
    m = box_mask(HEATWAVE_BOX)
    d[0][m] = 4.0
    d[5][m] = -0.10 * np.maximum(last[5][m], 0.0)
    return d.astype(np.float32)


def shock_report(model, bundle, t0: np.ndarray, steps: int = 10) -> dict:
    std = bundle["std"].astype(np.float64)
    reports = []
    null_max = 0.0
    for t in t0:
        t = int(t)
        last = bundle["data"][t]
        base = _roll_one(model, bundle, t, steps, None)
        zero = _roll_one(model, bundle, t, steps, np.zeros((6, 32, 36), np.float32))
        null_max = max(null_max, float(np.max(np.abs(base - zero))))
        specs = {
            "warm_bay": (make_shock("warm_ocean", last, std), BOX_BAY_OF_BENGAL),
            "arabian_winds": (make_shock("monsoon_stall", last, std), BOX_ARABIAN_SEA),
            "central_india_heatwave": (_heatwave(last), HEATWAVE_BOX),
        }
        one = {"t0": t, "yday": int(bundle["yday"][t]), "shocks": {}}
        for name, (pert, box) in specs.items():
            shocked = _roll_one(model, bundle, t, steps, pert)
            checks = causality_checks(base, shocked, box, std)
            delta = shocked - base
            energy = ((delta / std[None, :, None, None]) ** 2).sum(axis=1)
            one["shocks"][name] = {
                "near_frac_day1": checks.get("near_frac_day1"),
                "localized": checks.get("localized"),
                "propagates": checks.get("propagates"),
                "stable": checks.get("stable"),
                "nonzero": checks.get("nonzero"),
                "no_teleport": checks.get("no_teleport"),
                "far_frac_max": checks.get("far_frac_max"),
                "spread_day1": _spread(energy[0], box),
                "spread_day8": _spread(energy[min(7, steps - 1)], box),
                "day1": _channel_delta(delta[0], box),
                "day4": _channel_delta(delta[min(3, steps - 1)], box),
                "day8": _channel_delta(delta[min(7, steps - 1)], box),
            }
        reports.append(one)
    return {"null_max_abs_diff": null_max, "null_bitwise": null_max == 0.0, "cases": reports}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _ratio_per_channel(pred: np.ndarray, true: np.ndarray, kind: str) -> list[float]:
    """pred, true [N, 6, H, W]. kind is grad or std."""
    rows = []
    fn = _grad_ratio if kind == "grad" else _std_ratio
    for c in range(pred.shape[1]):
        rows.append(fn(pred[:, c : c + 1], true[:, c : c + 1]))
    return rows


def _positions(t0: np.ndarray, selected: np.ndarray) -> np.ndarray:
    index = {int(t): i for i, t in enumerate(t0)}
    return np.array([index[int(t)] for t in selected if int(t) in index], dtype=np.int64)


class _FusionAdapter:
    """Batched rollout with the served V1 + DirectRegimeNet fusion."""

    def __init__(self, device: str) -> None:
        from inference.fusion_predictor import load_model

        fused = load_model()
        self.ar = fused.ar.to(device).eval()
        self.direct = fused.direct.to(device).eval()
        self.beta = fused.beta
        self.device = device
        self.name = "V1+DirectRegimeNet"

    def eval(self):
        self.ar.eval()
        self.direct.eval()
        return self

    def rollout(self, x, sc, steps, perturbation=None):
        from inference.fusion_predictor import _beta_for
        from model.fusion import scale_separated_fuse

        x = x.to(self.device)
        sc = sc.to(self.device)
        if perturbation is not None:
            perturbation = perturbation.to(self.device)
        ar = self.ar.rollout(x, sc, steps=steps, perturbation=perturbation)
        direct = self.direct.predict(x, sc, steps=steps, perturbation=perturbation)
        return scale_separated_fuse(ar, direct, _beta_for(self.beta, int(steps)))


class _V3Adapter:
    """Batched V3 rollout. Folds are averaged, then fused once."""

    def __init__(
        self,
        device: str,
        folds: tuple[str, ...] = ("fold0",),
        table_path: Path | None = None,
        include_v1_ar: bool = False,
    ) -> None:
        from inference.predictor import load_v3

        loaded = load_v3(folds=folds, table_path=table_path, include_v1_ar=include_v1_ar)
        self.members = []
        for member in loaded.members:
            moved = {"ar": member["ar"].to(device).eval()}
            if "direct" in member:
                moved["direct"] = member["direct"].to(device).eval()
            self.members.append(moved)
        self.beta = loaded.beta
        self.alpha = loaded.alpha
        self.gain = loaded.gain
        self.device = device
        self.name = ("V1AR+" if include_v1_ar else "") + "V3+" + "+".join(folds)

    def eval(self):
        for member in self.members:
            member["ar"].eval()
            if "direct" in member:
                member["direct"].eval()
        return self

    def rollout(self, x, sc, steps, perturbation=None):
        from model.fusion_v3 import scale_separated_fuse_v3

        x = x.to(self.device)
        sc = sc.to(self.device)
        if perturbation is not None:
            perturbation = perturbation.to(self.device)
        steps = int(steps)
        ars = []
        directs = []
        for member in self.members:
            ars.append(member["ar"].rollout(x, sc, steps=steps, perturbation=perturbation))
            if "direct" in member:
                directs.append(member["direct"].predict(x, sc, steps=steps, perturbation=perturbation))
        ar = torch.stack(ars, dim=0).mean(dim=0)
        direct = torch.stack(directs, dim=0).mean(dim=0)
        beta, alpha, gain = self.beta, self.alpha, self.gain
        if steps > beta.shape[0]:
            extra = steps - int(beta.shape[0])
            beta = torch.cat([beta, beta[-1:].repeat(extra, 1)], dim=0)
            alpha = torch.cat([alpha, alpha[-1:].repeat(extra, 1)], dim=0)
            gain = torch.cat([gain, gain[-1:].repeat(extra)], dim=0)
        return scale_separated_fuse_v3(ar, direct, beta, alpha, gain)


def _predict(model, bundle, t0, steps, device, batch) -> np.ndarray:
    if isinstance(model, _FusionAdapter):
        return predict_rollouts(model, bundle, t0, steps=steps, device=device, batch=batch)
    return predict_rollouts(model, bundle, t0, steps=steps, device=device, batch=batch)


def _regime_block(pred, bundle, t0) -> dict:
    regimes = validation_regimes(bundle, t0)
    out = {}
    ss1, ss4, ss8 = [], [], []
    for name in REGIME_NAMES:
        selected = regimes[name]
        pos = _positions(t0, selected)
        if len(pos) == 0:
            out[name] = {"n": 0}
            continue
        scored = score_predictions(pred[pos], bundle, t0[pos], leads=(1, 4, 8))
        row = {
            "n": int(len(pos)),
            "ss1": scored["leads"]["1"]["ss_mean"],
            "ss4": scored["leads"]["4"]["ss_mean"],
            "ss8": scored["leads"]["8"]["ss_mean"],
            "ss1_ch": scored["leads"]["1"]["ss"],
            "ss4_ch": scored["leads"]["4"]["ss"],
            "ss8_ch": scored["leads"]["8"]["ss"],
            "csi10": {d: scored["leads"][d]["csi10"] for d in ("1", "4", "8")},
            "csi25": {d: scored["leads"][d]["csi25"] for d in ("1", "4", "8")},
        }
        out[name] = row
        ss1.append(row["ss1"])
        ss4.append(row["ss4"])
        ss8.append(row["ss8"])
    out["regime_ss1"] = float(np.mean(ss1)) if ss1 else float("nan")
    out["regime_ss4"] = float(np.mean(ss4)) if ss4 else float("nan")
    out["regime_ss8"] = float(np.mean(ss8)) if ss8 else float("nan")
    return out


def _sharp_days(pred, true) -> dict:
    days = {}
    for day in (1, 4, 8, 10):
        hat = pred[:, day - 1]
        obs = true[:, day - 1]
        grad_ch = _ratio_per_channel(hat, obs, "grad")
        std_ch = _ratio_per_channel(hat, obs, "std")
        days[str(day)] = {
            "grad_ratio": float(np.mean(grad_ch)),
            "grad_ratio_ch": grad_ch,
            "std_ratio": float(np.mean(std_ch)),
            "std_ratio_ch": std_ch,
        }
    return days


def _print_report(report: dict) -> None:
    skill = report["skill"]
    names = list(CHANNELS)
    print(f"system {report['system']} windows {report['n_windows']}", flush=True)
    print(f"{'channel':<8} {'ss1':>8} {'ss4':>8} {'ss8':>8}", flush=True)
    for i, name in enumerate(names):
        print(
            f"{name:<8} {skill['leads']['1']['ss'][i]:8.4f} "
            f"{skill['leads']['4']['ss'][i]:8.4f} {skill['leads']['8']['ss'][i]:8.4f}",
            flush=True,
        )
    print(
        f"{'mean':<8} {skill['leads']['1']['ss_mean']:8.4f} "
        f"{skill['leads']['4']['ss_mean']:8.4f} {skill['leads']['8']['ss_mean']:8.4f}",
        flush=True,
    )
    regimes = report["regimes"]
    print(
        f"regime_mean ss1 {regimes['regime_ss1']:.4f} ss4 {regimes['regime_ss4']:.4f} "
        f"ss8 {regimes['regime_ss8']:.4f}",
        flush=True,
    )
    print(f"{'regime':<22} {'n':>4} {'ss1':>8} {'ss4':>8} {'ss8':>8}", flush=True)
    for name in REGIME_NAMES:
        row = regimes[name]
        if row.get("n", 0) == 0:
            print(f"{name:<22} {0:4d}", flush=True)
            continue
        print(f"{name:<22} {row['n']:4d} {row['ss1']:8.4f} {row['ss4']:8.4f} {row['ss8']:8.4f}", flush=True)
    print(f"{'lead':<6} {'csi10':>8} {'pers':>8} {'clim':>8} {'csi25':>8} {'pers':>8} {'clim':>8}", flush=True)
    for day in ("1", "4", "8"):
        lead = skill["leads"][day]
        print(
            f"{day:<6} {lead['csi10']:8.4f} {lead['csi10_persist']:8.4f} {lead['csi10_clim']:8.4f} "
            f"{lead['csi25']:8.4f} {lead['csi25_persist']:8.4f} {lead['csi25_clim']:8.4f}",
            flush=True,
        )
    print(f"{'day':<6} {'grad':>8} {'std':>8}  grad_ch  std_ch", flush=True)
    for day, row in report["sharpness_days"].items():
        g = " ".join(f"{v:.3f}" for v in row["grad_ratio_ch"])
        s = " ".join(f"{v:.3f}" for v in row["std_ratio_ch"])
        print(f"{day:<6} {row['grad_ratio']:8.4f} {row['std_ratio']:8.4f}  {g}  {s}", flush=True)
    shocks = report["shocks"]
    print(
        f"shock {shocks['official_points']:.4f}/15 null_max {shocks['null_max_abs_diff']} "
        f"bitwise {shocks['null_bitwise']}",
        flush=True,
    )


def _cached_forecast(cache: Path, system: str, table_path: Path) -> np.ndarray:
    from training.fit_fusion_v3 import fuse_numpy

    saved = np.load(cache)
    ar = saved["ar_v3"] if system == "v3" else 0.5 * (saved["ar_v1"] + saved["ar_v3"])
    table = json.loads(table_path.read_text(encoding="utf-8"))
    beta = np.asarray(table["beta_coarse"], dtype=np.float32)
    alpha = np.asarray(table["alpha_fine"], dtype=np.float32)
    gain = np.asarray(table["gain_rain"], dtype=np.float32)
    return fuse_numpy(ar, saved["direct_v3"], beta, alpha, gain)


def run(
    weights: Path,
    device: str = "cpu",
    system: str = "fusion",
    folds: tuple[str, ...] = ("fold0",),
    table_path: Path | None = None,
    cache: Path | None = None,
) -> dict:
    torch.set_num_threads(4)
    bundle = load_bundle()
    if system == "fusion":
        model = _FusionAdapter(device)
        label = model.name
    elif system == "film":
        model = load_film(weights).to(device)
        label = "IndiaFiLM-UNet"
    elif system in ("v3", "blend"):
        model = _V3Adapter(device, folds=folds, table_path=table_path, include_v1_ar=(system == "blend"))
        label = model.name
    else:
        raise ValueError(f"unknown system {system}")
    t0 = bundle["val_t0"]
    print(f"scoring {label} on {len(t0)} windows", flush=True)
    if cache is not None:
        pred = _cached_forecast(cache, system, table_path)
        print(f"loaded cached rollouts {cache}", flush=True)
    else:
        pred = _predict(model, bundle, t0, steps=10, device=device, batch=8)
    scored = score_predictions(pred, bundle, t0, leads=(1, 4, 8))
    true = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0])
    rain = {}
    for day in (1, 4, 8):
        rain[str(day)] = {
            "ge10": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 10.0),
            "ge25": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 25.0),
        }
    shocks = shock_report(model, bundle, _monsoon_t0(bundle, 8), steps=10)
    pair = []
    for row in shocks["cases"]:
        for name in ("warm_bay", "arabian_winds"):
            item = row["shocks"][name]
            pair.append({k: bool(item[k]) for k in ("nonzero", "localized", "propagates", "stable")})
    shocks["official_points"] = causality_points(pair, shocks["null_bitwise"])
    return {
        "system": label,
        "weights": str(weights),
        "n_windows": int(len(t0)),
        "lat_range": [float(LAT[0]), float(LAT[-1])],
        "lon_range": [float(LON[0]), float(LON[-1])],
        "skill": scored,
        "regimes": _regime_block(pred, bundle, t0),
        "rain": rain,
        "sharpness": _sharpness(pred, true),
        "sharpness_days": _sharp_days(pred, true),
        "shocks": shocks,
    }
    bundle = load_bundle()
    model = load_film(weights).to(device)
    t0 = bundle["val_t0"]
    pred = predict_rollouts(model, bundle, t0, steps=10, device=device, batch=8)
    scored = score_predictions(pred, bundle, t0, leads=(1, 4, 8))
    true = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0])
    rain = {}
    for day in (1, 4, 8):
        rain[str(day)] = {
            "ge10": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 10.0),
            "ge25": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 25.0),
        }
    shocks = shock_report(model, bundle, _monsoon_t0(bundle, 8), steps=10)
    return {
        "weights": str(weights),
        "n_windows": int(len(t0)),
        "lat_range": [float(LAT[0]), float(LAT[-1])],
        "lon_range": [float(LON[0]), float(LON[-1])],
        "skill": scored,
        "rain": rain,
        "sharpness": _sharpness(pred, true),
        "shocks": shocks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "india_film_unet_seed42.pt")
    parser.add_argument("--system", choices=("fusion", "film", "v3", "blend"), default="fusion")
    parser.add_argument("--folds", default="fold0")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.table is None and args.system == "v3":
        args.table = ROOT / "weights" / "fusion_v3_fold0_arv3.json"
    if args.table is None and args.system == "blend":
        args.table = ROOT / "weights" / "fusion_v3_fold0.json"
    if args.out is None:
        args.out = {
            "fusion": ROOT / "logs" / "eval_baseline_v3audit.json",
            "film": ROOT / "logs" / "eval_film.json",
            "v3": ROOT / "logs" / "eval_v3.json",
            "blend": ROOT / "logs" / "eval_v3_blend_fold0.json",
        }[args.system]
    folds = tuple(part for part in args.folds.split(",") if part)
    report = _jsonable(
        run(args.weights, args.device, system=args.system, folds=folds, table_path=args.table, cache=args.cache)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
