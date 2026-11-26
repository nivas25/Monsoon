"""Realistic evaluation of the served V1 + DirectRegimeNet system.

Uses the weights and fusion table that serve.py loads. Does not refit beta
and does not write checkpoints. Run from the repo root:

    python -m training.eval_v1_direct
"""

from __future__ import annotations

import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch

from inference.fusion_predictor import BETA_PATH, _beta_for, load_model, simulate
from model.fusion import scale_separated_fuse
from model.grid import MSL_MAX, MSL_MIN, TCWV_MAX, TCWV_MIN, TP_MAX, WIND_MAX
from monsoon_r1.contract import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, box_mask
from monsoon_r1.scoring import (
    causality_checks,
    causality_points,
    csi as csi_gt,
    forecast_points,
    make_shock,
    skill_vs_best_ref,
    validity,
    variance_ratio,
    anti_blur_points,
)
from monsoon_r1.stats import climatology
from training.dataset import DEFAULT_NC, load_bundle
from training.evaluate import (
    HEATWAVE_BOX,
    _channel_delta,
    _heatwave,
    _monsoon_t0,
    _rain_row,
    _sharpness,
    _spread,
)
from training.metrics import _csi, _grad_ratio, score_predictions

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
GHATS_BOX = (10.0, 20.0, 73.0, 78.0)
NORTHEAST_BOX = (24.0, 28.0, 90.0, 97.0)
NORTHWEST_BOX = (24.0, 30.0, 70.0, 76.0)
SOUTH_BOX = (8.0, 13.0, 76.0, 80.0)
OFFICIAL_SHOCKS = ("warm_bay", "arabian_winds")


def _ymd(times) -> np.ndarray:
    out = np.empty(len(times), np.int32)
    for i, t in enumerate(times):
        out[i] = int(t.year) * 10000 + int(t.month) * 100 + int(t.day)
    return out


def _load_dates() -> np.ndarray:
    ds = nc.Dataset(str(DEFAULT_NC))
    raw = ds.variables["time"][:]
    times = nc.num2date(raw, ds.variables["time"].units, getattr(ds.variables["time"], "calendar", "standard"))
    ds.close()
    return _ymd(times)


def _spec(out: np.ndarray) -> list[str]:
    bad = []
    if not np.isfinite(out).all():
        return ["non-finite"]
    t2 = out[:, 0]
    lo = float(np.nextafter(np.float32(233.15), np.float32(333.15)))
    if float(t2.min()) < 233.15 or float(t2.max()) > 333.15:
        bad.append(f"t2m official [{float(t2.min()):.5f}, {float(t2.max()):.5f}]")
    if float(t2.min()) < lo:
        bad.append("t2m below nextafter clamp")
    if float(out[:, 1].min()) < 0.0 or float(out[:, 1].max()) > TP_MAX:
        bad.append("tp outside [0, 450]")
    if float(np.abs(out[:, 2:4]).max()) > WIND_MAX:
        bad.append("wind outside ±45")
    if float(out[:, 4].min()) < MSL_MIN or float(out[:, 4].max()) > MSL_MAX:
        bad.append("msl outside [92000, 106000]")
    if float(out[:, 5].min()) < TCWV_MIN or float(out[:, 5].max()) > TCWV_MAX:
        bad.append("tcwv outside [0.15, 120]")
    return bad


def _bounds_scan(pred: np.ndarray) -> dict:
    names = CHANNELS
    rows = {}
    for i, name in enumerate(names):
        sl = pred[:, :, i]
        rows[name] = {"min": float(sl.min()), "max": float(sl.max())}
    bad = []
    if not np.isfinite(pred).all():
        bad.append("non-finite")
    flat = pred.reshape(-1, 6, 32, 36)
    # Check a stacked view window-by-window would miss cross-window issues; the
    # global min/max above plus one validity pass per window is enough.
    n_bad = 0
    for i in range(pred.shape[0]):
        v = validity(pred[i], pred.shape[1]) + _spec(pred[i])
        if v:
            n_bad += 1
            if len(bad) < 8:
                bad.append({"window": i, "violations": v})
    return {"channel_range": rows, "windows_with_violations": n_bad, "examples": bad, "checked_shape": list(flat.shape)}


@torch.no_grad()
def _predict(model, bundle, t0: np.ndarray, steps: int = 10, batch: int = 4) -> np.ndarray:
    data = bundle["data"]
    beta = _beta_for(model.beta, steps)
    outs = []
    n = len(t0)
    for i in range(0, n, batch):
        sl = t0[i : i + batch]
        xs = np.stack([data[int(t) - 2 : int(t) + 1] for t in sl]).astype(np.float32)
        sc = np.stack([np.array([bundle["sin"][int(t)], bundle["cos"][int(t)]], np.float32) for t in sl])
        xt = torch.from_numpy(xs)
        st = torch.from_numpy(sc)
        fused = scale_separated_fuse(
            model.ar.rollout(xt, st, steps=steps),
            model.direct.predict(xt, st, steps=steps),
            beta,
        )
        outs.append(fused.detach().float().cpu().numpy())
        done = min(i + batch, n)
        if done == batch or done == n or done % 64 == 0:
            print(f"predict {done}/{n}", flush=True)
    return np.concatenate(outs, axis=0)


def _official_climate(bundle, dates: np.ndarray) -> np.ndarray:
    train = bundle["years"] <= 2019
    print(f"fitting 366-day climate on {int(train.sum())} days", flush=True)
    return climatology(bundle["data"][train], dates[train])


def _clim_on(clim: np.ndarray, dates: np.ndarray, idx: np.ndarray) -> np.ndarray:
    from monsoon_r1.stats import _doy_index
    import datetime as dt

    slots = np.empty(len(idx), np.int32)
    for i, t in enumerate(idx):
        ymd = int(dates[int(t)])
        day = dt.date(ymd // 10000, (ymd // 100) % 100, ymd % 100)
        slots[i] = _doy_index(day)
    return clim[slots]


def _lead_vs_climate(pred, bundle, dates, clim, t0, lead: int) -> dict:
    idx = t0 + lead
    hat = pred[:, lead - 1]
    true = bundle["data"][idx]
    pers = bundle["data"][t0]
    ref = _clim_on(clim, dates, idx)
    wlat = None
    from training.metrics import _rmse, lat_weights

    wlat = lat_weights(bundle["lat"])
    rm = _rmse(hat, true, wlat)
    rp = _rmse(pers, true, wlat)
    rc = _rmse(ref, true, wlat)
    best = np.minimum(rp, rc)
    ss = 1.0 - rm / np.maximum(best, 1e-6)
    tp_h, tp_t, tp_p, tp_c = hat[:, 1], true[:, 1], pers[:, 1], ref[:, 1]
    return {
        "ss": [float(v) for v in ss],
        "ss_mean": float(np.mean(ss)),
        "rmse": [float(v) for v in rm],
        "rmse_persist": [float(v) for v in rp],
        "rmse_clim": [float(v) for v in rc],
        "csi10_ge": _csi(tp_h, tp_t, 10.0),
        "csi10_gt": csi_gt(tp_h, tp_t, 10.0),
        "csi10_persist_ge": _csi(tp_p, tp_t, 10.0),
        "csi10_persist_gt": csi_gt(tp_p, tp_t, 10.0),
        "csi10_clim_ge": _csi(tp_c, tp_t, 10.0),
        "csi10_clim_gt": csi_gt(tp_c, tp_t, 10.0),
        "csi25_ge": _csi(tp_h, tp_t, 25.0),
        "csi25_gt": csi_gt(tp_h, tp_t, 25.0),
        "csi25_persist_ge": _csi(tp_p, tp_t, 25.0),
        "csi25_persist_gt": csi_gt(tp_p, tp_t, 25.0),
        "csi25_clim_ge": _csi(tp_c, tp_t, 25.0),
        "csi25_clim_gt": csi_gt(tp_c, tp_t, 25.0),
        "grad_ratio": _grad_ratio(hat, true),
    }


def _per_window_points(pred, bundle, dates, clim, t0, use_smooth: bool) -> dict:
    """Mean of per-window channel skill, which is what forecast_points averages."""
    from model.climatology import physical_climate

    ss_rows = []
    csi_rows = []
    for i, t in enumerate(t0):
        t = int(t)
        # Average the three scored leads inside the window, then average windows.
        window_ss = []
        window_csi = []
        for _lead, col in ((1, 0), (4, 3), (8, 7)):
            true = bundle["data"][t + _lead]
            pers = bundle["data"][t]
            if use_smooth:
                ref = _clim_on(clim, dates, np.array([t + _lead]))[0]
            else:
                ref = physical_climate(
                    bundle["clim_weights"],
                    bundle["clim_log_tp_weights"],
                    np.array([bundle["sin"][t + _lead]]),
                    np.array([bundle["cos"][t + _lead]]),
                )[0]
            sk = skill_vs_best_ref(pred[i, col], true, pers, ref)
            window_ss.append(float(np.nanmean(sk["ss"])))
            c_m = csi_gt(pred[i, col, 1], true[1], 10.0)
            c_p = csi_gt(pers[1], true[1], 10.0)
            c_c = csi_gt(ref[1], true[1], 10.0)
            vals = [v for v in (c_p, c_c) if np.isfinite(v)]
            ref_c = max(vals) if vals else float("nan")
            if np.isfinite(c_m) and np.isfinite(ref_c) and ref_c < 1:
                window_csi.append(float((c_m - ref_c) / (1.0 - ref_c)))
        ss_rows.append(float(np.nanmean(window_ss)))
        if window_csi:
            csi_rows.append(float(np.nanmean(window_csi)))
    return forecast_points(ss_rows, csi_rows)


def _regional(last: np.ndarray, box, t2m=0.0, tp=0.0, msl=0.0, tcwv_frac=0.0) -> np.ndarray:
    d = np.zeros_like(last)
    m = box_mask(box)
    d[0][m] = t2m
    d[1][m] = tp
    d[4][m] = msl
    if tcwv_frac != 0.0:
        d[5][m] = tcwv_frac * np.maximum(last[5][m], 0.0)
    return d.astype(np.float32)


def _shock_specs(last: np.ndarray) -> dict:
    return {
        "warm_bay": (make_shock("warm_ocean", last, None), BOX_BAY_OF_BENGAL),
        "arabian_winds": (make_shock("monsoon_stall", last, None), BOX_ARABIAN_SEA),
        "central_india_heat": (_heatwave(last), HEATWAVE_BOX),
        "western_ghats_moisture": (_regional(last, GHATS_BOX, tp=6.0, tcwv_frac=0.15), GHATS_BOX),
        "northeast_warm": (_regional(last, NORTHEAST_BOX, t2m=3.0, tcwv_frac=0.15), NORTHEAST_BOX),
        "northwest_heat_low": (_regional(last, NORTHWEST_BOX, t2m=2.0, msl=-400.0), NORTHWEST_BOX),
        "south_dry_heat": (_regional(last, SOUTH_BOX, t2m=2.5, tcwv_frac=-0.10), SOUTH_BOX),
    }


def _wind_speed(frame: np.ndarray, box) -> float:
    m = box_mask(box)
    return float(np.hypot(frame[2][m], frame[3][m]).mean()) if m.any() else float("nan")


def _pack_shock(base: np.ndarray, shocked: np.ndarray, box, std: np.ndarray) -> dict:
    checks = causality_checks(base, shocked, box, std)
    delta = shocked - base
    energy = ((delta / std[None, :, None, None]) ** 2).sum(axis=1)
    day = min(7, shocked.shape[0] - 1)
    packed = {k: checks[k] for k in checks}
    packed["spread_day1"] = _spread(energy[0], box)
    packed["spread_day8"] = _spread(energy[day], box)
    packed["day1"] = _channel_delta(delta[0], box)
    packed["day4"] = _channel_delta(delta[min(3, shocked.shape[0] - 1)], box)
    packed["day8"] = _channel_delta(delta[day], box)
    packed["wind_speed_day1_base"] = _wind_speed(base[0], box)
    packed["wind_speed_day1_shock"] = _wind_speed(shocked[0], box)
    packed["spec"] = _spec(shocked)
    return packed


def _shocks(model, bundle) -> dict:
    std = bundle["std"].astype(np.float64)
    dates = _monsoon_t0(bundle, 8)
    rows = []
    null_max = 0.0
    for t in dates:
        t = int(t)
        last = bundle["data"][t]
        init = bundle["data"][t - 2 : t + 1]
        doy = [float(bundle["sin"][t]), float(bundle["cos"][t])]
        base = simulate(model, init, doy, 10, None)
        zero = simulate(model, init, doy, 10, np.zeros((6, 32, 36), np.float32))
        null_max = max(null_max, float(np.max(np.abs(base - zero))))
        one = {"t0": t, "yday": int(bundle["yday"][t]), "year": int(bundle["years"][t]), "shocks": {}}
        for name, (pert, box) in _shock_specs(last).items():
            shocked = simulate(model, init, doy, 10, pert)
            one["shocks"][name] = _pack_shock(base, shocked, box, std)
        rows.append(one)
        print(f"shock yday {one['yday']}", flush=True)
    pair = []
    for row in rows:
        for name in OFFICIAL_SHOCKS:
            s = row["shocks"][name]
            pair.append({k: bool(s[k]) for k in ("nonzero", "localized", "propagates", "stable")})
    return {
        "null_max_abs_diff": null_max,
        "null_bitwise": null_max == 0.0,
        "official_points": causality_points(pair, null_max == 0.0),
        "n_dates": len(rows),
        "cases": rows,
    }


def _fail_list(shocks: dict) -> list[dict]:
    fails = []
    for row in shocks["cases"]:
        for name, s in row["shocks"].items():
            flags = [k for k in ("nonzero", "localized", "propagates", "stable", "no_teleport", "finite") if k in s and not s[k]]
            if flags or s.get("spec"):
                fails.append(
                    {
                        "yday": row["yday"],
                        "year": row["year"],
                        "shock": name,
                        "failed": flags,
                        "near_frac_day1": s.get("near_frac_day1"),
                        "spec": s.get("spec"),
                    }
                )
    return fails


def _edges(model, bundle) -> dict:
    t = int(_monsoon_t0(bundle, 8)[0])
    init = bundle["data"][t - 2 : t + 1]
    doy = [float(bundle["sin"][t]), float(bundle["cos"][t])]
    last = bundle["data"][t]
    warm = make_shock("warm_ocean", last, None)
    rows = {}
    outs = {}
    for steps in (8, 10, 12):
        base = simulate(model, init, doy, steps, None)
        zero = simulate(model, init, doy, steps, np.zeros((6, 32, 36), np.float32))
        shocked = simulate(model, init, doy, steps, warm)
        rows[str(steps)] = {
            "shape": list(base.shape),
            "null_max_abs": float(np.max(np.abs(base - zero))),
            "shock_max_abs": float(np.max(np.abs(shocked - base))),
            "validity": validity(base, steps),
            "spec": _spec(base),
            "shock_validity": validity(shocked, steps),
            "shock_spec": _spec(shocked),
            "finite": bool(np.isfinite(base).all() and np.isfinite(shocked).all()),
        }
        outs[steps] = base
    rows["prefix_8_in_10"] = float(np.max(np.abs(outs[8] - outs[10][:8])))
    rows["prefix_10_in_12"] = float(np.max(np.abs(outs[10] - outs[12][:10])))
    extreme = np.zeros((6, 32, 36), np.float32)
    extreme[0] = 400.0
    extreme[1] = -50.0
    extreme[4] = -20000.0
    extreme[5] = -30.0
    clamped = simulate(model, init, doy, 10, extreme)
    rows["extreme_perturbation"] = {"validity": validity(clamped, 10), "spec": _spec(clamped)}
    rng = np.random.default_rng(0)
    base = np.array([295.0, 4.0, 2.0, 1.0, 100500.0, 35.0], np.float32)[:, None, None]
    noise = rng.normal(0, 1, (3, 6, 32, 36)).astype(np.float32) * np.array([3, 3, 2, 2, 300, 8], np.float32)[None, :, None, None]
    synthetic = base + noise
    synthetic[:, 1] = np.abs(synthetic[:, 1])
    synthetic[:, 5] = np.abs(synthetic[:, 5]) + 0.5
    syn = simulate(model, synthetic, [float(np.sin(2 * np.pi * 160 / 365)), float(np.cos(2 * np.pi * 160 / 365))], 10, None)
    rows["synthetic_validator_state"] = {"validity": validity(syn, 10), "spec": _spec(syn), "shape": list(syn.shape)}
    return rows


def _grad_channels(pred: np.ndarray, true: np.ndarray) -> list[float]:
    def mag(a: np.ndarray) -> np.ndarray:
        dx = np.abs(np.diff(a, axis=-1)).mean(axis=(-1, -2))
        dy = np.abs(np.diff(a, axis=-2)).mean(axis=(-1, -2))
        return 0.5 * (dx + dy)

    gp = mag(pred.astype(np.float64))
    gt = mag(true.astype(np.float64))
    return [float(v) for v in (gp / np.maximum(gt, 1e-6)).mean(axis=0)]


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _smoke(model, bundle, t0: np.ndarray) -> float:
    t = int(t0[0])
    init = np.ascontiguousarray(bundle["data"][t - 2 : t + 1], dtype=np.float32)
    doy = [float(bundle["sin"][t]), float(bundle["cos"][t])]
    via_api = simulate(model, init, doy, 10, None)
    batched = _predict(model, bundle, np.array([t], np.int32), steps=10, batch=1)
    match = float(np.max(np.abs(via_api - batched[0])))
    zero = simulate(model, init, doy, 10, np.zeros((6, 32, 36), np.float32))
    null = float(np.max(np.abs(via_api - zero)))
    twelve = simulate(model, init, doy, 12, None)
    print(f"smoke match {match} null {null} steps12 {twelve.shape} finite {bool(np.isfinite(twelve).all())}", flush=True)
    if match != 0.0 or null != 0.0 or twelve.shape != (12, 6, 32, 36) or not np.isfinite(twelve).all():
        raise SystemExit("smoke failed")
    if _spec(twelve) or validity(twelve, 12):
        raise SystemExit(f"smoke bounds failed {_spec(twelve)} {validity(twelve, 12)}")
    return match


def main() -> None:
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    print("loading bundle", flush=True)
    bundle = load_bundle()
    dates = _load_dates()
    if len(dates) != len(bundle["data"]):
        raise SystemExit("date axis does not match data")
    print("loading fused model", flush=True)
    model = load_model()
    t0 = bundle["val_t0"]
    print(f"windows {len(t0)}", flush=True)
    match = _smoke(model, bundle, t0)
    pred = _predict(model, bundle, t0, steps=10, batch=4)
    true = np.stack([bundle["data"][int(t) + 1 : int(t) + 11] for t in t0])
    skill = score_predictions(pred, bundle, t0, leads=(1, 4, 8))
    clim = _official_climate(bundle, dates)
    official = {str(lead): _lead_vs_climate(pred, bundle, dates, clim, t0, lead) for lead in (1, 4, 8)}
    print("per-window points", flush=True)
    points_6 = _per_window_points(pred, bundle, dates, clim, t0, use_smooth=False)
    points_off = _per_window_points(pred, bundle, dates, clim, t0, use_smooth=True)
    rain = {}
    for day in (1, 4, 8):
        rain[str(day)] = {
            "ge10": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 10.0),
            "ge25": _rain_row(pred[:, day - 1, 1], true[:, day - 1, 1], 25.0),
            "gt10": csi_gt(pred[:, day - 1, 1], true[:, day - 1, 1], 10.0),
            "gt25": csi_gt(pred[:, day - 1, 1], true[:, day - 1, 1], 25.0),
        }
    ratios = np.stack([variance_ratio(pred[i, 7], true[i, 7]) for i in range(len(t0))])
    sharp = _sharpness(pred, true)
    print("shocks", flush=True)
    shocks = _shocks(model, bundle)
    print("edges", flush=True)
    edges = _edges(model, bundle)
    import time

    state = bundle["data"][int(t0[3]) - 2 : int(t0[3]) + 1]
    doy = [float(bundle["sin"][int(t0[3])]), float(bundle["cos"][int(t0[3])])]
    simulate(model, state, doy, 10, None)
    times = []
    for _ in range(10):
        t_start = time.perf_counter()
        simulate(model, state, doy, 10, None)
        times.append((time.perf_counter() - t_start) * 1000.0)
    report = {
        "system": "V1+DirectRegimeNet",
        "ar_weights": "weights/india_film_unet_seed42.pt",
        "direct_weights": "weights/direct_regime_fold0.pt",
        "beta": str(BETA_PATH.name),
        "n_windows": int(len(t0)),
        "years": "2020-2021",
        "serve_match_max_abs": match,
        "threads": 4,
        "skill_6harmonic": skill,
        "skill_smooth366": official,
        "forecast_points_per_window_6harmonic": points_6,
        "forecast_points_per_window_smooth366": points_off,
        "rain": rain,
        "sharpness": sharp,
        "grad_ratio_day8_by_channel": _grad_channels(pred[:, 7], true[:, 7]),
        "variance_ratio_day8_mean": [float(v) for v in np.nanmean(ratios, axis=0)],
        "anti_blur_day8_points": anti_blur_points(ratios),
        "bounds": _bounds_scan(pred),
        "local_simulate_ms": {
            "n": len(times),
            "mean": float(np.mean(times)),
            "max": float(np.max(times)),
        },
        "shocks": shocks,
        "shock_failures": _fail_list(shocks),
        "edges": edges,
    }
    path = ROOT / "logs" / "eval_v1_direct.json"
    path.write_text(json.dumps(_jsonable(report), indent=2), encoding="utf-8")
    s1 = skill["leads"]["1"]["ss_mean"]
    s4 = skill["leads"]["4"]["ss_mean"]
    s8 = skill["leads"]["8"]["ss_mean"]
    o1 = official["1"]["ss_mean"]
    o4 = official["4"]["ss_mean"]
    o8 = official["8"]["ss_mean"]
    print(
        f"SS6 {s1:.4f} {s4:.4f} {s8:.4f} score {skill['score']:.4f} "
        f"SSsmooth {o1:.4f} {o4:.4f} {o8:.4f}",
        flush=True,
    )
    print(
        f"CSI10 {skill['leads']['1']['csi10']:.4f} {skill['leads']['4']['csi10']:.4f} {skill['leads']['8']['csi10']:.4f} "
        f"CSI25 {skill['leads']['1']['csi25']:.4f} {skill['leads']['4']['csi25']:.4f} {skill['leads']['8']['csi25']:.4f}",
        flush=True,
    )
    print(
        f"SHOCK {shocks['official_points']:.5f} NULL {shocks['null_max_abs_diff']} "
        f"fails {len(report['shock_failures'])} bounds {report['bounds']['windows_with_violations']}",
        flush=True,
    )
    print(f"local_ms mean {report['local_simulate_ms']['mean']:.1f} max {report['local_simulate_ms']['max']:.1f}", flush=True)
    print(f"wrote {path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
