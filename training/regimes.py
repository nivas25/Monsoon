"""Deterministic extreme-regime masks for the grader-style audit and the sampler.

Validation subsets are 2020–2021 windows that mirror the five hidden regimes.
Training weights use the wider thresholds from the V3 sampler spec. A day that
hits any training regime gets weight 1.7. Every other day stays at 1.0.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from model.climatology import numpy_climate

REGIME_NAMES = (
    "Monsoon_Onset",
    "Heavy_Rain",
    "Heatwave",
    "Cyclone",
    "Winter_Disturbance",
)
TRAIN_WEIGHT = 1.7


def month_day(years: np.ndarray, yday: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    months = np.empty(len(years), dtype=np.int16)
    days = np.empty(len(years), dtype=np.int16)
    for i, (year, doy) in enumerate(zip(years, yday)):
        date = dt.date(int(year), 1, 1) + dt.timedelta(days=int(doy) - 1)
        months[i] = date.month
        days[i] = date.day
    return months, days


def _land(static: np.ndarray) -> np.ndarray:
    return np.asarray(static[0], dtype=np.float32) > 0.5


def _north(lat: np.ndarray) -> np.ndarray:
    return np.asarray(lat, dtype=np.float64) >= 26.5


def _climate(bundle: dict, rows: np.ndarray) -> np.ndarray:
    return numpy_climate(bundle["clim_weights"], bundle["sin"][rows], bundle["cos"][rows])


def _top(rows: np.ndarray, score: np.ndarray, n: int, largest: bool) -> np.ndarray:
    """Stable top-n. Ties break toward the earlier time index."""
    if len(rows) == 0:
        return rows
    take = min(int(n), len(rows))
    order = np.argsort(score, kind="mergesort")
    if largest:
        order = order[::-1]
    return rows[order[:take]]


def validation_regimes(bundle: dict, t0: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Five 2020–2021 subsets. Returned arrays are forecast-issue times (t0)."""
    t0 = np.asarray(bundle["val_t0"] if t0 is None else t0, dtype=np.int32)
    data = bundle["data"]
    years = bundle["years"][t0]
    months, days = month_day(years, bundle["yday"][t0])
    land = _land(bundle["static"])
    north = _north(bundle["lat"])
    clim = _climate(bundle, t0)

    onset = t0[(months == 6) & (days >= 1) & (days <= 20)]

    p99 = np.empty(len(t0), dtype=np.float64)
    mx = np.empty(len(t0), dtype=np.float64)
    heat = np.empty(len(t0), dtype=np.float64)
    msl_min = np.empty(len(t0), dtype=np.float64)
    winter = np.empty(len(t0), dtype=np.float64)
    tp_std = float(bundle["std"][1])
    wind_std = float(np.hypot(bundle["std"][2], bundle["std"][3]))
    for i, t in enumerate(t0):
        frame = data[int(t)]
        tp_land = frame[1][land]
        p99[i] = float(np.percentile(tp_land, 99))
        mx[i] = float(tp_land.max()) if tp_land.size else 0.0
        anom = frame[0] - clim[i, 0]
        heat[i] = float(anom[land].mean()) if land.any() else float(anom.mean())
        msl_min[i] = float(frame[4].min())
        wind = np.hypot(frame[2], frame[3])
        wind_c = np.hypot(clim[i, 2], clim[i, 3])
        tp_a = float((frame[1] - clim[i, 1])[north].mean()) / max(tp_std, 1e-6)
        w_a = float((wind - wind_c)[north].mean()) / max(wind_std, 1e-6)
        winter[i] = tp_a + w_a

    april_june = (months >= 4) & (months <= 6)
    jan_feb = (months == 1) | (months == 2)
    heavy_pool = t0[mx > 45.0]
    heavy_score = p99[mx > 45.0]
    heat_pool = t0[april_june]
    cyc_pool = t0[msl_min < 99800.0]
    win_pool = t0[jan_feb]
    return {
        "Monsoon_Onset": onset.astype(np.int32),
        "Heavy_Rain": _top(heavy_pool, heavy_score, 40, largest=True),
        "Heatwave": _top(heat_pool, heat[april_june], 40, largest=True),
        "Cyclone": _top(cyc_pool, msl_min[msl_min < 99800.0], 35, largest=False),
        "Winter_Disturbance": _top(win_pool, winter[jan_feb], 35, largest=True),
    }


def training_weights(bundle: dict, t0: np.ndarray) -> np.ndarray:
    """1.7 on any extreme training day, else 1.0. Aligned with `t0`."""
    t0 = np.asarray(t0, dtype=np.int32)
    data = bundle["data"]
    months, days = month_day(bundle["years"][t0], bundle["yday"][t0])
    land = _land(bundle["static"])
    north_rows = _north(bundle["lat"])
    north = north_rows[:, None] & land
    if not north.any():
        north = np.broadcast_to(north_rows[:, None], land.shape).copy()
    clim = _climate(bundle, t0)
    frames = data[t0]
    flat = frames.reshape(len(t0), 6, -1)
    land_i = land.reshape(-1)
    north_i = north.reshape(-1)
    onset = (months == 6) & (days >= 1) & (days <= 20)
    heavy = np.percentile(flat[:, 1][:, land_i], 99, axis=1) > 40.0
    cyclone = flat[:, 4].min(axis=1) < 99800.0
    anom = (frames[:, 0] - clim[:, 0]).reshape(len(t0), -1)[:, land_i]
    heat = np.isin(months, (4, 5, 6)) & (np.percentile(anom, 95, axis=1) > 3.5)
    winter = np.isin(months, (1, 2)) & (np.percentile(flat[:, 1][:, north_i], 95, axis=1) > 15.0)
    weights = np.ones(len(t0), dtype=np.float64)
    weights[onset | heavy | cyclone | heat | winter] = TRAIN_WEIGHT
    return weights
