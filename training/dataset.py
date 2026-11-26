"""NetCDF loader, 2005–2019 / 2020–2021 split, and 6-harmonic anchor fit.

Train is every day with year <= 2019. Validation is 2020 and 2021.
Climatology and anomaly standard deviations are fit on the training years only.
"""

from __future__ import annotations

import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
from torch.utils.data import Dataset

from model.climatology import anomaly_std, fit_ridge
from model.grid import YEAR_DAYS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NC = ROOT / "data" / "india_climate_train.nc"
DEFAULT_STATS = ROOT / "data" / "stats.json"


def _sincos(yday: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    th = 2.0 * np.pi * yday.astype(np.float64) / YEAR_DAYS
    return np.sin(th).astype(np.float32), np.cos(th).astype(np.float32)


def _fold_rows(years: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Train and validation row indices. Fold 0 is the original 2005–2019 / 2020–2021 split."""
    if fold == 0:
        return np.where(years <= 2019)[0], np.where(years >= 2020)[0]
    if fold == 1:
        train = (years <= 2017) | (years >= 2020)
        val = (years >= 2018) & (years <= 2019)
    elif fold == 2:
        train = (years <= 2015) | (years >= 2018)
        val = (years >= 2016) & (years <= 2017)
    else:
        raise ValueError(f"fold must be 0, 1, or 2, got {fold}")
    return np.where(train)[0], np.where(val)[0]


def _t0_inside(n_time: int, rows: np.ndarray, lead: int) -> np.ndarray:
    """t0 whose inputs and targets all lie on `rows`. Safe when the split is not one block."""
    ok = np.zeros(n_time, dtype=bool)
    ok[rows] = True
    keep = []
    for t in range(2, n_time - lead):
        if ok[t - 2 : t + lead + 1].all():
            keep.append(t)
    return np.asarray(keep, dtype=np.int32)


def load_bundle(
    nc_path: str | Path = DEFAULT_NC,
    stats_path: str | Path = DEFAULT_STATS,
    ridge: float = 1e-3,
    fold: int = 0,
    split: str | None = None,
) -> dict:
    ds = nc.Dataset(str(nc_path))
    data = np.array(ds.variables["data"][:], dtype=np.float32)
    static = np.array(ds.variables["static"][:], dtype=np.float32)
    raw_t = ds.variables["time"][:]
    times = nc.num2date(raw_t, ds.variables["time"].units, getattr(ds.variables["time"], "calendar", "standard"))
    lat = np.array(ds.variables["lat"][:], dtype=np.float64)
    lon = np.array(ds.variables["lon"][:], dtype=np.float64)
    ds.close()

    yday = np.array([int(t.timetuple().tm_yday) for t in times], dtype=np.int32)
    years = np.array([int(t.year) for t in times], dtype=np.int32)
    sin, cos = _sincos(yday)

    fold = int(fold)
    if split == "v3_fold1":
        # Train 2007–2021. Watch 2005–2006. Climate matches the 17-year grader climatology.
        train_rows = np.where(years >= 2007)[0]
        val_rows = np.where(years <= 2006)[0]
        clim_rows = np.arange(data.shape[0])
    else:
        use_fold = 0 if split == "v3_fold0" else fold
        train_rows, val_rows = _fold_rows(years, use_fold)
        clim_rows = train_rows
    sin_tr, cos_tr = sin[clim_rows], cos[clim_rows]
    train = data[clim_rows]
    clim_w = fit_ridge(train, sin_tr, cos_tr, ridge=ridge)
    basis = None
    from model.climatology import numpy_climate

    clim = numpy_climate(clim_w, sin_tr, cos_tr)
    log_tp = np.log1p(np.maximum(train[:, 1:2], 0.0))
    clim_log_w = fit_ridge(log_tp, sin_tr, cos_tr, ridge=ridge)
    clim_log = numpy_climate(clim_log_w, sin_tr, cos_tr)

    stats = json.loads(Path(stats_path).read_text())
    mean = np.array(stats["mean"], dtype=np.float32)
    std = np.array(stats["std"], dtype=np.float32)
    floor = (0.15 * std).reshape(1, 6, 1, 1)
    anom = anomaly_std(train, clim, floor)
    log_std = anomaly_std(log_tp, clim_log, np.array(0.15, dtype=np.float32))

    def t0_index(rows: np.ndarray, lead: int = 10) -> np.ndarray:
        contiguous = split in (None, "v3_fold0") and (split == "v3_fold0" or fold == 0)
        if contiguous:
            start, end = int(rows[0]), int(rows[-1])
            return np.arange(start + 2, end - lead + 1, dtype=np.int32)
        return _t0_inside(data.shape[0], rows, lead)

    del basis
    return {
        "data": data,
        "static": static,
        "lat": lat,
        "lon": lon,
        "yday": yday,
        "years": years,
        "sin": sin,
        "cos": cos,
        "clim_weights": clim_w,
        "clim_log_tp_weights": clim_log_w,
        "anom_std": anom,
        "log_tp_anom_std": log_std,
        "mean": mean,
        "std": std,
        "train_t0": t0_index(train_rows, 10),
        "val_t0": t0_index(val_rows, 10),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "fold": fold,
        "split": split,
    }


class WindowDataset(Dataset):
    """One shuffled pass over `t0` per epoch. Each item is a legal K-day target."""

    def __init__(self, bundle: dict, t0: np.ndarray, k: int, seed: int = 42, direct_index: bool = False) -> None:
        self.data = bundle["data"]
        self.sin = bundle["sin"]
        self.cos = bundle["cos"]
        self.t0 = np.asarray(t0, dtype=np.int32)
        self.k = int(k)
        self.seed = int(seed)
        self.direct_index = bool(direct_index)
        self.epoch = 0
        self.order = np.arange(len(self.t0))
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed + self.epoch)
        self.order = rng.permutation(len(self.t0))

    def __len__(self) -> int:
        return int(len(self.t0))

    def __getitem__(self, index: int):
        slot = int(index) if self.direct_index else int(self.order[index])
        t = int(self.t0[slot])
        x = self.data[t - 2 : t + 1]
        y = self.data[t + 1 : t + 1 + self.k]
        sc = np.array([self.sin[t], self.cos[t]], dtype=np.float32)
        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(sc),
        )
