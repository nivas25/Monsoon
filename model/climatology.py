"""Six-harmonic climatology and per-pixel anomaly scales.

Basis is [1, sin θ, cos θ, ..., sin 6θ, cos 6θ]. Higher harmonics come from
the angle-addition recurrence, so only (sin θ, cos θ) is required. One day
is a rotation by 2π/365.25.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .grid import DTH, N_BASIS, N_HARM


def advance_sincos(sin_t: torch.Tensor, cos_t: torch.Tensor, days: float):
    """Rotate θ by an integer or fractional number of days."""
    dth = float(days) * DTH
    s = math.sin(dth)
    c = math.cos(dth)
    sin_n = sin_t * c + cos_t * s
    cos_n = cos_t * c - sin_t * s
    return sin_n, cos_n


def harmonic_pair(sin_t: torch.Tensor, cos_t: torch.Tensor, k: int):
    """sin(kθ), cos(kθ) from sin θ, cos θ."""
    if k < 1:
        raise ValueError("k starts at 1")
    sk, ck = sin_t, cos_t
    for _ in range(1, k):
        sk, ck = sk * cos_t + ck * sin_t, ck * cos_t - sk * sin_t
    return sk, ck


def basis_from_sincos(sin_t: torch.Tensor, cos_t: torch.Tensor) -> torch.Tensor:
    """[...,] sin, cos -> [..., 13] basis."""
    parts = [torch.ones_like(sin_t), sin_t, cos_t]
    sk, ck = sin_t, cos_t
    for _ in range(2, N_HARM + 1):
        sk, ck = sk * cos_t + ck * sin_t, ck * cos_t - sk * sin_t
        parts.append(sk)
        parts.append(ck)
    return torch.stack(parts, dim=-1)


def eval_clim(weights: torch.Tensor, sin_t: torch.Tensor, cos_t: torch.Tensor) -> torch.Tensor:
    """weights [13, C, H, W], sin/cos [B] -> [B, C, H, W]."""
    basis = basis_from_sincos(sin_t, cos_t)
    return torch.einsum("bd,dchw->bchw", basis, weights)


def _basis_np(sin_t: np.ndarray, cos_t: np.ndarray) -> np.ndarray:
    parts = [np.ones_like(sin_t), sin_t, cos_t]
    sk, ck = sin_t, cos_t
    for _ in range(2, N_HARM + 1):
        sk, ck = sk * cos_t + ck * sin_t, ck * cos_t - sk * sin_t
        parts.append(sk)
        parts.append(ck)
    return np.stack(parts, axis=-1).astype(np.float64)


def fit_ridge(target: np.ndarray, sin_t: np.ndarray, cos_t: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Ridge least squares. target [N, C, H, W] -> weights [13, C, H, W]."""
    basis = _basis_np(sin_t.astype(np.float64), cos_t.astype(np.float64))
    gram = basis.T @ basis
    gram = gram + ridge * np.eye(N_BASIS, dtype=np.float64)
    rhs = np.einsum("nd,nchw->dchw", basis, target.astype(np.float64))
    c, h, w = rhs.shape[1:]
    solved = np.linalg.solve(gram, rhs.reshape(N_BASIS, -1))
    return solved.reshape(N_BASIS, c, h, w).astype(np.float32)


def anomaly_std(data: np.ndarray, clim: np.ndarray, floor: np.ndarray) -> np.ndarray:
    """Temporal std of data - clim. floor broadcasts to [1, C, 1, 1] or [1, C, H, W]."""
    resid = data.astype(np.float64) - clim.astype(np.float64)
    std = resid.std(axis=0, keepdims=True).astype(np.float32)
    floor = np.asarray(floor, dtype=np.float32)
    return np.maximum(std, floor)


def numpy_climate(weights: np.ndarray, sin_t: np.ndarray, cos_t: np.ndarray) -> np.ndarray:
    """weights [13,C,H,W], sin/cos [N] -> [N,C,H,W]."""
    basis = _basis_np(sin_t, cos_t).astype(np.float32)
    return np.einsum("nd,dchw->nchw", basis, weights.astype(np.float32))


def physical_climate(
    weights: np.ndarray,
    log_tp_weights: np.ndarray,
    sin_t: np.ndarray,
    cos_t: np.ndarray,
) -> np.ndarray:
    """Physical seasonal anchor. Precipitation is expm1 of the log1p harmonic."""
    clim = numpy_climate(weights, sin_t, cos_t).copy()
    log_c = numpy_climate(log_tp_weights, sin_t, cos_t)[:, 0]
    clim[:, 1] = np.clip(np.expm1(np.clip(log_c, 0.0, 5.6)), 0.0, 450.0)
    clim[:, 5] = np.clip(clim[:, 5], 0.15, 120.0)
    return clim
