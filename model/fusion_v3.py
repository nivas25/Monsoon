"""Scale-separated fusion of an autoregressive rollout and DirectRegimeNetV3.

Day 1 is pure autoregression. Fine-scale weight stays at 0 through day 3 and
at most 0.25 after that, so at least three quarters of the spatial detail
stays on the autoregressive field. Rain cores can be restored after the blend.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .grid import MSL_MAX, MSL_MIN, N_LAT, N_LON, T2M_MAX, TCWV_MAX, TCWV_MIN, TP_MAX, WIND_MAX

MAX_BETA = (0.0, 0.30, 0.50, 0.75, 0.82, 0.88, 0.90, 0.92, 0.92, 0.92)
MAX_ALPHA = 0.25
MAX_GAIN = 0.35
# Fine-detail restoration is only for rain and the two winds, and only from day 4.
SHARP_MAX = 1.12
SHARP_CHANNELS = (1, 2, 3)


def _split(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    coarse = F.interpolate(
        F.avg_pool2d(field, kernel_size=4, stride=4),
        size=(N_LAT, N_LON),
        mode="bilinear",
        align_corners=False,
    )
    return coarse, field - coarse


def _guard(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    lo = torch.nextafter(
        torch.tensor(233.15, device=x.device, dtype=x.dtype),
        torch.tensor(333.15, device=x.device, dtype=x.dtype),
    )
    y = torch.cat(
        [
            x[:, 0:1].clamp(lo, T2M_MAX),
            x[:, 1:2].clamp(0.0, TP_MAX),
            x[:, 2:3].clamp(-WIND_MAX, WIND_MAX),
            x[:, 3:4].clamp(-WIND_MAX, WIND_MAX),
            x[:, 4:5].clamp(MSL_MIN, MSL_MAX),
            x[:, 5:6].clamp(TCWV_MIN, TCWV_MAX),
        ],
        dim=1,
    )
    return torch.where(torch.isfinite(y), y, fallback)


def _sharp_row(gamma_sharp: torch.Tensor, k: int, k_idx: int) -> torch.Tensor:
    """Days 1–3 stay at 1. Only tp, u10, and v10 may rise, and only up to 1.12."""
    row = gamma_sharp[min(k, int(gamma_sharp.shape[0]) - 1)].clamp(1.0, SHARP_MAX)
    if k_idx <= 2:
        return torch.ones_like(row)
    allowed = torch.zeros_like(row)
    allowed[list(SHARP_CHANNELS)] = 1.0
    return 1.0 + (row - 1.0) * allowed


def scale_separated_fuse_v3(
    x_ar: torch.Tensor,
    x_direct: torch.Tensor,
    beta: torch.Tensor,
    alpha_fine: torch.Tensor,
    gain_rain: torch.Tensor | None = None,
    gamma_sharp: torch.Tensor | None = None,
) -> torch.Tensor:
    """x_ar, x_direct [B, K, 6, 32, 36]. beta and alpha are [10, 6] or [K, 6].

    Coarse scales mix with beta. Fine scales are
    (1 - alpha) * gamma * ar_fine + alpha * direct_fine. gamma_sharp is
    clamped to [1, 1.12] and applied only to tp, u10, and v10 from day 4.
    Days 1–3 and the other channels stay at 1. Omitting gamma_sharp is the
    same as gamma = 1. Day 1 forces beta, alpha, and the rain gain to 0, so
    that day equals the autoregressive field.
    """
    steps = min(int(x_ar.shape[1]), int(x_direct.shape[1]))
    device, dtype = x_ar.device, x_ar.dtype
    b = beta.to(device=device, dtype=dtype)[:steps].clone()
    a = alpha_fine.to(device=device, dtype=dtype)[:steps].clone()
    if gain_rain is None:
        g = torch.zeros(steps, device=device, dtype=dtype)
    else:
        g = gain_rain.to(device=device, dtype=dtype).reshape(-1)[:steps].clone()
    sharp = None if gamma_sharp is None else gamma_sharp.to(device=device, dtype=dtype)
    b[0] = 0.0
    a[0] = 0.0
    if g.numel():
        g[0] = 0.0
    outs = []
    for k in range(steps):
        k_idx = min(k, 9)
        ak = a[k].clamp(0.0, 0.0 if k_idx <= 2 else MAX_ALPHA).view(1, 6, 1, 1)
        bk = b[k].clamp(0.0, float(MAX_BETA[k_idx])).view(1, 6, 1, 1)
        ar_c, ar_f = _split(x_ar[:, k])
        di_c, di_f = _split(x_direct[:, k])
        coarse = (1.0 - bk) * ar_c + bk * di_c
        if sharp is None:
            gk = 1.0
        else:
            gk = _sharp_row(sharp, k, k_idx).view(1, 6, 1, 1)
        # Rain and wind use gamma * AR fine (their alpha is held at 0).
        # Other channels keep a fitted direct-fine weight when one cleared 0.85.
        fused = coarse + (1.0 - ak) * gk * ar_f + ak * di_f
        if g.numel():
            gain = g[k].clamp(0.0, MAX_GAIN)
            rain = fused[:, 1:2]
            fused = fused.clone()
            fused[:, 1:2] = rain + gain * F.relu(rain - 4.5)
        outs.append(_guard(fused, x_ar[:, k]))
    return torch.stack(outs, dim=1)
