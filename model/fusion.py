"""Lead-gated coarse fusion of an autoregressive rollout and a direct forecast.

Day 1 is locked to the autoregressive field. Fine detail always comes from the
autoregressive rollout unless a caller passes a fine-scale weight.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .grid import MSL_MAX, MSL_MIN, N_LAT, N_LON, T2M_MAX, T2M_MIN, TCWV_MAX, TCWV_MIN, TP_MAX, WIND_MAX

# Day index 0 is locked. Later days may take at most this much of the direct coarse field.
MAX_BETA = (0.0, 0.25, 0.45, 0.70, 0.80, 0.85, 0.90, 0.92, 0.92, 0.92)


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
        torch.tensor(T2M_MIN, device=x.device, dtype=x.dtype),
        torch.tensor(T2M_MAX, device=x.device, dtype=x.dtype),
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


def scale_separated_fuse(
    x_ar: torch.Tensor,
    x_direct: torch.Tensor,
    beta: torch.Tensor,
    alpha_fine: torch.Tensor | None = None,
) -> torch.Tensor:
    """x_ar, x_direct [B, K, 6, 32, 36]. beta [10, 6] or [K, 6]. Day 0 is forced to 0."""
    steps = min(x_ar.shape[1], x_direct.shape[1])
    b = beta.to(device=x_ar.device, dtype=x_ar.dtype)
    if b.shape[0] < steps:
        raise ValueError(f"beta has {b.shape[0]} leads, need {steps}")
    b = b[:steps].clone()
    b[0] = 0.0
    outs = []
    for k in range(steps):
        ar = x_ar[:, k]
        direct = x_direct[:, k]
        ar_c, ar_f = _split(ar)
        di_c, di_f = _split(direct)
        bk = b[k].view(1, 6, 1, 1)
        fused = ar_f + (1.0 - bk) * ar_c + bk * di_c
        if alpha_fine is not None:
            ak = alpha_fine.to(device=x_ar.device, dtype=x_ar.dtype)[k].view(1, 6, 1, 1)
            fused = fused + ak * (di_f - ar_f)
        outs.append(_guard(fused, ar))
    return torch.stack(outs, dim=1)
