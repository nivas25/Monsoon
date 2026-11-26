"""Four monsoon features used only as U-Net inputs.

Upwind differences use replicate edges. dx shrinks with cos(latitude).
Nothing here is added to the predicted state.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Per-day scales that put a typical monsoon gradient near tanh's linear region.
# dx is in metres, so a tendency is multiplied by SECONDS_PER_DAY before tanh.
ADV_T2M_SCALE = 2.0
ADV_TCWV_SCALE = 5.0
MFC_SCALE = 10.0
LIFT_SCALE = 8.0
SECONDS_PER_DAY = 86400.0

# V3 divisors. Same per-day units as the four V1 features.
V3_ADV_T2M_SCALE = 3.0
V3_ADV_TCWV_SCALE = 8.0
V3_MFC_SCALE = 15.0
V3_LIFT_SCALE = 15.0
V3_VORT_SCALE = 2.5
V3_PG_SCALE = 150.0


def _shift(q: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Value of q at (row - dy, col - dx), replicate edges. dx > 0 looks west."""
    left = max(dx, 0)
    right = max(-dx, 0)
    top = max(dy, 0)
    bottom = max(-dy, 0)
    padded = F.pad(q, (left, right, top, bottom), mode="replicate")
    h, w = q.shape[-2], q.shape[-1]
    y0 = top - dy
    x0 = left - dx
    return padded[..., y0 : y0 + h, x0 : x0 + w]


def _upwind_grad(q: torch.Tensor, vel: torch.Tensor, dx_m: torch.Tensor, along_x: bool) -> torch.Tensor:
    """Upstream ∂q. vel > 0 moves toward increasing index."""
    if along_x:
        qm = _shift(q, dx=1, dy=0)
        qp = _shift(q, dx=-1, dy=0)
        spacing = dx_m
    else:
        qm = _shift(q, dx=0, dy=1)
        qp = _shift(q, dx=0, dy=-1)
        spacing = dx_m
    back = (q - qm) / spacing
    fwd = (qp - q) / spacing
    return torch.where(vel >= 0, back, fwd)


def _central(q: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    return 0.5 * (_shift(q, -dx, -dy) - _shift(q, dx, dy))


def monsoon_features(
    x: torch.Tensor,
    anom: torch.Tensor,
    oro_norm: torch.Tensor,
    dx_m: torch.Tensor,
    dy_m: torch.Tensor,
    include_v3_features: bool = True,
) -> torch.Tensor:
    """Physical inputs. False returns the original 4 V1 channels.

    True returns 8 channels: adv_t2m, adv_tcwv, mfc, oro_lift, sat_proxy,
    vorticity, pg_x, pg_y. V1 checkpoints stay compatible only when the caller
    passes include_v3_features=False.
    """
    u = x[:, 2]
    v = x[:, 3]
    tcwv = x[:, 5]
    dx = dx_m if dx_m.dim() == u.dim() else dx_m.view(1, dx_m.shape[-2], 1)
    dy = dy_m if dy_m.dim() == u.dim() else dy_m.view(1, 1, 1)

    dtx = _upwind_grad(anom[:, 0], u, dx, along_x=True)
    dty = _upwind_grad(anom[:, 0], v, dy, along_x=False)
    adv_t2m = -(u * dtx + v * dty) * SECONDS_PER_DAY

    dqx = _upwind_grad(anom[:, 5], u, dx, along_x=True)
    dqy = _upwind_grad(anom[:, 5], v, dy, along_x=False)
    adv_tcwv = -(u * dqx + v * dqy) * SECONDS_PER_DAY

    qu = tcwv * u
    qv = tcwv * v
    mfc = -(_central(qu, dx=1, dy=0) / dx + _central(qv, dx=0, dy=1) / dy) * SECONDS_PER_DAY

    oro = oro_norm[:, 0] if oro_norm.dim() == 4 else oro_norm
    slope = u * _central(oro, dx=1, dy=0) / dx + v * _central(oro, dx=0, dy=1) / dy
    lift = tcwv * F.relu(slope) * SECONDS_PER_DAY

    if not include_v3_features:
        return torch.stack(
            [
                torch.tanh(adv_t2m / ADV_T2M_SCALE),
                torch.tanh(adv_tcwv / ADV_TCWV_SCALE),
                torch.tanh(mfc / MFC_SCALE),
                torch.tanh(lift / LIFT_SCALE),
            ],
            dim=1,
        )

    t2m = x[:, 0]
    q_sat = 25.0 * torch.exp(0.065 * (t2m - 290.0)) * torch.exp(-oro * 0.8)
    sat_proxy = torch.tanh((tcwv / torch.clamp(q_sat, min=2.0)) - 1.0)
    vort = (_central(v, dx=1, dy=0) / dx - _central(u, dx=0, dy=1) / dy) * SECONDS_PER_DAY
    pg_x = -(_central(anom[:, 4], dx=1, dy=0) / dx) * SECONDS_PER_DAY
    pg_y = -(_central(anom[:, 4], dx=0, dy=1) / dy) * SECONDS_PER_DAY
    return torch.stack(
        [
            torch.tanh(adv_t2m / V3_ADV_T2M_SCALE),
            torch.tanh(adv_tcwv / V3_ADV_TCWV_SCALE),
            torch.tanh(mfc / V3_MFC_SCALE),
            torch.tanh(lift / V3_LIFT_SCALE),
            sat_proxy,
            torch.tanh(vort / V3_VORT_SCALE),
            torch.tanh(pg_x / V3_PG_SCALE),
            torch.tanh(pg_y / V3_PG_SCALE),
        ],
        dim=1,
    )
