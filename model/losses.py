"""Loss aligned with latitude-free grader terms: normalised MSE, CSI-weighted rain, light sharpness."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grid import TP_STD_REF

# Days 1..8. Shorter rollouts use the leading entries and renormalise.
_LEAD = (2.0, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 2.5)
_CONT = (0, 2, 3, 4, 5)


def lead_weights(k: int, device, dtype) -> torch.Tensor:
    w = torch.tensor(_LEAD[:k], device=device, dtype=dtype)
    w = w / w.sum()
    return w.view(1, k, 1, 1, 1)


class IndiaFiLMLoss(nn.Module):
    def __init__(self, stats_std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("std", stats_std.float().view(1, 1, 6, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """pred, target [B, K, 6, 32, 36] in physical units."""
        std = self.std.to(dtype=pred.dtype)
        w = lead_weights(pred.shape[1], pred.device, pred.dtype)
        cont = list(_CONT)
        err_c = (pred[:, :, cont] - target[:, :, cont]) / std[:, :, cont]
        mse_c = (err_c.pow(2) * w).sum(dim=1).mean()

        tp_p = pred[:, :, 1]
        tp_t = target[:, :, 1].clamp(min=0.0)
        w_tp = 1.0 + 1.2 * (tp_t >= 10.0).to(pred.dtype) + 1.5 * (tp_t >= 25.0).to(pred.dtype)
        w_k = w[:, :, 0]
        mse_tp = (w_tp * ((tp_p - tp_t) / TP_STD_REF) ** 2 * w_k).sum(dim=1).mean()
        log_mse = F.mse_loss(torch.log1p(tp_p.clamp(min=0.0)), torch.log1p(tp_t))

        pn = pred / std
        tn = target / std
        gx_p, gy_p = pn[..., :, 1:] - pn[..., :, :-1], pn[..., 1:, :] - pn[..., :-1, :]
        gx_t, gy_t = tn[..., :, 1:] - tn[..., :, :-1], tn[..., 1:, :] - tn[..., :-1, :]
        loss_grad = (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()
        loss_var = (pn.std(dim=(-2, -1)) - tn.std(dim=(-2, -1))).abs().mean()

        total = mse_c + mse_tp + 0.25 * log_mse + 0.03 * loss_grad + 0.015 * loss_var
        return {
            "loss": total,
            "mse_c": mse_c.detach(),
            "mse_tp": mse_tp.detach(),
            "log": log_mse.detach(),
            "grad": loss_grad.detach(),
            "var": loss_var.detach(),
        }


def soft_csi_loss(tp_pred: torch.Tensor, tp_true: torch.Tensor, thresh: float, temp: float) -> torch.Tensor:
    p_pred = torch.sigmoid((tp_pred - thresh) / temp)
    p_true = (tp_true >= thresh).float()
    inter = (p_pred * p_true).sum(dim=(-2, -1))
    union = p_pred.sum(dim=(-2, -1)) + p_true.sum(dim=(-2, -1)) - inter + 1e-4
    return (1.0 - inter / union).mean()


# Days 1..10 for the direct head. Renormalised to sum to 1.
_DIRECT_LEAD = (1.5, 1.0, 1.0, 2.5, 1.2, 1.2, 1.5, 3.0, 1.5, 1.5)


class DirectRegimeLoss(nn.Module):
    """Ten-lead loss: global-std MSE, symmetric rain boost, soft CSI, light gradient."""

    def __init__(self, stats_std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("std", stats_std.float().view(1, 1, 6, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        std = self.std.to(dtype=pred.dtype)
        k = pred.shape[1]
        w = torch.tensor(_DIRECT_LEAD[:k], device=pred.device, dtype=pred.dtype)
        w = (w / w.sum()).view(1, k, 1, 1, 1)
        err = (pred - target) / std
        mse = (err.pow(2) * w).sum(dim=1).mean()

        tp_p = pred[:, :, 1]
        tp_t = target[:, :, 1].clamp(min=0.0)
        w_tp = 1.0 + 1.0 * (tp_t >= 10.0).to(pred.dtype) + 1.5 * (tp_t >= 25.0).to(pred.dtype)
        w_lead = w.view(1, k, 1, 1)
        mse_tp = (w_tp * ((tp_p - tp_t) / TP_STD_REF) ** 2 * w_lead).sum(dim=1).mean()
        log_mse = F.mse_loss(torch.log1p(tp_p.clamp(min=0.0)), torch.log1p(tp_t))
        csi = soft_csi_loss(tp_p, tp_t, 10.0, 2.5) + soft_csi_loss(tp_p, tp_t, 25.0, 5.0)

        pn = pred / std
        tn = target / std
        gx = (pn[..., :, 1:] - pn[..., :, :-1]) - (tn[..., :, 1:] - tn[..., :, :-1])
        gy = (pn[..., 1:, :] - pn[..., :-1, :]) - (tn[..., 1:, :] - tn[..., :-1, :])
        loss_grad = gx.abs().mean() + gy.abs().mean()

        total = mse + mse_tp + 0.25 * log_mse + 0.12 * csi + 0.02 * loss_grad
        return {"loss": total, "mse": mse.detach(), "mse_tp": mse_tp.detach(), "csi": csi.detach(), "grad": loss_grad.detach()}


# Relative lead weights. They are renormalised to sum to 1 so the learning
# rates specified for V3 stay on the same scale as a per-step MSE.
_V3_STAGE4 = (2.0, 1.0, 1.0, 2.5)
_V3_STAGE8 = (2.0, 1.0, 1.0, 2.5, 1.2, 1.2, 1.5, 3.0)
_V3_DIRECT = (1.8, 1.0, 1.0, 2.5, 1.2, 1.2, 1.5, 3.0, 1.5, 1.5)


def v3_lead_weights(k: int, schedule: str, device, dtype) -> torch.Tensor:
    if schedule == "direct" or (schedule == "auto" and k >= 10):
        src = _V3_DIRECT
    elif schedule == "stage8" or (schedule == "auto" and k >= 5):
        src = _V3_STAGE8
    else:
        src = _V3_STAGE4
    values = list(src[:k])
    while len(values) < k:
        values.append(src[-1])
    w = torch.tensor(values, device=device, dtype=dtype)
    w = w / w.sum()
    return w.view(1, k, 1, 1, 1)


class MetricAlignedV3Loss(nn.Module):
    """Channel-normalised MSE, heavy-rain weights, soft CSI, and a sharpness guard.

    channel_weights is length 6. Channels that lagged the Phase-0 audit use 1.15.
    Precipitation is channel 1 and is scored by the rain terms, not this vector.
    """

    def __init__(self, stats_std: torch.Tensor, schedule: str = "auto", channel_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.schedule = schedule
        self.register_buffer("std", stats_std.float().view(1, 1, 6, 1, 1))
        if channel_weights is None:
            channel_weights = torch.ones(6)
        self.register_buffer("channel_weights", channel_weights.float().view(6))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        std = self.std.to(dtype=pred.dtype)
        k = pred.shape[1]
        w = v3_lead_weights(k, self.schedule, pred.device, pred.dtype)
        cont = list(_CONT)
        cw = self.channel_weights.to(dtype=pred.dtype)
        err_c = (pred[:, :, cont] - target[:, :, cont]) / std[:, :, cont]
        weighted = err_c.pow(2) * cw.view(1, 1, -1, 1, 1)[:, :, cont]
        mse_c = (weighted * w).sum(dim=1).mean()

        tp_p = pred[:, :, 1]
        tp_t = target[:, :, 1].clamp(min=0.0)
        w_tp = 1.0 + 1.2 * (tp_t >= 10.0).to(pred.dtype) + 1.5 * (tp_t >= 25.0).to(pred.dtype)
        w_k = w[:, :, 0]
        mse_tp = (w_tp * ((tp_p - tp_t) / TP_STD_REF) ** 2 * w_k).sum(dim=1).mean()
        log_mse = F.mse_loss(torch.log1p(tp_p.clamp(min=0.0)), torch.log1p(tp_t))
        csi10 = soft_csi_loss(tp_p, tp_t, 10.0, 2.5)
        csi25 = soft_csi_loss(tp_p, tp_t, 25.0, 5.0)

        pn = pred / std
        tn = target / std
        gx_p = pn[..., :, 1:] - pn[..., :, :-1]
        gy_p = pn[..., 1:, :] - pn[..., :-1, :]
        gx_t = tn[..., :, 1:] - tn[..., :, :-1]
        gy_t = tn[..., 1:, :] - tn[..., :-1, :]
        loss_grad = (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()
        loss_std = (pn.std(dim=(-2, -1)) - tn.std(dim=(-2, -1))).abs().mean()

        total = mse_c + mse_tp + 0.25 * log_mse + 0.12 * csi10 + 0.12 * csi25 + 0.025 * loss_grad + 0.010 * loss_std
        return {
            "loss": total,
            "mse_c": mse_c.detach(),
            "mse_tp": mse_tp.detach(),
            "log": log_mse.detach(),
            "csi10": csi10.detach(),
            "csi25": csi25.detach(),
            "grad": loss_grad.detach(),
            "std": loss_std.detach(),
        }


class IndiaFiLMV2Loss(IndiaFiLMLoss):
    """V1 loss plus soft-CSI. IndiaFiLMLoss itself is unchanged."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        out = super().forward(pred, target)
        tp_p = pred[:, :, 1]
        tp_t = target[:, :, 1].clamp(min=0.0)
        csi = soft_csi_loss(tp_p, tp_t, 10.0, 2.5) + soft_csi_loss(tp_p, tp_t, 25.0, 5.0)
        out["loss"] = out["loss"] + 0.10 * csi
        out["csi"] = csi.detach()
        return out
