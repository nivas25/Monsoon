"""Direct 10-day regime network.

One forward pass reads the same 45-channel tensor as IndiaFiLM-UNet and emits
leads 1..10. Leads beyond 10 reuse the day-10 anomaly, damped toward that
day's climate. V1 files are not modified.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .climatology import advance_sincos, basis_from_sincos, eval_clim
from .grid import (
    ANOM_CLAMP,
    CONTINUOUS,
    LAT0,
    LOG_TP_MAX,
    M_PER_DEG,
    MSL_MAX,
    MSL_MIN,
    N_CH,
    N_LAT,
    N_LON,
    T2M_MAX,
    T2M_MIN,
    TCWV_MAX,
    TCWV_MIN,
    TP_MAX,
    WIND_MAX,
)
from .physics_features import monsoon_features

MODEL_NAME = "DirectRegimeNet"
_DAMP = 0.85


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, padding_mode="replicate")
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.scale = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + self.scale.view(1, -1, 1, 1) * h


class TokenEncoder(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return x + self.mlp(self.norm2(x))


class DirectRegimeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(45, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.enc1 = nn.ModuleList([ConvNeXtBlock(64), ConvNeXtBlock(64)])
        self.down1 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc2 = nn.ModuleList([ConvNeXtBlock(96), ConvNeXtBlock(96)])
        self.down2 = nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.bot = nn.ModuleList([ConvNeXtBlock(128), ConvNeXtBlock(128)])
        self.pos = nn.Parameter(torch.zeros(1, 8 * 9, 128))
        self.tokens = nn.ModuleList([TokenEncoder(), TokenEncoder()])
        self.up2_conv = nn.Conv2d(128 + 96, 96, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec2 = nn.ModuleList([ConvNeXtBlock(96), ConvNeXtBlock(96)])
        self.up1_conv = nn.Conv2d(96 + 64, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec1 = nn.ModuleList([ConvNeXtBlock(64), ConvNeXtBlock(64)])
        self.head_norm = nn.GroupNorm(8, 64)
        self.head = nn.Conv2d(64, 10 * N_CH, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.register_buffer("stats_mean", torch.zeros(1, N_CH, 1, 1))
        self.register_buffer("stats_std", torch.ones(1, N_CH, 1, 1))
        self.register_buffer("anom_std", torch.ones(1, N_CH, N_LAT, N_LON))
        self.register_buffer("log_tp_anom_std", torch.ones(1, 1, N_LAT, N_LON))
        self.register_buffer("clim_weights", torch.zeros(13, N_CH, N_LAT, N_LON))
        self.register_buffer("clim_log_tp_weights", torch.zeros(13, 1, N_LAT, N_LON))
        self.register_buffer("lsm", torch.zeros(1, 1, N_LAT, N_LON))
        self.register_buffer("oro_norm", torch.zeros(1, 1, N_LAT, N_LON))
        lat = torch.linspace(-1.0, 1.0, N_LAT).view(1, 1, N_LAT, 1).expand(1, 1, N_LAT, N_LON).clone()
        lon = torch.linspace(-1.0, 1.0, N_LON).view(1, 1, 1, N_LON).expand(1, 1, N_LAT, N_LON).clone()
        self.register_buffer("lat_norm", lat)
        self.register_buffer("lon_norm", lon)
        lat_deg = (torch.arange(N_LAT) + LAT0) * (math.pi / 180.0)
        dx = (M_PER_DEG * torch.cos(lat_deg)).view(1, N_LAT, 1).clamp(min=1.0)
        dy = torch.full((1, 1, 1), M_PER_DEG)
        self.register_buffer("dx_m", dx)
        self.register_buffer("dy_m", dy)

    def install_anchors(
        self,
        stats_mean: torch.Tensor,
        stats_std: torch.Tensor,
        anom_std: torch.Tensor,
        log_tp_anom_std: torch.Tensor,
        clim_weights: torch.Tensor,
        clim_log_tp_weights: torch.Tensor,
        static: torch.Tensor,
    ) -> None:
        self.stats_mean.copy_(stats_mean.detach().float().view(1, N_CH, 1, 1))
        self.stats_std.copy_(stats_std.detach().float().view(1, N_CH, 1, 1).clamp(min=1e-3))
        self.anom_std.copy_(anom_std.detach().float().view(1, N_CH, N_LAT, N_LON).clamp(min=1e-3))
        self.log_tp_anom_std.copy_(log_tp_anom_std.detach().float().view(1, 1, N_LAT, N_LON).clamp(min=1e-3))
        self.clim_weights.copy_(clim_weights.detach().float())
        self.clim_log_tp_weights.copy_(clim_log_tp_weights.detach().float())
        self.lsm.copy_(static[0].detach().float().view(1, 1, N_LAT, N_LON))
        self.oro_norm.copy_((static[1].detach().float() / 2000.0).view(1, 1, N_LAT, N_LON))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _clamp_inputs(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, 1:2] = x[:, 1:2].clamp(min=0.0)
        x[:, 5:6] = x[:, 5:6].clamp(min=TCWV_MIN)
        return x

    def _clamp_t2m(self, t2m: torch.Tensor) -> torch.Tensor:
        lo = torch.nextafter(
            torch.tensor(T2M_MIN, device=t2m.device, dtype=t2m.dtype),
            torch.tensor(T2M_MAX, device=t2m.device, dtype=t2m.dtype),
        )
        return t2m.clamp(lo, T2M_MAX)

    def _guard(self, x: torch.Tensor, clim: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [
                self._clamp_t2m(x[:, 0:1]),
                x[:, 1:2].clamp(0.0, TP_MAX),
                x[:, 2:3].clamp(-WIND_MAX, WIND_MAX),
                x[:, 3:4].clamp(-WIND_MAX, WIND_MAX),
                x[:, 4:5].clamp(MSL_MIN, MSL_MAX),
                x[:, 5:6].clamp(TCWV_MIN, TCWV_MAX),
            ],
            dim=1,
        )
        return torch.where(torch.isfinite(x), x, clim)

    def _blocks(self, blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            x = block(x)
        return x

    def _inputs(self, x_tm2, x_tm1, x_t, sin_t, cos_t) -> torch.Tensor:
        sin_m1, cos_m1 = advance_sincos(sin_t, cos_t, -1.0)
        sin_m2, cos_m2 = advance_sincos(sin_t, cos_t, -2.0)
        clim2 = eval_clim(self.clim_weights, sin_m2, cos_m2)
        clim1 = eval_clim(self.clim_weights, sin_m1, cos_m1)
        clim0 = eval_clim(self.clim_weights, sin_t, cos_t)
        a2, a1, a0 = x_tm2 - clim2, x_tm1 - clim1, x_t - clim0
        std = self.anom_std
        n2 = (a2 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n1 = (a1 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n0 = (a0 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        d10 = ((a0 - a1) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        d21 = ((a1 - a2) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        log_hist = torch.cat(
            [
                torch.log1p(x_tm2[:, 1:2].clamp(min=0.0)),
                torch.log1p(x_tm1[:, 1:2].clamp(min=0.0)),
                torch.log1p(x_t[:, 1:2].clamp(min=0.0)),
            ],
            dim=1,
        ) / 3.5
        flux = monsoon_features(x_t, a0, self.oro_norm, self.dx_m, self.dy_m, include_v3_features=False)
        b = x_t.shape[0]
        basis = basis_from_sincos(sin_t, cos_t)
        sea = torch.stack([basis[:, 1], basis[:, 2], basis[:, 3], basis[:, 4]], dim=1)
        sea = sea.view(b, 4, 1, 1).expand(b, 4, N_LAT, N_LON)
        static = torch.cat(
            [
                self.lsm.expand(b, -1, -1, -1),
                self.oro_norm.expand(b, -1, -1, -1),
                self.lat_norm.expand(b, -1, -1, -1),
                self.lon_norm.expand(b, -1, -1, -1),
            ],
            dim=1,
        )
        return torch.cat([n2, n1, n0, d10, d21, log_hist, flux, static, sea], dim=1)

    def _delta(self, inp: torch.Tensor) -> torch.Tensor:
        h1 = self._blocks(self.enc1, self.stem(inp))
        h2 = self._blocks(self.enc2, self.down1(h1))
        hb = self._blocks(self.bot, self.down2(h2))
        b = hb.shape[0]
        tokens = hb.flatten(2).transpose(1, 2) + self.pos
        for layer in self.tokens:
            tokens = layer(tokens)
        hb = tokens.transpose(1, 2).reshape(b, 128, 8, 9)
        up = F.interpolate(hb, size=(16, 18), mode="bilinear", align_corners=False)
        d2 = self._blocks(self.dec2, self.up2_conv(torch.cat([up, h2], dim=1)))
        up = F.interpolate(d2, size=(N_LAT, N_LON), mode="bilinear", align_corners=False)
        d1 = self._blocks(self.dec1, self.up1_conv(torch.cat([up, h1], dim=1)))
        raw = self.head(F.gelu(self.head_norm(d1)))
        return raw.view(b, 10, N_CH, N_LAT, N_LON)

    def _frame(self, delta: torch.Tensor, sin_k: torch.Tensor, cos_k: torch.Tensor, damp: float) -> torch.Tensor:
        clim = eval_clim(self.clim_weights, sin_k, cos_k)
        log_c = eval_clim(self.clim_log_tp_weights, sin_k, cos_k)
        out = clim.clone()
        cont = list(CONTINUOUS)
        out[:, cont] = clim[:, cont] + damp * delta[:, cont] * self.anom_std[:, cont]
        log_next = log_c + damp * delta[:, 1:2] * self.log_tp_anom_std
        out[:, 1:2] = torch.expm1(log_next.clamp(0.0, LOG_TP_MAX))
        phys = clim.clone()
        phys[:, 1:2] = torch.expm1(log_c.clamp(0.0, LOG_TP_MAX))
        return self._guard(out, phys)

    def predict(
        self,
        init_states: torch.Tensor,
        doy_sincos: torch.Tensor,
        steps: int = 10,
        perturbation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """init_states [B,3,6,32,36]. Returns [B, steps, 6, 32, 36]."""
        x = init_states
        if perturbation is not None:
            x = x + perturbation.unsqueeze(1)
        x0 = self._clamp_inputs(x[:, 0])
        x1 = self._clamp_inputs(x[:, 1])
        x2 = self._clamp_inputs(x[:, 2])
        sin0 = doy_sincos[:, 0]
        cos0 = doy_sincos[:, 1]
        delta = self._delta(self._inputs(x0, x1, x2, sin0, cos0))
        outs = []
        for step in range(int(steps)):
            lead = min(step, 9)
            extra = max(0, step - 9)
            damp = _DAMP ** extra
            sin_k, cos_k = advance_sincos(sin0, cos0, float(step + 1))
            outs.append(self._frame(delta[:, lead], sin_k, cos_k, damp))
        return torch.stack(outs, dim=1)

    def forward(self, init_states, doy_sincos, steps: int = 10, perturbation=None):
        return self.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation)


class _TokensV3(nn.Module):
    """Pre-norm transformer. Dropout is 0.05. Output projections start at 0."""

    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attended, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attended)
        return x + self.drop(self.mlp(self.norm2(x)))


class DirectRegimeNetV3(nn.Module):
    """One forward pass, ten lead days, 49 input channels, anomaly retention."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(49, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.enc1 = nn.ModuleList([ConvNeXtBlock(64), ConvNeXtBlock(64)])
        self.down1 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc2 = nn.ModuleList([ConvNeXtBlock(96), ConvNeXtBlock(96)])
        self.down2 = nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.bot = nn.ModuleList([ConvNeXtBlock(128)])
        self.pos = nn.Parameter(torch.zeros(1, 8 * 9, 128))
        self.tokens = nn.ModuleList([_TokensV3(), _TokensV3()])
        self.up2_conv = nn.Conv2d(128 + 96, 96, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec2 = nn.ModuleList([ConvNeXtBlock(96), ConvNeXtBlock(96)])
        self.up1_conv = nn.Conv2d(96 + 64, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec1 = nn.ModuleList([ConvNeXtBlock(64), ConvNeXtBlock(64)])
        self.head = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 10 * N_CH, kernel_size=3, padding=1, padding_mode="replicate"),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        leads = torch.arange(10, dtype=torch.float32)
        frac = leads / 9.0
        coarse = 1.4 + (0.0 - 1.4) * frac
        coarse_tp = 0.0 + (-1.5 - 0.0) * frac
        fine = 0.8 + (-1.2 - 0.8) * frac
        raw_c = coarse.view(10, 1, 1, 1).expand(10, N_CH, 1, 1).clone()
        raw_c[:, 1] = coarse_tp.view(10, 1, 1)
        raw_f = fine.view(10, 1, 1, 1).expand(10, N_CH, 1, 1).clone()
        self.raw_gamma_coarse = nn.Parameter(raw_c)
        self.raw_gamma_fine = nn.Parameter(raw_f)

        self.register_buffer("stats_mean", torch.zeros(1, N_CH, 1, 1))
        self.register_buffer("stats_std", torch.ones(1, N_CH, 1, 1))
        self.register_buffer("anom_std", torch.ones(1, N_CH, N_LAT, N_LON))
        self.register_buffer("log_tp_anom_std", torch.ones(1, 1, N_LAT, N_LON))
        self.register_buffer("clim_weights", torch.zeros(13, N_CH, N_LAT, N_LON))
        self.register_buffer("clim_log_tp_weights", torch.zeros(13, 1, N_LAT, N_LON))
        self.register_buffer("lsm", torch.zeros(1, 1, N_LAT, N_LON))
        self.register_buffer("oro_norm", torch.zeros(1, 1, N_LAT, N_LON))
        lat = torch.linspace(-1.0, 1.0, N_LAT).view(1, 1, N_LAT, 1).expand(1, 1, N_LAT, N_LON).clone()
        lon = torch.linspace(-1.0, 1.0, N_LON).view(1, 1, 1, N_LON).expand(1, 1, N_LAT, N_LON).clone()
        self.register_buffer("lat_norm", lat)
        self.register_buffer("lon_norm", lon)
        lat_deg = (torch.arange(N_LAT) + LAT0) * (math.pi / 180.0)
        dx = (M_PER_DEG * torch.cos(lat_deg)).view(1, N_LAT, 1).clamp(min=1.0)
        dy = torch.full((1, 1, 1), M_PER_DEG)
        self.register_buffer("dx_m", dx)
        self.register_buffer("dy_m", dy)

    def install_anchors(self, stats_mean, stats_std, anom_std, log_tp_anom_std, clim_weights, clim_log_tp_weights, static) -> None:
        self.stats_mean.copy_(stats_mean.detach().float().view(1, N_CH, 1, 1))
        self.stats_std.copy_(stats_std.detach().float().view(1, N_CH, 1, 1).clamp(min=1e-3))
        self.anom_std.copy_(anom_std.detach().float().view(1, N_CH, N_LAT, N_LON).clamp(min=1e-3))
        self.log_tp_anom_std.copy_(log_tp_anom_std.detach().float().view(1, 1, N_LAT, N_LON).clamp(min=1e-3))
        self.clim_weights.copy_(clim_weights.detach().float())
        self.clim_log_tp_weights.copy_(clim_log_tp_weights.detach().float())
        self.lsm.copy_(static[0].detach().float().view(1, 1, N_LAT, N_LON))
        self.oro_norm.copy_((static[1].detach().float() / 2000.0).view(1, 1, N_LAT, N_LON))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _clamp_inputs(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, 1:2] = x[:, 1:2].clamp(min=0.0)
        x[:, 5:6] = x[:, 5:6].clamp(min=TCWV_MIN)
        return x

    def _clamp_t2m(self, t2m: torch.Tensor) -> torch.Tensor:
        lo = torch.nextafter(
            torch.tensor(T2M_MIN, device=t2m.device, dtype=t2m.dtype),
            torch.tensor(T2M_MAX, device=t2m.device, dtype=t2m.dtype),
        )
        return t2m.clamp(lo, T2M_MAX)

    def _guard(self, x: torch.Tensor, clim: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [
                self._clamp_t2m(x[:, 0:1]),
                x[:, 1:2].clamp(0.0, TP_MAX),
                x[:, 2:3].clamp(-WIND_MAX, WIND_MAX),
                x[:, 3:4].clamp(-WIND_MAX, WIND_MAX),
                x[:, 4:5].clamp(MSL_MIN, MSL_MAX),
                x[:, 5:6].clamp(TCWV_MIN, TCWV_MAX),
            ],
            dim=1,
        )
        return torch.where(torch.isfinite(x), x, clim)

    def _split(self, field: torch.Tensor):
        coarse = F.interpolate(
            F.avg_pool2d(field, kernel_size=4, stride=4),
            size=(N_LAT, N_LON),
            mode="bilinear",
            align_corners=False,
        )
        return coarse, field - coarse

    def _blocks(self, blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            x = block(x)
        return x

    def _inputs(self, x_tm2, x_tm1, x_t, sin_t, cos_t):
        sin_m1, cos_m1 = advance_sincos(sin_t, cos_t, -1.0)
        sin_m2, cos_m2 = advance_sincos(sin_t, cos_t, -2.0)
        clim2 = eval_clim(self.clim_weights, sin_m2, cos_m2)
        clim1 = eval_clim(self.clim_weights, sin_m1, cos_m1)
        clim0 = eval_clim(self.clim_weights, sin_t, cos_t)
        a2, a1, a0 = x_tm2 - clim2, x_tm1 - clim1, x_t - clim0
        std = self.anom_std
        n2 = (a2 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n1 = (a1 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n0 = (a0 / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        d10 = ((a0 - a1) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        d21 = ((a1 - a2) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        log_hist = torch.cat(
            [
                torch.log1p(x_tm2[:, 1:2].clamp(min=0.0)),
                torch.log1p(x_tm1[:, 1:2].clamp(min=0.0)),
                torch.log1p(x_t[:, 1:2].clamp(min=0.0)),
            ],
            dim=1,
        ) / 3.5
        flux = monsoon_features(x_t, a0, self.oro_norm, self.dx_m, self.dy_m, include_v3_features=True)
        b = x_t.shape[0]
        basis = basis_from_sincos(sin_t, cos_t)
        sea = torch.stack([basis[:, 1], basis[:, 2], basis[:, 3], basis[:, 4]], dim=1)
        sea = sea.view(b, 4, 1, 1).expand(b, 4, N_LAT, N_LON)
        static = torch.cat(
            [
                self.lsm.expand(b, -1, -1, -1),
                self.oro_norm.expand(b, -1, -1, -1),
                self.lat_norm.expand(b, -1, -1, -1),
                self.lon_norm.expand(b, -1, -1, -1),
            ],
            dim=1,
        )
        log0 = eval_clim(self.clim_log_tp_weights, sin_t, cos_t)
        log_anom = torch.log1p(x_t[:, 1:2].clamp(min=0.0)) - log0
        inp = torch.cat([n2, n1, n0, d10, d21, log_hist, flux, static, sea], dim=1)
        return inp, a0, log_anom

    def _delta(self, inp: torch.Tensor) -> torch.Tensor:
        h1 = self._blocks(self.enc1, self.stem(inp))
        h2 = self._blocks(self.enc2, self.down1(h1))
        hb = self._blocks(self.bot, self.down2(h2))
        b = hb.shape[0]
        tokens = hb.flatten(2).transpose(1, 2) + self.pos
        for layer in self.tokens:
            tokens = layer(tokens)
        hb = tokens.transpose(1, 2).reshape(b, 128, 8, 9)
        up = F.interpolate(hb, size=(16, 18), mode="bilinear", align_corners=False)
        d2 = self._blocks(self.dec2, self.up2_conv(torch.cat([up, h2], dim=1)))
        up = F.interpolate(d2, size=(N_LAT, N_LON), mode="bilinear", align_corners=False)
        d1 = self._blocks(self.dec1, self.up1_conv(torch.cat([up, h1], dim=1)))
        raw = self.head(d1)
        return raw.view(b, 10, N_CH, N_LAT, N_LON)

    def _frame(self, delta, sin_k, cos_k, a0, log_anom, lead: int, damp: float) -> torch.Tensor:
        clim = eval_clim(self.clim_weights, sin_k, cos_k)
        log_c = eval_clim(self.clim_log_tp_weights, sin_k, cos_k)
        gc = torch.sigmoid(self.raw_gamma_coarse[lead])
        gf = torch.sigmoid(self.raw_gamma_fine[lead])
        coarse, fine = self._split(a0)
        out = clim.clone()
        cont = list(CONTINUOUS)
        retained = gc[cont] * coarse[:, cont] + gf[cont] * fine[:, cont] + delta[:, cont] * self.anom_std[:, cont]
        out[:, cont] = clim[:, cont] + damp * retained
        log_coarse, log_fine = self._split(log_anom)
        log_next = log_c + damp * (
            gc[1] * log_coarse + gf[1] * log_fine + delta[:, 1:2] * self.log_tp_anom_std
        )
        out[:, 1:2] = torch.expm1(log_next.clamp(0.0, LOG_TP_MAX))
        phys = clim.clone()
        phys[:, 1:2] = torch.expm1(log_c.clamp(0.0, LOG_TP_MAX))
        phys[:, 0:1] = self._clamp_t2m(phys[:, 0:1])
        phys[:, 5:6] = phys[:, 5:6].clamp(TCWV_MIN, TCWV_MAX)
        return self._guard(out, phys)

    def predict(self, init_states, doy_sincos, steps: int = 10, perturbation=None) -> torch.Tensor:
        """init_states [B,3,6,32,36]. Returns [B, steps, 6, 32, 36]."""
        x = init_states
        if perturbation is not None:
            x = x + perturbation.unsqueeze(1)
        x0 = self._clamp_inputs(x[:, 0])
        x1 = self._clamp_inputs(x[:, 1])
        x2 = self._clamp_inputs(x[:, 2])
        sin0 = doy_sincos[:, 0]
        cos0 = doy_sincos[:, 1]
        inp, a0, log_anom = self._inputs(x0, x1, x2, sin0, cos0)
        delta = self._delta(inp)
        outs = []
        for step in range(int(steps)):
            lead = min(step, 9)
            damp = _DAMP ** max(0, step - 9)
            sin_k, cos_k = advance_sincos(sin0, cos0, float(step + 1))
            outs.append(self._frame(delta[:, lead], sin_k, cos_k, a0, log_anom, lead, damp))
        return torch.stack(outs, dim=1)

    def forward(self, init_states, doy_sincos, steps: int = 10, perturbation=None):
        return self.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation)
