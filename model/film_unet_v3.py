"""IndiaFiLM-UNet V3. Lead-gated bottleneck attention on the V1 stepper.

Day-1 step_idx == 0 does not add Z_init or attention, so that step is the
local ConvNeXt U-Net. The state update matches IndiaFiLM-UNet.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .climatology import advance_sincos, basis_from_sincos, eval_clim
from .film_unet import FiLMConvNeXtBlock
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
    TCWV_MAX,
    TCWV_MIN,
    TP_MAX,
    WIND_MAX,
)
from .physics_features import monsoon_features

MODEL_NAME = "IndiaFiLM-UNet-V3"


class _PreNormTokens(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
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


class IndiaFiLMUNetV3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cond_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.stem = nn.Conv2d(49, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.enc1 = nn.ModuleList([FiLMConvNeXtBlock(64), FiLMConvNeXtBlock(64)])
        self.down1 = nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc2 = nn.ModuleList([FiLMConvNeXtBlock(96), FiLMConvNeXtBlock(96)])
        self.down2 = nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.bot = nn.ModuleList([FiLMConvNeXtBlock(128), FiLMConvNeXtBlock(128)])
        self.z_enc1 = nn.Conv2d(18, 64, kernel_size=3, stride=2, padding=1)
        self.z_norm1 = nn.GroupNorm(8, 64)
        self.z_enc2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.z_norm2 = nn.GroupNorm(8, 128)
        nn.init.zeros_(self.z_enc2.weight)
        nn.init.zeros_(self.z_enc2.bias)
        self.raw_z_gate = nn.Parameter(torch.full((10,), -4.0))
        self.attn = nn.ModuleList([_PreNormTokens(), _PreNormTokens()])
        self.up2_conv = nn.Conv2d(128 + 96, 96, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec2 = nn.ModuleList([FiLMConvNeXtBlock(96), FiLMConvNeXtBlock(96)])
        self.up1_conv = nn.Conv2d(96 + 64, 64, kernel_size=3, padding=1, padding_mode="replicate")
        self.dec1 = nn.ModuleList([FiLMConvNeXtBlock(64), FiLMConvNeXtBlock(64)])
        self.head_norm = nn.GroupNorm(8, 64)
        self.head = nn.Conv2d(64, N_CH, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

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
        lat = torch.linspace(-1.0, 1.0, N_LAT).view(1, 1, N_LAT, 1).expand(1, 1, N_LAT, N_LON)
        lon = torch.linspace(-1.0, 1.0, N_LON).view(1, 1, 1, N_LON).expand(1, 1, N_LAT, N_LON)
        self.register_buffer("lat_norm", lat.clone())
        self.register_buffer("lon_norm", lon.clone())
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

    def _blocks(self, blocks: nn.ModuleList, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            x = block(x, cond)
        return x

    def _encode_memory(self, n2: torch.Tensor, n1: torch.Tensor, n0: torch.Tensor) -> torch.Tensor:
        z = torch.cat([n2, n1, n0], dim=1)
        z = F.gelu(self.z_norm1(self.z_enc1(z)))
        return F.gelu(self.z_norm2(self.z_enc2(z)))

    def _attend(self, hb: torch.Tensor) -> torch.Tensor:
        b = hb.shape[0]
        tokens = hb.flatten(2).transpose(1, 2)
        for layer in self.attn:
            tokens = layer(tokens)
        return tokens.transpose(1, 2).reshape(b, 128, 8, 9)

    def _body(self, inp: torch.Tensor, cond_vec: torch.Tensor, step_idx: int, z_init: torch.Tensor) -> torch.Tensor:
        cond = self.cond_mlp(cond_vec)
        h1 = self._blocks(self.enc1, self.stem(inp), cond)
        h2 = self._blocks(self.enc2, self.down1(h1), cond)
        hb = self._blocks(self.bot, self.down2(h2), cond)
        # Both gates are exactly 0 on day 1. Skip the add so a 0 * non-finite
        # attention output cannot become NaN.
        if step_idx > 0:
            z_gate = torch.sigmoid(self.raw_z_gate[min(int(step_idx), 9)])
            hb = hb + z_gate * z_init
            attn_gate = min(1.0, float(step_idx) / 3.0)
            hb_attn = self._attend(hb)
            hb = hb + attn_gate * (hb_attn - hb)
        up = F.interpolate(hb, size=(16, 18), mode="bilinear", align_corners=False)
        d2 = self._blocks(self.dec2, self.up2_conv(torch.cat([up, h2], dim=1)), cond)
        up = F.interpolate(d2, size=(N_LAT, N_LON), mode="bilinear", align_corners=False)
        d1 = self._blocks(self.dec1, self.up1_conv(torch.cat([up, h1], dim=1)), cond)
        return self.head(F.gelu(self.head_norm(d1)))

    def _split(self, field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coarse = F.interpolate(
            F.avg_pool2d(field, kernel_size=4, stride=4),
            size=(N_LAT, N_LON),
            mode="bilinear",
            align_corners=False,
        )
        return coarse, field - coarse

    def _clamp_inputs(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, 1:2] = x[:, 1:2].clamp(min=0.0)
        x[:, 5:6] = x[:, 5:6].clamp(min=TCWV_MIN)
        return x

    def _clamp_t2m(self, t2m: torch.Tensor) -> torch.Tensor:
        lo = torch.nextafter(
            torch.tensor(233.15, device=t2m.device, dtype=t2m.dtype),
            torch.tensor(333.15, device=t2m.device, dtype=t2m.dtype),
        )
        return t2m.clamp(lo, T2M_MAX)

    def _physical_clim(self, sin_t: torch.Tensor, cos_t: torch.Tensor) -> torch.Tensor:
        clim = eval_clim(self.clim_weights, sin_t, cos_t)
        log_c = eval_clim(self.clim_log_tp_weights, sin_t, cos_t)
        clim = clim.clone()
        clim[:, 1:2] = torch.expm1(log_c.clamp(0.0, LOG_TP_MAX))
        clim[:, 0:1] = self._clamp_t2m(clim[:, 0:1])
        clim[:, 2:4] = clim[:, 2:4].clamp(-WIND_MAX, WIND_MAX)
        clim[:, 4:5] = clim[:, 4:5].clamp(MSL_MIN, MSL_MAX)
        clim[:, 5:6] = clim[:, 5:6].clamp(TCWV_MIN, TCWV_MAX)
        clim[:, 1:2] = clim[:, 1:2].clamp(0.0, TP_MAX)
        return clim

    def _guard(self, x: torch.Tensor, clim_next: torch.Tensor) -> torch.Tensor:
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
        return torch.where(torch.isfinite(x), x, clim_next)

    def _norm_lags(self, x_tm2, x_tm1, x_t, sin_t, cos_t):
        sin_m1, cos_m1 = advance_sincos(sin_t, cos_t, -1.0)
        sin_m2, cos_m2 = advance_sincos(sin_t, cos_t, -2.0)
        clim2 = eval_clim(self.clim_weights, sin_m2, cos_m2)
        clim1 = eval_clim(self.clim_weights, sin_m1, cos_m1)
        clim0 = eval_clim(self.clim_weights, sin_t, cos_t)
        std = self.anom_std
        n2 = ((x_tm2 - clim2) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n1 = ((x_tm1 - clim1) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n0 = ((x_t - clim0) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        return n2, n1, n0

    def _step(self, x_tm2, x_tm1, x_t, sin_t, cos_t, step_idx: int, z_init: torch.Tensor):
        sin_m1, cos_m1 = advance_sincos(sin_t, cos_t, -1.0)
        sin_m2, cos_m2 = advance_sincos(sin_t, cos_t, -2.0)
        sin_n, cos_n = advance_sincos(sin_t, cos_t, 1.0)
        clim2 = eval_clim(self.clim_weights, sin_m2, cos_m2)
        clim1 = eval_clim(self.clim_weights, sin_m1, cos_m1)
        clim0 = eval_clim(self.clim_weights, sin_t, cos_t)
        clim_n = eval_clim(self.clim_weights, sin_n, cos_n)
        log0 = eval_clim(self.clim_log_tp_weights, sin_t, cos_t)
        log_n = eval_clim(self.clim_log_tp_weights, sin_n, cos_n)

        a2 = x_tm2 - clim2
        a1 = x_tm1 - clim1
        a0 = x_t - clim0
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
        s1, c1, s2, c2 = basis[:, 1], basis[:, 2], basis[:, 3], basis[:, 4]
        sea = torch.stack([s1, c1, s2, c2], dim=1).view(b, 4, 1, 1).expand(b, 4, N_LAT, N_LON)
        static = torch.cat(
            [
                self.lsm.expand(b, -1, -1, -1),
                self.oro_norm.expand(b, -1, -1, -1),
                self.lat_norm.expand(b, -1, -1, -1),
                self.lon_norm.expand(b, -1, -1, -1),
            ],
            dim=1,
        )
        inp = torch.cat([n2, n1, n0, d10, d21, log_hist, flux, static, sea], dim=1)
        k = min(int(step_idx), 9)
        cond = torch.stack(
            [
                torch.full((b,), float(k + 1) / 10.0, device=x_t.device, dtype=x_t.dtype),
                s1,
                c1,
                s2,
                c2,
            ],
            dim=1,
        )
        delta = self._body(inp, cond, step_idx, z_init)
        gc = torch.sigmoid(self.raw_gamma_coarse[k])
        gf = torch.sigmoid(self.raw_gamma_fine[k])
        coarse, fine = self._split(a0)
        x_next = clim_n.clone()
        cont = list(CONTINUOUS)
        x_next[:, cont] = (
            clim_n[:, cont] + gc[cont] * coarse[:, cont] + gf[cont] * fine[:, cont] + delta[:, cont] * std[:, cont]
        )
        log_anom = torch.log1p(x_t[:, 1:2].clamp(min=0.0)) - log0
        log_c, log_f = self._split(log_anom)
        log_next = log_n + gc[1] * log_c + gf[1] * log_f + delta[:, 1:2] * self.log_tp_anom_std
        x_next[:, 1:2] = torch.expm1(log_next.clamp(0.0, LOG_TP_MAX))
        return self._guard(x_next, self._physical_clim(sin_n, cos_n)), sin_n, cos_n

    def rollout(self, init_states, doy_sincos, steps: int = 10, perturbation=None) -> torch.Tensor:
        """init_states [B,3,6,32,36]. Returns [B, steps, 6, 32, 36]."""
        x_tm2 = init_states[:, 0]
        x_tm1 = init_states[:, 1]
        x_t = init_states[:, 2]
        if perturbation is not None:
            x_tm2 = x_tm2 + perturbation
            x_tm1 = x_tm1 + perturbation
            x_t = x_t + perturbation
        x_tm2 = self._clamp_inputs(x_tm2)
        x_tm1 = self._clamp_inputs(x_tm1)
        x_t = self._clamp_inputs(x_t)
        sin_t = doy_sincos[:, 0]
        cos_t = doy_sincos[:, 1]
        n2, n1, n0 = self._norm_lags(x_tm2, x_tm1, x_t, sin_t, cos_t)
        z_init = self._encode_memory(n2, n1, n0)
        outs = []
        for step in range(int(steps)):
            x_next, sin_t, cos_t = self._step(x_tm2, x_tm1, x_t, sin_t, cos_t, step, z_init)
            outs.append(x_next)
            x_tm2, x_tm1, x_t = x_tm1, x_t, x_next
        return torch.stack(outs, dim=1)

    def forward(self, init_states, doy_sincos, steps: int = 10, perturbation=None) -> torch.Tensor:
        return self.rollout(init_states, doy_sincos, steps=steps, perturbation=perturbation)
