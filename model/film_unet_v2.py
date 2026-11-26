"""IndiaFiLM-UNet V2. V1 (`film_unet.py`) is not modified.

Two additions on the 8×9 bottleneck:
- two pre-norm attention layers, multiplied by min(1, step/3) so day 1 is unchanged
- a Z_init memory of the three initial anomalies, with raw_z_gate[0] = -3
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .climatology import advance_sincos, eval_clim
from .direct_regime_net import TokenEncoder
from .film_unet import IndiaFiLMUNet
from .grid import ANOM_CLAMP, N_LAT, N_LON

MODEL_NAME = "IndiaFiLM-UNet-V2"


class IndiaFiLMUNetV2(IndiaFiLMUNet):
    def __init__(self) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, 8 * 9, 128))
        self.tokens = nn.ModuleList([TokenEncoder(), TokenEncoder()])
        self.z_enc = nn.Sequential(
            nn.Conv2d(18, 64, kernel_size=3, stride=2, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, padding_mode="replicate"),
        )
        # Day 1 stays nearly closed. Days 4-10 start open so the initial regime is visible.
        gate = torch.tensor([-3.0, -1.0, 0.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
        self.raw_z_gate = nn.Parameter(gate)
        self._z_hold: torch.Tensor | None = None
        self._step_hold = 0

    def _z_from_lags(
        self,
        x_tm2: torch.Tensor,
        x_tm1: torch.Tensor,
        x_t: torch.Tensor,
        sin_t: torch.Tensor,
        cos_t: torch.Tensor,
    ) -> torch.Tensor:
        sin_m1, cos_m1 = advance_sincos(sin_t, cos_t, -1.0)
        sin_m2, cos_m2 = advance_sincos(sin_t, cos_t, -2.0)
        clim2 = eval_clim(self.clim_weights, sin_m2, cos_m2)
        clim1 = eval_clim(self.clim_weights, sin_m1, cos_m1)
        clim0 = eval_clim(self.clim_weights, sin_t, cos_t)
        std = self.anom_std
        n2 = ((x_tm2 - clim2) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n1 = ((x_tm1 - clim1) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        n0 = ((x_t - clim0) / std).clamp(-ANOM_CLAMP, ANOM_CLAMP)
        z = self.z_enc(torch.cat([n2, n1, n0], dim=1))
        if z.shape[-2:] != (8, 9):
            z = F.interpolate(z, size=(8, 9), mode="bilinear", align_corners=False)
        return z

    def _body(self, inp: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        cond = self.cond_mlp(cond_vec)
        h1 = self._blocks(self.enc1, self.stem(inp), cond)
        h2 = self._blocks(self.enc2, self.down1(h1), cond)
        hb = self._blocks(self.bot, self.down2(h2), cond)
        step = int(self._step_hold)
        z = self._z_hold
        if z is not None:
            hb = hb + torch.sigmoid(self.raw_z_gate[min(step, 9)]) * z
        b, channels, height, width = hb.shape
        tokens = hb.flatten(2).transpose(1, 2)
        gate = min(1.0, float(step) / 3.0)
        if gate > 0.0:
            hidden = tokens + self.pos
            for layer in self.tokens:
                hidden = layer(hidden)
            tokens = tokens + gate * (hidden - tokens)
        hb = tokens.transpose(1, 2).reshape(b, channels, height, width)
        up = F.interpolate(hb, size=(16, 18), mode="bilinear", align_corners=False)
        d2 = self._blocks(self.dec2, self.up2_conv(torch.cat([up, h2], dim=1)), cond)
        up = F.interpolate(d2, size=(N_LAT, N_LON), mode="bilinear", align_corners=False)
        d1 = self._blocks(self.dec1, self.up1_conv(torch.cat([up, h1], dim=1)), cond)
        return self.head(F.gelu(self.head_norm(d1)))

    def rollout(
        self,
        init_states: torch.Tensor,
        doy_sincos: torch.Tensor,
        steps: int = 10,
        perturbation: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        self._z_hold = self._z_from_lags(x_tm2, x_tm1, x_t, sin_t, cos_t)
        try:
            outs = []
            for step in range(int(steps)):
                self._step_hold = step
                x_next, sin_t, cos_t = super()._step(x_tm2, x_tm1, x_t, sin_t, cos_t, step)
                outs.append(x_next)
                x_tm2, x_tm1, x_t = x_tm1, x_t, x_next
            return torch.stack(outs, dim=1)
        finally:
            self._z_hold = None
            self._step_hold = 0
