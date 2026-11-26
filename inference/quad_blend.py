"""Four saved checkpoints, fused on CPU. Does not open NetCDF or stats.json.

Autoregression is the mean of IndiaFiLM-UNet and IndiaFiLM-UNet-V3.
The direct field is direct_v1_weight * DirectRegimeNet plus
(1 - direct_v1_weight) * DirectRegimeNetV3. A weight of 0 or 1 skips the
unused direct forward. Fusion is scale_separated_fuse_v3. Day 1 stays the
autoregressive mean.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.direct_regime_net import DirectRegimeNet, DirectRegimeNetV3
from model.film_unet import IndiaFiLMUNet
from model.film_unet_v3 import IndiaFiLMUNetV3

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "weights" / "fusion_quad_blend.json"
MODEL_NAME = "V1+V3 QuadBlend"


def _load(cls, path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


class QuadBlend:
    def __init__(self, v1_ar, v3_ar, v1_direct, v3_direct, table: dict) -> None:
        self.v1_ar = v1_ar
        self.v3_ar = v3_ar
        self.v1_direct = v1_direct
        self.v3_direct = v3_direct
        self.w = float(table["direct_v1_weight"])
        self.beta = torch.tensor(table["beta_coarse"], dtype=torch.float32)
        n = int(self.beta.shape[0])
        self.alpha = torch.tensor(table.get("alpha_fine", [[0.0] * 6] * n), dtype=torch.float32)
        self.gamma = torch.tensor(table["gamma_sharp"], dtype=torch.float32)
        self.gain = torch.tensor(table.get("gain_rain", [0.0] * n), dtype=torch.float32)

    def eval(self):
        self.v1_ar.eval()
        self.v3_ar.eval()
        self.v1_direct.eval()
        self.v3_direct.eval()
        return self

    def rollout(self, init_states, doy_sincos, steps: int = 10, perturbation=None) -> torch.Tensor:
        from model.fusion_v3 import scale_separated_fuse_v3

        steps = int(steps)
        ar = 0.5 * (
            self.v1_ar.rollout(init_states, doy_sincos, steps=steps, perturbation=perturbation)
            + self.v3_ar.rollout(init_states, doy_sincos, steps=steps, perturbation=perturbation)
        )
        if self.w <= 0.0:
            direct = self.v3_direct.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation)
        elif self.w >= 1.0:
            direct = self.v1_direct.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation)
        else:
            direct = self.w * self.v1_direct.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation)
            direct = direct + (1.0 - self.w) * self.v3_direct.predict(
                init_states, doy_sincos, steps=steps, perturbation=perturbation
            )
        beta, gamma, alpha, gain = self.beta, self.gamma, self.alpha, self.gain
        if steps > beta.shape[0]:
            extra = steps - int(beta.shape[0])
            beta = torch.cat([beta, beta[-1:].repeat(extra, 1)], dim=0)
            gamma = torch.cat([gamma, gamma[-1:].repeat(extra, 1)], dim=0)
            alpha = torch.cat([alpha, alpha[-1:].repeat(extra, 1)], dim=0)
            gain = torch.cat([gain, gain[-1:].repeat(extra)], dim=0)
        return scale_separated_fuse_v3(ar, direct, beta, alpha, gain, gamma)


def load_model() -> QuadBlend:
    table = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    return QuadBlend(
        _load(IndiaFiLMUNet, ROOT / "weights" / "india_film_unet_seed42.pt"),
        _load(IndiaFiLMUNetV3, ROOT / "weights" / "ar_v3_fold0.pt"),
        _load(DirectRegimeNet, ROOT / "weights" / "direct_regime_fold0.pt"),
        _load(DirectRegimeNetV3, ROOT / "weights" / "direct_v3_fold0.pt"),
        table,
    )


@torch.inference_mode()
def simulate(
    model: QuadBlend,
    init_states: np.ndarray,
    doy_sincos,
    steps: int,
    perturbation: np.ndarray | None = None,
) -> np.ndarray:
    """init_states [3,6,32,36]. Returns [steps,6,32,36] in physical units."""
    x = torch.from_numpy(np.ascontiguousarray(init_states, dtype=np.float32)).view(1, 3, 6, 32, 36)
    sc = torch.tensor([float(doy_sincos[0]), float(doy_sincos[1])], dtype=torch.float32).view(1, 2)
    pert = None
    if perturbation is not None:
        pert = torch.from_numpy(np.ascontiguousarray(perturbation, dtype=np.float32)).view(1, 6, 32, 36)
    out = model.rollout(x, sc, steps=int(steps), perturbation=pert)
    return out[0].detach().float().cpu().numpy()
