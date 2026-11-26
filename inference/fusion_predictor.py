"""V1 autoregressive rollout fused with DirectRegimeNet.

Day-1 weight is locked at 0 inside scale_separated_fuse. Leads past day 10
reuse the day-10 fusion weight. Checkpoints already contain climate and
static fields. This module does not open NetCDF or stats.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.direct_regime_net import DirectRegimeNet
from model.film_unet import IndiaFiLMUNet
from model.fusion import scale_separated_fuse

ROOT = Path(__file__).resolve().parents[1]
AR_WEIGHTS = ROOT / "weights" / "india_film_unet_seed42.pt"
DIRECT_WEIGHTS = ROOT / "weights" / "direct_regime_fold0.pt"
BETA_PATH = ROOT / "weights" / "fusion_beta_fold0.json"
MODEL_NAME = "V1+DirectRegimeNet"


class FusedModel:
    def __init__(self, ar: IndiaFiLMUNet, direct: DirectRegimeNet, beta: torch.Tensor) -> None:
        self.ar = ar
        self.direct = direct
        self.beta = beta


def _load(cls, path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_model() -> FusedModel:
    beta = torch.tensor(json.loads(BETA_PATH.read_text(encoding="utf-8"))["beta"], dtype=torch.float32)
    return FusedModel(_load(IndiaFiLMUNet, AR_WEIGHTS), _load(DirectRegimeNet, DIRECT_WEIGHTS), beta)


def _beta_for(beta: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= beta.shape[0]:
        return beta
    extra = beta[-1:].repeat(steps - beta.shape[0], 1)
    return torch.cat([beta, extra], dim=0)


@torch.inference_mode()
def simulate(
    model: FusedModel,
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
    steps = int(steps)
    ar = model.ar.rollout(x, sc, steps=steps, perturbation=pert)
    direct = model.direct.predict(x, sc, steps=steps, perturbation=pert)
    out = scale_separated_fuse(ar, direct, _beta_for(model.beta, steps))
    return out[0].detach().float().cpu().numpy()
