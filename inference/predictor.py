"""Load the self-contained IndiaFiLM-UNet checkpoint and roll the atmosphere forward.

The checkpoint carries normalisation, land-sea mask, orography, harmonic
weights, and anomaly scales. This module does not open the NetCDF, does not
read stats.json, and does not write anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.film_unet import IndiaFiLMUNet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "weights" / "india_film_unet_seed42.pt"


def load_model(path: str | Path | None = None) -> IndiaFiLMUNet:
    ckpt_path = Path(path) if path else DEFAULT_WEIGHTS
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = IndiaFiLMUNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.inference_mode()
def simulate(
    model: IndiaFiLMUNet,
    init_states: np.ndarray,
    doy_sincos,
    steps: int,
    perturbation: np.ndarray | None = None,
) -> np.ndarray:
    """init_states [3,6,32,36], perturbation [6,32,36] or None. Returns [steps,6,32,36]."""
    x = torch.from_numpy(np.ascontiguousarray(init_states, dtype=np.float32)).view(1, 3, 6, 32, 36)
    sc = torch.tensor([float(doy_sincos[0]), float(doy_sincos[1])], dtype=torch.float32).view(1, 2)
    pert = None
    if perturbation is not None:
        pert = torch.from_numpy(np.ascontiguousarray(perturbation, dtype=np.float32)).view(1, 6, 32, 36)
    out = model.rollout(x, sc, steps=int(steps), perturbation=pert)
    return out[0].detach().float().cpu().numpy()


class V3Predictor:
    """Autoregressive V3 fused with DirectRegimeNetV3.

    Several folds are averaged in physical space before the fusion, so the
    rain-core gain runs once. Day 1 stays the autoregressive field because
    the fusion table locks both weights at 0.
    """

    def __init__(self, members: list[dict], table: dict) -> None:
        self.members = members
        self.beta = torch.tensor(table["beta_coarse"], dtype=torch.float32)
        self.alpha = torch.tensor(table["alpha_fine"], dtype=torch.float32)
        self.gain = torch.tensor(table["gain_rain"], dtype=torch.float32)

    def simulate(self, init_states: np.ndarray, doy_sincos, steps: int, perturbation: np.ndarray | None = None) -> np.ndarray:
        from model.fusion_v3 import scale_separated_fuse_v3

        x = torch.from_numpy(np.ascontiguousarray(init_states, dtype=np.float32)).view(1, 3, 6, 32, 36)
        sc = torch.tensor([float(doy_sincos[0]), float(doy_sincos[1])], dtype=torch.float32).view(1, 2)
        pert = None
        if perturbation is not None:
            pert = torch.from_numpy(np.ascontiguousarray(perturbation, dtype=np.float32)).view(1, 6, 32, 36)
        steps = int(steps)
        ars = []
        directs = []
        for member in self.members:
            ars.append(member["ar"].rollout(x, sc, steps=steps, perturbation=pert))
            if "direct" in member:
                directs.append(member["direct"].predict(x, sc, steps=steps, perturbation=pert))
        ar = torch.stack(ars, dim=0).mean(dim=0)
        direct = torch.stack(directs, dim=0).mean(dim=0)
        beta = self.beta
        alpha = self.alpha
        gain = self.gain
        if steps > beta.shape[0]:
            beta = torch.cat([beta, beta[-1:].repeat(steps - beta.shape[0], 1)], dim=0)
            alpha = torch.cat([alpha, alpha[-1:].repeat(steps - alpha.shape[0], 1)], dim=0)
            gain = torch.cat([gain, gain[-1:].repeat(steps - gain.shape[0])], dim=0)
        out = scale_separated_fuse_v3(ar, direct, beta, alpha, gain)
        return out[0].detach().float().cpu().numpy()


def _load_v3_member(ar_path: Path, direct_path: Path):
    from model.direct_regime_net import DirectRegimeNetV3
    from model.film_unet_v3 import IndiaFiLMUNetV3

    def _one(cls, path: Path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls()
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    return {"ar": _one(IndiaFiLMUNetV3, ar_path), "direct": _one(DirectRegimeNetV3, direct_path)}


def load_v3(
    folds: tuple[str, ...] = ("fold0",),
    table_path: Path | None = None,
    include_v1_ar: bool = False,
) -> V3Predictor:
    """Load the folds whose checkpoints are already on disk. Does not open NetCDF.

    include_v1_ar averages the served V1 autoregressive rollout with the V3
    autoregressive members before fusion. That member has no direct head.
    """
    members = []
    if include_v1_ar:
        v1 = load_model(ROOT / "weights" / "india_film_unet_seed42.pt")
        members.append({"ar": v1})
    for fold in folds:
        ar_path = ROOT / "weights" / f"ar_v3_{fold}.pt"
        direct_path = ROOT / "weights" / f"direct_v3_{fold}.pt"
        if not ar_path.exists() or not direct_path.exists():
            raise FileNotFoundError(f"missing V3 checkpoint for {fold}")
        members.append(_load_v3_member(ar_path, direct_path))
    table_file = table_path or (ROOT / "weights" / "fusion_v3_fold0.json")
    table = json.loads(table_file.read_text(encoding="utf-8"))
    return V3Predictor(members, table)
