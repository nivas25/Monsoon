"""Null identity and day-1 lock for the fold ensemble. Uses random weights."""

from __future__ import annotations

import torch

from model.direct_regime_net import DirectRegimeNet
from model.ensemble import FoldEnsemble
from model.film_unet import IndiaFiLMUNet
from model.fusion import scale_separated_fuse
from model.grid import N_CH, N_LAT, N_LON


def _state() -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 3, N_CH, N_LAT, N_LON, generator=g) * 0.2
    x[:, :, 0] += 295
    x[:, :, 1] = x[:, :, 1].abs()
    x[:, :, 4] += 100800
    x[:, :, 5] = x[:, :, 5].abs() + 20
    return x


def main() -> None:
    torch.manual_seed(0)
    ars = [IndiaFiLMUNet().eval() for _ in range(2)]
    directs = [DirectRegimeNet().eval() for _ in range(2)]
    beta = torch.rand(10, 6)
    model = FoldEnsemble(ars, directs, beta).eval()
    x = _state()
    doy = torch.tensor([[0.5, 0.8660254]])
    zeros = torch.zeros(1, N_CH, N_LAT, N_LON)
    with torch.no_grad():
        a = model.rollout(x, doy, steps=4, perturbation=None)
        b = model.rollout(x, doy, steps=4, perturbation=zeros)
        ar_mean = torch.stack([m.rollout(x, doy, steps=4) for m in ars]).mean(0)
        di_mean = torch.stack([m.predict(x, doy, steps=4) for m in directs]).mean(0)
        fused = scale_separated_fuse(ar_mean, di_mean, beta)
    diff = float((a - b).abs().max())
    match = float((a - fused).abs().max())
    print("null_diff", diff, "match", match)
    assert diff == 0.0
    assert match < 1e-5
    print("ensemble tests passed")


if __name__ == "__main__":
    main()
