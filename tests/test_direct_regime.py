"""CPU checks for DirectRegimeNet. Does not load V1 weights."""

from __future__ import annotations

import torch

from model.direct_regime_net import DirectRegimeNet
from model.fusion import scale_separated_fuse
from model.grid import N_CH, N_LAT, N_LON


def _state(batch: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(batch, 3, N_CH, N_LAT, N_LON, generator=g)
    x[:, :, 0] += 295
    x[:, :, 1] = x[:, :, 1].abs()
    x[:, :, 4] += 100800
    x[:, :, 5] = x[:, :, 5].abs() + 20
    return x


def _doy(batch: int = 2) -> torch.Tensor:
    return torch.tensor([[0.5, 0.8660254]]).repeat(batch, 1)


def main() -> None:
    torch.manual_seed(0)
    model = DirectRegimeNet().eval()
    n = model.n_parameters()
    print("params", n)
    assert 900_000 <= n <= 1_500_000, n
    x = _state()
    doy = _doy()
    with torch.no_grad():
        y10 = model.predict(x, doy, steps=10)
        y14 = model.predict(x, doy, steps=14)
    assert y10.shape == (2, 10, N_CH, N_LAT, N_LON)
    assert y14.shape == (2, 14, N_CH, N_LAT, N_LON)
    assert torch.isfinite(y14).all()
    assert float(y14[:, :, 1].min()) >= 0.0
    assert float(y14[:, :, 0].min()) >= 233.15
    assert float(y14[:, :, 5].min()) >= 0.15
    zeros = torch.zeros(2, N_CH, N_LAT, N_LON)
    with torch.no_grad():
        a = model.predict(x, doy, steps=10, perturbation=None)
        b = model.predict(x, doy, steps=10, perturbation=zeros)
    diff = float((a - b).abs().max())
    print("null_diff", diff)
    assert diff == 0.0

    model.train()
    y = model.predict(_state(1), _doy(1), steps=2)
    y[:, :, 2].mean().backward()
    assert model.head.weight.grad is not None and float(model.head.weight.grad.abs().sum()) > 0
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.step()
    model.zero_grad(set_to_none=True)
    y2 = model.predict(_state(1), _doy(1), steps=2)
    y2[:, :, 2].mean().backward()
    attn_g = model.tokens[0].attn.in_proj_weight.grad
    assert attn_g is not None and float(attn_g.abs().sum()) > 0

    beta = torch.ones(10, 6)
    ar = _state(1).permute(0, 1, 2, 3, 4)[:, :1].repeat(1, 4, 1, 1, 1)
    direct = ar + 1.0
    fused = scale_separated_fuse(ar, direct, beta)
    assert float((fused[:, 0] - ar[:, 0]).abs().max()) < 1e-5
    print("direct regime tests passed")


if __name__ == "__main__":
    main()
