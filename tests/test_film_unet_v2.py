"""CPU checks for IndiaFiLM-UNet V2. Does not load or modify V1 weights."""

from __future__ import annotations

import time

import torch

from model.film_unet_v2 import IndiaFiLMUNetV2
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
    model = IndiaFiLMUNetV2().eval()
    n = model.n_parameters()
    print("params", n)
    assert 1_000_000 <= n <= 2_000_000, n
    assert float(model.raw_z_gate[0].detach()) == -3.0
    x = _state()
    doy = _doy()
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    with torch.no_grad():
        y = model.rollout(x, doy, steps=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print("latency_ms", round(elapsed_ms, 1))
    assert y.shape == (2, 10, N_CH, N_LAT, N_LON)
    assert torch.isfinite(y).all()
    assert float(y[:, :, 1].min()) >= 0.0
    assert float(y[:, :, 0].min()) >= 233.15
    assert float(y[:, :, 5].min()) >= 0.15
    assert elapsed_ms < 1500.0

    zeros = torch.zeros(2, N_CH, N_LAT, N_LON)
    with torch.no_grad():
        a = model.rollout(x, doy, steps=10, perturbation=None)
        b = model.rollout(x, doy, steps=10, perturbation=zeros)
    diff = float((a - b).abs().max())
    print("null_diff", diff)
    assert diff == 0.0

    with torch.no_grad():
        nn_init = torch.nn.init
        nn_init.normal_(model.head.weight, std=1e-2)
        before = model.rollout(x, doy, steps=4)
        for p in model.tokens.parameters():
            p.add_(0.5)
        after = model.rollout(x, doy, steps=4)
    day1 = float((before[:, 0] - after[:, 0]).abs().max())
    day4 = float((before[:, 3] - after[:, 3]).abs().max())
    print("attn_day1", day1, "attn_day4", day4)
    assert day1 == 0.0
    assert day4 > 0.0

    model.train()
    y1 = model.rollout(_state(1), _doy(1), steps=4)
    y1[:, :, 2].mean().backward()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.step()
    model.zero_grad(set_to_none=True)
    y2 = model.rollout(_state(1), _doy(1), steps=4)
    y2[:, :, 2].mean().backward()
    attn_g = model.tokens[0].attn.in_proj_weight.grad
    assert attn_g is not None and float(attn_g.abs().sum()) > 0
    assert model.raw_z_gate.grad is not None and float(model.raw_z_gate.grad.abs().sum()) > 0
    print("film unet v2 tests passed")


if __name__ == "__main__":
    main()
