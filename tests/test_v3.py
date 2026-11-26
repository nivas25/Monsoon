"""Shape, day-1 gate, and null-shock checks for the V3 models."""

from __future__ import annotations

import torch

from model.direct_regime_net import DirectRegimeNet, DirectRegimeNetV3
from model.film_unet import IndiaFiLMUNet
from model.film_unet_v3 import IndiaFiLMUNetV3
from model.fusion_v3 import scale_separated_fuse_v3
from model.physics_features import monsoon_features


def _batch():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 6, 32, 36)
    x[:, :, 1] = x[:, :, 1].abs() * 20
    x[:, :, 0] = 280 + 10 * x[:, :, 0]
    x[:, :, 4] = 100000 + 400 * x[:, :, 4]
    x[:, :, 5] = 10 + 20 * x[:, :, 5].abs()
    sc = torch.tensor([[0.1, 0.9], [-0.3, 0.8]], dtype=torch.float32)
    return x, sc


def test_physics_channel_switch():
    x = torch.rand(2, 6, 32, 36)
    x[:, 5] = x[:, 5].abs() + 1
    anom = torch.randn(2, 6, 32, 36)
    oro = torch.rand(1, 1, 32, 36)
    dx = torch.full((1, 32, 1), 1.0e5)
    dy = torch.full((1, 1, 1), 1.0e5)
    old = monsoon_features(x, anom, oro, dx, dy, include_v3_features=False)
    new = monsoon_features(x, anom, oro, dx, dy, include_v3_features=True)
    assert old.shape == (2, 4, 32, 36)
    assert new.shape == (2, 8, 32, 36)
    assert torch.isfinite(old).all() and torch.isfinite(new).all()


def test_v3_shapes_null_and_day1_gate():
    x, sc = _batch()
    ar = IndiaFiLMUNetV3().eval()
    direct = DirectRegimeNetV3().eval()
    assert ar.stem.in_channels == 49
    assert direct.stem.in_channels == 49
    seen = {}

    def _hook(_module, inputs, _output):
        seen["c"] = int(inputs[0].shape[1])

    ar.stem.register_forward_hook(_hook)
    y = ar.rollout(x, sc, steps=4)
    z = direct.predict(x, sc, steps=10)
    assert seen["c"] == 49
    assert y.shape == (2, 4, 6, 32, 36)
    assert z.shape == (2, 10, 6, 32, 36)
    assert torch.isfinite(y).all() and torch.isfinite(z).all()
    assert float(y[:, :, 1].min()) >= 0.0
    assert float(z[:, :, 1].min()) >= 0.0

    with torch.no_grad():
        ar.head.weight.normal_(0, 0.02)
    day1 = ar.rollout(x, sc, steps=1)
    with torch.no_grad():
        for p in ar.attn.parameters():
            p.add_(torch.randn_like(p))
        ar.raw_z_gate.add_(4)
        ar.z_enc2.weight.add_(0.2)
    assert torch.equal(day1, ar.rollout(x, sc, steps=1))
    two = ar.rollout(x, sc, steps=2)
    with torch.no_grad():
        for p in ar.attn.parameters():
            p.add_(torch.randn_like(p))
    assert not torch.equal(two, ar.rollout(x, sc, steps=2))

    zero = torch.zeros(2, 6, 32, 36)
    for model, call in ((ar, ar.rollout), (direct, direct.predict)):
        base = call(x, sc, steps=3, perturbation=None)
        null = call(x, sc, steps=3, perturbation=zero)
        assert torch.equal(base, null), model.__class__.__name__


def test_v1_stem_unchanged():
    assert IndiaFiLMUNet().stem.in_channels == 45
    assert DirectRegimeNet().stem.in_channels == 45
    x, sc = _batch()
    y = IndiaFiLMUNet().eval().rollout(x, sc, steps=1)
    assert y.shape == (2, 1, 6, 32, 36)
    assert torch.isfinite(y).all()


def test_fusion_day1_lock():
    ar = torch.zeros(2, 4, 6, 32, 36)
    ar[:, :, 0] = 295.0
    ar[:, :, 1] = 3.0
    ar[:, :, 2] = 1.5
    ar[:, :, 3] = -0.4
    ar[:, :, 4] = 101000.0
    ar[:, :, 5] = 30.0
    direct = ar.clone()
    direct[:, :, 0] = 298.0
    direct[:, :, 1] = 12.0
    direct[:, :, 4] = 100200.0
    beta = torch.ones(10, 6)
    alpha = torch.ones(10, 6)
    gain = torch.full((10,), 0.35)
    fused = scale_separated_fuse_v3(ar, direct, beta, alpha, gain)
    assert torch.equal(fused[:, 0], ar[:, 0])
    ones = torch.ones(10, 6)
    gamma = torch.full((10, 6), 1.12)
    plain = scale_separated_fuse_v3(ar, direct, beta, alpha, gain, ones)
    sharp = scale_separated_fuse_v3(ar, direct, beta, alpha, gain, gamma)
    assert torch.equal(sharp[:, 0], ar[:, 0])
    assert torch.equal(sharp[:, 0], plain[:, 0])
    assert torch.equal(sharp[:, 1], plain[:, 1])
    assert torch.equal(sharp[:, 2], plain[:, 2])
    # Days 1-3 (indices 0, 1, 2) force gamma to 1 and alpha to 0.
    # Coarse blend may move the field, so only day index 0 is identical to AR.
    assert fused.shape == ar.shape
    assert torch.isfinite(fused).all()
    varied = ar.clone()
    varied[:, :, 1] = torch.linspace(0, 20, 32).view(1, 1, 32, 1)
    direct_v = varied.clone()
    direct_v[:, :, 1] = 8.0
    zeros = torch.zeros(10, 6)
    gain0 = torch.zeros(10)
    plain_v = scale_separated_fuse_v3(varied, direct_v, zeros, zeros, gain0, ones)
    sharp_v = scale_separated_fuse_v3(varied, direct_v, zeros, zeros, gain0, gamma)
    assert torch.equal(sharp_v[:, 2, 1], plain_v[:, 2, 1])
    assert not torch.equal(sharp_v[:, 3, 1], plain_v[:, 3, 1])
    assert torch.equal(sharp_v[:, 3, 0], plain_v[:, 3, 0])
    alpha_rain = torch.zeros(10, 6)
    alpha_rain[:, 1] = 0.25
    with_alpha = scale_separated_fuse_v3(varied, direct_v, zeros, alpha_rain, gain0, gamma)
    assert not torch.equal(with_alpha[:, 3, 1], sharp_v[:, 3, 1])


def test_parameter_budget():
    ar = IndiaFiLMUNetV3().n_parameters()
    direct = DirectRegimeNetV3().n_parameters()
    assert 1_100_000 <= ar <= 1_600_000, ar
    assert 900_000 <= direct <= 1_300_000, direct
