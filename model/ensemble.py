"""Average three autoregressive rollouts and three direct forecasts, then fuse.

Each member keeps the climate it was trained with. Day 1 of the fuse stays on
the averaged autoregressive field. This module does not read NetCDF files.
"""

from __future__ import annotations

import torch

from .fusion import scale_separated_fuse


class FoldEnsemble(torch.nn.Module):
    def __init__(self, ar_models: list, direct_models: list, beta: torch.Tensor) -> None:
        super().__init__()
        if len(ar_models) == 0 or len(direct_models) == 0:
            raise ValueError("ensemble needs at least one autoregressive and one direct model")
        self.ars = torch.nn.ModuleList(ar_models)
        self.directs = torch.nn.ModuleList(direct_models)
        self.register_buffer("beta", beta.detach().float().clone())

    @torch.inference_mode()
    def rollout(
        self,
        init_states: torch.Tensor,
        doy_sincos: torch.Tensor,
        steps: int = 10,
        perturbation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ar = torch.stack(
            [m.rollout(init_states, doy_sincos, steps=steps, perturbation=perturbation) for m in self.ars]
        ).mean(dim=0)
        direct = torch.stack(
            [m.predict(init_states, doy_sincos, steps=steps, perturbation=perturbation) for m in self.directs]
        ).mean(dim=0)
        return scale_separated_fuse(ar, direct, self.beta)
