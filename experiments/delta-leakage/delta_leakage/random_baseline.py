"""Random rank-1 components from the SVD of a Gaussian matrix.

For a decomposed matrix ``W`` (``d_out x d_in``): draw ``G`` with independent standard normal
entries, rescale it so that ``||G||_F = ||W||_F``, and take its SVD ``G = sum_k s_k u_k v_k^T``
(singular values in decreasing order). ``Rand(1..K) = sum_{k<=K} s_k u_k v_k^T`` replaces the
trained components, and the delta becomes ``Delta_rand = W - Rand(1..K)`` through the model's own
``calc_weight_deltas``. ``K`` is capped at ``min(C, d_in, d_out)``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

from param_decomp.models.component_model import ComponentModel


def gaussian_svd(w: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """SVD ``(U, S, Vh)`` of a Gaussian matrix of ``w``'s shape, rescaled to ``w``'s Frobenius norm.

    Drawn and decomposed in float64 on the CPU, so the result does not depend on the device.
    """
    g = torch.randn(w.shape, generator=generator, dtype=torch.float64)
    g = g * (w.detach().double().norm().cpu() / g.norm())
    u, s, vh = torch.linalg.svd(g, full_matrices=False)
    return u, s, vh


def capped_k(model: ComponentModel, name: str, k: int) -> int:
    comp = model.components[name]
    return min(k, comp.V.shape[1], comp.V.shape[0], comp.U.shape[1])


@contextmanager
def random_components(
    model: ComponentModel, k: int | dict[str, int], seed: int
) -> Iterator[dict[str, int]]:
    """Temporarily replace every module's components by ``Rand(1..K)``; restores them on exit.

    ``k`` is one value for every module or a value per module. Each rank-1 term is split evenly
    between the two factors (``sqrt(s_k)`` on each); the unused component slots are zero. Yields
    the ``K`` actually used per module.
    """
    saved = {
        name: (comp.V.detach().clone(), comp.U.detach().clone())
        for name, comp in model.components.items()
    }
    used: dict[str, int] = {}
    try:
        with torch.no_grad():
            for i, (name, comp) in enumerate(model.components.items()):
                gen = torch.Generator().manual_seed(seed * 100_003 + i)
                u, s, vh = gaussian_svd(model.target_weight(name), gen)
                kk = capped_k(model, name, k[name] if isinstance(k, dict) else k)
                root = s[:kk].sqrt()
                v_new = torch.zeros_like(comp.V)  # (d_in, C)
                u_new = torch.zeros_like(comp.U)  # (C, d_out)
                v_new[:, :kk] = (vh[:kk].T * root).to(comp.V)
                u_new[:kk, :] = (u[:, :kk] * root).T.to(comp.U)
                comp.V.copy_(v_new)
                comp.U.copy_(u_new)
                used[name] = kk
        yield used
    finally:
        with torch.no_grad():
            for name, comp in model.components.items():
                comp.V.copy_(saved[name][0])
                comp.U.copy_(saved[name][1])
