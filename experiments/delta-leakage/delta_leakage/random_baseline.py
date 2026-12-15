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
    model: ComponentModel,
    k: int | dict[str, int],
    seed: int,
    svd_cache: dict[tuple[int, str], tuple[Tensor, Tensor, Tensor]] | None = None,
) -> Iterator[dict[str, int]]:
    """Temporarily replace every module's components by ``Rand(1..K)``; restores them on exit.

    ``k`` is one value for every module or a value per module. Each rank-1 term is split evenly
    between the two factors (``sqrt(s_k)`` on each); the unused component slots are zero. Yields
    the ``K`` actually used per module. The Gaussian matrix of a module depends only on ``seed``
    and the module, so a ``svd_cache`` shared between calls with different ``k`` saves the
    decompositions.
    """
    saved = {
        name: (comp.V.detach().clone(), comp.U.detach().clone())
        for name, comp in model.components.items()
    }
    used: dict[str, int] = {}
    try:
        with torch.no_grad():
            for i, (name, comp) in enumerate(model.components.items()):
                if svd_cache is not None and (seed, name) in svd_cache:
                    u, s, vh = svd_cache[(seed, name)]
                else:
                    gen = torch.Generator().manual_seed(seed * 100_003 + i)
                    u, s, vh = gaussian_svd(model.target_weight(name), gen)
                    if svd_cache is not None:
                        svd_cache[(seed, name)] = (u, s, vh)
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


@contextmanager
def given_components(
    model: ComponentModel, factors: dict[str, tuple[Tensor, Tensor]]
) -> Iterator[dict[str, int]]:
    """Temporarily replace the components of the named modules by given factor pairs.

    ``factors[name] = (A, B)`` with ``A`` of shape ``(d_out, r)`` and ``B`` of shape ``(r, d_in)``:
    the module's components become the ``r`` rank-1 terms ``A[:, k] B[k, :]`` (their sum is
    ``A @ B``), the unused slots are zero, and the delta becomes ``W - A @ B`` through the model's
    own ``calc_weight_deltas``. Restores the trained components on exit. Yields ``r`` per module.
    """
    saved = {
        name: (model.components[name].V.detach().clone(), model.components[name].U.detach().clone())
        for name in factors
    }
    used: dict[str, int] = {}
    try:
        with torch.no_grad():
            for name, (a, b) in factors.items():
                comp = model.components[name]
                r = a.shape[1]
                assert b.shape[0] == r and r <= comp.V.shape[1], (a.shape, b.shape, comp.V.shape)
                v_new = torch.zeros_like(comp.V)  # (d_in, C)
                u_new = torch.zeros_like(comp.U)  # (C, d_out)
                v_new[:, :r] = b.T.to(comp.V)
                u_new[:r, :] = a.T.to(comp.U)
                comp.V.copy_(v_new)
                comp.U.copy_(u_new)
                used[name] = r
        yield used
    finally:
        with torch.no_grad():
            for name, (v_old, u_old) in saved.items():
                model.components[name].V.copy_(v_old)
                model.components[name].U.copy_(u_old)
