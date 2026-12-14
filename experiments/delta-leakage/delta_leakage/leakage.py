"""Leakage of each term of ``W = sum_c A_c B_c + Delta`` on held-out inputs.

For one decomposed matrix ``W`` with held-out inputs ``X`` (the inputs that matrix receives in
the target model's forward pass), write ``W_c = sum_c A_c B_c`` and ``Delta = W - W_c``. Two
reconstruction errors are reported, each measured directly from its definition:

* ``E_comp  = ||W_c X  - W X||_F^2 / ||W X||_F^2``  -- what the components alone fail to carry;
* ``E_delta = ||Delta X - W X||_F^2 / ||W X||_F^2``  -- what the delta alone fails to carry.

``E_delta < E_comp`` means the delta reproduces ``W X`` better than the components do.

Because ``W_c X - W X = -Delta X`` and ``Delta X - W X = -W_c X``, ``E_comp`` equals
``||Delta X||^2 / ||W X||^2`` and ``E_delta`` equals ``||W_c X||^2 / ||W X||^2``. They do **not**
sum to 1 in general: ``||W X||^2 = ||W_c X||^2 + ||Delta X||^2 + 2 <W_c X, Delta X>``, so
``E_comp + E_delta + cross = 1`` with ``cross = 2 <W_c X, Delta X> / ||W X||^2``, which is
reported as a diagnostic of how far the two terms are from orthogonal on the data.

Biases are excluded (only ``W x`` enters), and all sums are taken in float32 on the device and
accumulated in float64.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from param_decomp.models.component_model import ComponentModel


@dataclass
class _Sums:
    wx_sq: float = 0.0
    comp_err_sq: float = 0.0
    delta_err_sq: float = 0.0
    cx_sq: float = 0.0
    dx_sq: float = 0.0
    cross: float = 0.0
    n_vectors: int = 0


@dataclass
class LeakageAccumulator:
    """Accumulates the leakage sums per decomposed matrix over batches of inputs.

    The component weights are read once at construction, so build a new accumulator after the
    components change (for example for each random baseline).
    """

    model: ComponentModel
    sums: dict[str, _Sums] = field(default_factory=dict)

    def __post_init__(self) -> None:
        with torch.no_grad():
            self._w = {n: self.model.target_weight(n).float() for n in self.model.components}
            self._wc = {n: c.weight.float() for n, c in self.model.components.items()}
        self.sums = {n: _Sums() for n in self._w}

    @torch.no_grad()
    def update(self, inputs: dict[str, Tensor]) -> None:
        for name, w in self._w.items():
            x = inputs[name]
            assert x.is_floating_point(), f"{name}: token inputs are not supported"
            x = x.detach().float().reshape(-1, x.shape[-1])
            # the caller may be inside a bf16 autocast region; these products stay in float32
            with torch.autocast(device_type=x.device.type, enabled=False):
                wx = x @ w.T
                cx = x @ self._wc[name].T
                dx = x @ (w - self._wc[name]).T
            s = self.sums[name]
            s.wx_sq += wx.pow(2).sum(dtype=torch.float64).item()
            s.comp_err_sq += (cx - wx).pow(2).sum(dtype=torch.float64).item()
            s.delta_err_sq += (dx - wx).pow(2).sum(dtype=torch.float64).item()
            s.cx_sq += cx.pow(2).sum(dtype=torch.float64).item()
            s.dx_sq += dx.pow(2).sum(dtype=torch.float64).item()
            s.cross += (cx * dx).sum(dtype=torch.float64).item()
            s.n_vectors += x.shape[0]

    def compute(self) -> dict[str, dict[str, float]]:
        """Per matrix: ``E_comp``, ``E_delta``, ``cross`` and the Frobenius-norm ratio of the delta."""
        out: dict[str, dict[str, float]] = {}
        for name, s in self.sums.items():
            w, wc = self._w[name], self._wc[name]
            out[name] = {
                "E_comp": s.comp_err_sq / s.wx_sq,
                "E_delta": s.delta_err_sq / s.wx_sq,
                "cross": 2.0 * s.cross / s.wx_sq,
                "comp_energy": s.cx_sq / s.wx_sq,
                "delta_energy": s.dx_sq / s.wx_sq,
                "delta_frob_ratio": ((w - wc).pow(2).sum() / w.pow(2).sum()).item(),
                "n_vectors": s.n_vectors,
            }
        return out


def summarise(per_matrix: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean, minimum and maximum over matrices of each leakage quantity."""
    keys = [k for k in next(iter(per_matrix.values())) if k != "n_vectors"]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [m[k] for m in per_matrix.values()]
        out[k] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
    return out
