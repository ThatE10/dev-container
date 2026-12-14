"""Tiny models shared by the tests."""

import torch
from torch import Tensor, nn

from param_decomp.configs import LayerwiseCiConfig, PGDReconLossConfig
from param_decomp.models.batch_and_loss_fns import run_batch_passthrough
from param_decomp.models.component_model import ComponentModel
from param_decomp.utils.module_utils import ModulePathInfo

VOCAB = 11


class TinyLM(nn.Module):
    """Token ids -> logits through two decomposable linear maps."""

    def __init__(self, d_emb: int = 6, d_mid: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, d_emb)
        self.mlp = nn.Linear(d_emb, d_mid)
        self.out = nn.Linear(d_mid, VOCAB)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.out(torch.tanh(self.mlp(self.embed(token_ids))))


class TinyLinear(nn.Module):
    def __init__(self, d_in: int = 7, d_out: int = 5) -> None:
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x)


def component_model(target: nn.Module, paths: list[str], C: int = 4) -> ComponentModel:
    target.eval()
    target.requires_grad_(False)
    return ComponentModel(
        target_model=target,
        run_batch=run_batch_passthrough,
        module_path_info=[ModulePathInfo(module_path=p, C=C) for p in paths],
        ci_config=LayerwiseCiConfig(fn_type="mlp", hidden_dims=[4]),
        sigmoid_type="leaky_hard",
    )


def tiny_lm(seed: int = 0) -> ComponentModel:
    torch.manual_seed(seed)
    return component_model(TinyLM(), ["mlp", "out"])


def tiny_linear(seed: int = 0) -> ComponentModel:
    torch.manual_seed(seed)
    return component_model(TinyLinear(), ["lin"])


def pgd_config(scope: str = "shared_across_batch", n_steps: int = 5) -> PGDReconLossConfig:
    return PGDReconLossConfig(
        init="random", step_size=0.1, n_steps=n_steps, mask_scope=scope, coeff=None
    )
