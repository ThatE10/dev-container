"""Toy experiment: VPD on a single 500 x 500 matrix of exact rank 300.

Target: ``y = W x`` with ``W = sum_{i<=300} u_i v_i^T``; the ``v_i`` are orthonormal, the ``u_i``
are independent unit Gaussian directions. Inputs are sparse non-negative combinations of the
``v_i``: ``x = sum_i a_i v_i`` with ``a_i = Bernoulli(p) * Uniform(0, 1)``. Each ground-truth
rank-1 term is therefore active on a fraction ``p`` of inputs, which is what lets a decomposition
with sparse causal importances identify the individual terms.

The decomposition is trained with upstream's own loop (``param_decomp.run_param_decomp.optimize``)
and then measured with this package: recovery of the 300 terms, the size of the delta, the
(mask mode x delta policy) grid, the leakage terms, and the random-component sweep.

    python -m delta_leakage.toy --out <dir> --seed 0 --recipe tms --steps 20000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.utils.data import Dataset

from delta_leakage import masked_eval as me
from delta_leakage.leakage import LeakageAccumulator
from delta_leakage.random_baseline import random_components
from param_decomp.configs import Config, PGDReconLossConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_mse, run_batch_passthrough
from param_decomp.models.component_model import ComponentModel
from param_decomp.run_param_decomp import optimize
from param_decomp.utils.data_utils import DatasetGeneratedDataLoader
from param_decomp.utils.general_utils import set_seed
from param_decomp.utils.module_utils import expand_module_patterns

D = 500
RANK = 300
MODULE = "lin"


class ToyTarget(nn.Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin(x)


def build_ground_truth(seed: int, d: int = D, rank: int = RANK) -> tuple[Tensor, Tensor]:
    """``(U_true, V_true)``, both ``d x rank``; ``W = U_true @ V_true.T`` has rank exactly ``rank``."""
    g = torch.Generator().manual_seed(1_000_003 + seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    v_true = q[:, :rank]
    u_true = torch.randn(d, rank, generator=g, dtype=torch.float64)
    u_true = u_true / u_true.norm(dim=0, keepdim=True)
    return u_true.float(), v_true.float()


def build_weight(seed: int, matrix_noise: float = 0.0) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(W, W_clean, noise, U_true, V_true)``.

    ``W = W_clean + noise`` with ``W_clean = U_true @ V_true.T`` (rank exactly 300) and ``noise``
    a Gaussian matrix scaled so that ``||noise||_F = matrix_noise * ||W_clean||_F``. With
    ``matrix_noise = 0`` the weight is the clean matrix, bit for bit.
    """
    u_true, v_true = build_ground_truth(seed)
    w_clean = u_true @ v_true.T
    if matrix_noise == 0.0:
        return w_clean, w_clean, torch.zeros_like(w_clean), u_true, v_true
    g = torch.Generator().manual_seed(2_000_003 + seed)
    e = torch.randn(w_clean.shape, generator=g, dtype=torch.float64)
    noise = (e * (matrix_noise * w_clean.double().norm() / e.norm())).float()
    return w_clean + noise, w_clean, noise, u_true, v_true


def input_noise_scale(input_noise: float, v_true: Tensor, feature_probability: float) -> float:
    """Standard deviation per coordinate of the dense input noise.

    Chosen so that ``E||noise||^2 = input_noise^2 * E||x_clean||^2``. For the sparse inputs
    ``E||x_clean||^2 = rank * p * E[u^2] = rank * p / 3`` (``u`` uniform on [0, 1], ``V_true``
    orthonormal), and the noise has ``d`` independent coordinates.
    """
    d, rank = v_true.shape
    return input_noise * (rank * feature_probability / 3 / d) ** 0.5


class SparseDirectionDataset(Dataset[Tensor]):
    """``x = a @ V_true.T`` with ``a_i = Bernoulli(p) * Uniform(0, 1)``, plus optional dense noise.

    ``input_noise`` is the relative level of an isotropic Gaussian term added on every input
    coordinate (see :func:`input_noise_scale`); at 0 no random number is drawn for it, so the
    stream of inputs is unchanged.
    """

    def __init__(
        self,
        v_true: Tensor,
        feature_probability: float,
        generator: torch.Generator,
        input_noise: float = 0.0,
    ):
        self.v_true = v_true
        self.p = feature_probability
        self.generator = generator
        self.noise_std = input_noise_scale(input_noise, v_true, feature_probability)

    def __len__(self) -> int:
        return 2**31

    def generate_batch(self, batch_size: int) -> Tensor:
        shape = (batch_size, self.v_true.shape[1])
        active = torch.rand(shape, generator=self.generator) < self.p
        a = torch.rand(shape, generator=self.generator) * active
        x = a @ self.v_true.T
        if self.noise_std > 0:
            x = x + self.noise_std * torch.randn(x.shape, generator=self.generator)
        return x


def make_config(
    *,
    recipe: str,
    seed: int,
    steps: int,
    C: int,
    feature_probability: float,
    batch_size: int,
    importance_coeff: float,
    lr: float,
) -> Config:
    """Training configuration.

    ``tms``: the loss set of upstream's ``tms_40-10_config.yaml`` (importance minimality and
    stochastic reconstruction, with the faithfulness warm-up). ``adversarial``: additionally an
    adversarial reconstruction loss in training, in the form upstream's toy configuration
    ``resid_mlp2_config.yaml`` uses it (one sign-gradient step of size 1 from a random start,
    sources shared across the batch). The persistent adversary of the paper's language-model
    run cannot be used here: upstream restricts it to language-model tasks.
    """
    losses: list[dict[str, Any]] = [
        {"classname": "ImportanceMinimalityLoss", "coeff": importance_coeff, "pnorm": 2.0, "beta": 0},
        {"classname": "StochasticReconLoss", "coeff": 1.0},
    ]
    if recipe == "adversarial":
        losses.append(
            {"classname": "PGDReconLoss", "coeff": 1.0, "init": "random", "step_size": 1.0,
             "n_steps": 1, "mask_scope": "shared_across_batch"}
        )  # fmt: skip
    elif recipe != "tms":
        raise ValueError(f"unknown recipe {recipe!r}")
    schedule = {"start_val": lr, "fn_type": "cosine", "warmup_pct": 0.0, "final_val_frac": 0.0}
    return Config(
        wandb_project=None,
        seed=seed,
        n_mask_samples=1,
        ci_config={"mode": "layerwise", "fn_type": "mlp", "hidden_dims": [16]},
        sampling="continuous",
        sigmoid_type="leaky_hard",
        module_info=[{"module_pattern": MODULE, "C": C}],
        use_delta_component=True,
        loss_metric_configs=losses,
        components_optimizer={"lr_schedule": schedule},
        ci_fn_optimizer={"lr_schedule": schedule},
        steps=steps,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        faithfulness_warmup_steps=200,
        faithfulness_warmup_lr=0.01,
        faithfulness_warmup_weight_decay=0.1,
        train_log_freq=max(steps // 40, 1),
        eval_freq=max(steps // 20, 1),
        n_eval_steps=5,
        slow_eval_freq=max(steps // 20, 1),
        save_freq=None,
        ci_alive_threshold=0.1,
        eval_metric_configs=[{"classname": "CI_L0", "groups": None}],
        pretrained_model_class="delta_leakage.toy.ToyTarget",
        pretrained_model_path=None,
        task_config={
            "task_name": "tms",
            "feature_probability": feature_probability,
            "data_generation_type": "at_least_zero_active",
        },
    )


def load_trained(target: nn.Module, config: Config, checkpoint: Path) -> ComponentModel:
    model = ComponentModel(
        target_model=target,
        run_batch=run_batch_passthrough,
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config,
        sigmoid_type=config.sigmoid_type,
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    model.requires_grad_(False)
    return model


@torch.no_grad()
def recovery(
    model: ComponentModel,
    u_true: Tensor,
    v_true: Tensor,
    eval_batches: list[Tensor],
    alive_threshold: float,
) -> dict[str, Any]:
    """How well the alive components match the ground-truth rank-1 terms.

    A component is alive if its causal importance exceeds ``alive_threshold`` on at least one
    evaluation input. The cosine similarity between rank-1 matrices ``u v^T`` and ``u' v'^T`` is
    ``cos(u, u') * cos(v, v')``. Alive components are matched one-to-one to the true terms by
    maximum total cosine similarity; a true term left unmatched counts as 0.
    """
    comp = model.components[MODULE]
    prepare = me.make_prepare(model, "continuous")
    fired = torch.zeros(comp.V.shape[1])
    n = 0
    for x in eval_batches:
        ci = prepare(x).ci[MODULE]
        fired += (ci > alive_threshold).float().sum(0)
        n += ci.shape[0]
    alive = fired > 0
    n_alive = int(alive.sum())

    v_hat = comp.V[:, alive]  # (d_in, n_alive)
    u_hat = comp.U[alive, :].T  # (d_out, n_alive)
    cos_v = (v_hat / v_hat.norm(dim=0, keepdim=True).clamp_min(1e-12)).T @ v_true
    cos_u = (u_hat / u_hat.norm(dim=0, keepdim=True).clamp_min(1e-12)).T @ u_true
    cos = (cos_u * cos_v).double()  # (n_alive, rank)
    rows, cols = linear_sum_assignment(-cos.numpy())
    matched = torch.zeros(u_true.shape[1], dtype=torch.float64)
    matched[cols] = cos[rows, cols]
    best_unmatched = cos.max(dim=0).values if n_alive else matched

    w = model.target_weight(MODULE)
    delta = w - comp.weight
    delta_in_span = (delta @ v_true).pow(2).sum() / delta.pow(2).sum().clamp_min(1e-30)
    # strength of each matched component relative to its true term (the true terms have norm 1)
    norms = (v_hat.norm(dim=0) * u_hat.norm(dim=0))[rows]
    return {
        "n_alive": n_alive,
        "n_true_terms": u_true.shape[1],
        "firing_frequency_alive_mean": float((fired[alive] / n).mean()) if n_alive else 0.0,
        "matched_cosine_mean": float(matched.mean()),
        "matched_cosine_min": float(matched.min()),
        "matched_cosine_median": float(matched.median()),
        "frac_true_terms_cos_gt_0.9": float((matched > 0.9).double().mean()),
        "frac_true_terms_cos_gt_0.99": float((matched > 0.99).double().mean()),
        "best_cosine_per_true_term_mean": float(best_unmatched.mean()),
        "matched_component_norm_mean": float(norms.mean()) if n_alive else 0.0,
        "delta_frob_ratio": float(delta.pow(2).sum() / w.pow(2).sum()),
        "delta_fraction_inside_input_span": float(delta_in_span),
        "component_sum_rank": int(torch.linalg.matrix_rank(comp.weight.double(), rtol=1e-6)),
    }


@torch.no_grad()
def noise_recovery(
    w: Tensor, component_sum: Tensor, w_clean: Tensor, noise: Tensor, v_true: Tensor, x_clean: Tensor
) -> dict[str, float]:
    """Where the matrix noise ends up, for a decomposition ``W = component_sum + delta``.

    ``delta - noise = W_clean - component_sum``, so one distance measures both how close the
    component sum is to the clean matrix and how close the delta is to the noise; it is reported
    under both normalisations. ``noise_in_delta`` is the projection coefficient
    ``<delta, noise> / ||noise||^2`` (1: the delta contains the whole noise; 0: none of it), also
    split into the part of the noise that acts on the span of the clean inputs and the part that
    acts on its orthogonal complement. The last two numbers compare outputs on clean inputs:
    the error of the component sum against the clean matrix, and the error the noisy matrix
    itself has (a component sum below that figure has removed noise).
    """
    w, s, c, n = w.double(), component_sum.double(), w_clean.double(), noise.double()
    delta = w - s
    proj = v_true.double() @ v_true.double().T
    n_in, n_out = n @ proj, n - n @ proj
    d_in, d_out = delta @ proj, delta - delta @ proj
    x = x_clean.double()
    clean_out = x @ c.T
    den = clean_out.pow(2).sum()
    eps = 1e-300
    return {
        "delta_minus_noise_over_noise": float((delta - n).pow(2).sum() / n.pow(2).sum().clamp_min(eps)),
        "sum_minus_clean_over_clean": float((s - c).pow(2).sum() / c.pow(2).sum()),
        "noise_in_delta": float((delta * n).sum() / n.pow(2).sum().clamp_min(eps)),
        "noise_in_delta_on_input_span": float((d_in * n_in).sum() / n_in.pow(2).sum().clamp_min(eps)),
        "noise_in_delta_off_input_span": float((d_out * n_out).sum() / n_out.pow(2).sum().clamp_min(eps)),
        "components_vs_clean_rel_mse": float((x @ s.T - clean_out).pow(2).sum() / den),
        "noisy_weight_vs_clean_rel_mse": float((x @ w.T - clean_out).pow(2).sum() / den),
    }


def measure(
    model: ComponentModel,
    groups: list[list[Tensor]],
    *,
    zero_ci: bool,
    modes: tuple[str, ...],
    n_stoch_samples: int,
    n_pgd_restarts: int,
    per_datapoint_adversary: bool,
) -> dict[str, Any]:
    """The grid and the leakage terms for the model's current components."""
    prepare = me.make_prepare(model, "continuous", zero_ci=zero_ci)
    weight_deltas = {k: v.detach() for k, v in model.calc_weight_deltas().items()}
    leak = LeakageAccumulator(model)
    shared = PGDReconLossConfig(
        init="random", step_size=0.1, n_steps=20, mask_scope="shared_across_batch", coeff=None
    )
    unique = shared.model_copy(update={"mask_scope": "unique_per_datapoint"})
    stats = me.GridStats()
    for group in groups:
        res = me.evaluate_group(
            model, group, prepare=prepare, weight_deltas=weight_deltas, score_fn=me.mse_score,
            reconstruction_loss=recon_loss_mse, sampling="continuous", pgd_config=shared,
            n_stoch_samples=n_stoch_samples, n_pgd_restarts=n_pgd_restarts, modes=modes,
            on_prepared=lambda p: leak.update(p.inputs),
        )  # fmt: skip
        if per_datapoint_adversary and "adversarial" in modes:
            extra = me.evaluate_group(
                model, group, prepare=prepare, weight_deltas=weight_deltas,
                score_fn=me.mse_score, reconstruction_loss=recon_loss_mse, sampling="continuous",
                pgd_config=unique, n_pgd_restarts=n_pgd_restarts, modes=("adversarial",),
            )  # fmt: skip
            for cell, vals in extra.items():
                if cell.startswith("adversarial/"):
                    res[cell.replace("adversarial/", "adversarial_per_datapoint/")] = vals
        stats.add(res)
    return {"grid": stats.summary(), "leakage": leak.compute()[MODULE]}


def eval_groups(
    v_true: Tensor, p: float, seed: int, n_groups: int, batch: int, input_noise: float = 0.0
) -> list[list[Tensor]]:
    gen = torch.Generator().manual_seed(9_000_000 + seed)
    ds = SparseDirectionDataset(v_true, p, gen, input_noise)
    return [[ds.generate_batch(batch)] for _ in range(n_groups)]


def clean_inputs(v_true: Tensor, p: float, seed: int, n: int = 4096) -> Tensor:
    """Noise-free inputs for the comparison against the clean matrix."""
    gen = torch.Generator().manual_seed(9_500_000 + seed)
    return SparseDirectionDataset(v_true, p, gen).generate_batch(n)


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    w, w_clean, noise, u_true, v_true = build_weight(args.seed, args.matrix_noise)
    target = ToyTarget(w)
    target.eval()
    target.requires_grad_(False)
    # exact rank 300 up to float32 rounding of the stored weight (hence the tolerance)
    assert torch.linalg.matrix_rank(w_clean.double(), rtol=1e-5).item() == RANK

    config = make_config(
        recipe=args.recipe, seed=args.seed, steps=args.steps, C=args.C,
        feature_probability=args.p, batch_size=args.batch_size,
        importance_coeff=args.importance_coeff, lr=args.lr,
    )  # fmt: skip
    checkpoint = out / f"model_{args.steps}.pth"
    train_seconds = None
    if not checkpoint.exists():
        set_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)
        ds = SparseDirectionDataset(v_true, args.p, gen, args.input_noise)
        loader = DatasetGeneratedDataLoader(ds, batch_size=args.batch_size, shuffle=False)
        t0 = time.time()
        optimize(
            target_model=target, config=config, device=args.device, train_loader=loader,
            eval_loader=loader, run_batch=run_batch_passthrough,
            reconstruction_loss=recon_loss_mse, out_dir=out,
        )  # fmt: skip
        train_seconds = time.time() - t0
        target.to("cpu")  # training may have moved it; everything below runs on the processor

    model = load_trained(target, config, checkpoint)
    groups = eval_groups(v_true, args.p, args.seed, args.n_groups, args.batch_size, args.input_noise)
    torch.manual_seed(50_000 + args.seed)

    results: dict[str, Any] = {
        "args": vars(args),
        "config": config.model_dump(mode="json"),
        "train_seconds": train_seconds,
        "eval": {"n_groups": args.n_groups, "inputs_per_group": args.batch_size,
                 "pgd": {"init": "random", "step_size": 0.1, "n_steps": 20},
                 "n_stoch_samples": args.n_stoch_samples, "n_pgd_restarts": args.n_pgd_restarts},
        "recovery": recovery(model, u_true, v_true, [g[0] for g in groups], config.ci_alive_threshold),
    }  # fmt: skip
    if args.matrix_noise > 0:
        results["noise_recovery"] = noise_recovery(
            w, model.components[MODULE].weight, w_clean, noise, v_true,
            clean_inputs(v_true, args.p, args.seed),
        )  # fmt: skip
    results["vpd"] = measure(
        model, groups, zero_ci=False, modes=me.ALL_MODES, n_stoch_samples=args.n_stoch_samples,
        n_pgd_restarts=args.n_pgd_restarts, per_datapoint_adversary=True,
    )  # fmt: skip

    random_modes = ("unmasked", "zero_masked", "stoch_masked", "adversarial")
    results["random"] = {}
    for k in args.random_k:
        with random_components(model, k=k, seed=args.seed) as used:
            results["random"][str(k)] = {
                "k_used": used[MODULE],
                **measure(
                    model, groups[: args.n_random_groups], zero_ci=True, modes=random_modes,
                    n_stoch_samples=args.n_stoch_samples, n_pgd_restarts=1,
                    per_datapoint_adversary=False,
                ),
            }  # fmt: skip

    (out / "results.json").write_text(json.dumps(results, indent=1))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recipe", choices=["tms", "adversarial"], default="tms")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--C", type=int, default=500)
    ap.add_argument("--p", type=float, default=0.02, help="probability that a true term is active")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--importance-coeff", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--matrix-noise", type=float, default=0.0,
                    help="Frobenius norm of the Gaussian noise added to W, relative to the clean W")  # fmt: skip
    ap.add_argument("--input-noise", type=float, default=0.0,
                    help="root-mean-square norm of dense Gaussian input noise, relative to the clean input")  # fmt: skip
    ap.add_argument("--n-groups", type=int, default=10)
    ap.add_argument("--n-random-groups", type=int, default=3)
    ap.add_argument("--n-stoch-samples", type=int, default=4)
    ap.add_argument("--n-pgd-restarts", type=int, default=3)
    ap.add_argument("--random-k", type=int, nargs="*", default=[1, 10, 50, 100, 200, 300, 400, 500])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu",
                    help="device for training only; the trained checkpoint is always evaluated on the processor")  # fmt: skip
    args = ap.parse_args()
    res = run(args)
    print(json.dumps({"recovery": res["recovery"], "leakage": res["vpd"]["leakage"]}, indent=1))


if __name__ == "__main__":
    main()
