"""Closed-form sRSPD without a retained set (COALA) on the toy matrices.

The closed-form sRSPD component (``rspd.core.solve`` of ``ThatE10/rspd``) is

    M = argmin_M ||W X^T - M X^T||^2 + mu ||M Y^T||^2 = W X^T X (X^T X + mu Y^T Y)^+

and its rank penalty ``lam`` keeps ``r* = #{j : sigma_j^2 > lam}`` of the singular values of the
response ``M X^T``, through the COALA projector ``M_r = U_r U_r^T M``. With no retained set
``Y`` the component is ``W`` on the span of ``X`` and its response is ``W X^T`` itself, so the
rank-penalised closed form is COALA applied to ``W`` over ``X``:

    components  A = U_r,  B = U_r^T W        delta = W - U_r U_r^T W

with ``U_r`` the leading left singular vectors of ``W X^T``. One SVD gives the recovered rank
for every ``lam``. The factors come from ``rspd.core.fit_coala`` and the rank rules from
``rspd.core.solve``; nothing of the method is re-implemented here.

For every toy condition (clean, matrix noise, matrix and input noise) this script records the
spectrum, the recovered rank as a function of ``lam / sigma_1^2``, and, for a set of ranks, the
same metrics the random baseline receives: the grid with causal importance 0, the leakage
terms, and under matrix noise where the noise ends up.

    python -m delta_leakage.srspd_closed_form --out results/toy/srspd_closed_form.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from delta_leakage import toy
from delta_leakage.random_baseline import given_components
from param_decomp.models.batch_and_loss_fns import run_batch_passthrough
from param_decomp.models.component_model import ComponentModel
from param_decomp.utils.module_utils import expand_module_patterns

RSPD_COMMIT = "d0eea07bd7d35748bcfb7f2a56aab8458f70eb6f"
LAM_REL_TABLE = [10.0**e for e in range(-30, 0, 2)] + [0.03, 0.1, 0.3]
LAM_REL_FOR_METRICS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6]
FIXED_RANKS = [100, 200, 250, 300, 350, 400, 500]
ROUNDING_FLOOR = 1e-10  # sigma_j^2 / sigma_1^2 below this is float32 rounding of the stored weight
CONDITIONS: dict[str, tuple[float, float]] = {
    "clean": (0.0, 0.0),
    "matrix noise 1%": (0.01, 0.0),
    "matrix noise 10%": (0.1, 0.0),
    "matrix noise 30%": (0.3, 0.0),
    "matrix and input noise 1%": (0.01, 0.01),
    "matrix and input noise 10%": (0.1, 0.1),
    "matrix and input noise 30%": (0.3, 0.3),
}


def fit_inputs(v_true: Tensor, p: float, seed: int, n: int, input_noise: float) -> Tensor:
    """The inputs the closed form is fitted on: the training distribution, its own random stream."""
    gen = torch.Generator().manual_seed(7_000_000 + seed)
    return toy.SparseDirectionDataset(v_true, p, gen, input_noise).generate_batch(n)


def coala(w: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(U, U^T W, sigma)`` in float64 from ``rspd.core.fit_coala``; ``sigma`` of ``W X^T``."""
    from rspd.core import fit_coala

    w64, x64 = w.double(), x.double()
    return fit_coala(w64, x64, x64 @ w64.T)


def rank_rule(sigma: Tensor, lam_rel: float) -> int:
    """``#{j : sigma_j^2 > lam_rel * sigma_1^2}``, by the library's own rule."""
    from rspd.core.solve import _truncation_rank

    return _truncation_rank(sigma, rank=None, lam=0.0, lam_rel=lam_rel)


def spectrum_summary(sigma: Tensor, true_rank: int) -> dict[str, Any]:
    from rspd.core.solve import erank_truncation_rank

    s2 = (sigma / sigma[0]) ** 2
    k = len(s2)
    return {
        "s2_rel": [float(v) for v in s2],
        "sigma1_sq": float(sigma[0] ** 2),
        "rank_above_rounding_floor": int((s2 > ROUNDING_FLOOR).sum()),
        "effective_rank_rule": int(erank_truncation_rank(sigma)),
        # r* equals the true rank exactly for lam / sigma_1^2 in [lo, hi)
        # (None when fewer than true_rank singular values exist, i.e. fewer inputs than the rank)
        "true_rank_interval": (
            [float(s2[true_rank]) if true_rank < k else 0.0, float(s2[true_rank - 1])] if true_rank <= k else None
        ),
        "rank_at_lam_rel": {f"{lam:g}": rank_rule(sigma, lam) for lam in LAM_REL_TABLE},
    }


def library_check(w: Tensor, x: Tensor, sigma: Tensor) -> dict[str, Any]:
    """The library's sRSPD entry point with an all-zero retained set must give the same ranks."""
    from rspd.core import erased_component

    out: dict[str, Any] = {"ran": False}
    try:
        y = torch.zeros(1, w.shape[1], dtype=torch.float64)
        ranks = {}
        for lam in (1e-2, 1e-4, 1e-6):
            comp = erased_component(w.double(), x.double(), y, mu=1.0, lam_rel=lam)
            ranks[f"{lam:g}"] = {"entry_point": int(comp.info["rank"]), "coala": rank_rule(sigma, lam)}
            out["solver"], out["ridge_delta"] = str(comp.info["solver"]), float(comp.info["ridge_delta"])
        out.update(ran=True, ranks=ranks, agree=all(v["entry_point"] == v["coala"] for v in ranks.values()))
    except Exception as e:  # reported, not hidden: the check is then stated as not run
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def component_model(w: Tensor, seed: int) -> ComponentModel:
    """A component model around the toy target; its trained parts are never used here."""
    target = toy.ToyTarget(w)
    target.eval()
    target.requires_grad_(False)
    config = toy.make_config(
        recipe="tms", seed=seed, steps=1, C=toy.D, feature_probability=0.02, batch_size=8,
        importance_coeff=1e-5, lr=1e-3,
    )  # fmt: skip
    model = ComponentModel(
        target_model=target,
        run_batch=run_batch_passthrough,
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config,
        sigmoid_type=config.sigmoid_type,
    )
    model.eval()
    model.requires_grad_(False)
    return model


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(args.threads)
    results: dict[str, Any] = {
        "meta": {
            "method": "closed-form sRSPD with no retained set = COALA on W over X (rspd.core.fit_coala)",
            "rspd_repository": "https://github.com/ThatE10/rspd",
            "rspd_commit": RSPD_COMMIT,
            "n_fit": args.n_fit,
            "p": args.p,
            "lam_rel_table": LAM_REL_TABLE,
            "rounding_floor": ROUNDING_FLOOR,
            "metric_groups": args.n_metric_groups,
            "inputs_per_group": args.batch_size,
        },
        "conditions": {},
    }
    random_modes = ("unmasked", "zero_masked", "stoch_masked", "adversarial")
    for name, (matrix_noise, input_noise) in CONDITIONS.items():
        cond: dict[str, Any] = {"matrix_noise": matrix_noise, "input_noise": input_noise, "seeds": {}}
        for seed in args.seeds:
            w, w_clean, noise, _u_true, v_true = toy.build_weight(seed, matrix_noise)
            x = fit_inputs(v_true, args.p, seed, args.n_fit, input_noise)
            u, b, sigma = coala(w, x)
            entry: dict[str, Any] = spectrum_summary(sigma, toy.RANK)
            entry["library_check"] = library_check(w, x, sigma)
            if name == "clean":
                entry["sample_sizes"] = {}
                for n in args.sample_sizes:
                    _, _, sig_n = coala(w, fit_inputs(v_true, args.p, seed, n, input_noise))
                    s = spectrum_summary(sig_n, toy.RANK)
                    entry["sample_sizes"][str(n)] = {k: s[k] for k in s if k != "s2_rel"}
            if seed in args.metric_seeds or name == "clean":
                model = component_model(w, seed)
                groups = toy.eval_groups(v_true, args.p, seed, args.n_metric_groups, args.batch_size, input_noise)
                torch.manual_seed(60_000 + seed)
                ranks = sorted(
                    {*FIXED_RANKS, entry["effective_rank_rule"], *(rank_rule(sigma, lam) for lam in LAM_REL_FOR_METRICS)}
                )
                entry["metrics"] = {}
                for r in ranks:
                    if r < 1:
                        continue
                    a_r, b_r = u[:, :r].float(), b[:r].float()
                    with given_components(model, {toy.MODULE: (a_r, b_r)}):
                        m = toy.measure(
                            model, groups, zero_ci=True, modes=random_modes, n_stoch_samples=args.n_stoch_samples,
                            n_pgd_restarts=1, per_datapoint_adversary=False,
                        )  # fmt: skip
                    if matrix_noise > 0:
                        m["noise_recovery"] = toy.noise_recovery(
                            w, a_r @ b_r, w_clean, noise, v_true, toy.clean_inputs(v_true, args.p, seed)
                        )
                    entry["metrics"][str(r)] = m
                print(f"{name}, seed {seed}: rank above floor {entry['rank_above_rounding_floor']}, "
                      f"interval for 300 {entry['true_rank_interval']}, metrics at {ranks}", flush=True)  # fmt: skip
            cond["seeds"][str(seed)] = entry
        results["conditions"][name] = cond
        Path(args.out).write_text(json.dumps(results))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--metric-seeds", type=int, nargs="*", default=[0],
                    help="seeds that receive the grid and leakage metrics under noise (clean: all seeds)")  # fmt: skip
    ap.add_argument("--n-fit", type=int, default=10_240)
    ap.add_argument("--sample-sizes", type=int, nargs="*", default=[256, 1024, 10_240])
    ap.add_argument("--p", type=float, default=0.02)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--n-metric-groups", type=int, default=3)
    ap.add_argument("--n-stoch-samples", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
