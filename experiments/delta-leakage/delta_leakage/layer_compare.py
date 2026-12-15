"""Leakage of the VPD parameter components against the closed-form sRSPD (COALA), per matrix,
on the 4-layer language model.

For every decomposed matrix ``W`` of the chosen transformer layers, with ``X`` the held-out
inputs to that matrix (one row per token position):

* VPD: ``E_comp = ||(sum_c A_c B_c) X - W X||^2 / ||W X||^2`` (all components on, delta removed),
  ``E_delta``, the cross term, the number of alive components and the rank of the component sum.
* Closed-form sRSPD with no retained set (COALA): the rank-``r`` components ``U_r U_r^T W`` with
  ``U_r`` the leading left singular vectors of ``W X_fit^T``; its leakage on separate evaluation
  inputs for every ``r``, the rank at which it equals VPD's leakage, and its leakage at VPD's
  own rank budget.
* The model's cross-entropy with the chosen matrices replaced by each set of components (delta
  removed), against the unmodified model.

Only Gram matrices of the inputs are accumulated (``d_in x d_in`` per matrix), so the script
runs on a processor. ``||M X^T||^2 = tr(M G M^T)`` with ``G = X^T X``.

    python -m delta_leakage.layer_compare --decomp-dir D --target-dir T --layers 1 \
        --data parquet:/path/val-00000-of-00012.parquet --out OUT
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from delta_leakage import masked_eval as me
from delta_leakage.random_baseline import given_components
from delta_leakage.real_eval import group_iterator, load_decomposition
from param_decomp.models.component_model import ComponentModel

LAM_REL = [1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]


def layer_of(name: str) -> int | None:
    """The transformer layer index in a module path such as ``h.1.mlp.c_fc``."""
    m = re.search(r"(?:^|\.)(?:h|layers|blocks)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def parquet_batches(path: str, microbatch: int, n_ctx: int, skip_rows: int = 0) -> Iterator[Tensor]:
    """Token batches from one parquet shard of the tokenised dataset, in file order."""
    import pyarrow.parquet as pq

    rows: list[list[int]] = []
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["input_ids"]):
        for ids in batch.column("input_ids").to_pylist():
            seen += 1
            if seen <= skip_rows or len(ids) < n_ctx:
                continue
            rows.append(ids[:n_ctx])
            if len(rows) == microbatch:
                yield torch.tensor(rows, dtype=torch.long)
                rows = []


class Grams:
    """Per-module Gram matrix of the inputs, ``G = sum_positions x x^T``, in float64."""

    def __init__(self, names: list[str]) -> None:
        self.g: dict[str, Tensor] = {}
        self.names = names
        self.n = 0

    def update(self, inputs: dict[str, Tensor]) -> None:
        for name in self.names:
            x = inputs[name].detach().reshape(-1, inputs[name].shape[-1]).double().cpu()
            g = x.T @ x
            self.g[name] = self.g[name] + g if name in self.g else g
        self.n += x.shape[0]  # token positions (the same for every module)


def quad(m: Tensor, g: Tensor) -> float:
    """``tr(M G M^T) = ||M X^T||_F^2``."""
    return float(((m @ g) * m).sum())


def coala_from_gram(w: Tensor, g_fit: Tensor) -> tuple[Tensor, Tensor]:
    """``(U, sigma^2)`` of the response ``W X_fit^T``, from ``W G_fit W^T`` (descending)."""
    m = w @ g_fit @ w.T
    evals, evecs = torch.linalg.eigh((m + m.T) / 2)
    order = torch.argsort(evals, descending=True)
    return evecs[:, order], evals[order].clamp_min(0)


def matrix_report(w: Tensor, s: Tensor, g_fit: Tensor, g_eval: Tensor, n_alive: int, c: int) -> tuple[dict[str, Any], Tensor, Tensor]:
    """Leakage of the VPD component sum ``s`` and of COALA at every rank, for one matrix."""
    w, s = w.double().cpu(), s.double().cpu()
    delta = w - s
    dmin = min(w.shape)
    den_fit, den_eval = quad(w, g_fit), quad(w, g_eval)
    vpd = {
        "E_comp_eval": quad(delta, g_eval) / den_eval,
        "E_delta_eval": quad(s, g_eval) / den_eval,
        "E_comp_fit": quad(delta, g_fit) / den_fit,
        "delta_frob_ratio": float(delta.pow(2).sum() / w.pow(2).sum()),
        "n_alive": n_alive,
        "C": c,
        "component_sum_rank": int(torch.linalg.matrix_rank(s, rtol=1e-6)),
    }
    vpd["cross_eval"] = 1 - vpd["E_comp_eval"] - vpd["E_delta_eval"]

    u, s2 = coala_from_gram(w, g_fit)
    k = min(dmin, int((s2 > 0).sum()))
    # evaluation leakage of the rank-r surrogate for every r: 1 - sum_{j<=r} u_j^T (W G_eval W^T) u_j / tr
    m_eval = w @ g_eval @ w.T
    captured = ((u.T @ m_eval) * u.T).sum(1)[:dmin]
    eval_curve = (1 - torch.cumsum(captured, 0) / den_eval).clamp_min(0)  # index r-1 -> leakage at rank r
    fit_curve = (1 - torch.cumsum(s2[:dmin], 0) / s2.sum()).clamp_min(0)

    def at(curve: Tensor, r: int) -> float:
        return 1.0 if r <= 0 else float(curve[min(r, dmin) - 1])

    below = (eval_curve <= vpd["E_comp_eval"]).nonzero()
    r_match = int(below[0]) + 1 if len(below) else None
    budget = min(n_alive, dmin)
    rank_points = sorted({1, *[max(1, round(dmin * f)) for f in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]})
    s2_rel = s2[:dmin] / s2[0]
    coala = {
        "d_out": w.shape[0], "d_in": w.shape[1], "max_rank": dmin, "response_rank_positive": k,
        "rank_matching_vpd_leakage": r_match,
        "rank_budget_alive": budget,
        "E_comp_eval_at_alive_budget": at(eval_curve, budget),
        "E_comp_eval_at_vpd_sum_rank": at(eval_curve, vpd["component_sum_rank"]),
        "E_comp_eval_by_rank": {str(r): at(eval_curve, r) for r in rank_points},
        "E_comp_fit_by_rank": {str(r): at(fit_curve, r) for r in rank_points},
        "rank_at_lam_rel": {f"{lam:g}": int((s2_rel > lam).sum()) for lam in LAM_REL},
        "E_comp_eval_at_lam_rel": {f"{lam:g}": at(eval_curve, int((s2_rel > lam).sum())) for lam in LAM_REL},
    }  # fmt: skip
    return {"vpd": vpd, "coala": coala}, u, s2


@torch.no_grad()
def cross_entropy(model: ComponentModel, prepare: me.PrepareFn, batches: list[Tensor], names: list[str] | None,
                  weight_deltas: dict[str, Tensor] | None) -> dict[str, float]:  # fmt: skip
    """Cross-entropy and KL to the target with the components of ``names`` in place of their
    matrices (all masks 1, delta removed); ``names=None`` gives the unmodified model."""
    ce = kl = n = 0.0
    for mb in batches:
        p = prepare(mb)
        if names is None:
            out = p.target_out
        else:
            ones = {k: torch.ones_like(p.ci[k]) for k in names}
            out = model(p.batch, mask_infos=me.fixed_mask_infos(ones, {k: weight_deltas[k] for k in names}, "zero"))
        sc = me.lm_score(out, p.target_out, p.batch)
        ce, kl, n = ce + sc["ce"][0], kl + sc["kl"][0], n + sc["ce"][1]
    return {"ce": ce / n, "kl": kl / n, "tokens": n}


def compare(model: ComponentModel, sampling: str, fit: list[Tensor], evals: list[Tensor], names: list[str],
            alive_threshold: float, log=print) -> dict[str, Any]:  # fmt: skip
    prepare = me.make_prepare(model, sampling)
    g_fit, g_eval = Grams(names), Grams(names)
    fired = {n: torch.zeros(model.module_to_c[n], dtype=torch.bool) for n in names}
    t0 = time.time()
    with torch.no_grad():
        for mb in fit:
            g_fit.update(prepare(mb).inputs)
        for mb in evals:
            p = prepare(mb)
            g_eval.update(p.inputs)
            for n in names:
                fired[n] |= (p.ci[n] > alive_threshold).reshape(-1, p.ci[n].shape[-1]).any(0).cpu()
    log(f"[grams] {g_fit.n} fit positions, {g_eval.n} evaluation positions, {time.time() - t0:.0f}s")

    weight_deltas = {k: v.detach() for k, v in model.calc_weight_deltas().items()}
    out: dict[str, Any] = {"matrices": {}, "fit_positions": g_fit.n, "eval_positions": g_eval.n}
    factors_match: dict[str, tuple[Tensor, Tensor]] = {}
    factors_budget: dict[str, tuple[Tensor, Tensor]] = {}
    for n in names:
        w = model.target_weight(n).detach()
        comp = model.components[n]
        rep, u, _ = matrix_report(w, comp.weight.detach(), g_fit.g[n], g_eval.g[n], int(fired[n].sum()), comp.V.shape[1])
        out["matrices"][n] = rep
        w64 = w.double().cpu()
        cap = min(comp.V.shape[1], *w.shape)
        r_match = rep["coala"]["rank_matching_vpd_leakage"] or cap
        for r, store in ((min(r_match, cap), factors_match), (min(rep["coala"]["rank_budget_alive"], cap), factors_budget)):
            a = u[:, :r]
            store[n] = (a.to(w), (a.T @ w64).to(w))
        v, c = rep["vpd"], rep["coala"]
        log(f"[matrix] {n}: VPD E_comp {v['E_comp_eval']:.4g} (alive {v['n_alive']}/{v['C']}, sum rank "
            f"{v['component_sum_rank']}/{c['max_rank']}); closed form reaches it at rank {c['rank_matching_vpd_leakage']}, "
            f"and has {c['E_comp_eval_at_alive_budget']:.4g} at rank {c['rank_budget_alive']}")  # fmt: skip

    # ---- the model's loss with the chosen matrices replaced (delta removed) ----
    loss: dict[str, Any] = {"target": cross_entropy(model, prepare, evals, None, None)}
    loss["vpd_components"] = cross_entropy(model, prepare, evals, names, weight_deltas)
    for label, factors in (("closed_form_at_rank_matching_vpd_leakage", factors_match),
                           ("closed_form_at_alive_budget", factors_budget)):  # fmt: skip
        with given_components(model, factors) as used:
            wd = {k: v.detach() for k, v in model.calc_weight_deltas().items()}
            loss[label] = {**cross_entropy(model, prepare, evals, names, wd), "ranks": used}
    out["loss_with_matrices_replaced"] = loss
    log(f"[loss] {json.dumps({k: round(v['ce'], 5) for k, v in loss.items()})}")

    ms = out["matrices"].values()
    out["verdict"] = {
        "matrices": len(names),
        "closed_form_reaches_vpd_leakage_below_vpd_sum_rank": sum(
            1 for m in ms if m["coala"]["rank_matching_vpd_leakage"] is not None
            and m["coala"]["rank_matching_vpd_leakage"] < m["vpd"]["component_sum_rank"]),
        "closed_form_lower_leakage_at_alive_budget": sum(
            1 for m in ms if m["coala"]["E_comp_eval_at_alive_budget"] < m["vpd"]["E_comp_eval"]),
        "closed_form_lower_cross_entropy_at_alive_budget":
            loss["closed_form_at_alive_budget"]["ce"] < loss["vpd_components"]["ce"],
    }  # fmt: skip
    return out


def emit(results: dict[str, Any]) -> None:
    """Print the results as gzip+base64 lines between markers, so they can be read from a job log."""
    blob = base64.b64encode(gzip.compress(json.dumps(results).encode())).decode()
    print("[[RESULTS-BEGIN]]")
    for i in range(0, len(blob), 3000):
        print(f"R64 {blob[i : i + 3000]}")
    print("[[RESULTS-END]]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--decomp-dir", required=True, type=Path)
    ap.add_argument("--target-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--layers", default="1", help="transformer layer indices separated by commas, or 'all'")
    ap.add_argument("--data", default="stream",
                    help="'stream' (upstream's loader) or 'parquet:<file>' (one shard of the tokenised dataset)")  # fmt: skip
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--fit-batches", type=int, default=12)
    ap.add_argument("--eval-batches", type=int, default=12)
    ap.add_argument("--alive-threshold", type=float, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    model, config, files = load_decomposition(args.decomp_dir, args.target_dir)
    model.to(args.device)
    print(f"[load] {json.dumps(files)}", flush=True)
    layers = None if args.layers == "all" else {int(x) for x in args.layers.split(",")}
    names = [n for n in model.module_to_c if layers is None or layer_of(n) in layers]
    print(f"[modules] all: {list(model.module_to_c)}\n[modules] chosen: {names}", flush=True)
    assert names, "no decomposed matrix in the chosen layers"

    n_ctx = config.task_config.max_seq_len
    if args.data.startswith("parquet:"):
        stream: Iterator[Tensor] = parquet_batches(args.data.split(":", 1)[1], args.microbatch, n_ctx)
    else:
        stream = (g[0] for g in group_iterator(config, args.microbatch, args.microbatch, "cpu"))
    batches = [next(stream).to(args.device) for _ in range(args.fit_batches + args.eval_batches)]
    fit, evals = batches[: args.fit_batches], batches[args.fit_batches :]
    threshold = config.ci_alive_threshold if args.alive_threshold is None else args.alive_threshold

    results = compare(model, config.sampling, fit, evals, names, threshold)
    results["meta"] = {
        "files": files, "layers": args.layers, "modules": names, "data": args.data.split(":")[0],
        "microbatch": args.microbatch, "seq_len": n_ctx, "fit_batches": args.fit_batches,
        "eval_batches": args.eval_batches, "alive_threshold": threshold, "device": args.device,
        "autocast": False,
    }  # fmt: skip
    (args.out / "layer_compare.json").write_text(json.dumps(results, indent=1))
    print(f"[verdict] {json.dumps(results['verdict'])}", flush=True)
    emit(results)


if __name__ == "__main__":
    main()
