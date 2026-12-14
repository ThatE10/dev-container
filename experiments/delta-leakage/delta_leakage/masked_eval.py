"""Masked evaluation of a decomposed model with an explicit policy for the delta component.

Adapted from goodfire-ai/param-decomp, tag ``vpd-paper`` (commit 74146b5, MIT licence); the
unmodified originals are in ``../upstream``:

* ``calc_stochastic_component_mask_info``  <- ``param_decomp/utils/component_utils.py``
* the fixed-mask cells and the two scores  <- ``param_decomp/metrics/ce_and_kl_losses.py``
* the adversarial mask optimisation        <- ``param_decomp/metrics/pgd_utils.py``

What differs from upstream:

1. **Delta policy.** The decomposition is ``W = sum_c A_c B_c + Delta``. Upstream gives Delta no
   causal importance: its mask is U(0,1) under stochastic masking, one more adversarial source
   under the adversary, and absent (0) in every fixed-mask evaluation. Here each cell takes a
   policy: ``"zero"`` (Delta removed), ``"one"`` (Delta always present, i.e. a causal importance
   of 1) or ``"default"`` (the upstream behaviour).
2. **A score under the adversary.** Upstream's adversarial metric returns only the reconstruction
   loss it optimises. Here the final adversarial output is also scored (cross-entropy for a
   language model), with the adversary's objective left as upstream has it.
3. **Microbatches.** The adversarial sources of scope ``shared_across_batch`` are shared across a
   group of microbatches with the gradient summed over them before each sign step, which is the
   same update as upstream's single-batch step (the sign of a mean equals the sign of a sum) but
   does not need the whole group in memory at once.
4. Single process only: upstream's ``all_reduce`` / ``broadcast_tensor`` calls are dropped.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import einops
import torch
import torch.nn.functional as F
from torch import Tensor

from param_decomp.configs import PGDConfig, SamplingType
from param_decomp.models.batch_and_loss_fns import ReconstructionLoss
from param_decomp.models.component_model import ComponentModel
from param_decomp.models.components import (
    ComponentsMaskInfo,
    RoutingMasks,
    WeightDeltaAndMask,
    make_mask_infos,
)
from param_decomp.routing import AllLayersRouter, Router
from param_decomp.utils.general_utils import calc_kl_divergence_lm

DeltaPolicy = Literal["zero", "one", "default"]
FixedDeltaPolicy = Literal["zero", "one"]

FIXED_MODES = ("unmasked", "ci_masked", "rounded_masked", "random_masked", "zero_masked")
ALL_MODES = (*FIXED_MODES, "stoch_masked", "adversarial")

#: name -> (numerator, denominator); a metric is the ratio of the summed parts.
Score = dict[str, tuple[float, float]]
ScoreFn = Callable[[Tensor, Tensor, Any], Score]


# --------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------


def lm_score(out: Tensor, target_out: Tensor, batch: Tensor) -> Score:
    """Next-token cross-entropy against the data and KL to the target model's logits.

    Same definitions as upstream ``CEandKLLosses``: the first label of every sequence is ignored,
    so the cross-entropy is a mean over ``batch * (seq_len - 1)`` positions; the KL is a mean over
    all ``batch * seq_len`` positions.
    """
    assert batch.ndim == 2, "Batch must be 2D (batch, seq_len)"
    labels = batch.clone()
    labels[:, 0] = -100
    flat_labels = labels.flatten()
    flat_logits = einops.rearrange(out.float(), "b seq_len vocab -> (b seq_len) vocab")
    ce = F.cross_entropy(flat_logits[:-1], flat_labels[1:], ignore_index=-100).item()
    n_valid = batch.shape[0] * (batch.shape[1] - 1)
    kl = calc_kl_divergence_lm(pred=out.float(), target=target_out.float()).item()
    n_pos = batch.shape[0] * batch.shape[1]
    return {"ce": (ce * n_valid, n_valid), "kl": (kl * n_pos, n_pos)}


def mse_score(out: Tensor, target_out: Tensor, batch: Any) -> Score:  # noqa: ARG001
    """Squared error against the target output, per element and relative to ``||target||^2``."""
    err = ((out.float() - target_out.float()) ** 2).sum().item()
    return {
        "rel_mse": (err, (target_out.float() ** 2).sum().item()),
        "mse": (err, float(target_out.numel())),
    }


class ScoreSum:
    """Sums the numerators and denominators of scores; ``ratios()`` gives the metrics."""

    def __init__(self) -> None:
        self.parts: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    def add(self, score: Score) -> None:
        for name, (num, den) in score.items():
            self.parts[name][0] += num
            self.parts[name][1] += den

    def ratios(self) -> dict[str, float]:
        return {name: num / den for name, (num, den) in self.parts.items()}


# --------------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------------


def _delta_masks(
    weight_deltas: dict[str, Tensor],
    leading_dims: torch.Size | tuple[int, ...],
    value: float,
    like: Tensor,
) -> dict[str, WeightDeltaAndMask]:
    return {
        name: (wd, torch.full(tuple(leading_dims), value, device=like.device, dtype=like.dtype))
        for name, wd in weight_deltas.items()
    }


def fixed_mask_infos(
    component_masks: dict[str, Tensor],
    weight_deltas: dict[str, Tensor],
    delta_policy: FixedDeltaPolicy,
) -> dict[str, ComponentsMaskInfo]:
    """Mask infos for given component masks, with the delta removed or fully present."""
    sample = next(iter(component_masks.values()))
    match delta_policy:
        case "zero":
            deltas = None  # identical to a delta mask of 0, as in upstream's fixed-mask cells
        case "one":
            deltas = _delta_masks(weight_deltas, sample.shape[:-1], 1.0, sample)
    return make_mask_infos(component_masks, weight_deltas_and_masks=deltas)


def calc_stochastic_component_mask_info(
    causal_importances: dict[str, Tensor],
    component_mask_sampling: SamplingType,
    weight_deltas: dict[str, Tensor] | None,
    router: Router,
    delta_policy: DeltaPolicy = "default",
) -> dict[str, ComponentsMaskInfo]:
    """Upstream's stochastic mask sampling, plus ``delta_policy``.

    Component masks are ``ci + (1 - ci) * source`` with ``source`` uniform (or Bernoulli). With
    policy ``"default"`` the delta mask is U(0,1) and the random numbers are drawn in upstream's
    order, so the result equals upstream's for the same generator state.
    """
    ci_sample = next(iter(causal_importances.values()))
    leading_dims = ci_sample.shape[:-1]
    device = ci_sample.device
    dtype = ci_sample.dtype

    component_masks: dict[str, Tensor] = {}
    for layer, ci in causal_importances.items():
        match component_mask_sampling:
            case "binomial":
                stochastic_source = torch.randint(0, 2, ci.shape, device=device).float()
            case "continuous":
                stochastic_source = torch.rand_like(ci)
        component_masks[layer] = ci + (1 - ci) * stochastic_source

    weight_deltas_and_masks: dict[str, WeightDeltaAndMask] | None = None
    if weight_deltas is not None:
        match delta_policy:
            case "default":
                weight_deltas_and_masks = {
                    layer: (
                        weight_deltas[layer],
                        torch.rand(leading_dims, device=device, dtype=dtype),
                    )
                    for layer in causal_importances
                }
            case "one":
                weight_deltas_and_masks = _delta_masks(
                    {layer: weight_deltas[layer] for layer in causal_importances},
                    leading_dims,
                    1.0,
                    ci_sample,
                )
            case "zero":
                weight_deltas_and_masks = None

    routing_masks = router.get_masks(
        module_names=list(causal_importances.keys()),
        mask_shape=leading_dims,
    )
    return make_mask_infos(
        component_masks=component_masks,
        weight_deltas_and_masks=weight_deltas_and_masks,
        routing_masks=routing_masks,
    )


# --------------------------------------------------------------------------------------------
# Adversarial masks (projected sign-gradient ascent on the mask sources)
# --------------------------------------------------------------------------------------------


def get_pgd_init_tensor(init: str, shape: tuple[int, ...], device: torch.device | str) -> Tensor:
    match init:
        case "random":
            return torch.rand(shape, device=device)
        case "ones":
            return torch.ones(shape, device=device)
        case "zeroes":
            return torch.zeros(shape, device=device)
    raise ValueError(f"unknown PGD init {init!r}")


def init_adv_sources(
    model: ComponentModel,
    batch_dims: tuple[int, ...],
    device: torch.device | str,
    with_delta_slot: bool,
    pgd_config: PGDConfig,
) -> dict[str, Tensor]:
    """One source per component, plus a last slot for the delta when the adversary controls it."""
    adv_sources: dict[str, Tensor] = {}
    for module_name in model.target_module_paths:
        module_c = model.module_to_c[module_name]
        mask_c = module_c + 1 if with_delta_slot else module_c
        match pgd_config.mask_scope:
            case "unique_per_datapoint":
                shape = (*batch_dims, mask_c)
            case "shared_across_batch":
                shape = (*[1 for _ in batch_dims], mask_c)
        adv_sources[module_name] = get_pgd_init_tensor(
            pgd_config.init, shape, device
        ).requires_grad_(True)
    return adv_sources


def interpolate_pgd_mask(
    ci: dict[str, Tensor], adv_sources_components: dict[str, Tensor]
) -> dict[str, Tensor]:
    """``mask = ci + (1 - ci) * source`` (upstream's interpolation)."""
    component_masks: dict[str, Tensor] = {}
    for module_name in ci:
        adv_source = adv_sources_components[module_name]
        assert ci[module_name].shape[-1] == adv_source.shape[-1]
        component_masks[module_name] = ci[module_name] + (1 - ci[module_name]) * adv_source
    return component_masks


def construct_adv_mask_infos(
    adv_sources: dict[str, Tensor],
    ci: dict[str, Tensor],
    weight_deltas: dict[str, Tensor],
    routing_masks: RoutingMasks,
    batch_dims: tuple[int, ...],
    delta_policy: DeltaPolicy,
) -> dict[str, ComponentsMaskInfo]:
    expanded = {k: v.expand(*batch_dims, -1) for k, v in adv_sources.items()}
    sample = next(iter(ci.values()))
    match delta_policy:
        case "default":  # the adversary's last source is the delta mask, used raw
            deltas = {k: (weight_deltas[k], expanded[k][..., -1]) for k in expanded}
            sources_components = {k: v[..., :-1] for k, v in expanded.items()}
        case "one":
            deltas = _delta_masks({k: weight_deltas[k] for k in expanded}, batch_dims, 1.0, sample)
            sources_components = expanded
        case "zero":
            deltas = None
            sources_components = expanded
    return make_mask_infos(
        component_masks=interpolate_pgd_mask(ci, sources_components),
        weight_deltas_and_masks=deltas,
        routing_masks=routing_masks,
    )


@dataclass
class Prepared:
    """A microbatch with what every masked forward needs."""

    batch: Any
    target_out: Tensor
    ci: dict[str, Tensor]
    """Lower-leaky causal importances, shape (*batch_dims, C) per module."""
    inputs: dict[str, Tensor]
    """Inputs of each decomposed matrix in the target model's forward pass."""


PrepareFn = Callable[[Any], Prepared]


def make_prepare(
    model: ComponentModel,
    sampling: SamplingType,
    zero_ci: bool = False,
) -> PrepareFn:
    """Target forward (inputs cached) and causal importances, without gradients.

    ``zero_ci`` replaces the causal importances by zeros, for components that have no trained
    importance function (the random baseline).
    """

    def prepare(batch: Any) -> Prepared:
        with torch.no_grad():
            target_output = model(batch, cache_type="input")
            if zero_ci:
                ci = {}
                for name in model.target_module_paths:
                    x = target_output.cache[name]
                    assert x.is_floating_point(), f"{name}: token inputs are not supported"
                    ci[name] = torch.zeros(
                        *x.shape[:-1], model.module_to_c[name], device=x.device, dtype=x.dtype
                    )
            else:
                ci = model.calc_causal_importances(
                    pre_weight_acts=target_output.cache,
                    sampling=sampling,
                    detach_inputs=False,
                ).lower_leaky
        return Prepared(
            batch=batch, target_out=target_output.output, ci=ci, inputs=target_output.cache
        )

    return prepare


@dataclass
class PGDOutcome:
    scores: dict[str, float]
    recon_loss: float
    """The adversary's objective at its final sources (sum over the group / count)."""


def run_pgd(
    model: ComponentModel,
    microbatches: Sequence[Any],
    prepare: PrepareFn,
    weight_deltas: dict[str, Tensor],
    pgd_config: PGDConfig,
    reconstruction_loss: ReconstructionLoss,
    score_fn: ScoreFn,
    delta_policy: DeltaPolicy,
    router: Router | None = None,
) -> PGDOutcome:
    """Optimise the mask sources against ``reconstruction_loss`` over a group of microbatches.

    Scope ``shared_across_batch``: one set of sources for the whole group; each step sums the
    gradient over the microbatches, then moves the sources by ``step_size * sign(gradient)`` and
    clamps to [0, 1]. Scope ``unique_per_datapoint``: every microbatch has its own sources.
    Returns the scores and the objective at the final sources.
    """
    router = router or AllLayersRouter()
    shared = pgd_config.mask_scope == "shared_across_batch"
    with_delta_slot = delta_policy == "default"

    first = prepare(microbatches[0])
    device = first.target_out.device
    batch_dims = tuple(next(iter(first.ci.values())).shape[:-1])
    del first

    def new_sources(dims: tuple[int, ...]) -> dict[str, Tensor]:
        return init_adv_sources(model, dims, device, with_delta_slot, pgd_config)

    sources_list: list[dict[str, Tensor]]
    if shared:
        sources_list = [new_sources(batch_dims)] * len(microbatches)
    else:
        sources_list = []
        for mb in microbatches:
            p = prepare(mb)
            sources_list.append(new_sources(tuple(next(iter(p.ci.values())).shape[:-1])))
            del p

    def forward(p: Prepared, sources: dict[str, Tensor]) -> tuple[Tensor, Tensor, int]:
        dims = tuple(next(iter(p.ci.values())).shape[:-1])
        routing_masks = router.get_masks(module_names=model.target_module_paths, mask_shape=dims)
        mask_infos = construct_adv_mask_infos(
            sources, p.ci, weight_deltas, routing_masks, dims, delta_policy
        )
        out = model(p.batch, mask_infos=mask_infos)
        sum_loss, n_examples = reconstruction_loss(out, p.target_out)
        return out, sum_loss, n_examples

    def step(sources: dict[str, Tensor], grads: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for k in sources:
                sources[k].add_(pgd_config.step_size * grads[k].sign())
                sources[k].clamp_(0.0, 1.0)

    for _ in range(pgd_config.n_steps):
        accum: dict[str, Tensor] | None = None
        for mb, sources in zip(microbatches, sources_list, strict=True):
            p = prepare(mb)
            with torch.enable_grad():
                _, sum_loss, _ = forward(p, sources)
                grads_tuple = torch.autograd.grad(sum_loss, list(sources.values()))
            grads = {k: g.detach() for k, g in zip(sources.keys(), grads_tuple, strict=True)}
            del p, sum_loss, grads_tuple
            if shared:
                if accum is None:
                    accum = grads
                else:
                    for k in accum:
                        accum[k] += grads[k]
            else:
                step(sources, grads)
        if shared:
            assert accum is not None
            step(sources_list[0], accum)

    total = ScoreSum()
    sum_loss_total, n_total = 0.0, 0
    with torch.no_grad():
        for mb, sources in zip(microbatches, sources_list, strict=True):
            p = prepare(mb)
            out, sum_loss, n_examples = forward(p, sources)
            total.add(score_fn(out, p.target_out, p.batch))
            sum_loss_total += float(sum_loss)
            n_total += n_examples
            del p, out
    return PGDOutcome(scores=total.ratios(), recon_loss=sum_loss_total / n_total)


# --------------------------------------------------------------------------------------------
# The grid: mask mode x delta policy
# --------------------------------------------------------------------------------------------


def cell_name(mode: str, delta_policy: str) -> str:
    return f"{mode}/delta={delta_policy}"


def evaluate_group(
    model: ComponentModel,
    microbatches: Sequence[Any],
    *,
    prepare: PrepareFn,
    weight_deltas: dict[str, Tensor],
    score_fn: ScoreFn,
    reconstruction_loss: ReconstructionLoss,
    sampling: SamplingType,
    pgd_config: PGDConfig | None,
    rounding_threshold: float = 0.0,
    n_stoch_samples: int = 1,
    n_pgd_restarts: int = 1,
    modes: Sequence[str] = ALL_MODES,
    stoch_policies: Sequence[DeltaPolicy] = ("zero", "one", "default"),
    adv_policies: Sequence[DeltaPolicy] = ("zero", "one", "default"),
    on_prepared: Callable[[Prepared], None] | None = None,
) -> dict[str, dict[str, float]]:
    """Score every (mask mode, delta policy) cell on one group of microbatches.

    Fixed-mask modes take the policies ``zero`` and ``one`` (upstream evaluates them with the
    delta removed, i.e. ``zero``). The stochastic and adversarial modes also take ``default``.
    Stochastic cells average ``n_stoch_samples`` mask draws per microbatch. Adversarial cells run
    ``n_pgd_restarts`` initialisations and report the one with the highest objective; the mean
    over restarts is reported under ``<metric>_restart_mean``.

    Returns ``{cell: {metric: value}}``; the cell ``"target"`` is the unmodified target model.
    """
    unknown = set(modes) - set(ALL_MODES)
    assert not unknown, f"unknown modes {unknown}"
    router = AllLayersRouter()
    sums: dict[str, ScoreSum] = defaultdict(ScoreSum)

    with torch.no_grad():
        for mb in microbatches:
            p = prepare(mb)
            if on_prepared is not None:
                on_prepared(p)
            sums["target"].add(score_fn(p.target_out, p.target_out, p.batch))

            fixed: dict[str, dict[str, Tensor]] = {}
            if "unmasked" in modes:
                fixed["unmasked"] = {k: torch.ones_like(v) for k, v in p.ci.items()}
            if "ci_masked" in modes:
                fixed["ci_masked"] = p.ci
            if "rounded_masked" in modes:
                fixed["rounded_masked"] = {
                    k: (v > rounding_threshold).to(v.dtype) for k, v in p.ci.items()
                }
            if "random_masked" in modes:
                fixed["random_masked"] = {k: torch.rand_like(v) for k, v in p.ci.items()}
            if "zero_masked" in modes:
                fixed["zero_masked"] = {k: torch.zeros_like(v) for k, v in p.ci.items()}
            for mode, masks in fixed.items():
                for policy in ("zero", "one"):
                    out = model(p.batch, mask_infos=fixed_mask_infos(masks, weight_deltas, policy))
                    sums[cell_name(mode, policy)].add(score_fn(out, p.target_out, p.batch))

            if "stoch_masked" in modes:
                for policy in stoch_policies:
                    for _ in range(n_stoch_samples):
                        mask_infos = calc_stochastic_component_mask_info(
                            causal_importances=p.ci,
                            component_mask_sampling=sampling,
                            weight_deltas=weight_deltas,
                            router=router,
                            delta_policy=policy,
                        )
                        out = model(p.batch, mask_infos=mask_infos)
                        sums[cell_name("stoch_masked", policy)].add(
                            score_fn(out, p.target_out, p.batch)
                        )
            del p

    results: dict[str, dict[str, float]] = {cell: s.ratios() for cell, s in sums.items()}

    if "adversarial" in modes:
        assert pgd_config is not None, "the adversarial mode needs a PGD config"
        for policy in adv_policies:
            outcomes = [
                run_pgd(
                    model=model,
                    microbatches=microbatches,
                    prepare=prepare,
                    weight_deltas=weight_deltas,
                    pgd_config=pgd_config,
                    reconstruction_loss=reconstruction_loss,
                    score_fn=score_fn,
                    delta_policy=policy,
                    router=router,
                )
                for _ in range(n_pgd_restarts)
            ]
            worst = max(outcomes, key=lambda o: o.recon_loss)
            cell = dict(worst.scores)
            cell["adv_objective"] = worst.recon_loss
            for name in worst.scores:
                cell[f"{name}_restart_mean"] = sum(o.scores[name] for o in outcomes) / len(outcomes)
            cell["adv_objective_restart_mean"] = sum(o.recon_loss for o in outcomes) / len(
                outcomes
            )
            results[cell_name("adversarial", policy)] = cell

    return results


# --------------------------------------------------------------------------------------------
# Aggregation over groups
# --------------------------------------------------------------------------------------------


@dataclass
class GridStats:
    """Per-group results; the group is the unit of the standard error."""

    groups: list[dict[str, dict[str, float]]] = field(default_factory=list)

    def add(self, group_result: dict[str, dict[str, float]]) -> None:
        self.groups.append(group_result)

    def summary(self) -> dict[str, dict[str, dict[str, float]]]:
        """``{cell: {metric: {"mean", "sem", "n"}}}``; ``sem`` is NaN for a single group."""
        out: dict[str, dict[str, dict[str, float]]] = {}
        n = len(self.groups)
        for cell in self.groups[0]:
            out[cell] = {}
            for metric in self.groups[0][cell]:
                vals = [g[cell][metric] for g in self.groups]
                mean = sum(vals) / n
                if n > 1:
                    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
                    sem = math.sqrt(var / n)
                else:
                    sem = float("nan")
                out[cell][metric] = {"mean": mean, "sem": sem, "n": n}
        return out


def fraction_unrecovered(
    summary: dict[str, dict[str, dict[str, float]]], metric: str = "ce"
) -> dict[str, float]:
    """Upstream's ``ce_unrecovered``: ``(ce - ce_target) / (ce_zero_masked - ce_target)``.

    The reference is the zero-masked cell with the delta removed, as upstream.
    """
    target = summary["target"][metric]["mean"]
    zero = summary[cell_name("zero_masked", "zero")][metric]["mean"]
    return {
        cell: (vals[metric]["mean"] - target) / (zero - target)
        for cell, vals in summary.items()
        if metric in vals and cell != "target"
    }
