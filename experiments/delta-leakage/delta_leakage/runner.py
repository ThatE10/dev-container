"""Run the grid over groups of microbatches until the estimates have converged."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from delta_leakage import masked_eval as me
from delta_leakage.leakage import LeakageAccumulator
from param_decomp.configs import PGDConfig, SamplingType
from param_decomp.models.batch_and_loss_fns import ReconstructionLoss
from param_decomp.models.component_model import ComponentModel


def converged(
    summary: dict[str, dict[str, dict[str, float]]],
    metric: str,
    rel_tol: float,
    abs_floor: float,
) -> tuple[bool, dict[str, float]]:
    """Whether every cell's standard error is small against its distance from the target.

    A cell passes when ``sem <= max(rel_tol * |mean - target_mean|, abs_floor)``. Returns the
    verdict and, per failing cell, the ratio of its standard error to its allowance.
    """
    target = summary["target"][metric]["mean"]
    failing: dict[str, float] = {}
    for cell, vals in summary.items():
        if metric not in vals:
            continue
        sem = vals[metric]["sem"]
        allowance = max(rel_tol * abs(vals[metric]["mean"] - target), abs_floor)
        if math.isnan(sem) or sem > allowance:
            undefined = math.isnan(sem) or allowance == 0
            failing[cell] = float("inf") if undefined else sem / allowance
    return (not failing), failing


def run_until_converged(
    model: ComponentModel,
    groups: Iterator[Sequence[Any]],
    *,
    prepare: me.PrepareFn,
    score_fn: me.ScoreFn,
    reconstruction_loss: ReconstructionLoss,
    sampling: SamplingType,
    pgd_config: PGDConfig | None,
    metric: str,
    min_groups: int,
    max_groups: int,
    rel_tol: float = 0.01,
    abs_floor: float = 0.002,
    autocast: Callable[[], Any] | None = None,
    checkpoint_path: Path | None = None,
    log: Callable[[str], None] = print,
    **grid_kwargs: Any,
) -> dict[str, Any]:
    """Evaluate groups until ``converged`` holds (after ``min_groups``) or ``max_groups`` is hit.

    The leakage sums accumulate over the same inputs. After every group the running summary is
    written to ``checkpoint_path`` so that an interrupted job keeps what it measured.
    """
    weight_deltas = {k: v.detach() for k, v in model.calc_weight_deltas().items()}
    leak = LeakageAccumulator(model)
    stats = me.GridStats()
    ok, failing = False, {}
    t0 = time.time()
    out: dict[str, Any] = {}
    for i, group in enumerate(groups):
        if i >= max_groups:
            break
        ctx = autocast() if autocast is not None else torch.autocast("cpu", enabled=False)
        with torch.no_grad(), ctx:
            res = me.evaluate_group(
                model, group, prepare=prepare, weight_deltas=weight_deltas, score_fn=score_fn,
                reconstruction_loss=reconstruction_loss, sampling=sampling,
                pgd_config=pgd_config, on_prepared=lambda p: leak.update(p.inputs),
                **grid_kwargs,
            )  # fmt: skip
        stats.add(res)
        summary = stats.summary()
        ok, failing = converged(summary, metric, rel_tol, abs_floor)
        out = {
            "grid": summary,
            "per_group": stats.groups,
            "leakage": leak.compute(),
            "n_groups": len(stats.groups),
            "converged": ok,
            "not_converged_cells": failing,
            "criterion": {"metric": metric, "rel_tol": rel_tol, "abs_floor": abs_floor,
                          "min_groups": min_groups, "max_groups": max_groups},
            "seconds": time.time() - t0,
        }  # fmt: skip
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps(out, indent=1))
        worst = max(failing.items(), key=lambda kv: kv[1], default=("-", 0.0))
        log(
            f"[group {i + 1}] target {metric} {summary['target'][metric]['mean']:.4f}; "
            f"{len(failing)} cell(s) above tolerance (worst {worst[0]} x{worst[1]:.1f}); "
            f"{time.time() - t0:.0f}s"
        )
        if ok and len(stats.groups) >= min_groups:
            break
    return out
