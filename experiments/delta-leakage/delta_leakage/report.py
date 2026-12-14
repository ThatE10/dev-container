"""Render ``results.json`` files (toy or real model) as Markdown tables.

    python -m delta_leakage.report toy  <results.json> [<results.json> ...]
    python -m delta_leakage.report real <results.json>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

MODE_LABELS = {
    "unmasked": "all components on",
    "ci_masked": "causal-importance masks",
    "rounded_masked": "rounded masks",
    "random_masked": "uniform random masks",
    "zero_masked": "all components off",
    "stoch_masked": "stochastic masks",
    "adversarial": "adversarial masks (shared across the group)",
    "adversarial_per_datapoint": "adversarial masks (per input)",
}


def fmt(x: float, sem: float | None = None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    s = f"{x:.4g}"
    if sem is not None and not math.isnan(sem):
        s += f" ± {sem:.2g}"
    return s


def grid_table(grid: dict[str, dict[str, dict[str, float]]], metric: str) -> str:
    """Rows: mask mode. Columns: the delta removed, always present, upstream's default."""
    lines = [
        "| mask mode | delta removed (mask 0) | delta present (mask 1) | upstream default |",
        "| --- | --- | --- | --- |",
    ]
    if "target" in grid and metric in grid["target"]:
        t = grid["target"][metric]
        lines.append(f"| target model (no decomposition) | {fmt(t['mean'], t['sem'])} | | |")
    for mode, label in MODE_LABELS.items():
        cells = []
        for policy in ("zero", "one", "default"):
            c = grid.get(f"{mode}/delta={policy}")
            if c is None or metric not in c:
                # fixed-mask modes: upstream evaluates them with the delta removed
                cells.append("= delta removed" if policy == "default" and f"{mode}/delta=zero" in grid
                             and mode not in ("stoch_masked", "adversarial", "adversarial_per_datapoint")
                             else "")  # fmt: skip
            else:
                cells.append(fmt(c[metric]["mean"], c[metric]["sem"]))
        if any(c and c != "= delta removed" for c in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def leakage_row(name: str, leak: dict[str, float]) -> str:
    return (
        f"| {name} | {fmt(leak['E_comp'])} | {fmt(leak['E_delta'])} | {fmt(leak['cross'])} | "
        f"{fmt(leak['delta_frob_ratio'])} |"
    )


LEAK_HEADER = (
    "| matrix | E_comp = ‖ΣA_cB_c·X − WX‖²/‖WX‖² | E_Δ = ‖ΔX − WX‖²/‖WX‖² | cross term | "
    "‖Δ‖²_F/‖W‖²_F |\n| --- | --- | --- | --- | --- |"
)


def random_table(random: dict[str, Any], metric: str) -> str:
    head = (
        "| K | E_rand = ‖Rand(1…K)X − WX‖²/‖WX‖² | ‖Δ_rand X − WX‖²/‖WX‖² | cross term | "
        f"{metric}: Rand only | {metric}: Δ_rand only | {metric}: stochastic, Δ removed | "
        f"{metric}: stochastic, Δ present | {metric}: adversarial, Δ removed | "
        f"{metric}: adversarial, Δ present |\n" + "| --- " * 10 + "|"
    )
    rows = []
    for k, r in random.items():
        g, leak = r["grid"], r.get("leakage_summary") or {
            key: {"mean": val} for key, val in r["leakage"].items()
        }

        def cell(name: str) -> str:
            c = g.get(name)
            return fmt(c[metric]["mean"], c[metric]["sem"]) if c and metric in c else ""

        rows.append(
            f"| {k} | {fmt(leak['E_comp']['mean'])} | {fmt(leak['E_delta']['mean'])} | "
            f"{fmt(leak['cross']['mean'])} | {cell('unmasked/delta=zero')} | "
            f"{cell('zero_masked/delta=one')} | {cell('stoch_masked/delta=zero')} | "
            f"{cell('stoch_masked/delta=one')} | {cell('adversarial/delta=zero')} | "
            f"{cell('adversarial/delta=one')} |"
        )
    return head + "\n" + "\n".join(rows)


def toy_report(paths: list[Path]) -> str:
    out = []
    for path in paths:
        r = json.loads(path.read_text())
        a, rec = r["args"], r["recovery"]
        out.append(
            f"### {path.parent.name} (recipe `{a['recipe']}`, seed {a['seed']}, {a['steps']} steps, "
            f"batch {a['batch_size']}, C = {a['C']}, sparsity coefficient {a['importance_coeff']})\n"
        )
        out.append(
            f"- Alive components: **{rec['n_alive']}** (true rank-1 terms: {rec['n_true_terms']}); "
            f"rank of Σ A_c B_c: {rec['component_sum_rank']}\n"
            f"- Matched cosine similarity to the true terms: mean {rec['matched_cosine_mean']:.4f}, "
            f"median {rec['matched_cosine_median']:.4f}, minimum {rec['matched_cosine_min']:.4f}; "
            f"fraction above 0.9: {rec['frac_true_terms_cos_gt_0.9']:.3f}, "
            f"above 0.99: {rec['frac_true_terms_cos_gt_0.99']:.3f}\n"
            f"- ‖Δ‖²_F/‖W‖²_F = {rec['delta_frob_ratio']:.3g}; fraction of ‖Δ‖²_F inside the span "
            f"of the inputs: {rec['delta_fraction_inside_input_span']:.3g}\n"
        )
        e = r["eval"]
        out.append(
            f"Relative squared error ‖out − Wx‖²/‖Wx‖² ({e['n_groups']} groups of "
            f"{e['inputs_per_group']} inputs; ± is the standard error across groups):\n"
        )
        out.append(grid_table(r["vpd"]["grid"], "rel_mse") + "\n")
        out.append("Leakage of each term:\n")
        out.append(LEAK_HEADER + "\n" + leakage_row("W (500 × 500)", r["vpd"]["leakage"]) + "\n")
        out.append("Random rank-1 components (causal importance 0):\n")
        out.append(random_table(r["random"], "rel_mse") + "\n")
    return "\n".join(out)


def real_report(path: Path) -> str:
    r = json.loads(path.read_text())
    m, v = r["meta"], r["vpd"]
    tokens = v["n_groups"] * m["group_sequences"] * m["seq_len"]
    out = [
        f"Groups: {v['n_groups']} × {m['group_sequences']} sequences × {m['seq_len']} tokens = "
        f"{tokens:,} tokens; converged: **{v['converged']}** (criterion {v['criterion']}).\n",
        f"Sanity gate: {m['gate']}\n",
        "Cross-entropy in nats (± standard error across groups):\n",
        grid_table(v["grid"], "ce") + "\n",
        "KL divergence to the target model's predictions:\n",
        grid_table(v["grid"], "kl") + "\n",
        "Leakage of each term, per decomposed matrix:\n",
        LEAK_HEADER,
    ]
    out += [leakage_row(name, leak) for name, leak in v["leakage"].items()]
    out.append("\nRandom rank-1 components (causal importance 0; leakage is the mean over matrices):\n")
    out.append(random_table(r["random"], "ce") + "\n")
    return "\n".join(out)


def main() -> None:
    kind, paths = sys.argv[1], [Path(p) for p in sys.argv[2:]]
    print(toy_report(paths) if kind == "toy" else real_report(paths[0]))


if __name__ == "__main__":
    main()
