"""Build the shareable toy report: one self-contained HTML page and a Markdown twin.

    python -m delta_leakage.html_report --runs <run dir> [<run dir> ...] \
        --out-html results/toy/report.html --out-md results/toy/REPORT.md \
        --status "final"

Each run directory holds the ``results.json`` and ``metrics.jsonl`` that ``delta_leakage.toy``
wrote. Every sentence of the findings is computed from those files; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any

from delta_leakage.report import toy_report

POLICIES = (("zero", "Δ removed (mask 0)"), ("one", "Δ present (mask 1)"), ("default", "upstream default"))
MODES = (
    ("unmasked", "All components on"),
    ("rounded_masked", "Rounded causal-importance masks"),
    ("ci_masked", "Causal-importance masks"),
    ("stoch_masked", "Stochastic masks"),
    ("adversarial", "Adversarial masks, shared across the group"),
    ("adversarial_per_datapoint", "Adversarial masks, per input"),
    ("random_masked", "Uniform random masks"),
    ("zero_masked", "All components off"),
)
RECIPE_NAMES = {"tms": "stochastic recipe", "adversarial": "adversarial recipe"}


# --------------------------------------------------------------------------------------
# data


def load_runs(dirs: list[Path]) -> list[dict[str, Any]]:
    runs = []
    for d in dirs:
        r = json.loads((d / "results.json").read_text())
        evals = []
        mpath = d / "metrics.jsonl"
        if mpath.exists():
            for line in mpath.read_text().splitlines():
                row = json.loads(line)
                if "l0/0.1_lin" in row:
                    evals.append(row)
        a = r["args"]
        runs.append(
            {
                "name": d.name,
                "recipe": a["recipe"],
                "seed": a["seed"],
                "steps": a["steps"],
                "group": (a["recipe"], a["steps"]),
                "r": r,
                "evals": evals,
            }
        )
    return sorted(runs, key=lambda x: (x["recipe"] != "tms", x["steps"], x["seed"]))


def cell(run: dict[str, Any], mode: str, policy: str, grid: dict | None = None) -> float | None:
    g = grid if grid is not None else run["r"]["vpd"]["grid"]
    c = g.get(f"{mode}/delta={policy}")
    return None if c is None else c["rel_mse"]["mean"]


def stats(values: list[float]) -> dict[str, float]:
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}


def group_label(group: tuple[str, int]) -> str:
    return f"{RECIPE_NAMES.get(group[0], group[0])}, {group[1]:,} steps"


def num(x: float | None) -> str:
    """Three significant figures; scientific notation below 0.001."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        mant, exp = f"{x:.2e}".split("e")
        return f"{mant} × 10^{int(exp)}"
    return f"{x:.3g}"


def num_html(x: float | None) -> str:
    s = num(x)
    if "^" in s:
        base, exp = s.split("^")
        return f"{base}<sup>{exp.replace('-', '−')}</sup>"
    return s.replace("-", "−")


def rng(s: dict[str, float], fn=num) -> str:
    if s["n"] == 1 or fn(s["min"]) == fn(s["max"]):
        return fn(s["mean"])
    return f"{fn(s['mean'])} (range {fn(s['min'])} to {fn(s['max'])})"


# --------------------------------------------------------------------------------------
# findings (computed)


def findings(runs: list[dict[str, Any]], main: list[dict[str, Any]]) -> list[str]:
    out = []
    n = len(main)
    seeds = ", ".join(str(r["seed"]) for r in main)
    scope = f"{n} seed{'s' if n > 1 else ''} ({seeds}) of the {group_label(main[0]['group'])}"

    alive = [r["r"]["recovery"]["n_alive"] for r in main]
    true = main[0]["r"]["recovery"]["n_true_terms"]
    cos = stats([r["r"]["recovery"]["matched_cosine_mean"] for r in main])
    cos_min = min(r["r"]["recovery"]["matched_cosine_min"] for r in main)
    alive_txt = (
        f"exactly {alive[0]} components stay alive" if len(set(alive)) == 1 else f"alive counts are {alive}"
    )
    out.append(
        f"Recovery. Across {scope}, {alive_txt} for {true} true rank-1 terms; the matched cosine "
        f"similarity to the true terms averages {rng(cos, lambda v: f'{v:.4f}')}, with a minimum of {cos_min:.4f} "
        f"over all matched terms."
    )

    e_comp = stats([r["r"]["vpd"]["leakage"]["E_comp"] for r in main])
    e_delta = stats([r["r"]["vpd"]["leakage"]["E_delta"] for r in main])
    cross = stats([r["r"]["vpd"]["leakage"]["cross"] for r in main])
    frob = stats([r["r"]["recovery"]["delta_frob_ratio"] for r in main])
    side = "below" if e_delta["max"] < e_comp["min"] else "above" if e_delta["min"] > e_comp["max"] else "overlapping"
    out.append(
        f"Leakage of each term. The components alone miss WX by E_comp = {rng(e_comp)}; the delta alone "
        f"misses it by E_Δ = {rng(e_delta)}, which lies {side} E_comp in every seed. "
        f"The cross term is {rng(cross)} and the delta holds {rng(frob)} of ‖W‖²_F. "
        + (
            "E_Δ exceeds 1, so the delta alone is a worse predictor of WX than an output of zero: "
            "in this toy the information sits in the components and not in ΔX."
            if e_delta["min"] > 1
            else ""
        )
    )

    un0 = stats([cell(r, "unmasked", "zero") for r in main])
    un1 = stats([cell(r, "unmasked", "one") for r in main])
    out.append(
        f"Unmasked model without the delta. With every component on and the delta removed, the relative "
        f"squared error is {rng(un0)} (equal to E_comp by construction); with the delta present it is "
        f"{num(un1['mean'])}, the floating-point rounding floor."
    )

    worse, better, mixed = [], [], []
    for mode, label in MODES:
        if mode in ("unmasked", "zero_masked"):
            continue
        ratios = [cell(r, mode, "one") / cell(r, mode, "zero") for r in main]
        item = f"{label[0].lower() + label[1:]} (×{stats(ratios)['mean']:.2f})"
        (worse if min(ratios) > 1 else better if max(ratios) < 1 else mixed).append(item)
    txt = "Delta at causal importance 1. Holding the delta at mask 1 instead of removing it "
    parts = []
    if worse:
        parts.append("raises the error under " + "; ".join(worse))
    if better:
        parts.append("lowers it under " + "; ".join(better))
    if mixed:
        parts.append("changes sign between seeds under " + "; ".join(mixed))
    out.append(txt + ", and ".join(parts) + ". The factor in brackets is the mean ratio of the two errors across seeds.")

    k_keys = list(main[0]["r"]["random"].keys())
    pick = [k for k in ("10", "300", "500") if k in k_keys] or k_keys[:3]
    bits = []
    for k in pick:
        e_rand = stats([r["r"]["random"][k]["leakage"]["E_comp"] for r in main])
        e_drand = stats([r["r"]["random"][k]["leakage"]["E_delta"] for r in main])
        bits.append(f"K = {k}: {num(e_rand['mean'])} for the random components and {num(e_drand['mean'])} for Δ_rand")
    out.append(
        "Random baseline. For random rank-1 components taken from the SVD of a norm-matched Gaussian matrix, "
        "the same two leakage terms are " + "; ".join(bits) + ". The random components miss WX by more than an "
        "output of zero would at every K, and Δ_rand = W − Rand(1…K) carries the signal, which is the reverse "
        "of the trained decomposition."
        if all(r["r"]["random"][k]["leakage"]["E_comp"] > 1 for r in main for k in k_keys)
        else "Random baseline. " + "; ".join(bits) + "."
    )

    for g in dict.fromkeys(r["group"] for r in runs):
        sub = [r for r in runs if r["group"] == g]
        if g == main[0]["group"] or g[0] == main[0]["group"][0]:
            continue
        alive_g = sorted({r["r"]["recovery"]["n_alive"] for r in sub})
        ratios = {
            m: stats([cell(r, m, "one") / cell(r, m, "zero") for r in sub])["mean"]
            for m in ("ci_masked", "stoch_masked", "adversarial")
        }
        out.append(
            f"Recipe comparison ({group_label(g)}, seed{'s' if len(sub) > 1 else ''} "
            f"{', '.join(str(r['seed']) for r in sub)}). Alive components: {', '.join(map(str, alive_g))} "
            f"against {true} true terms; matched cosine {rng(stats([r['r']['recovery']['matched_cosine_mean'] for r in sub]), lambda v: f'{v:.4f}')}; "
            f"E_comp = {rng(stats([r['r']['vpd']['leakage']['E_comp'] for r in sub]))}; "
            f"E_Δ = {rng(stats([r['r']['vpd']['leakage']['E_delta'] for r in sub]), lambda v: f'{v:.4f}')}. Holding the delta at mask 1 "
            f"multiplies the error by {ratios['ci_masked']:.2f} under causal-importance masks, {ratios['stoch_masked']:.2f} "
            f"under stochastic masks and {ratios['adversarial']:.2f} under shared adversarial masks, so under this "
            f"recipe the delta has "
            + ("almost no effect on the masked errors." if all(abs(v - 1) < 0.05 for v in ratios.values()) else "a visible effect on the masked errors.")
        )

    by_seed: dict[tuple[str, int], dict[int, dict]] = {}
    for r in runs:
        by_seed.setdefault((r["recipe"], r["seed"]), {})[r["steps"]] = r
    for (recipe, seed), d in by_seed.items():
        if len(d) > 1:
            lo, hi = min(d), max(d)
            a, b = d[lo], d[hi]
            out.append(
                f"Convergence check ({RECIPE_NAMES.get(recipe, recipe)}, seed {seed}). Training for {hi:,} steps "
                f"instead of {lo:,} moves E_comp from {num(a['r']['vpd']['leakage']['E_comp'])} to "
                f"{num(b['r']['vpd']['leakage']['E_comp'])}, ‖Δ‖²_F/‖W‖²_F from "
                f"{num(a['r']['recovery']['delta_frob_ratio'])} to {num(b['r']['recovery']['delta_frob_ratio'])}, "
                f"the stochastic-mask error (delta removed) from {num(cell(a, 'stoch_masked', 'zero'))} to "
                f"{num(cell(b, 'stoch_masked', 'zero'))}, and the alive count from "
                f"{a['r']['recovery']['n_alive']} to {b['r']['recovery']['n_alive']}."
            )
    return out


# --------------------------------------------------------------------------------------
# SVG helpers


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def rich(text: str) -> str:
    """Escape, then typeset the plain-text notation of the findings (powers, subscripts, minus signs)."""
    t = esc(text)
    t = re.sub(r"10\^(-?)(\d+)", lambda m: f"10<sup>{'−' if m.group(1) else ''}{m.group(2)}</sup>", t)
    t = re.sub(r"(E|Δ)_(comp|rand|Δ)", r"\1<sub>\2</sub>", t)
    t = t.replace("²_F", "²<sub>F</sub>")
    return re.sub(r"(?<![\w<])-(?=\d)", "−", t)


def dot(x: float, y: float, series: int, tip: str) -> str:
    return (
        f'<circle class="ring s{series}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
        f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="12" tabindex="0" data-tip="{esc(tip)}"/>'
    )


def chart_grid(main: list[dict[str, Any]]) -> str:
    """Dot plot on a log axis: one row per mask mode, one lane per delta policy."""
    left, right, top, row_h = 268, 740, 34, 46
    lo, hi = -4.0, math.log10(2.5)
    height = top + row_h * len(MODES) + 52

    def xpos(v: float) -> float:
        return left + (math.log10(v) - lo) / (hi - lo) * (right - left)

    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="g1t" class="chart"><title id="g1t">'
             "Relative squared error by mask mode and delta policy</title>"]  # fmt: skip
    for e in range(-4, 1):
        x = xpos(10.0**e)
        label = {0: "1", -1: "0.1", -2: "0.01", -3: "0.001", -4: "0.0001"}[e]
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{height - 46}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{height - 30}" text-anchor="middle">{label}</text>')
    parts.append(
        f'<text class="axis" x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
        "relative squared error ‖out − Wx‖² / ‖Wx‖² (logarithmic)</text>"
    )
    for i, (mode, label) in enumerate(MODES):
        y0 = top + row_h * i + row_h / 2
        if i:
            parts.append(f'<line class="rowline" x1="0" x2="{right}" y1="{y0 - row_h / 2:.1f}" y2="{y0 - row_h / 2:.1f}"/>')
        parts.append(f'<text class="rowlabel" x="{left - 14}" y="{y0 + 4:.1f}" text-anchor="end">{esc(label)}</text>')
        for j, (policy, plabel) in enumerate(POLICIES):
            vals = [cell(r, mode, policy) for r in main]
            if any(v is None for v in vals):
                continue
            s = stats(vals)
            y = y0 + (j - 1) * 11
            tip = f"{label} · {plabel}: {rng(s)}"
            if s["mean"] < 10**lo:
                parts.append(f'<path class="s{j + 1} fill" d="M{left + 2},{y:.1f} l9,-5 v10 z"/>')
                parts.append(
                    f'<circle class="hit" cx="{left + 6}" cy="{y:.1f}" r="12" tabindex="0" data-tip="{esc(tip)}"/>'
                )
                parts.append(
                    f'<text class="note" x="{left + 18}" y="{y + 4:.1f}">{num(s["mean"])} (off scale: rounding floor)</text>'
                )
                continue
            if s["n"] > 1 and s["max"] > s["min"]:
                parts.append(
                    f'<line class="s{j + 1} whisker" x1="{xpos(s["min"]):.1f}" x2="{xpos(s["max"]):.1f}" '
                    f'y1="{y:.1f}" y2="{y:.1f}"/>'
                )
            parts.append(dot(xpos(s["mean"]), y, j + 1, tip))
    parts.append("</svg>")
    return "".join(parts)


def chart_random(main: list[dict[str, Any]]) -> str:
    ks = [int(k) for k in main[0]["r"]["random"].keys()]
    left, right, top, bottom = 52, 520, 22, 300
    ymax = 1.8

    def xpos(k: float) -> float:
        return left + k / max(ks) * (right - left)

    def ypos(v: float) -> float:
        return bottom - v / ymax * (bottom - top)

    series = [
        ("Random components alone", lambda r, k: r["r"]["random"][k]["leakage"]["E_comp"]),
        ("Δ_rand alone", lambda r, k: r["r"]["random"][k]["leakage"]["E_delta"]),
        ("Stochastic masks, Δ_rand present", lambda r, k: cell(r, "stoch_masked", "one", r["r"]["random"][k]["grid"])),
    ]
    parts = ['<svg viewBox="0 0 760 344" role="img" aria-labelledby="g2t" class="chart"><title id="g2t">'
             "Random rank-1 baseline as a function of K</title>"]  # fmt: skip
    for v in (0, 0.5, 1.0, 1.5):
        y = ypos(v)
        parts.append(f'<line class="{"base" if v == 0 else "grid"}" x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{v:g}</text>')
    for k in (0, 100, 200, 300, 400, 500):
        if k <= max(ks):
            parts.append(f'<text class="tick" x="{xpos(k):.1f}" y="{bottom + 18}" text-anchor="middle">{k}</text>')
    parts.append(
        f'<text class="axis" x="{(left + right) / 2:.0f}" y="{bottom + 38}" text-anchor="middle">'
        "K, number of random rank-1 terms</text>"
    )
    parts.append(f'<line class="ref" x1="{left}" x2="{right}" y1="{ypos(1):.1f}" y2="{ypos(1):.1f}"/>')
    parts.append(f'<text class="note" x="{right - 4}" y="{ypos(1) + 16:.1f}" text-anchor="end">output of zero: 1</text>')
    for j, (label, fn) in enumerate(series):
        pts = []
        for k in ks:
            s = stats([fn(r, str(k)) for r in main])
            pts.append((xpos(k), ypos(s["mean"]), f"{label} · K = {k}: {rng(s)}", s["mean"]))
        parts.append(f'<polyline class="s{j + 1} line" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}"/>')
        parts += [dot(x, y, j + 1, tip) for x, y, tip, _ in pts]
        x, y, _, last = pts[-1]
        parts.append(f'<text class="endlabel" x="{x + 12:.1f}" y="{y + 4:.1f}">{esc(label)}: {num(last)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def chart_training(runs: list[dict[str, Any]], key: str, title: str, log: bool, ref: float | None, uid: str) -> str:
    groups = list(dict.fromkeys(r["group"] for r in runs))
    left, right, top, bottom = 56, 348, 16, 220
    xmax = max(r["steps"] for r in runs)
    vals = [e[key] for r in runs for e in r["evals"] if key in e and (not log or e[key] > 0)]
    if not vals:
        return ""
    if log:
        lo, hi = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
        ticks = [10.0**e for e in range(lo, hi + 1)]

        def ypos(v: float) -> float:
            return bottom - (math.log10(v) - lo) / (hi - lo) * (bottom - top)

        def tick_label(v: float) -> str:
            return f"1e{int(round(math.log10(v)))}"
    else:
        hi = max(max(vals), ref or 0)
        step = 2 if hi <= 10 else 5 if hi <= 25 else 10 if hi <= 60 else 25 if hi <= 150 else 100
        ticks = [float(t) for t in range(0, int(hi) + step, step)]
        top_val = ticks[-1]

        def ypos(v: float) -> float:
            return bottom - v / top_val * (bottom - top)

        def tick_label(v: float) -> str:
            return f"{v:g}"

    def xpos(s: float) -> float:
        return left + s / xmax * (right - left)

    parts = [f'<svg viewBox="0 0 372 262" role="img" aria-labelledby="{uid}" class="chart small">'
             f'<title id="{uid}">{esc(title)}</title>']  # fmt: skip
    for i, t in enumerate(ticks):
        y = ypos(t)
        parts.append(f'<line class="{"base" if i == 0 else "grid"}" x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{tick_label(t)}</text>')
    for s in range(0, xmax + 1, 5000):
        parts.append(f'<text class="tick" x="{xpos(s):.1f}" y="{bottom + 18}" text-anchor="middle">{s:,}</text>')
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{bottom + 38}" text-anchor="middle">training step</text>')
    if ref is not None and not log:
        parts.append(f'<line class="ref" x1="{left}" x2="{right}" y1="{ypos(ref):.1f}" y2="{ypos(ref):.1f}"/>')
        parts.append(f'<text class="note" x="{right - 4}" y="{ypos(ref) - 6:.1f}" text-anchor="end">true mean: {ref:g}</text>')
    for r in runs:
        j = groups.index(r["group"]) + 1
        pts = [(xpos(e["step"]), ypos(e[key])) for e in r["evals"] if key in e and (not log or e[key] > 0)]
        tip = f"{group_label(r['group'])}, seed {r['seed']}: final value {num(r['evals'][-1][key])}"
        parts.append(f'<polyline class="s{j} line thin" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        parts.append(dot(pts[-1][0], pts[-1][1], j, tip))
    parts.append("</svg>")
    return "".join(parts)


def legend(labels: list[str]) -> str:
    return '<ul class="legend">' + "".join(
        f'<li><span class="sw s{i + 1}"></span>{esc(lab)}</li>' for i, lab in enumerate(labels)
    ) + "</ul>"  # fmt: skip


# --------------------------------------------------------------------------------------
# tables


def table_grid(main: list[dict[str, Any]]) -> str:
    rows = ["<tr><th>Mask mode</th>" + "".join(f"<th>{esc(p)}</th>" for _, p in POLICIES) + "</tr>"]
    for mode, label in MODES:
        tds = []
        for policy, _ in POLICIES:
            vals = [cell(r, mode, policy) for r in main]
            if any(v is None for v in vals):
                tds.append('<td class="muted">same as Δ removed</td>' if policy == "default" else "<td></td>")
            else:
                tds.append(f"<td>{rng(stats(vals), num_html)}</td>")
        rows.append(f"<tr><th scope=\"row\">{esc(label)}</th>{''.join(tds)}</tr>")
    return '<div class="scroll"><table>' + "".join(rows) + "</table></div>"


def table_runs(runs: list[dict[str, Any]]) -> str:
    head = (
        "<tr><th>Run</th><th>Alive / true</th><th>Matched cosine (mean)</th><th>‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub></th>"
        "<th>E<sub>comp</sub></th><th>E<sub>Δ</sub></th><th>Cross term</th>"
        "<th>Stochastic, Δ removed</th><th>Stochastic, Δ present</th>"
        "<th>Adversarial, Δ removed</th><th>Adversarial, Δ present</th></tr>"
    )
    rows = []
    for r in runs:
        rec, leak = r["r"]["recovery"], r["r"]["vpd"]["leakage"]
        rows.append(
            f"<tr><th scope=\"row\">{esc(group_label(r['group']))}, seed {r['seed']}</th>"
            f"<td>{rec['n_alive']} / {rec['n_true_terms']}</td><td>{rec['matched_cosine_mean']:.4f}</td>"
            f"<td>{num_html(rec['delta_frob_ratio'])}</td><td>{num_html(leak['E_comp'])}</td>"
            f"<td>{num_html(leak['E_delta'])}</td><td>{num_html(leak['cross'])}</td>"
            + "".join(
                f"<td>{num_html(cell(r, m, p))}</td>"
                for m, p in (("stoch_masked", "zero"), ("stoch_masked", "one"), ("adversarial", "zero"), ("adversarial", "one"))
            )
            + "</tr>"
        )
    return '<div class="scroll"><table>' + head + "".join(rows) + "</table></div>"


def table_random(main: list[dict[str, Any]]) -> str:
    head = (
        "<tr><th>K</th><th>Random components alone: ‖Rand(1…K)X − WX‖² / ‖WX‖²</th>"
        "<th>Δ<sub>rand</sub> alone: ‖Δ<sub>rand</sub>X − WX‖² / ‖WX‖²</th><th>Cross term</th>"
        "<th>Stochastic masks, Δ<sub>rand</sub> removed</th><th>Stochastic masks, Δ<sub>rand</sub> present</th>"
        "<th>Adversarial masks, Δ<sub>rand</sub> removed</th></tr>"
    )
    rows = []
    for k in main[0]["r"]["random"].keys():
        def m(fn) -> str:
            return num_html(stats([fn(r["r"]["random"][k]) for r in main])["mean"])

        rows.append(
            f"<tr><th scope=\"row\">{k}</th><td>{m(lambda x: x['leakage']['E_comp'])}</td>"
            f"<td>{m(lambda x: x['leakage']['E_delta'])}</td><td>{m(lambda x: x['leakage']['cross'])}</td>"
            f"<td>{m(lambda x: x['grid']['stoch_masked/delta=zero']['rel_mse']['mean'])}</td>"
            f"<td>{m(lambda x: x['grid']['stoch_masked/delta=one']['rel_mse']['mean'])}</td>"
            f"<td>{m(lambda x: x['grid']['adversarial/delta=zero']['rel_mse']['mean'])}</td></tr>"
        )
    return '<div class="scroll"><table>' + head + "".join(rows) + "</table></div>"


# --------------------------------------------------------------------------------------
# page

CSS = """
:root{
  /* layout: one reading column (max 780px); charts and tables sit on raised cards inside it */
  --page:#f5f6f8; --surface:#ffffff; --ink:#191c21; --ink-2:#5c6370; --rule:#e3e6eb; --base:#bfc4cc;
  --s1:#257de0; --s2:#f47230; --s3:#00b894; --accent:#1b64be;
  --font-display:"IBM Plex Serif",Georgia,serif; --font-body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --font-mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){color-scheme:dark;
    --page:#0d0f12; --surface:#181b20; --ink:#eceef1; --ink-2:#9aa1ad; --rule:#2a2e36; --base:#454b57;
    --s1:#338ced; --s2:#e76624; --s3:#00a888; --accent:#6aabf1;}
}
:root[data-theme="dark"]{color-scheme:dark;
  --page:#0d0f12; --surface:#181b20; --ink:#eceef1; --ink-2:#9aa1ad; --rule:#2a2e36; --base:#454b57;
  --s1:#338ced; --s2:#e76624; --s3:#00a888; --accent:#6aabf1;}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.6 var(--font-body)}
main{max-width:812px;margin:0 auto;padding:40px 16px 72px;display:flex;flex-direction:column;gap:28px}
header{display:flex;flex-direction:column;gap:10px}
h1{font:600 2rem/1.15 var(--font-display);margin:0;text-wrap:balance}
h2{font:600 1.3rem/1.25 var(--font-display);margin:0;text-wrap:balance}
h3{font:600 .95rem/1.3 var(--font-body);margin:0}
p{margin:0;max-width:68ch}
section{display:flex;flex-direction:column;gap:14px}
.lede{color:var(--ink-2);font-size:1.05rem}
.status{align-self:flex-start;font:500 .8rem/1 var(--font-mono);padding:7px 10px;border:1px solid var(--base);border-radius:4px;color:var(--ink-2)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:14px 14px 12px;display:flex;flex-direction:column;gap:4px}
.tile .k{font-size:.8rem;color:var(--ink-2);line-height:1.3}
.tile .v{font:600 1.3rem/1.25 var(--font-body);white-space:nowrap}
.tile .d{font-size:.75rem;color:var(--ink-2);line-height:1.35}
ol.findings{margin:0;padding-left:1.2em;display:flex;flex-direction:column;gap:10px;max-width:70ch}
ol.findings b{font-weight:600}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:18px;display:flex;flex-direction:column;gap:12px}
.card .sub{color:var(--ink-2);font-size:.88rem;max-width:72ch}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.chart{width:100%;height:auto;display:block;font-family:var(--font-body)}
.chartwrap{overflow-x:auto}
.chartwrap .chart{min-width:620px}
.chartwrap .chart.small{min-width:0}
.grid{stroke:var(--rule);stroke-width:1}
.base{stroke:var(--base);stroke-width:1}
.rowline{stroke:var(--rule);stroke-width:1}
.ref{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:6 4}
.tick{fill:var(--ink-2);font-size:11.5px;font-variant-numeric:tabular-nums}
.axis{fill:var(--ink-2);font-size:12px}
.rowlabel{fill:var(--ink);font-size:13px}
.note,.endlabel{fill:var(--ink-2);font-size:12px}
.endlabel{fill:var(--ink)}
.s1{stroke:var(--s1)} .s2{stroke:var(--s2)} .s3{stroke:var(--s3)}
circle.ring.s1,.fill.s1{fill:var(--s1)} circle.ring.s2,.fill.s2{fill:var(--s2)} circle.ring.s3,.fill.s3{fill:var(--s3)}
circle.ring{stroke:var(--surface);stroke-width:2}
.fill{stroke:none}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.line.thin{stroke-width:1.5;opacity:.85}
.line.cleanref{stroke:var(--ink-2);stroke-width:1.5;stroke-dasharray:2 4}
.whisker{stroke-width:2;opacity:.45;stroke-linecap:round}
.hit{fill:transparent;stroke:none;cursor:default;outline:none}
.hit:focus-visible{stroke:var(--ink);stroke-width:1.5}
.legend{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.85rem;color:var(--ink-2)}
.legend li{display:flex;align-items:center;gap:7px}
.sw{width:10px;height:10px;border-radius:50%;display:inline-block}
.sw.s1{background:var(--s1)} .sw.s2{background:var(--s2)} .sw.s3{background:var(--s3)}
.sw.dash{width:16px;height:0;border-radius:0;border-top:2px dotted var(--ink-2)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
td{white-space:nowrap}
th:first-child{text-align:left}
tr:first-child th{font-weight:600;color:var(--ink-2);font-size:.78rem;border-bottom:1px solid var(--base);vertical-align:bottom}
th[scope=row]{font-weight:500;min-width:150px}
td.muted,.muted{color:var(--ink-2)}
sup{font-size:.7em}
dl{margin:0;display:grid;grid-template-columns:minmax(120px,max-content) 1fr;gap:8px 18px;font-size:.92rem}
dt{font-family:var(--font-mono);font-size:.82rem;color:var(--ink-2);padding-top:2px}
dd{margin:0;max-width:62ch}
ul.plain{margin:0;padding-left:1.2em;display:flex;flex-direction:column;gap:6px;max-width:70ch}
code{font-family:var(--font-mono);font-size:.86em}
footer{color:var(--ink-2);font-size:.82rem;border-top:1px solid var(--rule);padding-top:14px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);font-size:.8rem;line-height:1.35;padding:6px 9px;border-radius:5px;max-width:300px;opacity:0;transition:opacity .08s;z-index:5}
@media (max-width:520px){dl{grid-template-columns:1fr;gap:2px 0} dd{margin-bottom:8px} h1{font-size:1.6rem}}
@media (prefers-reduced-motion:reduce){#tip{transition:none}}
"""

JS = """
const tip=document.getElementById('tip');
function show(el){tip.textContent=el.dataset.tip;tip.style.opacity=1;const r=el.getBoundingClientRect();
  const w=tip.offsetWidth,h=tip.offsetHeight;let x=r.left+r.width/2-w/2,y=r.top-h-6;
  x=Math.max(8,Math.min(x,innerWidth-w-8));if(y<8)y=r.bottom+6;tip.style.left=x+'px';tip.style.top=y+'px';}
function hide(){tip.style.opacity=0;}
document.querySelectorAll('[data-tip]').forEach(el=>{el.addEventListener('pointerenter',()=>show(el));
  el.addEventListener('pointerleave',hide);el.addEventListener('focus',()=>show(el));el.addEventListener('blur',hide);});
addEventListener('scroll',hide,{passive:true});
"""


# The first limit depends on whether results from the 4-layer model are part of the report.
MODEL_LIMIT = {
    "text": "The toy measures squared error on one linear map; nothing on this page is evidence about the 4-layer "
    "language model (run s-55ea3f9b), which is reported on its own page, as are the noise conditions."
}
MODEL_LIMIT_WITH_RESULTS = (
    "The toy measures squared error on one linear map. On the 4-layer language model (run s-55ea3f9b) only the comparison "
    "of the VPD components with the closed form is reported, with the delta removed; the grid of stochastic and adversarial "
    "masks with the delta removed or held at causal importance 1 has not been run on that model. That comparison uses one "
    "validation shard (separate token positions for fitting and for evaluation), a processor, and no bf16 autocast, and the "
    "closed form is fitted per matrix on the inputs of the unmodified model."
)


def page_shell(*, title: str, search: str, status: str, h1: str, lede: str, body: str, footer: str) -> str:
    """The frame every page of the study shares: head, style sheet, header, footer, tooltip script.

    ``h1``, ``lede``, ``body`` and ``footer`` are HTML; ``title``, ``search`` and ``status`` are text.
    """
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="claude:search" content="{esc(search)}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@600&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<main>
<header>
  <span class="status">{esc(status)}</span>
  <h1>{h1}</h1>
  <p class="lede">{lede}</p>
</header>
{body}
<footer>{footer}</footer>
</main>
<div id="tip" role="status"></div>
<script>{JS}</script>
</body>
</html>
"""


def findings_html(finds: list[str]) -> str:
    """The numbered findings list; the first sentence of each finding is its heading."""
    items = []
    for t in finds:
        head, _, rest = t.partition(". ")
        items.append(f"<li><b>{esc(head)}.</b> {rich(rest)}</li>")
    return f'<ol class="findings">{"".join(items)}</ol>'


def build_html(runs: list[dict[str, Any]], status: str, pending: list[str], extra: tuple[list[str], str, str] | None = None) -> str:
    groups = list(dict.fromkeys(r["group"] for r in runs))
    main_group = max(groups, key=lambda g: (sum(r["group"] == g for r in runs), g[0] == "tms", -g[1]))
    main = [r for r in runs if r["group"] == main_group]
    finds = findings(runs, main) + (extra[0] if extra else [])
    extra_html = extra[1] if extra else ""
    a = main[0]["r"]["args"]
    e = main[0]["r"]["eval"]
    n = len(main)

    def tile(k: str, s: dict[str, float], fn=num_html, d: str = "") -> str:
        detail = d or (f"range {fn(s['min'])} to {fn(s['max'])}" if s["n"] > 1 and s["max"] > s["min"] else "identical in every seed" if s["n"] > 1 else "one seed")
        return f'<div class="tile"><span class="k">{k}</span><span class="v">{fn(s["mean"])}</span><span class="d">{detail}</span></div>'

    rec = [r["r"]["recovery"] for r in main]
    leak = [r["r"]["vpd"]["leakage"] for r in main]
    tiles = "".join(
        [
            tile("Alive components, of 300 true terms", stats([float(x["n_alive"]) for x in rec]), lambda v: f"{v:.0f}"),
            tile("Matched cosine similarity", stats([x["matched_cosine_mean"] for x in rec]), lambda v: f"{v:.4f}"),
            tile("E<sub>comp</sub>, components alone", stats([x["E_comp"] for x in leak])),
            tile("E<sub>Δ</sub>, delta alone", stats([x["E_delta"] for x in leak])),
            tile("‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>", stats([x["delta_frob_ratio"] for x in rec])),
        ]
    )

    train_legend = legend([group_label(g) for g in groups])
    l0 = chart_training(runs, "l0/0.1_lin", "Components active per input during training", False, a["p"] * 300, "g3t")
    loss = chart_training(runs, "loss/StochasticReconLoss", "Stochastic reconstruction loss during training", True, None, "g4t")
    other = [g for g in groups if g != main_group]
    other_html = ""
    for g in other:
        sub = [r for r in runs if r["group"] == g]
        seeds = ", ".join(str(r["seed"]) for r in sub)
        other_html += (
            f'<div class="card"><h3>{esc(group_label(g).capitalize())} (seed {seeds})</h3>'
            f'<p class="sub">Same grid as above, mean across the seeds of this group.</p>{table_grid(sub)}</div>'
        )
    pending_html = "".join(f"<li>{esc(p)}</li>" for p in pending)
    scope = f"{n} seed{'s' if n > 1 else ''} of the {group_label(main_group)}"

    search = (
        "Research report on the delta matrix of a parameter decomposition (VPD) trained on a toy 500 by 500 weight matrix "
        "of exact rank 300. It shows how reconstruction error changes when the delta is removed or held at causal "
        "importance 1 under causal-importance, stochastic and adversarial masks, the leakage of the components and of the "
        "delta, a baseline of random rank-1 components, and the recovered rank against the closed-form sRSPD. Charts with "
        "matching tables, light and dark themes."
    )
    lede = (
        "A 500 × 500 weight matrix of exact rank 300 is decomposed as W = Σ A<sub>c</sub>B<sub>c</sub> + Δ with the "
        "reference VPD code. The study asks what the delta Δ contributes: how the output error changes when Δ is removed "
        "or held at causal importance 1, and how much of WX each term carries."
    )
    footer = (
        "Generated by <code>delta_leakage.html_report</code> from the <code>results.json</code> and "
        f"<code>metrics.jsonl</code> of {len(runs)} run{'s' if len(runs) > 1 else ''}; reference code "
        "<code>goodfire-ai/param-decomp</code> at tag <code>vpd-paper</code>."
    )
    body = f"""
<section aria-label="Headline numbers">
  <div class="tiles">{tiles}</div>
  <p class="sub" style="color:var(--ink-2);font-size:.85rem">Mean across {scope}; inputs are sparse non-negative
  combinations of the 300 true input directions, each active with probability {a['p']}.</p>
</section>

<section>
  <h2>Findings</h2>
  {findings_html(finds)}
</section>

<section>
  <h2>Error by mask mode and delta policy</h2>
  <div class="card">
    <p class="sub">Each dot is the mean across {scope}; a faint bar spans the range between seeds. Every run evaluates
    {e['n_groups']} groups of {e['inputs_per_group']:,} held-out inputs, {e['n_stoch_samples']} mask samples per group for the
    stochastic rows, and the worst of {e['n_pgd_restarts']} random initialisations for the adversarial rows
    ({e['pgd']['n_steps']} sign-gradient steps of size {e['pgd']['step_size']}). Lower is better; 1 equals an output of zero.</p>
    {legend([p for _, p in POLICIES])}
    <div class="chartwrap">{chart_grid(main)}</div>
    {table_grid(main)}
    <p class="sub">The upstream default draws the delta mask uniformly from [0, 1] under stochastic masking and gives it
    to the adversary under adversarial masking; in the fixed-mask rows upstream evaluates without the delta.</p>
  </div>
</section>

<section>
  <h2>Random rank-1 baseline</h2>
  <div class="card">
    <p class="sub">A Gaussian matrix of the same shape is rescaled to ‖W‖<sub>F</sub>; its top K singular terms replace
    the trained components, with causal importance 0 throughout, and Δ<sub>rand</sub> = W − Rand(1…K).
    Mean across {scope} (the random matrix is drawn afresh for each seed's W).</p>
    <div class="chartwrap">{chart_random(main)}</div>
    {table_random(main)}
  </div>
</section>

{extra_html}

<section>
  <h2>Every run</h2>
  <div class="card">
    <p class="sub">The last four columns are relative squared errors with adversarial masks shared across the group.</p>
    {table_runs(runs)}
  </div>
  {other_html}
</section>

<section>
  <h2>Training curves</h2>
  <div class="card">
    <p class="sub">Evaluation batches every 500 steps. A component counts as active on an input when its causal
    importance exceeds 0.1. One line per run; the dot marks the final evaluation.</p>
    {train_legend}
    <div class="pair">
      <div><h3>Components active per input</h3>{l0}</div>
      <div><h3>Stochastic reconstruction loss (logarithmic)</h3>{loss}</div>
    </div>
  </div>
</section>

<section>
  <h2>Definitions</h2>
  <dl>
    <dt>E_comp</dt><dd>‖Σ A<sub>c</sub>B<sub>c</sub>X − WX‖²<sub>F</sub> / ‖WX‖²<sub>F</sub>: what the components alone miss. Since W = Σ A<sub>c</sub>B<sub>c</sub> + Δ, this equals ‖ΔX‖² / ‖WX‖².</dd>
    <dt>E_Δ</dt><dd>‖ΔX − WX‖²<sub>F</sub> / ‖WX‖²<sub>F</sub>: what the delta alone misses; equal to ‖Σ A<sub>c</sub>B<sub>c</sub>X‖² / ‖WX‖².</dd>
    <dt>cross term</dt><dd>2⟨Σ A<sub>c</sub>B<sub>c</sub>X, ΔX⟩ / ‖WX‖². E<sub>comp</sub> + E<sub>Δ</sub> + cross term = 1 exactly; the two leakages sum to 1 only when the cross term vanishes.</dd>
    <dt>Δ removed</dt><dd>The delta is dropped from the forward pass (mask 0).</dd>
    <dt>Δ present</dt><dd>The delta is always added in full (mask 1), which is causal importance 1.</dd>
    <dt>toy target</dt><dd>W = Σ<sub>i≤300</sub> u<sub>i</sub>v<sub>i</sub><sup>T</sup> with orthonormal v<sub>i</sub> and unit Gaussian u<sub>i</sub>; C = {a['C']} components, batch {a['batch_size']:,}, sparsity coefficient {a['importance_coeff']:g}.</dd>
  </dl>
</section>

<section>
  <h2>Limits of this report</h2>
  <ul class="plain">
    <li>{esc(MODEL_LIMIT["text"])}</li>
    <li>The adversarial recipe trains with a one-step adversary, because the reference code restricts the paper's
    persistent adversary to language-model tasks.</li>
    <li>The toy uses batch 1,024 and not the 4,096 first planned, for training speed on four processor cores.</li>
    {pending_html}
  </ul>
</section>

"""
    return page_shell(title="Delta matrix toy study", search=search, status=status,
                      h1="The delta matrix in a toy parameter decomposition", lede=lede, body=body, footer=footer)  # fmt: skip


def build_md(runs: list[dict[str, Any]], dirs: list[Path], status: str, pending: list[str], extra: tuple[list[str], str, str] | None = None) -> str:
    groups = list(dict.fromkeys(r["group"] for r in runs))
    main_group = max(groups, key=lambda g: (sum(r["group"] == g for r in runs), g[0] == "tms", -g[1]))
    main = [r for r in runs if r["group"] == main_group]
    by_name = {d.name: d for d in dirs}
    out = [
        "# The delta matrix in a toy parameter decomposition",
        "",
        f"Status: {status}",
        "",
        "A 500 × 500 weight matrix of exact rank 300 is decomposed as W = Σ A_c B_c + Δ with the reference VPD "
        "code (`goodfire-ai/param-decomp`, tag `vpd-paper`). The page `report.html` beside this file shows the "
        "same numbers with charts.",
        "",
        "## Findings",
        "",
    ]
    out += [f"{i + 1}. {t}" for i, t in enumerate(findings(runs, main) + (extra[0] if extra else []))]
    if extra and extra[2]:
        out += ["", extra[2]]
    out += ["", "## Limits", ""]
    out += [
        "- " + MODEL_LIMIT["text"],
        "- The adversarial recipe trains with a one-step adversary, because the reference code restricts the "
        "paper's persistent adversary to language-model tasks.",
        "- The toy uses batch 1,024 and not the 4,096 first planned, for training speed on four processor cores.",
    ]
    out += [f"- {p}" for p in pending]
    out += ["", "## Every run", "", toy_report([by_name[r["name"]] / "results.json" for r in runs])]
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--out-html", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--sweep", nargs="*", type=Path, default=[], help="run directories of the sparsity sweep")
    p.add_argument("--noise", nargs="*", type=Path, default=[], help="run directories of the noise conditions")
    p.add_argument("--closed-form", type=Path, default=None, help="srspd_closed_form.json")
    p.add_argument("--real", type=Path, default=None, help="layer_compare.json of the 4-layer model")
    p.add_argument("--status", default="final")
    p.add_argument("--pending", nargs="*", default=[])
    args = p.parse_args()
    runs = load_runs(args.runs)
    extra = None
    if args.sweep or args.noise or args.closed_form:
        from delta_leakage import report_extra

        groups = list(dict.fromkeys(r["group"] for r in runs))
        main_group = max(groups, key=lambda g: (sum(r["group"] == g for r in runs), g[0] == "tms", -g[1]))
        cf = json.loads(args.closed_form.read_text()) if args.closed_form else None
        if cf and not args.noise:  # the noise conditions have their own page (delta_leakage.pages noise)
            cf = {**cf, "conditions": {"clean": cf["conditions"]["clean"]}}
        extra = report_extra.build(
            load_runs(args.sweep), load_runs(args.noise), cf, [r for r in runs if r["group"] == main_group]
        )
    if args.real:
        from delta_leakage import report_real

        MODEL_LIMIT["text"] = MODEL_LIMIT_WITH_RESULTS
        rf, rh, rm = report_real.build(json.loads(args.real.read_text()))
        extra = (extra[0] + rf, extra[1] + rh, extra[2] + "\n" + rm) if extra else (rf, rh, rm)
    args.out_html.write_text(build_html(runs, args.status, args.pending, extra))
    args.out_md.write_text(build_md(runs, args.runs, args.status, args.pending, extra))
    print(f"wrote {args.out_html} ({args.out_html.stat().st_size:,} bytes) and {args.out_md}")


if __name__ == "__main__":
    main()
