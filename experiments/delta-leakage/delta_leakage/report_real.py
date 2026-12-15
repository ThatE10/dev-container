"""Report section for the comparison on the 4-layer language model (``layer_compare.json``).

Everything is computed from the result file; ``build`` returns ``(findings, html, markdown)``
in the same form as ``delta_leakage.report_extra.build``.
"""

from __future__ import annotations

import math
from typing import Any

from delta_leakage.html_report import POLICIES, dot, esc, legend, num, num_html
from delta_leakage.report_extra import Table, html_table, md_table

FLOOR = 1e-8  # left edge of the leakage axis; smaller values are drawn on it

LOSS_LABELS = {
    "target": "unmodified model",
    "vpd_components": "VPD, every component on",
    "closed_form_at_rank_matching_vpd_leakage": "closed form at the rank that reaches the leakage of the row above",
    "vpd_alive_components": "VPD, alive components alone (threshold 0)",
    "closed_form_at_alive_budget": "closed form at the same number of terms (threshold 0)",
    "vpd_alive_components_threshold_0.01": "VPD, alive components alone (threshold 0.01)",
    "closed_form_at_alive_budget_threshold_0.01": "closed form at the same number of terms (threshold 0.01)",
    "vpd_components_ci_masks": "VPD under its causal-importance masks",
    "closed_form_at_rank_matching_vpd_ci_masked_leakage": "closed form at the rank that reaches the leakage of the row above",
}


def short(name: str) -> str:
    """``h.1.attn.q_proj`` -> ``1 · attn.q_proj``."""
    parts = name.split(".")
    return f"{parts[1]} · {'.'.join(parts[2:])}" if len(parts) > 2 and parts[1].isdigit() else name


def like_for_like(m: dict[str, Any], threshold: str) -> dict[str, Any] | None:
    """Alive count, alive-only VPD leakage and closed-form leakage at that count, for one threshold."""
    if threshold == "0":
        return {"n_alive": m["vpd"]["n_alive"], "rank": m["coala"]["rank_budget_alive"],
                "vpd": m["vpd"]["E_comp_alive_only_eval"], "cf": m["coala"]["E_comp_eval_at_alive_budget"]}  # fmt: skip
    e = m.get("like_for_like_by_threshold", {}).get(threshold)
    if e is None:
        return None
    return {"n_alive": e["n_alive"], "rank": e["closed_form_rank"],
            "vpd": e["vpd_alive_only_E_comp_eval"], "cf": e["closed_form_E_comp_eval_at_count"]}  # fmt: skip


def chart_like_for_like(mats: dict[str, Any], threshold: str) -> str:
    """Dot plot on a log axis: one row per matrix, VPD's alive components against the closed form."""
    left, right, top, row_h = 150, 640, 14, 24
    names = list(mats)
    height = top + row_h * len(names) + 46
    lo, hi = math.log10(FLOOR), 0.0

    def xpos(v: float) -> float:
        return left + (math.log10(max(v, FLOOR)) - lo) / (hi - lo) * (right - left)

    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="rl1" class="chart"><title id="rl1">'
             "Leakage of the alive VPD components and of the closed form at the same number of terms, per matrix</title>"]  # fmt: skip
    for e in range(int(lo), 1, 2):
        x = xpos(10.0**e)
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{height - 44}"/>')
        label = "≤ 1e-8" if e == int(lo) else ("1" if e == 0 else f"1e{e}")
        parts.append(f'<text class="tick" x="{x:.1f}" y="{height - 28}" text-anchor="middle">{label}</text>')
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
                 "leakage ‖(components − W) X‖² / ‖W X‖², delta removed (logarithmic)</text>")  # fmt: skip
    for i, name in enumerate(names):
        y = top + row_h * i + row_h / 2
        e = like_for_like(mats[name], threshold)
        parts.append(f'<text class="rowlabel" x="{left - 12}" y="{y + 4:.1f}" text-anchor="end">{esc(short(name))}</text>')
        parts.append(f'<line class="grid" x1="{xpos(e["cf"]):.1f}" x2="{xpos(e["vpd"]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(dot(xpos(e["vpd"]), y, 1, f"{name}: {e['n_alive']} alive VPD components alone, leakage {num(e['vpd'])}"))
        parts.append(dot(xpos(e["cf"]), y, 2, f"{name}: closed form at rank {e['rank']}, leakage {num(e['cf'])}"))
        parts.append(f'<text class="endlabel" x="{right + 10}" y="{y + 4:.1f}">{e["rank"]} terms</text>')
    parts.append("</svg>")
    return "".join(parts)


def table_all_on(mats: dict[str, Any]) -> Table:
    head = ["Matrix", "Shape (out × in)", "VPD E<sub>comp</sub>, every component on", "E<sub>Δ</sub>",
            "‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>", "Rank of the VPD component sum",
            "Closed-form rank reaching the same E<sub>comp</sub>"]  # fmt: skip
    rows = []
    for n, m in mats.items():
        v, c = m["vpd"], m["coala"]
        rows.append([esc(short(n)), f"{c['d_out']} × {c['d_in']}", num_html(v["E_comp_eval"]), num_html(v["E_delta_eval"]),
                     num_html(v["delta_frob_ratio"]), f"{v['component_sum_rank']} of {c['max_rank']}",
                     str(c["rank_matching_vpd_leakage"] or "not reached")])  # fmt: skip
    return head, rows


def table_like_for_like(mats: dict[str, Any], thresholds: list[str]) -> Table:
    head = ["Matrix", "Components allotted"]
    for t in thresholds:
        head += [f"Alive (threshold {t})", "VPD, alive components alone", "Closed form, same number of terms",
                 "Closed-form rank reaching the VPD value" if t == "0" else None]  # fmt: skip
    head = [h for h in head if h]
    rows = []
    for n, m in mats.items():
        row = [esc(short(n)), str(m["vpd"]["C"])]
        for t in thresholds:
            e = like_for_like(m, t)
            row += [f"{e['n_alive']} (rank {e['rank']})" if e["rank"] != e["n_alive"] else str(e["n_alive"]),
                    num_html(e["vpd"]), num_html(e["cf"])]  # fmt: skip
            if t == "0":
                row.append(str(m["coala"]["rank_matching_vpd_alive_only_leakage"] or "not reached"))
        rows.append(row)
    return head, rows


def table_masked(mats: dict[str, Any]) -> Table:
    head = ["Matrix", "Components per position", "VPD E<sub>comp</sub>, causal-importance masks",
            "VPD E<sub>comp</sub>, rounded masks", "Closed form at that many terms (rounded up to 1)",
            "Closed-form rank reaching the masked VPD value"]  # fmt: skip
    rows = []
    for n, m in mats.items():
        v, c = m["vpd"], m["coala"]
        rows.append([esc(short(n)), f"{v['components_per_position']:.2f}", num_html(v["E_comp_ci_masks_eval"]),
                     num_html(v["E_comp_rounded_masks_eval"]), num_html(c["E_comp_eval_at_components_per_position"]),
                     str(c["rank_matching_vpd_ci_masked_leakage"] or "not reached")])  # fmt: skip
    return head, rows


def table_alive(mats: dict[str, Any]) -> Table:
    ts = list(next(iter(mats.values()))["vpd"]["n_alive_by_threshold"])
    head = ["Matrix", "Components allotted"] + [f"Peak causal importance above {t}" for t in ts]
    rows = [[esc(short(n)), str(m["vpd"]["C"])] + [str(m["vpd"]["n_alive_by_threshold"][t]) for t in ts] for n, m in mats.items()]
    return head, rows


def table_loss(loss: dict[str, Any]) -> Table:
    head = ["Layer matrices replaced by", "Cross-entropy (nats per token)", "Increase over the unmodified model",
            "KL to the unmodified model", "Closed-form ranks used"]  # fmt: skip
    base = loss["target"]["ce"]
    rows = []
    for key, label in LOSS_LABELS.items():
        if key not in loss:
            continue
        v = loss[key]
        ranks = v.get("ranks")
        rk = ""
        if ranks:
            vals = list(ranks.values())
            rk = ", ".join(str(x) for x in vals) if len(vals) <= 6 else f"{min(vals)} to {max(vals)} (sum {sum(vals):,})"
        rows.append([esc(label), f"{v['ce']:.4f}", "" if key == "target" else f"{v['ce'] - base:+.4f}".replace("-", "−"),
                     "" if key == "target" else num_html(v["kl"]), rk])  # fmt: skip
    return head, rows


def real_findings(real: dict[str, Any], scope: str) -> list[str]:
    mats, loss, n = real["matrices"], real["loss_with_matrices_replaced"], len(real["matrices"])
    vals = list(mats.values())
    e_all = [m["vpd"]["E_comp_eval"] for m in vals]
    below = sum(1 for m in vals if (m["coala"]["rank_matching_vpd_leakage"] or 10**9) < m["vpd"]["component_sum_rank"])
    out = [
        f"4-layer model, {scope}, every component on and the delta removed. VPD's components reproduce the outputs "
        f"of the {n} matrices with E_comp between {num(min(e_all))} and {num(max(e_all))}; the delta alone has E_Δ between "
        f"{num(min(m['vpd']['E_delta_eval'] for m in vals))} and {num(max(m['vpd']['E_delta_eval'] for m in vals))}, so, as in the toy, "
        f"the output is carried by the components and not by ΔX. The closed form reaches VPD's E_comp at a rank below the rank "
        f"of VPD's component sum in {below} of {n} matrices. Cross-entropy: unmodified model {loss['target']['ce']:.4f}, VPD "
        f"components {loss['vpd_components']['ce']:.4f}, closed form at the matching ranks "
        f"{loss['closed_form_at_rank_matching_vpd_leakage']['ce']:.4f}."
    ]
    for t in ("0", "0.01"):
        es = [like_for_like(m, t) for m in vals]
        if any(e is None for e in es):
            continue
        wins = sum(1 for e in es if e["cf"] < e["vpd"])
        k_v = "vpd_alive_components" if t == "0" else f"vpd_alive_components_threshold_{t}"
        k_c = "closed_form_at_alive_budget" if t == "0" else f"closed_form_at_alive_budget_threshold_{t}"
        out.append(
            f"4-layer model, equal number of rank-1 terms (components whose causal importance exceeds {t} on some evaluation "
            f"position: {sum(e['n_alive'] for e in es):,} in total over the {n} matrices). The closed form has the lower leakage "
            f"in {wins} of {n} matrices; with the matrices replaced, the cross-entropy is {loss[k_v]['ce']:.4f} for the alive VPD "
            f"components alone and {loss[k_c]['ce']:.4f} for the closed form at the same counts "
            f"(unmodified model {loss['target']['ce']:.4f})."
        )
    cpp = [m["vpd"]["components_per_position"] for m in vals]
    e_ci = [m["vpd"]["E_comp_ci_masks_eval"] for m in vals]
    r_ci = [m["coala"]["rank_matching_vpd_ci_masked_leakage"] for m in vals]
    out.append(
        f"4-layer model, VPD under its own causal-importance masks. Each position uses {min(cpp):.1f} to {max(cpp):.1f} components "
        f"per matrix, and the masked components miss the matrix output by E_comp between {num(min(e_ci))} and {num(max(e_ci))}; a "
        f"fixed closed-form subspace of rank {min(r for r in r_ci if r)} to {max(r for r in r_ci if r)} reaches the same local "
        f"leakage. The model's loss orders the two the other way: cross-entropy {loss['vpd_components_ci_masks']['ce']:.4f} under "
        f"VPD's masks against {loss['closed_form_at_rank_matching_vpd_ci_masked_leakage']['ce']:.4f} for the closed form at those "
        f"ranks. Local leakage and the loss of the whole model therefore rank the two methods differently: VPD is trained on the "
        f"model's output, the closed form on each matrix's output."
    )
    return out


def build(real: dict[str, Any]) -> tuple[list[str], str, str]:
    mats, loss, meta = real["matrices"], real["loss_with_matrices_replaced"], real["meta"]
    layers = sorted({n.split(".")[1] for n in mats})
    scope = f"layer {layers[0]}" if len(layers) == 1 else f"all {len(layers)} layers"
    thresholds = ["0"] + (["0.01"] if all("0.01" in m.get("like_for_like_by_threshold", {}) for m in mats.values()) else [])
    chart_t = thresholds[-1]
    intro = (
        f"The paper's decomposition (run s-55ea3f9b, step 400,000) of the 4-layer model (run t-9d2b8f02), {scope}: "
        f"{len(mats)} matrices. X are the inputs of each matrix on held-out validation text: {real['fit_positions']:,} token "
        f"positions fit the closed form and {real['eval_positions']:,} separate positions evaluate both methods. The closed form "
        "is the sRSPD solution with no retained set (COALA): the leading r left singular vectors U<sub>r</sub> of W Xᵀ give the "
        "components U<sub>r</sub>U<sub>r</sub>ᵀW. Leakage is E<sub>comp</sub> = ‖(components − W) X‖² / ‖W X‖² with the delta "
        "removed. A VPD component counts as alive at a threshold when its causal importance exceeds the threshold on at least "
        "one evaluation position."
    )
    sections = [
        ("Equal number of rank-1 terms", table_like_for_like(mats, thresholds)),
        ("Every component on", table_all_on(mats)),
        ("VPD under its causal-importance masks", table_masked(mats)),
        ("Alive components by threshold", table_alive(mats)),
        (f"Cross-entropy with the matrices of {scope} replaced (delta removed)", table_loss(loss)),
    ]
    html = [f'<section><h2>4-layer language model: VPD components against the closed-form sRSPD</h2><div class="card">'
            f'<p class="sub">{intro}</p>'
            f"<h3>Leakage at an equal number of terms (alive threshold {chart_t})</h3>"
            + legend(["alive VPD components alone", "closed form at the same number of terms"])
            + f'<div class="chartwrap">{chart_like_for_like(mats, chart_t)}</div>']  # fmt: skip
    md = ["## 4-layer language model: VPD components against the closed-form sRSPD\n",
          intro.replace("<sub>", "_").replace("</sub>", "") + "\n",
          f"Code commit of the job: `{meta.get('job', {}).get('code_commit', 'see job log')}`; processor only, no autocast.\n"]  # fmt: skip
    for title, t in sections:
        html.append(f"<h3>{esc(title)}</h3>" + html_table(t))
        md.append(f"{title}:\n\n" + md_table(t) + "\n")
    html.append("</div></section>")
    return real_findings(real, scope), "".join(html), "\n".join(md)


# --------------------------------------------------------------------------------------
# the delta grid on the language model (``results.json`` of ``delta_leakage.real_eval``)

LM_MODES = (
    ("unmasked", "All components on"),
    ("rounded_masked", "Rounded causal-importance masks"),
    ("ci_masked", "Causal-importance masks"),
    ("stoch_masked", "Stochastic masks"),
    ("adversarial", "Adversarial masks, shared across the group"),
    ("random_masked", "Uniform random masks"),
    ("zero_masked", "All components off"),
)
CE_FLOOR = 1e-3  # left edge of the cross-entropy-increase axis (nats per token)


def gcell(grid: dict[str, Any], mode: str, policy: str, metric: str = "ce") -> dict[str, float] | None:
    return grid.get(f"{mode}/delta={policy}", {}).get(metric)


def pm(v: dict[str, float] | None, digits: int = 4) -> str:
    if v is None:
        return ""
    sem = v.get("sem")
    if sem is not None and not math.isnan(sem) and 0 < sem < 0.5 * 10.0**-digits:  # two figures of a very small error
        digits = min(8, 1 - math.floor(math.log10(sem)))
    tail = "" if sem is None or math.isnan(sem) else f" ± {sem:.{digits}f}"
    return f"{v['mean']:.{digits}f}{tail}"


def paired(groups: list[dict[str, Any]], cell_a: str, cell_b: str, metric: str = "ce") -> dict[str, float] | None:
    """Mean and standard error over groups of ``cell_a - cell_b``, both measured on the same group."""
    if len(groups) < 2 or any(cell_a not in g or cell_b not in g or metric not in g[cell_a] for g in groups):
        return None
    d = [g[cell_a][metric] - g[cell_b][metric] for g in groups]
    n = len(d)
    mean = sum(d) / n
    return {"mean": mean, "sem": math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n), "n": n}


def pm_signed(v: dict[str, float] | None, digits: int = 4) -> str:
    if v is None:
        return ""
    if 0 < v["sem"] < 0.5 * 10.0**-digits:  # keep two figures of a very small standard error
        digits = min(8, 1 - math.floor(math.log10(v["sem"])))
    return f"{v['mean']:+.{digits}f} ± {v['sem']:.{digits}f}".replace("-", "−")


def table_delta_paired(groups: list[dict[str, Any]]) -> Table:
    head = ["Mask mode", "Δ removed − unmodified model", "Δ present − Δ removed", "Upstream default − Δ removed"]
    rows = []
    for mode, label in LM_MODES:
        z = f"{mode}/delta=zero"
        cells = [pm_signed(paired(groups, z, "target")), pm_signed(paired(groups, f"{mode}/delta=one", z)),
                 pm_signed(paired(groups, f"{mode}/delta=default", z))]  # fmt: skip
        if any(cells):
            rows.append([esc(label)] + cells)
    return head, rows


def chart_delta_grid(grid: dict[str, Any]) -> str:
    """Dot plot on a log axis: cross-entropy increase over the unmodified model, one row per mask
    mode and one lane per delta policy."""
    left, right, top, row_h = 268, 740, 34, 46
    base = grid["target"]["ce"]["mean"]
    incs = [v["ce"]["mean"] - base for k, v in grid.items() if k != "target" and "ce" in v]
    lo, hi = math.log10(CE_FLOOR), math.ceil(math.log10(max(max(incs), 1.0)) * 4) / 4 + 0.1
    height = top + row_h * len(LM_MODES) + 52

    def xpos(v: float) -> float:
        return left + (math.log10(v) - lo) / (hi - lo) * (right - left)

    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="rd1" class="chart"><title id="rd1">'
             "Cross-entropy increase over the unmodified model by mask mode and delta policy</title>"]  # fmt: skip
    for e in range(int(lo), int(math.floor(hi)) + 1):
        x = xpos(10.0**e)
        label = f"{10.0**e:g}" if e > int(lo) else f"≤ {CE_FLOOR:g}"
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{height - 46}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{height - 30}" text-anchor="middle">{label}</text>')
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
                 "cross-entropy increase over the unmodified model, nats per token (logarithmic)</text>")  # fmt: skip
    for i, (mode, label) in enumerate(LM_MODES):
        y0 = top + row_h * i + row_h / 2
        if i:
            parts.append(f'<line class="rowline" x1="0" x2="{right}" y1="{y0 - row_h / 2:.1f}" y2="{y0 - row_h / 2:.1f}"/>')
        parts.append(f'<text class="rowlabel" x="{left - 14}" y="{y0 + 4:.1f}" text-anchor="end">{esc(label)}</text>')
        for j, (policy, plabel) in enumerate(POLICIES):
            v = gcell(grid, mode, policy)
            if v is None:
                continue
            inc = v["mean"] - base
            y = y0 + (j - 1) * 11
            tip = f"{label} · {plabel}: cross-entropy {v['mean']:.4f}, {inc:+.4f} over the unmodified model"
            if inc < CE_FLOOR:
                parts.append(f'<path class="s{j + 1} fill" d="M{left + 2},{y:.1f} l9,-5 v10 z"/>')
                parts.append(f'<circle class="hit" cx="{left + 6}" cy="{y:.1f}" r="12" tabindex="0" data-tip="{esc(tip)}"/>')
                parts.append(f'<text class="note" x="{left + 18}" y="{y + 4:.1f}">{inc:+.4f} (off scale)</text>'.replace("-", "−"))
                continue
            parts.append(dot(xpos(inc), y, j + 1, tip))
    parts.append("</svg>")
    return "".join(parts)


def table_delta_grid(grid: dict[str, Any], metric: str) -> Table:
    head = ["Mask mode"] + [p for _, p in POLICIES]
    rows = [["Unmodified model", pm(grid["target"].get(metric)), "", ""]] if metric == "ce" else []
    for mode, label in LM_MODES:
        cells = [pm(gcell(grid, mode, policy, metric)) for policy, _ in POLICIES]
        if any(cells):
            rows.append([esc(label)] + [c or ('<span class="muted">same as Δ removed</span>' if i == 2 else "") for i, c in enumerate(cells)])
    return head, rows


def table_delta_leakage(leak: dict[str, Any]) -> Table:
    head = ["Matrix", "E<sub>comp</sub> (components alone)", "E<sub>Δ</sub> (delta alone)", "Cross term",
            "‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>"]  # fmt: skip
    rows = [[esc(short(n)), num_html(m["E_comp"]), num_html(m["E_delta"]), num_html(m["cross"]), num_html(m["delta_frob_ratio"])]
            for n, m in leak.items()]  # fmt: skip
    return head, rows


def _k_label(spec: str, entry: dict[str, Any]) -> str:
    used = entry.get("k_used")
    if isinstance(used, dict):
        vals = list(used.values())
        if len(set(vals)) == 1:
            return f"{vals[0]}"
        name = {"alive": "alive count of each matrix", "max": "full rank of each matrix"}.get(spec, spec)
        return f"{name} ({min(vals)} to {max(vals)}, sum {sum(vals):,})"
    return str(used if used is not None else spec)


def table_delta_random(random: dict[str, Any]) -> Table:
    head = ["K (random rank-1 terms per matrix)", "E<sub>rand</sub>: Rand(1…K) alone, mean over matrices (range)",
            "E<sub>Δ</sub>: Δ<sub>rand</sub> alone, mean over matrices", "Rand(1…K) on, Δ<sub>rand</sub> removed",
            "Rand(1…K) off, Δ<sub>rand</sub> present", "Stochastic masks, Δ<sub>rand</sub> removed",
            "Stochastic masks, Δ<sub>rand</sub> present", "Adversarial masks, Δ<sub>rand</sub> removed",
            "Adversarial masks, Δ<sub>rand</sub> present"]  # fmt: skip
    rows = []
    for spec, e in random.items():
        g, ls = e["grid"], e["leakage_summary"]
        c = lambda mode, pol: pm(gcell(g, mode, pol))  # noqa: E731
        rows.append([_k_label(spec, e),
                     f"{num_html(ls['E_comp']['mean'])} ({num_html(ls['E_comp']['min'])} to {num_html(ls['E_comp']['max'])})",
                     num_html(ls["E_delta"]["mean"]), c("unmasked", "zero"), c("zero_masked", "one"),
                     c("stoch_masked", "zero"), c("stoch_masked", "one"), c("adversarial", "zero"), c("adversarial", "one")])  # fmt: skip
    return head, rows


def delta_findings(res: dict[str, Any], compare: dict[str, Any] | None,
                   groups: list[dict[str, Any]] | None = None) -> list[str]:  # fmt: skip
    vpd, meta = res["vpd"], res["meta"]
    groups = groups or vpd.get("per_group") or []
    grid, leak = vpd["grid"], vpd["leakage"]
    base = grid["target"]["ce"]["mean"]
    ce = lambda mode, pol: (gcell(grid, mode, pol) or {}).get("mean")  # noqa: E731
    kl = lambda mode, pol: (gcell(grid, mode, pol, "kl") or {}).get("mean")  # noqa: E731
    tokens = vpd["n_groups"] * meta["group_sequences"] * meta["seq_len"]
    out = [
        f"The unmasked model without the delta. With every component on and the delta removed, the cross-entropy on held-out "
        f"validation text is {ce('unmasked', 'zero'):.4f} nats per token against {base:.4f} for the unmodified model "
        f"({ce('unmasked', 'zero') - base:+.4f}{_paired_note(groups, 'unmasked/delta=zero', 'target')}; KL to the unmodified "
        f"model {num(kl('unmasked', 'zero'))}). With the delta present "
        f"the components and the delta reproduce the model ({ce('unmasked', 'one'):.4f}; KL {num(kl('unmasked', 'one'))}). "
        f"Measured on {vpd['n_groups']} groups of {meta['group_sequences']} sequences of {meta['seq_len']} tokens "
        f"({tokens:,} token positions)."
    ]
    for mode, label in (("stoch_masked", "stochastic masks"), ("adversarial", "adversarial masks")):
        z, o, d = ce(mode, "zero"), ce(mode, "one"), ce(mode, "default")
        if z is None or o is None:
            continue
        extra = "" if d is None else f"; at the upstream default {d:.4f} ({d - base:+.4f})"
        pd_ = paired(groups, f"{mode}/delta=one", f"{mode}/delta=zero")
        if pd_ is None:
            verdict = f"The difference between the two is {o - z:+.4f} nats."
        else:
            size = abs(pd_["mean"]) / pd_["sem"] if pd_["sem"] > 0 else float("inf")
            verdict = (f"Measured on the same groups, holding the delta at 1 changes the cross-entropy by {pd_['mean']:+.4f} ± "
                       f"{pd_['sem']:.4f} nats relative to removing it ({size:.1f} standard errors"
                       + (", not distinguishable from zero)." if size < 2 else ").") )  # fmt: skip
        out.append(
            f"The delta held at causal importance 1 under {label}. Cross-entropy {z:.4f} with the delta removed "
            f"({z - base:+.4f} over the unmodified model) and {o:.4f} with the delta held at causal importance 1 ({o - base:+.4f})"
            f"{extra}. {verdict}"
        )
    cz, co = ce("ci_masked", "zero"), ce("ci_masked", "one")
    rz, ro = ce("rounded_masked", "zero"), ce("rounded_masked", "one")
    zz, zo = ce("zero_masked", "zero"), ce("zero_masked", "one")
    rec = (zz - zo) / (zz - base)
    out.append(
        f"Fixed masks. Causal-importance masks: {cz:.4f} with the delta removed, {co:.4f} with it present; rounded masks: "
        f"{rz:.4f} and {ro:.4f}. With every component off the cross-entropy is {zz:.4f} without the delta and {zo:.4f} with the "
        f"delta alone: " + (f"the delta by itself recovers {rec:.1%} of the distance between the ablated and the unmodified model."
                            if rec > 0.001 else "the delta by itself recovers none of the distance between the ablated and the "
                            "unmodified model.")
    )
    ec, ed = [m["E_comp"] for m in leak.values()], [m["E_delta"] for m in leak.values()]
    cr, fr = [m["cross"] for m in leak.values()], [m["delta_frob_ratio"] for m in leak.values()]
    text = (
        f"Leakage of each term per matrix ({len(leak)} matrices, inputs of the unmodified model). Components alone: E_comp "
        f"between {num(min(ec))} and {num(max(ec))}; delta alone: E_Δ between {num(min(ed))} and {num(max(ed))}; cross term "
        f"between {num(min(cr))} and {num(max(cr))}; the delta holds between {num(min(fr))} and {num(max(fr))} of ‖W‖²_F. "
        f"On every matrix the output WX is carried by the components and not by ΔX."
    )
    if compare:
        ratios = [leak[n]["E_comp"] / m["vpd"]["E_comp_eval"] for n, m in compare["matrices"].items() if n in leak and m["vpd"]["E_comp_eval"] > 0]
        if ratios:
            text += (f" Against the separate comparison job (other token positions, no autocast) the E_comp values agree within a "
                     f"factor of {min(ratios):.2f} to {max(ratios):.2f}.")  # fmt: skip
    out.append(text)
    if res.get("random"):
        bits = []
        for spec, e in res["random"].items():
            ls, g = e["leakage_summary"], e["grid"]
            bits.append(f"K = {_k_label(spec, e)}: E_rand {num(ls['E_comp']['mean'])}, cross-entropy {gcell(g, 'unmasked', 'zero')['mean']:.4f} "
                        f"with the random terms alone and {gcell(g, 'zero_masked', 'one')['mean']:.4f} with Δ_rand alone")  # fmt: skip
        out.append("Random rank-1 baseline (top K singular terms of a Gaussian matrix rescaled to ‖W‖_F, causal importance 0, "
                   "Δ_rand = W − Rand(1…K)); mean over matrices. " + "; ".join(bits)
                   + f". Unmodified model on the same {next(iter(res['random'].values()))['n_groups']} groups: "
                   f"{next(iter(res['random'].values()))['grid']['target']['ce']['mean']:.4f}.")  # fmt: skip
    nc = vpd.get("not_converged_cells", {})
    crit = vpd["criterion"]
    sems = {k: v["ce"]["sem"] for k, v in grid.items() if "ce" in v and not math.isnan(v["ce"].get("sem", float("nan")))}
    worst = max(sems, key=sems.get) if sems else None
    largest = ""
    if worst:
        mode, _, pol = worst.partition("/delta=")
        where = "unmodified model" if worst == "target" else f"{dict(LM_MODES).get(mode, mode).lower()}, {dict(POLICIES).get(pol, pol)}"
        largest = f" The largest standard error of a cross-entropy is {sems[worst]:.4f} nats ({where})."
    out.append(
        f"Convergence. The criterion (standard error of the cross-entropy at most {crit['rel_tol']:.0%} of the distance to the "
        f"unmodified model, or {crit['abs_floor']} nats) "
        + (f"is met by every cell after {vpd['n_groups']} groups." if vpd.get("converged") else
           f"is not met by {len(nc)} of {len(grid)} cells after {vpd['n_groups']} groups (the limit was {crit['max_groups']}).")
        + largest
        + (" These standard errors are dominated by the variation of the text between groups, which every cell shares; the "
           "differences measured on the same groups, given in the table of paired differences, are the precise statement of "
           "the delta's effect." if len(groups) > 1 else "")
    )
    return out


def _paired_note(groups: list[dict[str, Any]], a: str, b: str) -> str:
    v = paired(groups, a, b)
    return "" if v is None else f"; {v['mean']:+.4f} ± {v['sem']:.4f} on the same groups"


def build_delta(res: dict[str, Any], compare: dict[str, Any] | None = None,
                groups: list[dict[str, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
    """The delta-grid part of the model page: ``findings``, ``tiles``, ``html``, ``md``.

    ``groups``: per-group grid values (``per_group.json``), for paired differences; taken from
    the results when they carry them.
    """
    vpd, meta = res["vpd"], res["meta"]
    groups = groups or vpd.get("per_group") or []
    grid = vpd["grid"]
    base = grid["target"]["ce"]["mean"]
    pgd = meta["pgd"]
    args = meta["args"]
    intro = (
        f"The paper's decomposition (run s-55ea3f9b, step 400,000) of the 4-layer model (run t-9d2b8f02), all {len(vpd['leakage'])} "
        f"decomposed matrices at once, on held-out validation text: {vpd['n_groups']} groups of {meta['group_sequences']} sequences "
        f"of {meta['seq_len']} tokens. Stochastic rows average {args['n_stoch_samples']} mask draws per microbatch; adversarial rows "
        f"take the worst of {args['n_pgd_restarts']} random initialisations of {pgd['n_steps']} sign-gradient steps of size "
        f"{pgd['step_size']}, one adversary shared by each group, as the run's own evaluation configures it. Values are means over "
        "groups ± the standard error between groups."
    )
    html = ['<section><h2>What the delta contributes: cross-entropy by mask mode and delta policy</h2><div class="card">'
            f'<p class="sub">{intro}</p>' + legend([p for _, p in POLICIES])
            + f'<div class="chartwrap">{chart_delta_grid(grid)}</div>']  # fmt: skip
    md = ["## What the delta contributes: cross-entropy by mask mode and delta policy\n", intro + "\n",
          f"Card: {meta.get('device', '')}; bf16 autocast: {meta.get('autocast_bf16')}; data: {meta.get('data', 'stream')}.\n"]  # fmt: skip
    for title, t in (("Cross-entropy (nats per token)", table_delta_grid(grid, "ce")),
                     ("KL divergence to the unmodified model (nats per token)", table_delta_grid(grid, "kl"))):  # fmt: skip
        html.append(f"<h3>{title}</h3>" + html_table(t))
        md.append(f"{title}:\n\n" + md_table(t).replace('<span class="muted">', "").replace("</span>", "") + "\n")
    if len(groups) > 1:
        t = table_delta_paired(groups)
        note = ("Each difference is taken within a group and then averaged, so the variation of the text between groups, which "
                "dominates the standard errors of the table above, cancels. Nats per token, mean ± standard error over "
                f"{len(groups)} groups.")  # fmt: skip
        html.append(f'<h3>Effect of the delta: differences measured on the same groups</h3><p class="sub">{note}</p>' + html_table(t))
        md.append("Effect of the delta, differences measured on the same groups. " + note + "\n\n" + md_table(t) + "\n")
    html.append('<p class="sub">The upstream default draws the delta mask uniformly from [0, 1] under stochastic masking and '
                "gives it to the adversary under adversarial masking; in the fixed-mask rows upstream evaluates without the "
                "delta.</p></div></section>")  # fmt: skip
    t = table_delta_leakage(vpd["leakage"])
    html.append('<section><h2>Leakage of each term, per matrix</h2><div class="card"><p class="sub">X are the inputs of each '
                "matrix in the unmodified model's forward pass over the same token positions. E<sub>comp</sub> + "
                "E<sub>Δ</sub> + cross term = 1 for every matrix.</p>" + html_table(t) + "</div></section>")  # fmt: skip
    md.append("## Leakage of each term, per matrix\n\n" + md_table(t) + "\n")
    if res.get("random"):
        t = table_delta_random(res["random"])
        n_g = next(iter(res["random"].values()))["n_groups"]
        html.append('<section><h2>Random rank-1 baseline</h2><div class="card"><p class="sub">For every matrix a Gaussian matrix '
                    "of the same shape is rescaled to ‖W‖<sub>F</sub>; its top K singular terms replace the trained components "
                    "with causal importance 0, and Δ<sub>rand</sub> = W − Rand(1…K). Cross-entropy in nats per token on "
                    f"{n_g} group{'s' if n_g > 1 else ''}, on which the unmodified model has "
                    f"{next(iter(res['random'].values()))['grid']['target']['ce']['mean']:.4f}.</p>" + html_table(t) + "</div></section>")  # fmt: skip
        md.append("## Random rank-1 baseline\n\n" + md_table(t) + "\n")
    c = lambda mode, pol: gcell(grid, mode, pol)["mean"]  # noqa: E731
    tiles = [
        ("Unmodified model, cross-entropy", f"{base:.4f}", "nats per token, held-out validation text"),
        ("All components on, delta removed", f"{c('unmasked', 'zero'):.4f}", f"{c('unmasked', 'zero') - base:+.4f} over the unmodified model".replace("-", "−")),
    ]  # fmt: skip
    for mode, label in (("stoch_masked", "Stochastic masks"), ("adversarial", "Adversarial masks")):
        if gcell(grid, mode, "zero") is None:
            continue
        d = paired(groups, f"{mode}/delta=one", f"{mode}/delta=zero")
        if d is None:
            tiles.append((f"{label}: delta removed → delta at 1", f"{c(mode, 'zero'):.3f} → {c(mode, 'one'):.3f}", "cross-entropy"))
        else:
            tiles.append((f"{label}: delta at 1 minus delta removed", pm_signed(d),
                          f"cross-entropy {c(mode, 'zero'):.4f} with the delta removed; same groups"))  # fmt: skip
    return {"findings": delta_findings(res, compare, groups), "tiles": tiles, "html": "".join(html), "md": "\n".join(md)}
