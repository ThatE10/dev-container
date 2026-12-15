"""Report section for the comparison on the 4-layer language model (``layer_compare.json``).

Everything is computed from the result file; ``build`` returns ``(findings, html, markdown)``
in the same form as ``delta_leakage.report_extra.build``.
"""

from __future__ import annotations

import math
from typing import Any

from delta_leakage.html_report import dot, esc, legend, num, num_html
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
