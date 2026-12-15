"""Report sections for the sparsity sweep, the closed-form sRSPD (COALA) and the noise conditions.

Everything is computed from result files; ``build`` returns the extra findings and the sections
as HTML and as Markdown. Used by ``delta_leakage.html_report``.
"""

from __future__ import annotations

import math
from typing import Any

from delta_leakage.html_report import cell, dot, esc, legend, num, num_html, stats

Table = tuple[list[str], list[list[str]]]
LAM_MIN_EXP = -32  # left edge of the lambda axes


def html_table(t: Table) -> str:
    head = "<tr>" + "".join(f"<th>{h}</th>" for h in t[0]) + "</tr>"
    rows = "".join(
        "<tr>" + f'<th scope="row">{r[0]}</th>' + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in t[1]
    )
    return f'<div class="scroll"><table>{head}{rows}</table></div>'


def md_table(t: Table) -> str:
    def clean(s: str) -> str:
        for a, b in (("<sub>", "_"), ("</sub>", ""), ("<sup>", "^"), ("</sup>", ""), ("−", "-"), ("|", "/")):
            s = s.replace(a, b)
        return s

    lines = ["| " + " | ".join(clean(h) for h in t[0]) + " |", "|" + " --- |" * len(t[0])]
    lines += ["| " + " | ".join(clean(c) for c in r) + " |" for r in t[1]]
    return "\n".join(lines)


def decades(lo: float, hi: float) -> float:
    return math.log10(hi) - math.log10(max(lo, 10.0**LAM_MIN_EXP * 1e-8))


def coeff_label(c: float) -> str:
    mant, exp = f"{c:.0e}".split("e")
    return f"{mant} × 10<sup>{int(exp)}</sup>".replace("-", "−")


# --------------------------------------------------------------------------------------
# charts


def _frame(left: int, right: int, top: int, bottom: int, ymax: float, yticks: list[int]) -> tuple[list[str], Any]:
    def ypos(v: float) -> float:
        return bottom - v / ymax * (bottom - top)

    parts = []
    for i, t in enumerate(yticks):
        parts.append(f'<line class="{"base" if i == 0 else "grid"}" x1="{left}" x2="{right}" y1="{ypos(t):.1f}" y2="{ypos(t):.1f}"/>')
        parts.append(f'<text class="tick" x="{left - 8}" y="{ypos(t) + 4:.1f}" text-anchor="end">{t}</text>')
    return parts, ypos


def chart_sweep(sweep: list[dict[str, Any]], true_rank: int) -> str:
    left, right, top, bottom = 48, 350, 16, 220
    cs = [r["r"]["args"]["importance_coeff"] for r in sweep]
    lo, hi = math.floor(math.log10(min(cs))), math.ceil(math.log10(max(cs)))

    def xpos(c: float) -> float:
        return left + (math.log10(c) - lo) / max(hi - lo, 1) * (right - left)

    parts = ['<svg viewBox="0 0 372 262" role="img" aria-labelledby="gs1" class="chart small"><title id="gs1">'
             "VPD alive components against sparsity coefficient</title>"]  # fmt: skip
    frame, ypos = _frame(left, right, top, bottom, 500, [0, 100, 200, 300, 400, 500])
    parts += frame
    for e in range(lo, hi + 1):
        parts.append(f'<text class="tick" x="{xpos(10.0**e):.1f}" y="{bottom + 18}" text-anchor="middle">1e{e}</text>')
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{bottom + 38}" text-anchor="middle">sparsity coefficient (logarithmic)</text>')
    parts.append(f'<line class="ref" x1="{left}" x2="{right}" y1="{ypos(true_rank):.1f}" y2="{ypos(true_rank):.1f}"/>')
    parts.append(f'<text class="note" x="{left + 6}" y="{ypos(true_rank) - 6:.1f}">true rank: {true_rank}</text>')
    pts = [(xpos(c), ypos(r["r"]["recovery"]["n_alive"]), c, r["r"]["recovery"]["n_alive"]) for c, r in zip(cs, sweep, strict=True)]
    parts.append(f'<polyline class="s1 line thin" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}"/>')
    parts += [dot(x, y, 1, f"sparsity coefficient {c:g}: {n} alive components") for x, y, c, n in pts]
    parts.append("</svg>")
    return "".join(parts)


def _lam_x(left: int, right: int):
    def xpos(v: float) -> float:
        e = max(math.log10(v), LAM_MIN_EXP) if v > 0 else LAM_MIN_EXP
        return left + (e - LAM_MIN_EXP) / (0 - LAM_MIN_EXP) * (right - left)

    return xpos


def _lam_ticks(xpos, y: float) -> list[str]:
    return [
        f'<text class="tick" x="{xpos(10.0**e):.1f}" y="{y}" text-anchor="middle">{"1" if e == 0 else f"1e{e}"}</text>'
        for e in range(LAM_MIN_EXP, 1, 8)
    ]


def chart_rank_curve(seeds: dict[str, Any], true_rank: int) -> str:
    left, right, top, bottom = 48, 350, 16, 220
    xpos = _lam_x(left, right)
    parts = ['<svg viewBox="0 0 372 262" role="img" aria-labelledby="gs2" class="chart small"><title id="gs2">'
             "Closed-form recovered rank against the rank penalty</title>"]  # fmt: skip
    frame, ypos = _frame(left, right, top, bottom, 500, [0, 100, 200, 300, 400, 500])
    parts += frame + _lam_ticks(xpos, bottom + 18)
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{bottom + 38}" text-anchor="middle">rank penalty λ / σ₁² (logarithmic)</text>')
    parts.append(f'<line class="ref" x1="{left}" x2="{right}" y1="{ypos(true_rank):.1f}" y2="{ypos(true_rank):.1f}"/>')
    parts.append(f'<text class="note" x="{left + 60}" y="{ypos(true_rank) + 16:.1f}">true rank: {true_rank}</text>')
    for i, (seed, entry) in enumerate(seeds.items()):
        s2 = sorted(entry["s2_rel"])  # ascending: the rank drops by one at each value
        r = len(s2)
        pts = [(xpos(0.0), ypos(r))]
        for v in s2:
            x = xpos(v)
            pts.append((x, ypos(r)))
            r -= 1
            pts.append((x, ypos(r)))
        cls = "s2 line" if i == 0 else "s2 line thin"
        parts.append(f'<polyline class="{cls}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        lo_i, hi_i = entry["true_rank_interval"]
        if i == 0:
            mid = math.sqrt(max(lo_i, 10.0**LAM_MIN_EXP) * hi_i)
            parts.append(dot(xpos(mid), ypos(true_rank), 2, f"seed {seed}: exactly {true_rank} for λ/σ₁² from {num(lo_i)} to {num(hi_i)}"))
    parts.append("</svg>")
    return "".join(parts)


def chart_gap(conditions: dict[str, Any], true_rank: int) -> str:
    """One floating bar per condition: the range of the rank penalty that returns the true rank."""
    left, right, top, row_h = 210, 600, 14, 34
    names = list(conditions)
    height = top + row_h * len(names) + 46
    xpos = _lam_x(left, right)
    parts = [f'<svg viewBox="0 0 760 {height}" role="img" aria-labelledby="gs3" class="chart"><title id="gs3">'
             f"Range of the rank penalty for which the closed form returns rank {true_rank}</title>"]  # fmt: skip
    for e in range(LAM_MIN_EXP, 1, 8):
        x = xpos(10.0**e)
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{height - 44}"/>')
    parts += _lam_ticks(xpos, height - 28)
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">rank penalty λ / σ₁² (logarithmic)</text>')
    for i, name in enumerate(names):
        y = top + row_h * i + row_h / 2
        seeds = conditions[name]["seeds"]
        los = [s["true_rank_interval"][0] for s in seeds.values()]
        his = [s["true_rank_interval"][1] for s in seeds.values()]
        lo = 10 ** (sum(math.log10(max(v, 10.0**LAM_MIN_EXP)) for v in los) / len(los))
        hi = 10 ** (sum(math.log10(v) for v in his) / len(his))
        x0, x1 = xpos(lo), max(xpos(hi), xpos(lo) + 2)
        d = sum(decades(a, b) for a, b in zip(los, his, strict=True)) / len(los)
        parts.append(f'<text class="rowlabel" x="{left - 12}" y="{y + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        parts.append(f'<rect class="fill s2" x="{x0:.1f}" y="{y - 5:.1f}" width="{x1 - x0:.1f}" height="10" rx="4"/>')
        parts.append(
            f'<rect class="hit" x="{x0 - 6:.1f}" y="{y - 12:.1f}" width="{x1 - x0 + 12:.1f}" height="24" tabindex="0" '
            f'data-tip="{esc(f"{name}: rank {true_rank} for λ/σ₁² from {num(lo)} to {num(hi)}")}"/>'
        )
        parts.append(f'<text class="endlabel" x="{right + 10}" y="{y + 4:.1f}">{d:.1f} decades</text>')
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------------------
# tables


def table_sweep(sweep: list[dict[str, Any]]) -> Table:
    head = ["Sparsity coefficient", "Alive components", "Matched cosine (mean)", "Components active per input (final)",
            "E<sub>comp</sub>", "‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>", "Stochastic masks, Δ removed"]  # fmt: skip
    rows = []
    for r in sweep:
        rec, leak = r["r"]["recovery"], r["r"]["vpd"]["leakage"]
        l0 = r["evals"][-1]["l0/0.1_lin"] if r["evals"] else float("nan")
        rows.append([coeff_label(r["r"]["args"]["importance_coeff"]), str(rec["n_alive"]), f"{rec['matched_cosine_mean']:.4f}",
                     f"{l0:.2f}", num_html(leak["E_comp"]), num_html(rec["delta_frob_ratio"]),
                     num_html(cell(r, "stoch_masked", "zero"))])  # fmt: skip
    return head, rows


def table_rank(cf: dict[str, Any]) -> Table:
    seeds = cf["conditions"]["clean"]["seeds"]
    lams = [k for k in next(iter(seeds.values()))["rank_at_lam_rel"] if float(k) >= 1e-30]
    head = ["λ / σ₁²"] + [f"r*, seed {s}" for s in seeds]
    def lam_label(k: str) -> str:
        v = float(k)
        return f"10<sup>−{round(-math.log10(v))}</sup>" if v < 0.02 and abs(math.log10(v) - round(math.log10(v))) < 1e-9 else f"{v:g}"

    rows = [[lam_label(k)] + [str(e["rank_at_lam_rel"][k]) for e in seeds.values()] for k in lams]
    return head, rows


def table_sample_sizes(cf: dict[str, Any]) -> Table:
    seeds = cf["conditions"]["clean"]["seeds"]
    sizes = list(next(iter(seeds.values()))["sample_sizes"])
    head = ["Inputs used for the fit", "Singular values above the rounding floor (per seed)",
            "λ / σ₁² range giving exactly 300 (seed 0)", "Effective-rank rule (per seed)"]  # fmt: skip
    rows = []
    for n in sizes:
        es = [e["sample_sizes"][n] for e in seeds.values()]
        iv = es[0]["true_rank_interval"]
        rows.append([f"{int(n):,}", ", ".join(str(e["rank_above_rounding_floor"]) for e in es),
                     "none: fewer inputs than the rank" if iv is None else f"{num_html(iv[0])} to {num_html(iv[1])}",
                     ", ".join(str(e["effective_rank_rule"]) for e in es)])  # fmt: skip
    return head, rows


def _mean(entries: list[dict[str, Any]], fn) -> float:
    return stats([fn(e) for e in entries])["mean"]


METRIC_HEAD = ["E<sub>comp</sub> (components alone)", "E<sub>Δ</sub> (delta alone)", "Cross term",
               "‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>", "Stochastic masks, Δ removed", "Stochastic masks, Δ present",
               "Adversarial masks, Δ removed", "Adversarial masks, Δ present"]  # fmt: skip


def _metric_cells(ms: list[dict[str, Any]]) -> list[str]:
    g = lambda name: (lambda m: m["grid"][name]["rel_mse"]["mean"])  # noqa: E731
    return [
        num_html(_mean(ms, lambda m: m["leakage"]["E_comp"])), num_html(_mean(ms, lambda m: m["leakage"]["E_delta"])),
        num_html(_mean(ms, lambda m: m["leakage"]["cross"])), num_html(_mean(ms, lambda m: m["leakage"]["delta_frob_ratio"])),
        num_html(_mean(ms, g("stoch_masked/delta=zero"))), num_html(_mean(ms, g("stoch_masked/delta=one"))),
        num_html(_mean(ms, g("adversarial/delta=zero"))), num_html(_mean(ms, g("adversarial/delta=one"))),
    ]  # fmt: skip


def table_cf_metrics(cf: dict[str, Any], main: list[dict[str, Any]]) -> Table:
    seeds = cf["conditions"]["clean"]["seeds"]
    common = sorted(set.intersection(*(set(map(int, e["metrics"])) for e in seeds.values())))
    rows = [[f"Closed form, rank {r}"] + _metric_cells([e["metrics"][str(r)] for e in seeds.values()]) for r in common]
    if main:
        vpd = [{"grid": r["r"]["vpd"]["grid"], "leakage": r["r"]["vpd"]["leakage"]} for r in main]
        rows.append([f"VPD, {main[0]['r']['recovery']['n_alive']} alive (trained causal importances)"] + _metric_cells(vpd))
    return ["Components"] + METRIC_HEAD, rows


def noise_key(matrix_noise: float, input_noise: float) -> str:
    if matrix_noise == 0 and input_noise == 0:
        return "clean"
    pct = f"{matrix_noise * 100:g}%"
    return f"matrix and input noise {pct}" if input_noise > 0 else f"matrix noise {pct}"


def table_noise_vpd(noise: list[dict[str, Any]], clean: list[dict[str, Any]]) -> Table:
    head = ["Condition", "Alive components", "Matched cosine (mean)", "E<sub>comp</sub>", "E<sub>Δ</sub>",
            "‖Δ‖²<sub>F</sub> / ‖W‖²<sub>F</sub>", "Share of the noise held by Δ", "Component sum against clean W (output error)",
            "Noisy W against clean W (output error)", "Stochastic masks: Δ present ÷ Δ removed",
            "Adversarial masks: Δ present ÷ Δ removed"]  # fmt: skip
    rows = []
    for r in [*clean[:1], *noise]:
        a, rec, leak = r["r"]["args"], r["r"]["recovery"], r["r"]["vpd"]["leakage"]
        nr = r["r"].get("noise_recovery")
        rows.append([
            noise_key(a.get("matrix_noise", 0.0), a.get("input_noise", 0.0)), str(rec["n_alive"]), f"{rec['matched_cosine_mean']:.4f}",
            num_html(leak["E_comp"]), num_html(leak["E_delta"]), num_html(rec["delta_frob_ratio"]),
            f"{nr['noise_in_delta']:.3f}" if nr else "", num_html(nr["components_vs_clean_rel_mse"]) if nr else "",
            num_html(nr["noisy_weight_vs_clean_rel_mse"]) if nr else "",
            f"{cell(r, 'stoch_masked', 'one') / cell(r, 'stoch_masked', 'zero'):.2f}",
            f"{cell(r, 'adversarial', 'one') / cell(r, 'adversarial', 'zero'):.2f}",
        ])  # fmt: skip
    return head, rows


def table_noise_cf(cf: dict[str, Any], true_rank: int) -> Table:
    head = ["Condition", "Singular values above the rounding floor", "Gap at rank 300 (decades of λ)", "Effective-rank rule",
            "r* at λ/σ₁² = 10<sup>−2</sup>", "r* at λ/σ₁² = 10<sup>−4</sup>", "E<sub>comp</sub> at rank 300",
            "Share of the noise held by Δ at rank 300", "Rank-300 sum against clean W (output error)",
            "Noisy W against clean W (output error)"]  # fmt: skip
    rows = []
    for name, cond in cf["conditions"].items():
        es = list(cond["seeds"].values())
        withm = [e for e in es if "metrics" in e and str(true_rank) in e["metrics"]]
        m = [e["metrics"][str(true_rank)] for e in withm]
        nr = [x["noise_recovery"] for x in m if "noise_recovery" in x]
        rows.append([
            name, ", ".join(str(e["rank_above_rounding_floor"]) for e in es),
            f"{_mean(es, lambda e: decades(*e['true_rank_interval'])):.1f}",
            ", ".join(str(e["effective_rank_rule"]) for e in es),
            ", ".join(str(e["rank_at_lam_rel"]["0.01"]) for e in es), ", ".join(str(e["rank_at_lam_rel"]["0.0001"]) for e in es),
            num_html(_mean(m, lambda x: x["leakage"]["E_comp"])) if m else "",
            f"{_mean(nr, lambda x: x['noise_in_delta']):.3f}" if nr else "",
            num_html(_mean(nr, lambda x: x["components_vs_clean_rel_mse"])) if nr else "",
            num_html(_mean(nr, lambda x: x["noisy_weight_vs_clean_rel_mse"])) if nr else "",
        ])  # fmt: skip
    return head, rows


# --------------------------------------------------------------------------------------
# findings and assembly


def extra_findings(sweep: list[dict[str, Any]], noise: list[dict[str, Any]], cf: dict[str, Any] | None,
                   true_rank: int) -> list[str]:  # fmt: skip
    out = []
    if sweep:
        pairs = [(r["r"]["args"]["importance_coeff"], r["r"]["recovery"]["n_alive"]) for r in sweep]
        exact = [c for c, n in pairs if n == true_rank]
        listing = "; ".join(f"{c:g}: {n}" for c, n in pairs)
        span = (f"Exactly {true_rank} are alive for coefficients from {min(exact):g} to {max(exact):g} "
                f"({len(exact)} of {len(pairs)} tested values)." if exact else f"No tested coefficient gives exactly {true_rank}.")  # fmt: skip
        out.append(f"Sparsity sweep of VPD (500 components allotted, seed 0, 10,000 steps). Alive components by "
                   f"sparsity coefficient: {listing}. {span}")  # fmt: skip
    if cf:
        seeds = cf["conditions"]["clean"]["seeds"]
        ivs = [e["true_rank_interval"] for e in seeds.values()]
        d = [decades(*iv) for iv in ivs]
        out.append(
            f"Closed-form sRSPD without a retained set (COALA on W over the inputs). On the clean toy the rank rule "
            f"r* = #{{σ² > λ}} returns exactly {true_rank} for every λ/σ₁² between the rounding floor "
            f"(about {num(max(iv[0] for iv in ivs))}) and {num(min(iv[1] for iv in ivs))}, a range of about "
            f"{min(d):.0f} decades, in all {len(ivs)} seeds; the effective-rank rule returns "
            f"{', '.join(str(e['effective_rank_rule']) for e in seeds.values())}. No training is involved: one SVD of W Xᵀ."
        )
        m300 = [e["metrics"][str(true_rank)] for e in seeds.values() if "metrics" in e]
        if m300:
            g = lambda n: _mean(m300, lambda m: m["grid"][n]["rel_mse"]["mean"])  # noqa: E731
            out.append(
                f"Same metrics on the closed-form components at rank {true_rank}. Components alone: E_comp = "
                f"{num(_mean(m300, lambda m: m['leakage']['E_comp']))}; delta alone: E_Δ = "
                f"{num(_mean(m300, lambda m: m['leakage']['E_delta']))}; the delta holds "
                f"{num(_mean(m300, lambda m: m['leakage']['delta_frob_ratio']))} of ‖W‖²_F. With causal importance 0, "
                f"stochastic masks give {num(g('stoch_masked/delta=zero'))} with the delta removed and "
                f"{num(g('stoch_masked/delta=one'))} with it present."
            )
    if noise:
        bits = []
        for r in noise:
            a, rec, nr = r["r"]["args"], r["r"]["recovery"], r["r"].get("noise_recovery", {})
            key = noise_key(a.get("matrix_noise", 0.0), a.get("input_noise", 0.0))
            cf_bit = ""
            if cf and key in cf["conditions"]:
                es = list(cf["conditions"][key]["seeds"].values())
                cf_bit = f"; closed-form gap at rank {true_rank}: {_mean(es, lambda e: decades(*e['true_rank_interval'])):.1f} decades"
            bits.append(f"{key}: VPD keeps {rec['n_alive']} alive (matched cosine {rec['matched_cosine_mean']:.3f}, "
                        f"share of the noise held by the delta {nr.get('noise_in_delta', float('nan')):.2f}){cf_bit}")  # fmt: skip
        out.append("Noise (seed 0). " + ". ".join(b[0].upper() + b[1:] for b in bits) + ".")
    return out


def build(sweep: list[dict[str, Any]], noise: list[dict[str, Any]], cf: dict[str, Any] | None,
          main: list[dict[str, Any]], true_rank: int = 300) -> tuple[list[str], str, str]:  # fmt: skip
    """``(findings, html, markdown)`` for whichever of the three inputs exist."""
    sweep = sorted(sweep, key=lambda r: r["r"]["args"]["importance_coeff"])
    noise = sorted(noise, key=lambda r: (r["r"]["args"].get("input_noise", 0) > 0, r["r"]["args"].get("matrix_noise", 0)))
    html: list[str] = []
    md: list[str] = []
    if sweep or cf:
        html.append('<section><h2>Recovered rank: VPD against the closed-form sRSPD</h2><div class="card">'
                    '<p class="sub">Left: VPD is given 500 components and its sparsity coefficient is varied (seed 0). '
                    "Right: the closed-form sRSPD with no retained set, which is COALA applied to W over the inputs; its "
                    "rank penalty λ keeps the singular values of W Xᵀ with σ² above λ (heavy line: seed 0; thin lines: "
                    "seeds 1 and 2). The two penalties are different quantities: only the width of the range that "
                    "returns 300 is comparable.</p>" + legend(["VPD alive components", "closed-form recovered rank r*"])
                    + '<div class="pair">')  # fmt: skip
        md.append("## Recovered rank: VPD against the closed-form sRSPD\n")
        if sweep:
            html.append(f"<div><h3>VPD: alive components</h3>{chart_sweep(sweep, true_rank)}</div>")
        if cf:
            html.append(f"<div><h3>Closed form: recovered rank</h3>{chart_rank_curve(cf['conditions']['clean']['seeds'], true_rank)}</div>")
        html.append("</div>")
        if sweep:
            t = table_sweep(sweep)
            html.append(html_table(t))
            md.append("VPD sparsity sweep (500 components, seed 0):\n\n" + md_table(t) + "\n")
        if cf:
            for title, t in (("Closed-form recovered rank on the clean toy", table_rank(cf)),
                             ("Effect of the number of inputs (clean toy)", table_sample_sizes(cf))):  # fmt: skip
                html.append(f"<h3>{title}</h3>" + html_table(t))
                md.append(f"{title}:\n\n" + md_table(t) + "\n")
        html.append("</div></section>")
    if cf:
        t = table_cf_metrics(cf, main)
        html.append('<section><h2>Closed-form components under the same metrics</h2><div class="card">'
                    '<p class="sub">The leading r left singular vectors U<sub>r</sub> of W Xᵀ give the components '
                    "U<sub>r</sub>(U<sub>r</sub>ᵀW) and the delta W − U<sub>r</sub>U<sub>r</sub>ᵀW. They have no causal "
                    "importances, so the masked cells use causal importance 0, as for the random baseline; the VPD row uses "
                    "its trained causal importances and is shown for the leakage columns. Clean toy, mean across seeds.</p>"
                    + html_table(t) + "</div></section>")  # fmt: skip
        md.append("## Closed-form components under the same metrics\n\n" + md_table(t) + "\n")
    if noise or (cf and len(cf["conditions"]) > 1):
        html.append('<section><h2>Noise</h2><div class="card"><p class="sub">Matrix noise: W = W<sub>300</sub> + σE with '
                    "‖σE‖<sub>F</sub> at the stated fraction of ‖W<sub>300</sub>‖<sub>F</sub>. Input noise: an isotropic "
                    "Gaussian term on all 500 input coordinates at the same relative level. All errors are measured "
                    "against the noisy W, the matrix being decomposed, except the two columns that compare with the "
                    "clean matrix on clean inputs.</p>")  # fmt: skip
        md.append("## Noise\n")
        if cf and len(cf["conditions"]) > 1:
            html.append("<h3>Closed form: range of the rank penalty that returns rank 300</h3>"
                        f'<div class="chartwrap">{chart_gap(cf["conditions"], true_rank)}</div>')  # fmt: skip
            t = table_noise_cf(cf, true_rank)
            html.append(html_table(t))
            md.append("Closed form (per-seed values separated by commas; metrics at rank 300 from seed 0 under noise):\n\n" + md_table(t) + "\n")
        if noise:
            t = table_noise_vpd(noise, main)
            html.append("<h3>VPD, 500 components, seed 0</h3>" + html_table(t))
            md.append("VPD (500 components, seed 0):\n\n" + md_table(t) + "\n")
        html.append("</div></section>")
    return extra_findings(sweep, noise, cf, true_rank), "".join(html), "\n".join(md)


__all__ = ["build", "num"]
