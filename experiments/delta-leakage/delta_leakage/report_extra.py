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


# --------------------------------------------------------------------------------------
# the noise page: sparsity sweep of VPD inside every noise condition, beside the closed form

NOISE_LEVELS = (0.01, 0.1, 0.3)


def _cond(r: dict[str, Any]) -> str:
    a = r["r"]["args"]
    return noise_key(a.get("matrix_noise", 0.0), a.get("input_noise", 0.0))


def by_condition(runs: list[dict[str, Any]]) -> dict[str, dict[float, dict[str, Any]]]:
    """``{condition: {sparsity coefficient: run}}``, conditions in the order of the noise levels."""
    order = ["clean"] + [noise_key(m, 0.0) for m in NOISE_LEVELS] + [noise_key(m, m) for m in NOISE_LEVELS]
    out: dict[str, dict[float, dict[str, Any]]] = {}
    for r in runs:
        out.setdefault(_cond(r), {})[r["r"]["args"]["importance_coeff"]] = r
    return {k: dict(sorted(out[k].items())) for k in sorted(out, key=lambda k: order.index(k) if k in order else 99)}


def exact_range(runs: dict[float, dict[str, Any]], true_rank: int) -> tuple[float, float, int] | None:
    """Smallest and largest tested coefficient with exactly ``true_rank`` alive, and how many such."""
    exact = [c for c, r in runs.items() if r["r"]["recovery"]["n_alive"] == true_rank]
    return (min(exact), max(exact), len(exact)) if exact else None


def chart_noise_sweep(conds: dict[str, dict[float, dict[str, Any]]], clean: dict[float, dict[str, Any]],
                      input_noise: bool, true_rank: int, uid: str) -> str:  # fmt: skip
    """Alive components against the sparsity coefficient: one line per noise level, clean dotted."""
    left, right, top, bottom = 48, 350, 16, 220
    keys = [noise_key(m, m if input_noise else 0.0) for m in NOISE_LEVELS]
    cs = sorted({c for k in keys for c in conds.get(k, {})} | set(clean))
    lo, hi = math.floor(math.log10(min(cs))), math.ceil(math.log10(max(cs)))

    def xpos(c: float) -> float:
        return left + (math.log10(c) - lo) / max(hi - lo, 1) * (right - left)

    what = "matrix and input noise" if input_noise else "matrix noise"
    parts = [f'<svg viewBox="0 0 372 262" role="img" aria-labelledby="{uid}" class="chart small"><title id="{uid}">'
             f"VPD alive components against sparsity coefficient under {what}</title>"]  # fmt: skip
    frame, ypos = _frame(left, right, top, bottom, 500, [0, 100, 200, 300, 400, 500])
    parts += frame
    for e in range(lo, hi + 1):
        parts.append(f'<text class="tick" x="{xpos(10.0**e):.1f}" y="{bottom + 18}" text-anchor="middle">1e{e}</text>')
    parts.append(f'<text class="axis" x="{(left + right) / 2:.0f}" y="{bottom + 38}" text-anchor="middle">sparsity coefficient (logarithmic)</text>')
    if clean:
        pts = " ".join(f"{xpos(c):.1f},{ypos(min(r['r']['recovery']['n_alive'], 500)):.1f}" for c, r in clean.items())
        parts.append(f'<polyline class="line cleanref" points="{pts}"/>')
    for i, k in enumerate(keys):
        runs = conds.get(k, {})
        if not runs:
            continue
        pts = [(xpos(c) + (i - 1) * 3, ypos(r["r"]["recovery"]["n_alive"]), c, r["r"]["recovery"]["n_alive"]) for c, r in runs.items()]
        parts.append(f'<polyline class="s{i + 1} line thin" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}"/>')
        parts += [dot(x, y, i + 1, f"{k}, sparsity coefficient {c:g}: {n} alive components") for x, y, c, n in pts]
    parts.append("</svg>")
    return "".join(parts)


def _by_coeff_table(conds: dict[str, dict[float, dict[str, Any]]], fn, first: str) -> Table:
    cs = sorted({c for runs in conds.values() for c in runs})
    head = [first] + [k[0].upper() + k[1:] for k in conds]
    rows = [[coeff_label(c)] + [fn(conds[k][c]) if c in conds[k] else "" for k in conds] for c in cs]
    return head, rows


def _cos(r: dict[str, Any]) -> float:
    v = r["r"]["recovery"].get("matched_cosine_mean")
    return float("nan") if v is None or r["r"]["recovery"]["n_alive"] == 0 else v


def table_noise_summary(conds: dict[str, dict[float, dict[str, Any]]], cf: dict[str, Any] | None, true_rank: int) -> Table:
    head = ["Condition", f"VPD: coefficients returning exactly {true_rank}", "VPD: width of that range (decades)",
            "VPD: coefficients tested", "VPD: highest matched cosine (at coefficient)",
            f"Closed form: range of λ returning {true_rank} (decades)", "Closed form: singular values above the rounding floor"]  # fmt: skip
    rows = []
    for k, runs in conds.items():
        ex = exact_range(runs, true_rank)
        ok = {c: _cos(r) for c, r in runs.items() if not math.isnan(_cos(r))}
        best = max(ok, key=ok.get) if ok else None
        cf_d = cf_n = ""
        if cf and k in cf["conditions"]:
            es = list(cf["conditions"][k]["seeds"].values())
            cf_d = f"{_mean(es, lambda e: decades(*e['true_rank_interval'])):.1f}"
            cf_n = ", ".join(str(e["rank_above_rounding_floor"]) for e in es)
        rows.append([
            k[0].upper() + k[1:],
            "none" if ex is None else (f"{ex[0]:g}" if ex[0] == ex[1] else f"{ex[0]:g} to {ex[1]:g}") + f" ({ex[2]} of {len(runs)})",
            "" if ex is None else f"{math.log10(ex[1] / ex[0]):.1f}", str(len(runs)),
            "" if best is None else f"{ok[best]:.4f} ({best:g})", cf_d, cf_n,
        ])  # fmt: skip
    return head, rows


def noise_findings(conds: dict[str, dict[float, dict[str, Any]]], at_default: list[dict[str, Any]],
                   cf: dict[str, Any] | None, true_rank: int) -> list[str]:  # fmt: skip
    out = []
    noisy = {k: v for k, v in conds.items() if k != "clean"}
    if noisy:
        bits = []
        for k, runs in conds.items():
            ex = exact_range(runs, true_rank)
            bits.append((k, "none" if ex is None else f"{ex[0]:g}" if ex[0] == ex[1] else f"{ex[0]:g} to {ex[1]:g}"))
        if len({b for _, b in bits}) == 1:
            ranges = f"{bits[0][1]} in every condition" + (", the same range as without noise" if "clean" in conds else "")
        else:
            ranges = "; ".join(f"{k}: {b}" for k, b in bits)
        n_exact = sum(1 for runs in noisy.values() if exact_range(runs, true_rank))
        small = [r["r"]["recovery"]["n_alive"] for runs in noisy.values() for c, r in runs.items() if c == min(runs)]
        dead = sorted({c for runs in noisy.values() for c, r in runs.items() if r["r"]["recovery"]["n_alive"] == 0})
        out.append(
            f"Sparsity sweep of VPD under noise (500 components allotted, seed 0, 10,000 steps, {sum(len(v) for v in noisy.values())} "
            f"trainings in {len(noisy)} noise conditions). A coefficient that returns exactly {true_rank} alive components exists in "
            f"{n_exact} of {len(noisy)} noise conditions. Tested coefficients that return exactly {true_rank}: " + ranges
            + f". At the smallest coefficient the noise conditions keep {min(small)} to {max(small)} components alive"
            + (f"; every component dies at {' and '.join(f'{c:g}' for c in dead)} in at least one condition." if dead else ".")
        )
        cos_bits = []
        for k, runs in noisy.items():
            ok = {c: _cos(r) for c, r in runs.items() if not math.isnan(_cos(r))}
            if ok:
                best = max(ok, key=ok.get)
                cos_bits.append(f"{k}: {ok[best]:.3f} at {best:g}")
        if cos_bits:
            out.append("Recovery of the true terms under noise. Highest mean matched cosine between the alive components and the "
                       f"{true_rank} true rank-1 terms, with the coefficient that attains it: " + "; ".join(cos_bits) + ".")  # fmt: skip
    if cf:
        gaps = []
        for k, cond in cf["conditions"].items():
            es = list(cond["seeds"].values())
            gaps.append(f"{k}: {_mean(es, lambda e: decades(*e['true_rank_interval'])):.1f}")
        out.append(
            f"Closed-form sRSPD without a retained set (COALA on W over the inputs; one SVD, no training). Width of the range of the "
            f"rank penalty λ for which r* = #{{σ² > λ}} equals {true_rank}, in decades: " + "; ".join(gaps) + ". Matrix noise alone "
            f"leaves the rank of W Xᵀ at {true_rank}, because the inputs span only {true_rank} directions; input noise makes W Xᵀ "
            "full rank, and the range then narrows with the noise level."
        )
    if cf and noisy:
        vw = {k: math.log10(ex[1] / ex[0]) for k, runs in conds.items() if (ex := exact_range(runs, true_rank))}
        cw = {k: _mean(list(c["seeds"].values()), lambda e: decades(*e["true_rank_interval"])) for k, c in cf["conditions"].items()}
        both = [k for k in noisy if k in vw and k in cw]
        if both:
            narrow = min(both, key=lambda k: cw[k])
            out.append(
                f"Widths of the two ranges compared. Across the noise conditions VPD returns exactly {true_rank} over "
                f"{min(vw[k] for k in both):.1f} to {max(vw[k] for k in both):.1f} decades of its sparsity coefficient"
                + (f" (without noise: {vw['clean']:.1f})" if "clean" in vw else "")
                + f", a lower bound at the half-decade resolution of the grid; the closed form's range of λ shrinks from "
                f"{max(cw[k] for k in both):.1f} to {min(cw[k] for k in both):.1f} decades"
                + (f" (without noise: {cw['clean']:.1f})" if "clean" in cw else "")
                + f". In the narrowest condition for the closed form ({narrow}) the widths are {vw[narrow]:.1f} decades for VPD "
                f"and {cw[narrow]:.1f} for the closed form. The two penalties are different quantities, so the comparison "
                "concerns only how much tuning each method needs to return the true rank."
            )
    if at_default:
        bits, shares = [], []
        for r in at_default:
            nr = r["r"].get("noise_recovery") or {}
            if nr:
                bits.append(f"{_cond(r)}: {nr['noise_in_delta']:.2f}")
                shares.append(nr["noise_in_delta"])
        if bits:
            verdict = ("The components carry more than half of the matrix noise in every condition" if max(shares) < 0.5 else
                       "The delta holds more than half of the matrix noise in every condition" if min(shares) > 0.5 else
                       "Which term carries most of the matrix noise depends on the condition")  # fmt: skip
            out.append("Where the noise goes at sparsity coefficient 1e-05. Share of the perturbation σE held by the delta: "
                       + "; ".join(bits) + ". A share of 1 would mean that the delta absorbs the whole perturbation; a share of 0 "
                       f"that the components reproduce it. {verdict}; the table of that section gives the resulting error "
                       "against the clean matrix.")  # fmt: skip
        pairs = []
        for r in at_default:
            twin = conds.get(_cond(r), {}).get(r["r"]["args"]["importance_coeff"])
            if twin is not None and twin is not r:
                pairs.append((_cond(r), r["r"]["recovery"]["n_alive"], twin["r"]["recovery"]["n_alive"],
                              _cos(r), _cos(twin)))  # fmt: skip
        if pairs:
            same = sum(1 for _, a, b, _, _ in pairs if a == b)
            out.append(
                f"Processor against graphics card. The six conditions at coefficient 1e-05 were trained twice with the same "
                f"seed, once on processors and once on the card; the alive count agrees in {same} of {len(pairs)} conditions ("
                + "; ".join(f"{k}: {a} and {b}, matched cosine {ca:.4f} and {cb:.4f}" for k, a, b, ca, cb in pairs) + ")."
            )
    return out


def build_noise(nsweep: list[dict[str, Any]], at_default: list[dict[str, Any]], clean_sweep: list[dict[str, Any]],
                cf: dict[str, Any] | None, clean_main: list[dict[str, Any]], true_rank: int = 300) -> dict[str, Any]:  # fmt: skip
    """The noise page's parts: ``findings`` (texts), ``tiles`` (label, value, detail), ``html``, ``md``.

    ``nsweep``: the sweep runs under noise; ``at_default``: the six earlier runs at coefficient
    1e-5; ``clean_sweep``: the sweep without noise (reference); ``cf``: ``srspd_closed_form.json``.
    """
    at_default = sorted(at_default, key=lambda r: (r["r"]["args"].get("input_noise", 0) > 0, r["r"]["args"].get("matrix_noise", 0)))
    conds = by_condition([*clean_sweep, *nsweep] if nsweep else [*clean_sweep, *at_default])
    clean = conds.get("clean", {})
    noisy = {k: v for k, v in conds.items() if k != "clean"}
    html: list[str] = []
    md: list[str] = []

    html.append('<section><h2>Sparsity sweep of VPD under noise</h2><div class="card"><p class="sub">VPD is given 500 '
                "components for a 500 × 500 matrix whose signal has rank 300; its sparsity coefficient is varied inside every "
                "noise condition (seed 0, 10,000 steps). A component is alive when its causal importance exceeds 0.1 on some "
                "held-out input. The dotted line is the sweep without noise. Dots of the three noise levels are offset "
                "sideways by a few pixels; where the lines coincide the alive counts are equal, and the table below gives "
                "every value.</p>"
                + legend([f"{m * 100:g}% noise" for m in NOISE_LEVELS]).replace("</ul>", '<li><span class="sw dash"></span>no noise</li></ul>')
                + '<div class="pair">'
                + f"<div><h3>Matrix noise</h3>{chart_noise_sweep(conds, clean, False, true_rank, 'gn1')}</div>"
                + f"<div><h3>Matrix and input noise</h3>{chart_noise_sweep(conds, clean, True, true_rank, 'gn2')}</div></div>")  # fmt: skip
    md.append("## Sparsity sweep of VPD under noise\n")
    tables = [
        ("Alive components by sparsity coefficient", _by_coeff_table(conds, lambda r: str(r["r"]["recovery"]["n_alive"]), "Sparsity coefficient")),
        ("Mean matched cosine to the 300 true terms", _by_coeff_table(conds, lambda r: "–" if math.isnan(_cos(r)) else f"{_cos(r):.4f}", "Sparsity coefficient")),
        ("E<sub>comp</sub>: what the components alone miss of the noisy matrix's output", _by_coeff_table(conds, lambda r: num_html(r["r"]["vpd"]["leakage"]["E_comp"]), "Sparsity coefficient")),
        ("Share of the noise held by the delta", _by_coeff_table(noisy, lambda r: f"{r['r']['noise_recovery']['noise_in_delta']:.3f}" if r["r"].get("noise_recovery") else "", "Sparsity coefficient")),
        ("Component sum against the clean matrix (output error on clean inputs)", _by_coeff_table(noisy, lambda r: num_html(r["r"]["noise_recovery"]["components_vs_clean_rel_mse"]) if r["r"].get("noise_recovery") else "", "Sparsity coefficient")),
    ]  # fmt: skip
    for title, t in tables:
        if t[1] and len(t[0]) > 1:
            html.append(f"<h3>{title}</h3>" + html_table(t))
            md.append(f"{title}:\n\n" + md_table(t) + "\n")
    html.append("</div></section>")

    t = table_noise_summary(conds, cf, true_rank)
    html.append('<section><h2>Range of the penalty that returns rank 300</h2><div class="card"><p class="sub">VPD\'s sparsity '
                "coefficient and the closed form's rank penalty λ are different quantities, so only the width of the range "
                "that returns 300 is comparable. VPD is tested on a grid of half-decade steps, so its widths are lower bounds "
                "with that resolution; the closed form's range is exact (the gap between the 300th and 301st squared singular "
                "values of W Xᵀ).</p>" + html_table(t))  # fmt: skip
    md.append("## Range of the penalty that returns rank 300\n\n" + md_table(t) + "\n")
    if cf and len(cf["conditions"]) > 1:
        html.append("<h3>Closed form: range of the rank penalty that returns rank 300</h3>"
                    f'<div class="chartwrap">{chart_gap(cf["conditions"], true_rank)}</div>')  # fmt: skip
        t = table_noise_cf(cf, true_rank)
        html.append(html_table(t))
        md.append("Closed form (per-seed values separated by commas; metrics at rank 300 from seed 0 under noise):\n\n" + md_table(t) + "\n")
    html.append("</div></section>")

    if at_default:
        t = table_noise_vpd(at_default, clean_main)
        html.append('<section><h2>Where the noise goes at one coefficient</h2><div class="card"><p class="sub">The six runs at '
                    "sparsity coefficient 1e-05 (seed 0, trained on processors) under the full set of metrics of the clean toy. "
                    "All errors are measured against the noisy W, the matrix being decomposed, except the two columns that "
                    "compare with the clean matrix on clean inputs.</p>" + html_table(t) + "</div></section>")  # fmt: skip
        md.append("## Where the noise goes at one coefficient (1e-05, seed 0)\n\n" + md_table(t) + "\n")

    tiles: list[tuple[str, str, str]] = []
    if noisy:
        n_exact = sum(1 for runs in noisy.values() if exact_range(runs, true_rank))
        tiles.append(("VPD trainings under noise", str(sum(len(v) for v in noisy.values())), f"{len(noisy)} conditions, seed 0"))
        tiles.append((f"Noise conditions with a coefficient returning exactly {true_rank}", f"{n_exact} of {len(noisy)}", "VPD, 500 components allotted"))
        worst = noise_key(NOISE_LEVELS[-1], NOISE_LEVELS[-1])
        ex = exact_range(noisy.get(worst, {}), true_rank)
        if worst in noisy:
            tiles.append(("VPD range returning 300, matrix and input noise 30%", "none" if ex is None else f"{math.log10(ex[1] / ex[0]):.1f} decades",
                          "" if ex is None else f"coefficients {ex[0]:g} to {ex[1]:g}"))  # fmt: skip
    if cf:
        for k in ("clean", noise_key(NOISE_LEVELS[-1], NOISE_LEVELS[-1])):
            if k in cf["conditions"]:
                es = list(cf["conditions"][k]["seeds"].values())
                tiles.append((f"Closed-form λ range returning 300, {k}", f"{_mean(es, lambda e: decades(*e['true_rank_interval'])):.1f} decades", "exact, from one SVD"))
    return {"findings": noise_findings(conds, at_default, cf, true_rank), "tiles": tiles, "html": "".join(html), "md": "\n".join(md)}


__all__ = ["build", "build_noise", "num"]
