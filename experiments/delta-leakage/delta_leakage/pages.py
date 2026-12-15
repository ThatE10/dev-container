"""The pages of the study that have their own artefact, beside the clean-toy page of
``delta_leakage.html_report``.

    python -m delta_leakage.pages noise --sweep results/toy/nsweep_* --at-default results/toy/noise_m* \\
        --clean-sweep <clean sweep run directories> --clean-main results/toy/tms_s0_10k \\
        --closed-form results/toy/srspd_closed_form.json \\
        --out-html results/toy/noise_report.html --out-md results/toy/NOISE_REPORT.md

    python -m delta_leakage.pages model --compare results/real/all/layer_compare.json \\
        [--delta results/real/delta/real_eval/results.json --per-group results/real/delta/per_group.json] \\
        --out-html results/real/all/report.html --out-md results/real/all/REPORT.md

Every number is computed from result files; each page is written as HTML and as a Markdown twin.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from delta_leakage import report_extra, report_real
from delta_leakage.html_report import esc, findings_html, load_runs, page_shell

REFERENCE = ("reference code <code>goodfire-ai/param-decomp</code> at tag <code>vpd-paper</code>; closed form from "
             "<code>ThatE10/rspd</code> at commit <code>d0eea07</code>.")  # fmt: skip


def tiles_html(tiles: list[tuple[str, str, str]]) -> str:
    if not tiles:
        return ""
    cells = "".join(f'<div class="tile"><span class="k">{esc(k)}</span><span class="v">{esc(v)}</span>'
                    f'<span class="d">{esc(d)}</span></div>' for k, v, d in tiles)  # fmt: skip
    # six tiles sit three to a row; the default packs five and leaves one alone on a second row
    style = ' style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr))"' if len(tiles) == 6 else ""
    return f'<section aria-label="Headline numbers"><div class="tiles"{style}>{cells}</div></section>'


def limits_html(items: list[str]) -> str:
    return '<section><h2>Limits of this report</h2><ul class="plain">' + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul></section>"


def markdown(title: str, status: str, lede: str, findings: list[str], body: str, limits: list[str], twin: str) -> str:
    out = [f"# {title}", "", f"Status: {status}", "", lede + f" The page `{twin}` beside this file shows the same numbers with charts.",
           "", "## Findings", ""]  # fmt: skip
    out += [f"{i + 1}. {t}" for i, t in enumerate(findings)]
    out += ["", body, "", "## Limits", ""] + [f"- {i}" for i in limits]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------
# toy model with noise

NOISE_DEFS = """<section><h2>Definitions</h2><dl>
<dt>matrix noise</dt><dd>W = W<sub>300</sub> + σE, with E a Gaussian matrix and ‖σE‖<sub>F</sub> at the stated fraction of ‖W<sub>300</sub>‖<sub>F</sub>; W is the matrix handed to both methods.</dd>
<dt>input noise</dt><dd>An isotropic Gaussian term on all 500 input coordinates, at the same relative level, added to the sparse combinations of the 300 true directions.</dd>
<dt>alive</dt><dd>A VPD component whose causal importance exceeds 0.1 on at least one held-out input.</dd>
<dt>matched cosine</dt><dd>Cosine similarity between each true rank-1 term and the alive component assigned to it by a one-to-one matching; the mean over the 300 true terms is reported.</dd>
<dt>closed form</dt><dd>The sRSPD solution with no retained set, which is COALA: the leading r left singular vectors U<sub>r</sub> of W Xᵀ give the components U<sub>r</sub>U<sub>r</sub>ᵀW; the rank rule keeps r* = #{σ² > λ}.</dd>
<dt>share of the noise held by Δ</dt><dd>1 − ‖Δ − σE‖²<sub>F</sub> / ‖σE‖²<sub>F</sub>: 1 when the delta equals the perturbation, 0 when the components reproduce the perturbation.</dd>
<dt>E_comp</dt><dd>‖Σ A<sub>c</sub>B<sub>c</sub>X − WX‖²<sub>F</sub> / ‖WX‖²<sub>F</sub>, what the components alone miss, measured against the noisy W.</dd>
</dl></section>"""


def noise_page(args: argparse.Namespace) -> None:
    cf = json.loads(args.closed_form.read_text()) if args.closed_form else None
    parts = report_extra.build_noise(load_runs(args.sweep), load_runs(args.at_default), load_runs(args.clean_sweep),
                                     cf, load_runs(args.clean_main))  # fmt: skip
    n = len(args.sweep)
    title = "Toy model with noise: VPD and closed-form sRSPD"
    lede = ("A 500 × 500 matrix of exact rank 300 is perturbed by noise in the matrix, or in the matrix and the inputs, at 1%, "
            "10% and 30%. VPD (500 components allotted) is trained at nine sparsity coefficients in each condition and compared "
            "with the closed-form sRSPD: which settings return rank 300, how well the true terms are recovered, and where the "
            "noise ends up.")  # fmt: skip
    limits = [
        "One seed per training; no variation between seeds is measured for the sweep under noise.",
        "VPD's sparsity coefficient is tested on a grid of half-decade steps, so the width of its range is a lower bound at that resolution.",
        "The sparsity coefficient and the closed form's rank penalty are different quantities; only the widths of the ranges that return 300 are compared.",
        "The sweep runs were trained on a graphics card and evaluated on processors; the six runs at coefficient 1e-05 in the last section were trained on processors.",
        "The toy measures squared error on one linear map; nothing on this page is evidence about the 4-layer language model.",
        *args.pending,
    ]  # fmt: skip
    body = (tiles_html(parts["tiles"]) + f"<section><h2>Findings</h2>{findings_html(parts['findings'])}</section>"
            + parts["html"] + NOISE_DEFS + limits_html(limits))  # fmt: skip
    footer = (f"Generated by <code>delta_leakage.pages noise</code> from the <code>results.json</code> of {n} sweep runs, "
              f"{len(args.at_default)} runs at one coefficient and <code>srspd_closed_form.json</code>; " + REFERENCE)  # fmt: skip
    search = ("Research report on a toy 500 by 500 weight matrix of rank 300 with noise added to the matrix and to the inputs. "
              "It compares a parameter decomposition (VPD) trained at nine sparsity coefficients with the closed-form sRSPD "
              "(COALA): recovered rank, recovery of the true rank-1 terms, and where the noise goes. Charts with matching tables.")  # fmt: skip
    args.out_html.write_text(page_shell(title=title, search=search, status=args.status,
                                        h1="Toy model with noise: VPD against the closed-form sRSPD", lede=lede, body=body, footer=footer))  # fmt: skip
    args.out_md.write_text(markdown(title, args.status, lede, parts["findings"], parts["md"], limits, args.out_html.name))


# --------------------------------------------------------------------------------------
# full 4-layer model

MODEL_DEFS = """<section><h2>Definitions</h2><dl>
<dt>Δ removed</dt><dd>The delta Δ = W − Σ A<sub>c</sub>B<sub>c</sub> is dropped from the forward pass of every decomposed matrix (mask 0).</dd>
<dt>Δ present</dt><dd>The delta is always added in full (mask 1), which is causal importance 1.</dd>
<dt>upstream default</dt><dd>The delta mask is drawn uniformly from [0, 1] under stochastic masking and given to the adversary under adversarial masking.</dd>
<dt>E_comp</dt><dd>‖Σ A<sub>c</sub>B<sub>c</sub>X − WX‖²<sub>F</sub> / ‖WX‖²<sub>F</sub>: what the components alone miss; equal to ‖ΔX‖² / ‖WX‖².</dd>
<dt>E_Δ</dt><dd>‖ΔX − WX‖²<sub>F</sub> / ‖WX‖²<sub>F</sub>: what the delta alone misses; equal to ‖Σ A<sub>c</sub>B<sub>c</sub>X‖² / ‖WX‖².</dd>
<dt>cross term</dt><dd>2⟨Σ A<sub>c</sub>B<sub>c</sub>X, ΔX⟩ / ‖WX‖². E<sub>comp</sub> + E<sub>Δ</sub> + cross term = 1 exactly.</dd>
<dt>closed form</dt><dd>The sRSPD solution with no retained set, which is COALA: the leading r left singular vectors U<sub>r</sub> of W Xᵀ give the components U<sub>r</sub>U<sub>r</sub>ᵀW, fitted per matrix on the inputs of the unmodified model.</dd>
<dt>alive</dt><dd>A VPD component whose causal importance exceeds the stated threshold on at least one evaluation position.</dd>
</dl></section>"""


def model_page(args: argparse.Namespace) -> None:
    compare = json.loads(args.compare.read_text()) if args.compare else None
    delta: dict[str, Any] | None = json.loads(args.delta.read_text()) if args.delta else None
    findings: list[str] = []
    tiles: list[tuple[str, str, str]] = []
    html: list[str] = []
    md: list[str] = []
    if delta:
        groups = json.loads(args.per_group.read_text()) if args.per_group else None
        d = report_real.build_delta(delta, compare, groups)
        findings += d["findings"]
        tiles += d["tiles"]
        html.append(d["html"])
        md.append(d["md"])
    if compare:
        cf_find, cf_html, cf_md = report_real.build(compare)
        findings += cf_find
        html.append(cf_html)
        md.append(cf_md)
        loss = compare["loss_with_matrices_replaced"]
        if not delta:
            tiles.append(("Unmodified model, cross-entropy", f"{loss['target']['ce']:.4f}", "nats per token, held-out validation text"))
            tiles.append(("VPD, every component on, delta removed", f"{loss['vpd_components']['ce']:.4f}", "all matrices replaced"))
        tiles.append(("Alive VPD components alone", f"{loss['vpd_alive_components']['ce']:.4f}", "cross-entropy, threshold 0"))
        tiles.append(("Closed form at the same number of terms", f"{loss['closed_form_at_alive_budget']['ce']:.4f}", "cross-entropy, threshold 0"))
    title = "Full 4-layer model: delta matrix and closed-form sRSPD"
    lede = ("The pretrained parameter components of the paper's 4-layer language model (decomposition run s-55ea3f9b, "
            "<code>model_400000.pth</code>; 24 decomposed matrices) are evaluated on held-out validation text. Two questions: what "
            "the delta Δ = W − Σ A<sub>c</sub>B<sub>c</sub> contributes when it is removed or held at causal importance 1, and how "
            "the VPD components compare with the closed-form sRSPD on each matrix.")  # fmt: skip
    limits = []
    if not delta:
        limits.append("The grid of mask modes with the delta removed or held at causal importance 1 has not been run on this model; "
                      "only the comparison of the VPD components with the closed form is reported, with the delta removed.")  # fmt: skip
    else:
        limits.append("The delta grid is one evaluation of one checkpoint; the adversary is the run's evaluation adversary "
                      "(20 sign-gradient steps), not a stronger attack, so the adversarial rows are lower bounds on the worst case.")  # fmt: skip
        limits.append("The random baseline uses one draw of the Gaussian matrices and fewer groups than the trained decomposition.")
    if compare:
        limits.append("The comparison with the closed form uses one validation shard (separate token positions for fitting and for "
                      "evaluation), processors, and no bf16 autocast; the closed form is fitted per matrix on the inputs of the "
                      "unmodified model, whereas VPD is trained on the model's output.")  # fmt: skip
    if delta and compare:
        limits.append(f"The two parts were measured on different token positions and with different arithmetic (bf16 autocast for "
                      f"the delta grid, float32 for the comparison), so the unmodified model's cross-entropy differs between them: "
                      f"{delta['vpd']['grid']['target']['ce']['mean']:.4f} and {compare['loss_with_matrices_replaced']['target']['ce']:.4f}.")  # fmt: skip
    limits += ["Validation data are read in file order from one shard of the tokenised validation split, not through the run's shuffled stream.",
               *args.pending]  # fmt: skip
    body = (tiles_html(tiles) + f"<section><h2>Findings</h2>{findings_html(findings)}</section>" + "".join(html)
            + MODEL_DEFS + limits_html(limits))  # fmt: skip
    sources = [s for s, on in (("<code>results.json</code> of <code>delta_leakage.real_eval</code>", delta),
                               ("<code>layer_compare.json</code> of <code>delta_leakage.layer_compare</code>", compare)) if on]  # fmt: skip
    footer = "Generated by <code>delta_leakage.pages model</code> from " + " and ".join(sources) + "; " + REFERENCE
    search = ("Research report on the paper's 4-layer language model decomposed by VPD into parameter components plus a delta "
              "matrix. Cross-entropy on held-out text under causal-importance, stochastic and adversarial masks with the delta "
              "removed or held at causal importance 1, leakage per matrix, a random rank-1 baseline, and a comparison of the VPD "
              "components with the closed-form sRSPD (COALA). Charts with matching tables.")  # fmt: skip
    args.out_html.write_text(page_shell(title=title, search=search, status=args.status,
                                        h1="The delta matrix and the closed-form sRSPD on the full 4-layer model",
                                        lede=lede, body=body, footer=footer))  # fmt: skip
    plain_lede = lede.replace("<sub>", "_").replace("</sub>", "").replace("<code>", "`").replace("</code>", "`")
    args.out_md.write_text(markdown(title, args.status, plain_lede, findings, "\n".join(md), limits, args.out_html.name))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="page", required=True)
    n = sub.add_parser("noise")
    n.add_argument("--sweep", nargs="*", type=Path, default=[], help="run directories of the sweep under noise")
    n.add_argument("--at-default", nargs="*", type=Path, default=[], help="the six noise runs at coefficient 1e-5")
    n.add_argument("--clean-sweep", nargs="*", type=Path, default=[], help="run directories of the sweep without noise")
    n.add_argument("--clean-main", nargs="*", type=Path, default=[], help="clean runs at the main settings")
    n.add_argument("--closed-form", type=Path, default=None, help="srspd_closed_form.json")
    m = sub.add_parser("model")
    m.add_argument("--compare", type=Path, default=None, help="layer_compare.json")
    m.add_argument("--delta", type=Path, default=None, help="results.json of delta_leakage.real_eval")
    m.add_argument("--per-group", type=Path, default=None, help="per_group.json written by delta_leakage.collect --per-group")
    for p in (n, m):
        p.add_argument("--out-html", type=Path, required=True)
        p.add_argument("--out-md", type=Path, required=True)
        p.add_argument("--status", default="final")
        p.add_argument("--pending", nargs="*", default=[])
    args = ap.parse_args()
    (noise_page if args.page == "noise" else model_page)(args)
    print(f"wrote {args.out_html} ({args.out_html.stat().st_size:,} bytes) and {args.out_md}")


if __name__ == "__main__":
    main()
