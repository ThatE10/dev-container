"""The pages with their own artefact build from committed result files."""

import sys
from pathlib import Path

import pytest

from delta_leakage import pages

RESULTS = Path(pages.__file__).parents[1] / "results"
CLEAN = ["sweep_c1e-06", "sweep_c3e-06", "explore_tms_c1e-5", "explore_tms_c3e-5", "explore_tms_c1e-4",
         "sweep_c3e-04", "sweep_c1e-03", "sweep_c3e-03", "sweep_c1e-02"]  # fmt: skip


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["pages", *argv])
    pages.main()


def test_noise_page(tmp_path, monkeypatch):
    toy = RESULTS / "toy"
    at_default = sorted(str(d) for d in toy.glob("noise_m*"))
    sweep = sorted(str(d) for d in toy.glob("nsweep_*")) or at_default
    if len(at_default) != 6:
        pytest.skip("noise runs are not in this checkout")
    run(monkeypatch, "noise", "--sweep", *sweep, "--at-default", *at_default,
        "--clean-sweep", *[str(toy / c) for c in CLEAN], "--clean-main", str(toy / "tms_s0_10k"),
        "--closed-form", str(toy / "srspd_closed_form.json"),
        "--out-html", str(tmp_path / "n.html"), "--out-md", str(tmp_path / "N.md"))  # fmt: skip
    html, md = (tmp_path / "n.html").read_text(), (tmp_path / "N.md").read_text()
    assert html.count("<svg") == 3 and "Matrix and input noise 30%" in html and "nan" not in html
    assert "| Sparsity coefficient | Clean | Matrix noise 1% |" in md and "## Findings" in md
    assert "26.5" in md  # the closed form's range on the clean toy, in decades


def test_model_page_from_the_comparison_alone(tmp_path, monkeypatch):
    compare = RESULTS / "real" / "all" / "layer_compare.json"
    if not compare.exists():
        pytest.skip("the whole-model comparison is not in this checkout")
    run(monkeypatch, "model", "--compare", str(compare), "--out-html", str(tmp_path / "m.html"),
        "--out-md", str(tmp_path / "M.md"))  # fmt: skip
    html, md = (tmp_path / "m.html").read_text(), (tmp_path / "M.md").read_text()
    assert "<svg" in html and "has not been run on this model" in html
    assert "2.6595" in md and "24 of 24" in md
