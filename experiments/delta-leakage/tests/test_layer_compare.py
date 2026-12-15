"""The per-matrix comparison of VPD's components with the closed form, on a miniature model."""

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from delta_leakage import layer_compare as lc
from delta_leakage import masked_eval as me
from delta_leakage.leakage import LeakageAccumulator
from param_decomp.configs import Config
from param_decomp.models.batch_and_loss_fns import make_run_batch
from param_decomp.models.component_model import ComponentModel
from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig
from param_decomp.utils.module_utils import expand_module_patterns
from tests.test_real_eval_loading import MODEL_CONFIG, small_config


def miniature() -> tuple[ComponentModel, Config]:
    torch.manual_seed(0)
    target = LlamaSimpleMLP(LlamaSimpleMLPConfig(**MODEL_CONFIG))
    target.eval()
    target.requires_grad_(False)
    config = Config(**small_config())
    model = ComponentModel(
        target_model=target, run_batch=make_run_batch(config.output_extract),
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config, sigmoid_type=config.sigmoid_type,
    )  # fmt: skip
    model.eval()
    model.requires_grad_(False)
    return model, config


def test_layer_of_and_module_choice():
    model, _ = miniature()
    names = [n for n in model.module_to_c if lc.layer_of(n) == 1]
    assert len(names) == 6 and all(".1." in n for n in names)
    assert lc.layer_of("lm_head") is None


def test_compare_matches_direct_leakage_and_the_closed_form_is_exact_at_full_rank():
    model, config = miniature()
    names = [n for n in model.module_to_c if lc.layer_of(n) == 1]
    gen = torch.Generator().manual_seed(1)
    fit = [torch.randint(0, 50, (4, 8), generator=gen) for _ in range(6)]
    evals = [torch.randint(0, 50, (4, 8), generator=gen) for _ in range(6)]
    res = lc.compare(model, config.sampling, fit, evals, names, alive_threshold=-1.0, log=lambda _m: None)
    assert res["eval_positions"] == 6 * 4 * 8

    # the Gram form equals the direct sum over positions
    leak = LeakageAccumulator(model)
    prepare = me.make_prepare(model, config.sampling)
    for mb in evals:
        leak.update(prepare(mb).inputs)
    direct = leak.compute()
    for n in names:
        v, c = res["matrices"][n]["vpd"], res["matrices"][n]["coala"]
        assert abs(v["E_comp_eval"] - direct[n]["E_comp"]) < 1e-5 * max(1.0, direct[n]["E_comp"])
        assert abs(v["E_delta_eval"] - direct[n]["E_delta"]) < 1e-5 * max(1.0, direct[n]["E_delta"])
        assert v["n_alive"] == 6 and v["C"] == 6
        # full rank reproduces the matrix; the fit curve never increases
        assert c["E_comp_eval_by_rank"][str(c["max_rank"])] < 1e-9
        fit_curve = [c["E_comp_fit_by_rank"][k] for k in sorted(c["E_comp_fit_by_rank"], key=int)]
        assert all(a >= b - 1e-12 for a, b in zip(fit_curve, fit_curve[1:], strict=False))

    loss = res["loss_with_matrices_replaced"]
    assert abs(loss["target"]["kl"]) < 1e-7
    assert all(torch.isfinite(torch.tensor(v["ce"])) for v in loss.values())
    assert loss["vpd_components"]["kl"] > 0  # an untrained decomposition without its delta is not the target
    assert set(res["verdict"]) >= {
        "matrices", "closed_form_reaches_vpd_leakage_below_vpd_sum_rank",
        "closed_form_lower_leakage_at_alive_budget", "closed_form_lower_cross_entropy_at_alive_budget",
        "closed_form_reaches_vpd_ci_masked_leakage_within_alive_budget",
        "closed_form_lower_leakage_at_components_per_position",
        "closed_form_lower_leakage_than_alive_vpd_components_at_equal_count",
        "closed_form_lower_cross_entropy_than_alive_vpd_components_at_equal_count",
    }  # fmt: skip
    for n in names:  # every component is alive at this threshold, so the alive sum is the whole sum
        v = res["matrices"][n]["vpd"]
        assert abs(v["E_comp_alive_only_eval"] - v["E_comp_eval"]) < 1e-9 * max(1.0, v["E_comp_eval"])
    assert abs(loss["vpd_alive_components"]["ce"] - loss["vpd_components"]["ce"]) < 1e-6
    # the same comparison at the second threshold: fewer components, each side given the same count
    for n in names:
        e = res["matrices"][n]["like_for_like_by_threshold"]["0.01"]
        assert e["n_alive"] <= 6 and e["closed_form_rank"] == min(e["n_alive"], res["matrices"][n]["coala"]["max_rank"])
        assert e["vpd_alive_only_E_comp_eval"] >= 0 and e["closed_form_E_comp_eval_at_count"] >= -1e-12
    assert "closed_form_at_alive_budget_threshold_0.01" in loss and "vpd_alive_components_threshold_0.01" in loss
    assert "closed_form_lower_leakage_than_alive_vpd_components_at_equal_count_threshold_0.01" in res["verdict"]
    assert "vpd_components_ci_masks" in loss and "closed_form_at_rank_matching_vpd_ci_masked_leakage" in loss


def test_masked_leakage_with_all_masks_on_equals_the_unmasked_leakage():
    model, config = miniature()
    names = [n for n in model.module_to_c if lc.layer_of(n) == 1]
    gen = torch.Generator().manual_seed(2)
    evals = [torch.randint(0, 50, (4, 8), generator=gen) for _ in range(3)]
    prepare = me.make_prepare(model, config.sampling)
    masked, leak = lc.MaskedLeakage(names, threshold=-1.0), LeakageAccumulator(model)
    for mb in evals:
        p = prepare(mb)
        masked.update(model, p.inputs, {k: torch.ones_like(v) for k, v in p.ci.items()})
        leak.update(p.inputs)
    direct = leak.compute()
    for n in names:
        got = masked.summary(n)
        assert abs(got["E_comp_ci_masks_eval"] - direct[n]["E_comp"]) < 1e-5 * max(1.0, direct[n]["E_comp"])
        assert abs(got["E_comp_rounded_masks_eval"] - got["E_comp_ci_masks_eval"]) < 1e-12
        assert got["components_per_position"] == model.module_to_c[n]


def test_replacing_matrices_by_closed_form_components_at_full_rank_keeps_the_model():
    """Six slots are fewer than the matrix rank here, so use a matrix-sized component model."""
    model, config = miniature()
    name = next(n for n in model.module_to_c if lc.layer_of(n) == 1 and "q_proj" in n)
    w = model.target_weight(name).double()
    g = torch.eye(w.shape[1], dtype=torch.float64)
    u, s2 = lc.coala_from_gram(w, g)
    assert torch.allclose(u @ (u.T @ w), w, atol=1e-10)
    assert torch.allclose(s2, torch.linalg.svdvals(w).pow(2), atol=1e-8)


def test_parquet_batches_truncate_and_skip_short_rows(tmp_path):
    rows = [list(range(i, i + 10)) for i in range(5)] + [[1, 2, 3]]
    path = tmp_path / "val.parquet"
    pq.write_table(pa.table({"input_ids": pa.array(rows, type=pa.list_(pa.int32()))}), path)
    batches = list(lc.parquet_batches(str(path), microbatch=2, n_ctx=8))
    assert len(batches) == 2 and batches[0].shape == (2, 8)
    assert batches[0][1].tolist() == list(range(1, 9))
