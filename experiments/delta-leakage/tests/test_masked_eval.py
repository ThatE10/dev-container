"""The adapted evaluation agrees with upstream wherever upstream defines the quantity."""

import pytest
import torch

from delta_leakage import masked_eval as me
from helpers import VOCAB, pgd_config, tiny_linear, tiny_lm
from param_decomp.metrics.pgd_utils import pgd_masked_recon_loss_update
from param_decomp.models.batch_and_loss_fns import recon_loss_kl, recon_loss_mse
from param_decomp.models.components import make_mask_infos
from param_decomp.routing import AllLayersRouter
from param_decomp.utils.component_utils import (
    calc_stochastic_component_mask_info as upstream_stochastic,
)


def lm_batch(b: int = 6, t: int = 9, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (b, t), generator=g)


def test_all_masks_one_with_delta_one_is_the_target():
    model = tiny_lm()
    batch = lm_batch()
    p = me.make_prepare(model, "continuous")(batch)
    ones = {k: torch.ones_like(v) for k, v in p.ci.items()}
    out = model(batch, mask_infos=me.fixed_mask_infos(ones, model.calc_weight_deltas(), "one"))
    torch.testing.assert_close(out, p.target_out, atol=1e-5, rtol=1e-5)


def test_fixed_delta_zero_is_upstreams_no_delta_forward():
    model = tiny_lm()
    batch = lm_batch()
    p = me.make_prepare(model, "continuous")(batch)
    ours = model(batch, mask_infos=me.fixed_mask_infos(p.ci, model.calc_weight_deltas(), "zero"))
    upstream = model(batch, mask_infos=make_mask_infos(p.ci))
    torch.testing.assert_close(ours, upstream, atol=0, rtol=0)


@pytest.mark.parametrize("sampling", ["continuous", "binomial"])
def test_stochastic_default_equals_upstream(sampling):
    model = tiny_lm()
    batch = lm_batch()
    p = me.make_prepare(model, sampling)(batch)
    wd = model.calc_weight_deltas()
    torch.manual_seed(7)
    ours = me.calc_stochastic_component_mask_info(p.ci, sampling, wd, AllLayersRouter(), "default")
    torch.manual_seed(7)
    ref = upstream_stochastic(p.ci, sampling, wd, AllLayersRouter())
    for name in ref:
        torch.testing.assert_close(ours[name].component_mask, ref[name].component_mask, atol=0, rtol=0)
        torch.testing.assert_close(
            ours[name].weight_delta_and_mask[1], ref[name].weight_delta_and_mask[1], atol=0, rtol=0
        )


def test_stochastic_zero_equals_upstream_without_delta_and_one_is_all_ones():
    model = tiny_lm()
    batch = lm_batch()
    p = me.make_prepare(model, "continuous")(batch)
    wd = model.calc_weight_deltas()
    torch.manual_seed(3)
    zero = me.calc_stochastic_component_mask_info(p.ci, "continuous", wd, AllLayersRouter(), "zero")
    torch.manual_seed(3)
    ref = upstream_stochastic(p.ci, "continuous", None, AllLayersRouter())
    torch.manual_seed(3)
    one = me.calc_stochastic_component_mask_info(p.ci, "continuous", wd, AllLayersRouter(), "one")
    for name in ref:
        assert zero[name].weight_delta_and_mask is None
        torch.testing.assert_close(zero[name].component_mask, ref[name].component_mask, atol=0, rtol=0)
        torch.testing.assert_close(one[name].component_mask, ref[name].component_mask, atol=0, rtol=0)
        assert (one[name].weight_delta_and_mask[1] == 1).all()
        assert one[name].weight_delta_and_mask[1].shape == p.ci[name].shape[:-1]


@pytest.mark.parametrize("scope", ["shared_across_batch", "unique_per_datapoint"])
@pytest.mark.parametrize("policy", ["default", "zero"])
def test_pgd_equals_upstream(scope, policy):
    """Same generator state -> same adversarial objective as upstream's single-batch PGD."""
    model = tiny_lm()
    batch = lm_batch()
    prepare = me.make_prepare(model, "continuous")
    p = prepare(batch)
    wd = model.calc_weight_deltas()
    cfg = pgd_config(scope)

    torch.manual_seed(11)
    ours = me.run_pgd(model, [batch], prepare, wd, cfg, recon_loss_kl, me.lm_score, policy)
    torch.manual_seed(11)
    sum_loss, n = pgd_masked_recon_loss_update(
        model=model, batch=batch, ci=p.ci, weight_deltas=wd if policy == "default" else None,
        target_out=p.target_out, router=AllLayersRouter(), pgd_config=cfg,
        reconstruction_loss=recon_loss_kl,
    )
    assert ours.recon_loss == pytest.approx((sum_loss / n).item(), rel=1e-5, abs=1e-7)
    # the adversary's objective is the mean per-position KL, which is also the "kl" score
    assert ours.scores["kl"] == pytest.approx(ours.recon_loss, rel=1e-4, abs=1e-6)


def test_pgd_delta_one_keeps_the_delta_out_of_the_adversarys_hands():
    model = tiny_lm()
    cfg = pgd_config()
    sources = me.init_adv_sources(model, (6, 9), "cpu", with_delta_slot=False, pgd_config=cfg)
    for name, s in sources.items():
        assert s.shape == (1, 1, model.module_to_c[name])
    p = me.make_prepare(model, "continuous")(lm_batch())
    infos = me.construct_adv_mask_infos(
        sources, p.ci, model.calc_weight_deltas(), "all", (6, 9), "one"
    )
    for info in infos.values():
        assert (info.weight_delta_and_mask[1] == 1).all()
        assert not info.weight_delta_and_mask[1].requires_grad


def test_pgd_microbatches_match_one_batch():
    """Shared sources: summing gradients over microbatches is the single-batch update."""
    model = tiny_lm()
    batch = lm_batch(b=8)
    prepare = me.make_prepare(model, "continuous")
    wd = model.calc_weight_deltas()
    cfg = pgd_config()
    torch.manual_seed(5)
    whole = me.run_pgd(model, [batch], prepare, wd, cfg, recon_loss_kl, me.lm_score, "default")
    torch.manual_seed(5)
    split = me.run_pgd(
        model, [batch[:3], batch[3:]], prepare, wd, cfg, recon_loss_kl, me.lm_score, "default"
    )
    assert split.recon_loss == pytest.approx(whole.recon_loss, rel=1e-4)
    assert split.scores["kl"] == pytest.approx(whole.scores["kl"], rel=1e-4)


def test_pgd_raises_the_objective_above_its_starting_point():
    model = tiny_lm()
    batch = lm_batch()
    prepare = me.make_prepare(model, "continuous")
    wd = model.calc_weight_deltas()
    torch.manual_seed(2)
    start = me.run_pgd(model, [batch], prepare, wd, pgd_config(n_steps=0), recon_loss_kl, me.lm_score, "default")
    torch.manual_seed(2)
    end = me.run_pgd(model, [batch], prepare, wd, pgd_config(n_steps=10), recon_loss_kl, me.lm_score, "default")
    assert end.recon_loss > start.recon_loss


def test_grid_cells_and_identities():
    model = tiny_lm()
    batches = [lm_batch(seed=s) for s in (1, 2)]
    torch.manual_seed(0)
    res = me.evaluate_group(
        model, batches, prepare=me.make_prepare(model, "continuous"),
        weight_deltas=model.calc_weight_deltas(), score_fn=me.lm_score,
        reconstruction_loss=recon_loss_kl, sampling="continuous", pgd_config=pgd_config(),
        n_stoch_samples=2, n_pgd_restarts=2,
    )
    expected = {"target"}
    for mode in me.FIXED_MODES:
        expected |= {me.cell_name(mode, p) for p in ("zero", "one")}
    for mode in ("stoch_masked", "adversarial"):
        expected |= {me.cell_name(mode, p) for p in ("zero", "one", "default")}
    assert set(res) == expected
    assert res["target"]["kl"] == pytest.approx(0.0, abs=1e-7)
    # all components on and the delta on is the target model
    assert res["unmasked/delta=one"]["ce"] == pytest.approx(res["target"]["ce"], abs=1e-5)
    assert res["unmasked/delta=one"]["kl"] == pytest.approx(0.0, abs=1e-6)
    # the adversary is at least as bad as its own average over restarts
    for p in ("zero", "one", "default"):
        cell = res[f"adversarial/delta={p}"]
        assert cell["adv_objective"] >= cell["adv_objective_restart_mean"] - 1e-9

    stats = me.GridStats()
    stats.add(res)
    stats.add(res)
    summary = stats.summary()
    assert summary["target"]["ce"]["n"] == 2 and summary["target"]["ce"]["sem"] == 0.0
    unrec = me.fraction_unrecovered(summary)
    assert unrec["zero_masked/delta=zero"] == pytest.approx(1.0)
    assert unrec["unmasked/delta=one"] == pytest.approx(0.0, abs=1e-4)


def test_grid_on_a_linear_map_with_mse_and_zero_ci():
    model = tiny_linear()
    x = torch.randn(16, 7)
    res = me.evaluate_group(
        model, [x], prepare=me.make_prepare(model, "continuous", zero_ci=True),
        weight_deltas=model.calc_weight_deltas(), score_fn=me.mse_score,
        reconstruction_loss=recon_loss_mse, sampling="continuous", pgd_config=pgd_config(),
    )
    assert res["unmasked/delta=one"]["rel_mse"] == pytest.approx(0.0, abs=1e-10)
    # with zero causal importance the ci-masked and zero-masked cells coincide
    assert res["ci_masked/delta=zero"]["rel_mse"] == pytest.approx(res["zero_masked/delta=zero"]["rel_mse"])
    # no components and no delta outputs zero, so the relative error is exactly 1
    assert res["zero_masked/delta=zero"]["rel_mse"] == pytest.approx(1.0)


def test_run_until_converged_stops_and_checkpoints(tmp_path):
    from delta_leakage.runner import converged, run_until_converged

    model = tiny_lm()
    groups = ([lm_batch(seed=s)] for s in range(100))
    out = run_until_converged(
        model, groups, prepare=me.make_prepare(model, "continuous"), score_fn=me.lm_score,
        reconstruction_loss=recon_loss_kl, sampling="continuous", pgd_config=pgd_config(n_steps=2),
        metric="ce", min_groups=3, max_groups=6, rel_tol=10.0, abs_floor=10.0,
        checkpoint_path=tmp_path / "ck.json", log=lambda _: None,
    )
    assert out["converged"] and out["n_groups"] == 3  # loose tolerance: stops at min_groups
    assert (tmp_path / "ck.json").exists()
    assert set(out["leakage"]) == {"mlp", "out"}

    groups = ([lm_batch(seed=s)] for s in range(100))
    out = run_until_converged(
        model, groups, prepare=me.make_prepare(model, "continuous"), score_fn=me.lm_score,
        reconstruction_loss=recon_loss_kl, sampling="continuous", pgd_config=None,
        metric="ce", min_groups=2, max_groups=4, rel_tol=0.0, abs_floor=0.0,
        modes=("unmasked", "zero_masked"), log=lambda _: None,
    )
    assert not out["converged"] and out["n_groups"] == 4  # impossible tolerance: runs to the cap

    summary = {"target": {"ce": {"mean": 2.0, "sem": 0.001, "n": 5}},
               "a": {"ce": {"mean": 3.0, "sem": 0.02, "n": 5}},
               "b": {"ce": {"mean": 2.1, "sem": 0.0015, "n": 5}}}
    ok, failing = converged(summary, "ce", rel_tol=0.01, abs_floor=0.002)
    assert not ok and set(failing) == {"a"}
