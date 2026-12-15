"""The closed-form sRSPD without a retained set (COALA), the given-factor components, the noise."""

import pytest
import torch

from delta_leakage import toy
from delta_leakage.random_baseline import given_components
from tests.helpers import tiny_linear

rspd = pytest.importorskip("rspd")

from delta_leakage import srspd_closed_form as cf  # noqa: E402


def low_rank(d: int = 8, r: int = 3, n: int = 60, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d, r, generator=g, dtype=torch.float64) @ torch.randn(r, d, generator=g, dtype=torch.float64)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    return w, x


def test_rank_rule_recovers_the_true_rank_over_the_whole_interval():
    w, x = low_rank()
    _u, _b, sigma = cf.coala(w, x)
    s = cf.spectrum_summary(sigma, true_rank=3)
    lo, hi = s["true_rank_interval"]
    assert lo < 1e-20 < hi
    assert s["rank_above_rounding_floor"] == 3
    for lam in (1e-20, 1e-12, hi * 0.99):
        assert cf.rank_rule(sigma, lam) == 3
    assert cf.rank_rule(sigma, hi * 1.01) == 2


def test_coala_factors_at_the_true_rank_reproduce_the_matrix():
    w, x = low_rank()
    u, b, _sigma = cf.coala(w, x)
    assert torch.allclose(u[:, :3] @ b[:3], w, atol=1e-9)
    # one rank less is the Eckart-Young optimum of the response
    resp = w @ x.T
    best = torch.linalg.svd(resp).S[2:].pow(2).sum()
    assert torch.allclose(((u[:, :2] @ b[:2]) @ x.T - resp).pow(2).sum(), best, rtol=1e-9)


def test_library_entry_point_with_no_retained_set_gives_the_same_rank():
    w, x = low_rank()
    _u, _b, sigma = cf.coala(w, x)
    check = cf.library_check(w, x, sigma)
    assert check["ran"] and check["agree"], check


def test_given_components_sum_with_delta_to_the_weight_and_are_restored():
    model = tiny_linear()
    comp = model.components["lin"]
    v0, u0 = comp.V.clone(), comp.U.clone()
    w = model.target_weight("lin")
    a, b = torch.randn(w.shape[0], 2), torch.randn(2, w.shape[1])
    with given_components(model, {"lin": (a, b)}) as used:
        assert used == {"lin": 2}
        assert torch.allclose(comp.weight, a @ b, atol=1e-6)
        assert torch.allclose(comp.weight + model.calc_weight_deltas()["lin"], w, atol=1e-6)
        assert comp.V[:, 2:].abs().sum() == 0
    assert torch.equal(comp.V, v0) and torch.equal(comp.U, u0)


def test_noise_options_at_zero_leave_the_toy_unchanged():
    u, v = toy.build_ground_truth(3)
    w, w_clean, noise, _, _ = toy.build_weight(3, 0.0)
    assert torch.equal(w, u @ v.T) and torch.equal(w, w_clean) and noise.abs().sum() == 0
    a = toy.SparseDirectionDataset(v, 0.02, torch.Generator().manual_seed(5)).generate_batch(32)
    b = toy.SparseDirectionDataset(v, 0.02, torch.Generator().manual_seed(5), 0.0).generate_batch(32)
    assert torch.equal(a, b)


def test_noise_levels_are_the_requested_relative_norms():
    w, w_clean, noise, _, v = toy.build_weight(0, 0.1)
    assert torch.allclose(w, w_clean + noise)
    assert abs(float(noise.norm() / w_clean.norm()) - 0.1) < 1e-5
    clean = toy.SparseDirectionDataset(v, 0.02, torch.Generator().manual_seed(1)).generate_batch(20_000)
    noisy = toy.SparseDirectionDataset(v, 0.02, torch.Generator().manual_seed(1), 0.3).generate_batch(20_000)
    rel = ((noisy - clean).pow(2).sum(1).mean() / clean.pow(2).sum(1).mean()).sqrt()
    assert abs(float(rel) - 0.3) < 0.01


def test_noise_recovery_of_a_perfect_denoiser_and_of_no_delta():
    w, w_clean, noise, _, v = toy.build_weight(0, 0.1)
    x = toy.clean_inputs(v, 0.02, 0, n=256)
    perfect = toy.noise_recovery(w, w_clean, w_clean, noise, v, x)
    assert perfect["delta_minus_noise_over_noise"] < 1e-10 and abs(perfect["noise_in_delta"] - 1) < 1e-6
    assert perfect["components_vs_clean_rel_mse"] < 1e-12
    none = toy.noise_recovery(w, w, w_clean, noise, v, x)
    assert abs(none["delta_minus_noise_over_noise"] - 1) < 1e-6 and abs(none["noise_in_delta"]) < 1e-9
    assert abs(none["components_vs_clean_rel_mse"] - none["noisy_weight_vs_clean_rel_mse"]) < 1e-12
