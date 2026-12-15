import pytest
import torch

from delta_leakage.leakage import LeakageAccumulator, summarise
from delta_leakage.random_baseline import capped_k, gaussian_svd, random_components
from helpers import tiny_linear, tiny_lm


def test_leakage_matches_its_definitions_and_the_three_terms_sum_to_one():
    model = tiny_linear()
    acc = LeakageAccumulator(model)
    xs = [torch.randn(10, 7), torch.randn(3, 4, 7)]
    for x in xs:
        acc.update({"lin": x})
    got = acc.compute()["lin"]

    x = torch.cat([v.reshape(-1, 7) for v in xs]).double()
    w = model.target_weight("lin").double()
    wc = model.components["lin"].weight.detach().double()
    delta = w - wc
    wx = (x @ w.T).pow(2).sum()
    assert got["E_comp"] == pytest.approx(((x @ wc.T - x @ w.T).pow(2).sum() / wx).item(), rel=1e-5)
    assert got["E_delta"] == pytest.approx(((x @ delta.T - x @ w.T).pow(2).sum() / wx).item(), rel=1e-5)
    assert got["E_comp"] == pytest.approx(got["delta_energy"], rel=1e-4)
    assert got["E_delta"] == pytest.approx(got["comp_energy"], rel=1e-4)
    assert got["E_comp"] + got["E_delta"] + got["cross"] == pytest.approx(1.0, abs=1e-4)
    assert got["n_vectors"] == 22
    assert set(summarise(acc.compute())["E_comp"]) == {"mean", "min", "max"}


def test_leakage_without_delta_is_zero_for_components_and_one_for_delta():
    model = tiny_linear()
    comp = model.components["lin"]
    # put the exact weight in the components: W = (V U)^T with C = 4 < rank is impossible in
    # general, so make the target low-rank instead
    with torch.no_grad():
        model.target_model.lin.weight.copy_(comp.weight)
    acc = LeakageAccumulator(model)
    acc.update({"lin": torch.randn(32, 7)})
    got = acc.compute()["lin"]
    assert got["E_comp"] == pytest.approx(0.0, abs=1e-10)
    assert got["E_delta"] == pytest.approx(1.0, abs=1e-6)


def test_random_components_sum_with_delta_to_the_weight_and_are_restored():
    model = tiny_lm()
    before = {n: (c.V.detach().clone(), c.U.detach().clone()) for n, c in model.components.items()}
    with random_components(model, k=3, seed=0) as used:
        assert used == {"mlp": 3, "out": 3}
        deltas = model.calc_weight_deltas()
        for name, comp in model.components.items():
            torch.testing.assert_close(comp.weight + deltas[name], model.target_weight(name), atol=1e-6, rtol=1e-6)
            assert torch.linalg.matrix_rank(comp.weight).item() == 3
            assert (comp.V[:, 3:] == 0).all() and (comp.U[3:, :] == 0).all()
    for name, comp in model.components.items():
        torch.testing.assert_close(comp.V, before[name][0], atol=0, rtol=0)
        torch.testing.assert_close(comp.U, before[name][1], atol=0, rtol=0)


def test_random_components_at_full_rank_are_the_norm_matched_gaussian():
    model = tiny_linear()  # 5 x 7, C = 4 -> cap 4; rebuild with C = 5 to reach full rank
    from helpers import TinyLinear, component_model

    torch.manual_seed(0)
    model = component_model(TinyLinear(), ["lin"], C=5)
    w = model.target_weight("lin")
    assert capped_k(model, "lin", 99) == 5
    with random_components(model, k=99, seed=4):
        rand = model.components["lin"].weight
        assert rand.norm().item() == pytest.approx(w.norm().item(), rel=1e-5)
        u, s, vh = gaussian_svd(w, torch.Generator().manual_seed(4 * 100_003 + 0))
        torch.testing.assert_close(rand.double(), (u * s) @ vh, atol=1e-5, rtol=1e-5)
        assert (s[:-1] >= s[1:]).all()


def test_random_components_are_reproducible_and_seed_dependent():
    model = tiny_lm()
    with random_components(model, k=2, seed=1):
        a = model.components["mlp"].weight.clone()
    with random_components(model, k=2, seed=1):
        b = model.components["mlp"].weight.clone()
    with random_components(model, k=2, seed=2):
        c = model.components["mlp"].weight.clone()
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not torch.allclose(a, c)


def test_random_components_svd_cache_gives_the_same_components():
    """A cache shared between calls with different K changes nothing."""
    model = tiny_linear()
    cache: dict = {}
    with random_components(model, k=2, seed=3, svd_cache=cache):
        first = {n: (c.V.clone(), c.U.clone()) for n, c in model.components.items()}
    assert len(cache) == len(first)
    with random_components(model, k=2, seed=3, svd_cache=cache):
        again = {n: (c.V.clone(), c.U.clone()) for n, c in model.components.items()}
    with random_components(model, k=2, seed=3):
        plain = {n: (c.V.clone(), c.U.clone()) for n, c in model.components.items()}
    for n in first:
        for a, b, c in zip(first[n], again[n], plain[n], strict=True):
            assert torch.equal(a, b) and torch.equal(a, c)
