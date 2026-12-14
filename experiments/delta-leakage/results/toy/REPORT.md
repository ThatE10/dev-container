# The delta matrix in a toy parameter decomposition

Status: Interim · seed 0 only · 14 December 2026

A 500 × 500 weight matrix of exact rank 300 is decomposed as W = Σ A_c B_c + Δ with the reference VPD code (`goodfire-ai/param-decomp`, tag `vpd-paper`). The page `report.html` beside this file shows the same numbers with charts.

## Findings

1. Recovery. Across 1 seed (0) of the stochastic recipe, 10,000 steps, exactly 300 components stay alive for 300 true rank-1 terms; the matched cosine similarity to the true terms averages 0.9890, with a minimum of 0.9757 over all matched terms.
2. Leakage of each term. The components alone miss WX by E_comp = 7.28 × 10^-4; the delta alone misses it by E_Δ = 1.04, which lies above E_comp in every seed. The cross term is -0.0457 and the delta holds 0.0254 of ‖W‖²_F. E_Δ exceeds 1, so the delta alone is a worse predictor of WX than an output of zero: in this toy the information sits in the components and not in ΔX.
3. Unmasked model without the delta. With every component on and the delta removed, the relative squared error is 7.28 × 10^-4 (equal to E_comp by construction); with the delta present it is 2.65 × 10^-13, the floating-point rounding floor.
4. Delta at causal importance 1. Holding the delta at mask 1 instead of removing it raises the error under causal-importance masks (×1.48); stochastic masks (×1.26); adversarial masks, shared across the group (×1.65); adversarial masks, per input (×1.24); uniform random masks (×1.07), and lowers it under rounded causal-importance masks (×0.38). The factor in brackets is the mean ratio of the two errors across seeds.
5. Random baseline. For random rank-1 components taken from the SVD of a norm-matched Gaussian matrix, the same two leakage terms are K = 10: 1.05 for the random components and 0.0443 for Δ_rand; K = 300: 1.57 for the random components and 0.57 for Δ_rand; K = 500: 1.6 for the random components and 0.603 for Δ_rand. The random components miss WX by more than an output of zero would at every K, and Δ_rand = W − Rand(1…K) carries the signal, which is the reverse of the trained decomposition.

## Limits

- The toy measures squared error on one linear map. The cross-entropy measurements on the 4-layer language model (run `s-55ea3f9b`) have not been run; nothing here is evidence about that model.
- The adversarial recipe trains with a one-step adversary, because the reference code restricts the paper's persistent adversary to language-model tasks.
- The toy uses batch 1,024 and not the 4,096 first planned, for training speed on four processor cores.
- Interim state: seeds 1 and 2 of the stochastic recipe, the 20,000-step convergence check and the adversarial recipe are still training; the report is regenerated when they finish.

## Every run

### tms_s0_10k (recipe `tms`, seed 0, 10000 steps, batch 1024, C = 500, sparsity coefficient 1e-05)

- Alive components: **300** (true rank-1 terms: 300); rank of Σ A_c B_c: 491
- Matched cosine similarity to the true terms: mean 0.9890, median 0.9894, minimum 0.9757; fraction above 0.9: 1.000, above 0.99: 0.423
- ‖Δ‖²_F/‖W‖²_F = 0.0254; fraction of ‖Δ‖²_F inside the span of the inputs: 0.0291

Relative squared error ‖out − Wx‖²/‖Wx‖² (10 groups of 1024 inputs; ± is the standard error across groups):

| mask mode | delta removed (mask 0) | delta present (mask 1) | upstream default |
| --- | --- | --- | --- |
| target model (no decomposition) | 0 ± 0 | | |
| all components on | 0.0007283 ± 3.2e-06 | 2.649e-13 ± 4e-16 | = delta removed |
| causal-importance masks | 0.003109 ± 9.4e-06 | 0.004611 ± 1.5e-05 | = delta removed |
| rounded masks | 0.003085 ± 1.4e-05 | 0.001179 ± 5.6e-06 | = delta removed |
| uniform random masks | 0.3306 ± 0.0013 | 0.3527 ± 0.0014 | = delta removed |
| all components off | 1 ± 0 | 1.045 ± 0.00017 | = delta removed |
| stochastic masks | 0.001491 ± 6.1e-06 | 0.001879 ± 9.4e-06 | 0.00157 ± 7.3e-06 |
| adversarial masks (shared across the group) | 0.003813 ± 1.6e-05 | 0.006293 ± 3e-05 | 0.005803 ± 7.1e-05 |
| adversarial masks (per input) | 0.006028 ± 1.7e-05 | 0.007472 ± 2.4e-05 | 0.007071 ± 2.3e-05 |

Leakage of each term:

| matrix | E_comp = ‖ΣA_cB_c·X − WX‖²/‖WX‖² | E_Δ = ‖ΔX − WX‖²/‖WX‖² | cross term | ‖Δ‖²_F/‖W‖²_F |
| --- | --- | --- | --- | --- |
| W (500 × 500) | 0.0007282 | 1.045 | -0.04568 | 0.0254 |

Random rank-1 components (causal importance 0):

| K | E_rand = ‖Rand(1…K)X − WX‖²/‖WX‖² | ‖Δ_rand X − WX‖²/‖WX‖² | cross term | rel_mse: Rand only | rel_mse: Δ_rand only | rel_mse: stochastic, Δ removed | rel_mse: stochastic, Δ present | rel_mse: adversarial, Δ removed | rel_mse: adversarial, Δ present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.005 | 0.005017 | -0.009972 | 1.005 ± 0.00011 | 0.005015 ± 0.00011 | 1.002 ± 6.6e-05 | 0.001673 ± 2.9e-05 | 1.005 ± 0.00011 | 0.005015 ± 0.00011 |
| 10 | 1.045 | 0.04431 | -0.08948 | 1.045 ± 0.00038 | 0.04432 ± 0.00035 | 1.015 ± 0.00022 | 0.01488 ± 0.00015 | 1.045 ± 0.00038 | 0.04432 ± 0.00035 |
| 50 | 1.19 | 0.1902 | -0.3805 | 1.19 ± 0.00068 | 0.1902 ± 0.00057 | 1.063 ± 0.0006 | 0.0635 ± 0.0005 | 1.186 ± 0.0021 | 0.1902 ± 0.00057 |
| 100 | 1.323 | 0.3244 | -0.6479 | 1.323 ± 0.00062 | 0.3244 ± 0.00025 | 1.108 ± 0.00048 | 0.1084 ± 5.1e-05 | 1.317 ± 0.0016 | 0.3244 ± 0.00025 |
| 200 | 1.49 | 0.4905 | -0.9807 | 1.49 ± 0.00031 | 0.4905 ± 0.00022 | 1.163 ± 0.00011 | 0.1636 ± 0.00035 | 1.476 ± 0.0025 | 0.4905 ± 0.00022 |
| 300 | 1.572 | 0.5704 | -1.143 | 1.572 ± 0.00039 | 0.5704 ± 0.00038 | 1.191 ± 0.00018 | 0.1899 ± 0.00036 | 1.561 ± 0.0025 | 0.5704 ± 0.00038 |
| 400 | 1.601 | 0.5987 | -1.2 | 1.601 ± 0.00038 | 0.5987 ± 0.00029 | 1.201 ± 7e-05 | 0.1997 ± 0.00021 | 1.586 ± 0.0074 | 0.5987 ± 0.00029 |
| 500 | 1.604 | 0.6026 | -1.206 | 1.604 ± 0.00041 | 0.6026 ± 0.00028 | 1.202 ± 0.00039 | 0.2007 ± 0.00016 | 1.587 ± 0.0016 | 0.6026 ± 0.00028 |

