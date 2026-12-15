# The delta matrix in a toy parameter decomposition

Status: interim: 4-layer comparison on layer 1 finished, whole model running; four sparsity coefficients, the 20,000-step check and two adversarial seeds still training

A 500 × 500 weight matrix of exact rank 300 is decomposed as W = Σ A_c B_c + Δ with the reference VPD code (`goodfire-ai/param-decomp`, tag `vpd-paper`). The page `report.html` beside this file shows the same numbers with charts.

## Findings

1. Recovery. Across 3 seeds (0, 1, 2) of the stochastic recipe, 10,000 steps, exactly 300 components stay alive for 300 true rank-1 terms; the matched cosine similarity to the true terms averages 0.9893 (range 0.9890 to 0.9895), with a minimum of 0.9757 over all matched terms.
2. Leakage of each term. The components alone miss WX by E_comp = 6.91 × 10^-4 (range 6.64 × 10^-4 to 7.28 × 10^-4); the delta alone misses it by E_Δ = 1.04, which lies above E_comp in every seed. The cross term is -0.0439 (range -0.0457 to -0.0428) and the delta holds 0.0248 (range 0.0242 to 0.0254) of ‖W‖²_F. E_Δ exceeds 1, so the delta alone is a worse predictor of WX than an output of zero: in this toy the information sits in the components and not in ΔX.
3. Unmasked model without the delta. With every component on and the delta removed, the relative squared error is 6.91 × 10^-4 (range 6.64 × 10^-4 to 7.28 × 10^-4) (equal to E_comp by construction); with the delta present it is 2.66 × 10^-13, the floating-point rounding floor.
4. Delta at causal importance 1. Holding the delta at mask 1 instead of removing it raises the error under causal-importance masks (×1.46); stochastic masks (×1.25); adversarial masks, shared across the group (×1.62); adversarial masks, per input (×1.23); uniform random masks (×1.06), and lowers it under rounded causal-importance masks (×0.39). The factor in brackets is the mean ratio of the two errors across seeds.
5. Random baseline. For random rank-1 components taken from the SVD of a norm-matched Gaussian matrix, the same two leakage terms are K = 10: 1.05 for the random components and 0.0448 for Δ_rand; K = 300: 1.57 for the random components and 0.569 for Δ_rand; K = 500: 1.6 for the random components and 0.601 for Δ_rand. The random components miss WX by more than an output of zero would at every K, and Δ_rand = W − Rand(1…K) carries the signal, which is the reverse of the trained decomposition.
6. Recipe comparison (adversarial recipe, 10,000 steps, seed 0). Alive components: 347 against 300 true terms; matched cosine 0.9443; E_comp = 6.83 × 10^-6; E_Δ = 1.0002. Holding the delta at mask 1 multiplies the error by 1.01 under causal-importance masks, 1.00 under stochastic masks and 1.00 under shared adversarial masks, so under this recipe the delta has almost no effect on the masked errors.
7. Sparsity sweep of VPD (500 components allotted, seed 0, 10,000 steps). Alive components by sparsity coefficient: 1e-06: 385; 1e-05: 300; 3e-05: 300; 0.0001: 300; 0.001: 301. Exactly 300 are alive for coefficients from 1e-05 to 0.0001 (3 of 5 tested values).
8. Closed-form sRSPD without a retained set (COALA on W over the inputs). On the clean toy the rank rule r* = #{σ² > λ} returns exactly 300 for every λ/σ₁² between the rounding floor (about 3.07 × 10^-29) and 0.00752, a range of about 26 decades, in all 3 seeds; the effective-rank rule returns 270, 270, 270. No training is involved: one SVD of W Xᵀ.
9. Same metrics on the closed-form components at rank 300. Components alone: E_comp = 1.22 × 10^-13; delta alone: E_Δ = 1; the delta holds 1.23 × 10^-13 of ‖W‖²_F. With causal importance 0, stochastic masks give 0.333 with the delta removed and 0.333 with it present.
10. Noise (seed 0). Matrix noise 1%: VPD keeps 300 alive (matched cosine 0.989, share of the noise held by the delta 0.27); closed-form gap at rank 300: 17.6 decades. Matrix noise 10%: VPD keeps 300 alive (matched cosine 0.982, share of the noise held by the delta 0.36); closed-form gap at rank 300: 15.6 decades. Matrix noise 30%: VPD keeps 300 alive (matched cosine 0.944, share of the noise held by the delta 0.36); closed-form gap at rank 300: 14.7 decades. Matrix and input noise 1%: VPD keeps 301 alive (matched cosine 0.990, share of the noise held by the delta 0.27); closed-form gap at rank 300: 7.0 decades. Matrix and input noise 10%: VPD keeps 300 alive (matched cosine 0.996, share of the noise held by the delta 0.29); closed-form gap at rank 300: 3.0 decades. Matrix and input noise 30%: VPD keeps 300 alive (matched cosine 0.972, share of the noise held by the delta 0.16); closed-form gap at rank 300: 1.1 decades.
11. 4-layer model, layer 1, every component on and the delta removed. VPD's components reproduce the outputs of the 6 matrices with E_comp between 5.55 × 10^-8 and 0.00653; the delta alone has E_Δ between 0.994 and 1, so, as in the toy, the output is carried by the components and not by ΔX. The closed form reaches VPD's E_comp at a rank below the rank of VPD's component sum in 5 of 6 matrices. Cross-entropy: unmodified model 2.6595, VPD components 2.6614, closed form at the matching ranks 2.6609.
12. 4-layer model, equal number of rank-1 terms (components whose causal importance exceeds 0 on some evaluation position: 5,565 in total over the 6 matrices). The closed form has the lower leakage in 6 of 6 matrices; with the matrices replaced, the cross-entropy is 3.0758 for the alive VPD components alone and 2.6631 for the closed form at the same counts (unmodified model 2.6595).
13. 4-layer model, VPD under its own causal-importance masks. Each position uses 1.0 to 5.5 components per matrix, and the masked components miss the matrix output by E_comp between 0.137 and 0.911; a fixed closed-form subspace of rank 1 to 3 reaches the same local leakage. The model's loss orders the two the other way: cross-entropy 3.3366 under VPD's masks against 6.3712 for the closed form at those ranks. Local leakage and the loss of the whole model therefore rank the two methods differently: VPD is trained on the model's output, the closed form on each matrix's output.

## Recovered rank: VPD against the closed-form sRSPD

VPD sparsity sweep (500 components, seed 0):

| Sparsity coefficient | Alive components | Matched cosine (mean) | Components active per input (final) | E_comp | ‖Δ‖²_F / ‖W‖²_F | Stochastic masks, Δ removed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 385 | 0.6543 | 20.96 | 2.21 × 10^-5 | 0.0191 | 3.99 × 10^-4 |
| 1 × 10^-5 | 300 | 0.9890 | 5.86 | 7.28 × 10^-4 | 0.0254 | 0.00149 |
| 3 × 10^-5 | 300 | 0.9871 | 5.70 | 0.00445 | 0.0389 | 0.00538 |
| 1 × 10^-4 | 300 | 0.9855 | 5.34 | 0.0131 | 0.0582 | 0.0177 |
| 1 × 10^-3 | 301 | 0.9765 | 3.59 | 7.77 × 10^-4 | 0.0353 | 0.172 |

Closed-form recovered rank on the clean toy:

| λ / σ₁² | r*, seed 0 | r*, seed 1 | r*, seed 2 |
| --- | --- | --- | --- |
| 10^-30 | 444 | 446 | 443 |
| 10^-28 | 300 | 300 | 300 |
| 10^-26 | 300 | 300 | 300 |
| 10^-24 | 300 | 300 | 300 |
| 10^-22 | 300 | 300 | 300 |
| 10^-20 | 300 | 300 | 300 |
| 10^-18 | 300 | 300 | 300 |
| 10^-16 | 300 | 300 | 300 |
| 10^-14 | 300 | 300 | 300 |
| 10^-12 | 300 | 300 | 300 |
| 10^-10 | 300 | 300 | 300 |
| 10^-8 | 300 | 300 | 300 |
| 10^-6 | 300 | 300 | 300 |
| 10^-4 | 300 | 300 | 300 |
| 10^-2 | 298 | 297 | 295 |
| 0.03 | 258 | 259 | 253 |
| 0.1 | 172 | 174 | 163 |
| 0.3 | 50 | 52 | 40 |

Effect of the number of inputs (clean toy):

| Inputs used for the fit | Singular values above the rounding floor (per seed) | λ / σ₁² range giving exactly 300 (seed 0) | Effective-rank rule (per seed) |
| --- | --- | --- | --- |
| 256 | 256, 256, 255 | none: fewer inputs than the rank | 191, 189, 191 |
| 1,024 | 300, 300, 300 | 2.08 × 10^-29 to 0.00456 | 258, 258, 257 |
| 10,240 | 300, 300, 300 | 2.82 × 10^-29 to 0.00863 | 270, 270, 270 |

## Closed-form components under the same metrics

| Components | E_comp (components alone) | E_Δ (delta alone) | Cross term | ‖Δ‖²_F / ‖W‖²_F | Stochastic masks, Δ removed | Stochastic masks, Δ present | Adversarial masks, Δ removed | Adversarial masks, Δ present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Closed form, rank 100 | 0.357 | 0.643 | -7.61 × 10^-10 | 0.363 | 0.572 | 0.214 | 1 | 0.643 |
| Closed form, rank 200 | 0.0826 | 0.917 | 2.23 × 10^-10 | 0.0839 | 0.389 | 0.306 | 1 | 0.917 |
| Closed form, rank 250 | 0.024 | 0.976 | 4.49 × 10^-10 | 0.0244 | 0.35 | 0.325 | 1 | 0.976 |
| Closed form, rank 270 | 0.0109 | 0.989 | 7.09 × 10^-10 | 0.0111 | 0.34 | 0.33 | 1 | 0.989 |
| Closed form, rank 300 | 1.22 × 10^-13 | 1 | 2.84 × 10^-10 | 1.23 × 10^-13 | 0.333 | 0.333 | 1 | 1 |
| Closed form, rank 350 | 1.20 × 10^-13 | 1 | 4.84 × 10^-10 | 1.14 × 10^-13 | 0.333 | 0.333 | 1 | 1 |
| Closed form, rank 400 | 1.19 × 10^-13 | 1 | 5.38 × 10^-10 | 1.10 × 10^-13 | 0.334 | 0.333 | 1 | 1 |
| Closed form, rank 500 | 1.19 × 10^-13 | 1 | 1.77 × 10^-10 | 1.09 × 10^-13 | 0.334 | 0.334 | 1 | 1 |
| VPD, 300 alive (trained causal importances) | 6.91 × 10^-4 | 1.04 | -0.0439 | 0.0248 | 0.0015 | 0.00187 | 0.00386 | 0.00626 |

## Noise

Closed form (per-seed values separated by commas; metrics at rank 300 from seed 0 under noise):

| Condition | Singular values above the rounding floor | Gap at rank 300 (decades of λ) | Effective-rank rule | r* at λ/σ₁² = 10^-2 | r* at λ/σ₁² = 10^-4 | E_comp at rank 300 | Share of the noise held by Δ at rank 300 | Rank-300 sum against clean W (output error) | Noisy W against clean W (output error) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 300, 300, 300 | 26.5 | 270, 270, 270 | 298, 297, 295 | 300, 300, 300 | 1.22 × 10^-13 |  |  |  |
| matrix noise 1% | 300, 300, 300 | 17.6 | 270, 270, 270 | 298, 297, 295 | 300, 300, 300 | 1.84 × 10^-13 | 0.159 | 6.00 × 10^-5 | 6.00 × 10^-5 |
| matrix noise 10% | 300, 300, 300 | 15.6 | 270, 270, 270 | 298, 297, 295 | 300, 300, 300 | 1.84 × 10^-13 | 0.159 | 0.006 | 0.006 |
| matrix noise 30% | 300, 300, 300 | 14.7 | 270, 271, 270 | 298, 296, 296 | 300, 300, 300 | 1.86 × 10^-13 | 0.159 | 0.054 | 0.054 |
| matrix and input noise 1% | 416, 417, 413 | 7.0 | 271, 270, 270 | 298, 297, 295 | 300, 300, 300 | 9.87 × 10^-10 | 0.159 | 6.00 × 10^-5 | 6.00 × 10^-5 |
| matrix and input noise 10% | 498, 499, 499 | 3.0 | 275, 275, 274 | 298, 297, 295 | 300, 300, 300 | 9.77 × 10^-6 | 0.159 | 0.006 | 0.006 |
| matrix and input noise 30% | 499, 500, 500 | 1.1 | 295, 295, 294 | 299, 298, 296 | 404, 404, 400 | 7.19 × 10^-4 | 0.158 | 0.054 | 0.054 |

VPD (500 components, seed 0):

| Condition | Alive components | Matched cosine (mean) | E_comp | E_Δ | ‖Δ‖²_F / ‖W‖²_F | Share of the noise held by Δ | Component sum against clean W (output error) | Noisy W against clean W (output error) | Stochastic masks: Δ present ÷ Δ removed | Adversarial masks: Δ present ÷ Δ removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 300 | 0.9890 | 7.28 × 10^-4 | 1.04 | 0.0254 |  |  |  | 1.26 | 1.65 |
| matrix noise 1% | 300 | 0.9889 | 7.27 × 10^-4 | 1.04 | 0.0257 | 0.275 | 7.89 × 10^-4 | 6.00 × 10^-5 | 1.25 | 1.65 |
| matrix noise 10% | 300 | 0.9818 | 6.93 × 10^-4 | 1.04 | 0.0388 | 0.358 | 0.00697 | 0.006 | 1.25 | 1.64 |
| matrix noise 30% | 300 | 0.9441 | 6.41 × 10^-4 | 1.04 | 0.0989 | 0.362 | 0.0569 | 0.054 | 1.25 | 1.61 |
| matrix and input noise 1% | 301 | 0.9896 | 6.77 × 10^-4 | 1.04 | 0.0234 | 0.271 | 7.30 × 10^-4 | 6.00 × 10^-5 | 1.23 | 1.60 |
| matrix and input noise 10% | 300 | 0.9963 | 5.72 × 10^-4 | 1.04 | 0.00356 | 0.287 | 0.00678 | 0.006 | 1.13 | 1.29 |
| matrix and input noise 30% | 300 | 0.9719 | 5.56 × 10^-4 | 1.01 | 0.00725 | 0.159 | 0.0547 | 0.054 | 0.98 | 1.01 |

## 4-layer language model: VPD components against the closed-form sRSPD

The paper's decomposition (run s-55ea3f9b, step 400,000) of the 4-layer model (run t-9d2b8f02), layer 1: 6 matrices. X are the inputs of each matrix on held-out validation text: 98,304 token positions fit the closed form and 98,304 separate positions evaluate both methods. The closed form is the sRSPD solution with no retained set (COALA): the leading r left singular vectors U_r of W Xᵀ give the components U_rU_rᵀW. Leakage is E_comp = ‖(components − W) X‖² / ‖W X‖² with the delta removed. A VPD component counts as alive at a threshold when its causal importance exceeds the threshold on at least one evaluation position.

Code commit of the job: `8950a210489306b925214453784ac4d07e295c78`; processor only, no autocast.

Equal number of rank-1 terms:

| Matrix | Components allotted | Alive (threshold 0) | VPD, alive components alone | Closed form, same number of terms | Closed-form rank reaching the VPD value |
| --- | --- | --- | --- | --- | --- |
| 1 · mlp.c_fc | 3072 | 1723 (rank 768) | 0.035 | 0 | 74 |
| 1 · mlp.down_proj | 3584 | 1819 (rank 768) | 0.034 | 0 | 235 |
| 1 · attn.q_proj | 512 | 279 | 0.202 | 0.0173 | 19 |
| 1 · attn.k_proj | 512 | 307 | 0.0751 | 0.00619 | 23 |
| 1 · attn.v_proj | 1024 | 719 | 0.145 | 2.36 × 10^-5 | 161 |
| 1 · attn.o_proj | 1024 | 718 | 0.0987 | 1.26 × 10^-5 | 143 |

Every component on:

| Matrix | Shape (out × in) | VPD E_comp, every component on | E_Δ | ‖Δ‖²_F / ‖W‖²_F | Rank of the VPD component sum | Closed-form rank reaching the same E_comp |
| --- | --- | --- | --- | --- | --- | --- |
| 1 · mlp.c_fc | 3072 × 768 | 5.55 × 10^-8 | 1 | 3.94 × 10^-8 | 768 of 768 | 768 |
| 1 · mlp.down_proj | 768 × 3072 | 5.62 × 10^-6 | 1 | 2.23 × 10^-7 | 768 of 768 | 767 |
| 1 · attn.q_proj | 768 × 768 | 0.00653 | 0.994 | 0.0122 | 512 of 768 | 385 |
| 1 · attn.k_proj | 768 × 768 | 0.00239 | 0.998 | 0.0154 | 512 of 768 | 404 |
| 1 · attn.v_proj | 768 × 768 | 1.91 × 10^-5 | 1 | 2.44 × 10^-7 | 768 of 768 | 723 |
| 1 · attn.o_proj | 768 × 768 | 1.00 × 10^-6 | 1 | 2.09 × 10^-7 | 768 of 768 | 747 |

VPD under its causal-importance masks:

| Matrix | Components per position | VPD E_comp, causal-importance masks | VPD E_comp, rounded masks | Closed form at that many terms (rounded up to 1) | Closed-form rank reaching the masked VPD value |
| --- | --- | --- | --- | --- | --- |
| 1 · mlp.c_fc | 4.18 | 0.639 | 0.623 | 0.0918 | 1 |
| 1 · mlp.down_proj | 3.13 | 0.137 | 0.134 | 0.127 | 2 |
| 1 · attn.q_proj | 1.00 | 0.591 | 0.601 | 0.375 | 1 |
| 1 · attn.k_proj | 1.25 | 0.28 | 0.275 | 0.154 | 1 |
| 1 · attn.v_proj | 3.91 | 0.911 | 0.915 | 0.833 | 2 |
| 1 · attn.o_proj | 5.47 | 0.717 | 0.712 | 0.617 | 3 |

Alive components by threshold:

| Matrix | Components allotted | Peak causal importance above 0 | Peak causal importance above 0.01 | Peak causal importance above 0.1 | Peak causal importance above 0.5 |
| --- | --- | --- | --- | --- | --- |
| 1 · mlp.c_fc | 3072 | 1723 | 244 | 241 | 237 |
| 1 · mlp.down_proj | 3584 | 1819 | 207 | 205 | 204 |
| 1 · attn.q_proj | 512 | 279 | 13 | 12 | 11 |
| 1 · attn.k_proj | 512 | 307 | 49 | 48 | 48 |
| 1 · attn.v_proj | 1024 | 719 | 228 | 222 | 219 |
| 1 · attn.o_proj | 1024 | 718 | 98 | 96 | 96 |

Cross-entropy with the matrices of layer 1 replaced (delta removed):

| Layer matrices replaced by | Cross-entropy (nats per token) | Increase over the unmodified model | KL to the unmodified model | Closed-form ranks used |
| --- | --- | --- | --- | --- |
| unmodified model | 2.6595 |  |  |  |
| VPD, every component on | 2.6614 | +0.0020 | 0.00242 |  |
| closed form at the rank that reaches the leakage of the row above | 2.6609 | +0.0015 | 0.00166 | 768, 767, 385, 404, 723, 747 |
| VPD, alive components alone (threshold 0) | 3.0758 | +0.4164 | 0.41 |  |
| closed form at the same number of terms (threshold 0) | 2.6631 | +0.0036 | 0.00386 | 768, 768, 279, 307, 719, 718 |
| VPD under its causal-importance masks | 3.3366 | +0.6772 | 0.695 |  |
| closed form at the rank that reaches the leakage of the row above | 6.3712 | +3.7117 | 3.7 | 1, 2, 1, 1, 2, 3 |


## Limits

- The toy measures squared error on one linear map. On the 4-layer language model (run s-55ea3f9b) only the comparison of the VPD components with the closed form is reported, with the delta removed; the grid of stochastic and adversarial masks with the delta removed or held at causal importance 1 has not been run on that model. That comparison uses one validation shard (separate token positions for fitting and for evaluation), a processor, and no bf16 autocast, and the closed form is fitted per matrix on the inputs of the unmodified model.
- The adversarial recipe trains with a one-step adversary, because the reference code restricts the paper's persistent adversary to language-model tasks.
- The toy uses batch 1,024 and not the 4,096 first planned, for training speed on four processor cores.
- 4-layer model, all layers
- sparsity coefficients 3e-6, 3e-4, 3e-3, 1e-2
- 20,000-step convergence check
- adversarial recipe seeds 1 and 2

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

### tms_s1_10k (recipe `tms`, seed 1, 10000 steps, batch 1024, C = 500, sparsity coefficient 1e-05)

- Alive components: **300** (true rank-1 terms: 300); rank of Σ A_c B_c: 489
- Matched cosine similarity to the true terms: mean 0.9895, median 0.9896, minimum 0.9816; fraction above 0.9: 1.000, above 0.99: 0.427
- ‖Δ‖²_F/‖W‖²_F = 0.0242; fraction of ‖Δ‖²_F inside the span of the inputs: 0.0285

Relative squared error ‖out − Wx‖²/‖Wx‖² (10 groups of 1024 inputs; ± is the standard error across groups):

| mask mode | delta removed (mask 0) | delta present (mask 1) | upstream default |
| --- | --- | --- | --- |
| target model (no decomposition) | 0 ± 0 | | |
| all components on | 0.000681 ± 1.7e-06 | 2.65e-13 ± 5.7e-16 | = delta removed |
| causal-importance masks | 0.003179 ± 3.2e-05 | 0.004603 ± 3.4e-05 | = delta removed |
| rounded masks | 0.00298 ± 1.1e-05 | 0.001167 ± 6.1e-06 | = delta removed |
| uniform random masks | 0.3318 ± 0.0011 | 0.3528 ± 0.0012 | = delta removed |
| all components off | 1 ± 0 | 1.043 ± 7.6e-05 | = delta removed |
| stochastic masks | 0.001503 ± 1.1e-05 | 0.001878 ± 1.3e-05 | 0.001578 ± 1e-05 |
| adversarial masks (shared across the group) | 0.003882 ± 2.9e-05 | 0.006233 ± 3.3e-05 | 0.005604 ± 0.00021 |
| adversarial masks (per input) | 0.006053 ± 3.5e-05 | 0.007441 ± 3.7e-05 | 0.007035 ± 3.6e-05 |

Leakage of each term:

| matrix | E_comp = ‖ΣA_cB_c·X − WX‖²/‖WX‖² | E_Δ = ‖ΔX − WX‖²/‖WX‖² | cross term | ‖Δ‖²_F/‖W‖²_F |
| --- | --- | --- | --- | --- |
| W (500 × 500) | 0.000681 | 1.043 | -0.04335 | 0.02422 |

Random rank-1 components (causal importance 0):

| K | E_rand = ‖Rand(1…K)X − WX‖²/‖WX‖² | ‖Δ_rand X − WX‖²/‖WX‖² | cross term | rel_mse: Rand only | rel_mse: Δ_rand only | rel_mse: stochastic, Δ removed | rel_mse: stochastic, Δ present | rel_mse: adversarial, Δ removed | rel_mse: adversarial, Δ present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.006 | 0.005243 | -0.01086 | 1.006 ± 0.00036 | 0.005247 ± 0.00031 | 1.002 ± 0.00011 | 0.001714 ± 8.1e-05 | 1.006 ± 0.00036 | 0.005247 ± 0.00031 |
| 10 | 1.046 | 0.04563 | -0.09136 | 1.046 ± 0.00051 | 0.04564 ± 0.00066 | 1.015 ± 6.1e-05 | 0.01526 ± 0.00029 | 1.046 ± 0.00051 | 0.04564 ± 0.00066 |
| 50 | 1.189 | 0.1898 | -0.3786 | 1.189 ± 0.0011 | 0.1898 ± 0.00088 | 1.063 ± 0.00028 | 0.0632 ± 0.00024 | 1.183 ± 0.0041 | 0.1898 ± 0.00088 |
| 100 | 1.323 | 0.3224 | -0.6453 | 1.323 ± 0.0011 | 0.3224 ± 0.0013 | 1.108 ± 0.00079 | 0.1075 ± 0.00041 | 1.319 ± 0.0017 | 0.3224 ± 0.0013 |
| 200 | 1.49 | 0.4889 | -0.9788 | 1.49 ± 0.0022 | 0.4889 ± 0.0013 | 1.163 ± 0.00085 | 0.1631 ± 0.00031 | 1.478 ± 0.002 | 0.4889 ± 0.0013 |
| 300 | 1.57 | 0.5682 | -1.138 | 1.57 ± 0.0022 | 0.5682 ± 0.0012 | 1.19 ± 0.00065 | 0.1895 ± 0.00046 | 1.56 ± 0.0008 | 0.5682 ± 0.0012 |
| 400 | 1.599 | 0.5963 | -1.195 | 1.599 ± 0.0021 | 0.5964 ± 0.0013 | 1.2 ± 0.00058 | 0.1986 ± 0.00053 | 1.584 ± 0.0045 | 0.5964 ± 0.0013 |
| 500 | 1.603 | 0.6003 | -1.203 | 1.603 ± 0.0022 | 0.6003 ± 0.0013 | 1.202 ± 0.00084 | 0.1998 ± 0.00063 | 1.59 ± 0.0048 | 0.6003 ± 0.0013 |

### tms_s2_10k (recipe `tms`, seed 2, 10000 steps, batch 1024, C = 500, sparsity coefficient 1e-05)

- Alive components: **300** (true rank-1 terms: 300); rank of Σ A_c B_c: 488
- Matched cosine similarity to the true terms: mean 0.9893, median 0.9897, minimum 0.9787; fraction above 0.9: 1.000, above 0.99: 0.423
- ‖Δ‖²_F/‖W‖²_F = 0.0247; fraction of ‖Δ‖²_F inside the span of the inputs: 0.0272

Relative squared error ‖out − Wx‖²/‖Wx‖² (10 groups of 1024 inputs; ± is the standard error across groups):

| mask mode | delta removed (mask 0) | delta present (mask 1) | upstream default |
| --- | --- | --- | --- |
| target model (no decomposition) | 0 ± 0 | | |
| all components on | 0.0006644 ± 2e-06 | 2.689e-13 ± 5.8e-16 | = delta removed |
| causal-importance masks | 0.003171 ± 3.9e-05 | 0.004566 ± 4.5e-05 | = delta removed |
| rounded masks | 0.002983 ± 1.4e-05 | 0.00118 ± 7.3e-06 | = delta removed |
| uniform random masks | 0.3332 ± 0.0015 | 0.354 ± 0.0016 | = delta removed |
| all components off | 1 ± 0 | 1.042 ± 0.00012 | = delta removed |
| stochastic masks | 0.001493 ± 1.1e-05 | 0.001868 ± 1.5e-05 | 0.001571 ± 1.2e-05 |
| adversarial masks (shared across the group) | 0.003875 ± 3.3e-05 | 0.006244 ± 4.6e-05 | 0.00586 ± 9.1e-05 |
| adversarial masks (per input) | 0.006031 ± 4.8e-05 | 0.00741 ± 6e-05 | 0.007007 ± 5.7e-05 |

Leakage of each term:

| matrix | E_comp = ‖ΣA_cB_c·X − WX‖²/‖WX‖² | E_Δ = ‖ΔX − WX‖²/‖WX‖² | cross term | ‖Δ‖²_F/‖W‖²_F |
| --- | --- | --- | --- | --- |
| W (500 × 500) | 0.0006643 | 1.042 | -0.0428 | 0.02474 |

Random rank-1 components (causal importance 0):

| K | E_rand = ‖Rand(1…K)X − WX‖²/‖WX‖² | ‖Δ_rand X − WX‖²/‖WX‖² | cross term | rel_mse: Rand only | rel_mse: Δ_rand only | rel_mse: stochastic, Δ removed | rel_mse: stochastic, Δ present | rel_mse: adversarial, Δ removed | rel_mse: adversarial, Δ present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.005 | 0.004696 | -0.009549 | 1.005 ± 8.9e-05 | 0.004696 ± 7.4e-05 | 1.002 ± 2e-05 | 0.001579 ± 2.2e-05 | 1.005 ± 8.9e-05 | 0.004696 ± 7.4e-05 |
| 10 | 1.047 | 0.04447 | -0.09129 | 1.047 ± 0.0008 | 0.04447 ± 0.0003 | 1.016 ± 0.00028 | 0.01482 ± 9.2e-05 | 1.047 ± 0.0008 | 0.04447 ± 0.0003 |
| 50 | 1.193 | 0.1883 | -0.3816 | 1.193 ± 4.9e-05 | 0.1883 ± 9.2e-05 | 1.065 ± 0.00016 | 0.0628 ± 0.00018 | 1.191 ± 0.00019 | 0.1883 ± 9.2e-05 |
| 100 | 1.328 | 0.322 | -0.6505 | 1.328 ± 0.00068 | 0.322 ± 0.00035 | 1.11 ± 0.00021 | 0.1072 ± 1.4e-05 | 1.321 ± 0.0029 | 0.322 ± 0.00035 |
| 200 | 1.49 | 0.4879 | -0.9775 | 1.49 ± 0.0011 | 0.4879 ± 0.00014 | 1.164 ± 0.00073 | 0.1628 ± 0.00017 | 1.475 ± 0.0027 | 0.4879 ± 0.00014 |
| 300 | 1.57 | 0.5675 | -1.137 | 1.57 ± 0.001 | 0.5675 ± 0.00032 | 1.19 ± 0.00051 | 0.1891 ± 0.00016 | 1.559 ± 0.0015 | 0.5675 ± 0.00032 |
| 400 | 1.596 | 0.5957 | -1.192 | 1.596 ± 0.0013 | 0.5957 ± 0.00036 | 1.199 ± 0.00082 | 0.1985 ± 0.00028 | 1.578 ± 0.0042 | 0.5957 ± 0.00036 |
| 500 | 1.6 | 0.5997 | -1.2 | 1.6 ± 0.0014 | 0.5997 ± 0.00037 | 1.201 ± 0.00065 | 0.1997 ± 0.00023 | 1.583 ± 0.0062 | 0.5997 ± 0.00037 |

### adv_s0_10k (recipe `adversarial`, seed 0, 10000 steps, batch 1024, C = 500, sparsity coefficient 1e-05)

- Alive components: **347** (true rank-1 terms: 300); rank of Σ A_c B_c: 497
- Matched cosine similarity to the true terms: mean 0.9443, median 0.9678, minimum 0.6156; fraction above 0.9: 0.867, above 0.99: 0.000
- ‖Δ‖²_F/‖W‖²_F = 0.0672; fraction of ‖Δ‖²_F inside the span of the inputs: 0.000104

Relative squared error ‖out − Wx‖²/‖Wx‖² (10 groups of 1024 inputs; ± is the standard error across groups):

| mask mode | delta removed (mask 0) | delta present (mask 1) | upstream default |
| --- | --- | --- | --- |
| target model (no decomposition) | 0 ± 0 | | |
| all components on | 6.824e-06 ± 8.5e-08 | 2.517e-13 ± 2.2e-16 | = delta removed |
| causal-importance masks | 0.0008284 ± 7.3e-06 | 0.0008342 ± 7.4e-06 | = delta removed |
| rounded masks | 3.506e-05 ± 6.5e-07 | 2.566e-05 ± 5e-07 | = delta removed |
| uniform random masks | 0.331 ± 0.0016 | 0.3311 ± 0.0016 | = delta removed |
| all components off | 1 ± 0 | 1 ± 8e-06 | = delta removed |
| stochastic masks | 0.0002839 ± 2.9e-06 | 0.0002847 ± 2.8e-06 | 0.0002829 ± 3.6e-06 |
| adversarial masks (shared across the group) | 0.0008296 ± 6.2e-06 | 0.0008284 ± 7.7e-06 | 0.0008267 ± 8e-06 |
| adversarial masks (per input) | 0.0009338 ± 8.5e-06 | 0.0009398 ± 8.5e-06 | 0.0009444 ± 8.6e-06 |

Leakage of each term:

| matrix | E_comp = ‖ΣA_cB_c·X − WX‖²/‖WX‖² | E_Δ = ‖ΔX − WX‖²/‖WX‖² | cross term | ‖Δ‖²_F/‖W‖²_F |
| --- | --- | --- | --- | --- |
| W (500 × 500) | 6.825e-06 | 1 | -0.0001894 | 0.06716 |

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

