# Full 4-layer model: delta matrix and closed-form sRSPD

Status: final

The pretrained parameter components of the paper's 4-layer language model (decomposition run s-55ea3f9b, `model_400000.pth`; 24 decomposed matrices) are evaluated on held-out validation text. Two questions: what the delta Δ = W − Σ A_cB_c contributes when it is removed or held at causal importance 1, and how the VPD components compare with the closed-form sRSPD on each matrix. The page `report.html` beside this file shows the same numbers with charts.

## Findings

1. The unmasked model without the delta. With every component on and the delta removed, the cross-entropy on held-out validation text is 2.7371 nats per token against 2.7267 for the unmodified model (+0.0104; +0.0104 ± 0.0003 on the same groups; KL to the unmodified model 0.0114). With the delta present the components and the delta reproduce the model (2.7269; KL 6.23 × 10^-4). Measured on 12 groups of 128 sequences of 512 tokens (786,432 token positions).
2. The delta held at causal importance 1 under stochastic masks. Cross-entropy 2.8621 with the delta removed (+0.1354 over the unmodified model) and 2.8622 with the delta held at causal importance 1 (+0.1355); at the upstream default 2.8617 (+0.1350). Measured on the same groups, holding the delta at 1 changes the cross-entropy by +0.0001 ± 0.0001 nats relative to removing it (0.9 standard errors, not distinguishable from zero).
3. The delta held at causal importance 1 under adversarial masks. Cross-entropy 3.4342 with the delta removed (+0.7076 over the unmodified model) and 3.4373 with the delta held at causal importance 1 (+0.7106); at the upstream default 3.4228 (+0.6961). Measured on the same groups, holding the delta at 1 changes the cross-entropy by +0.0031 ± 0.0458 nats relative to removing it (0.1 standard errors, not distinguishable from zero).
4. Fixed masks. Causal-importance masks: 3.0087 with the delta removed, 3.0086 with it present; rounded masks: 2.9636 and 2.9637. With every component off the cross-entropy is 69.9013 without the delta and 69.9017 with the delta alone: the delta by itself recovers none of the distance between the ablated and the unmodified model.
5. Leakage of each term per matrix (24 matrices, inputs of the unmodified model). Components alone: E_comp between 5.64 × 10^-8 and 0.00655; delta alone: E_Δ between 0.994 and 1; cross term between -5.32 × 10^-4 and 1.50 × 10^-4; the delta holds between 3.94 × 10^-8 and 0.0154 of ‖W‖²_F. On every matrix the output WX is carried by the components and not by ΔX. Against the separate comparison job (other token positions, no autocast) the E_comp values agree within a factor of 0.99 to 1.02.
6. Random rank-1 baseline (top K singular terms of a Gaussian matrix rescaled to ‖W‖_F, causal importance 0, Δ_rand = W − Rand(1…K)); mean over matrices. K = 1: E_rand 1, cross-entropy 69.2878 with the random terms alone and 2.7523 with Δ_rand alone; K = 10: E_rand 1.02, cross-entropy 41.4379 with the random terms alone and 3.3367 with Δ_rand alone; K = 100: E_rand 1.2, cross-entropy 14.1212 with the random terms alone and 9.4102 with Δ_rand alone; K = alive count of each matrix (217 to 768, sum 14,058): E_rand 1.55, cross-entropy 14.5824 with the random terms alone and 10.2796 with Δ_rand alone; K = full rank of each matrix (512 to 768, sum 16,384): E_rand 1.57, cross-entropy 14.4564 with the random terms alone and 10.3219 with Δ_rand alone. Unmodified model on the same 2 groups: 2.7056.
7. Convergence. The criterion (standard error of the cross-entropy at most 1% of the distance to the unmodified model, or 0.002 nats) is not met by 13 of 17 cells after 12 groups (the limit was 12). The largest standard error of a cross-entropy is 0.0728 nats (all components off, Δ present (mask 1)). These standard errors are dominated by the variation of the text between groups, which every cell shares; the differences measured on the same groups, given in the table of paired differences, are the precise statement of the delta's effect.
8. 4-layer model, all 4 layers, every component on and the delta removed. VPD's components reproduce the outputs of the 24 matrices with E_comp between 5.55 × 10^-8 and 0.00653; the delta alone has E_Δ between 0.994 and 1, so, as in the toy, the output is carried by the components and not by ΔX. The closed form reaches VPD's E_comp at a rank below the rank of VPD's component sum in 18 of 24 matrices. Cross-entropy: unmodified model 2.6595, VPD components 2.6697, closed form at the matching ranks 2.6678.
9. 4-layer model, equal number of rank-1 terms (components whose causal importance exceeds 0 on some evaluation position: 26,013 in total over the 24 matrices). The closed form has the lower leakage in 24 of 24 matrices; with the matrices replaced, the cross-entropy is 3.4734 for the alive VPD components alone and 2.6896 for the closed form at the same counts (unmodified model 2.6595).
10. 4-layer model, equal number of rank-1 terms (components whose causal importance exceeds 0.01 on some evaluation position: 9,913 in total over the 24 matrices). The closed form has the lower leakage in 24 of 24 matrices; with the matrices replaced, the cross-entropy is 3.9860 for the alive VPD components alone and 3.7258 for the closed form at the same counts (unmodified model 2.6595).
11. 4-layer model, VPD under its own causal-importance masks. Each position uses 1.0 to 43.5 components per matrix, and the masked components miss the matrix output by E_comp between 0.137 and 1.21; a fixed closed-form subspace of rank 1 to 23 reaches the same local leakage. The model's loss orders the two the other way: cross-entropy 2.9342 under VPD's masks against 14.6003 for the closed form at those ranks. Local leakage and the loss of the whole model therefore rank the two methods differently: VPD is trained on the model's output, the closed form on each matrix's output.

## What the delta contributes: cross-entropy by mask mode and delta policy

The paper's decomposition (run s-55ea3f9b, step 400,000) of the 4-layer model (run t-9d2b8f02), all 24 decomposed matrices at once, on held-out validation text: 12 groups of 128 sequences of 512 tokens. Stochastic rows average 4 mask draws per microbatch; adversarial rows take the worst of 2 random initialisations of 20 sign-gradient steps of size 0.1, one adversary shared by each group, as the run's own evaluation configures it. Values are means over groups ± the standard error between groups.

Card: NVIDIA A100-SXM4-80GB; bf16 autocast: True; data: parquet:val-00000-of-00012.parquet.

Cross-entropy (nats per token):

| Mask mode | Δ removed (mask 0) | Δ present (mask 1) | upstream default |
| --- | --- | --- | --- |
| Unmodified model | 2.7267 ± 0.0185 |  |  |
| All components on | 2.7371 ± 0.0185 | 2.7269 ± 0.0185 | same as Δ removed |
| Rounded causal-importance masks | 2.9636 ± 0.0190 | 2.9637 ± 0.0191 | same as Δ removed |
| Causal-importance masks | 3.0087 ± 0.0190 | 3.0086 ± 0.0190 | same as Δ removed |
| Stochastic masks | 2.8621 ± 0.0184 | 2.8622 ± 0.0184 | 2.8617 ± 0.0184 |
| Adversarial masks, shared across the group | 3.4342 ± 0.0223 | 3.4373 ± 0.0289 | 3.4228 ± 0.0184 |
| Uniform random masks | 9.3177 ± 0.0146 | 9.3296 ± 0.0146 | same as Δ removed |
| All components off | 69.9013 ± 0.0727 | 69.9017 ± 0.0728 | same as Δ removed |

KL divergence to the unmodified model (nats per token):

| Mask mode | Δ removed (mask 0) | Δ present (mask 1) | upstream default |
| --- | --- | --- | --- |
| All components on | 0.0114 ± 0.0001 | 0.0006229 ± 0.0000028 | same as Δ removed |
| Rounded causal-importance masks | 0.3138 ± 0.0020 | 0.3138 ± 0.0020 | same as Δ removed |
| Causal-importance masks | 0.3446 ± 0.0022 | 0.3446 ± 0.0022 | same as Δ removed |
| Stochastic masks | 0.2169 ± 0.0015 | 0.2169 ± 0.0015 | 0.2168 ± 0.0015 |
| Adversarial masks, shared across the group | 0.7555 ± 0.0298 | 0.7598 ± 0.0357 | 0.7444 ± 0.0166 |
| Uniform random masks | 6.5685 ± 0.0221 | 6.5804 ± 0.0221 | same as Δ removed |
| All components off | 67.1552 ± 0.0818 | 67.1556 ± 0.0818 | same as Δ removed |

Effect of the delta, differences measured on the same groups. Each difference is taken within a group and then averaged, so the variation of the text between groups, which dominates the standard errors of the table above, cancels. Nats per token, mean ± standard error over 12 groups.

| Mask mode | Δ removed - unmodified model | Δ present - Δ removed | Upstream default - Δ removed |
| --- | --- | --- | --- |
| All components on | +0.0104 ± 0.0003 | -0.0102 ± 0.0003 |  |
| Rounded causal-importance masks | +0.2369 ± 0.0012 | +0.000070 ± 0.000027 |  |
| Causal-importance masks | +0.2820 ± 0.0016 | -0.000082 ± 0.000035 |  |
| Stochastic masks | +0.1354 ± 0.0009 | +0.0001 ± 0.0001 | -0.0004 ± 0.0002 |
| Adversarial masks, shared across the group | +0.7076 ± 0.0303 | +0.0031 ± 0.0458 | -0.0114 ± 0.0304 |
| Uniform random masks | +6.5910 ± 0.0240 | +0.0119 ± 0.0002 |  |
| All components off | +67.1747 ± 0.0870 | +0.000368 ± 0.000025 |  |

## Leakage of each term, per matrix

| Matrix | E_comp (components alone) | E_Δ (delta alone) | Cross term | ‖Δ‖²_F / ‖W‖²_F |
| --- | --- | --- | --- | --- |
| 0 · mlp.c_fc | 3.79 × 10^-7 | 1 | 1.29 × 10^-4 | 1.15 × 10^-7 |
| 1 · mlp.c_fc | 5.64 × 10^-8 | 1 | 3.58 × 10^-5 | 3.94 × 10^-8 |
| 2 · mlp.c_fc | 1.41 × 10^-7 | 1 | 6.30 × 10^-5 | 4.28 × 10^-8 |
| 3 · mlp.c_fc | 7.03 × 10^-7 | 1 | 1.37 × 10^-4 | 9.06 × 10^-8 |
| 0 · mlp.down_proj | 1.37 × 10^-5 | 1 | -7.59 × 10^-5 | 3.45 × 10^-7 |
| 1 · mlp.down_proj | 5.61 × 10^-6 | 1 | 1.29 × 10^-4 | 2.23 × 10^-7 |
| 2 · mlp.down_proj | 1.23 × 10^-6 | 1 | -3.41 × 10^-5 | 6.70 × 10^-8 |
| 3 · mlp.down_proj | 1.54 × 10^-6 | 1 | 1.46 × 10^-4 | 9.36 × 10^-8 |
| 0 · attn.q_proj | 0.00378 | 0.996 | 1.60 × 10^-5 | 0.0114 |
| 1 · attn.q_proj | 0.00655 | 0.994 | -4.99 × 10^-4 | 0.0122 |
| 2 · attn.q_proj | 0.00253 | 0.998 | -3.35 × 10^-4 | 0.00632 |
| 3 · attn.q_proj | 0.00502 | 0.995 | 2.56 × 10^-5 | 0.0116 |
| 0 · attn.k_proj | 0.00451 | 0.995 | -4.56 × 10^-7 | 0.0113 |
| 1 · attn.k_proj | 0.00239 | 0.998 | -2.02 × 10^-4 | 0.0154 |
| 2 · attn.k_proj | 0.00287 | 0.997 | -2.95 × 10^-4 | 0.00779 |
| 3 · attn.k_proj | 0.00432 | 0.996 | -3.73 × 10^-5 | 0.0126 |
| 0 · attn.v_proj | 2.29 × 10^-5 | 1 | -6.30 × 10^-6 | 1.13 × 10^-6 |
| 1 · attn.v_proj | 1.93 × 10^-5 | 1 | 7.52 × 10^-5 | 2.44 × 10^-7 |
| 2 · attn.v_proj | 1.29 × 10^-6 | 1 | 6.96 × 10^-5 | 1.43 × 10^-7 |
| 3 · attn.v_proj | 1.48 × 10^-6 | 1 | -8.30 × 10^-5 | 1.24 × 10^-7 |
| 0 · attn.o_proj | 3.93 × 10^-6 | 1 | -5.32 × 10^-4 | 8.30 × 10^-7 |
| 1 · attn.o_proj | 1.01 × 10^-6 | 1 | 1.50 × 10^-4 | 2.09 × 10^-7 |
| 2 · attn.o_proj | 6.96 × 10^-7 | 1 | 6.72 × 10^-5 | 2.21 × 10^-7 |
| 3 · attn.o_proj | 2.44 × 10^-7 | 1 | 9.52 × 10^-5 | 7.50 × 10^-8 |

## Random rank-1 baseline

| K (random rank-1 terms per matrix) | E_rand: Rand(1…K) alone, mean over matrices (range) | E_Δ: Δ_rand alone, mean over matrices | Rand(1…K) on, Δ_rand removed | Rand(1…K) off, Δ_rand present | Stochastic masks, Δ_rand removed | Stochastic masks, Δ_rand present | Adversarial masks, Δ_rand removed | Adversarial masks, Δ_rand present |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 (1 to 1.01) | 0.00268 | 69.2878 ± 0.0491 | 2.7523 ± 0.0100 | 69.9618 ± 0.0511 | 2.7199 ± 0.0101 | 70.0502 ± 0.0518 | 2.7523 ± 0.0100 |
| 10 | 1.02 (1 to 1.06) | 0.0247 | 41.4379 ± 0.0576 | 3.3367 ± 0.0178 | 64.1255 ± 0.0021 | 2.8675 ± 0.0081 | 70.0739 ± 0.0538 | 3.3197 ± 0.0125 |
| 100 | 1.2 (1.03 to 1.48) | 0.201 | 14.1212 ± 0.0432 | 9.4102 ± 0.0368 | 17.2096 ± 0.0313 | 4.9617 ± 0.0429 | 70.1067 ± 0.0456 | 34.8679 ± 1.1339 |
| alive count of each matrix (217 to 768, sum 14,058) | 1.55 (1.12 to 2.29) | 0.552 | 14.5824 ± 0.0138 | 10.2796 ± 0.0146 | 14.4457 ± 0.0066 | 9.0139 ± 0.0381 | 124.1248 ± 9.6778 | 69.0492 ± 14.5060 |
| full rank of each matrix (512 to 768, sum 16,384) | 1.57 (1.13 to 2.3) | 0.576 | 14.4564 ± 0.0141 | 10.3219 ± 0.0077 | 14.4374 ± 0.0025 | 9.0570 ± 0.0297 | 121.3522 ± 7.0328 | 54.8136 ± 1.9394 |

## 4-layer language model: VPD components against the closed-form sRSPD

The paper's decomposition (run s-55ea3f9b, step 400,000) of the 4-layer model (run t-9d2b8f02), all 4 layers: 24 matrices. X are the inputs of each matrix on held-out validation text: 98,304 token positions fit the closed form and 98,304 separate positions evaluate both methods. The closed form is the sRSPD solution with no retained set (COALA): the leading r left singular vectors U_r of W Xᵀ give the components U_rU_rᵀW. Leakage is E_comp = ‖(components − W) X‖² / ‖W X‖² with the delta removed. A VPD component counts as alive at a threshold when its causal importance exceeds the threshold on at least one evaluation position.

Code commit of the job: `7b198044b7db02f5c5082a534baa4c3dc0d166d5`; processor only, no autocast.

Equal number of rank-1 terms:

| Matrix | Components allotted | Alive (threshold 0) | VPD, alive components alone | Closed form, same number of terms | Closed-form rank reaching the VPD value | Alive (threshold 0.01) | VPD, alive components alone | Closed form, same number of terms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 · mlp.c_fc | 3072 | 2437 (rank 768) | 0.0247 | 0 | 473 | 1371 (rank 768) | 0.138 | 1.95 × 10^-27 |
| 1 · mlp.c_fc | 3072 | 1723 (rank 768) | 0.035 | 0 | 74 | 244 | 0.13 | 0.0149 |
| 2 · mlp.c_fc | 3072 | 1876 (rank 768) | 0.0617 | 0 | 260 | 293 | 0.255 | 0.0529 |
| 3 · mlp.c_fc | 3072 | 2213 (rank 768) | 0.0261 | 1.55 × 10^-15 | 486 | 1031 (rank 768) | 0.109 | 3.36 × 10^-28 |
| 0 · mlp.down_proj | 3584 | 2368 (rank 768) | 0.0356 | 5.55 × 10^-16 | 499 | 1133 (rank 768) | 0.122 | 9.81 × 10^-30 |
| 1 · mlp.down_proj | 3584 | 1819 (rank 768) | 0.034 | 0 | 235 | 207 | 0.104 | 0.0388 |
| 2 · mlp.down_proj | 3584 | 2064 (rank 768) | 0.135 | 2.22 × 10^-16 | 330 | 360 | 0.501 | 0.117 |
| 3 · mlp.down_proj | 3584 | 2685 (rank 768) | 0.0133 | 2.33 × 10^-15 | 617 | 1851 (rank 768) | 0.0433 | 9.98 × 10^-30 |
| 0 · attn.q_proj | 512 | 335 | 0.133 | 0.0124 | 63 | 90 | 0.441 | 0.101 |
| 1 · attn.q_proj | 512 | 279 | 0.202 | 0.0173 | 19 | 13 | 0.564 | 0.226 |
| 2 · attn.q_proj | 512 | 363 | 0.105 | 0.00854 | 98 | 92 | 0.339 | 0.111 |
| 3 · attn.q_proj | 512 | 340 | 0.148 | 0.018 | 73 | 36 | 0.483 | 0.217 |
| 0 · attn.k_proj | 512 | 343 | 0.132 | 0.0135 | 82 | 127 | 0.395 | 0.0883 |
| 1 · attn.k_proj | 512 | 307 | 0.0751 | 0.00619 | 23 | 49 | 0.226 | 0.0552 |
| 2 · attn.k_proj | 512 | 403 | 0.075 | 0.00614 | 132 | 169 | 0.22 | 0.0543 |
| 3 · attn.k_proj | 512 | 327 | 0.122 | 0.0171 | 70 | 60 | 0.359 | 0.133 |
| 0 · attn.v_proj | 1024 | 759 | 0.103 | 2.92 × 10^-7 | 265 | 494 | 0.252 | 0.0126 |
| 1 · attn.v_proj | 1024 | 719 | 0.145 | 2.36 × 10^-5 | 161 | 228 | 0.513 | 0.084 |
| 2 · attn.v_proj | 1024 | 816 (rank 768) | 0.073 | 0 | 346 | 508 | 0.225 | 0.0143 |
| 3 · attn.v_proj | 1024 | 740 | 0.145 | 1.69 × 10^-5 | 288 | 250 | 0.507 | 0.184 |
| 0 · attn.o_proj | 1024 | 764 | 0.0347 | 3.12 × 10^-9 | 198 | 437 | 0.108 | 0.00287 |
| 1 · attn.o_proj | 1024 | 718 | 0.0987 | 1.26 × 10^-5 | 143 | 98 | 0.491 | 0.157 |
| 2 · attn.o_proj | 1024 | 873 (rank 768) | 0.0239 | 2.55 × 10^-15 | 370 | 526 | 0.112 | 0.00351 |
| 3 · attn.o_proj | 1024 | 742 | 0.0332 | 2.83 × 10^-6 | 269 | 246 | 0.133 | 0.0392 |

Every component on:

| Matrix | Shape (out × in) | VPD E_comp, every component on | E_Δ | ‖Δ‖²_F / ‖W‖²_F | Rank of the VPD component sum | Closed-form rank reaching the same E_comp |
| --- | --- | --- | --- | --- | --- | --- |
| 0 · mlp.c_fc | 3072 × 768 | 3.74 × 10^-7 | 1 | 1.15 × 10^-7 | 768 of 768 | 768 |
| 1 · mlp.c_fc | 3072 × 768 | 5.55 × 10^-8 | 1 | 3.94 × 10^-8 | 768 of 768 | 768 |
| 2 · mlp.c_fc | 3072 × 768 | 1.40 × 10^-7 | 1 | 4.28 × 10^-8 | 768 of 768 | 768 |
| 3 · mlp.c_fc | 3072 × 768 | 6.94 × 10^-7 | 1 | 9.06 × 10^-8 | 768 of 768 | 768 |
| 0 · mlp.down_proj | 768 × 3072 | 1.36 × 10^-5 | 1 | 3.45 × 10^-7 | 768 of 768 | 767 |
| 1 · mlp.down_proj | 768 × 3072 | 5.62 × 10^-6 | 1 | 2.23 × 10^-7 | 768 of 768 | 767 |
| 2 · mlp.down_proj | 768 × 3072 | 1.21 × 10^-6 | 1 | 6.70 × 10^-8 | 768 of 768 | 768 |
| 3 · mlp.down_proj | 768 × 3072 | 1.55 × 10^-6 | 1 | 9.36 × 10^-8 | 768 of 768 | 768 |
| 0 · attn.q_proj | 768 × 768 | 0.00377 | 0.996 | 0.0114 | 512 of 768 | 451 |
| 1 · attn.q_proj | 768 × 768 | 0.00653 | 0.994 | 0.0122 | 512 of 768 | 385 |
| 2 · attn.q_proj | 768 × 768 | 0.00253 | 0.998 | 0.00632 | 512 of 768 | 469 |
| 3 · attn.q_proj | 768 × 768 | 0.00502 | 0.995 | 0.0116 | 512 of 768 | 467 |
| 0 · attn.k_proj | 768 × 768 | 0.00451 | 0.995 | 0.0113 | 512 of 768 | 448 |
| 1 · attn.k_proj | 768 × 768 | 0.00239 | 0.998 | 0.0154 | 512 of 768 | 404 |
| 2 · attn.k_proj | 768 × 768 | 0.00287 | 0.997 | 0.00779 | 512 of 768 | 467 |
| 3 · attn.k_proj | 768 × 768 | 0.00432 | 0.996 | 0.0126 | 512 of 768 | 468 |
| 0 · attn.v_proj | 768 × 768 | 2.27 × 10^-5 | 1 | 1.13 × 10^-6 | 768 of 768 | 733 |
| 1 · attn.v_proj | 768 × 768 | 1.91 × 10^-5 | 1 | 2.44 × 10^-7 | 768 of 768 | 723 |
| 2 · attn.v_proj | 768 × 768 | 1.28 × 10^-6 | 1 | 1.43 × 10^-7 | 768 of 768 | 756 |
| 3 · attn.v_proj | 768 × 768 | 1.46 × 10^-6 | 1 | 1.24 × 10^-7 | 768 of 768 | 755 |
| 0 · attn.o_proj | 768 × 768 | 3.93 × 10^-6 | 1 | 8.30 × 10^-7 | 768 of 768 | 726 |
| 1 · attn.o_proj | 768 × 768 | 1.00 × 10^-6 | 1 | 2.09 × 10^-7 | 768 of 768 | 747 |
| 2 · attn.o_proj | 768 × 768 | 6.87 × 10^-7 | 1 | 2.21 × 10^-7 | 768 of 768 | 753 |
| 3 · attn.o_proj | 768 × 768 | 2.43 × 10^-7 | 1 | 7.50 × 10^-8 | 768 of 768 | 756 |

VPD under its causal-importance masks:

| Matrix | Components per position | VPD E_comp, causal-importance masks | VPD E_comp, rounded masks | Closed form at that many terms (rounded up to 1) | Closed-form rank reaching the masked VPD value |
| --- | --- | --- | --- | --- | --- |
| 0 · mlp.c_fc | 18.11 | 0.727 | 0.716 | 0.219 | 1 |
| 1 · mlp.c_fc | 4.18 | 0.639 | 0.623 | 0.0918 | 1 |
| 2 · mlp.c_fc | 6.89 | 0.544 | 0.509 | 0.36 | 1 |
| 3 · mlp.c_fc | 26.58 | 0.532 | 0.504 | 0.303 | 5 |
| 0 · mlp.down_proj | 19.59 | 0.444 | 0.43 | 0.452 | 23 |
| 1 · mlp.down_proj | 3.13 | 0.137 | 0.134 | 0.127 | 2 |
| 2 · mlp.down_proj | 7.44 | 0.808 | 0.806 | 0.664 | 1 |
| 3 · mlp.down_proj | 43.48 | 1.21 | 1.16 | 0.258 | 1 |
| 0 · attn.q_proj | 0.95 | 0.753 | 0.73 | 0.511 | 1 |
| 1 · attn.q_proj | 1.00 | 0.591 | 0.601 | 0.375 | 1 |
| 2 · attn.q_proj | 4.63 | 0.681 | 0.664 | 0.452 | 1 |
| 3 · attn.q_proj | 1.80 | 0.7 | 0.685 | 0.459 | 1 |
| 0 · attn.k_proj | 1.32 | 0.653 | 0.644 | 0.479 | 1 |
| 1 · attn.k_proj | 1.25 | 0.28 | 0.275 | 0.154 | 1 |
| 2 · attn.k_proj | 4.60 | 0.644 | 0.609 | 0.354 | 1 |
| 3 · attn.k_proj | 1.85 | 0.627 | 0.594 | 0.362 | 1 |
| 0 · attn.v_proj | 1.93 | 0.833 | 0.824 | 0.833 | 2 |
| 1 · attn.v_proj | 3.91 | 0.911 | 0.915 | 0.833 | 2 |
| 2 · attn.v_proj | 9.98 | 0.868 | 0.86 | 0.826 | 7 |
| 3 · attn.v_proj | 6.66 | 0.909 | 0.902 | 0.897 | 6 |
| 0 · attn.o_proj | 2.44 | 0.395 | 0.374 | 0.313 | 1 |
| 1 · attn.o_proj | 5.47 | 0.717 | 0.712 | 0.617 | 3 |
| 2 · attn.o_proj | 16.00 | 0.51 | 0.507 | 0.422 | 3 |
| 3 · attn.o_proj | 11.59 | 0.341 | 0.335 | 0.226 | 2 |

Alive components by threshold:

| Matrix | Components allotted | Peak causal importance above 0 | Peak causal importance above 0.01 | Peak causal importance above 0.1 | Peak causal importance above 0.5 |
| --- | --- | --- | --- | --- | --- |
| 0 · mlp.c_fc | 3072 | 2437 | 1371 | 1357 | 1351 |
| 1 · mlp.c_fc | 3072 | 1723 | 244 | 241 | 237 |
| 2 · mlp.c_fc | 3072 | 1876 | 293 | 291 | 286 |
| 3 · mlp.c_fc | 3072 | 2213 | 1031 | 1031 | 1030 |
| 0 · mlp.down_proj | 3584 | 2368 | 1133 | 1130 | 1130 |
| 1 · mlp.down_proj | 3584 | 1819 | 207 | 205 | 204 |
| 2 · mlp.down_proj | 3584 | 2064 | 360 | 357 | 350 |
| 3 · mlp.down_proj | 3584 | 2685 | 1851 | 1850 | 1847 |
| 0 · attn.q_proj | 512 | 335 | 90 | 86 | 78 |
| 1 · attn.q_proj | 512 | 279 | 13 | 12 | 11 |
| 2 · attn.q_proj | 512 | 363 | 92 | 92 | 92 |
| 3 · attn.q_proj | 512 | 340 | 36 | 36 | 36 |
| 0 · attn.k_proj | 512 | 343 | 127 | 123 | 113 |
| 1 · attn.k_proj | 512 | 307 | 49 | 48 | 48 |
| 2 · attn.k_proj | 512 | 403 | 169 | 167 | 164 |
| 3 · attn.k_proj | 512 | 327 | 60 | 60 | 59 |
| 0 · attn.v_proj | 1024 | 759 | 494 | 476 | 454 |
| 1 · attn.v_proj | 1024 | 719 | 228 | 222 | 219 |
| 2 · attn.v_proj | 1024 | 816 | 508 | 508 | 502 |
| 3 · attn.v_proj | 1024 | 740 | 250 | 249 | 247 |
| 0 · attn.o_proj | 1024 | 764 | 437 | 424 | 405 |
| 1 · attn.o_proj | 1024 | 718 | 98 | 96 | 96 |
| 2 · attn.o_proj | 1024 | 873 | 526 | 524 | 523 |
| 3 · attn.o_proj | 1024 | 742 | 246 | 246 | 246 |

Cross-entropy with the matrices of all 4 layers replaced (delta removed):

| Layer matrices replaced by | Cross-entropy (nats per token) | Increase over the unmodified model | KL to the unmodified model | Closed-form ranks used |
| --- | --- | --- | --- | --- |
| unmodified model | 2.6595 |  |  |  |
| VPD, every component on | 2.6697 | +0.0103 | 0.0108 |  |
| closed form at the rank that reaches the leakage of the row above | 2.6678 | +0.0083 | 0.0083 | 385 to 768 (sum 15,650) |
| VPD, alive components alone (threshold 0) | 3.4734 | +0.8139 | 0.807 |  |
| closed form at the same number of terms (threshold 0) | 2.6896 | +0.0301 | 0.0298 | 279 to 768 (sum 14,819) |
| VPD, alive components alone (threshold 0.01) | 3.9860 | +1.3265 | 1.32 |  |
| closed form at the same number of terms (threshold 0.01) | 3.7258 | +1.0664 | 1.06 | 13 to 768 (sum 7,599) |
| VPD under its causal-importance masks | 2.9342 | +0.2747 | 0.337 |  |
| closed form at the rank that reaches the leakage of the row above | 14.6003 | +11.9409 | 11.9 | 1 to 23 (sum 69) |


## Limits

- The delta grid is one evaluation of one checkpoint; the adversary is the run's evaluation adversary (20 sign-gradient steps), not a stronger attack, so the adversarial rows are lower bounds on the worst case.
- The random baseline uses one draw of the Gaussian matrices and fewer groups than the trained decomposition.
- The comparison with the closed form uses one validation shard (separate token positions for fitting and for evaluation), processors, and no bf16 autocast; the closed form is fitted per matrix on the inputs of the unmodified model, whereas VPD is trained on the model's output.
- The two parts were measured on different token positions and with different arithmetic (bf16 autocast for the delta grid, float32 for the comparison), so the unmodified model's cross-entropy differs between them: 2.7267 and 2.6595.
- Validation data are read in file order from one shard of the tokenised validation split, not through the run's shuffled stream.
