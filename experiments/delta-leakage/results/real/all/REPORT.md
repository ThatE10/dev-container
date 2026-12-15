# Full 4-layer model: delta matrix and closed-form sRSPD

Status: interim: comparison with the closed form finished; delta grid running

The pretrained parameter components of the paper's 4-layer language model (decomposition run s-55ea3f9b, `model_400000.pth`; 24 decomposed matrices) are evaluated on held-out validation text. Two questions: what the delta Δ = W − Σ A_cB_c contributes when it is removed or held at causal importance 1, and how the VPD components compare with the closed-form sRSPD on each matrix. The page `report.html` beside this file shows the same numbers with charts.

## Findings

1. 4-layer model, all 4 layers, every component on and the delta removed. VPD's components reproduce the outputs of the 24 matrices with E_comp between 5.55 × 10^-8 and 0.00653; the delta alone has E_Δ between 0.994 and 1, so, as in the toy, the output is carried by the components and not by ΔX. The closed form reaches VPD's E_comp at a rank below the rank of VPD's component sum in 18 of 24 matrices. Cross-entropy: unmodified model 2.6595, VPD components 2.6697, closed form at the matching ranks 2.6678.
2. 4-layer model, equal number of rank-1 terms (components whose causal importance exceeds 0 on some evaluation position: 26,013 in total over the 24 matrices). The closed form has the lower leakage in 24 of 24 matrices; with the matrices replaced, the cross-entropy is 3.4734 for the alive VPD components alone and 2.6896 for the closed form at the same counts (unmodified model 2.6595).
3. 4-layer model, equal number of rank-1 terms (components whose causal importance exceeds 0.01 on some evaluation position: 9,913 in total over the 24 matrices). The closed form has the lower leakage in 24 of 24 matrices; with the matrices replaced, the cross-entropy is 3.9860 for the alive VPD components alone and 3.7258 for the closed form at the same counts (unmodified model 2.6595).
4. 4-layer model, VPD under its own causal-importance masks. Each position uses 1.0 to 43.5 components per matrix, and the masked components miss the matrix output by E_comp between 0.137 and 1.21; a fixed closed-form subspace of rank 1 to 23 reaches the same local leakage. The model's loss orders the two the other way: cross-entropy 2.9342 under VPD's masks against 14.6003 for the closed form at those ranks. Local leakage and the loss of the whole model therefore rank the two methods differently: VPD is trained on the model's output, the closed form on each matrix's output.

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

- The grid of mask modes with the delta removed or held at causal importance 1 has not been run on this model; only the comparison of the VPD components with the closed form is reported, with the delta removed.
- The comparison with the closed form uses one validation shard (separate token positions for fitting and for evaluation), processors, and no bf16 autocast; the closed form is fitted per matrix on the inputs of the unmodified model, whereas VPD is trained on the model's output.
- Validation data are read in file order from one shard of the tokenised validation split, not through the run's shuffled stream.
- The delta grid (mask modes with the delta removed, at the upstream default, and held at causal importance 1; random baseline) is being measured and will be added to this page.
