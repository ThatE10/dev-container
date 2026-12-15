# Toy model with noise: VPD and closed-form sRSPD

Status: final

A 500 × 500 matrix of exact rank 300 is perturbed by noise in the matrix, or in the matrix and the inputs, at 1%, 10% and 30%. VPD (500 components allotted) is trained at nine sparsity coefficients in each condition and compared with the closed-form sRSPD: which settings return rank 300, how well the true terms are recovered, and where the noise ends up. The page `noise_report.html` beside this file shows the same numbers with charts.

## Findings

1. Sparsity sweep of VPD under noise (500 components allotted, seed 0, 10,000 steps, 54 trainings in 6 noise conditions). A coefficient that returns exactly 300 alive components exists in 6 of 6 noise conditions. Tested coefficients that return exactly 300: clean: 1e-05 to 0.0003; matrix noise 1%: 1e-05 to 0.0003; matrix noise 10%: 1e-05 to 0.0003; matrix noise 30%: 1e-05 to 0.0003; matrix and input noise 1%: 1e-05 to 0.0003; matrix and input noise 10%: 1e-05 to 0.001; matrix and input noise 30%: 1e-05 to 0.0003. At the smallest coefficient the noise conditions keep 382 to 390 components alive; every component dies at 0.003 and 0.01 in at least one condition.
2. Recovery of the true terms under noise. Highest mean matched cosine between the alive components and the 300 true rank-1 terms, with the coefficient that attains it: matrix noise 1%: 0.989 at 1e-05; matrix noise 10%: 0.982 at 1e-05; matrix noise 30%: 0.944 at 1e-05; matrix and input noise 1%: 0.990 at 1e-05; matrix and input noise 10%: 0.996 at 1e-05; matrix and input noise 30%: 0.972 at 3e-05.
3. Closed-form sRSPD without a retained set (COALA on W over the inputs; one SVD, no training). Width of the range of the rank penalty λ for which r* = #{σ² > λ} equals 300, in decades: clean: 26.5; matrix noise 1%: 17.6; matrix noise 10%: 15.6; matrix noise 30%: 14.7; matrix and input noise 1%: 7.0; matrix and input noise 10%: 3.0; matrix and input noise 30%: 1.1. Matrix noise alone leaves the rank of W Xᵀ at 300, because the inputs span only 300 directions; input noise makes W Xᵀ full rank, and the range then narrows with the noise level.
4. Widths of the two ranges compared. Across the noise conditions VPD returns exactly 300 over 1.5 to 2.0 decades of its sparsity coefficient (without noise: 1.5), a lower bound at the half-decade resolution of the grid; the closed form's range of λ shrinks from 17.6 to 1.1 decades (without noise: 26.5). In the narrowest condition for the closed form (matrix and input noise 30%) the widths are 1.5 decades for VPD and 1.1 for the closed form. The two penalties are different quantities, so the comparison concerns only how much tuning each method needs to return the true rank.
5. Where the noise goes at sparsity coefficient 1e-05. Share of the perturbation σE held by the delta: matrix noise 1%: 0.27; matrix noise 10%: 0.36; matrix noise 30%: 0.36; matrix and input noise 1%: 0.27; matrix and input noise 10%: 0.29; matrix and input noise 30%: 0.16. A share of 1 would mean that the delta absorbs the whole perturbation; a share of 0 that the components reproduce it. The components carry more than half of the matrix noise in every condition; the table of that section gives the resulting error against the clean matrix.
6. Processor against graphics card. The six conditions at coefficient 1e-05 were trained twice with the same seed, once on processors and once on the card; the alive count agrees in 5 of 6 conditions (matrix noise 1%: 300 and 300, matched cosine 0.9889 and 0.9889; matrix noise 10%: 300 and 300, matched cosine 0.9818 and 0.9819; matrix noise 30%: 300 and 300, matched cosine 0.9441 and 0.9441; matrix and input noise 1%: 301 and 300, matched cosine 0.9896 and 0.9897; matrix and input noise 10%: 300 and 300, matched cosine 0.9963 and 0.9963; matrix and input noise 30%: 300 and 300, matched cosine 0.9719 and 0.9719).

## Sparsity sweep of VPD under noise

Alive components by sparsity coefficient:

| Sparsity coefficient | Clean | Matrix noise 1% | Matrix noise 10% | Matrix noise 30% | Matrix and input noise 1% | Matrix and input noise 10% | Matrix and input noise 30% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 385 | 386 | 387 | 390 | 382 | 387 | 386 |
| 3 × 10^-6 | 306 | 301 | 305 | 308 | 306 | 303 | 313 |
| 1 × 10^-5 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| 3 × 10^-5 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| 1 × 10^-4 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| 3 × 10^-4 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| 1 × 10^-3 | 301 | 301 | 302 | 301 | 297 | 300 | 301 |
| 3 × 10^-3 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| 1 × 10^-2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Mean matched cosine to the 300 true terms:

| Sparsity coefficient | Clean | Matrix noise 1% | Matrix noise 10% | Matrix noise 30% | Matrix and input noise 1% | Matrix and input noise 10% | Matrix and input noise 30% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 0.6543 | 0.6800 | 0.6459 | 0.5829 | 0.6396 | 0.7582 | 0.8923 |
| 3 × 10^-6 | 0.9816 | 0.9797 | 0.9743 | 0.9393 | 0.9860 | 0.9919 | 0.9699 |
| 1 × 10^-5 | 0.9890 | 0.9889 | 0.9819 | 0.9441 | 0.9897 | 0.9963 | 0.9719 |
| 3 × 10^-5 | 0.9871 | 0.9871 | 0.9792 | 0.9391 | 0.9877 | 0.9958 | 0.9722 |
| 1 × 10^-4 | 0.9855 | 0.9856 | 0.9774 | 0.9355 | 0.9860 | 0.9945 | 0.9720 |
| 3 × 10^-4 | 0.9854 | 0.9853 | 0.9773 | 0.9363 | 0.9857 | 0.9922 | 0.9713 |
| 1 × 10^-3 | 0.9765 | 0.9799 | 0.9665 | 0.9279 | 0.9702 | 0.9791 | 0.9673 |
| 3 × 10^-3 | – | – | – | 0.0056 | – | – | – |
| 1 × 10^-2 | – | – | – | – | – | – | – |

E<sub>comp</sub>: what the components alone miss of the noisy matrix's output:

| Sparsity coefficient | Clean | Matrix noise 1% | Matrix noise 10% | Matrix noise 30% | Matrix and input noise 1% | Matrix and input noise 10% | Matrix and input noise 30% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 2.21 × 10^-5 | 2.62 × 10^-5 | 2.42 × 10^-5 | 2.62 × 10^-5 | 2.65 × 10^-5 | 5.65 × 10^-5 | 6.45 × 10^-4 |
| 3 × 10^-6 | 8.66 × 10^-6 | 5.02 × 10^-6 | 5.78 × 10^-6 | 8.60 × 10^-6 | 6.62 × 10^-6 | 2.77 × 10^-5 | 5.07 × 10^-4 |
| 1 × 10^-5 | 7.35 × 10^-4 | 7.14 × 10^-4 | 7.05 × 10^-4 | 6.27 × 10^-4 | 6.83 × 10^-4 | 5.55 × 10^-4 | 5.57 × 10^-4 |
| 3 × 10^-5 | 0.00445 | 0.00444 | 0.00441 | 0.00418 | 0.00443 | 0.00416 | 0.00323 |
| 1 × 10^-4 | 0.0131 | 0.0131 | 0.0131 | 0.0127 | 0.0131 | 0.0126 | 0.00984 |
| 3 × 10^-4 | 0.0196 | 0.0195 | 0.0195 | 0.0197 | 0.0194 | 0.0188 | 0.0151 |
| 1 × 10^-3 | 7.77 × 10^-4 | 7.67 × 10^-4 | 8.82 × 10^-4 | 0.00163 | 7.64 × 10^-4 | 8.14 × 10^-4 | 0.00159 |
| 3 × 10^-3 | 0.114 | 0.114 | 0.114 | 0.113 | 0.115 | 0.115 | 0.116 |
| 1 × 10^-2 | 0.117 | 0.117 | 0.117 | 0.117 | 0.118 | 0.118 | 0.119 |

Share of the noise held by the delta:

| Sparsity coefficient | Matrix noise 1% | Matrix noise 10% | Matrix noise 30% | Matrix and input noise 1% | Matrix and input noise 10% | Matrix and input noise 30% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 0.320 | 0.364 | 0.367 | 0.325 | 0.292 | 0.156 |
| 3 × 10^-6 | 0.331 | 0.373 | 0.375 | 0.306 | 0.296 | 0.163 |
| 1 × 10^-5 | 0.287 | 0.360 | 0.362 | 0.295 | 0.287 | 0.160 |
| 3 × 10^-5 | 0.270 | 0.339 | 0.338 | 0.268 | 0.263 | 0.236 |
| 1 × 10^-4 | 0.260 | 0.307 | 0.309 | 0.274 | 0.237 | 0.224 |
| 3 × 10^-4 | 0.242 | 0.287 | 0.288 | 0.308 | 0.232 | 0.215 |
| 1 × 10^-3 | 0.439 | 0.372 | 0.355 | 0.400 | 0.341 | 0.296 |
| 3 × 10^-3 | 0.615 | 0.519 | 0.512 | 0.617 | 0.509 | 0.472 |
| 1 × 10^-2 | 0.621 | 0.513 | 0.508 | 0.599 | 0.505 | 0.474 |

Component sum against the clean matrix (output error on clean inputs):

| Sparsity coefficient | Matrix noise 1% | Matrix noise 10% | Matrix noise 30% | Matrix and input noise 1% | Matrix and input noise 10% | Matrix and input noise 30% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 × 10^-6 | 8.73 × 10^-5 | 0.00603 | 0.0541 | 8.55 × 10^-5 | 0.00605 | 0.0542 |
| 3 × 10^-6 | 6.52 × 10^-5 | 0.00601 | 0.0541 | 6.55 × 10^-5 | 0.00601 | 0.0538 |
| 1 × 10^-5 | 7.76 × 10^-4 | 0.00697 | 0.0569 | 7.38 × 10^-4 | 0.00676 | 0.0548 |
| 3 × 10^-5 | 0.00451 | 0.0112 | 0.065 | 0.0045 | 0.0109 | 0.0613 |
| 1 × 10^-4 | 0.0132 | 0.0205 | 0.0789 | 0.0132 | 0.02 | 0.0729 |
| 3 × 10^-4 | 0.0196 | 0.0273 | 0.0892 | 0.0195 | 0.0265 | 0.081 |
| 1 × 10^-3 | 8.28 × 10^-4 | 0.00715 | 0.0596 | 8.32 × 10^-4 | 0.00691 | 0.0548 |
| 3 × 10^-3 | 0.114 | 0.116 | 0.139 | 0.114 | 0.117 | 0.141 |
| 1 × 10^-2 | 0.117 | 0.12 | 0.143 | 0.118 | 0.121 | 0.144 |

## Range of the penalty that returns rank 300

| Condition | VPD: coefficients returning exactly 300 | VPD: width of that range (decades) | VPD: coefficients tested | VPD: highest matched cosine (at coefficient) | Closed form: range of λ returning 300 (decades) | Closed form: singular values above the rounding floor |
| --- | --- | --- | --- | --- | --- | --- |
| Clean | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9890 (1e-05) | 26.5 | 300, 300, 300 |
| Matrix noise 1% | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9889 (1e-05) | 17.6 | 300, 300, 300 |
| Matrix noise 10% | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9819 (1e-05) | 15.6 | 300, 300, 300 |
| Matrix noise 30% | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9441 (1e-05) | 14.7 | 300, 300, 300 |
| Matrix and input noise 1% | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9897 (1e-05) | 7.0 | 416, 417, 413 |
| Matrix and input noise 10% | 1e-05 to 0.001 (5 of 9) | 2.0 | 9 | 0.9963 (1e-05) | 3.0 | 498, 499, 499 |
| Matrix and input noise 30% | 1e-05 to 0.0003 (4 of 9) | 1.5 | 9 | 0.9722 (3e-05) | 1.1 | 499, 500, 500 |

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

## Where the noise goes at one coefficient (1e-05, seed 0)

| Condition | Alive components | Matched cosine (mean) | E_comp | E_Δ | ‖Δ‖²_F / ‖W‖²_F | Share of the noise held by Δ | Component sum against clean W (output error) | Noisy W against clean W (output error) | Stochastic masks: Δ present ÷ Δ removed | Adversarial masks: Δ present ÷ Δ removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 300 | 0.9890 | 7.28 × 10^-4 | 1.04 | 0.0254 |  |  |  | 1.26 | 1.65 |
| matrix noise 1% | 300 | 0.9889 | 7.27 × 10^-4 | 1.04 | 0.0257 | 0.275 | 7.89 × 10^-4 | 6.00 × 10^-5 | 1.25 | 1.65 |
| matrix noise 10% | 300 | 0.9818 | 6.93 × 10^-4 | 1.04 | 0.0388 | 0.358 | 0.00697 | 0.006 | 1.25 | 1.64 |
| matrix noise 30% | 300 | 0.9441 | 6.41 × 10^-4 | 1.04 | 0.0989 | 0.362 | 0.0569 | 0.054 | 1.25 | 1.61 |
| matrix and input noise 1% | 301 | 0.9896 | 6.77 × 10^-4 | 1.04 | 0.0234 | 0.271 | 7.30 × 10^-4 | 6.00 × 10^-5 | 1.23 | 1.60 |
| matrix and input noise 10% | 300 | 0.9963 | 5.72 × 10^-4 | 1.04 | 0.00356 | 0.287 | 0.00678 | 0.006 | 1.13 | 1.29 |
| matrix and input noise 30% | 300 | 0.9719 | 5.56 × 10^-4 | 1.01 | 0.00725 | 0.159 | 0.0547 | 0.054 | 0.98 | 1.01 |


## Limits

- One seed per training; no variation between seeds is measured for the sweep under noise.
- VPD's sparsity coefficient is tested on a grid of half-decade steps, so the width of its range is a lower bound at that resolution.
- The sparsity coefficient and the closed form's rank penalty are different quantities; only the widths of the ranges that return 300 are compared.
- The sweep runs were trained on a graphics card and evaluated on processors; the six runs at coefficient 1e-05 in the last section were trained on processors.
- The toy measures squared error on one linear map; nothing on this page is evidence about the 4-layer language model.
