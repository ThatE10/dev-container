# Provenance of the files in this directory

Verbatim, unmodified copies from `https://github.com/goodfire-ai/param-decomp`,
tag `vpd-paper`, commit `74146b555f3eb3cd2bc639c3789fd3b7a099094a`
(MIT licence, `LICENSE` in this directory). They are kept for reference and for
comparison against the adapted code in `../delta_leakage/masked_eval.py`; nothing
imports them.

| File here | Path upstream | What it measures |
| --- | --- | --- |
| `ce_and_kl_losses.py` | `param_decomp/metrics/ce_and_kl_losses.py` | Cross-entropy and KL on held-out data under causal-importance, stochastic, unmasked, random, rounded and zero masks (`CEandKLLosses`) |
| `component_utils.py` | `param_decomp/utils/component_utils.py` | Sampling of the stochastic masks, including the delta mask drawn from U(0,1) |
| `pgd_utils.py` | `param_decomp/metrics/pgd_utils.py` | Adversarial optimisation of the mask sources (projected sign-gradient ascent) |
| `pgd_masked_recon_loss.py` | `param_decomp/metrics/pgd_masked_recon_loss.py` | The adversarial reconstruction-loss metric (`PGDReconLoss`) |

Upstream reports only the KL reconstruction loss under the adversary; it has no
adversarial cross-entropy. The adapted code adds that reading.

## Closed-form sRSPD

Nothing is copied from it, but `delta_leakage/srspd_closed_form.py` calls the public
repository `https://github.com/ThatE10/rspd` at commit
`d0eea07bd7d35748bcfb7f2a56aab8458f70eb6f` (installed without its dependencies;
`rspd.core` needs only torch): `rspd.core.fit_coala` for the closed form without a
retained set, `rspd.core.solve._truncation_rank` for the rank rule
`r* = #{sigma_j^2 > lambda}`, and `rspd.core.erased_component` with an all-zero
retained set as a consistency check. `delta_leakage/layer_compare.py` computes the
same decomposition from Gram matrices (eigenvectors of `W G W^T`) and does not import
`rspd`.
