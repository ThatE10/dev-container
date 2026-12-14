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
