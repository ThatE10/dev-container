# delta-leakage — what the delta matrix of a parameter decomposition carries

**Staged here temporarily.** This directory is experiment code, not launcher code. It sits on
a branch of the launcher repository only until the experiment's final repository is decided;
nothing in the launcher imports it and the launcher's tests do not collect it.

## Question

VPD (Goodfire's parameter decomposition, `goodfire-ai/param-decomp`) writes every decomposed
weight matrix as

    W = Σ_c A_c B_c + Δ

and trains causal importances for the rank-1 components `A_c B_c` only. The delta `Δ` has no
causal importance: under stochastic masking its mask is drawn from U(0,1) (as a component with
causal importance 0 would be), under the adversary it is one more adversarial source, and every
fixed-mask evaluation leaves it out. Sparse Feature Circuits (Marks, Rager et al.) reports that
the analogous error term of a sparse dictionary must be kept for the model to perform its
task. This experiment measures what happens when the delta is removed, and when it is treated
as always present (a causal importance of 1).

## What is measured

1. **The grid** (`delta_leakage/masked_eval.py`): mask mode × delta policy.
   Mask modes: all components on, causal-importance masks, rounded masks, uniform random masks,
   all components off, stochastic masks, adversarial masks. Delta policy: `zero` (removed),
   `one` (always present), `default` (upstream: U(0,1) when stochastic, adversary-controlled
   under the adversary). Scores: cross-entropy and KL to the target for a language model;
   squared error relative to `‖Wx‖²` for the toy.
   - "the unmasked model without the delta" is *all components on / delta removed*;
   - "the full procedure with the delta at causal importance 1" is the *stochastic* and
     *adversarial* rows under *delta present*;
   - *all components off / delta present* is the delta alone.
2. **Leakage of each term** (`delta_leakage/leakage.py`), per decomposed matrix, with `X` the
   held-out inputs of that matrix:
   `E_comp = ‖Σ_c A_c B_c X − WX‖²_F / ‖WX‖²_F` and `E_Δ = ‖ΔX − WX‖²_F / ‖WX‖²_F`, each
   computed from its definition. `E_Δ < E_comp` would mean the delta reproduces `WX` better
   than the components do. The two do not sum to 1 unless `Σ_c A_c B_c X` and `ΔX` are
   orthogonal; the cross term `2⟨Σ_c A_c B_c X, ΔX⟩ / ‖WX‖²` is reported so that
   `E_comp + E_Δ + cross = 1` can be checked.
3. **Random baseline** (`delta_leakage/random_baseline.py`): the components are replaced by
   `Rand(1…K)`, the top `K` rank-1 terms of the SVD of a Gaussian matrix rescaled to `‖W‖_F`,
   so that `Δ_rand = W − Rand(1…K)`. The same leakage terms and a reduced grid are measured
   with causal importance 0 (random components have no trained importance function), for a
   sweep of `K`.

## Where the measurement code comes from

`upstream/` holds unmodified copies of the four upstream files that measure the
stochastic-masked and adversarial-masked losses on held-out data (tag `vpd-paper`, commit
`74146b5`, MIT; see `upstream/PROVENANCE.md`). `delta_leakage/masked_eval.py` adapts them; its
docstring lists every difference. Two matter for reading the results:

- upstream has **no adversarial cross-entropy** — its adversarial metric returns only the KL
  reconstruction loss it optimises. Here the adversary's objective is unchanged and the
  cross-entropy is read from the output at the adversary's final masks;
- shared adversarial masks can span several microbatches (gradients summed before each sign
  step), which is the same update as upstream's single-batch step.

The tests check exact agreement with the upstream functions wherever upstream defines the
quantity (same random generator state, same masks, same adversarial objective).

## Layout

| Path | Content |
| --- | --- |
| `upstream/` | verbatim upstream copies, licence, provenance |
| `delta_leakage/masked_eval.py` | the grid: masks, delta policy, adversary, scores |
| `delta_leakage/leakage.py` | `E_comp`, `E_Δ`, cross term |
| `delta_leakage/random_baseline.py` | `Rand(1…K)` from a Gaussian SVD |
| `delta_leakage/runner.py` | adds groups until the standard errors are within tolerance |
| `delta_leakage/toy.py` | the 500 × 500 rank-300 toy: training and all measurements |
| `delta_leakage/real_eval.py` | the same measurements on the paper's 4-layer decomposition |
| `delta_leakage/srspd_closed_form.py` | closed-form sRSPD without a retained set (COALA) on the toy, same metrics |
| `delta_leakage/layer_compare.py` | VPD components against the closed form, per matrix, on the 4-layer model |
| `scripts/layer_compare_job.sh` | the pod job that fetches the paper run and runs `layer_compare.py` |
| `scripts/real_eval_job.sh` | the pod job (graphics card) that fetches the paper run and runs `real_eval.py` |
| `scripts/toy_batch_job.sh`, `scripts/toy_runs_noise_sweep.txt` | the pod job (graphics card) that trains a list of toy runs, and the 54-run sparsity sweep under noise |
| `delta_leakage/collect.py` | writes the results a pod job printed into its log back out as files |
| `delta_leakage/report.py` | Markdown tables from `results.json` |
| `delta_leakage/html_report.py` | the clean-toy page and its Markdown twin; the page frame shared by all pages |
| `delta_leakage/pages.py`, `report_extra.py`, `report_real.py` | the noise page and the full-model page, with their Markdown twins |
| `configs/pile_llama_simple_mlp-4L.yaml` | upstream's configuration of the paper run (test fixture) |
| `results/` | result files and tables of completed runs |
| `tests/` | unit tests (CPU, seconds) |

## Running

The code needs upstream's package at the pinned commit (Python 3.13):

```bash
git clone --depth 1 --branch vpd-paper https://github.com/goodfire-ai/param-decomp
```

```bash
cd param-decomp && uv sync --frozen
```

Then, from this directory, with that environment's Python:

```bash
python -m pytest tests -q
```

```bash
WANDB_MODE=disabled python -m delta_leakage.toy --out runs/toy_s0 --seed 0 --recipe tms --batch-size 1024
```

```bash
python -m delta_leakage.real_eval --decomp-dir <dir with final_config.yaml, model_400000.pth> --target-dir <dir with model_config.yaml, model_step_99999.*> --out runs/real
```

`real_eval.py` reads local files only; with `--data parquet:<file>` it reads one shard of the
tokenised validation split in file order. Pod jobs print every finished result into the job log
as tagged lines, and `python -m delta_leakage.collect <job log> <directory>` writes them back out.

All pod jobs go through the launcher with a deadline; the two runs' files are public and are
fetched without credentials inside the pod. Each command below prints its plan with `--dry-run`:

```bash
python claude_code_runpod.py --repo ThatE10/dev-container --ref <commit> --hours 2 --cpu 16 --memory 32768 --disk-gb 40 --image python:3.13 --secret github_token --name delta-leakage-all --run 'LAYERS=all bash experiments/delta-leakage/scripts/layer_compare_job.sh' --dry-run
```

```bash
python claude_code_runpod.py --repo ThatE10/dev-container --ref <commit> --hours 2 --gpu A100-80GB --disk-gb 40 --image python:3.13 --secret github_token --name delta-leakage-real-eval --run 'bash experiments/delta-leakage/scripts/real_eval_job.sh' --dry-run
```

```bash
python claude_code_runpod.py --repo ThatE10/dev-container --ref <commit> --hours 2 --gpu A100-80GB --disk-gb 40 --image python:3.13 --secret github_token --name delta-leakage-noise-sweep --network-volume <results volume id>:/vol/results --data-centers US-CA-2 --run 'bash experiments/delta-leakage/scripts/toy_batch_job.sh' --dry-run
```

## Results

Every number in the reports is computed from result files; none is typed. One page per
experiment, each with a Markdown twin:

| Experiment | Page | Markdown | Result files |
| --- | --- | --- | --- |
| Clean toy (delta grid, leakage, random baseline, recovered rank) | `results/toy/report.html` | `results/toy/REPORT.md` | `results/toy/tms_*`, `adv_*`, `sweep_*`, `explore_*`, `srspd_closed_form.json` |
| Toy with noise (sparsity sweep of VPD in six noise conditions, closed form) | `results/toy/noise_report.html` | `results/toy/NOISE_REPORT.md` | `results/toy/nsweep_*`, `noise_m*`, `jobs/noise_sweep_job.log` |
| Full 4-layer model (delta grid; VPD components against the closed form) | `results/real/all/report.html` | `results/real/all/REPORT.md` | `results/real/all/layer_compare.json`, `results/real/delta/` |

`results/real/layer1/` holds the earlier one-layer comparison; its numbers are contained in the
whole-model results.
