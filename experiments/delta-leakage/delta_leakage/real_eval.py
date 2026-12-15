"""The delta measurements on a trained language-model decomposition (the paper's 4-layer run).

Reads everything from local files, so that it needs no Weights & Biases login:

* ``--decomp-dir``: ``final_config.yaml`` and ``model_<step>.pth`` of the decomposition run
  (``goodfire/spd/runs/s-55ea3f9b``: ``model_400000.pth``);
* ``--target-dir``: ``model_config.yaml`` and the weights of the target run
  (``goodfire/spd/runs/t-9d2b8f02``: ``model_step_99999.pt`` or ``.safetensors``).

Held-out data are loaded as upstream's training script loads its evaluation set (same dataset,
split, context length and shuffle seed), or, with ``--data parquet:<file>``, read in file order
from one local shard of the tokenised validation split. A group is ``--group-sequences``
sequences, split into microbatches of ``--microbatch`` for memory. Groups are added until every
reported cross-entropy has a standard error below the tolerance, or ``--max-groups``.

The results are written to ``--out`` after every group and after every random baseline, and
printed into the log as tagged lines (``delta_leakage.collect`` reads them back).

    python -m delta_leakage.real_eval --decomp-dir D --target-dir T --out OUT
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

from delta_leakage import masked_eval as me
from delta_leakage.collect import emit_run
from delta_leakage.leakage import LeakageAccumulator, summarise
from delta_leakage.random_baseline import random_components
from delta_leakage.runner import run_until_converged
from param_decomp.configs import Config, LMTaskConfig, PGDReconLossConfig
from param_decomp.data import DatasetConfig, create_data_loader, input_ids_collate_fn
from param_decomp.models.batch_and_loss_fns import make_run_batch, recon_loss_kl
from param_decomp.models.component_model import (
    ComponentModel,
    _validate_checkpoint_ci_config_compatibility,
    handle_deprecated_state_dict_keys_,
)
from param_decomp.utils.general_utils import bf16_autocast, resolve_class
from param_decomp.utils.module_utils import expand_module_patterns


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def latest(directory: Path, pattern: str) -> Path:
    """The file matching ``pattern`` with the largest step number in its name."""
    files = sorted(
        directory.glob(pattern), key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0)
    )
    assert files, f"no file matching {pattern} in {directory}"
    return files[-1]


def load_target(config: Config, target_dir: Path) -> tuple[torch.nn.Module, Path]:
    """Build the target model from ``model_config.yaml`` and load its weights strictly."""
    model_class = resolve_class(config.pretrained_model_class)
    model_config = yaml.safe_load((target_dir / "model_config.yaml").read_text())
    model_config.setdefault("model_type", config.pretrained_model_class.split(".")[-1])
    # upstream names a model's configuration class "<ModelClass>Config", in the same module
    module = importlib.import_module(model_class.__module__)
    target = model_class(getattr(module, f"{model_class.__name__}Config")(**model_config))
    candidates = list(target_dir.glob("model_step_*.pt")) + list(
        target_dir.glob("model_step_*.safetensors")
    )
    assert candidates, f"no model_step_* weights in {target_dir}"
    weights = max(candidates, key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(weights))
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    # A file written without duplicated tensors holds one name per tied weight (the embedding and
    # the output head here); every other key must be present, and none may be unexpected.
    by_id: dict[int, list[str]] = {}
    for name, param in target.named_parameters(remove_duplicate=False):
        by_id.setdefault(id(param), []).append(name)
    for names in by_id.values():
        have = [n for n in names if n in state]
        for n in names:
            if n not in state and have:
                state[n] = state[have[0]]
    target.load_state_dict(state, strict=True)
    target.eval()
    target.requires_grad_(False)
    return target, weights


def load_decomposition(decomp_dir: Path, target_dir: Path) -> tuple[ComponentModel, Config, dict]:
    """As upstream's ``ComponentModel.from_run_info``, from local files only."""
    config = Config(**yaml.safe_load((decomp_dir / "final_config.yaml").read_text()))
    assert config.identity_module_info is None, "identity insertion is not handled here"
    target, weights = load_target(config, target_dir)
    model = ComponentModel(
        target_model=target,
        run_batch=make_run_batch(config.output_extract),
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config,
        sigmoid_type=config.sigmoid_type,
    )
    checkpoint = latest(decomp_dir, "model_*.pth")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    handle_deprecated_state_dict_keys_(state)
    _validate_checkpoint_ci_config_compatibility(state, config.ci_config)
    model.load_state_dict(state)
    model.eval()
    model.requires_grad_(False)
    files = {
        "decomposition_checkpoint": {"path": str(checkpoint), "sha256": sha256(checkpoint),
                                     "bytes": checkpoint.stat().st_size},
        "target_weights": {"path": str(weights), "sha256": sha256(weights),
                           "bytes": weights.stat().st_size},
        "target_parameters": sum(p.numel() for p in target.parameters()),
    }  # fmt: skip
    return model, config, files


def group_iterator(
    config: Config, microbatch: int, group_sequences: int, device: str
) -> Iterator[list[Tensor]]:
    """Groups of microbatches from the run's evaluation split, in upstream's order."""
    task = config.task_config
    assert isinstance(task, LMTaskConfig)
    assert group_sequences % microbatch == 0
    loader, _ = create_data_loader(
        dataset_config=DatasetConfig(
            name=task.dataset_name,
            hf_tokenizer_path=config.tokenizer_name,
            split=task.eval_data_split,
            n_ctx=task.max_seq_len,
            is_tokenized=task.is_tokenized,
            streaming=task.streaming,
            column_name=task.column_name,
            shuffle_each_epoch=task.shuffle_each_epoch,
            seed=task.dataset_seed,
        ),
        batch_size=microbatch,
        buffer_size=task.buffer_size,
        global_seed=config.seed + 1,
        collate_fn=input_ids_collate_fn,
    )
    group: list[Tensor] = []
    for batch in loader:
        group.append(batch.to(device))
        if len(group) * microbatch == group_sequences:
            yield group
            group = []


def parquet_groups(
    path: str, microbatch: int, group_sequences: int, n_ctx: int, device: str
) -> Iterator[list[Tensor]]:
    """Groups of microbatches from one parquet shard of the tokenised dataset, in file order."""
    from delta_leakage.layer_compare import parquet_batches  # imports this module in turn

    assert group_sequences % microbatch == 0
    group: list[Tensor] = []
    for batch in parquet_batches(path, microbatch, n_ctx):
        group.append(batch.to(device))
        if len(group) * microbatch == group_sequences:
            yield group
            group = []


def cached(prepare: me.PrepareFn, capacity: int) -> me.PrepareFn:
    """``prepare`` with its last ``capacity`` results kept, keyed by the batch tensor itself.

    The adversarial optimisation prepares every microbatch of a group again at every step; the
    target forward pass and the causal importances do not depend on the masks, so they are
    computed once per microbatch. ``capacity`` is the number of microbatches in a group, which
    bounds the memory held.
    """
    store: dict[int, me.Prepared] = {}

    def wrapped(batch: Any) -> me.Prepared:
        hit = store.get(id(batch))
        if hit is not None and hit.batch is batch:
            return hit
        while len(store) >= capacity:
            store.pop(next(iter(store)))
        store[id(batch)] = prepare(batch)
        return store[id(batch)]

    wrapped.clear = store.clear  # type: ignore[attr-defined]
    return wrapped


@torch.no_grad()
def alive_counts(model: ComponentModel, group: list[Tensor], prepare: me.PrepareFn, threshold: float) -> dict[str, int]:
    """Per module, the number of components whose causal importance exceeds ``threshold`` at
    some position of the group."""
    fired = {n: torch.zeros(c, dtype=torch.bool) for n, c in model.module_to_c.items()}
    for mb in group:
        ci = prepare(mb).ci
        for n, v in ci.items():
            fired[n] |= (v > threshold).reshape(-1, v.shape[-1]).any(0).cpu()
    return {n: int(f.sum()) for n, f in fired.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--decomp-dir", required=True, type=Path)
    ap.add_argument("--target-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--group-sequences", type=int, default=None,
                    help="sequences sharing one adversary (default: the run's eval_batch_size)")
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--min-groups", type=int, default=4)
    ap.add_argument("--max-groups", type=int, default=40)
    ap.add_argument("--rel-tol", type=float, default=0.01)
    ap.add_argument("--abs-floor", type=float, default=0.002, help="nats")
    ap.add_argument("--n-stoch-samples", type=int, default=4)
    ap.add_argument("--n-pgd-restarts", type=int, default=3)
    ap.add_argument("--random-k", nargs="*", default=["1", "10", "100", "alive", "max"])
    ap.add_argument("--random-groups", type=int, default=3)
    ap.add_argument("--random-seed", type=int, default=0)
    ap.add_argument("--alive-threshold", type=float, default=None,
                    help="default: the run's ci_alive_threshold")
    ap.add_argument("--skip-adversarial", action="store_true")
    ap.add_argument("--data", default="stream",
                    help="'stream' (upstream's loader) or 'parquet:<file>' (one local shard)")
    ap.add_argument("--no-cache", action="store_true",
                    help="prepare every microbatch again at every adversarial step")
    ap.add_argument("--emit-name", default="real_eval", help="run name of the tagged log lines")
    ap.add_argument("--threads", type=int, default=8,
                    help="processor threads; a container often reports more cores than it may use")
    args = ap.parse_args()  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    def log(msg: str) -> None:
        print(msg, flush=True)

    model, config, files = load_decomposition(args.decomp_dir, args.target_dir)
    model.to(args.device)
    log(f"[load] {json.dumps(files)}")
    group_sequences = args.group_sequences or config.eval_batch_size
    autocast = lambda: bf16_autocast(enabled=config.autocast_bf16)  # noqa: E731
    pgd = next((c for c in config.eval_metric_configs if isinstance(c, PGDReconLossConfig)), None)
    if pgd is None:
        pgd = PGDReconLossConfig(init="random", step_size=0.1, n_steps=20,
                                 mask_scope="shared_across_batch", coeff=None)  # fmt: skip
    modes = tuple(m for m in me.ALL_MODES if not (args.skip_adversarial and m == "adversarial"))
    per_group = group_sequences // args.microbatch

    def maybe_cached(fn: me.PrepareFn) -> me.PrepareFn:
        return fn if args.no_cache else cached(fn, per_group)

    prepare = maybe_cached(me.make_prepare(model, config.sampling))
    if args.data == "stream":
        groups = group_iterator(config, args.microbatch, group_sequences, args.device)
    else:
        assert args.data.startswith("parquet:"), args.data
        task = config.task_config
        assert isinstance(task, LMTaskConfig)
        groups = parquet_groups(args.data[len("parquet:"):], args.microbatch, group_sequences,
                                task.max_seq_len, args.device)  # fmt: skip

    def save(results: dict[str, Any]) -> None:
        text = json.dumps(results, indent=1)
        (args.out / "results.json").write_text(text)
        emit_run(args.emit_name, {"results.json": text})

    # ---- sanity gate: all components on with the delta on must reproduce the target ----
    first = next(groups)
    with torch.no_grad(), autocast():
        p = prepare(first[0])
        ones = {k: torch.ones_like(v) for k, v in p.ci.items()}
        wd = {k: v.detach() for k, v in model.calc_weight_deltas().items()}
        out = model(p.batch, mask_infos=me.fixed_mask_infos(ones, wd, "one"))
        gate = {
            "target_ce_first_microbatch": me.lm_score(p.target_out, p.target_out, p.batch)["ce"][0]
            / me.lm_score(p.target_out, p.target_out, p.batch)["ce"][1],
            "unmasked_with_delta_kl_to_target": me.lm_score(out, p.target_out, p.batch)["kl"][0]
            / me.lm_score(out, p.target_out, p.batch)["kl"][1],
            "max_abs_logit_difference": (out.float() - p.target_out.float()).abs().max().item(),
        }
        threshold = config.ci_alive_threshold if args.alive_threshold is None else args.alive_threshold
        alive = alive_counts(model, first, me.make_prepare(model, config.sampling), threshold)
        del p, out
    log(f"[gate] {json.dumps(gate)}")
    # under bf16 autocast the rounding alone gives a KL of several 1e-4 nats (5.7e-4 measured on the paper's run)
    assert gate["unmasked_with_delta_kl_to_target"] < 5e-3, "components + delta do not reproduce the target"

    meta: dict[str, Any] = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "files": files,
        "gate": gate,
        "alive_counts": alive,
        "alive_threshold": threshold,
        "module_to_c": model.module_to_c,
        "group_sequences": group_sequences,
        "seq_len": int(first[0].shape[1]),
        "pgd": pgd.model_dump(mode="json"),
        "autocast_bf16": config.autocast_bf16,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "data": args.data if args.data == "stream" else "parquet:" + Path(args.data[8:]).name,
        "microbatch": args.microbatch,
    }

    def chain() -> Iterator[list[Tensor]]:
        yield first
        yield from groups

    kept: list[list[Tensor]] = []

    def keeping() -> Iterator[list[Tensor]]:
        for g in chain():
            if len(kept) < args.random_groups:
                kept.append(g)
            yield g

    partial = args.out / "vpd_partial.json"

    def log_group(msg: str) -> None:  # called once per finished group, after the partial is written
        log(msg)
        if partial.exists():
            emit_run(args.emit_name + "_partial", {"vpd_partial.json": partial.read_text()})

    # ---- the trained decomposition ----
    vpd = run_until_converged(
        model, keeping(), prepare=prepare, score_fn=me.lm_score,
        reconstruction_loss=recon_loss_kl, sampling=config.sampling, pgd_config=pgd, metric="ce",
        min_groups=args.min_groups, max_groups=args.max_groups, rel_tol=args.rel_tol,
        abs_floor=args.abs_floor, autocast=autocast, checkpoint_path=partial,
        log=log_group, rounding_threshold=0.0, n_stoch_samples=args.n_stoch_samples,
        n_pgd_restarts=args.n_pgd_restarts, modes=modes,
    )  # fmt: skip
    vpd["leakage_summary"] = summarise(vpd["leakage"])
    vpd["fraction_ce_unrecovered"] = me.fraction_unrecovered(vpd["grid"])
    results: dict[str, Any] = {"meta": meta, "vpd": vpd, "random": {}}
    save(results)
    if not args.no_cache:
        prepare.clear()  # type: ignore[attr-defined]

    # ---- random components ----
    random_modes = tuple(
        m for m in ("unmasked", "zero_masked", "stoch_masked", "adversarial") if m in modes
    )
    zero_prepare = maybe_cached(me.make_prepare(model, config.sampling, zero_ci=True))
    trained = {n: c.V.detach().clone() for n, c in model.components.items()}
    svd_cache: dict = {}
    for spec in args.random_k:
        if spec == "alive":
            k: int | dict[str, int] = alive
        elif spec == "max":
            k = 10**9
        else:
            k = int(spec)
        t0 = time.time()
        with random_components(model, k=k, seed=args.random_seed, svd_cache=svd_cache) as used:
            log(f"[random K={spec}] components in place after {time.time() - t0:.0f}s")
            wd = {n: v.detach() for n, v in model.calc_weight_deltas().items()}
            leak = LeakageAccumulator(model)
            stats = me.GridStats()
            for group in kept:
                with torch.no_grad(), autocast():
                    stats.add(me.evaluate_group(
                        model, group, prepare=zero_prepare, weight_deltas=wd,
                        score_fn=me.lm_score, reconstruction_loss=recon_loss_kl,
                        sampling=config.sampling, pgd_config=pgd,
                        n_stoch_samples=args.n_stoch_samples, n_pgd_restarts=1,
                        modes=random_modes, on_prepared=lambda p: leak.update(p.inputs),
                    ))  # fmt: skip
            per_matrix = leak.compute()
            results["random"][spec] = {
                "k_used": used, "grid": stats.summary(), "leakage": per_matrix,
                "leakage_summary": summarise(per_matrix), "n_groups": len(kept),
                "seconds": time.time() - t0,
            }  # fmt: skip
        log(f"[random K={spec}] done in {time.time() - t0:.0f}s")
        save(results)

    # the trained components must be back in place
    assert all(torch.equal(c.V, trained[n]) for n, c in model.components.items())
    log(f"[done] wrote {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
