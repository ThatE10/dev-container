"""``real_eval`` loads a decomposition of the target architecture from local files only."""

from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import save_file

from delta_leakage import masked_eval as me
from delta_leakage import real_eval
from param_decomp.configs import Config
from param_decomp.models.batch_and_loss_fns import make_run_batch, recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig
from param_decomp.utils.module_utils import expand_module_patterns

UPSTREAM_YAML = Path(real_eval.__file__).parents[1] / "configs" / "pile_llama_simple_mlp-4L.yaml"

MODEL_CONFIG = {
    "model_type": "LlamaSimpleMLP", "block_size": 8, "vocab_size": 50, "n_layer": 2, "n_head": 2,
    "n_embd": 16, "n_intermediate": 32, "rotary_dim": 8, "n_ctx": 8, "n_key_value_heads": 1,
    "flash_attention": False,
}  # fmt: skip


def small_config() -> dict:
    """The paper run's configuration with the component counts and importance function shrunk."""
    cfg = yaml.safe_load(UPSTREAM_YAML.read_text())
    for info in cfg["module_info"]:
        info["C"] = 6
    cfg["ci_config"]["simple_transformer_ci_cfg"] = {
        "d_model": 16, "n_blocks": 1, "mlp_hidden_dim": [32],
        "attn_config": {"n_heads": 2, "max_len": 8, "rope_base": 10000.0},
    }  # fmt: skip
    cfg["task_config"]["max_seq_len"] = 8
    return cfg


@pytest.mark.parametrize("suffix", [".safetensors", ".pt"])
def test_load_decomposition_from_local_files(tmp_path, suffix):
    torch.manual_seed(0)
    target = LlamaSimpleMLP(LlamaSimpleMLPConfig(**MODEL_CONFIG))
    target.eval()
    target.requires_grad_(False)
    target_dir, decomp_dir = tmp_path / "target", tmp_path / "decomp"
    target_dir.mkdir()
    decomp_dir.mkdir()
    (target_dir / "model_config.yaml").write_text(yaml.safe_dump(MODEL_CONFIG))
    state = {k: v.contiguous() for k, v in target.state_dict().items()}
    if suffix == ".safetensors":
        # lm_head is tied to wte; safetensors refuses shared tensors, so store a copy
        save_file({k: v.clone() for k, v in state.items()}, str(target_dir / "model_step_9.safetensors"))
    else:
        torch.save(state, target_dir / "model_step_9.pt")

    cfg_dict = small_config()
    config = Config(**cfg_dict)
    reference = ComponentModel(
        target_model=target, run_batch=make_run_batch(config.output_extract),
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config, sigmoid_type=config.sigmoid_type,
    )  # fmt: skip
    assert len(reference.target_module_paths) == 12  # six matrices in each of two layers
    (decomp_dir / "final_config.yaml").write_text(yaml.safe_dump(cfg_dict))
    torch.save(reference.state_dict(), decomp_dir / "model_3.pth")
    torch.save(reference.state_dict(), decomp_dir / "model_20.pth")

    model, loaded_config, files = real_eval.load_decomposition(decomp_dir, target_dir)
    assert files["decomposition_checkpoint"]["path"].endswith("model_20.pth")
    assert files["target_parameters"] == sum(p.numel() for p in target.parameters())
    assert loaded_config.eval_batch_size == 128 and loaded_config.autocast_bf16

    tokens = torch.randint(0, 50, (4, 8))
    torch.testing.assert_close(model(tokens), reference(tokens), atol=0, rtol=0)
    prepare = me.make_prepare(model, loaded_config.sampling)
    wd = model.calc_weight_deltas()
    p = prepare(tokens)
    ones = {k: torch.ones_like(v) for k, v in p.ci.items()}
    out = model(tokens, mask_infos=me.fixed_mask_infos(ones, wd, "one"))
    torch.testing.assert_close(out, p.target_out, atol=1e-4, rtol=1e-4)
    assert real_eval.alive_counts(model, [tokens], prepare, -1.0) == {n: 6 for n in model.module_to_c}

    pgd = next(c for c in loaded_config.eval_metric_configs if c.classname == "PGDReconLoss")
    assert (pgd.n_steps, pgd.step_size, pgd.mask_scope) == (20, 0.1, "shared_across_batch")
    res = me.evaluate_group(
        model, [tokens[:2], tokens[2:]], prepare=prepare, weight_deltas=wd, score_fn=me.lm_score,
        reconstruction_loss=recon_loss_kl, sampling=loaded_config.sampling,
        pgd_config=pgd.model_copy(update={"n_steps": 2}),
    )  # fmt: skip
    assert res["unmasked/delta=one"]["kl"] == pytest.approx(0.0, abs=1e-5)
