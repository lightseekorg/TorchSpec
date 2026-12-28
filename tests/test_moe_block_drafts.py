"""The shared MoE in DFlash, DFlash2, DSpark and K3 DSpark drafts: training, resume, warm start."""

import json
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from tools import convert_to_torchspec
from torchspec.models.dflash import DFlashModel
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.keymap import to_export_keys
from torchspec.models.draft.moe import DraftMoE, update_router_biases
from torchspec.models.dspark import DSparkModel
from torchspec.training.checkpoint import ModelState, load_initial_dflash_weights
from torchspec.utils.logging import logger

H, V, S, BLOCK, ANCHORS, TOP_K = 64, 128, 40, 4, 8, 2
MLA = dict(q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16)
MOE = dict(
    enable_moe=True,
    n_routed_experts=8,
    num_experts_per_tok=TOP_K,
    moe_intermediate_size=64,
    n_shared_experts=2,
)
DRAFTS = {
    "DFlashDraftModel": (DFlashModel, {}),
    "DFlash2DraftModel": (DFlash2Model, dict(block_size=BLOCK, selector_rank=8)),
    "Qwen3DSparkModel": (DSparkModel, dict(markov_rank=8)),
    "K3DSparkModel": (DSparkModel, dict(markov_rank=8, num_key_value_heads=4, **MLA)),
}
every_draft = pytest.mark.parametrize("arch", DRAFTS)


def draft_config(arch, moe=MOE):
    return {
        "architectures": [arch],
        "hidden_size": H,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": V,
        "max_position_embeddings": 128,
        "num_target_layers": 2,
        "target_hidden_size": H,
        "target_layer_ids": [1, 5],
        "target_num_hidden_layers": 12,
        "mask_token_id": V - 1,
        **DRAFTS[arch][1],
        **moe,
    }


def build(arch, moe=MOE, seed=0):
    torch.manual_seed(seed)
    config = AutoDraftModelConfig.from_dict(draft_config(arch, moe))
    draft = AutoEagle3DraftModel.from_config(config)
    return DRAFTS[arch][0](draft_model=draft, block_size=BLOCK, num_anchors=ANCHORS)


def batch():
    # Seven supervised positions leave some of the eight anchor slots unused.
    loss_mask = torch.zeros(1, S, dtype=torch.long)
    loss_mask[:, -7:] = 1
    return dict(
        input_ids=torch.randint(0, V - 1, (1, S)),
        hidden_states_list=[torch.randn(1, S, H) for _ in range(2)],
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(V, H),
        last_hidden_states=torch.randn(1, S, H),
    )


def routers(model):
    return [layer.mlp.gate for layer in model.draft_model.layers]


@every_draft
def test_every_layer_trains_and_counts_only_used_blocks(arch, monkeypatch):
    model = build(arch).train()
    kept, sample = [], model._sample_anchor_positions

    def record(*args):
        positions, keep = sample(*args)
        kept.append(int(keep.sum()))
        return positions, keep

    monkeypatch.setattr(model, "_sample_anchor_positions", record)
    model(**batch())[-1][0].backward()
    assert 0 < kept[0] < ANCHORS
    for layer in model.draft_model.layers:
        assert isinstance(layer.mlp, DraftMoE)
        assert layer.mlp.experts.w2_weight.grad.abs().sum() > 0
        assert int(layer.mlp.gate.load.sum()) == kept[0] * BLOCK * TOP_K
    assert update_router_biases(model).shape == (2,)


@every_draft
def test_compiled_step_matches_eager_without_a_graph_break(arch):
    data, results = batch(), []
    for compiled in (False, True):
        model = build(arch).train()
        torch.manual_seed(3)
        run = torch.compile(model, backend="aot_eager") if compiled else model
        if compiled:
            layer = model.draft_model.layers[0].mlp
            report = torch._dynamo.explain(layer)(torch.randn(1, 8, H), torch.ones(1, 8).bool())
            assert report.graph_break_count == 0, report.break_reasons
            layer.gate.load.zero_()
            torch.manual_seed(3)
        loss = run(**data)[-1][0]
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        results.append((loss.detach(), grads, [r.load for r in routers(model)]))
    torch.testing.assert_close(results[0], results[1], rtol=1e-4, atol=1e-5)


@every_draft
def test_resume_restores_the_router_bias(arch, tmp_path):
    trained, resumed = build(arch), build(arch, seed=1)
    for model in (trained, resumed):
        model.draft_model.to(torch.bfloat16)
    for router in routers(trained):
        router.e_score_correction_bias.normal_()
        router.load.fill_(5)
    dcp.save({"model_state": ModelState(trained)}, checkpoint_id=tmp_path, no_dist=True)
    dcp.load({"model_state": ModelState(resumed)}, checkpoint_id=tmp_path, no_dist=True)
    expected = trained.state_dict()
    assert expected.keys() == resumed.state_dict().keys()
    for key, value in resumed.state_dict().items():
        assert value.dtype == expected[key].dtype and torch.equal(value, expected[key]), key
    for router in routers(resumed):
        assert router.e_score_correction_bias.dtype == torch.float32
        assert not router.load.any()


@every_draft
def test_dense_warm_start_keeps_the_dense_output(arch, tmp_path, caplog):
    dense, moe = build(arch, moe={}).eval(), build(arch, seed=1).eval()
    save_file(to_export_keys(dense.draft_model.state_dict()), tmp_path / "model.safetensors")
    with caplog.at_level("INFO", logger=logger.name):
        load_initial_dflash_weights(moe.draft_model, str(tmp_path))
    retained = caplog.text.split("retained initialization for")[1]
    assert "layers.1.mlp.experts.w13_weight" in retained and "shared_experts" not in retained
    data = batch()
    with torch.no_grad():
        for expected, got in zip(dense(**data)[2:5], moe(**data)[2:5]):
            torch.testing.assert_close(got, expected)
    assert all(int(router.load.sum()) == 0 for router in routers(moe))


def test_warm_start_from_a_dense_mlp_of_another_width_warns(tmp_path, caplog):
    dense = build("DFlashDraftModel", moe={})
    moe = build("DFlashDraftModel", moe={**MOE, "n_shared_experts": 1})
    before = moe.draft_model.layers[0].mlp.shared_experts.up_proj.weight.clone()
    save_file(to_export_keys(dense.draft_model.state_dict()), tmp_path / "model.safetensors")
    with caplog.at_level("WARNING", logger=logger.name):
        load_initial_dflash_weights(moe.draft_model, str(tmp_path))
    assert "layers.0.mlp: the checkpoint's dense MLP is dropped" in caplog.text
    assert torch.equal(moe.draft_model.layers[0].mlp.shared_experts.up_proj.weight, before)


def import_draft(source, arch, tmp_path, monkeypatch):
    """Run tools/convert_to_torchspec.py on ``source`` weights and return the MoE draft it wrote."""
    save_file(to_export_keys(source), tmp_path / "model.safetensors")
    config, output = tmp_path / "config.json", tmp_path / "init"
    config.write_text(json.dumps(draft_config(arch)))
    argv = ["", "--input", str(tmp_path), "--config", str(config), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", [*argv, "--dtype", "float32"])
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        monkeypatch.setenv("MASTER_PORT", str(s.getsockname()[1]))
    try:
        convert_to_torchspec.main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    model, checkpoint = build(arch, seed=1), output / "iter_0000001" / "model"
    dcp.load({"model_state": ModelState(model)}, checkpoint_id=checkpoint, no_dist=True)
    return model


@every_draft
def test_convert_to_torchspec_keeps_dense_mlps(arch, tmp_path, monkeypatch, capsys):
    """The documented warm start from a dense DFlash draft; K3 needs one that has MLA attention."""
    source = arch if arch == "K3DSparkModel" else "DFlashDraftModel"
    dense = build(source, moe={}).draft_model
    moe = import_draft(dense.state_dict(), arch, tmp_path, monkeypatch).draft_model
    x = torch.randn(2, 3, H)
    for a, b in zip(dense.layers, moe.layers):
        torch.testing.assert_close(b.mlp(x), a.mlp(x))
    fresh = next(li for li in capsys.readouterr().out.splitlines() if "fresh init" in li)
    assert "layers.0.mlp.experts.w13_weight" in fresh and "shared_experts" not in fresh


def test_convert_to_torchspec_does_not_count_fresh_experts_as_matched(tmp_path, monkeypatch):
    state = build("DFlashDraftModel", moe={}).draft_model.state_dict()
    source = {k: v for k, v in state.items() if ".mlp." in k or "layernorm" in k}
    with pytest.raises(SystemExit, match="refusing to write a half-initialized init"):
        import_draft(source, "DFlashDraftModel", tmp_path, monkeypatch)


def _fsdp_rank(rank, port):
    dist.init_process_group("gloo", f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    mesh = init_device_mesh("cpu", (2,))
    for arch in DRAFTS:
        plain, sharded = build(arch).train(), build(arch).train()
        for layer in sharded.draft_model.layers:  # as DFlashTrainer does
            fully_shard(layer, mesh=mesh)
        fully_shard(sharded, mesh=mesh)
        torch.manual_seed(10 + rank)
        data = batch()
        for model in (plain, sharded):
            torch.manual_seed(20 + rank)
            model(**data)[-1][0].backward()
        for name, param in plain.named_parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad)
                got = dict(sharded.named_parameters())[name].grad.full_tensor()
                torch.testing.assert_close(got, param.grad / 2, rtol=1e-4, atol=1e-5)
        for model in (plain, sharded):
            update_router_biases(model)
        for a, b in zip(routers(plain), routers(sharded)):
            assert torch.equal(a.e_score_correction_bias, b.e_score_correction_bias)
            both = [torch.zeros(8) for _ in range(2)]
            dist.all_gather(both, b.e_score_correction_bias)
            assert torch.equal(*both) and both[0].any()
    dist.destroy_process_group()


def test_fsdp_layer_sharding_matches_unsharded():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_fsdp_rank, args=(port,), nprocs=2)
