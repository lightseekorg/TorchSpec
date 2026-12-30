"""Anchor trimming must change only how much padding is computed, never the result."""

from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounter
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.debug import CommDebugMode

from tests.mooncake_cpu_stubs import pytest_configure as install_mooncake_stubs
from torchspec.config import resolve_and_validate_config
from torchspec.models.dflash import DFlashModel, _create_dflash_mask_mod
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft import dflash as dflash_draft
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from torchspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
from torchspec.models.dspark import DSparkModel
from torchspec.models.ops.anchors import trimmed_anchor_width
from torchspec.training.fsdp import apply_fsdp2

NUM_ANCHORS, BLOCK, SEQ, HIDDEN, VOCAB = 300, 3, 340, 16, 32
WIDTH = {0: 128, 1: 128, 128: 128, 129: 256, 256: 256, 257: 300, 300: 300}
LAYERS = {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 8}


def _model(kind, anchor_trim="none", num_hidden_layers=2, **draft_kwargs):
    config = dict(
        hidden_size=HIDDEN,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        num_target_layers=2,
        target_hidden_size=HIDDEN,
        target_num_hidden_layers=12,
        target_layer_ids=[1, 9],
        mask_token_id=VOCAB - 1,
        **draft_kwargs,
    )
    torch.manual_seed(0)
    if kind == "dspark":
        draft = DSparkDraftModel(DSparkConfig(**config, markov_rank=4, enable_confidence_head=True))
        wrapper = DSparkModel
    elif kind == "dflash2":
        extra = dict(conv_kernel_size=2, conv_group_size=4, selector_rank=4, selector_top_k=4)
        draft = DFlash2DraftModel(DFlash2Config(**config, block_size=BLOCK, **extra))
        wrapper = DFlash2Model
    else:
        draft = DFlashDraftModel(DFlashConfig(**config))
        wrapper = DFlashModel
    draft.freeze_embedding()
    return wrapper(draft, block_size=BLOCK, num_anchors=NUM_ANCHORS, anchor_trim=anchor_trim)


def _batch(used, dtype=torch.float32, seed=0):
    """A batch whose rows have exactly ``used`` valid anchors each."""
    g = torch.Generator().manual_seed(seed)
    size = (len(used), SEQ)
    loss_mask = torch.zeros(size)
    for row, n in enumerate(used):
        loss_mask[row, 5 : 5 + n + 1 if n else 5] = 1
    return {
        "input_ids": torch.randint(0, VOCAB - 1, size, generator=g),
        "hidden_states_list": [
            torch.randn(*size, HIDDEN, generator=g, dtype=dtype) for _ in range(2)
        ],
        "loss_mask": loss_mask,
        "lm_head_weight": torch.randn(VOCAB, HIDDEN, generator=g, dtype=dtype),
        "last_hidden_states": torch.randn(*size, HIDDEN, generator=g, dtype=dtype),
    }


def _dense_flex_attention(query, key, value, block_mask, enable_gqa):
    groups = query.shape[1] // key.shape[1]
    key, value = (x.repeat_interleave(groups, dim=1) for x in (key, value))
    # FlexAttention returns 0 for a query that sees nothing; SDPA would return NaN.
    sees = block_mask.any(-1, keepdim=True)
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=block_mask | ~sees)
    return out * sees


def _forward(model, batch):
    """Run the model with the attention masks a GPU run uses.

    The models build no mask on CPU, where every block then sees every other one. This gives the
    draft the same mask function as dense tensors.
    """
    sample = model._sample_anchor_positions
    sampled = []

    def spy(*args):
        sampled[:] = sample(*args)
        return tuple(sampled)

    def add_masks(_draft, args, kwargs):
        bsz, draft_len = kwargs["draft_position_ids"].shape
        ctx_len = kwargs["context_position_ids"].shape[1]
        rows = torch.arange(bsz).view(-1, 1, 1)
        queries = torch.arange(draft_len).view(1, -1, 1)
        keys = torch.arange(ctx_len + draft_len).view(1, 1, -1)
        kwargs["block_mask"] = [
            _create_dflash_mask_mod(
                *(x[:, : draft_len // BLOCK] for x in sampled),
                ctx_len,
                BLOCK,
                **model._block_mask_options_for_layer(layer),
            )(rows, 0, queries, keys).unsqueeze(1)
            for layer in range(model.draft_model.num_layers)
        ]
        return args, kwargs

    hook = model.draft_model.register_forward_pre_hook(add_masks, with_kwargs=True)
    try:
        with (
            mock.patch.object(model, "_sample_anchor_positions", spy),
            mock.patch.object(
                dflash_draft, "compile_friendly_flex_attention", _dense_flex_attention
            ),
        ):
            return model(**batch)
    finally:
        hook.remove()


def _step(model, batch):
    """Outputs, gradients, and the slot counts the draft layers and the LM head saw."""
    seen = []
    draft_hook = model.draft_model.register_forward_hook(
        lambda _m, _a, out: seen.append(out.shape[1] // BLOCK)
    )
    backbone = model._draft_backbone

    def spy(*args):
        out = backbone(*args)
        seen.append(out[-1])
        return out

    model.zero_grad(set_to_none=True)
    torch.manual_seed(1)
    with mock.patch.object(model, "_draft_backbone", spy):
        out = _forward(model, batch)
    out[-1][0].backward()
    draft_hook.remove()
    return out, {n: p.grad for n, p in model.named_parameters() if p.grad is not None}, tuple(seen)


def _relative_error(grads, reference):
    assert grads.keys() == reference.keys()
    error = sum((grads[n].double() - g.double()).square().sum() for n, g in reference.items())
    return (error / sum(g.double().square().sum() for g in reference.values())).sqrt().item()


@pytest.mark.parametrize("used", WIDTH)
def test_width_holds_every_used_slot_in_whole_buckets(used):
    keep = torch.arange(NUM_ANCHORS).unsqueeze(0) < used
    assert trimmed_anchor_width(keep) == WIDTH[used]
    # The widest row decides.
    assert trimmed_anchor_width(torch.cat([keep, torch.zeros_like(keep)])) == WIDTH[used]


@pytest.mark.parametrize("num_anchors", [6, 128])
def test_one_bucket_of_slots_is_not_read_from_the_device(num_anchors):
    # Reading a value from a meta tensor raises.
    keep = torch.ones(1, num_anchors, dtype=torch.bool, device="meta")
    assert trimmed_anchor_width(keep) == num_anchors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("used", [[300], [150], [40], [40, 200], [0, 40]], ids=str)
@pytest.mark.parametrize("kind", ["dspark", "dflash", "dflash2"])
def test_same_loss_metrics_and_gradients(kind, used, dtype):
    width = WIDTH.get(max(used), 256 if max(used) > 128 else 128)
    batch = _batch(used, dtype)
    out, grads, seen = _step(_model(kind, **LAYERS).to(dtype), batch)
    assert seen == (NUM_ANCHORS, NUM_ANCHORS)
    assert out[-1][1] > 0

    for mode, slots in (("head", (NUM_ANCHORS, width)), ("both", (width, width))):
        trimmed, trimmed_grads, seen = _step(_model(kind, mode, **LAYERS).to(dtype), batch)
        assert seen == slots
        # Every anchor is still counted; only rounding may differ.
        assert torch.equal(trimmed[4], out[4])
        tol = dict(rtol=1e-5, atol=1e-6) if dtype == torch.float32 else dict(rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(trimmed, out, **tol)
        limit = 1e-6 if dtype == torch.float32 else 1e-2
        assert _relative_error(trimmed_grads, grads) < limit


@pytest.mark.parametrize("mode", ["none", "head", "both"])
@pytest.mark.parametrize("kind", ["dspark", "dflash", "dflash2"])
def test_batch_without_anchors_gives_zero_gradients_for_every_parameter(kind, mode):
    model = _model(kind, mode)
    out, grads, _ = _step(model, _batch([0, 0]))
    assert out[0] == 0 and out[-1][1] == 0
    assert grads.keys() == {n for n, p in model.named_parameters() if p.requires_grad}
    assert all((g == 0).all() for g in grads.values())


def test_planted_width_of_the_first_row_loses_anchors():
    batch = _batch([40, 200])
    out, _, _ = _step(_model("dspark"), batch)
    with mock.patch(
        "torchspec.models.dflash.trimmed_anchor_width", lambda keep: trimmed_anchor_width(keep[:1])
    ):
        wrong, _, _ = _step(_model("dspark", "both"), batch)
    assert wrong[4][0] < out[4][0]


def test_eval_keeps_every_slot():
    batch = _batch([40])
    reference, trimmed = _model("dspark").eval(), _model("dspark", "both").eval()
    with torch.no_grad():
        expected, actual = _forward(reference, batch), _forward(trimmed, batch)
        assert trimmed._draft_backbone(*list(batch.values())[:3])[-1] == NUM_ANCHORS
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["head", "both"])
def test_compiled_model_recompiles_once_per_width(mode):
    model = _model("dspark", mode)
    counter = CompileCounter()
    compiled = torch.compile(model, backend=counter)
    counts = []
    for used in (40, 150, 280, 10, 200, 300):
        batch = _batch([used])
        torch.manual_seed(1)
        expected = model(**batch)
        torch.manual_seed(1)
        torch.testing.assert_close(compiled(**batch), expected)
        counts.append(counter.frame_count)
    assert counts[0] > 0
    assert counts[2:] == [counts[2]] * 4


def _trainer_step(model, batches):
    """One accumulation window through the real trainer step; returns whole gradients."""
    # Imports Mooncake, which is missing on CPU; the rank worker stubs it first.
    from torchspec.training.dspark_trainer import DSparkTrainer  # noqa: PLC0415

    trainer = DSparkTrainer.__new__(DSparkTrainer)
    trainer.optimizer = SimpleNamespace(
        model_params=[p for p in model.parameters() if p.requires_grad]
    )
    trainer._forward = lambda batch: _forward(model, batch)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(1)
    with mock.patch.object(torch.cuda, "Event"), CommDebugMode() as comms:
        for i, batch in enumerate(batches):
            trainer._train_step(batch, len(batches), 0, i, len(batches))
    grads = {
        n: p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
        for n, p in model.named_parameters()
        if p.grad is not None
    }
    return grads, {str(op): n for op, n in comms.get_comm_counts().items()}


def _rank_worker(rank, world_size, rendezvous):
    install_mooncake_stubs()
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=rendezvous,
        timeout=timedelta(minutes=1),
    )
    try:
        # Two micro-batches per rank: full, partly used and empty rows, at different widths.
        used = [([300], [40]), ([40], [0]), ([0], [0]), ([10, 200], [150, 3])][rank]
        batches = [_batch(row, torch.bfloat16, seed=rank) for row in used]
        mesh = init_device_mesh("cpu", (world_size,))
        for strategy in ("FULL_SHARD", "REPLICATE"):
            results = {}
            for mode in ("none", "head", "both"):
                model = _model("dspark", mode).to(torch.bfloat16)
                model = apply_fsdp2(
                    model,
                    mesh=mesh,
                    args=SimpleNamespace(fsdp_strategy=strategy),
                    modules_to_shard=list(model.draft_model.layers),
                )
                results[mode] = _trainer_step(model, batches)
            for mode in ("head", "both"):
                assert _relative_error(results[mode][0], results["none"][0]) < 1e-2
                assert results[mode][1] == results["none"][1]
            gathered = [None] * world_size
            dist.all_gather_object(gathered, results["both"][1])
            assert gathered == [gathered[0]] * world_size
            if strategy == "FULL_SHARD":
                assert gathered[0]
    finally:
        dist.destroy_process_group()


def test_ranks_with_different_widths_agree(tmp_path):
    mp.spawn(_rank_worker, args=(4, (tmp_path / "rendezvous").as_uri()), nprocs=4)


@pytest.mark.parametrize("draft", ["dflash", "dflash2", "dspark"])
def test_config_accepts_anchor_trim(draft):
    config = f"configs/sglang_qwen3_8b_{draft}.yaml"
    _, args, report = resolve_and_validate_config(config, ["training.anchor_trim=both"])
    assert args.anchor_trim == "both"
    assert {e.key: e.value for e in report.entries}["training.anchor_trim"] == "both"
    assert resolve_and_validate_config(config)[1].anchor_trim == "none"
    with pytest.raises(ValueError, match="anchor_trim 'trunk'"):
        resolve_and_validate_config(config, ["training.anchor_trim=trunk"])


@pytest.mark.parametrize("config", ["sglang_qwen3_8b", "vllm_qwen3_8b_anchored"])
def test_config_refuses_anchor_trim_for_eagle(config):
    with pytest.raises(ValueError, match="only supported for DFlash, DFlash2 and DSpark"):
        resolve_and_validate_config(f"configs/{config}.yaml", ["training.anchor_trim=head"])


@pytest.mark.parametrize("kind", ["dflash", "dflash2", "dspark"])
def test_trimming_keeps_the_moe_load_and_output(kind):
    moe = dict(enable_moe=True, n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
    batch, used = _batch((40, 9)), 40 + 9
    results = {}
    for mode in ("none", "head", "both"):
        model = _model(kind, mode, **moe).train()
        layers = model.draft_model.layers
        for layer in layers:
            torch.nn.init.normal_(layer.mlp.experts.w2_weight, std=0.1)
        out, _, _ = _step(model, batch)
        loads = torch.stack([layer.mlp.gate.load for layer in layers])
        assert (loads.sum(-1) == used * BLOCK * 2).all()
        results[mode] = out[-1][0], loads
    for loss, loads in results.values():
        assert torch.equal(loads, results["none"][1])
        torch.testing.assert_close(loss, results["none"][0], rtol=1e-4, atol=0)
