# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The V4.1 draft in the main trainer, on CPU ranks and with the settings of the example."""

import json
import math
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from tests.deepseek_v41.fixtures import full, load_draft, tiny_config, write_snapshot
from tests.mooncake_cpu_stubs import pytest_configure as install_mooncake_stubs
from tools import convert_to_hf
from tools.convert_to_hf import _convert_fsdp_to_hf
from torchspec.config import preflight, resolve_and_validate_config
from torchspec.config.preflight import validate_collapse_limits
from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.data.utils import DataCollatorWithPadding, pack_loss_mask, serialize_packed_loss_mask
from torchspec.models.deepseek_v41.config import _HF_NAMES, DeepseekV41DSparkConfig
from torchspec.models.deepseek_v41.model import V41Linear, V41RoutedExperts
from torchspec.models.draft.auto import AutoDraftModelConfig
from torchspec.models.draft.dspark import DSparkConfig
from torchspec.models.draft.moe import routed_expert_parameters
from torchspec.offline.dataset import OfflineDataset

try:
    import mooncake.store  # noqa: F401
except ImportError:  # A machine without CUDA.
    install_mooncake_stubs()

from torchspec.offline import generate  # noqa: E402
from torchspec.training import checkpoint  # noqa: E402
from torchspec.training import trainer as base_trainer  # noqa: E402
from torchspec.training.data_fetcher import PrefetchedDataFetcher  # noqa: E402
from torchspec.training.deepseek_v41_trainer import DeepseekV41DSparkTrainer  # noqa: E402
from torchspec.training.trainer_actor import _trainer_class_for_config  # noqa: E402
from torchspec.utils import distributed  # noqa: E402

EXAMPLE = Path(__file__).parents[2] / "examples" / "deepseek-v41-dspark"
SHAPE = tiny_config(compute_dtype="bfloat16")
DRAFT = {
    "architectures": ["DeepseekV41DSparkModel"],
    "hidden_size": SHAPE.hidden_size,
    "num_hidden_layers": SHAPE.num_layers,
    "num_attention_heads": SHAPE.num_heads,
    "target_num_hidden_layers": SHAPE.target_num_layers,
    "mask_token_id": SHAPE.noise_token_id,
    "target_layer_ids": [2, 3, 4],
    **{
        name: getattr(SHAPE, name)
        for name in (
            "head_dim",
            "rope_head_dim",
            "q_lora_rank",
            "o_lora_rank",
            "o_groups",
            "moe_inter_dim",
            "n_routed_experts",
            "vocab_size",
            "markov_rank",
            "window_size",
        )
    },
}
LENGTHS = [200, 90, 120, 80]  # Of the conversations of one update.


def _sample(number: int, length: int) -> dict:
    """What ``torchspec.offline.generate`` saves. The second half is supervised."""
    g = torch.Generator().manual_seed(number)
    features = SHAPE.n_target_features * SHAPE.hidden_size
    return {
        "input_ids": torch.randint(0, SHAPE.vocab_size, (1, length), generator=g),
        "hidden_states": torch.randn(1, length, features, generator=g).bfloat16(),
        "last_hidden_states": torch.randn(1, length, SHAPE.hidden_size, generator=g).bfloat16(),
        "loss_mask": (torch.arange(length) >= length // 2).long()[None],
    }


def _write_inputs(root: Path) -> None:
    write_snapshot(SHAPE, root / "snapshot")
    text = {hf_name: getattr(SHAPE, field) for field, hf_name in _HF_NAMES.items()}
    text |= {"scoring_func": "sqrtsoftplus", "n_shared_experts": 1}
    (root / "snapshot" / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "text_config": text, "vision_config": {}})
    )
    (root / "draft.json").write_text(json.dumps(DRAFT))
    dataset = OfflineDataset(
        root / "data",
        create=True,
        last_hidden_states_prenorm=True,
        capture={
            "target_model_path": str(root / "snapshot"),
            "aux_hidden_states_layers": DRAFT["target_layer_ids"],
            "engine": {"type": "vllm", "layer_limit": SHAPE.target_num_layers - 1},
        },
    )
    for number, length in enumerate(LENGTHS):
        sample = _sample(number, length)
        mask = serialize_packed_loss_mask(pack_loss_mask(sample.pop("loss_mask")[0]))
        dataset.append("train", data_id=str(number), tensors=sample, packed_loss_mask=mask)
    for number in range(16):  # One for each GPU of the example.
        sample = _sample(1000 + number, 20)
        mask = serialize_packed_loss_mask(pack_loss_mask(sample.pop("loss_mask")[0]))
        dataset.append("eval", data_id=f"eval-{number}", tensors=sample, packed_loss_mask=mask)
    dataset.close()


def _args(root: Path, *overrides: str):
    settings = [
        f"model.target_model_path={root / 'snapshot'}",
        f"model.draft_model_config={root / 'draft.json'}",
        "dataset.train_data_path=example-org/train",
        "dataset.eval_data_path=example-org/eval",
        "inference.inference_engine_type=offline",
        f"inference.offline.data_path={root / 'data'}",
        f"inference.aux_hidden_states_layers={DRAFT['target_layer_ids']}",
        "training.dspark_num_anchors=8",
        "debug.enable_perf_metrics=false",
        f"output_dir={root / 'run'}",
        *overrides,
    ]
    _, args, _ = resolve_and_validate_config(str(EXAMPLE / "config.yaml"), settings)
    return args


def _cpu(stack: ExitStack) -> None:
    """Let the trainer, which is made for GPUs, run on the CPU."""

    def cpu_mesh(_, *args, **kwargs):
        return init_device_mesh("cpu", *args, **kwargs)

    for patch in (
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
        mock.patch.object(torch.cuda, "Event"),
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch.object(torch.cuda, "get_rng_state_all", return_value=[]),
        mock.patch.object(base_trainer, "init_device_mesh", cpu_mesh),
        mock.patch.object(base_trainer, "get_assistant_token_ids", return_value=(None, None, 0)),
    ):
        stack.enter_context(patch)


def _trainer(args, *, steps: int = 4) -> DeepseekV41DSparkTrainer:
    args.lr_total_steps = steps
    args.warmup_ratio = 0  # Otherwise the first update has a learning rate of 0.
    config = AutoDraftModelConfig.from_file(args.draft_model_config)
    assert _trainer_class_for_config(config) is DeepseekV41DSparkTrainer
    trainer = DeepseekV41DSparkTrainer(args)
    trainer.init_model(config, args.target_model_path)
    collator = DataCollatorWithPadding()
    trainer._eval_collator = collator
    trainer._eval_cache = [_sample(10 + trainer.dp_rank, 100)]
    return trainer


def _update(trainer, step: int) -> dict:
    """One update on the conversations of this rank."""
    world, rank = trainer.dp_size, trainer.dp_rank
    samples = [_sample(100 * step + n, length) for n, length in enumerate(LENGTHS)][rank::world]
    trainer.data_fetcher = [trainer._eval_collator([sample]) for sample in samples]
    return trainer._train_core_from_queue(step=step, num_batches=len(samples))


def _state(trainer) -> dict[str, torch.Tensor]:
    state = {}
    for name, p in trainer.draft_model.named_parameters():
        state[name] = full(p.detach()).clone()
        for key, value in trainer.optimizer.optimizer.state.get(p, {}).items():
            state[f"{name}.{key}"] = full(value).clone()
    return state


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs")
    _write_inputs(root)
    return root


@pytest.fixture
def cpu(tmp_path):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    with ExitStack() as stack:
        _cpu(stack)
        stack.enter_context(mock.patch.object(distributed, "GLOO_GROUP", None))
        distributed.init_gloo_group()
        yield
    dist.destroy_process_group()


def test_the_example_config_is_the_released_draft():
    config = AutoDraftModelConfig.from_file(str(EXAMPLE / "draft.json"))
    assert config.shape == DeepseekV41DSparkConfig()
    assert config.to_dict()["n_routed_experts"] == 128


def test_settings_that_the_trainer_does_not_support_are_refused(inputs):
    args = _args(inputs)
    assert args.global_batch_size == 64 and args.last_hidden_states_prenorm
    with pytest.raises(ValueError, match="training.fsdp_strategy='FULL_SHARD' .got 'REPLICATE'"):
        _args(inputs, "training.fsdp_strategy=REPLICATE")
    with pytest.raises(ValueError, match="training.micro_batch_size=1 .got 2"):
        _args(inputs, "training.micro_batch_size=2")
    with pytest.raises(ValueError, match="dataset.eval_micro_batch_size=1 .got 2"):
        _args(inputs, "dataset.eval_micro_batch_size=2")
    with pytest.raises(ValueError, match="Only inference.inference_engine_type=vllm"):
        _args(inputs, "inference.inference_engine_type=sgl")
    without_teacher = [
        f"training.{name}_alpha=0" for name in ("dspark_l1_loss", "dspark_confidence_head")
    ]
    with pytest.raises(ValueError, match="inference.store_last_hidden_states=True .got False"):
        _args(inputs, "inference.store_last_hidden_states=false", *without_teacher)
    with pytest.raises(FileNotFoundError, match="target_model_path is not a directory: /missing"):
        _args(inputs, "model.target_model_path=/missing")


@pytest.mark.parametrize(
    "setting, message",
    [
        ("inference.inference_engine_type=sgl", "Only inference.inference_engine_type=vllm"),
        ("inference.last_hidden_states_prenorm=false", "last_hidden_states_prenorm=True"),
        ("inference.vllm.pp_size=2", "pp_size=1 .got 2"),
        ("model.draft_model_config={other}", "does not match the draft config"),
    ],
)
def test_the_capture_refuses_a_wrong_setting_before_it_starts(inputs, tmp_path, setting, message):
    other = tmp_path / "draft.json"
    other.write_text(json.dumps(DRAFT | {"route_scale": 2.0}))
    settings = [
        f"model.target_model_path={inputs / 'snapshot'}",
        f"model.draft_model_config={inputs / 'draft.json'}",
        "dataset.train_data_path=train.jsonl",
        f"inference.aux_hidden_states_layers={DRAFT['target_layer_ids']}",
        setting.format(other=other),
    ]
    args = config_to_flat_args(load_config(str(EXAMPLE / "config.yaml"), cli_args=settings))
    with pytest.raises(ValueError, match=message):
        generate.materialize(args, str(tmp_path / "data"))
    assert not (tmp_path / "data").exists()


def test_a_limit_that_the_evaluation_cannot_check_is_refused(inputs):
    # A replay evaluates on the capture, whatever the path is. It has 16 eval samples.
    _args(inputs, "dataset.eval_data_path=null")
    with pytest.raises(
        ValueError, match="each of the 20 data-parallel ranks, but the capture has 16"
    ):
        _args(inputs, "training.training_num_nodes=5")
    with pytest.raises(ValueError, match="max_accept_len_drop must be 0"):
        _args(inputs, "training.training_num_nodes=5", "training.max_accept_len_drop=-1")
    with mock.patch.object(
        preflight, "open_training_dataset", wraps=preflight.open_training_dataset
    ) as opened:
        args = _args(inputs)
    assert opened.call_count == 1  # A scan of a large capture is slow.
    # With sequence parallelism there are fewer data-parallel ranks than GPUs.
    args.training_num_nodes, args.dp_size = 8, 16
    preflight.validate_offline_dataset_config(args)
    live = "inference.inference_engine_type=vllm"
    with pytest.raises(ValueError, match="max_accept_len_drop needs dataset.eval_data_path"):
        _args(inputs, live, "dataset.eval_data_path=null")
    with pytest.raises(ValueError, match="max_expert_share must be 0"):
        _args(inputs, "training.max_expert_share=-1")
    args = _args(inputs)
    with pytest.raises(ValueError, match="only for the DeepSeek V4.1 draft"):
        validate_collapse_limits(args, DSparkConfig())
    args.max_expert_share = 0
    validate_collapse_limits(args, DSparkConfig())
    with pytest.raises(ValueError, match="only for DFlash, DFlash2 and DSpark"):
        validate_collapse_limits(args, None)


def test_updates_train_every_weight_and_keep_the_scales(inputs, cpu):
    trainer = _trainer(_args(inputs), steps=6)
    before = _state(trainer)
    before_eval = trainer.eval_from_cache()
    metrics = [_update(trainer, step) for step in range(5)]
    after = _state(trainer)
    assert [name for name in before if torch.equal(before[name], after[name])] == []
    assert trainer.eval_from_cache()["eval/avg_loss"] != before_eval["eval/avg_loss"]
    assert all(math.isfinite(m["train/avg_loss"]) and m["train/grad_norm"] > 0 for m in metrics)
    assert 1 <= before_eval["eval/accept_len"] <= 6
    # Three of eight experts for each token.
    assert 1 / 8 <= before_eval["eval/max_expert_share_2"] <= 1 / 3

    rates = [group["lr"] for group in trainer.optimizer.optimizer.param_groups]
    assert rates[1] == pytest.approx(10 * rates[0]) and rates[0] > 0
    moe = trainer.optimizer.optimizer.param_groups[1]["params"]
    assert {id(p) for p in moe} == {id(p) for p in routed_expert_parameters(trainer.draft_model)}
    # The FP32 weights are their own masters.
    assert all(
        a is b
        for a, b in zip(trainer.optimizer.fp32_params, trainer.optimizer.model_params, strict=True)
    )
    # An update leaves no weight outside of the range of its scale, where it has no gradient.
    trainer._constrain_weights()
    for name, p in trainer.draft_model.named_parameters():
        assert torch.equal(full(p.detach()), after[name]), name
    linear = trainer.draft_model.first.main_proj
    with torch.no_grad():
        linear.weight.mul_(1000)
    trainer._constrain_weights()
    assert linear.weight.abs().max() <= 448 * torch.exp2(linear.scales.max().float() - 127)


def test_the_gradient_is_that_of_the_mean_loss_of_the_update(inputs, cpu):
    trainer = _trainer(_args(inputs))
    samples = [trainer._eval_collator([_sample(n, length)]) for n, length in enumerate(LENGTHS)]
    trainer.data_fetcher = samples
    parameters = dict(trainer.draft_model.named_parameters())
    seen = {}

    def step():
        seen.update({name: full(p.grad).clone() for name, p in parameters.items()})
        return torch.zeros(())

    packs = []
    real_forward = trainer._forward

    def forward(pack):
        packs.append(pack)
        return real_forward(pack)

    with (
        mock.patch.object(trainer.optimizer, "step", step),
        mock.patch.object(trainer, "_forward", forward),
    ):
        trainer._train_core_from_queue(step=0, num_batches=len(samples))
    for p in parameters.values():
        p.grad = None
    weight = 0
    for pack in packs:
        loss, pack_weight = real_forward(pack)[-1]
        loss.backward()
        weight = weight + pack_weight
    assert len(packs) > len(samples) and weight > 0
    for name, p in parameters.items():
        torch.testing.assert_close(
            seen[name], full(p.grad) / weight, rtol=1e-3, atol=1e-6, msg=name
        )


def test_a_forward_uses_the_exported_weights_and_gathers_some_in_fp32(inputs, cpu):
    trainer = _trainer(_args(inputs))
    draft = trainer.draft_model
    quantized = [m for m in draft.modules() if isinstance(m, (V41Linear, V41RoutedExperts))]
    assert quantized and all(m.fake_quant for m in quantized)

    in_units = {name for unit in draft.fsdp_units() for name in _names(draft, unit)}
    fp32 = {name for unit in draft.fp32_units() for name in _names(draft, unit)}
    fp32 |= {name for name, _ in draft.named_parameters()} - in_units
    dtypes = {}

    def record(module, _):
        for name, p in module.named_parameters():
            if not hasattr(p, "full_tensor"):  # FSDP has gathered it.
                dtypes[f"{prefixes[module]}{name}"] = p.dtype

    prefixes = {module: f"{name}." if name else "" for name, module in draft.named_modules()}
    hooks = [m.register_forward_pre_hook(record) for m in [draft, *draft.fsdp_units()]]
    trainer.eval_from_cache()
    for hook in hooks:
        hook.remove()
    expected = {
        name: torch.float32 if name in fp32 else torch.bfloat16
        for name, _ in draft.named_parameters()
    }
    assert dtypes == expected and len(set(expected.values())) == 2


def _names(draft, unit) -> list[str]:
    inside = {id(p) for p in unit.parameters()}
    nested = [m for m in draft.fsdp_units() if m is not unit and m in set(unit.modules())]
    inside -= {id(p) for m in nested for p in m.parameters()}
    return [name for name, p in draft.named_parameters() if id(p) in inside]


def test_anchors_move_between_updates_but_not_between_evaluations(inputs, cpu):
    trainer = _trainer(_args(inputs), steps=8)
    offsets = []
    real_packs = trainer._packs

    def packs(batch, offset):
        offsets.append(offset)
        return real_packs(batch, offset)

    with mock.patch.object(trainer, "_packs", packs):
        for step in range(4):
            _update(trainer, step)
        by_step = [tuple(offsets[i : i + len(LENGTHS)]) for i in range(0, 4 * len(LENGTHS), 4)]
        assert len(set(by_step)) == 4  # No two updates choose the same anchors.
        assert set(offsets) <= set(range(SHAPE.block_size)) and len(set(offsets)) > 1
        offsets.clear()
        trainer.eval_from_cache()
        assert offsets == [0]


def test_a_pack_has_the_captured_states_of_its_positions(inputs, cpu):
    trainer = _trainer(_args(inputs))
    batch = trainer._eval_collator([_sample(3, 200)])
    for pack in trainer._packs(batch, offset=0):
        at = pack["positions"][0]
        for name in ("input_ids", "hidden_states", "last_hidden_states", "loss_mask"):
            assert torch.equal(pack[name], batch[name][:, at]), name


def test_splitting_a_conversation_does_not_change_its_score(inputs, cpu):
    trainer = _trainer(_args(inputs))
    batch = trainer._eval_collator([_sample(10, 300)])
    split = trainer.eval_from_cache()
    assert len(trainer._packs(batch, offset=0)) == 4  # 30 anchors, up to 8 in each.
    contexts = [pack["input_ids"].shape[1] for pack in trainer._packs(batch, offset=0)]
    assert max(contexts) < 70  # A forward leaves out what its anchors do not see.
    trainer.num_anchors = 2048
    assert len(trainer._packs(batch, offset=0)) == 1
    whole = trainer.eval_from_cache()
    assert split["eval/avg_loss"] == pytest.approx(whole["eval/avg_loss"], rel=1e-3)
    assert split["eval/accept_len"] == whole["eval/accept_len"]


def test_a_conversation_without_supervised_tokens_adds_nothing(inputs, cpu):
    empty = _sample(5, 60)
    empty["loss_mask"].zero_()
    states = []
    for samples in ([_sample(1, 90)], [_sample(1, 90), empty]):
        trainer = _trainer(_args(inputs))
        trainer.data_fetcher = [trainer._eval_collator([sample]) for sample in samples]
        metrics = trainer._train_core_from_queue(step=0, num_batches=len(samples))
        assert metrics["train/grad_norm"] > 0
        states.append(_state(trainer))
    for name, value in states[0].items():
        torch.testing.assert_close(states[1][name], value, rtol=1e-5, atol=1e-7, msg=name)


def test_an_update_without_supervised_tokens_still_has_gradients(inputs, cpu):
    trainer = _trainer(_args(inputs))
    empty = _sample(5, 60)
    empty["loss_mask"].zero_()
    trainer.data_fetcher = [trainer._eval_collator([empty])]
    before = {name: full(p.detach()).clone() for name, p in trainer.draft_model.named_parameters()}
    backward = mock.patch.object(trainer, "_backward", wraps=trainer._backward)
    with backward as calls:
        metrics = trainer._train_core_from_queue(step=0, num_batches=1)
    assert calls.call_count == 1  # Without gradients, the norm is on the CPU and NCCL fails.
    assert metrics["train/grad_norm"] == 0
    for name, p in trainer.draft_model.named_parameters():
        assert torch.equal(before[name], full(p.detach())), name


def test_no_loss_decay_weighs_all_positions_the_same(inputs, cpu):
    trainer = _trainer(_args(inputs, "training.dspark_loss_decay_gamma=0"))
    before = _state(trainer)
    assert torch.isfinite(torch.tensor(_update(trainer, 0)["train/grad_norm"]))
    assert any(not torch.equal(before[name], value) for name, value in _state(trainer).items())


def test_a_resumed_run_ends_in_the_same_state(inputs, cpu, tmp_path):
    args = _args(inputs, f"output_dir={tmp_path / 'run'}")
    whole = _trainer(args)
    for step in range(2):
        _update(whole, step)
    whole.save_model(2)
    args.load_path = args.checkpoint_dir
    resumed = _trainer(args)
    assert resumed.global_step == 2
    for step in (2, 3):
        _update(whole, step)
        _update(resumed, step)
    expected, got = _state(whole), _state(resumed)
    assert expected.keys() == got.keys()
    assert [name for name in expected if not torch.equal(expected[name], got[name])] == []


def test_the_export_has_the_trained_weights(inputs, cpu, tmp_path):
    trainer = _trainer(_args(inputs, f"output_dir={tmp_path / 'run'}"))
    _update(trainer, 0)
    trainer.save_model(0)
    convert = dict(
        config_path=str(inputs / "draft.json"),
        input_dir=str(tmp_path / "run" / "checkpoints" / "iter_0000001" / "model"),
        output_dir=str(tmp_path / "export"),
    )
    with pytest.raises(ValueError, match="needs --target-model-path"):
        _convert_fsdp_to_hf(**convert)
    _convert_fsdp_to_hf(**convert, target_model_path=str(inputs / "snapshot"))
    with (
        mock.patch.object(convert_to_hf, "_load_fsdp_state_dict") as load,
        pytest.raises(ValueError, match="already exists"),
    ):
        _convert_fsdp_to_hf(**convert, target_model_path=str(inputs / "snapshot"))
    load.assert_not_called()
    exported = load_draft(SHAPE, tmp_path / "export")
    released = load_draft(SHAPE, inputs / "snapshot")
    assert not torch.equal(exported.layers[0].ffn.experts.w1, released.layers[0].ffn.experts.w1)
    norm = _state(trainer)["layers.1.attn_norm.weight"]
    assert torch.equal(exported.layers[1].attn_norm.weight, norm.bfloat16().float())

    # An export is a checkpoint to train from, and scores like the weights it was made from.
    args = _args(inputs, f"model.target_model_path={tmp_path / 'export'}")
    again = _trainer(args).eval_from_cache()
    assert again["eval/avg_loss"] == pytest.approx(
        trainer.eval_from_cache()["eval/avg_loss"], rel=0.02
    )


def _limits(trainer) -> dict[str, torch.Tensor]:
    """Where an update leaves weights that went far out of the range of their scales."""
    names = [
        f"{module_name}.{name}"
        for module_name, module in trainer.draft_model.named_modules()
        if isinstance(module, (V41Linear, V41RoutedExperts))
        for name, _ in module.named_parameters()
    ]  # Not a set: all ranks must gather them in the same order.
    parameters = dict(trainer.draft_model.named_parameters())
    with torch.no_grad():
        for name in names:
            parameters[name].fill_(1e30)
    trainer._constrain_weights()
    return {name: full(parameters[name].detach()).clone() for name in names}


def _train_rank(rank, world_size, root, name):
    dist.init_process_group(
        "gloo", init_method=(root / f"{name}.store").as_uri(), rank=rank, world_size=world_size
    )
    distributed.init_gloo_group()
    with ExitStack() as stack:
        _cpu(stack)
        # The offset depends on the rank, so the two runs would have different anchors.
        stack.enter_context(mock.patch("random.Random.randrange", return_value=0))
        trainer = _trainer(_args(root, f"output_dir={root / name}"))
        trainer._eval_cache = [_sample(10 + n, 60 + 90 * n) for n in range(2)][rank::world_size]
        released = trainer.eval_from_cache()
        metrics = _update(trainer, 0)
        metrics |= trainer.eval_from_cache()
        metrics |= {f"released/{key}": value for key, value in released.items()}
        trainer.save_model(0)
        states = [_state(trainer)]
        if name == "one":  # A checkpoint resumes on another number of ranks.
            trainer.args.load_path = str(root / "two" / "checkpoints")
            checkpoint.finalize_load(trainer, checkpoint.load(trainer))
            states.append(_state(trainer))
        states.append(_limits(trainer))
        if rank == 0:
            torch.save((metrics, *states), root / f"{name}.pt")
    dist.destroy_process_group()


def test_two_ranks_train_like_one(inputs):
    # The rank with the long conversation needs more forwards than the other.
    for name, world_size in (("two", 2), ("one", 1)):
        mp.spawn(_train_rank, args=(world_size, inputs, name), nprocs=world_size)
    two_metrics, two, two_limits = torch.load(inputs / "two.pt")
    one_metrics, one, resumed, one_limits = torch.load(inputs / "one.pt")
    assert one_limits.keys() == two_limits.keys() and one_limits
    for name, limit in one_limits.items():
        assert limit.max() < 1e30 and torch.equal(two_limits[name], limit), name
    for layer in range(SHAPE.num_layers):  # From the same weights, the same choices.
        for metric in (f"max_expert_share_{layer}", f"unused_experts_{layer}"):
            key = f"released/eval/{metric}"
            assert two_metrics[key] == pytest.approx(one_metrics[key], rel=1e-6), key
    for name in one:
        if name.endswith("exp_avg"):  # The gradient. The first AdamW step only keeps its sign.
            torch.testing.assert_close(two[name], one[name], rtol=1e-3, atol=1e-6)
        assert torch.equal(resumed[name], two[name]), name
    for key in ("train/avg_loss", "train/supervised_tokens", "train/grad_norm", "train/l1_loss"):
        assert two_metrics[key] == pytest.approx(one_metrics[key], rel=1e-3), key
    # The weights differ by the rounding of the first step.
    for key in ("eval/avg_loss", "eval/accept_len", "eval/max_expert_share_0"):
        assert two_metrics[key] == pytest.approx(one_metrics[key], rel=0.05), key


@pytest.mark.parametrize("deferred", [False, True])
def test_a_step_reports_the_learning_rate_that_it_used(inputs, cpu, deferred):
    trainer = _trainer(_args(inputs))
    assert trainer.checkpoint_source == f"{trainer.args.target_model_path} (weights only)"
    trainer.lr_scheduler.warmup_steps = 2
    trainer.lr_scheduler.step(0)
    if deferred:  # As Eagle3 does on a GPU.
        trainer._aggregate_metrics = lambda *_, **__: base_trainer.DeferredTrainMetrics(
            cpu_values=torch.ones(1),
            source_values=torch.ones(1),
            ready_event=mock.Mock(),
            metric_step=1,
            finalize_values=lambda values: {"train/avg_loss": values[0]},
        )
    rates = []
    for step in range(2):
        metrics = _update(trainer, step)
        rates.append((metrics.finalize() if deferred else metrics)["train/step_lr"])
    assert rates == [0, trainer.args.learning_rate / 2]


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("available", [0, 1])
def test_a_step_whose_data_ends_early_fails_at_once(inputs, cpu, available, prefetch):
    trainer = _trainer(_args(inputs))
    batches = [trainer._eval_collator([_sample(n, 100)]) for n in range(available)]
    trainer.data_fetcher = PrefetchedDataFetcher(batches) if prefetch else batches
    with pytest.raises(RuntimeError, match=f"ended after {available} of 2 batches of step 1"):
        trainer.train_from_queue(step=0, num_batches=2)
    assert trainer.global_step == 0
