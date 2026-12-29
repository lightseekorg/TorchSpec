"""Tests that a resumed capture continues the one it started as."""

import errno
import io
import json
import os
import stat
from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from torchspec.config.preflight import validate_offline_dataset_config
from torchspec.controller.training_controller import AsyncTrainingController
from torchspec.models.draft.dflash import DFlashConfig
from torchspec.offline.dataset import (
    OfflineDataset,
    capture_settings,
    check_draft_layers,
    check_training_capture,
    input_digest,
)
from torchspec.utils.misc import get_target_num_hidden_layers

STORAGES = pytest.mark.parametrize("storage", ["pt", "segment"])


def _args(**overrides):
    values = {"target_model_path": "/models/org/model", "aux_hidden_states_layers": [1, 2, 3]}
    return Namespace(**{**values, **overrides})


def _open(root, storage, args=None, **kwargs):
    return OfflineDataset(
        root,
        create=True,
        last_hidden_states_prenorm=False,
        storage=storage,
        capture=capture_settings(args or _args()),
        **kwargs,
    )


def _append(dataset, data_id, digest):
    tensors = {"input_ids": torch.arange(4)[None], "hidden_states": torch.zeros(1, 4, 6)}
    dataset.append(
        "train", data_id=data_id, tensors=tensors, packed_loss_mask="2,2", input_digest=digest
    )


@pytest.fixture
def warnings():
    messages = []
    with patch("torchspec.offline.dataset.logger") as logger:
        logger.warning.side_effect = lambda message, *args: messages.append(message % args)
        yield messages


@STORAGES
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("target_model_path", "/models/org/other"),
        ("aux_hidden_states_layers", [1, 2, 4]),
        ("store_last_hidden_states", False),
    ],
)
def test_resume_refuses_other_capture_settings(tmp_path, storage, name, value):
    _open(tmp_path, storage).close()
    with pytest.raises(
        ValueError, match="no saved samples yet.*deletes everything in that directory"
    ):
        _open(tmp_path, storage, _args(**{name: value}))

    dataset = _open(tmp_path, storage)
    _append(dataset, "a", "digest-a")
    dataset.close()
    with pytest.raises(ValueError, match=f"captured with other settings: {name} was"):
        _open(tmp_path, storage, _args(**{name: value}))
    _open(tmp_path, storage).close()
    _open(tmp_path, storage, _args(**{name: value}), overwrite=True).close()


@STORAGES
@pytest.mark.parametrize("deleted", ["dataset.json", "shard_plan.json"])
def test_an_interrupted_overwrite_leaves_no_old_samples(tmp_path, storage, deleted):
    root = tmp_path / "data"
    dataset = _open(root, storage)
    _append(dataset, "a", "digest-a")
    dataset.close()
    (root / "shard_plan.json").touch()

    def interrupted(*_args):
        # Files are deleted in no fixed order, so either one can be gone at this point.
        (root / deleted).unlink(missing_ok=True)
        raise OSError("interrupted")

    with patch("torchspec.offline.segment_store.shutil.rmtree", interrupted):
        with pytest.raises(OSError, match="interrupted"):
            _open(root, storage, overwrite=True)

    if deleted != "dataset.json" and (root / "dataset.json").exists():
        assert OfflineDataset(root).count("train") == 0
    else:
        dataset = _open(root, storage, _args(target_model_path="org/other"))
        assert dataset.count("train") == 0
        dataset.close()


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOTSUP, errno.EIO])
@STORAGES
def test_a_capture_needs_no_directory_sync_on_mounts_without_it(tmp_path, storage, code):
    dataset = _open(tmp_path, storage)
    _append(dataset, "a", "digest-a")
    dataset.close()
    real = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(code, "sync")
        real(fd)

    with (
        patch("torchspec.offline.segment_store.os.fsync", fsync),
        patch("torchspec.offline.segment_store.logger") as logger,
    ):
        if code == errno.EIO:
            with pytest.raises(OSError, match="sync"):
                _open(tmp_path, storage, overwrite=True)
            return
        dataset = _open(tmp_path, storage, overwrite=True)
        assert dataset.count("train") == 0
        _append(dataset, "b", "digest-b")
        dataset.close()
    assert OfflineDataset(tmp_path).ids("train") == {"b"}
    messages = [call.args[0] for call in logger.warning.call_args_list]
    assert ["cannot sync directories" in text for text in messages] == [True] * (
        storage == "segment"
    )


@patch("torchspec.offline.dataset.get_target_num_hidden_layers", lambda _args: 36)
@STORAGES
def test_resume_warns_about_other_engine_options(tmp_path, storage, warnings):
    def args(tokenizer):
        extra = OmegaConf.create({"tokenizer": tokenizer, "hf_token": "secret-value"})
        return _args(inference_engine_type="sgl", sglang_extra_args=extra)

    dataset = _open(tmp_path, storage, args("one"))
    _append(dataset, "a", "digest-a")
    dataset.close()
    _open(tmp_path, storage, args("one")).close()
    assert warnings == []
    assert "secret-value" not in (tmp_path / "dataset.json").read_text()
    _open(tmp_path, storage, args("two")).close()
    assert "settings: tokenizer. Make sure" in warnings.pop()
    _open(tmp_path, storage, _args(inference_engine_type="hf")).close()
    assert "engine (sgl before, hf now), hf_token, tokenizer" in warnings.pop()


@STORAGES
def test_resume_compares_the_input_of_saved_samples(tmp_path, storage, warnings):
    dataset = _open(tmp_path, storage)
    _append(dataset, "a", "digest-a")
    _append(dataset, "b", "digest-b")
    dataset.close()

    resumed = _open(tmp_path, storage)
    # A dataset may grow between runs.
    same = {"a": "digest-a", "b": "digest-b"}
    resumed.check_inputs({"train": {**same, "c": "digest-c"}, "eval": {}})
    assert warnings == []
    with pytest.raises(ValueError, match="1 samples .* for example 'b'"):
        resumed.check_inputs({"train": {**same, "b": "changed"}, "eval": {}})
    resumed.check_inputs({"train": {**same, "b": "changed"}, "eval": {}}, allow_changed=True)
    assert "'b'" in warnings.pop() and warnings == []
    # Both have 4 tokens.
    resumed.check_inputs({"train": same, "eval": {}}, max_seq_length=4)
    assert warnings == []
    with pytest.raises(ValueError, match="2 samples .* longer than max_seq_length"):
        resumed.check_inputs({"train": same, "eval": {}}, max_seq_length=3)
    # Training also reads the samples that are not in this run's data.
    with pytest.raises(ValueError, match="2 samples .* longer than max_seq_length"):
        resumed.check_inputs({"train": {"a": "digest-a"}, "eval": {}}, max_seq_length=3)
    resumed.check_inputs({"train": {"a": "digest-a"}, "eval": {}})
    assert "1 samples" in warnings[0] and "draft vocabulary" in warnings.pop()
    # Media without a stable encoding has no digest to compare.
    resumed.check_inputs({"train": {**same, "b": None}, "eval": {}})
    assert "1 samples" in warnings[0] and "cannot check" in warnings.pop()


@STORAGES
def test_a_capture_without_identity_resumes_with_warnings(tmp_path, storage, warnings):
    dataset = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=False, storage=storage
    )
    _append(dataset, "a", None)
    dataset.close()

    resumed = _open(tmp_path, storage)
    resumed.check_inputs({"train": {"a": "digest"}, "eval": {}})
    resumed.close()

    assert "does not record which model" in warnings[0]
    assert "have no digest to compare" in warnings[1]
    assert check_training_capture(resumed, _args(target_model_path="other")) == []


def test_training_checks_layers_and_warns_about_another_model_path(tmp_path):
    dataset = _open(tmp_path, "pt")

    assert check_training_capture(dataset, _args()) == []
    # A config that names no layers accepts whichever ones were captured.
    assert check_training_capture(dataset, _args(aux_hidden_states_layers=None)) == []
    (warning,) = check_training_capture(dataset, _args(target_model_path="/models/model"))
    assert "'/models/org/model'" in warning and "'/models/model'" in warning
    with pytest.raises(ValueError, match=r"layers \[1, 2, 3\], but"):
        check_training_capture(dataset, _args(aux_hidden_states_layers=[1, 2]))


def test_a_capture_with_default_layers_records_the_layers_it_captured(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 32}))
    capture = _args(target_model_path=str(model), aux_hidden_states_layers=None)
    dataset = _open(tmp_path / "data", "pt", capture)

    training = {"target_model_path": str(model)}
    assert (
        check_training_capture(dataset, _args(**training, aux_hidden_states_layers=[1, 15, 28]))
        == []
    )
    with pytest.raises(ValueError, match=r"layers \[1, 15, 28\], but training expects"):
        check_training_capture(dataset, _args(**training, aux_hidden_states_layers=[2, 15, 28]))


def test_default_layers_need_a_readable_target_config(tmp_path):
    args = _args(target_model_path=str(tmp_path / "mistyped"), aux_hidden_states_layers=None)
    with pytest.raises(ValueError, match="mistyped.*could not be read from its config"):
        capture_settings(args)


@pytest.mark.parametrize(
    ("config", "layers"),
    [
        # The text model leaves its 32 layers to the class default.
        ({"model_type": "llava", "text_config": {"model_type": "llama"}}, [1, 15, 28]),
        ({"model_type": "gpt2", "n_layer": 12}, [1, 5, 8]),
    ],
)
def test_default_layers_of_a_config_without_a_literal_depth(tmp_path, config, layers):
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = _args(target_model_path=str(tmp_path), aux_hidden_states_layers=None)
    assert capture_settings(args)["aux_hidden_states_layers"] == layers


@pytest.mark.parametrize("has_depth", [True, False])
def test_default_layers_never_run_untrusted_config_code(tmp_path, has_depth):
    marker = tmp_path / "ran"
    (tmp_path / "configuration_custom.py").write_text(f"open({str(marker)!r}, 'w')\n")
    config = {"model_type": "custom"}
    if has_depth:
        config["num_hidden_layers"] = 32
    config["auto_map"] = {"AutoConfig": "configuration_custom.CustomConfig"}
    (tmp_path / "config.json").write_text(json.dumps(config))

    args = _args(target_model_path=str(tmp_path), aux_hidden_states_layers=None)
    if has_depth:
        assert capture_settings(args)["aux_hidden_states_layers"] == [1, 15, 28]
    else:
        with pytest.raises(ValueError, match="could not be read from its config"):
            capture_settings(args)
    assert not marker.exists()


@pytest.mark.parametrize("engine", ["vllm", "sgl"])
def test_training_accepts_the_layers_its_own_capture_config_names(tmp_path, engine):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    layers = [1, 17, 32, 35]  # 35 is the final layer.
    args = _args(
        target_model_path=str(model), aux_hidden_states_layers=layers, inference_engine_type=engine
    )
    dataset = _open(tmp_path / "data", "pt", args)

    # Training runs without the capture engine, and may not have the target config.
    training = {"target_model_path": str(model), "inference_engine_type": "offline"}
    assert check_training_capture(dataset, _args(aux_hidden_states_layers=layers, **training)) == []
    # vLLM saves layer 35 apart, so the captured tensors match either list.
    without_final = _args(aux_hidden_states_layers=layers[:-1], **training)
    if engine == "vllm":
        assert check_training_capture(dataset, without_final) == []
    else:
        with pytest.raises(ValueError, match="training expects layers"):
            check_training_capture(dataset, without_final)
    for other in ([1, 17], [1, 17, 31, 35], [35]):
        with pytest.raises(ValueError, match="training expects layers"):
            check_training_capture(dataset, _args(aux_hidden_states_layers=other, **training))


@STORAGES
@pytest.mark.parametrize(("before", "now"), [("vllm", "sgl"), ("sgl", "vllm")])
def test_resume_refuses_an_engine_that_saves_other_layers(tmp_path, storage, before, now, warnings):
    model, data = tmp_path / "model", tmp_path / "data"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))

    def args(engine, layers):
        return _args(
            target_model_path=str(model),
            aux_hidden_states_layers=layers,
            inference_engine_type=engine,
        )

    layers = [1, 17, 32, 35]  # vLLM saves 35, the final layer, apart.
    dataset = _open(data, storage, args(before, layers))
    _append(dataset, "a", "digest-a")
    dataset.close()
    with pytest.raises(ValueError, match=f"{before} saved layers .* and {now} saves"):
        _open(data, storage, args(now, layers))
    _open(data, storage, args(before, layers)).close()
    assert warnings == []

    # Without the final layer, both engines save the same ones.
    _open(tmp_path / "same", storage, args(before, layers[:-1])).close()
    _open(tmp_path / "same", storage, args(now, layers[:-1])).close()
    assert "engine" in warnings.pop()


def test_a_dflash_draft_needs_every_layer_it_names(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    layers = [1, 17, 32, 35]  # vLLM saves 35, the final layer, apart.
    settings = dict(target_model_path=str(tmp_path), draft_model_config_obj=DFlashConfig())
    capture = _args(**settings, aux_hidden_states_layers=layers, inference_engine_type="vllm")
    dataset = _open(tmp_path / "data", "pt", capture)

    training = _args(**settings, aux_hidden_states_layers=layers)
    with pytest.raises(ValueError, match=r"layers \[1, 17, 32\], but training expects"):
        check_training_capture(dataset, training)
    training.aux_hidden_states_layers = layers[:-1]
    assert check_training_capture(dataset, training) == []


@STORAGES
def test_resume_accepts_another_list_that_saves_the_same_layers(tmp_path, storage):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=[1, 17, 32, 35],
        inference_engine_type="vllm",
    )
    # The first captures with settings recorded the saved layers, and no final layer.
    older = capture_settings(args)
    older["aux_hidden_states_layers"] = [1, 17, 32]
    del older["engine"]["layer_limit"]
    data = tmp_path / "data"
    dataset = OfflineDataset(
        data, create=True, last_hidden_states_prenorm=False, storage=storage, capture=older
    )
    _append(dataset, "a", "digest-a")
    dataset.close()

    dataset = _open(data, storage, args)
    assert check_training_capture(dataset, args) == []  # Training reads the depth itself.
    dataset.close()
    args.aux_hidden_states_layers = [1, 17, 31, 35]
    with pytest.raises(ValueError, match="aux_hidden_states_layers was"):
        _open(data, storage, args)


@pytest.mark.parametrize(
    "draft",
    [
        {"num_aux_hidden_states": 4},
        {"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 17, 32, 35]}},
    ],
)
def test_an_eagle3_draft_needs_as_many_layers_as_it_takes(tmp_path, draft):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    settings = dict(target_model_path=str(tmp_path), aux_hidden_states_layers=[1, 17, 32, 35])
    dataset = _open(tmp_path / "data", "pt", _args(**settings, inference_engine_type="vllm"))

    # vLLM saves 35, the final layer, apart.
    with pytest.raises(ValueError, match="holds hidden states of 3 layers .* takes 4"):
        check_training_capture(
            dataset, _args(**settings, draft_model_config_obj=Namespace(**draft))
        )
    three = Namespace()  # The default.
    assert check_training_capture(dataset, _args(**settings, draft_model_config_obj=three)) == []

    for last in (35, 36):  # vLLM drops 36, which the target does not have.
        settings["aux_hidden_states_layers"] = [1, 17, last]
        capture = _args(**settings, inference_engine_type="vllm")
        dataset = _open(tmp_path / f"to-{last}", "pt", capture)
        with pytest.raises(ValueError, match="holds hidden states of 2 layers .* takes 3"):
            check_training_capture(dataset, _args(**settings, draft_model_config_obj=three))


@STORAGES
def test_resume_refuses_a_target_whose_depth_changed(tmp_path, storage):
    config, data = tmp_path / "config.json", tmp_path / "data"
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=[1, 17, 32, 35],
        inference_engine_type="vllm",
    )
    config.write_text(json.dumps({"num_hidden_layers": 36}))
    dataset = _open(data, storage, args)
    _append(dataset, "a", "digest-a")
    dataset.close()

    config.write_text(json.dumps({"num_hidden_layers": 40}))  # vLLM now saves 35 with the others.
    with pytest.raises(ValueError, match="had 36 layers and now has 40"):
        _open(data, storage, args)
    config.unlink()
    _open(data, storage, args).close()  # Nothing to compare with.


@pytest.mark.parametrize(
    ("before", "layers", "now", "new_layers"),
    [("hf", [1, 17, 32], "trtllm", [1, 17, 32, -1]), ("sgl", [1, 17, 32], "vllm", [1, 17, 32, 35])],
)
def test_resume_refuses_a_list_that_training_would_refuse(
    tmp_path, before, layers, now, new_layers
):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))

    def args(engine, layers):
        return _args(
            target_model_path=str(tmp_path),
            aux_hidden_states_layers=layers,
            inference_engine_type=engine,
        )

    dataset = _open(tmp_path / "data", "pt", args(before, layers))
    with pytest.raises(ValueError, match="training expects layers"):
        check_training_capture(dataset, args("offline", new_layers))
    with pytest.raises(ValueError, match="aux_hidden_states_layers was"):
        _open(tmp_path / "data", "pt", args(now, new_layers))
    _open(tmp_path / "data", "pt", args(now, layers))


@pytest.mark.parametrize("engine", ["vllm", "trtllm"])
@pytest.mark.parametrize("layers", [[1, 17, 32], [1, 17, 32, 36]])
def test_resume_refuses_another_target_depth(tmp_path, engine, layers):
    def args(engine, layers, depth):
        (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": depth}))
        return _args(
            target_model_path=str(tmp_path),
            aux_hidden_states_layers=layers,
            inference_engine_type=engine,
        )

    _open(tmp_path / "data", "pt", args("vllm", [1, 17, 32], 40))
    with pytest.raises(ValueError, match="had 40 layers and now has 36"):
        _open(tmp_path / "data", "pt", args(engine, layers, 36))
    _open(tmp_path / "data", "pt", args(engine, [1, 17, 32], 40))


@pytest.mark.parametrize(
    ("before", "layers", "now", "new_layers"),
    [
        ("trtllm", [3, 2, 1, -1], "hf", [3, 2, 1]),
        ("hf", [3, 2, 1], "trtllm", [3, 2, 1]),
        ("hf", [17, 1, 32], "sgl", [17, 1, 32]),
        ("hf", [17, 1, 32], "tokenspeed", [17, 1, 32]),
    ],
)
def test_resume_does_not_mix_layer_orders(tmp_path, before, layers, now, new_layers):
    def args(engine, layers):
        return _args(
            target_model_path=str(tmp_path),
            aux_hidden_states_layers=layers,
            inference_engine_type=engine,
        )

    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    _open(tmp_path / "data", "pt", args(before, layers))
    with pytest.raises(ValueError, match="in another order"):
        _open(tmp_path / "data", "pt", args(now, new_layers))
    _open(tmp_path / "data", "pt", args(before, layers))
    _open(tmp_path / "sorted", "pt", args(before, [1, 2, 3]))
    _open(tmp_path / "sorted", "pt", args(now, [1, 2, 3]))


@pytest.mark.parametrize(
    ("before", "now"), [("vllm", "sgl"), ("sgl", "vllm"), ("vllm", "trtllm"), ("trtllm", "hf")]
)
def test_resume_does_not_change_engine_without_the_target_depth(tmp_path, before, now):
    def args(engine):
        return _args(
            target_model_path=str(tmp_path),
            aux_hidden_states_layers=[1, 17, 32, 35],
            inference_engine_type=engine,
        )

    _open(tmp_path / "data", "pt", args(before))
    with pytest.raises(ValueError, match="target depth was not recorded or could not be read"):
        _open(tmp_path / "data", "pt", args(now))
    _open(tmp_path / "data", "pt", args(before))


@pytest.mark.parametrize("error", [ImportError("missing package"), RuntimeError("bad config")])
@pytest.mark.parametrize("local_files_only", [True, False])
def test_training_check_survives_a_failing_config_class(tmp_path, error, local_files_only):
    """Such as validation on a machine without a package that the config code needs."""
    args = _args(target_model_path=str(tmp_path), inference_engine_type="vllm")
    dataset = _open(tmp_path / "data", "pt", args)
    with patch("torchspec.utils.misc.AutoConfig.from_pretrained", side_effect=error):
        (warning,) = check_training_capture(dataset, args, local_files_only=local_files_only)
    assert str(error) in warning


@pytest.mark.parametrize("local_files_only", [True, False])
def test_a_layer_mismatch_names_the_config_error_behind_it(tmp_path, local_files_only):
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=[1, 17, 32, 35],  # vLLM saves 35 apart if it is the final layer.
        inference_engine_type="vllm",
    )
    dataset = _open(tmp_path / "data", "pt", args)
    args.aux_hidden_states_layers = [1, 17, 31]
    error = ImportError("missing package")
    with patch("torchspec.utils.misc.AutoConfig.from_pretrained", side_effect=error):
        with pytest.raises(ValueError, match="training expects layers .*missing package"):
            check_training_capture(dataset, args, local_files_only=local_files_only)


def test_a_layer_mismatch_says_that_the_depth_is_unknown(tmp_path):
    args = _args(
        target_model_path=str(tmp_path / "missing"),
        aux_hidden_states_layers=[1, 17, 32, 35],
        inference_engine_type="vllm",
    )
    dataset = _open(tmp_path / "data", "pt", args)
    args.aux_hidden_states_layers = [1, 17, 32]
    with pytest.raises(ValueError, match="training expects layers .*could not be read"):
        check_training_capture(dataset, args)


@pytest.mark.parametrize(
    ("engine", "layers"),
    [
        ("hf", [0, 35]),
        ("tokenspeed", [0, 35]),
        ("sgl", [-1, 35]),
        ("vllm", [-1, 35, 36]),
        ("trtllm", [-1, 35, 36]),
    ],
)
def test_the_settings_accept_layers_at_the_edge_of_the_model(tmp_path, engine, layers):
    """This only covers the check of the settings. No engine runs here to capture the layers."""
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=layers,
        inference_engine_type=engine,
    )
    assert capture_settings(args)["aux_hidden_states_layers"] == layers


@pytest.mark.parametrize("engine", ["hf", "sgl", "tokenspeed", "vllm", "trtllm"])
def test_a_capture_warns_if_it_cannot_check_the_highest_layer(tmp_path, engine, warnings):
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=[1, 99],
        inference_engine_type=engine,
    )
    capture_settings(args)
    if engine in ("vllm", "trtllm"):  # They drop a layer that is too high.
        assert warnings == []
    else:
        (message,) = warnings
        assert "could not be read" in message and "[1, 99]" in message and engine in message

    warnings.clear()
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 100}))
    capture_settings(args)
    assert warnings == []


def test_target_depth_is_read_below_the_home_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "gpt2").mkdir()
    config = {"model_type": "gpt2", "n_layer": 36}  # No literal num_hidden_layers.
    (tmp_path / "gpt2" / "config.json").write_text(json.dumps(config))
    assert get_target_num_hidden_layers(Namespace(target_model_path="~/gpt2")) == 36
    assert get_target_num_hidden_layers(Namespace(target_model_path=None)) is None


def test_validation_does_not_read_the_target_config_from_the_hub(tmp_path):
    args = _args(
        target_model_path="example-org/not-cached",
        inference_engine_type="vllm",
    )
    allowed = []

    def read(*_args, local_files_only=False, **_kwargs):
        allowed.append(not local_files_only)
        raise OSError("not cached")

    with (
        patch("transformers.PretrainedConfig.get_config_dict", side_effect=read),
        patch("transformers.AutoConfig.from_pretrained", side_effect=read),
    ):
        _open(tmp_path / "data", "pt", args)
        training = {"inference_engine_type": "offline", "offline_data_path": tmp_path / "data"}
        training = Namespace(**{**vars(args), **training})
        allowed.clear()
        validate_offline_dataset_config(training, allow_remote_target_config=False)
        assert allowed == [False, False]
        validate_offline_dataset_config(training)
        assert allowed[2:] == [True, True]


def test_validation_leaves_layers_it_cannot_compare_to_the_launch(tmp_path):
    settings = dict(target_model_path=str(tmp_path), aux_hidden_states_layers=[1, 17, 32])
    dataset = _open(tmp_path / "data", "pt", _args(**settings, inference_engine_type="vllm"))
    settings["aux_hidden_states_layers"] = [1, 17, 32, 35]
    training = _args(**settings, draft_model_config_obj=Namespace())

    (warning,) = check_training_capture(dataset, training, local_files_only=True)
    assert "checked at launch" in warning
    training.aux_hidden_states_layers = [35, 1, 17, 32]
    assert len(check_training_capture(dataset, training, local_files_only=True)) == 1
    # Not the same layers at any depth.
    for other in ([1, 17, 31], [1, 17], [2, 17, 32, 35], [1, 17, 32, 31], [1, 17, 32, -1]):
        training.aux_hidden_states_layers = other
        with pytest.raises(ValueError, match="training expects layers"):
            check_training_capture(dataset, training, local_files_only=True)
    training.aux_hidden_states_layers = [1, 17, 32, 35]
    training.target_model_path = str(tmp_path / "other")
    warnings = check_training_capture(dataset, training, local_files_only=True)
    assert len(warnings) == 2 and "same model" in warnings[1]
    training.target_model_path = str(tmp_path)
    with pytest.raises(ValueError, match="training expects layers"):
        check_training_capture(dataset, training)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    assert check_training_capture(dataset, training, local_files_only=True) == []
    # A DFlash draft needs every layer it names, whatever the depth is.
    (tmp_path / "config.json").unlink()
    training.draft_model_config_obj = DFlashConfig()
    with pytest.raises(ValueError, match="training expects layers"):
        check_training_capture(dataset, training, local_files_only=True)


def test_validation_compares_negative_layers_without_the_target_depth(tmp_path):
    settings = dict(target_model_path=str(tmp_path), aux_hidden_states_layers=[-1])
    dataset = _open(tmp_path / "data", "pt", _args(**settings, inference_engine_type="vllm"))
    settings["aux_hidden_states_layers"] = [-1, 35]
    draft = Namespace(num_aux_hidden_states=1)
    training = _args(**settings, draft_model_config_obj=draft)
    (warning,) = check_training_capture(dataset, training, local_files_only=True)
    assert "checked at launch" in warning


def test_too_few_layers_are_refused_without_the_target_depth(tmp_path):
    settings = dict(target_model_path=str(tmp_path), aux_hidden_states_layers=[1, 17, -1])
    dataset = _open(tmp_path / "data", "pt", _args(**settings, inference_engine_type="trtllm"))
    settings["aux_hidden_states_layers"] = [1, 17]
    training = _args(**settings, draft_model_config_obj=Namespace())
    with pytest.raises(ValueError, match="holds hidden states of 2 layers"):
        check_training_capture(dataset, training)


def test_training_accepts_a_capture_made_without_the_target_depth(tmp_path):
    settings = dict(target_model_path=str(tmp_path), aux_hidden_states_layers=[1, 17, 32, 35])
    dataset = _open(tmp_path / "data", "pt", _args(**settings, inference_engine_type="vllm"))
    training = _args(**settings, draft_model_config_obj=Namespace())

    assert check_training_capture(dataset, training) == []  # Still unknown.
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    assert check_training_capture(dataset, training) == []
    training.draft_model_config_obj.num_aux_hidden_states = 4
    with pytest.raises(ValueError, match="holds hidden states of 3 layers .* takes 4"):
        check_training_capture(dataset, training)


@pytest.mark.parametrize(("engine", "last"), [("vllm", 35), ("trtllm", 36)])
def test_a_capture_that_the_draft_cannot_use_is_refused_before_it_starts(tmp_path, engine, last):
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    args = _args(
        target_model_path=str(tmp_path),
        aux_hidden_states_layers=[1, 17, last],
        inference_engine_type=engine,
    )
    with pytest.raises(ValueError, match="2 layers .* takes 3"):
        check_draft_layers(capture_settings(args), Namespace())
    args.aux_hidden_states_layers = [1, 17, last - 1]
    if engine == "trtllm":
        args.aux_hidden_states_layers.append(-1)  # The final state, saved apart.
    check_draft_layers(capture_settings(args), Namespace())


def test_recorded_layers_do_not_depend_on_reading_the_target_config(tmp_path):
    settings = dict(aux_hidden_states_layers=[1, 35], inference_engine_type="vllm")
    args = _args(target_model_path=str(tmp_path), **settings)
    unreadable = capture_settings(args)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    assert capture_settings(args)["aux_hidden_states_layers"] == [1, 35]
    assert unreadable["aux_hidden_states_layers"] == [1, 35]


def test_capture_settings_accept_config_lists():
    layers = OmegaConf.create([1, 2, 3])
    settings = capture_settings(_args(aux_hidden_states_layers=layers))
    assert json.loads(json.dumps(settings)) == capture_settings(_args())


def test_input_digest_covers_everything_the_model_and_loss_see():
    sample = {
        "data_id": "a",
        "input_ids": torch.arange(4),
        "packed_loss_mask": "2,2",
        "formatted_prompt": "text",
        "multimodal_inputs": None,
        "metadata": {"source": "x"},
    }
    digest = input_digest(sample)

    assert digest == input_digest({**sample, "input_ids": [0, 1, 2, 3], "metadata": {}})
    changes = {
        "input_ids": torch.arange(5),
        "packed_loss_mask": "1,3",
        "formatted_prompt": "other",
        "multimodal_inputs": {"images": ["a.png"]},
    }
    changed = [input_digest({**sample, name: value}) for name, value in changes.items()]
    # Deferred tokenization has no input_ids.
    changed.append(input_digest({**sample, "input_ids": None}))
    assert len({digest, *changed}) == len(changes) + 2


def test_input_digest_covers_which_turns_a_later_built_mask_supervises():
    def digest(mask, **metadata):
        sample = {"input_ids": None, "formatted_prompt": "text", "packed_loss_mask": mask}
        return input_digest({**sample, "metadata": metadata})

    assert digest(None, has_thinking=True) != digest(None, has_thinking=False)
    assert digest(None, has_thinking=True) == digest(None, has_thinking=True, source="x")
    # A stored mask already holds the decision.
    assert digest("2,2", has_thinking=True) == digest("2,2", has_thinking=False)


def _media_sample(image):
    media = {"images": [image], "videos": None}
    return {"input_ids": None, "formatted_prompt": "text", "multimodal_inputs": media}


@pytest.mark.parametrize("mode", ["RGB", "P"])
def test_input_digest_of_a_decoded_image_depends_on_its_pixels_only(mode):
    def load(color):
        stream = io.BytesIO()
        Image.new("RGB", (4, 3), color).convert(mode).save(stream, "PNG")
        return Image.open(stream)

    # Both stay alive, so they cannot share an address.
    first, again, other = load("red"), load("red"), load("blue")
    assert input_digest(_media_sample(first)) == input_digest(_media_sample(again))
    assert input_digest(_media_sample(first)) != input_digest(_media_sample(other))
    raw = {name: {"bytes": name, "path": None} for name in (b"one", b"two")}
    assert input_digest(_media_sample(raw[b"one"])) != input_digest(_media_sample(raw[b"two"]))


def test_a_sample_without_a_stable_encoding_has_no_digest():
    assert input_digest(_media_sample(object())) is None


def test_controller_digests_use_the_captured_ids():
    # Another test module may have replaced ray.remote before this class was imported.
    metadata = getattr(AsyncTrainingController, "__ray_metadata__", None)
    controller_class = metadata.modified_class if metadata else AsyncTrainingController
    args = Namespace(per_dp_rank_batch_size=1, inference_engine_type="sgl")
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)
    first, second = ({"data_id": 7, "input_ids": torch.arange(n)} for n in (3, 4))
    controller._stored_eval_dataset = [first]

    # Only one sample per id is saved, and which one depends on timing, so the digest covers both.
    controller._stored_dataset = [first, second]
    digests = controller.input_digests()
    assert digests["eval"] == {"eval_7": input_digest(first)}
    assert digests["train"] == {"7": input_digest(second, previous=input_digest(first))}

    controller._stored_dataset = [{**_media_sample(object()), "data_id": 7}, second]
    assert controller.input_digests()["train"] == {"7": None}

    # The engine truncates text it tokenizes itself.
    controller._stored_dataset = [{"data_id": 7, "input_ids": None, "formatted_prompt": "text"}]
    limits = {}
    for args.max_seq_length in (128, 256):
        limits[args.max_seq_length] = controller.input_digests()
    assert limits[128]["train"] != limits[256]["train"]
    assert limits[128]["eval"] == limits[256]["eval"] == digests["eval"]


def test_input_digest_covers_the_length_limit_when_the_engine_expands_media():
    sample = {"input_ids": [1, 2], "packed_loss_mask": None, "multimodal_inputs": {"images": ["a"]}}
    assert input_digest(sample, max_seq_length=128) != input_digest(sample, max_seq_length=256)
