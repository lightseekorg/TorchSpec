"""Small on-disk dataset used by offline replay."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from torchspec.offline.disk_budget import DiskBudget
from torchspec.offline.segment_format import SegmentFormatError
from torchspec.offline.segment_store import (
    OldDataset,
    SegmentStore,
    is_current_file,
    not_locked_by_others,
    segment_layout,
)
from torchspec.utils.logging import logger
from torchspec.utils.misc import (
    default_eagle3_aux_layer_ids,
    eagle3_num_aux_layers,
    get_target_num_hidden_layers,
)

OFFLINE_SCHEMA_VERSION = 1
# Readers that predate the segment backend reject this version instead of finding no samples.
_SCHEMA_VERSIONS = {"pt": OFFLINE_SCHEMA_VERSION, "segment": 2}
_TENSOR_NAMES = ("input_ids", "hidden_states", "target", "last_hidden_states")


class OfflineDataset:
    """Read and append replay records.

    ``dataset.json`` records which storage backend holds the samples. ``pt`` keeps one
    ``manifest.jsonl`` and self-describing ``samples/*.pt`` files. ``segment`` packs
    samples into larger files; see :mod:`torchspec.offline.segment_store`. ``checksum``
    writes checksums into a new ``segment`` dataset and verifies them on every load.
    ``capture`` is the :func:`capture_settings` of a run that adds samples; it must match
    the run that created the dataset. ``disk`` limits what ``segment`` may write.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        create: bool = False,
        last_hidden_states_prenorm: bool | None = None,
        overwrite: bool = False,
        storage: str = "segment",
        checksum: bool = False,
        capture: dict[str, Any] | None = None,
        disk: DiskBudget | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        # Before the overwrite, so an invalid configuration does not delete the old dataset.
        if create and checksum and storage != "segment":
            raise ValueError(
                "inference.offline.checksum requires inference.offline.storage_backend=segment"
            )
        if overwrite and self.root.exists():
            with contextlib.closing(open_old_dataset(self.root, storage, checksum, disk)) as old:
                old.clear()

        metadata_path = self.root / "dataset.json"
        if create and not metadata_path.exists():
            # Another capture may have created the file since the check; its settings win.
            _write_metadata(
                self.root,
                _new_metadata(
                    last_hidden_states_prenorm=last_hidden_states_prenorm,
                    storage=storage,
                    checksum=checksum,
                    capture=capture,
                ),
            )
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Offline dataset not found: {metadata_path}")

        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.storage = self.metadata.get("storage", "pt")
        if self.metadata.get("version") != _SCHEMA_VERSIONS.get(self.storage):
            raise ValueError(
                f"Unsupported offline dataset version {self.metadata.get('version')!r}"
            )
        if create and storage != self.storage:
            raise ValueError(
                f"Offline dataset {self.root} uses the {self.storage!r} storage backend, not "
                f"{storage!r}. Set inference.offline.storage_backend={self.storage} to add to it, "
                "or replace it with --overwrite."
            )
        if (
            create
            and last_hidden_states_prenorm is not None
            and self.metadata.get("last_hidden_states_prenorm") != last_hidden_states_prenorm
        ):
            raise ValueError("Offline dataset uses a different hidden-state representation")

        self._rows: dict[str, list[dict[str, str]]] = {"train": [], "eval": []}
        self._by_id: dict[str, dict[str, str]] = {}
        self._segments: SegmentStore | None = None
        self._max_file_size = 0
        if checksum and self.storage != "segment":
            raise ValueError(
                f"Offline dataset {self.root} uses the {self.storage!r} storage backend, which has "
                "no checksums. Unset inference.offline.checksum."
            )
        if self.storage == "segment":
            self._segments = SegmentStore(
                self.root, self.metadata["segment"], verify_data=checksum, disk=disk
            )
            for row in self._segments.entries:
                self._add_row(row)
            if create:
                if capture is not None:
                    self._check_capture(capture)
                self.open_writer()
            return
        manifest = self.root / "manifest.jsonl"
        if manifest.exists():
            with manifest.open(encoding="utf-8") as stream:
                for lineno, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    split = row.get("split")
                    data_id = str(row.get("data_id"))
                    if split not in self._rows:
                        raise ValueError(f"Invalid split in {manifest}:{lineno}")
                    if data_id in self._by_id:
                        raise ValueError(f"Duplicate data_id {data_id!r} in {manifest}")
                    path = (self.root / row["file"]).resolve()
                    info = None
                    if self.root in path.parents:
                        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
                            info = path.stat()
                    if info is None or not stat.S_ISREG(info.st_mode):
                        raise FileNotFoundError(f"Offline sample not found: {path}")
                    self._max_file_size = max(self._max_file_size, info.st_size)
                    item = {
                        "split": split,
                        "data_id": data_id,
                        "file": row["file"],
                        "seq_len": row["seq_len"],
                    }
                    if "input_digest" in row:
                        item["input_digest"] = row["input_digest"]
                    self._rows[split].append(item)
                    self._by_id[data_id] = item
        if create and capture is not None:
            self._check_capture(capture)

    def _check_capture(self, capture: dict[str, Any]) -> None:
        """Refuse to add samples made with other settings than the ones already here."""
        recorded = self.metadata.get("capture")
        if recorded is None:
            logger.warning(
                "%s does not record which model it was captured with, so this run cannot check "
                "that it uses the same one",
                self.root,
            )
            return
        before, now = recorded.get("engine") or {}, capture.get("engine") or {}
        same_engine = before.get("type") == now.get("type")
        # Two engines can save different layers for one list, and one engine the same layers for
        # two lists.
        saved = _saved_layers(recorded), _saved_layers(capture)
        same_layers = saved[0] == saved[1] and (
            # Training will read the new list by the rules of the recorded engine.
            same_engine or saved[0] == _saved_layers({**capture, "engine": before})
        )
        changed = [
            f"{name} was {recorded.get(name)!r} and is now {value!r}"
            for name, value in capture.items()
            if name != "engine"
            and recorded.get(name) != value
            and not (name == "aux_hidden_states_layers" and same_layers)
        ]
        # Without a depth, the saved layers of one of the runs are only a guess.
        unknown = None in (before.get("layer_limit"), now.get("layer_limit"))
        if not unknown:
            depths = [e["layer_limit"] - _LAYER_LIMIT_OFFSETS[e["type"]] for e in (before, now)]
            if depths[0] != depths[1]:
                changed.append(f"the target model had {depths[0]} layers and now has {depths[1]}")
        if not changed and saved[0] != saved[1] and not (same_engine and unknown):
            changed.append(
                f"{before.get('type')} saved layers {saved[0]} and {now.get('type')} saves "
                f"{saved[1]}"
            )
        engines = before.get("type"), now.get("type")
        no_depth = [
            engine["type"]
            for engine in (before, now)
            if engine.get("type") in _LAYER_LIMIT_OFFSETS and engine.get("layer_limit") is None
        ]
        if not changed and not same_engine and no_depth:
            changed.append(
                f"the engine was {engines[0]} and is now {engines[1]}, and which layers "
                f"{no_depth[0]} saves is not known, because the target depth was not recorded or could "
                "not be read"
            )
        if not changed and not same_engine and saved[1] != sorted(saved[1]):
            # Some engines save the layers in the order of the list, and others sort them.
            changed.append(
                f"the engine was {engines[0]} and is now {engines[1]}, which can save layers "
                f"{saved[1]} in another order"
            )
        if changed and not self._by_id:
            raise ValueError(
                f"Offline dataset {self.root} was created with other settings: "
                f"{'; '.join(changed)}. It has no saved samples yet. To replace it, pass "
                "--overwrite, which deletes everything in that directory."
            )
        if changed:
            raise ValueError(
                f"Offline dataset {self.root} was captured with other settings: "
                f"{'; '.join(changed)}. Restore them, capture to a new path, or replace the "
                "dataset with --overwrite. If the same model only moved, update "
                "capture.target_model_path in dataset.json."
            )
        old, new = before.get("extra_args") or {}, now.get("extra_args") or {}
        different = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        if not same_engine:
            different.insert(0, f"engine ({before.get('type')} before, {now.get('type')} now)")
        if different:
            # Most engine options only affect speed or memory, and nothing here can tell which.
            logger.warning(
                "%s was started with other inference settings: %s. Make sure they do not change "
                "the hidden states or the tokens",
                self.root,
                ", ".join(different),
            )

    def engines(self) -> set[str | None]:
        return {recorded_engine(self.metadata)}

    def check_inputs(
        self,
        digests: dict[str, dict[str, str | None]],
        *,
        allow_changed: bool = False,
        max_seq_length: int | None = None,
    ) -> int:
        """Refuse to resume when a saved sample was made from a different model input.

        ``digests`` maps each split to the :func:`input_digest` of every sample in this run.
        A saved sample longer than ``max_seq_length`` counts as different too.
        ``allow_changed`` warns instead, and keeps the saved samples. Returns how many changed.
        """
        changed, unchecked, absent = [], 0, 0
        for split, rows in self._rows.items():
            for row in rows:
                current = digests[split].get(row["data_id"])
                present = row["data_id"] in digests[split]
                absent += not present
                if max_seq_length and row["seq_len"] > max_seq_length:
                    changed.append(row["data_id"])  # Training reads it even if it is absent.
                elif not present:
                    continue
                elif current is None or "input_digest" not in row:
                    unchecked += 1
                elif row["input_digest"] != current:
                    changed.append(row["data_id"])
        if changed:
            message = (
                f"{len(changed)} samples saved in {self.root} have different input in this run, "
                f"for example {changed[0]!r}."
            )
            if not allow_changed:
                raise ValueError(
                    f"{message} The data, tokenizer, chat template or a dataset setting changed, "
                    "the template prints the current date, or an older version saved samples longer "
                    "than max_seq_length. Restore it, capture to a new path, "
                    "or replace the dataset with --overwrite. If the difference does not matter, "
                    "keep the saved samples with --allow-changed-input."
                )
            logger.warning("%s Keeping them, as --allow-changed-input asks", message)
        if unchecked:
            logger.warning(
                "%d samples saved in %s have no digest to compare, so this run cannot check them",
                unchecked,
                self.root,
            )
        if absent:
            logger.warning(
                "%d samples saved in %s are not in this run's data. Training will still use them, "
                "but a reduced draft vocabulary is chosen from this run's data alone",
                absent,
                self.root,
            )
        return len(changed)

    def _add_row(self, row: dict[str, Any]) -> None:
        self._rows[row["split"]].append(row)
        self._by_id[row["data_id"]] = row

    def rows(self, split: str) -> list[dict[str, str]]:
        return list(self._rows[split])

    def ids(self, split: str) -> set[str]:
        return {row["data_id"] for row in self._rows[split]}

    def count(self, split: str) -> int:
        return len(self._rows[split])

    def load(self, row_or_id: dict[str, str] | str) -> dict[str, Any]:
        row = self._by_id[str(row_or_id)] if isinstance(row_or_id, str) else row_or_id
        if self._segments is not None:
            return self._segments.load(row)
        path = self.root / row["file"]
        try:
            record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(record, dict):
                raise ValueError("the file does not contain a dict")
            if str(record.get("data_id")) != row["data_id"]:
                raise ValueError("the file belongs to another sample")
            if not all(
                isinstance(record.get(name), torch.Tensor)
                for name in ("input_ids", "hidden_states")
            ):
                raise ValueError("the file has missing tensors")
        except Exception as exc:  # torch.load has no common error for a damaged file.
            # The same error as for segment storage, because it stops training. After any other
            # one, training goes on without the sample.
            raise SegmentFormatError(
                f"Offline sample {row['data_id']!r} at {path} cannot be read: {exc}"
            ) from exc
        return record

    def max_sample_size(self) -> int:
        """Stored bytes of the largest sample, slightly more than its tensors take."""
        # Measured, because the training config can differ in length, hidden size or layers.
        if self._segments is not None:
            return max((row["length"] for row in self._by_id.values()), default=0)
        return self._max_file_size

    def direct_read_size(self, row: dict[str, Any]) -> int | None:
        """Buffer size :meth:`read_into` needs for ``row``, or None if only ``load`` works."""
        return row["length"] if self._segments is not None else None

    def read_into(self, row: dict[str, Any], buffer: torch.Tensor) -> dict[str, Any]:
        """Like :meth:`load`, but the tensors are views of ``buffer`` instead of a new one."""
        return self._segments.read_into(row, buffer)

    def append(
        self,
        split: str,
        *,
        data_id: str,
        tensors: dict[str, torch.Tensor | None],
        packed_loss_mask: str | None,
        metadata: dict[str, Any] | None = None,
        input_digest: str | None = None,
    ) -> bool:
        if split not in self._rows:
            raise ValueError(f"Unknown offline split: {split!r}")
        data_id = str(data_id)
        if data_id in self._by_id:
            if self._by_id[data_id]["split"] != split:
                raise ValueError(f"data_id {data_id!r} already exists in another split")
            return False

        saved = tensors_to_save(data_id, tensors)
        if self._segments is not None:
            row = self._segments.append(
                split,
                data_id=data_id,
                tensors=saved,
                packed_loss_mask=packed_loss_mask,
                metadata=dict(metadata or {}),
                input_digest=input_digest,
            )
            self._add_row(row)
            return True

        relative = Path("samples") / f"{hashlib.sha1(data_id.encode()).hexdigest()}.pt"
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            **saved,
            "data_id": data_id,
            "packed_loss_mask": packed_loss_mask,
            "metadata": dict(metadata or {}),
        }
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        os.close(fd)
        try:
            torch.save(record, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self._max_file_size = max(self._max_file_size, path.stat().st_size)

        row = {
            "split": split,
            "data_id": data_id,
            "file": relative.as_posix(),
            "seq_len": int(saved["input_ids"].numel()),
        }
        if input_digest is not None:
            row["input_digest"] = input_digest
        with (self.root / "manifest.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._add_row(row)
        return True

    def open_writer(self) -> None:
        """Keep other processes from writing or overwriting until :meth:`close`.

        ``pt`` storage has no writer lock.
        """
        if self._segments is None:
            return
        self._segments.open_writer()
        # An empty dataset can be replaced by another empty one before the lock is taken.
        try:
            metadata = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
            if metadata != self.metadata:
                raise RuntimeError(f"{self.root} changed after it was opened; reopen it")
        except BaseException:
            self.close()
            raise

    def check_disk(self) -> None:
        """Raise ``DiskFullError`` if there is no room to add samples; ``pt`` has no limit."""
        if self._segments is not None:
            self._segments.check_disk()

    def flush(self) -> None:
        """Make every appended sample durable; ``pt`` storage has nothing to flush."""
        if self._segments is not None:
            self._segments.commit()

    def close(self) -> None:
        if self._segments is not None:
            self._segments.close()


def new_segment_layout(options: dict[str, Any]) -> dict[str, Any] | None:
    """The segment layout of a dataset created with ``options``, or None for ``pt`` storage."""
    if options["storage"] != "segment":
        return None
    return segment_layout(checksum=options["checksum"])


def create_new_dataset(
    root: str | os.PathLike[str], options: dict[str, Any], *, is_locked: bool = False
) -> dict[str, Any]:
    """Create a dataset where there must be none, and return its metadata.

    ``OfflineDataset(create=True)`` would add this run's samples to a dataset that another capture
    with the same settings has just created. ``is_locked`` says that this run has the writer lock:
    an overwrite holds it from before the delete until the new dataset is complete.
    """
    metadata = _new_metadata(**options)
    if not _write_metadata(Path(root).expanduser().resolve(), metadata, is_locked=is_locked):
        raise RuntimeError(
            f"Another capture has just started in {root}. This run has not saved anything there. "
            "Check that no other capture is running."
        )
    return metadata


def _new_metadata(
    *,
    last_hidden_states_prenorm: bool | None,
    storage: str,
    checksum: bool,
    capture: dict[str, Any] | None,
    **_unused: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "version": _SCHEMA_VERSIONS[storage],
        "last_hidden_states_prenorm": last_hidden_states_prenorm,
    }
    if capture is not None:
        metadata["capture"] = capture
    if capture is not None or storage == "segment":
        # Tells a dataset from a replacement with the same settings.
        metadata["id"] = uuid.uuid4().hex
    if storage == "segment":
        metadata.update(storage=storage, segment=segment_layout(checksum=checksum))
    return metadata


def _write_metadata(root: Path, metadata: dict[str, Any], *, is_locked: bool = False) -> bool:
    """Create ``dataset.json``; return False if there is one already."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "dataset.json"
    if path.exists():
        return False
    with not_locked_by_others(root, is_locked=is_locked):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            return False
        try:
            with open(fd, "w", closefd=False) as stream:
                stream.write(json.dumps(metadata, indent=2) + "\n")
            os.fsync(fd)
        except BaseException:
            # For example on a full disk. No later run could read half a file. But without a
            # journal there was no lock, so an overwrite may have put its own file there.
            if is_current_file(fd, path):
                path.unlink()
            raise
        finally:
            os.close(fd)
    return True


def open_old_dataset(
    root: str | os.PathLike[str], storage: str, checksum: bool, disk: DiskBudget | None
) -> OldDataset:
    """Lock what is in ``root`` for a new capture with these settings, which will replace it."""
    root = Path(root).expanduser().resolve()
    if storage != "segment":
        return OldDataset(root)  # Only segment storage has limits.
    segment_bytes = segment_layout(checksum=checksum)["segment_bytes"]
    return OldDataset(root, disk=disk, segment_bytes=segment_bytes)


def tensors_to_save(data_id: str, tensors: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The tensors of one sample as they are stored; refuse a sample without the required ones."""
    saved = {
        name: value.detach().cpu().contiguous()
        for name, value in tensors.items()
        if name in _TENSOR_NAMES and isinstance(value, torch.Tensor)
    }
    if not {"input_ids", "hidden_states"}.issubset(saved):
        raise ValueError(f"Offline sample {data_id!r} has missing tensors")
    return saved


def configure_offline_args(dataset: OfflineDataset, args) -> None:
    """Use what the dataset records about its tensors."""
    value = dataset.metadata.get("last_hidden_states_prenorm")
    if value is None:
        raise ValueError("Offline dataset does not declare last_hidden_states_prenorm")
    args.last_hidden_states_prenorm = bool(value)
    args.offline_max_sample_size = dataset.max_sample_size()


# These engines save no layer from depth + offset up with the others. vLLM saves its final layer
# apart, as the last hidden state.
_LAYER_LIMIT_OFFSETS = {"vllm": -1, "trtllm": 0}

# The lowest layer id that an engine takes. -1 is the input of the first layer. TensorRT-LLM drops
# all negative ids.
_LOWEST_LAYERS = {"hf": 0, "tokenspeed": 0, "sgl": -1, "vllm": -1}


def recorded_engine(metadata: dict[str, Any]) -> str | None:
    """The engine a dataset was first captured with, or None if it does not say."""
    return ((metadata.get("capture") or {}).get("engine") or {}).get("type")


def capture_settings(args) -> dict[str, Any]:
    """The settings that change what the target model saves for a given input."""
    layers = getattr(args, "aux_hidden_states_layers", None)
    engine = getattr(args, "inference_engine_type", None)
    layer_limit = None
    depth = get_target_num_hidden_layers(args)
    if layers is None:
        if not depth:
            raise ValueError(
                "Cannot tell which layers this capture saves, because the number of layers "
                f"of target model {str(args.target_model_path)!r} could not be read from its "
                "config. Check model.target_model_path, or set "
                "inference.aux_hidden_states_layers."
            )
        layers = default_eagle3_aux_layer_ids(depth)  # What the engines then capture.
    if depth and engine in _LAYER_LIMIT_OFFSETS:
        layer_limit = depth + _LAYER_LIMIT_OFFSETS[engine]
    # Checked here because an engine fails only after an overwrite has deleted the old dataset.
    if len(set(layers)) != len(layers):
        raise ValueError(
            f"inference.aux_hidden_states_layers has repeated layers ({list(layers)}), and the "
            "engines save each layer only once"
        )
    if engine == "vllm" and list(layers) != sorted(layers):
        raise ValueError(
            "inference.aux_hidden_states_layers must be in ascending order for vLLM, got "
            f"{list(layers)}"
        )
    lowest = _LOWEST_LAYERS.get(engine)
    outside = [
        layer
        for layer in layers
        if (lowest is not None and layer < lowest)
        or (depth and engine not in _LAYER_LIMIT_OFFSETS and layer >= depth)
    ]
    if outside:
        raise ValueError(
            f"inference.aux_hidden_states_layers has layers that {engine} cannot capture: {outside}"
            + (f". The target model has layers 0 to {depth - 1}" if depth else "")
        )
    if not depth and engine in _LOWEST_LAYERS.keys() - _LAYER_LIMIT_OFFSETS.keys():
        logger.warning(
            "The number of layers of target model %r could not be read from its config, so this "
            "run cannot check that it has all of inference.aux_hidden_states_layers (%s). %s may "
            "fail on a layer that is too high, or leave it out",
            str(args.target_model_path),
            list(layers),
            engine,
        )
    options = getattr(args, f"{'sglang' if engine == 'sgl' else engine}_extra_args", None) or {}
    if OmegaConf.is_config(options):
        options = OmegaConf.to_container(options, resolve=True)
    return {
        "target_model_path": str(args.target_model_path),
        "aux_hidden_states_layers": [int(layer) for layer in layers],
        "store_last_hidden_states": bool(getattr(args, "store_last_hidden_states", True)),
        # Hashed, because options can hold secrets such as an access token.
        "engine": {
            "type": engine,
            "layer_limit": layer_limit,
            "extra_args": {
                str(name): hashlib.sha256(
                    json.dumps(value, sort_keys=True, default=str).encode()
                ).hexdigest()[:32]
                for name, value in options.items()
            },
        },
    }


def _encode_media(value: Any) -> dict[str, Any]:
    """JSON form of a decoded media value that is the same in every process."""
    if isinstance(value, bytes):
        shape, data = "bytes", value
    elif isinstance(value, np.ndarray) and not value.dtype.hasobject:
        shape, data = [value.dtype.str, value.shape], value.tobytes()
    elif type(value).__module__.startswith("PIL."):  # Pillow is optional.
        value.load()
        shape, data = [value.mode, value.size, value.getpalette()], value.tobytes()
    else:
        raise TypeError(f"No stable encoding for {type(value).__name__}")
    return {"media": shape, "sha256": hashlib.sha256(data).hexdigest()}


def input_digest(
    sample: dict[str, Any], *, max_seq_length: int | None = None, previous: str = ""
) -> str | None:
    """Digest of what the target model and the loss see of one tokenized or formatted sample.

    None if the sample holds media without a stable encoding, such as a video decoder.
    ``previous`` chains the digests of samples that share a data id.
    """
    digest = hashlib.sha256(previous.encode())
    fields = [sample.get(k) for k in ("formatted_prompt", "packed_loss_mask", "multimodal_inputs")]
    if sample.get("packed_loss_mask") is None:
        # Training then builds the mask, and this decides which assistant turns it covers.
        fields.append((sample.get("metadata") or {}).get("has_thinking"))
    if sample.get("input_ids") is None or sample.get("multimodal_inputs") is not None:
        # The engine makes the final tokens, so it is what applies the length limit.
        fields.append({"max_seq_length": max_seq_length})
    try:
        digest.update(json.dumps(fields, sort_keys=True, default=_encode_media).encode())
    except TypeError:
        return None
    input_ids = sample.get("input_ids")
    if input_ids is not None:
        digest.update(torch.as_tensor(input_ids, dtype=torch.int64).contiguous().numpy())
    return digest.hexdigest()[:32]


def _saved_layers(capture: dict[str, Any]) -> list[int]:
    """The configured layers that the engine saves together."""
    engine = capture.get("engine") or {}
    limit, layers = engine.get("layer_limit"), capture["aux_hidden_states_layers"]
    if engine.get("type") == "trtllm":
        layers = [layer for layer in layers if layer >= 0]  # It drops -1, the final state.
    return [layer for layer in layers if limit is None or layer < limit]


def check_draft_layers(capture: dict[str, Any], draft, *, source: str = "This capture") -> None:
    """Reject a capture with another number of layers than an EAGLE3 draft takes."""
    engine = capture.get("engine") or {}
    if draft is None or hasattr(draft, "target_layer_ids"):
        return  # DFlash-family drafts name their layers.
    saved, takes = _saved_layers(capture), eagle3_num_aux_layers(draft)
    if engine.get("type") in _LAYER_LIMIT_OFFSETS and engine.get("layer_limit") is None:
        # The target depth is unknown. It can only lower the number of saved layers.
        wrong = len(saved) < takes
    else:
        wrong = len(saved) != takes
    if wrong:
        raise ValueError(
            f"{source} holds hidden states of {len(saved)} layers ({saved}), but the draft model "
            f"takes {takes}. Check inference.aux_hidden_states_layers"
        )


def _can_save_same_layers(recorded: dict, configured: list[int], takes: int) -> bool:
    """Whether both lists give the same ``takes`` saved layers at some target depth."""

    def saved(layers, limit):
        engine = {**recorded["engine"], "layer_limit": limit}
        return _saved_layers({"aux_hidden_states_layers": layers, "engine": engine})

    layers = recorded["aux_hidden_states_layers"]
    return any(
        len(saved(layers, limit)) == takes and saved(layers, limit) == saved(configured, limit)
        for limit in {max(int(layer) + 1, 0) for layer in layers}
    )


def check_training_capture(
    dataset: OfflineDataset, args, *, local_files_only: bool = False
) -> list[str]:
    """Reject a capture of other layers than training expects; return warnings.

    Call it once ``args`` holds the final layers. ``local_files_only`` keeps it from reading the
    target config from the Hugging Face Hub, and leaves what that would decide to the launch.
    """
    recorded = dataset.metadata.get("capture")
    if recorded is None:
        return []
    engine = dict(recorded.get("engine") or {})
    depth_unknown = False
    config_error = ""
    warnings = []
    if engine.get("type") in _LAYER_LIMIT_OFFSETS and engine.get("layer_limit") is None:
        # The capture could not read the target config, or is older than this field.
        try:
            depth = get_target_num_hidden_layers(args, local_files_only=local_files_only)
        except Exception as error:
            # The model's own config code can raise anything. Nothing is deleted here, while a
            # capture stops on these errors before it overwrites a dataset.
            depth = None
            config_error = f"Could not read the config of target model {str(args.target_model_path)!r}: {error}"
            warnings.append(config_error)
        if depth:
            engine["layer_limit"] = depth + _LAYER_LIMIT_OFFSETS[engine["type"]]
        elif not config_error:
            config_error = (
                f"The number of layers of target model {str(args.target_model_path)!r} could not "
                "be read from its config"
            )
        depth_unknown = not depth
        recorded = {**recorded, "engine": engine}
    # A config that names no layers trains on whichever ones were captured.
    configured = [int(layer) for layer in getattr(args, "aux_hidden_states_layers", None) or []]
    expected, captured = configured, _saved_layers(recorded)
    draft = getattr(args, "draft_model_config_obj", None)
    check_draft_layers(recorded, draft, source=f"Offline dataset {dataset.root}")
    if not hasattr(draft, "target_layer_ids"):
        # EAGLE3 trains on what the engine saved for the list. DFlash-family drafts need every
        # layer that target_layer_ids names.
        expected = _saved_layers({**recorded, "aux_hidden_states_layers": configured})
        if (
            depth_unknown
            and local_files_only
            and captured != expected
            and _can_save_same_layers(recorded, configured, eagle3_num_aux_layers(draft))
        ):
            warnings.append(
                f"Offline dataset {dataset.root} names layers {captured}, and training expects "
                f"{configured}. They can be the same saved layers, but the config of target model "
                f"{str(args.target_model_path)!r} is not cached, so this is checked at launch."
            )
            expected = captured
    if configured and captured != expected:
        raise ValueError(
            f"Offline dataset {dataset.root} holds hidden states of layers {captured}, but "
            f"training expects layers {configured}"
            + (f". {config_error}" if config_error else "")  # Then this may be the real cause.
        )
    if recorded["target_model_path"] != str(args.target_model_path):
        # The same model often has another path on the training machine.
        warnings.append(
            f"Offline dataset {dataset.root} was captured with target model "
            f"{recorded['target_model_path']!r}, and training uses "
            f"{str(args.target_model_path)!r}. Make sure they are the same model."
        )
    return warnings
