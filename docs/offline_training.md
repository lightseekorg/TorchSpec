# Offline Training

Offline training lets you run target-model inference once, save the hidden
states, and reuse them for draft-model training. This is useful for development
because training no longer needs a target inference GPU, thus you can test your
workflows on only 1 GPU. **Warning:** This workflow is not optimized for
throughput yet.

## One GPU, 1,000 samples

Run these commands from the TorchSpec repository root.

```bash
conda activate torchspec
```

### 1. Save the target hidden states

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output outputs/qwen3-8b-dflash-offline-1000 \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

This runs Qwen3-8B with SGLang on one GPU. The config uses the bundled sample
dataset and produces 1,000 replay samples. Expect the output to use about 6 GB.

Materialization resumes by default. Add `--overwrite` to replace an existing
output directory.

### 2. Train from the saved data

```bash
python -m torchspec.train_entry \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=outputs/qwen3-8b-dflash-offline-1000 \
  inference.offline.num_engines=1 \
  training.training_num_gpus_per_node=1 \
  output_dir=outputs/qwen3-8b-dflash-offline-dev
```

This uses one GPU for training and does not start an inference engine. The
saved dataset can be reused for as many training runs as needed.

## Choose a storage backend

`torchspec.offline.generate` writes one of two formats. Training detects which one
a dataset uses, so its config does not need this setting.

| `inference.offline.storage_backend` | Files | Use it for |
|---|---|---|
| `pt` (default) | One `.pt` file per sample | Small captures that are cheap to repeat |
| `segment` | Files of about 1 GiB that each hold many samples | Captures that are large or slow to repeat |

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output outputs/qwen3-8b-dflash-offline-segment \
  inference.offline.storage_backend=segment \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

With `segment`:

- **Every sample has a checksum.** Training stops with the sample's id and file
  if the stored bytes changed.
- **An interrupted capture stays usable.** Samples are committed in batches of up
  to 16 samples or about 1 GiB. After a crash, the dataset holds every batch
  committed before it.
- **Resuming skips saved samples.** Run the same command again and only the missing
  samples go through the target model. With `pt`, a resumed capture runs inference
  for every sample and skips only the write.

The format is chosen when the output directory is created. To switch an existing
directory, capture again with `--overwrite` or to a new path. Resuming does not check
that the model or dataset is the same as before, so keep the config unchanged. Only
one process can write to a dataset at a time.

The checksum is a CRC32. It detects accidental damage, not deliberate changes.

## Use your own data

Override the dataset path while materializing:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output /path/to/offline-data \
  dataset.train_data_path=/path/to/train.jsonl \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

Then pass that output directory to
`inference.offline.data_path` when training.

The materialization and training configs must describe the same target model,
tokenizer, draft method, and hidden-state layout. Target-model weights must
remain available during training because TorchSpec still uses the target
embedding, normalization, and LM-head weights.

Offline training does not currently support USP or `train_with_decode`.
