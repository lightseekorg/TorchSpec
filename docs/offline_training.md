# Offline Training

Offline training lets you run target-model inference once, save the hidden
states, and reuse them for draft-model training. This is useful for development
because training no longer needs a target inference GPU, thus you can test your
workflows on only 1 GPU. **Warning:** This workflow is not optimized for
throughput yet.

This page is the reference. For the steps from start to end, on one node or several, see the
[offline training example](../examples/offline-training/README.md).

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
dataset and produces 1,000 replay samples. Expect the output to use about 7 GB. The capture also
leaves 10 GiB of the disk [free](#disk-space).

Materialization resumes by default. Add `--overwrite` to
[replace an existing output directory](#replace-a-capture).

Keep `inference.store_last_hidden_states=true`, the default, when you capture. The
example configs distill from the target, which needs the last hidden states. To train on a capture
without them, set `training.dflash_ce_loss_alpha=1.0 training.dflash_l1_loss_alpha=0.0`.

Capture with `dataset.defer_tokenization=false`, the default. With `true`, the samples would have
no loss masks, and training from a capture cannot compute them, so the capture stops before it
starts Ray or an engine. Some configs set it to `true`, such as `configs/vllm_qwen3_5_35b.yaml`:
override it there. Image and video samples get no loss mask either. Train on them online.

A capture with `training.train_with_decode=true`, which needs SGLang, is an exception: the engine
masks the completions it generates, with or without deferred tokenization. Image samples need
`dataset.defer_tokenization=true` there, which only Eagle3 supports. The configs in
`configs/train_with_decode` decode with a draft that only training creates, so set
`decode.speculative_algorithm=null`, or `decode.speculative_draft_model_path` to an existing draft.
Set `training.train_with_decode=false` again when you train from the capture.

Training checks the loss masks of a few saved samples before it starts. It refuses a capture in
which one is missing. If `dataset.min_loss_tokens` is above 1, it only warns, because training then
learns nothing from such samples but can use the others. For a capture that is split across nodes,
it checks samples on the node that starts training, and warns if that node has none.

### 2. Train from the saved data

```bash
python -m torchspec.train_entry \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=outputs/qwen3-8b-dflash-offline-1000 \
  training.training_num_gpus_per_node=1 \
  output_dir=outputs/qwen3-8b-dflash-offline-dev
```

This uses one GPU for training and does not start an inference engine. The
saved dataset can be reused for as many training runs as needed.

Two replay workers load the saved samples and send them to the trainers through
Mooncake. Set `inference.offline.num_engines` to change the number.

- **They run on the node that starts training,** so the dataset only has to be there.
  Trainers can be on any node. The starting node needs the memory described below and, with
  RDMA, the device in `mooncake.device_name`. If a CPU-only head node lacks these, start
  training from another node.
- **A capture that is [split across nodes](#train-from-a-capture-split-across-nodes) has this
  many workers for each shard with samples,** on the node that holds it. A node with two
  [shard directories](#use-several-disks-on-each-node) has twice as many. Each of these nodes
  then needs the memory and the RDMA device, and the starting node does not unless it has data
  too.
- **They share `mooncake.global_segment_size`.** Each worker after the first adds
  `inference.inference_batch_size` × `training.max_concurrent_batches` × 2.25 times the
  largest saved sample to the total, for the samples it has in progress. With many workers or
  large batches this can exceed the setting itself. For a split capture, count the workers on
  all nodes; each worker holds an equal part of the total on its own node.
- **Each worker also allocates its own buffers:** `mooncake.local_buffer_size`, and
  `mooncake.async_put_pool_size` staging buffers of `mooncake.host_buffer_size`. Check that
  each node with workers has enough memory for these and the shared part together.
- **`mooncake.global_segment_size` must hold the samples of one training step,** including
  gradient accumulation, and up to `inference.inference_batch_size` more. When Mooncake is
  full, samples are dropped and training can stall.
- **The training order does not depend on the number of workers.** Samples reach the
  trainers in the order they were requested.

If training waits for data, raise `inference.inference_batch_size` first when it is 1. A
worker then reads the next sample while the last one is being copied into Mooncake. Larger
batches need more memory, as above.

## Choose a storage backend

`torchspec.offline.generate` writes one of two formats. Training detects which one
a dataset uses, so its config does not need this setting.

| `inference.offline.storage_backend` | Files | Use it for |
|---|---|---|
| `segment` (default) | Files of about 1 GiB that each hold many samples | Almost every capture |
| `pt` | One `.pt` file per sample | Small captures whose files you want to open with `torch.load` |

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output outputs/qwen3-8b-dflash-offline-pt \
  inference.offline.storage_backend=pt \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

With `segment`:

- **Loading skips a copy.** Each sample is read from its file straight into the buffer
  Mooncake sends from. With `pt`, it is mapped into memory and then copied there.
- **An interrupted capture stays usable.** Samples are committed in batches of up
  to 16 samples or about 1 GiB. After a crash, the dataset holds every batch
  committed before it. One batch is synced to disk while the next one is written, so a crash can
  lose up to two.
- **Resuming skips saved samples.** Run the same command again and only the missing
  samples go through the target model. With `pt`, a resumed capture runs inference
  for every sample and skips only the write.

The format is chosen when the output directory is created. To switch an existing
directory, capture again with `--overwrite` or to a new path.

Older versions of TorchSpec used `pt` by default. Training still reads those captures. To add
samples to one, set `inference.offline.storage_backend=pt`; without it, the capture stops and
leaves the old samples as they are.

Do not start two captures on the same directory. With `segment`, a file lock refuses the
second one. Some network mounts have no locks, or apply them only within one node, such
as Lustre with `localflock` or NFS with `nolock`. A second writer there is usually caught
when it saves, but two saves at the same moment can still lose samples. `pt` has no such
protection.

### Disk space

Before it creates a file, a `segment` capture checks that the whole file fits. It stops when
the file would:

- leave less than `inference.offline.disk_reserve_gb` free on the disk (default 10), or
- grow the dataset's segment files past `inference.offline.disk_limit_gb` (default: no
  limit). Set this on a shared disk or one with a quota, which the free space may not show.
  The dataset's journal, a few hundred bytes per sample, is not counted.

Both are in GiB. Free space is read again for every file, because other processes may write to
the same disk. If the disk still fills up while a file is being written, the capture stops in
the same way, but may lose the samples of the last two batches.

The capture then exits with an error that says how many samples are saved and why it stopped.
Those samples stay valid. Free some space or change the setting, then run the same command
again without `--overwrite` to capture the rest. If there is still no room for a file of
1 GiB, it stops before loading the target model. A single sample larger than that is only
checked when it is saved.

`--overwrite` deletes nothing if there would be no room for a file of 1 GiB, for the old dataset's
largest sample file, or for the first new sample, even without the old dataset. This is checked at
the start and again right before the delete. It cannot tell in advance that later samples are
larger, or that a filesystem snapshot or a reflinked copy still holds the old files' space. It
also deletes nothing when the disk has no free space at all.

`pt` captures do not check the disk.

### Replace a capture

`--overwrite` deletes everything in the output directory, and in the listed
[shard directories](#use-several-disks-on-each-node) of a sharded capture, but only once the first
new sample is in the memory of the process that saves it. Until then the old capture stays complete and locked. The
old and the new samples never need disk space at the same time.

| The run stops | What is left | What to run next |
|---|---|---|
| before the delete, for example because the target model cannot start | The old capture, unchanged | The same command, **with** `--overwrite` |
| during the delete | Possibly a part of the old capture | The same command, **with** `--overwrite` |
| after the delete | The new samples saved so far | The same command, **without** `--overwrite` |

The error message says which of the first two it is, and the log says when the old data was deleted.
**Do not leave out `--overwrite` before that point:** with the same settings, the run would then
continue the old capture and add the new samples to it. After that point, `--overwrite` would delete
the new samples in turn.

If another capture adds samples to the old one while the target model loads, nothing is deleted.

### Checks when resuming

A resumed capture must continue the one it started as. It stops before capturing anything if:

- the target model path, the captured layers, or `inference.store_last_hidden_states`
  changed. These are recorded in `dataset.json`.
- the input of a saved sample changed, for example because of a different dataset,
  tokenizer, chat template or `max_seq_length`. Each saved sample records a digest of its
  tokens and loss mask.

Adding new samples to the dataset and resuming works. If the target's chat template prints
the current date, adding samples on a later day changes the input of the saved ones too. Pass
`--allow-changed-input` to keep the saved samples and resume anyway. This is refused when the
draft model has a reduced vocabulary (`draft_vocab_size`), which would then be chosen from the
changed input instead of the saved samples.

The model is compared by path only, so replacing the weights at the same path goes
unnoticed, as does changing an image or video behind an unchanged URL. Samples that hold
decoded videos are not checked. A different inference engine or `extra_args` only gives
a warning, because most engine options do not change the results. Changing the
engine stops the resume if the new one would save other layers for the same list, if the list
is not in ascending order, or if one of them is vLLM or TensorRT-LLM and the number of
target layers was not recorded or could not be read. Captures made before these checks existed resume with a warning.

Training stops if the capture holds other layers than the training config expects, or
another number of layers than an EAGLE3 draft takes. The number is also checked before a
capture starts, and so is the list itself: no engine takes repeated layers or layers
that the target model does not have, except that vLLM and TensorRT-LLM drop too high ones. vLLM
needs ascending order. If the number of target layers cannot be read from the model's config, layers
that are too high are not refused: an `hf`, `sgl` or `tokenspeed` capture then starts with a warning.

Training only warns when the target model path differs, because the same model can have another
path on the training machine.

### Optional checksums

Tensor data is not checked by default, because hashing every byte slows down both
capture and training. A changed byte in a hidden state then goes unnoticed. Lost or
truncated files and damaged sample descriptions are always detected, and training
stops with the sample's id and file. This applies to both storage backends.

To check tensor data as well, set `inference.offline.checksum=true` for the capture,
which stores a CRC32 for each sample. Set it again for training to verify every sample
on each load. A dataset captured without checksums cannot be verified later, but one
captured with them can still be trained without verifying. CRC32 detects accidental
damage, not deliberate changes.

## Capture to the disks of several nodes

By default, one node writes the whole capture, so its disk limits the size and the speed. On a
multi-node Ray cluster, `inference.offline.shard_across_nodes=true` makes every node that runs
inference write one shard to its own disk:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output /local_disk/qwen3-8b-dflash-offline \
  inference.offline.shard_across_nodes=true \
  inference.inference_num_gpus=16 \
  inference.inference_num_gpus_per_node=8
```

- **The output must be an absolute path on local disk**, and it is the same on every node. The
  capture stops if two nodes see the same files there.
- **Each sample is saved once**, on the node whose engine produced it. If that engine spans
  several nodes, the sample goes to the one of them that has stored the least. A saver that
  already has its share of the samples waiting to be saved, an equal part for every saver, is
  passed over while another one has not, so a slow disk does not hold up the others.
- **A full disk gets no new samples.** When the [disk limits](#disk-space) leave no room on a
  node, its samples go to the other storage nodes, and the capture stops only when none of them
  has room. Before it changes anything, it also stops if a directory of the capture cannot take
  1 MiB for its plan, also with `--overwrite` where old data would be deleted. If `shards.json` does not
  fit at the end, every sample is still saved: free space and run the command again without
  `--overwrite`, which publishes the capture without inference.
- **Every node with a shard holds a normal offline dataset** plus `shard.json`. The node that ran
  the command gets `shards.json`, which lists every shard and sample, even if it has no shard.
- **Every storage node must be able to run Mooncake**, because it runs a saver. Otherwise the
  capture fails before any inference, and `--overwrite` deletes nothing. Other nodes are only asked whether they hold a shard of an earlier run. One that cannot
  answer gives a warning.
- **`inference.max_sample_pool_size` also covers samples that wait to be saved.** If saving is
  slower than inference, raise it as far as the memory for Mooncake allows, so that more nodes
  save at the same time.
- **`shards.json` is written last**, after checking that every sample is saved. A capture that
  stopped early does not have it.

### Choose the storage nodes

To store the samples elsewhere, list the nodes. They need no GPU, and may also run inference. Set
one of these, not both:

| `inference.offline` setting | Stands for |
|---|---|
| `storage_node_ips` | One node for each address, as Ray reports it |
| `storage_node_selectors` | For each entry, **every** node that has all of its [Ray labels](ray.md). Values must match exactly |

```bash
  'inference.offline.storage_node_ips=[10.0.0.5,10.0.0.6]'
```

Each sample then goes to the listed node that has stored the least, wherever it was produced,
unless that node's saver is behind, as above. All
listed nodes must be in the Ray cluster when the inference GPUs are ready, and one without a GPU
needs a Mooncake build that loads without CUDA, such as `mooncake-transfer-engine-non-cuda`. The capture stops before
it writes or deletes anything if an entry matches no node, or if two entries match the same one.

### Use several disks on each node

A node often has several local disks or volumes, for example one per NUMA node. One shard per
node writes only to the disk under the output path, so it reads and writes at the speed of that
disk alone. List one directory on each disk in `inference.offline.shard_dirs`, and every storage
node gets a shard in each of them, with a saver of its own:

```bash
  'inference.offline.shard_dirs=[/mnt/disk0/qwen3-8b-offline,/mnt/disk1/qwen3-8b-offline]'
```

- **The directories are the same on every storage node**, absolute, and each on its own disk.
  The capture stops if two of them are the same place, or if two nodes see the same files.
- **The output path holds only `shards.json`**, unless it is also one of the directories. Train
  from the output path as usual. Every shard is read where it is, with
  `inference.offline.num_engines` workers each, so a node with two directories gets twice the
  workers.
- **Setting `shard_dirs` alone makes the capture sharded.** Without `shard_across_nodes`, the node
  that runs the command stores all shards.
- **A shard directory belongs to one capture,** whose output path its `shard_plan.json` names.
  The capture stops if a directory it lists holds a shard of another capture, or holds other
  files: `--overwrite` deletes everything in the capture's directories, so one must be empty the
  first time. A capture that was moved still trains from its new path, but resumes only at the
  one it was made at.
- **Every run lists every directory that already holds a shard,** also with `--overwrite`, in
  any order, and may add new ones. Directories and the output path are compared as written, with
  `~` expanded, and links are not followed: name them as the first run did. So the output path
  names the capture, also after a link there is repointed: a run with the same `-o` takes the
  shards in the listed directories as its own, and `--overwrite` replaces them. Writes go where
  the link points now, so a shard at its old target is not seen and stays; point the link back
  to replace or resume it. A run stops and names
  a directory that it leaves out, or that its node cannot read. A resume needs every shard, so
  keep them all; to drop a directory when you replace the capture with `--overwrite`, delete it
  on its nodes first.
- **A full directory gets no new samples.** They go where they would if it were not there: to
  the other directories on the node of their engine, and to other nodes only when all of these are
  full. With [listed storage nodes](#choose-the-storage-nodes), to the directory with room that
  has stored the least, on any of them. Training then reads the later samples from fewer disks.
- A machine whose disks are already striped into one volume, such as a RAID 0 array, needs
  none of this.

### Resume a sharded capture

Run the same command again. Only the missing samples go through the target model, with either
storage backend, and the checks described above cover the samples on all nodes.

- **Every node that already holds a shard must be there.** If one is gone, lost its data, or has
  a damaged `shard.json` or `shard_plan.json`, the capture stops and names it.
- **The storage nodes can change.** Old shards stay part of the capture, but only the current
  storage nodes get new samples. The capture still writes its plan and `shard.json` on every node
  with a shard. If one of those disks has no free space at all, which `pt` storage does not
  prevent, first free a few megabytes there outside the capture directory.
- **The [disk limits](#disk-space) apply to each shard directory on its own.** With two
  directories on one disk or quota, `disk_limit_gb` allows twice as much there. A `segment`
  capture with no room in one of them goes on with the others, and gives a warning that names
  it. It stops when none has room, and says how many samples are saved. Free space, or list
  other storage nodes, then run the command again without `--overwrite`.
- **`--overwrite` needs room on every storage node.** Otherwise it deletes nothing and names the
  nodes without room.
- **`--overwrite` also deletes the shards on nodes that no longer store samples.** It gives a
  warning for a shard that it cannot reach. It [deletes nothing](#replace-a-capture) before every
  node with old data is locked and the first new sample has arrived. All of these nodes must stay
  in the cluster until then.
- A single-node capture cannot be continued as a sharded one, or the other way around.

## Train from a capture split across nodes

A capture can be larger than one node's disk. Its samples are then split into shards, each
on the local disk of one node, at the same path on every node:

| File | Where | Content |
|---|---|---|
| `dataset.json` and samples | Every node with a shard | A complete offline dataset with that node's samples |
| `shard.json` | Every node with a shard | The shard's name and digest |
| `shard_plan.json` | Every node with a shard, and the node that ran the capture | The names, nodes and directories of all shards, and the revision of the capture |
| `shards.json` | The node that starts training | All shards, and all samples in dataset order |
| `vocab_mapping.pt` | The node that starts training, if the draft has a reduced vocabulary | The vocabulary mapping of the whole capture |

With [several disks per node](#use-several-disks-on-each-node), the first three files are in
each shard directory instead, and `shards.json` gives every shard's directory.

Start training on the node that has `shards.json`, and set `inference.offline.data_path` to
the shared path, as for any other capture. That node does not need a shard of its own. Every
node with a shard must be in the Ray cluster before training starts. Each one runs
`inference.offline.num_engines` workers, and each sample is read on the node that has it.

Which node a sample is on does not affect the training order. It starts from the order in
`shards.json`, and then `dataset.shuffle_dataset` and `dataset.length_group_size` apply as for
any other capture. To train in exactly the order of `shards.json`, set them to `false` and 1.

A node with a shard does not need a GPU, but it does need TorchSpec and a Mooncake build that
loads without CUDA, such as `mooncake-transfer-engine-non-cuda`.

Training stops before the first step, and names the shard, if:

- no live node has one of the shards.
- several nodes have the same shard. This also happens when the path is on storage that the
  nodes share.
- a node has a shard of another capture, or its samples changed after the capture finished.
- the node that starts training has a `shard.json` but no `shards.json`. Its directory is then
  only one piece of the capture.
- the capture is not finished. Run it again to complete it.
- the node that starts training has a `shards.json` but no `shard.json`, and the samples of
  another capture. Move one of the two to another directory. If the draft has a reduced
  vocabulary, the other capture also replaced `vocab_mapping.pt`, so restore the sharded
  capture's own file before you train on that one.
- the draft has a reduced vocabulary, and `vocab_mapping.pt` belongs to another capture. This also
  applies to a capture that is not split. To write the file again, run the capture again with the
  same settings and without `--overwrite`. It is not checked if the file or the capture is from a
  TorchSpec version that did not record this.
- `inference.offline.checksum=true` is set, and a shard was captured without checksums.
- another node added samples to the capture, so this node's `shards.json` is out of date. Start
  training on the node where the capture last ran. If the node with the new samples is offline,
  only the `shard_plan.json` of the other nodes shows this. If you copy a capture, copy these
  files too, and use the latest `shards.json`: without a current plan, training leaves out the
  new samples and does not warn.

A shard's digest covers the split, id, length and input digest of each sample, and the
capture settings. **It does not cover the tensor data.** Two captures of the same samples with
the same settings have the same digest, even if the weights at the model path changed in
between. To detect damaged tensors, use [checksums](#optional-checksums).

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
