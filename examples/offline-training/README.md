# Offline Training

Run the target model once, save its hidden states to disk, and train the draft model from them as
often as you like. The [offline training reference](../../docs/offline_training.md) explains every
setting used here.

## When to use it

Use offline training if:

- you have too few GPUs to run the target model and the training at the same time.
- you train several draft models, or tune one, on the same data and target model.

Use online training, as in the [other examples](../README.md), if the hidden states do not fit on
your disks, or if you train on the data only once. The bundled 1,000 samples take about 6 GB with
Qwen3-8B. Longer samples, more layers and larger models need more.

## Before you start

- Install TorchSpec with SGLang, and run the commands from the repository root.
- You need access to `Qwen/Qwen3-8B`.
- For several nodes, start a [Ray cluster](../../docs/ray.md) first. TorchSpec and Mooncake must
  work on every node that you use. A node without a GPU needs a Mooncake build that loads without
  CUDA, such as `mooncake-transfer-engine-non-cuda`.
- Every node that saves samples needs free memory for `mooncake.local_buffer_size`, 4 GB in the
  config below, and with RDMA the device in `mooncake.device_name`. Both settings are the same on
  all nodes.

The commands use [`configs/sglang_qwen3_8b_dflash.yaml`](../../configs/sglang_qwen3_8b_dflash.yaml).

## One node

Capture the hidden states with one GPU:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output outputs/qwen3-8b-offline \
  inference.offline.storage_backend=segment \
  inference.inference_num_gpus=1 \
  inference.inference_num_gpus_per_node=1
```

Then train from them, also with one GPU:

```bash
python -m torchspec.train_entry \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=outputs/qwen3-8b-offline \
  training.training_num_gpus_per_node=1 \
  output_dir=outputs/qwen3-8b-offline-train
```

## Several nodes

Split the capture if it does not fit on one node. There are two ways to do it:

| Storage | Use it if |
|---|---|
| On the inference nodes (default) | Their disks are large enough together |
| On nodes that you list | Other nodes have more disk space, for example nodes without a GPU |

In both cases, `--output` must be an absolute path on a local disk, not on storage that the nodes
share.

### Find your nodes

Once Ray runs on all nodes, run this on one of them. It prints the address, CPUs, GPUs and labels of
every node:

```bash
python - <<'EOF'
import ray

ray.init(address="auto", log_to_driver=False)
for node in sorted(ray.nodes(), key=lambda node: node["NodeManagerAddress"]):
    if node["Alive"]:
        cpus, gpus = (node["Resources"].get(name, 0) for name in ("CPU", "GPU"))
        labels = {k: v for k, v in node["Labels"].items() if not k.startswith("ray.io/")}
        print(f"{node['NodeManagerAddress']}  CPU={cpus:g}  GPU={gpus:g}  {labels}")
EOF
```

For example, two inference nodes and two nodes without a GPU:

```text
10.0.0.1  CPU=64  GPU=8  {}
10.0.0.2  CPU=64  GPU=8  {}
10.0.0.5  CPU=32  GPU=0  {'pool': 'storage'}
10.0.0.6  CPU=32  GPU=0  {'pool': 'storage'}
```

The first column is what `storage_node_ips` takes. It is the address that Ray uses, not the hostname.
The labels are the ones set when Ray was started on that node, and are empty without any. The commands
below use these four nodes.

### Store on the inference nodes

This runs inference on the two nodes with 8 GPUs each, `10.0.0.1` and `10.0.0.2`. Each keeps the
samples that it produced, so there is nothing to list:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output /local_disk/qwen3-8b-offline \
  inference.offline.shard_across_nodes=true \
  inference.offline.storage_backend=segment \
  inference.inference_num_gpus=16 \
  inference.inference_num_gpus_per_node=8
```

### Store on other nodes

Add the addresses of the storage nodes to the same command. They share the samples evenly:

```bash
python -m torchspec.offline.generate \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  --output /local_disk/qwen3-8b-offline \
  inference.offline.shard_across_nodes=true \
  'inference.offline.storage_node_ips=[10.0.0.5,10.0.0.6]' \
  inference.offline.storage_backend=segment \
  inference.inference_num_gpus=16 \
  inference.inference_num_gpus_per_node=8
```

With many storage nodes, a Ray label is shorter. Set it when you start Ray on each of them:

```bash
ray start --address=<head-ip>:6379 --labels="pool=storage"
```

Then replace the `storage_node_ips` line. One entry selects every node with that label, here
`10.0.0.5` and `10.0.0.6`:

```bash
  'inference.offline.storage_node_selectors=[{pool: storage}]' \
```

### Train from the shards

Run this on the node where you ran the capture, because the index of all samples is there. Every
node with samples must be in the Ray cluster:

```bash
python -m torchspec.train_entry \
  --config configs/sglang_qwen3_8b_dflash.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=/local_disk/qwen3-8b-offline \
  training.training_num_gpus_per_node=1 \
  output_dir=outputs/qwen3-8b-offline-train
```

The nodes with samples read them from their own disks and send them to the training node. They
need no GPU for this, but they do need memory for Mooncake and, with RDMA, the device in
`mooncake.device_name`. See [how much memory](../../docs/offline_training.md#2-train-from-the-saved-data).

## If a capture stops

Run the same command again. With the settings above, only the missing samples go through the target
model.

Use a new `--output` for another dataset or target model, or add `--overwrite` to replace the old
capture. The old one is only deleted once the first new sample has arrived. If the run stops
earlier, run it again with `--overwrite`, and
[otherwise without it](../../docs/offline_training.md#replace-a-capture). Another model is refused, and so are samples whose content changed under the same id.
**Other data with new ids is added to the capture,** and training then uses the old and new samples
together.

A sharded capture needs every node that already has a shard. It also lets you
[change the storage nodes](../../docs/offline_training.md#resume-a-sharded-capture) before you
continue. This helps when a disk is full: the capture stops while there is still
[some space left](../../docs/offline_training.md#disk-space) and names the node. It updates small
files there when it continues, so if something else has filled that disk completely, first free a few
megabytes. Do not delete anything in the capture directory.
