# DeepSeek V4.1 Flash DSpark

Fine-tune the DSpark draft that ships inside
[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on your own conversations, and export it as a checkpoint with the same layout.

The recipe uses the normal TorchSpec entry points, with one [config](config.yaml) for all steps:

1. **Prepare**: render your conversations with the model's chat template.
2. **Capture** with `torchspec.offline.generate`: run the target model once with vLLM, and save its
   hidden states to disk.
3. **Train** with `torchspec.train_entry`: train the draft from the saved hidden states.
4. **Export** with `tools/convert_to_hf.py`: write a checkpoint to serve.

The target does not change. All weights of the three draft layers train, including the 128 routed
experts of each layer. The forward uses the weights as the export will store them: MXFP4 for the
experts and FP8 for the other large matrices, with the scales of the released checkpoint.

## What is tested

The unit tests run on CPUs with a small model. They compare the draft with the released inference
code, and cover the export, resuming, and training on two ranks.

On GB200 nodes with the real checkpoint, these also ran:

- Capture with vLLM, on one node. On 48 conversations, the target's loss on the next tokens is
  1.0802 from these hidden states and 1.0800 from those of DeepSeek's inference code. The accept
  length of the released draft is 2.499 and 2.498.
- Steps 1 to 3 of this guide with a small sample, on one node. A repeated capture skipped the saved
  conversations.
- Training, resuming and exporting, on one node, for a few updates and with fewer anchors per
  forward. The export, loaded for a new run, scored the same as the weights it was made from.
- Four passes over a larger set of long conversations, on 4 nodes. Many of them needed several
  forwards. The settings differed from `config.yaml` in `max_seq_length` (102400), the warmup, the
  sample pool and Mooncake (RDMA, with more memory).

Other GPU counts and learning rates are untested, and so is an export in a serving engine.

## Requirements

| Step | GPUs |
|---|---|
| Prepare | none |
| Capture | 4 GPUs with 185 GiB of memory each, in one node |
| Train | 16 GPUs with 185 GiB of memory each, on 4 nodes with 4 GPUs |
| Export | none |

- Install TorchSpec on every node, and run the commands from the repository root. The capture needs
  the [TorchSpec vLLM image](../../docker/vllm/v0.35.0/Dockerfile).
- The checkpoint, the captured data and the output directory must be on storage that all nodes see.
- The captured hidden states take 40 KiB for each token of the conversations.
- A training checkpoint takes about 230 GB, and the run keeps one for each of its 4 passes.
  `training.max_checkpoints` limits that, but it keeps the newest ones and can delete the best one.

Download the checkpoint at the revision that this recipe was made for:

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /shared/DeepSeek-V4.1-Flash-1214
```

## 1. Prepare the conversations

The input has one JSON object per line, with a list of messages:

```json
{"id": "chat-1", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
```

The best data is what the draft will see: prompts like yours, with answers that this target model
wrote. Keep some conversations out of training for the evaluation.

To try the recipe, take a small part of
[`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
(MIT license). Another model wrote its answers, so do not expect a better draft from it.

```bash
python - <<'PY'
import json
from datasets import load_dataset

for name, split, count in (("train", "train_sft", 1000), ("eval", "test_sft", 64)):
    rows = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True).take(count)
    with open(f"/shared/v41/{name}_chats.jsonl", "w") as output:
        for i, row in enumerate(rows):
            print(json.dumps({"id": f"{name}-{i}", "messages": row["messages"]}), file=output)
PY
```

Create `/shared/v41` first. Then render both files:

```bash
for split in train eval; do
  python examples/deepseek-v41-dspark/prepare_data.py \
    --snapshot /shared/DeepSeek-V4.1-Flash-1214 \
    --input /shared/v41/${split}_chats.jsonl \
    --output /shared/v41/${split}_tokens.jsonl
done
```

- Use `--thinking-mode thinking` if the answers have `reasoning_content`. The chat template drops
  the reasoning of earlier turns, so only the answers after the last user message are trained on.
- `--max-tokens` (default 32768) skips longer conversations. The longest one decides how much
  memory the capture needs.

If you render the conversations yourself, write `data_id`, `input_ids` and `packed_loss_mask`. The
mask is a string of run lengths that starts with the tokens to ignore: `"10,5"` trains on the last
5 of 15 tokens.

## 2. Capture the hidden states

Run this on a node with 4 GPUs:

```bash
python -m torchspec.offline.generate \
  --config examples/deepseek-v41-dspark/config.yaml \
  --output /shared/v41/hidden_states \
  model.target_model_path=/shared/DeepSeek-V4.1-Flash-1214 \
  dataset.train_data_path=/shared/v41/train_tokens.jsonl \
  dataset.eval_data_path=/shared/v41/eval_tokens.jsonl
```

If a capture stops, run the same command again. It skips the conversations that are saved. The
[offline training reference](../../docs/offline_training.md) explains the other options.

DeepSeek V4.1 needs two things from vLLM, and TorchSpec takes care of both:

- **Every layer must run for every token.** By default, vLLM runs the last layers only on the end of
  a prompt. TorchSpec turns that off for this model.
- **The last hidden state must be the one that the final norm takes.** Unpatched vLLM saves another
  one. The TorchSpec image has the patch, and the capture refuses to start without it.

## 3. Train

Start a [Ray cluster](../../docs/ray.md) on the 4 nodes. Then run this on the head node:

```bash
python -m torchspec.train_entry \
  --config examples/deepseek-v41-dspark/config.yaml \
  inference.inference_engine_type=offline \
  inference.offline.data_path=/shared/v41/hidden_states \
  model.target_model_path=/shared/DeepSeek-V4.1-Flash-1214 \
  dataset.train_data_path=/shared/v41/train_tokens.jsonl \
  dataset.eval_data_path=/shared/v41/eval_tokens.jsonl \
  output_dir=/shared/v41/run
```

Add `--validate-only` to check the settings, the checkpoint and the captured data without a GPU.

The initial weights are the draft of `model.target_model_path`. Checkpoints go to
`/shared/v41/run/checkpoints`, one after each pass. `best_checkpointed_iteration.txt` names the one
with the best accept length. Set `logging.report_to=wandb` to record the metrics.

### Data size

One update uses 64 conversations: 1 for each of the 16 GPUs, times
`training.draft_accumulation_steps`. A pass leaves out the last conversations that do not fill an
update. This was tested with long conversations. If yours are short, an update has less to learn
from, and 8 steps may suit you better. Conversations with fewer than 10 supervised tokens
count but do not train the draft.

In each pass, the anchors of a conversation are chosen so that every supervised token is predicted
about once. An anchor is the token that a draft block starts from. `training.dspark_num_anchors`
limits how many go into one forward, not how many are used.

### Evaluation

The run evaluates the released draft first, then after every 6 updates and before each checkpoint.
The main score is `eval/accept_len`: 1 plus the number of drafted tokens that match the saved
conversation before the first one that does not, averaged over the blocks of the eval split. A
serving engine compares with the target instead, on other prompts, so its accept length differs.

Training stops with an error in these cases:

- `eval/accept_len` falls more than `training.max_accept_len_drop` below the released draft.
- One expert takes more than `training.max_expert_share` of the choices of a layer. Each token
  chooses three experts, so the largest possible share is 1/3.

If that happens, lower `training.learning_rate` or `training.moe_expert_lr_multiplier`, and start
again with a new `output_dir`. A resumed run keeps the learning rates that it started with.

### Memory

- **GPU**: the routed experts are most of the draft, and all of them train, so the FP32 weights,
  gradients and optimizer state need about 210 GiB over all GPUs. Each forward also needs a whole
  layer. If a GPU runs out of memory, lower `training.dspark_num_anchors`.
  With 2,048 anchors on 16 GPUs, `nvidia-smi` showed up to 133 GiB in use on each.
- **CPU**: `mooncake.global_segment_size` must hold the samples of one update on the node that
  starts the training, and the `inference.max_sample_pool_size` samples that wait. That is about 4
  GB for each 1,000 tokens in the average conversation.

### Resume

Add this to the same command:

```bash
training.load_path=/shared/v41/run/checkpoints
```

This draft does not support `training.continual_training`. To start a new run from the weights of a
checkpoint, with a fresh optimizer and other learning rates, [export](#4-export) it and use the export
as `model.target_model_path`.

## 4. Export

This needs no GPU. Take the best checkpoint, or name another one:

```bash
best=$(printf 'iter_%07d' "$(cat /shared/v41/run/checkpoints/best_checkpointed_iteration.txt)")
python tools/convert_to_hf.py \
  --input-dir /shared/v41/run/checkpoints/$best \
  --config examples/deepseek-v41-dspark/draft.json \
  --target-model-path /shared/DeepSeek-V4.1-Flash-1214 \
  --output-dir /shared/v41/export
```

The output is a complete checkpoint. Its draft weights are new, and its other files are links to the
released checkpoint. Use it wherever you use the released one, or as `model.target_model_path` to
train the draft further. To move it to another machine, copy it with `cp -rL` so that the links become
files.

Compare it with the released checkpoint in your serving engine before you use it.
