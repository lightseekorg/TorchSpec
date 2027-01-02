---
name: training-preflight
description: Use before launching or verifying a TorchSpec training run (Eagle3, DFlash, DFlash2, DSpark), online or from saved hidden states (offline replay) — runs the CPU-only `--validate-only` preflight with the exact launch arguments and follows the submitted job through its first effective optimizer step to confirm checkpoint source, supervised tokens/anchors, and finite loss and gradients.
---

# Training preflight and first-step health check

## Overview

Valid YAML can still launch an expensive multi-GPU TorchSpec job with silent or
late-failing mismatches across the draft model, inference capture layers, loss
objective, dataset filtering, or checkpoint recovery mode.

Run this three-phase check with the **exact** config and CLI overrides intended
for the launch.

1. **CPU-only preflight (`--validate-only`)** — runs the same resolution and
   validation path as `torchspec.train_entry` before Ray initialization or GPU
   allocation.
2. **First-step health check** — follows the launched job through its first
   effective optimizer step and verifies observed checkpoint source, supervised
   tokens/anchors, and finite loss/gradients from the actual logs.
3. **First-step health report** — records the preflight result, the checkpoint
   state that was loaded, and the metrics observed at the first effective step.

## CPU-only preflight

Run preflight with the exact config file and every CLI dotlist override that
will be passed to the real launch (do not omit overrides or substitute another
config):

```bash
python -m torchspec.train_entry \
  --config <PATH_TO_CONFIG_YAML> \
  --validate-only \
  <LAUNCH_OVERRIDES>...
```

Replace the placeholders with the planned launch arguments.

- `<PATH_TO_CONFIG_YAML>` is the exact YAML file passed to the launcher.
- `<LAUNCH_OVERRIDES>` is the complete list of CLI dotlist overrides.

Run it on the node that will start the training, because it checks the local data, model
and checkpoint paths of the node it runs on.

Add `--json` when you want machine-readable output. The command runs on CPU
only, does not write `output_dir/config.yaml`, and exits before Ray
initialization or GPU allocation.

If `--validate-only` exits non-zero, **STOP**. Fix the reported mismatch and
re-run `--validate-only` until it prints `Preflight validation PASSED.`.

Inspect the reported effective values and their provenance tags (`[default]`,
`[yaml:...]`, `[cli]`, `[draft_config:...]`, `[derived]`):

| Check | What to confirm |
|---|---|
| Draft & attention schedule | `algorithm`, `draft.architectures`, `draft.target_layer_ids`, and `draft.attention_schedule` (`layer_types`, `sliding_window`, `is_causal`) match the intended serving contract |
| Hidden-state capture | `inference.aux_hidden_states_layers` matches `draft.target_layer_ids`; `inference.store_last_hidden_states` and `inference.last_hidden_states_prenorm` match the objective and engine |
| Loss objective | Active loss weights are non-zero (`dspark_*_alpha`, `dflash_*_alpha`, `dflash2_selector_loss_alpha`, or `ploss_weights`); `dataset.min_loss_tokens >= 2 * dflash_block_size` for DFlash/DFlash2/DSpark |
| Checkpoint & recovery mode | `checkpoint.mode` and `checkpoint.restores_optimizer` match intent (see table below) |

Read the `[Warnings]` section too: a run can pass with a warning that matters. A target
model that only the GPU nodes have is one, so check its path on those nodes.

A pass does not prove that:

- a Hugging Face model or dataset exists. Preflight does not look it up.
- the data is usable. Preflight does not tokenize it, and checks loss masks only in a few samples of
  a capture (see below).
- `dataset.chat_template` and `dataset.renderer` name a known template and renderer.

### Training from saved hidden states (offline replay)

Replay runs set `inference.inference_engine_type=offline` and `inference.offline.data_path`.
Everything else in this skill applies to them, with these differences:

- **Node**: run preflight on the node that starts the training. Set
  `inference.offline.data_path` to the output directory of the capture. It holds `dataset.json`, or
  `shards.json` if the capture is split into shards, over nodes or over the disks of one node. Do
  not point it at a single shard.
- **Dataset settings**: replay does not read `dataset.train_data_path` or
  `dataset.eval_data_path`, although the report lists them. Check `inference.offline.data_path`
  instead. The rendered prompts and loss masks are in the capture, so a new
  `dataset.chat_template` has no effect until you capture again. `dataset.min_loss_tokens` still
  applies.
- **Loss masks**: replay uses the masks in the capture and cannot compute missing ones. A capture
  has none for image and video samples, and older captures with `dataset.defer_tokenization=true`
  have none at all. Preflight loads the first and last sample of each split, or samples of the
  shards on this node. If one has no mask, it refuses the capture when `dataset.min_loss_tokens` is
  0 or 1. Above that it only warns, because samples with a mask can still train. DFlash, DFlash2 and
  DSpark always need a higher value, so they only get the warning. **STOP** if it says that all
  checked samples lack a mask ("2 of the 2 checked"): there is probably nothing to train on. The
  count covers train and eval together, so if only some lack one and the sample that the warning
  names is a train sample, check more train samples before you launch. A pass does not prove that
  every sample has a mask.
- **Before a capture**: `torchspec.offline.generate` refuses `dataset.defer_tokenization=true` and
  `training.train_with_decode=true`, but preflight of the capture config can pass with either.
  Confirm that both are `false`: the report shows the first one. Look for the second in the YAML and
  the overrides.
- **Images and videos**: these samples need online training, and preflight does not check that the
  renderer and the engine support them. Try a few in a short run first, and look for
  `rejected by vLLM` or `supervised_tokens=0` in the logs. The SGLang engine
  ignores videos without a warning.
- **Hidden states**: `inference.last_hidden_states_prenorm` comes from the capture, and a
  different value in the config only gives a warning. Preflight refuses a capture of other
  layers than the draft trains on, and one that it finds to lack last hidden states that the
  objective needs. It reads at most a few samples, so a pass does not prove that every sample is
  complete.
- **Older captures**: a `dataset.json` without a `capture` entry does not record its layers or
  target model, so preflight compares neither and does not warn. Confirm both with whoever made it.
- **Target model**: the trainers still load weights from `model.target_model_path`. Preflight
  warns if it differs from the path that the capture recorded. Confirm that both are the same model.
- **Left to the launch**: a capture without train samples passes preflight, and so does a split
  capture whose shards are missing on other nodes. The launch refuses both before the first step.

The capture itself, `torchspec.offline.generate`, has no `--validate-only`. Before a long capture,
run the preflight above with its `--config` and overrides, without `--output`, `--overwrite` and
`--allow-changed-input`.

See [`docs/offline_training.md`](../../docs/offline_training.md) for the capture and its memory settings.

### Warm start vs. failure recovery

Never confuse weights-only warm starts with failure recovery:

| Intent | Config knobs | `checkpoint.mode` | `restores_optimizer` |
|---|---|---|---|
| Fresh training | Both paths `null` | `scratch` | `false` |
| Weights-only warm start (published serving draft) | `model.initial_draft_model_path=<MODEL_PATH>` (directory or `model.safetensors`) | `warm_start_initial_draft` | `false` |
| Weights-only warm start (DCP checkpoint, fresh optimizer/LR/RNG) | `training.load_path=<CHECKPOINT_ROOT>` + `training.continual_training=true` | `warm_start_continual` | `false` |
| Failure recovery / resume (restores model + optimizer + scheduler + RNG) | `training.load_path=<CHECKPOINT_ROOT>` + `training.continual_training=false` | `resume` | `true` |

Preflight checks the DCP file layout and reads the CPU RNG artifact. Confirm that
the trainer actually loaded the components the report found. Normal startup
logs a warning when the scheduler or RNG state is absent.

## Launch and follow through the first effective optimizer step

Submit the job using the exact same `--config` and overrides (dropping
`--validate-only` / `--json`), capturing both stdout and stderr to a log file
(for example `running_logs/<RUN>.log` or a launch-specific log).

### Track startup and locate rank-0 `TrainerActor` logs

See [`docs/debugging_ray_jobs.md`](../../docs/debugging_ray_jobs.md) for startup phases and `RAY_TEMP_DIR`
paths. Confirm rank-0 `TrainerActor` initialization in the driver log or worker
stderr:

```bash
grep -E "Loaded [0-9]+ initial draft tensors|Loaded initial draft weights|Loaded model from|Loaded optimizer from|Loaded LR scheduler from|Loaded fp32 master params|Synced optimizer fp32 master params|Draft model:|DFlash draft model:" \
  "<DRIVER_LOG>" "$RAY_TEMP_DIR"/session_latest/logs/worker-*.err
```

Cross-check the observed lines against the preflight `checkpoint.mode`:

- `warm_start_initial_draft`: must show `Loaded <N> initial draft tensors from <MODEL_PATH>` (and no `Loaded optimizer from`).
- `warm_start_continual`: must show `Loaded model from <ITERATION>/model` and either `Loaded fp32 master params from <ITERATION>/optimizer` or `Synced optimizer fp32 master params from bf16 model weights`, with **no** `Loaded optimizer from`.
- `resume`: must show **both** `Loaded model from <ITERATION>/model` **and** `Loaded optimizer from <ITERATION>/optimizer`.
- `scratch`: must show none of the checkpoint load lines above.

### Wait for the first effective optimizer step

Watch the driver log for `TRAIN_STEP`:

```bash
grep -E "TRAIN_STEP |FIRST_STEP_HEALTH |TrainingUnhealthy|COMPUTE_BREAKDOWN |TIMING step=|Traceback|RayActorError" "<DRIVER_LOG>"
```

Each emitted step logs:

```text
TRAIN_STEP step=<STEP> loss=<LOSS> grad_norm=<GRAD_NORM> lr=<LR> update=<applied|skipped|zero_lr> supervised_tokens=<TOKEN_COUNT> [anchors=<ANCHOR_COUNT>]
```

Read the reported values for the first effective optimizer step.

- `<STEP>` is the training step number.
- `<LOSS>` is the training loss.
- `<GRAD_NORM>` is the gradient norm.
- `<LR>` is the learning rate that this step used. With warmup, it is 0 at step 1.
- `<TOKEN_COUNT>` is the supervised-token count.
- `<ANCHOR_COUNT>` is the supervised-anchor count for objectives that report it.

Important runtime details when checking step 1:

- **Resumed runs (`resume`)**: the first step number is `start_step + 1` (the
  checkpoint's `next_step`), not `1`.
- **Eagle3 deferred metrics**: on CUDA, `Eagle3Trainer` uses
  `DeferredTrainMetrics` (one-step delayed host copy), so step 1's `TRAIN_STEP`
  line prints when step 2 finishes (or at end-of-run via
  `flush_pending_metrics()`). `DFlashTrainer`, `DFlash2Trainer`, and
  `DSparkTrainer` emit immediately on step 1.
- **Effective optimizer step**: a step with finite `loss`, finite `grad_norm > 0`,
  `lr > 0`, and `supervised_tokens` and `anchors` above 0. The trainer reports the
  first one in a `FIRST_STEP_HEALTH` line, with the checkpoint that rank 0 loaded.
- **Automatic stop**: 10 bad steps in a row stop a run with `TrainingUnhealthy`. In a
  new run, one bad step before the first effective one is enough. Steps that only
  lack supervised tokens or anchors stop a new run after 10 in a row, and a run
  that has trained after 20. A step with `lr=0` is not bad. It changes no
  weights, so wait for the next one.

## First-step health report

If startup fails before the first effective optimizer step, report the error
and any preflight findings or checkpoint loads you observed. Mark unavailable
runtime metrics as unobserved.

After observing the first effective optimizer step, report the following
items using the preflight report and training logs.

1. **Preflight result**: exact command run, `algorithm`, `checkpoint.mode`,
   effective `aux_hidden_states_layers` (with source), and any warnings.
2. **Observed checkpoint source**: exact loaded path(s) and whether optimizer
   state was restored (or `scratch`), confirming agreement with preflight.
3. **Supervised tokens and anchors**: observed `supervised_tokens` (must be
   `> 0`) and `anchors` (for DFlash, DFlash2, DSpark, and AnchoredEagle3; must
   be `> 0`).
4. **Loss and gradient finiteness**: observed `step`, `loss` (finite), and
   `grad_norm` (finite and `> 0`). Confirm the optimizer step was effective.

## Debugging table

| Symptom | Likely cause | Action |
|---|---|---|
| `--validate-only` fails on `aux_hidden_states_layers` | Inference capture layers do not match draft `target_layer_ids` | Align `inference.aux_hidden_states_layers` with draft config or unset it to inherit from the draft config |
| `--validate-only` fails on `training.load_path` | Missing directory, missing `latest_checkpointed_iteration.txt`, missing `model/`, or missing `optimizer/` during resume | Fix path; use `training.continual_training=true` for DCP weights-only warm starts, or `model.initial_draft_model_path` for serving `model.safetensors` |
| `--validate-only` fails on `model.target_model_path`, `dataset.train_data_path` or `dataset.eval_data_path` | The path does not exist on this node | Fix the path, or run preflight on the node that starts the training |
| `--validate-only` fails on `training.warmup_ratio`, `min_lr`, a step count or a WSD ratio | The scheduler would refuse the learning rate schedule at startup | Fix the setting that the error names |
| `--validate-only` fails on DSpark loss weights | All active `dspark_*_alpha` weights are zero (or only `confidence_head_alpha > 0` while `enable_confidence_head=false`) | Set at least one active loss weight `> 0` |
| `TRAIN_STEP` shows `supervised_tokens=0` or `anchors=0`, or the trainer stops with `loss_mask not found in item` | Loss mask / chat template / renderer mismatch, or `min_loss_tokens` filter mismatch | Inspect rendered sample masks (`dataset.renderer` / `chat_template`) and `dataset.min_loss_tokens`. In offline replay the masks are in the capture, so capture again after a template fix, with `dataset.defer_tokenization=false`, to a new path or with `--overwrite`. Check the preflight warnings for samples without a loss mask. Image and video samples have no masks in a capture, so train on them online |
| `TRAIN_STEP` shows `grad_norm=0` with `supervised_tokens > 0` | Objective produced zero gradient or trainable parameters are frozen | Inspect active loss weights, trainable parameter count in `TrainerActor` logs, and `save_debug_train_data` |
| `TRAIN_STEP` shows `loss=nan`/`inf` or `grad_norm=nan`/`inf` | Numerical instability, unnormalized pre-norm hidden states, or bad LR/init | Check `inference.last_hidden_states_prenorm`, `model.norm_key`, `training.learning_rate`, and `max_grad_norm` |
| No `TRAIN_STEP` in offline replay | Mooncake can be full, so samples are dropped | Look for the `mooncake.global_segment_size` warning at startup. Raise the setting to hold `training.global_batch_size + inference.inference_batch_size - 1` of the largest samples, or lower `inference.inference_batch_size` |
| No `TRAIN_STEP` after startup | Still loading shards / capturing CUDA graphs, or actor crashed | See [`docs/debugging_ray_jobs.md`](../../docs/debugging_ray_jobs.md) and inspect `$RAY_TEMP_DIR/session_latest/logs/worker-*.err` |

## Conditions that flag an unhealthy run

- Launching without running `--validate-only` on the exact final CLI overrides.
- Declaring a run healthy before observing the first effective `TRAIN_STEP` line.
- Observed checkpoint load log disagrees with the intended `scratch` / warm-start / `resume` mode.
- `supervised_tokens == 0`, `anchors == 0`, `grad_norm == 0.0`, or non-finite `loss` / `grad_norm`.
