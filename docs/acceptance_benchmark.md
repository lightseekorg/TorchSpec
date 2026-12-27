# Acceptance Benchmark

`tools/benchmark_acceptance.py` measures how many tokens a draft checkpoint yields per target
step in a real inference engine. Use it to compare draft checkpoints. It does not measure
throughput or latency.

Training evaluation also logs an `accept_len`. That number averages over sampled anchors with the
target's recorded tokens, so it ranks checkpoints of one run but differs from the served value.

## Run

```bash
python tools/benchmark_acceptance.py run \
    --checkpoint outputs/my_run/checkpoints/iter_0010000 \
    --convert-args "--config path/to/draft_config.json" \
    --target Qwen/Qwen3-8B \
    --output-dir results/iter_0010000
```

This converts the checkpoint with `tools/convert_to_hf.py`, starts `vllm serve`, runs the prompts
greedily, checks the engine's counters, and writes `results/iter_0010000/result.json`. Training
checkpoints do not contain the draft's config, so pass the one from the training run. An exported
draft directory or a Hub repo needs no conversion. Each run converts into a new `draft_hf_*`
directory under the output directory. A failed run removes its own. Delete the others when you no
longer need them. The tool needs vLLM 0.35 or later.

| Need | Flag |
|---|---|
| Tensor parallelism, memory limits, other server flags | `--engine-args "--tensor-parallel-size 4"` |
| Other conversion flags | `--convert-args "--config draft.json --dtype bfloat16"` |
| Draft tokens per step | `--num-speculative-tokens` |
| Sampling | `--temperature 0.8 --samples-per-prompt 4` |
| A quick look | `--limit-per-source 10` |
| Your own prompts | `--prompts prompts.jsonl`, with `prompt` and optional `id` and `source` |

### Use a running server

```bash
vllm serve Qwen/Qwen3-8B --no-enable-prefix-caching \
    --speculative-config '{"method": "eagle3", "model": "/path/to/draft", "num_speculative_tokens": 5}' \
    --per-request-spec-decode-metrics summary

python tools/benchmark_acceptance.py run --base-url http://localhost:8000 \
    --checkpoint /path/to/draft --target Qwen/Qwen3-8B --output-dir results/attached
```

The server must have no other traffic. The tool cannot see which draft an attached server loaded,
so the result records `--checkpoint` as you gave it and marks the engine as `attached`.

### Compare two checkpoints

```bash
python tools/benchmark_acceptance.py compare results/a/result.json results/b/result.json
```

It refuses results with different targets, prompts, prompt tokens or sampling settings. Other
differences, such as the engine version or the draft tokens per step, are printed as warnings.

## What the numbers mean

**Acceptance length = 1 + accepted draft tokens / target verification steps**, pooled over all
requests. It is the number of tokens per target step, and the 1 is the target's own token in each
step. A draft that is never accepted scores 1. With `k` draft tokens per step the maximum is
`k + 1`.

- The first token of a response comes from the prefill, so it is not counted.
- Draft tokens accepted in the last step count even where they run past the end of the response.
  `delivered_tokens_per_step` in the JSON leaves them out.
- **accepted**, per position: the share of all steps that accepted at least that many draft tokens.
  These shares plus 1 add up to the acceptance length.
- **if all before are**: the same, among the steps that accepted every earlier position.
- **95% CI**: a bootstrap over prompts within each source. All samples of a prompt move together,
  because tokens from one prompt are not independent. `compare` draws the same prompts for both
  results. The share of each source stays fixed, so a source with one prompt adds no spread, and
  there is no interval if every source has only one. The interval covers the choice of prompts. It
  does not cover differences between repeated server runs.

Engines define their own averages differently, so the tool computes this value from raw counts.
SGLang's per-request `spec_accept_length`, for example, divides all completion tokens by the
steps, which includes the prefill token.

## Prompts

`torchspec-acceptance-v1` has 240 prompts: the first 80 of each source, at a pinned commit. The
tool checks a hash of the final text. For MT-Bench only the first turn is used.

| Source | Dataset | License |
|---|---|---|
| `mtbench` | `HuggingFaceH4/mt_bench_prompts` | Apache 2.0 |
| `gsm8k` | `openai/gsm8k`, test split | MIT |
| `humaneval` | `openai/openai_humaneval` | MIT |

Prompts go through the target's chat template. Set `--chat-template-kwargs` if the template has
options such as `enable_thinking`, because they change the text and so the acceptance length.

## Checks

A failed run writes no result and keeps an earlier one. It fails if:

- any request fails or comes back without acceptance statistics
- a response has more than one token but no verification step, or the draft proposed nothing
- more than 1% of the decoded tokens came without a verification step
- the counters claim more tokens than a response can hold
- the server's own totals did not move by exactly the sum over the requests
- the server drafts a different number of tokens per step than requested

`--check-parity` also runs the target without speculation, twice, and counts identical greedy
outputs. It fails if the baseline tokenizes the prompts differently. Greedy speculation gives the
same output in exact arithmetic, but batching and floating-point rounding can flip a near tie.
Compare the first count with the second one, which shows how often the server disagrees with
itself. Different outputs are reported and never fail the run.

## Supported drafts

| Draft | vLLM | Draft tokens per step by default |
|---|---|---|
| EAGLE-3 | yes | 5 |
| DFlash, DFlash2 | yes | block size - 1 |
| DSpark | yes | block size |
| EAGLE-4 | no, fails with an error | |

- DFlash and DSpark exports do not record the block size. Pass `--num-speculative-tokens`:
  `training.dflash_block_size` for DSpark, one less for DFlash.
- Drafts trained with a pruned vocabulary (`draft_vocab_size` below `vocab_size`) cannot be
  converted yet. An exported one can be benchmarked.
- EAGLE-3 exports do not record custom `inference.aux_hidden_states_layers`. vLLM then uses its
  default layers, and acceptance drops without an error. Add `eagle_aux_hidden_state_layer_ids` to
  the exported `config.json` and benchmark that directory.

To add an engine, implement `Engine` in the tool and add it to `ENGINES`. The engine has to report
accepted tokens and verification steps for each request.
