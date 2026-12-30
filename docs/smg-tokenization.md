# SMG training tokenization

TorchSpec calls SMG's tokenizer **inside each Python dataset worker** through
SMG's own Python package (`smg` on PyPI, `smg.tokenizer.Tokenizer`), a binding of
the Rust `llm-tokenizer` library the SMG gateway serves with. Long inputs are
encoded with the GIL released, `os.fork()` waits for calls in flight, and the
tokenizer reloads in each worker. There is no tokenizer server or subprocess, and
no SMG fork is needed. TorchSpec's adapter is `torchspec/data/renderers/smg_tokenizer.py`.

SMG renders each conversation as the gateway renders a `/v1/chat/completions`
request, under a model id that selects SMG's provider profile: the Hub id of a
Hugging Face cache snapshot, `moonshotai/Kimi-K3` for K3, and otherwise the fixed
id `local/checkpoint`, so a directory's name cannot change its tokens. The text
profiles (`llama3`, `qwen`, `qwen3-thinking`) require SMG's generic profile and
refuse a checkpoint whose Hub id selects another one. Any rewrite SMG reports
while rendering (a tool argument that is not JSON, a dropped field) is an error.
SMG's request schema requires tool calls in `{"id", "type", "function"}` form and
a string `tool_call_id` on tool results. A flat `{"name", "arguments"}` call is
wrapped, and a missing or null `type` becomes `"function"`. A missing or null
`id` or `tool_call_id` becomes `""`, which templates print as HF prints a missing
one. K3 pairs tool results with calls by id, so there each missing id becomes a
distinct placeholder that pairs nothing. The results then keep the positional
tool names the checkpoint gives them.

SMG owns chat formatting and encoding. TorchSpec owns assistant supervision,
last-turn selection, and truncation. Rendering always consumes a complete
conversation: no generation header or continuation of the final message.

The pinned SMG API does not expose assistant spans or masks. Its Jinja renderer
treats `{% generation %}` blocks as plain blocks without retaining their bounds.
TorchSpec therefore still needs template delimiter metadata for generic text
masking and a K3 adapter for native segmented IDs. Token offsets alone do not
identify which message owns a token. These small span/mask adapters are owned by TorchSpec; training does not
require an upstream SMG span API.

## Selection and fallback

`dataset.rendering_backend: auto` is the default:

| Input/configuration | Route |
| --- | --- |
| Text with `llama3`, `qwen`, `qwen3-thinking` | SMG |
| Kimi-K3 complete text conversations, identified by renderer/model name/local config | SMG K3 |
| Kimi-K3 deferred/decode training or preformatted/generation-prefix public APIs | Rejected by both built-in backends |
| Non-K3 deferred/decode training or preformatted/generation-prefix public APIs, other templates | Existing path |
| Explicit custom renderers | Existing renderer and its mode contract |
| Pretokenized datasets with masks | No re-rendering |

To select the Python implementation explicitly:

```yaml
dataset:
  rendering_backend: huggingface
```

The same override works on the CLI: `dataset.rendering_backend=huggingface`.
`smg` forces the SMG route; `auto` selects it only for supported configurations.
The same backend selector applies to K3; there is no separate K3 exclusion flag.
A missing SMG package, unsupported media, and rendering errors are actionable failures,
never silent backend swaps.
Both backends retain their existing mode restrictions. Routes are logged and
backend/tokenizer/policy changes produce distinct dataset cache keys.

The public `preprocess_conversations` and `build_eagle3_dataset` APIs use the same
`rendering_backend="auto"` policy. Pass `rendering_backend="huggingface"` for the
legacy implementation. SMG loads artifacts from `tokenizer.name_or_path`, or an
explicit `target_model_path`; `smg_revision` pins remote artifacts. `smg_options`
accepts `template_kwargs`, `include_end_token`, and `render_instant`. Per-row `tools`
and `generation_config` are forwarded. Native renderers are initialized inside
map workers, and explicit dataset cache names include backend/assets and mask
policy. Non-K3 preformatted text and generation-prefix requests keep their legacy routes;
forcing SMG for those modes raises an error.

For generic SMG text profiles, `smg_template_kwargs` configures rendering and
per-row `generation_config` overrides it. `smg_include_end_token` defaults to true;
the formatting newline after the end marker is not supervised. Clock-dependent
templates require a pinned RFC3339 `smg_render_instant` in UTC, at whole seconds.
SMG reads the template clock once per process (as `SOURCE_DATE_EPOCH`, written
in UTC), so one process can render under only one instant; a second, different
instant is an error. Ambiguous assistant
boundaries and discarded supervised reasoning/tool calls are rejected.
For structured reasoning and tool calls, substring presence alone is insufficient:
ordinary content can repeat the same text. The adapter renders a copy with a unique
field marker and requires it in the corresponding assistant body. These probes
preserve call/result structure, add preprocessing work only for structured fields,
and never supply the IDs used for training. A cache-version bump prevents old
cached rows from bypassing this validation.

## Installation

Install from this checkout with the normal command:

```bash
python -m pip install -e .
```

Into an environment that already has an inference engine, hold its `grpcio` and
`protobuf` (as `tools/build_conda.sh` and the Dockerfiles do). SMG needs
`grpcio-health-checking`, which has no upper bound, and its newest release would
upgrade both past what packages such as `grpcio-status` accept:

```bash
python -m pip freeze | grep -iE '^(grpcio|protobuf)==' > engine-pins.txt
python -m pip install -c engine-pins.txt -e .
```

This installs SMG's tokenizer as the pinned `smg` dependency in `pyproject.toml`.
Its wheels are prebuilt for Linux (x86_64 and aarch64), macOS and Windows, so no
compiler is needed. The HF runtime fallback (`dataset.rendering_backend=huggingface`)
does not load SMG.

The vLLM, SGLang, and TensorRT-LLM Dockerfiles install the checkout with its
dependencies and check that `smg.tokenizer` imports. The checkout remains in
`/root/torchspec` for configs and tools.

Token IDs can change between SMG releases, so the installed `smg` version is part
of every dataset and eval cache key. Bump the pin only after both contracts below
pass on the new release. The `smg` wheel builds without SMG's opt-in `tokenizers-v1`
encoder, as TorchSpec's earlier bundled build did by default. The generic adapter
takes token offsets from HF `tokenizers` on the same `tokenizer.json` and accepts
them only when its IDs equal SMG's, so offset alignment costs one extra encode.

## K3 policy

Both built-in K3 renderers require complete, unformatted conversations:
`defer_tokenization=false` and `train_with_decode=false`, or
`is_preformatted=false` and `add_generation_prompt=false` for public preprocessing.
Choosing `rendering_backend=huggingface` selects the checkpoint-Python K3 renderer;
it does not enable these unsupported modes. Use complete message lists with these
flags disabled. Supporting K3 deferred/decode or prefix inputs requires a separate
implementation that preserves native segmented IDs and their assistant masks.

This is a compatibility change: before this integration, leaving `renderer` unset
could send K3 inputs through the generic template/parser path. The built-in registry
has no K3 XTML template or mask policy, so that route is now rejected rather than
treated as a valid fallback. Explicit custom renderers keep their own contracts.

Use `renderer: kimi-k3` explicitly when a model alias hides its family. SMG keeps
K3's native segmented IDs; TorchSpec never flattens/re-encodes or strips generated
prefixes. Assistant bodies/internal XTML are supervised; outer headers and EOM
are excluded. Last-turn selection happens before truncation.

SMG owns tool argument serialization, including nested objects/arrays and floats.
TorchSpec rejects integer literals below `-2^63` or above `2^64 - 1`, which SMG
would otherwise parse as floats. Decimal spelling may change while the numeric
value stays the same. Nested argument values are written as the checkpoint's
encoder writes them (`{"a": 1}`); SMG builds before the Python package wrote
them compactly (`{"a":1}`), so the K3 cache version changed with the switch.
Whitespace-only assistant reasoning is left out before SMG renders, as the
checkpoint encoder leaves it out; SMG 1.18 would write it into the think block.
Exponent spellings may still differ from HF; formatting equality with HF is not
an acceptance requirement. TorchSpec preserves SMG's native IDs
and derives the mask from those same IDs. No prompt/ID rewriting or silent
backend fallback is performed. The K3 cache version is bumped for this policy.

Absent `generation_config`, an empty config, or thinking-enabled missing/null
effort uses SMG's `max` default. Explicit effort names remain `low`, `high`, or
`max`; contradictory reasoning metadata is rejected. Thinking-off rejects
nonempty assistant reasoning. The explicit HF fallback retains its existing
validation and does not gain SMG's null-effort semantics. K3 continues to reject
dataset-level template kwargs and clock overrides.

The earlier default-effort correction fixed TorchSpec missing-value handling that passed explicit null and
suppressed the default directive. All 273 single-turn examples in the audited
sample had generation prompt-token counts matching default/max; explicit null
was 67 tokens shorter. This is count evidence, not original-request byte equality.
Both SMG and HF fallback use the corrected default. Rebuild existing pretokenized
data and target-state caches to adopt it; changing a backend flag cannot repair
already-tokenized rows.

## Correctness gates and measured training

Frozen fixtures record text, IDs, and assistant masks. The K3 parity gate covers the shared subset with the
real checkpoint API directly, checks missing-versus-null behavior, every
truncation boundary, and long segmentation, and exercises worker spawning and
cache reloads.

```bash
PYTHONPATH=. python tools/qualification/tokenizer_contract.py \
  --backend smg --report tokenizer-contract.json
PYTHONPATH=. python tools/qualification/k3_tokenizer_contract.py \
  --checkpoint /path/to/Kimi-K3 --report k3-contract.json
```

Moving from the bundled binding (SMG `df17c6c`) to `smg==1.18.0` was qualified
with the same gates as the binding:

- **Full real K3 corpus:** all 874,295 rows of the four K3 training lanes (3.29B
  tokens) match the checkpoint's own segment ownership in IDs and masks, under both
  mask policies, at 512/2048/8192/46000 and the last mask boundary, and through the
  packed-mask round trip (12.2M truncation comparisons). The oracle keeps the
  checkpoint's own tool-value spelling, where the binding's audit had to adapt it to
  the binding's compact JSON. Against the binding's per-row ledger, 13,505 rows
  changed; the sampled ones all carry nested tool-call arguments.
- **Contracts:** the tokenizer contract passes. The K3 contract passes with added
  cases for whitespace-only reasoning, nested arguments, and tool calls and results
  without ids, missing or null. Its 126 earlier cases are unchanged.
- **Convergence inputs:** the 320 K3 samples of the 1,000-step comparison render to
  the IDs and masks that run trained on, and the 320 Qwen3/UltraChat samples equal
  the independent HF reference, the gate that run applied. The earlier training
  results therefore hold for this backend without a rerun.
- **Packaging:** the sdist and a pure-Python wheel build with no compiler on ARM64,
  and both the wheel and an editable install render K3 from outside the checkout.

Through the Qwen3 text profile, rows with tool definitions change only in the key
order of those definitions, which SMG writes in the OpenAI schema's order (`type`,
then `function` with `name`, `description`, `parameters`). Rebuild pretokenized data
and caches that contain tool rows to adopt either change.

Additional local qualification used an independent checkpoint segment-ownership
oracle and CPU probes through dataset loading, cache reload, batching, three
Eagle3 depths, and loss/backpropagation. The local harness is outside this PR.
It used synthetic hidden states and a tiny draft, and preserved the trainer's
existing anchor-position convention; it does not qualify GPU/distributed training.

Prior paired 1,000-step tests used real target states with matched initialization and
sample order. Both pairs produced identical metrics, 11 evaluations, and checkpoint
bytes: Qwen3-0.6B/UltraChat held-out loss 12.973 → 5.399; corrected K3 loss
14.508 → 4.865 and depth-0 accuracy 0% → 44.69%. K3 used 256 training/64 held-out
conversations, length 512, fresh TP8/PP2 targets, and one-rank Eagle3 training on
GB200. This does not qualify multimodal, distributed queues/RDMA, or live acceptance.

The experimental runners and full provenance remain available at the
[qualified source snapshot](https://github.com/lightseekorg/TorchSpec/tree/2d47940ea1844327553e26a21890467c60d5d42c/tools/qualification).
They are kept out of this integration's final diff. Earlier K3 explicit-null
convergence established old-path equivalence only; the paired results reported here use the
corrected checkpoint default.

The newly accepted K3 nested/float arguments and null-effort inputs require
SMG-native qualification, not HF byte equality. Their local oracle adapts only
JSON spelling/default effort in the checkpoint's segment renderer, independently
labels assistant segments before encoding, and compares the resulting IDs/masks
with SMG. The prior 1,000-step comparisons did not exercise these newly accepted
inputs.
