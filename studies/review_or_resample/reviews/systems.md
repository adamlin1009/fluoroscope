# Independent acquisition review

**27 December 2026 UTC, before collection.** The proposed BF16 design can proceed to
disjoint technical fixtures once the checks below are in place. This is a design
review of the [runbook](../reference/RUNBOOK.md), the [earlier CUDA worker](../../draft_eval/device.py)
and its [request and replay code](../../draft_eval/wire.py). I checked pinned source
and tokenizers locally. I did no inference, accessed no evaluation references and
made no cloud dispatch. GPU feasibility, timing and order invariance need direct tests.

## Two model additions

The [vLLM 0.36.0 registry](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/models/registry.py#L811-L845)
routes both new architectures through `TransformersForCausalLM`. Keep the frozen
BF16 weights, single GPU, eager execution, offline files, no remote code and explicit
token IDs. Record resolved backend, dtype, image, runtime, CUDA driver, GPU and
per-file hashes, including the chat template in each tokenizer config.

| Checkpoint | Native maximum | Recommended study maximum | Explicit terminal IDs |
|---|---:|---:|---|
| [OLMo-2-1124-7B-Instruct](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/470b1fba1ae01581f270116362ee4aa1b97f4c84/config.json) | 4,096 | 4,096 | [100257](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/470b1fba1ae01581f270116362ee4aa1b97f4c84/generation_config.json) |
| [Phi-4](https://huggingface.co/microsoft/phi-4/blob/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/config.json) | 16,384 | 8,192 | [100257 and 100265](https://huggingface.co/microsoft/phi-4/blob/2db69c1c3e91a05d2c64a3185acfbaf36f744e25/generation_config.json) |

OLMo's tokenizer reports a sentinel length. The previous worker's default of
8,192 would exceed the checkpoint limit. For Phi, the tokenizer EOS alone misses
one native terminal. Keep the earlier Gemma limit of 4,096. Count all chat tokens
and reserve 80 generated tokens on natural calls. Before freezing a roster check
the longest advised and recovery paths as well as the writer and blind prompts.
Check exact lengths again on every call. Do not truncate, backfill after generation
or silently skip an overlong recovery.

**Tokenizer parity.** Both additions declare GPT2Tokenizer but ship a specific split
expression in tokenizer.json. I reproduced different long-digit and newline tokens
with a stock GPT-2 reconstruction. Keep config.json beside tokenizer.json so
[Transformers 5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/auto/tokenization_auto.py)
can resolve the correct backend. Compare the actual chat IDs to native
`Tokenizer.from_file(...).encode(rendered, add_special_tokens=False).ids`.
The OLMo role markers use ordinary pieces. Check the whole template.

I ran this fabricated single-user vector with the upstream embedded templates,
Transformers 5.27.1 TokenizersBackend and tokenizers 0.23.3. Use the prior
[chat settings](../../drafts/prompts.py) with `return_dict=False`. Hash the compact
JSON array of integer prompt IDs, with no spaces or final newline.

```python
content = "Fixture 1234567.\n\nCafé ± 4.0%."
```

| Model | Tokens | SHA-256 |
|---|---:|---|
| OLMo | 27 | `cae8ad64cc2c0aa5ab0f209472e832df02f98d025533ee61e7f6ddacefe50405` |
| Phi | 22 | `6576ed612c3a9509ad410de391a193871d8f98917d5754f6d59b924ed611d5ef` |

I then independently verified the staged tokenizer files against both manifests
([OLMo](../models/olmo.json), [Phi](../models/phi.json)). Offline AutoTokenizer
resolved TokenizersBackend in each case and matched both the native token IDs
and the hashes above. This check covers tokenizer files only.

Check each emitted ID against the actual vocabulary. The two writers have padded
output heads. OLMo IDs 100278–100351 and Qwen IDs 151669–151935 have no token
mapping and can disappear on decoding. Preserve the raw IDs and define handling
before collection. Reject silent deletion or acceptance of a partial text.

## Sampling and confidence

Apply the [existing nucleus filter](../../draft_eval/nucleus.py) on both writers'
initial waves. Keep every tie at the unscaled 95% boundary, then apply temperature
0.8 with built-in top-p disabled. Keep repairs and readers greedy. The
[v0.36 sampler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/sampler.py#L138-L262)
uses a separate transformed tensor. With `logprobs_mode="raw_logprobs"` and
[`logprobs=0`](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/logprob.py#L121-L145),
the returned value for each sampled ID measures its original model log probability
in nats, before nucleus and temperature. This measures sequence likelihood.
It cannot by itself estimate a normalized YES versus NO preference.

Require one finite value per output ID, including any terminal. Look up each ID in
its own step's mapping. Reconcile the sum with the returned cumulative log
probability within a declared tolerance and compare repeated vectors. Freeze the
length normalization, terminal handling and zero-content behavior. A clean
comparator averages the three first-attempt mean surprisals symmetrically, excluding
terminal IDs. A greedy retry has a different prompt and should never replace the
original probabilities. Keep this comparator separate from learned predictors.

## Paired recovery

I checked the bare uppercase strings with special-token insertion disabled.

| Reader | YES IDs | NO IDs |
|---|---|---|
| Llama | 14331 | 9173 |
| Gemma | 17480 | 5349 |
| Mistral | 1395, 3023 | 8697 |
| Phi | 14331 | 9173 |

**Mistral cannot emit uppercase YES in one token.** A static allowlist of all
three pieces also permits invalid continuations. Constrain the first step to
1395 or 8697. Stop on 8697. After 1395 force 3023 and stop. A single
[prefix-aware processor](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/logits_processor/interface.py#L57-L126)
can do this, or use a second one-token generation with the first ID appended to
the exact prompt IDs. In the latter implementation count both physical requests,
their input, output, service and cache work. Test both branches with fabricated
fixtures and reject any result outside the two exact sequences. Keep the last
verdict ID even when it is used as a stop condition.

Recovery starts only after the frozen natural parser, layout fix and allowed
repair have failed. Use the original question, exact anonymous advice where present,
first response text and a fixed neutral request. Never substitute the failed
repair. Freeze and hash this context independently. Cover blind, solo, fourth and
edited-world reader failures too. A missing writer gets no read. A valid natural
verdict and its cost carry over unchanged. Failures retain their original mass and
all costs in the natural endpoint.

## Exchangeability, interruption and accounting

1. Bind each independent writer seed to the opaque ID, writer and slot. Preserve
   the earlier Qwen seed convention. Check uniqueness within each bank. Keep
   repeated content. On disjoint fixtures, compare original, reversed and
   differently batched requests after aligning by stable call key. Include
   explicit prefix-cache reset and warm-cache cases, identical prompts at
   different slots, unequal prompt lengths, natural attempts and recovery.
   Compare every prompt hash, seed, output ID, finish condition and confidence
   trace. The original same-order sentinel alone cannot test slot invariance.
   [Batch invariance](https://github.com/vllm-project/vllm/blob/v0.36.0/docs/features/batch_invariance.md)
   is beta and its published OLMo check uses the 1B model.
2. Use a label-free worker payload and an allowlist of source files. Keep all
   pairing and source metadata local. Commit checksummed independent blocks
   and a small final manifest. Verify the entire expected call mask, hashes and
   repeated records locally. Rehearse receipt loss after a completed GPU run.
   The [previous transfer incident](../../draft_eval/predictions/transport.json)
   shows why a missing client reply should trigger volume retrieval before any
   recomputation. Resume only missing blocks of an identical job.
3. The revised gross workspace cap of USD 42.50 less USD 9.88371479 already spent
   leaves **USD 32.61628521** before new reservations. At
   [published rates](https://modal.com/pricing), one L40S, four physical cores
   and 48 GiB at their ceilings cost USD 0.00071196 per second. This allows at
   most 12.73 aggregate worker hours before overheads. The
   [earlier evaluation charge](../../draft_eval/results/usage.json) extrapolates
   to USD 12.77 for 620,800 requests. It cannot select the tier. Measure model
   loading, representative uncached and cached work, long contexts, retries,
   recovery, durable writes and transfer for each model on technical fixtures.
4. Reserve all concurrent work under one lock across both studies. Include image
   preparation, staging, startup, execution, tails, interrupted attempts, storage,
   egress and outstanding workspace charges. Use an absolute worker deadline as
   well as function limits. [Preemption](https://modal.com/docs/guide/preemption)
   can restart a function on the same input. Keep unresolved attempts reserved
   in full and reconcile by application and billing interval without adding
   already-covered provider charges twice.
5. For deployment, charge only the selected policy's physical attempts. Keep
   counters for calls, input, cache hits, output and measured service. Use
   wall-clock wave cost for amortization. Overlapping service durations would
   double-count GPU time. Distinguish an assumed parallel-stage maximum from
   observed end-to-end latency. Full-grid collection allows prefix reuse from
   calls a deployed policy would skip. Report uncached logical input alongside
   observed cache use and disclose that a different traffic mix can change cost.

## Implementation recheck, 04:54–04:56 UTC

This check refers to the in-progress technical build. SHA-256 prefixes were
`08775015cbb2` for [slot_wire.py](../engine/slot_wire.py), `f2e07ae90b31` for
[exp_device.py](../engine/exp_device.py), `1b892547c7b1` for
[expand_jobs.py](../engine/expand_jobs.py), `951814c2c63a` for
[acquire.py](../engine/acquire.py) and `f2f7c445aadc` for [ledger.py](../engine/ledger.py).
The technical GPU run was still in progress. I used only local code, public
configuration files, tokenizers and fabricated messages for this check.

**Passed locally.** I supplied deliberately malformed messages to an in-memory
backend for the first two [technical rows](../engine/fixtures.py) of each model.
For each writer, all 14 initial calls including the prompt variation went through
one successful greedy repair. For each base reader, 27 first calls and 27 failed
repairs led to 27 constrained first steps. Two Mistral YES branches each took
one additional step. Phi performed 14 first calls, 14 repairs and 14 constrained
steps. Both YES and NO took their expected paths. All natural reader votes stayed
missing. Host replay passed and the reversed queues had identical token signatures.
The GPU source requests raw sampled-ID log probabilities and checks the cumulative
sum. The actual CUDA values still require the technical receipts.

**Checks before release.**

- Writer seeds depend on the wire ID and slot. I confirmed that sending the same
  wire ID to both writers produces the same six seeds. Namespace the opaque IDs
  by writer in the local scheduler, keeping each probe paired with its own first
  slot. Verify the six-slot mapping when reconstructing the local grid.
- The host compares reversed sampled log probabilities to tolerance 0.001.
  Warm single-row checks compare token IDs only. The worker calls
  [reset_prefix_cache](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/llm.py#L881-L886)
  without checking its return. Distinguish requested cache resets from measured
  cache hits. A failed warm-single check raises before the ordinary mismatch
  artifact is written. Retain the invocation and its logs if this occurs.
- The host replay accepted a deliberately negative wave duration in a fabricated
  record. Require a finite positive duration and integral call and cache counts
  before computing cost. The explicit remote verification path can accept
  `stored()` returning false and then check only local files. Require a positive
  reread receipt. Partial dispatch can also exit successfully after printing
  `False`. Require a verified completion for every requested model before
  starting a dependent phase.
- The reviewed ledger reserves USD 0.00071284 per maximum L40S second, slightly
  above the quoted rate. A 600-second technical call including overhead reserves
  USD 0.659377. The [screened full tier](../checks/eligibility.json) implies
  557,388 nominal requests before any separate probe, retries or skipped reviews.
- I reproduced a possible budget underestimate with fictional data. If gross
  rises by USD 3 from unrelated use while a settled USD 4 study estimate remains
  absent from billing, the reviewed function gives USD 15.38371479 including
  the hold. The prospective bound needs USD 18.38371479. Retain unrelated gross
  plus the per-application maximum of estimates and measured spend, with the
  initial gross as a floor on unrelated gross. Preserve the separate open-job
  guard. Confirm the credit assumption for the USD 20 net ceiling. This example
  concerns a prospective guard and says nothing about actual billed usage.

These findings were sent to the implementer before acquisition decisions.
They describe the versions above and confer no approval of a later freeze.
